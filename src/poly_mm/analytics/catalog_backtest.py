"""Native NautilusTrader 2.0 BacktestEngine runner with PortfolioAnalyzer metrics and tearsheet.

Provides a unified framework entry point (:func:`run_framework_backtest`) that:
- Loads windows from a NautilusTrader :class:`ParquetDataCatalog` (when ``catalog_path``
  is supplied and ``windows is None``) or runs on explicit / synthetic multi-regime
  :class:`MarketWindow` streams.
- Executes genuine :class:`nautilus_trader.backtest.BacktestEngine` instances with
  optional ``StreamingConfig`` / ``DataCatalogConfig`` wiring and full support for all
  ``poly-mm`` strategy modes (``pure_poly``, ``twap_endgame``, ``btc_1h_har_mr``,
  ``btc_5m_preopen_mr``, ``mtf_sniper``, ``favorite_mm``) or custom ``strategy_cls``.
- Produces native NautilusTrader :class:`NautilusMetricsReport` metrics via
  ``PortfolioAnalyzer`` and optionally renders the default interactive Plotly HTML
  (and/or Kaleido PNG) tearsheet.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE, PolymarketFeeModel
from nautilus_trader.analysis import ReportProvider
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.config import DataCatalogConfig, StreamingConfig
from nautilus_trader.execution import (
    MakerTakerFeeModel,
    ProbabilityPriceFeeModel,
    StaticLatencyModel,
)
from nautilus_trader.model import (
    AccountType,
    BinaryOption,
    BookType,
    Currency,
    CurrencyPair,
    Money,
    OmsType,
    OrderSide,
    QuoteTick,
    StrategyId,
    TraderId,
)
from nautilus_trader.persistence import ParquetDataCatalog

from poly_mm.analytics.metrics import (
    NautilusMetricsReport,
    analyze_backtest_engine,
    register_default_polymarket_statistics,
)
from poly_mm.analytics.visualization import generate_backtest_tearsheet
from poly_mm.backtest import (
    BINANCE_VENUE,
    NS_PER_MS,
    BacktestSummary,
    MarketRegime,
    MarketWindow,
    WindowBacktestResult,
    _aggregate_summary,
    _make_spot_instrument,
    build_synthetic_sniper_seed_bars,
    generate_multi_regime_windows,
)
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.ma_regime import ALL_TIMEFRAMES, MultiTimeframeMAEngine
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

_OUTCOME_SUFFIX_RE = re.compile(r"[-_](?:up|dn|down|yes|no)$", re.IGNORECASE)


@dataclass(slots=True)
class FrameworkBacktestResult:
    """Bundled backtest summary, native NautilusTrader metrics, and tearsheet output."""

    summary: BacktestSummary
    metrics: NautilusMetricsReport
    tearsheet_path: Path | None = None
    png_path: Path | None = None
    catalog_path: Path | None = None
    streaming_path: Path | None = None


def write_windows_to_catalog(
    windows: Sequence[MarketWindow],
    catalog_path: Path | str,
) -> Path:
    """Persist ``MarketWindow`` instruments and ``QuoteTick``s into a ``ParquetDataCatalog``."""
    target = Path(catalog_path)
    target.mkdir(parents=True, exist_ok=True)
    catalog = ParquetDataCatalog(str(target))

    seen_instruments: dict[str, Any] = {}
    quotes_by_instrument: dict[Any, list[QuoteTick]] = defaultdict(list)

    for window in windows:
        for inst in (window.spot_instrument, window.up_instrument, window.down_instrument):
            seen_instruments[str(inst.id)] = inst
        for tick in window.ticks:
            quotes_by_instrument[tick.instrument_id].append(tick)

    if seen_instruments:
        catalog.write_instruments(list(seen_instruments.values()))

    for ticks in quotes_by_instrument.values():
        ordered = sorted(ticks, key=lambda q: q.ts_event)
        if ordered:
            catalog.write_quotes(ordered)

    return target


def _condition_key_from_binary(inst: BinaryOption) -> str:
    """Extract a canonical window/condition identifier from a BinaryOption instrument."""
    raw = str(inst.raw_symbol)
    stripped = _OUTCOME_SUFFIX_RE.sub("", raw)
    if stripped:
        return stripped
    return f"cat-{inst.activation_ns}-{inst.expiration_ns}"


def _is_up_outcome(inst: BinaryOption) -> bool:
    outcome = (getattr(inst, "outcome", None) or "").strip().lower()
    if outcome in {"up", "yes"}:
        return True
    if outcome in {"down", "dn", "no"}:
        return False
    raw = str(inst.raw_symbol).lower()
    return raw.endswith("-up") or raw.endswith("_up")


def load_catalog_windows(
    catalog_path: Path | str,
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
) -> list[MarketWindow]:
    """Load ``MarketWindow`` objects from a NautilusTrader ``ParquetDataCatalog``."""
    target = Path(catalog_path)
    if not target.exists():
        raise FileNotFoundError(f"ParquetDataCatalog directory does not exist: {target}")

    catalog = ParquetDataCatalog(str(target))
    instruments = list(catalog.instruments())

    spot_candidates: list[CurrencyPair] = [
        inst for inst in instruments if isinstance(inst, CurrencyPair)
    ]
    spot_instrument: CurrencyPair | None = None
    upper_sym = symbol.upper()
    for candidate in spot_candidates:
        if upper_sym in str(candidate.id).upper():
            spot_instrument = candidate
            break
    if spot_instrument is None:
        spot_instrument = spot_candidates[0] if spot_candidates else _make_spot_instrument(symbol)

    binaries: list[BinaryOption] = [
        inst for inst in instruments if isinstance(inst, BinaryOption)
    ]
    grouped: dict[tuple[int, int, str], dict[str, BinaryOption]] = defaultdict(dict)
    for inst in binaries:
        key = (int(inst.activation_ns), int(inst.expiration_ns), _condition_key_from_binary(inst))
        side = "up" if _is_up_outcome(inst) else "down"
        grouped[key][side] = inst

    all_quotes: list[QuoteTick] = list(catalog.query_quotes())
    quotes_by_inst: dict[str, list[QuoteTick]] = defaultdict(list)
    for tick in all_quotes:
        quotes_by_inst[str(tick.instrument_id)].append(tick)
    for ticks in quotes_by_inst.values():
        ticks.sort(key=lambda q: q.ts_event)

    spot_quotes = quotes_by_inst.get(str(spot_instrument.id), [])
    windows: list[MarketWindow] = []

    for window_idx, ((start_ns, end_ns, cond_id), pair) in enumerate(sorted(grouped.items())):
        up_inst = pair.get("up")
        dn_inst = pair.get("down")
        if up_inst is None or dn_inst is None:
            continue

        win_spot = [q for q in spot_quotes if start_ns <= q.ts_event <= end_ns]
        up_all = quotes_by_inst.get(str(up_inst.id), [])
        dn_all = quotes_by_inst.get(str(dn_inst.id), [])
        win_up = [q for q in up_all if start_ns <= q.ts_event <= end_ns]
        win_dn = [q for q in dn_all if start_ns <= q.ts_event <= end_ns]

        merged_ticks = sorted([*win_spot, *win_up, *win_dn], key=lambda q: q.ts_event)
        if not merged_ticks:
            continue

        if win_spot:
            spot_open = 0.5 * (
                win_spot[0].bid_price.as_double() + win_spot[0].ask_price.as_double()
            )
            spot_close = 0.5 * (
                win_spot[-1].bid_price.as_double() + win_spot[-1].ask_price.as_double()
            )
        else:
            spot_open = 100_000.0
            spot_close = 100_000.0

        windows.append(
            MarketWindow(
                window_idx=window_idx,
                condition_id=cond_id,
                regime=MarketRegime.HISTORICAL_SPOT.value,
                start_ns=start_ns,
                end_ns=end_ns,
                spot_open=spot_open,
                spot_close=spot_close,
                spot_instrument=spot_instrument,
                up_instrument=up_inst,
                down_instrument=dn_inst,
                ticks=merged_ticks,
            )
        )

    if not windows:
        raise ValueError(
            f"No complete Up/Down BinaryOption market windows with QuoteTicks found in {target} "
            f"(symbol={symbol}, interval_mins={interval_mins})."
        )
    return windows


def _concat_reports(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [df for df in frames if df is not None and not df.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=False)


def _run_window_engine(
    window: MarketWindow,
    params: StrategyParams,
    *,
    strategy_cls: type,
    cancel_latency_ms: int,
    base_latency_ms: int,
    use_polymarket_fee_model: bool = False,
    ma_engine: MultiTimeframeMAEngine | None = None,
    bankroll_equity_usdc: float | None = None,
    bankroll_peak_equity_usdc: float | None = None,
    catalog_path: Path | None = None,
    streaming_path: Path | None = None,
) -> tuple[BacktestEngine, WindowBacktestResult]:
    """Execute one binary-option window on a native NautilusTrader 2.0 BacktestEngine."""
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")

    engine_kwargs: dict[str, Any] = {
        "trader_id": TraderId(f"MM-FW-{window.window_idx:03d}"),
        "logging": LoggerConfig(bypass_logging=True),
    }
    if catalog_path is not None:
        engine_kwargs["catalogs"] = [DataCatalogConfig(path=str(catalog_path))]
    if streaming_path is not None:
        win_stream_dir = streaming_path / f"window_{window.window_idx:04d}"
        win_stream_dir.mkdir(parents=True, exist_ok=True)
        engine_kwargs["streaming"] = StreamingConfig(writer_path=str(win_stream_dir))

    engine = BacktestEngine(config=BacktestEngineConfig(**engine_kwargs))
    register_default_polymarket_statistics(engine.portfolio)

    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )

    fee_model: Any = (
        PolymarketFeeModel()
        if use_polymarket_fee_model
        else ProbabilityPriceFeeModel(
            maker_rate=Decimal("0"),
            taker_rate=Decimal(str(params.taker_fee_theta)),
        )
    )
    latency_model = StaticLatencyModel(
        base_latency_nanos=max(0, base_latency_ms) * NS_PER_MS,
        insert_latency_nanos=0,
        update_latency_nanos=0,
        cancel_latency_nanos=max(0, cancel_latency_ms) * NS_PER_MS,
    )
    max_cap = (
        max(params.max_net_shares, params.dynamic_max_net_shares_cap)
        if params.dynamic_sizing_enabled
        else params.max_net_shares
    )
    starting_usdc = max(50_000.0, max_cap * 20.0)
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(starting_usdc, usdc)],
        fee_model=fee_model,
        latency_model=latency_model,
        book_type=BookType.L1_MBP,
    )

    engine.add_instrument(window.spot_instrument)
    engine.add_instrument(window.up_instrument)
    engine.add_instrument(window.down_instrument)

    strategy_ref: list[Any] = []

    def _on_merge(cid: str, shares: float) -> None:
        if strategy_ref and hasattr(strategy_ref[0], "confirm_merge"):
            strategy_ref[0].confirm_merge(cid, shares)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=window.spot_instrument.id,
        up_instrument_id=window.up_instrument.id,
        down_instrument_id=window.down_instrument.id,
        condition_id=window.condition_id,
        window_start_ns=window.start_ns,
        window_end_ns=window.end_ns,
        params=params,
        merge_callback=_on_merge,
        ma_engine=ma_engine,
        initial_equity_usdc=bankroll_equity_usdc,
        initial_peak_equity_usdc=bankroll_peak_equity_usdc,
        strategy_id=StrategyId(f"POLY-FW-{window.window_idx:03d}"),
    )
    strategy = strategy_cls(cfg)
    strategy_ref.append(strategy)
    engine.add_strategy(strategy)

    engine.add_data(window.ticks, sort=True)
    engine.run()

    orders = list(engine.cache.orders())
    sell_orders = sum(1 for o in orders if o.side == OrderSide.SELL)
    assert sell_orders == 0, (
        f"Buy-Only invariant violated in window {window.condition_id}: "
        f"{sell_orders} SELL order(s) submitted"
    )

    up_bought = 0.0
    up_spent = 0.0
    dn_bought = 0.0
    dn_spent = 0.0
    for order in orders:
        qty = order.filled_qty.as_double()
        if qty <= 0.0:
            continue
        avg_px = float(order.avg_px) if order.avg_px is not None else order.price.as_double()
        if order.instrument_id == window.up_instrument.id:
            up_bought += qty
            up_spent += qty * avg_px
        elif order.instrument_id == window.down_instrument.id:
            dn_bought += qty
            dn_spent += qty * avg_px

    strat_metrics = strategy.get_metrics() if hasattr(strategy, "get_metrics") else {}
    win_metrics = strat_metrics.get("windows", {}).get(window.condition_id, {})
    merged_shares = float(win_metrics.get("merged_shares", 0.0))
    total_fees = float(win_metrics.get("total_fees", 0.0))

    if window.spot_close > window.spot_open:
        winner = "Up"
        payout_up, payout_dn = 1.0, 0.0
    elif window.spot_close < window.spot_open:
        winner = "Down"
        payout_up, payout_dn = 0.0, 1.0
    else:
        winner = "Tie"
        payout_up, payout_dn = 0.5, 0.5

    rem_up = max(0.0, up_bought - merged_shares)
    rem_dn = max(0.0, dn_bought - merged_shares)
    cash_recycled = merged_shares * 1.0
    settlement_payout = rem_up * payout_up + rem_dn * payout_dn
    total_cost = up_spent + dn_spent + total_fees
    net_pnl = (cash_recycled + settlement_payout) - total_cost

    eq_before = bankroll_equity_usdc
    eq_after = (
        max(0.0, bankroll_equity_usdc + net_pnl) if bankroll_equity_usdc is not None else None
    )
    eff_clip = (
        float(win_metrics["effective_clip_shares"])
        if (params.dynamic_sizing_enabled and "effective_clip_shares" in win_metrics)
        else None
    )
    eff_max_net = (
        float(win_metrics["effective_max_net_shares"])
        if (params.dynamic_sizing_enabled and "effective_max_net_shares" in win_metrics)
        else None
    )
    sizing_reason = win_metrics.get("sizing_reason") if params.dynamic_sizing_enabled else None

    result = WindowBacktestResult(
        window_idx=window.window_idx,
        condition_id=window.condition_id,
        regime=window.regime,
        spot_open=window.spot_open,
        spot_close=window.spot_close,
        winner=winner,
        orders_submitted=int(strat_metrics.get("orders_submitted", len(orders))),
        sell_orders_submitted=sell_orders,
        maker_fills=int(strat_metrics.get("maker_fills", 0)),
        taker_fills=int(strat_metrics.get("taker_fills", 0)),
        up_bought_shares=up_bought,
        dn_bought_shares=dn_bought,
        merged_shares=merged_shares,
        cash_recycled=cash_recycled,
        total_cost=total_cost,
        total_fees=total_fees,
        settlement_payout=settlement_payout,
        net_pnl=net_pnl,
        flips=int(win_metrics.get("flips", 0)),
        cancels_by_reason=dict(strat_metrics.get("cancels_by_reason", {})),
        blocked_by_reason=dict(strat_metrics.get("blocked_by_reason", {})),
        equity_before=eq_before,
        equity_after=eq_after,
        eff_clip_shares=eff_clip,
        eff_max_net_shares=eff_max_net,
        sizing_reason=sizing_reason,
    )
    return engine, result


def run_framework_backtest(
    params: StrategyParams,
    *,
    windows: Sequence[MarketWindow] | None = None,
    n_windows: int = 12,
    seed: int = 42,
    base_latency_ms: int = 50,
    cancel_latency_ms: int = 50,
    initial_bankroll_usdc: float = 1000.0,
    output_tearsheet: Path | str | None = None,
    tearsheet_theme: str | None = None,
    catalog_path: Path | str | None = None,
    streaming_path: Path | str | None = None,
    strategy_cls: type | None = None,
    name: str | None = None,
    currency_code: str = "pUSD",
    use_polymarket_fee_model: bool = False,
    export_png: bool = False,
) -> FrameworkBacktestResult:
    """Run an end-to-end NautilusTrader 2.0 backtest with native metrics & tearsheet."""
    resolved_catalog = Path(catalog_path) if catalog_path is not None else None
    resolved_streaming = Path(streaming_path) if streaming_path is not None else None
    if resolved_streaming is not None:
        resolved_streaming.mkdir(parents=True, exist_ok=True)

    if windows is not None:
        window_list = list(windows)
        synthetic_source = False
    elif resolved_catalog is not None:
        window_list = load_catalog_windows(
            resolved_catalog,
            symbol=params.symbol,
            interval_mins=params.interval_mins,
        )
        synthetic_source = False
    else:
        window_list = generate_multi_regime_windows(
            n_windows=n_windows,
            seed=seed,
            interval_mins=params.interval_mins,
            symbol=params.symbol,
            default_sigma_1m_bps=params.default_sigma_1m_bps,
        )
        synthetic_source = True

    rolling_ma: MultiTimeframeMAEngine | None = None
    if params.needs_ma_engine:
        rolling_ma = MultiTimeframeMAEngine.from_params(params)
        if synthetic_source and params.strategy_type == "mtf_sniper" and window_list:
            seed_bars = build_synthetic_sniper_seed_bars(
                cutoff_ns=window_list[0].start_ns,
                end_spot=window_list[0].spot_open,
                seed=seed,
                default_sigma_1m_bps=params.default_sigma_1m_bps,
                max_bars=params.ma_max_bars,
            )
            for tf in ALL_TIMEFRAMES:
                bars = seed_bars.get(tf)
                if bars:
                    rolling_ma.seed_klines(tf, bars, now_ns=window_list[0].start_ns)
            rolling_ma.seed_partial_htf_from_1m(window_list[0].start_ns)

    resolved_strategy_cls = strategy_cls or BuyOnlyFavoriteMMStrategy
    default_run_name = f"{params.symbol}-{params.interval_mins}m-{params.strategy_type}"
    run_name = name or params.strategy_label or default_run_name

    init_eq = float(initial_bankroll_usdc)
    running_eq = init_eq
    running_peak = init_eq
    max_dd_pct = 0.0

    results: list[WindowBacktestResult] = []
    window_end_timestamps_ns: list[int] = []
    orders_frames: list[pd.DataFrame] = []
    fills_frames: list[pd.DataFrame] = []
    positions_frames: list[pd.DataFrame] = []
    total_engine_orders = 0
    total_engine_fills = 0
    total_engine_positions = 0

    last_engine: BacktestEngine | None = None
    try:
        for idx, window in enumerate(window_list):
            if last_engine is not None:
                last_engine.dispose()
                last_engine = None

            engine, win_res = _run_window_engine(
                window,
                params,
                strategy_cls=resolved_strategy_cls,
                cancel_latency_ms=cancel_latency_ms,
                base_latency_ms=base_latency_ms,
                use_polymarket_fee_model=use_polymarket_fee_model,
                ma_engine=rolling_ma,
                bankroll_equity_usdc=running_eq,
                bankroll_peak_equity_usdc=running_peak,
                catalog_path=resolved_catalog,
                streaming_path=resolved_streaming,
            )
            results.append(win_res)
            window_end_timestamps_ns.append(int(window.end_ns))

            orders = list(engine.cache.orders())
            positions = list(engine.cache.positions())
            total_engine_orders += len(orders)
            total_engine_positions += len(positions)
            try:
                o_df = ReportProvider.generate_orders_report(orders)
                f_df = ReportProvider.generate_fills_report(orders)
                p_df = ReportProvider.generate_positions_report(positions)
                orders_frames.append(o_df)
                fills_frames.append(f_df)
                positions_frames.append(p_df)
                total_engine_fills += len(f_df)
            except Exception:
                pass

            running_eq = max(0.0, running_eq + win_res.net_pnl)
            running_peak = max(running_peak, running_eq)
            if running_peak > 1e-9:
                max_dd_pct = max(max_dd_pct, (running_peak - running_eq) / running_peak)

            if idx == len(window_list) - 1:
                last_engine = engine
            else:
                engine.dispose()

        summary = _aggregate_summary(
            name=run_name,
            results=results,
            cancel_latency_ms=cancel_latency_ms,
            base_latency_ms=base_latency_ms,
        )
        summary.initial_bankroll_usdc = init_eq
        summary.final_equity_usdc = running_eq
        summary.peak_equity_usdc = running_peak
        summary.max_drawdown_pct = max_dd_pct

        metrics = analyze_backtest_engine(
            last_engine,
            window_results=results,
            window_timestamps_ns=window_end_timestamps_ns,
            initial_bankroll_usdc=init_eq,
            currency_code=currency_code,
        )
        metrics.orders_count = max(metrics.orders_count, total_engine_orders)
        metrics.fills_count = max(metrics.fills_count, total_engine_fills)
        metrics.positions_count = max(metrics.positions_count, total_engine_positions)
        metrics.orders_report = _concat_reports(orders_frames)
        metrics.fills_report = _concat_reports(fills_frames)
        metrics.positions_report = _concat_reports(positions_frames)
        metrics.run_info["Strategy"] = run_name
        metrics.run_info["Strategy type"] = params.strategy_type
        metrics.run_info["Symbol"] = f"{params.symbol} ({params.interval_mins}m)"
        metrics.run_info["Total orders"] = metrics.orders_count
        metrics.run_info["Total fills"] = metrics.fills_count
        metrics.run_info["Total positions"] = metrics.positions_count

        tearsheet_path: Path | None = None
        png_path: Path | None = None
        if output_tearsheet is not None:
            tearsheet_path = generate_backtest_tearsheet(
                engine=last_engine,
                metrics=metrics,
                output_path=output_tearsheet,
                title=f"Poly-MM NautilusTrader Backtest — {run_name}",
                theme=tearsheet_theme,
                export_png=export_png,
            )
            if tearsheet_path.suffix.lower() == ".png":
                png_path = tearsheet_path
            elif export_png:
                png_path = tearsheet_path.with_suffix(".png")

        return FrameworkBacktestResult(
            summary=summary,
            metrics=metrics,
            tearsheet_path=tearsheet_path,
            png_path=png_path,
            catalog_path=resolved_catalog,
            streaming_path=resolved_streaming,
        )
    finally:
        if last_engine is not None:
            last_engine.dispose()
