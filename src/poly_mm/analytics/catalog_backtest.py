"""Native NautilusTrader 2.0 BacktestEngine runner with PortfolioAnalyzer metrics and tearsheet.

Provides a unified framework entry point (:func:`run_framework_backtest`) that:
- Loads windows from a NautilusTrader :class:`ParquetDataCatalog` (when ``catalog_path``
  is supplied), from the PG ``market_tape`` ledger (when ``pg_dsn`` is supplied),
  or runs on explicit / synthetic multi-regime :class:`MarketWindow` streams.
- Executes genuine :class:`nautilus_trader.backtest.BacktestEngine` instances with
  calibrated Polymarket :class:`DefaultFillModel`, :class:`StaticLatencyModel`,
  :class:`ProbabilityPriceFeeModel`, L1 liquidity consumption, causal pre-window
  warmup (``MultiTimeframeMAEngine`` and ``HarMr1hTracker``), and full ``StrategyRegistry``
  dispatch for all registered strategy types.
- Produces native NautilusTrader :class:`NautilusMetricsReport` metrics via
  ``PortfolioAnalyzer`` and optionally renders the default interactive Plotly HTML
  (and/or Kaleido PNG) tearsheet.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE, PolymarketFeeModel
from nautilus_trader.analysis import ReportProvider
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.config import DataCatalogConfig, StreamingConfig
from nautilus_trader.execution import (
    DefaultFillModel,
    MakerTakerFeeModel,
    ProbabilityPriceFeeModel,
    StaticLatencyModel,
)
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    Money,
    OmsType,
    OrderSide,
    StrategyId,
    TraderId,
)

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
    MarketWindow,
    WindowBacktestResult,
    _aggregate_summary,
    _resolve_window_outcome,
    build_synthetic_sniper_seed_bars,
    generate_multi_regime_windows,
)
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.data.catalog import (
    PolymarketParquetCatalog,
    ingest_pg_tape_to_catalog,
    load_windows_from_catalog,
    load_windows_from_pg_tape,
)
from poly_mm.db import connect as pg_connect
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.ma_regime import ALL_TIMEFRAMES, MultiTimeframeMAEngine, OHLCBar, Timeframe
from poly_mm.strategies.registry import default_registry
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

# Calibrated to real gcp-eu6 Polymarket CLOB execution telemetry (Dec 2026 forensic audit)
DEFAULT_BASE_LATENCY_MS: int = 0
DEFAULT_INSERT_LATENCY_MS: int = 240
DEFAULT_UPDATE_LATENCY_MS: int = 100
DEFAULT_CANCEL_LATENCY_MS: int = 100
DEFAULT_MAKER_FILL_PROB: float = 0.35
DEFAULT_SLIPPAGE_PROB: float = 0.0


@dataclass(slots=True)
class FrameworkBacktestResult:
    """Bundled backtest summary, native NautilusTrader metrics, and tearsheet output."""

    summary: BacktestSummary
    metrics: NautilusMetricsReport
    tearsheet_path: Path | None = None
    png_path: Path | None = None
    catalog_path: Path | None = None
    streaming_path: Path | None = None


def build_polymarket_fill_model(
    *,
    maker_fill_prob: float = DEFAULT_MAKER_FILL_PROB,
    slippage_prob: float = DEFAULT_SLIPPAGE_PROB,
    random_seed: int | None = 42,
) -> DefaultFillModel:
    """Build a calibrated NautilusTrader 2.0 :class:`DefaultFillModel` for Polymarket CLOB."""
    prob_limit = max(0.0, min(1.0, float(maker_fill_prob)))
    prob_slip = max(0.0, min(1.0, float(slippage_prob)))
    return DefaultFillModel(
        prob_fill_on_limit=prob_limit,
        prob_slippage=prob_slip,
        random_seed=random_seed,
    )


def write_windows_to_catalog(
    windows: Sequence[MarketWindow],
    catalog_path: Path | str,
) -> Path:
    """Persist ``MarketWindow`` instruments and ``QuoteTick``s into a ``ParquetDataCatalog``."""
    target = Path(catalog_path)
    cat = PolymarketParquetCatalog(target)
    cat.write_window_dataset(windows)
    return target


def load_catalog_windows(
    catalog_path: Path | str,
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
) -> list[MarketWindow]:
    """Load ``MarketWindow`` objects from a NautilusTrader ``ParquetDataCatalog``."""
    return load_windows_from_catalog(
        catalog_path,
        symbol=symbol,
        interval_mins=interval_mins,
    )


def load_causal_spot_warmup_from_pg(
    dsn: str | None = None,
    *,
    symbol: str = "BTC",
    cutoff_ns: int,
    lookback_hours: float = 48.0,
) -> list[tuple[int, float]]:
    """Load strictly causal (``ts_ns < cutoff_ns``) spot ticks from PG for warmup.

    Combines ``market_tape`` and ``intel_snapshots``, deduplicating by
    timestamp and strictly enforcing ``ts_ns < cutoff_ns`` so zero future data leaks.
    """
    if cutoff_ns <= 0:
        return []

    clean_symbol = symbol.strip().upper().removesuffix("USDT")
    cutoff_ms = int(cutoff_ns // NS_PER_MS)
    start_ms = max(0, cutoff_ms - int(max(1.0, lookback_hours) * 3_600_000))

    conn = pg_connect(dsn)
    conn.row_factory = psycopg.rows.dict_row
    by_ts_ns: dict[int, float] = {}
    try:
        spot_col = "eth_mid" if clean_symbol == "ETH" else "btc_mid"
        rows = conn.execute(
            f"""
            SELECT ts_ms, {spot_col} AS spot_px
            FROM market_tape
            WHERE ts_ms >= %s AND ts_ms < %s
              AND UPPER(symbol) = %s
              AND {spot_col} IS NOT NULL AND {spot_col} > 0
            ORDER BY ts_ms ASC
            """,
            (start_ms, cutoff_ms, clean_symbol),
        ).fetchall()
        for row in rows:
            ts_ns = int(row["ts_ms"]) * NS_PER_MS
            if ts_ns < cutoff_ns:
                by_ts_ns[ts_ns] = float(row["spot_px"])

        rows = conn.execute(
            """
            SELECT ts_ms, spot_close
            FROM intel_snapshots
            WHERE UPPER(symbol) = %s
              AND ts_ms >= %s AND ts_ms < %s
              AND spot_close IS NOT NULL AND spot_close > 0
            ORDER BY ts_ms ASC
            """,
            (clean_symbol, start_ms, cutoff_ms),
        ).fetchall()
        for row in rows:
            ts_ns = int(row["ts_ms"]) * NS_PER_MS
            if ts_ns < cutoff_ns and ts_ns not in by_ts_ns:
                by_ts_ns[ts_ns] = float(row["spot_close"])
    finally:
        conn.close()

    return [(ts, by_ts_ns[ts]) for ts in sorted(by_ts_ns)]


def _needs_har_tracker(params: StrategyParams) -> bool:
    return params.execution_family in (
        "btc_1h_har_mr",
        "btc_5m_preopen_mr",
        "convex_reversal",
        "regime_mm",
        "apex_alpha",
        "multi_horizon_15m",
    ) or (
        params.strategy_type == "almach_btc5m"
        and (
            params.interval_mins >= 60
            or bool((params.almach_btc5m or {}).get("use_har_vol"))
        )
    )


def _resolve_strategy_cls(params: StrategyParams, strategy_cls: type | None) -> type:
    if strategy_cls is not None:
        return strategy_cls
    registry = default_registry()
    if registry.has(params.strategy_type):
        return registry.get(params.strategy_type).strategy_cls
    return BuyOnlyFavoriteMMStrategy


def _feed_causal_ticks_range(
    ticks: Sequence[tuple[int, float]],
    *,
    start_ns_inclusive: int,
    cutoff_ns_exclusive: int,
    ma_engine: MultiTimeframeMAEngine | None,
    har_tracker: HarMr1hTracker | None,
) -> int:
    """Feed sorted ``(ts_ns, price)`` ticks in ``[start_ns, cutoff_ns)`` into trackers."""
    if not ticks or (ma_engine is None and har_tracker is None):
        return 0
    if cutoff_ns_exclusive <= start_ns_inclusive:
        return 0

    timestamps = [t[0] for t in ticks]
    lo = bisect_left(timestamps, start_ns_inclusive)
    fed = 0
    for idx in range(lo, len(ticks)):
        ts_ns, px = ticks[idx]
        if ts_ns >= cutoff_ns_exclusive:
            break
        if px <= 0.0:
            continue
        if ma_engine is not None:
            ma_engine.on_spot_tick(px, ts_ns)
        if har_tracker is not None:
            har_tracker.on_spot_tick(px, ts_ns)
        fed += 1
    return fed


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
    insert_latency_ms: int = DEFAULT_INSERT_LATENCY_MS,
    update_latency_ms: int = DEFAULT_UPDATE_LATENCY_MS,
    fill_model: Any | None = None,
    liquidity_consumption: bool = True,
    use_polymarket_fee_model: bool = False,
    ma_engine: MultiTimeframeMAEngine | None = None,
    har_mr_tracker: HarMr1hTracker | None = None,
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
        insert_latency_nanos=max(0, insert_latency_ms) * NS_PER_MS,
        update_latency_nanos=max(0, update_latency_ms) * NS_PER_MS,
        cancel_latency_nanos=max(0, cancel_latency_ms) * NS_PER_MS,
    )
    max_cap = (
        max(params.max_net_shares, params.dynamic_max_net_shares_cap)
        if params.dynamic_sizing_enabled
        else params.max_net_shares
    )
    starting_usdc = max(50_000.0, max_cap * 20.0)
    poly_venue_kwargs: dict[str, Any] = {
        "venue": POLYMARKET_VENUE,
        "oms_type": OmsType.NETTING,
        "account_type": AccountType.CASH,
        "starting_balances": [Money(starting_usdc, usdc)],
        "fee_model": fee_model,
        "latency_model": latency_model,
        "book_type": BookType.L1_MBP,
        "liquidity_consumption": bool(liquidity_consumption),
    }
    if fill_model is not None:
        poly_venue_kwargs["fill_model"] = fill_model
    engine.add_venue(**poly_venue_kwargs)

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
        har_mr_tracker=har_mr_tracker,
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

    winner, payout_up, payout_dn = _resolve_window_outcome(window)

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
    base_latency_ms: int | None = None,
    insert_latency_ms: int | None = None,
    update_latency_ms: int | None = None,
    cancel_latency_ms: int | None = None,
    latency_ms: int | None = None,
    fill_model: Any | None = None,
    maker_fill_prob: float = DEFAULT_MAKER_FILL_PROB,
    slippage_prob: float = DEFAULT_SLIPPAGE_PROB,
    liquidity_consumption: bool = True,
    initial_bankroll_usdc: float = 1000.0,
    output_tearsheet: Path | str | None = None,
    tearsheet_theme: str | None = None,
    catalog_path: Path | str | None = None,
    pg_dsn: str | None = None,
    pg_strategy_id: str | None = None,
    limit_windows: int | None = None,
    streaming_path: Path | str | None = None,
    strategy_cls: type | None = None,
    name: str | None = None,
    currency_code: str = "pUSD",
    use_polymarket_fee_model: bool = False,
    export_png: bool = False,
    warmup_spot_ticks: Sequence[tuple[int, float]] | None = None,
    warmup_1m_bars: Sequence[Closed1mBar] | None = None,
    ma_seed_bars: dict[Timeframe, Sequence[OHLCBar]] | None = None,
    har_mr_tracker: HarMr1hTracker | None = None,
    ma_engine: MultiTimeframeMAEngine | None = None,
    warmup_lookback_hours: float = 48.0,
) -> FrameworkBacktestResult:
    """Run an end-to-end NautilusTrader 2.0 backtest with native metrics & tearsheet."""
    resolved_catalog = Path(catalog_path) if catalog_path is not None else None
    resolved_streaming = Path(streaming_path) if streaming_path is not None else None
    if resolved_streaming is not None:
        resolved_streaming.mkdir(parents=True, exist_ok=True)

    # Resolve latencies: explicit latency_ms acts as a single knob for backwards-compat tests;
    # otherwise default to realistic gcp-eu6 telemetry (insert=240ms, cancel=100ms).
    if latency_ms is not None:
        eff_base_ms = int(base_latency_ms) if base_latency_ms is not None else 0
        eff_insert_ms = int(insert_latency_ms) if insert_latency_ms is not None else int(latency_ms)
        eff_update_ms = int(update_latency_ms) if update_latency_ms is not None else int(latency_ms)
        eff_cancel_ms = int(cancel_latency_ms) if cancel_latency_ms is not None else int(latency_ms)
    else:
        eff_base_ms = (
            int(base_latency_ms) if base_latency_ms is not None else DEFAULT_BASE_LATENCY_MS
        )
        eff_insert_ms = (
            int(insert_latency_ms)
            if insert_latency_ms is not None
            else DEFAULT_INSERT_LATENCY_MS
        )
        eff_update_ms = (
            int(update_latency_ms)
            if update_latency_ms is not None
            else DEFAULT_UPDATE_LATENCY_MS
        )
        eff_cancel_ms = (
            int(cancel_latency_ms)
            if cancel_latency_ms is not None
            else DEFAULT_CANCEL_LATENCY_MS
        )

    if windows is not None:
        window_list = list(windows)
        synthetic_source = False
    elif pg_dsn is not None:
        window_list = load_windows_from_pg_tape(
            pg_dsn,
            symbol=params.symbol,
            interval_mins=params.interval_mins,
            strategy_id=pg_strategy_id,
            limit_windows=limit_windows,
        )
        synthetic_source = False
    elif resolved_catalog is not None:
        window_list = load_catalog_windows(
            resolved_catalog,
            symbol=params.symbol,
            interval_mins=params.interval_mins,
        )
        if limit_windows is not None:
            window_list = window_list[: max(0, int(limit_windows))]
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

    # Causal pre-window warmup ticks (sorted ascending, strictly < window.start_ns)
    sorted_warmup_ticks: list[tuple[int, float]] = []
    if warmup_spot_ticks is not None:
        sorted_warmup_ticks = sorted(
            ((int(ts), float(px)) for ts, px in warmup_spot_ticks if float(px) > 0.0),
            key=lambda item: item[0],
        )
    elif pg_dsn is not None and window_list:
        sorted_warmup_ticks = load_causal_spot_warmup_from_pg(
            pg_dsn,
            symbol=params.symbol,
            cutoff_ns=window_list[-1].start_ns,
            lookback_hours=warmup_lookback_hours,
        )

    rolling_ma: MultiTimeframeMAEngine | None = ma_engine
    if params.needs_ma_engine and rolling_ma is None:
        rolling_ma = MultiTimeframeMAEngine.from_params(params)

    rolling_har: HarMr1hTracker | None = har_mr_tracker
    if _needs_har_tracker(params) and rolling_har is None:
        rolling_har = HarMr1hTracker()

    if window_list:
        first_start_ns = int(window_list[0].start_ns)
        if rolling_ma is not None:
            if ma_seed_bars is not None:
                for tf in ALL_TIMEFRAMES:
                    bars = ma_seed_bars.get(tf)
                    if bars:
                        rolling_ma.seed_klines(tf, bars, now_ns=first_start_ns)
                rolling_ma.seed_partial_htf_from_1m(first_start_ns)
            elif synthetic_source and params.strategy_type == "mtf_sniper":
                seed_bars = build_synthetic_sniper_seed_bars(
                    cutoff_ns=first_start_ns,
                    end_spot=window_list[0].spot_open,
                    seed=seed,
                    default_sigma_1m_bps=params.default_sigma_1m_bps,
                    max_bars=params.ma_max_bars,
                )
                for tf in ALL_TIMEFRAMES:
                    bars = seed_bars.get(tf)
                    if bars:
                        rolling_ma.seed_klines(tf, bars, now_ns=first_start_ns)
                rolling_ma.seed_partial_htf_from_1m(first_start_ns)

        if rolling_har is not None and warmup_1m_bars:
            rolling_har.seed_closed_1m_bars(warmup_1m_bars, now_ns=first_start_ns)

        # Feed strictly causal (< first_start_ns) spot ticks into both trackers
        if sorted_warmup_ticks:
            _feed_causal_ticks_range(
                sorted_warmup_ticks,
                start_ns_inclusive=0,
                cutoff_ns_exclusive=first_start_ns,
                ma_engine=rolling_ma,
                har_tracker=rolling_har,
            )

    resolved_strategy_cls = _resolve_strategy_cls(params, strategy_cls)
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
    prev_end_ns: int | None = None
    try:
        for idx, window in enumerate(window_list):
            if last_engine is not None:
                last_engine.dispose()
                last_engine = None

            # Feed any causal inter-window gap spot ticks strictly in [prev_end_ns, window.start_ns)
            if (
                prev_end_ns is not None
                and sorted_warmup_ticks
                and window.start_ns > prev_end_ns
            ):
                _feed_causal_ticks_range(
                    sorted_warmup_ticks,
                    start_ns_inclusive=prev_end_ns,
                    cutoff_ns_exclusive=int(window.start_ns),
                    ma_engine=rolling_ma,
                    har_tracker=rolling_har,
                )

            win_fill_model = (
                fill_model
                if fill_model is not None
                else build_polymarket_fill_model(
                    maker_fill_prob=maker_fill_prob,
                    slippage_prob=slippage_prob,
                    random_seed=seed + idx,
                )
            )

            engine, win_res = _run_window_engine(
                window,
                params,
                strategy_cls=resolved_strategy_cls,
                cancel_latency_ms=eff_cancel_ms,
                base_latency_ms=eff_base_ms,
                insert_latency_ms=eff_insert_ms,
                update_latency_ms=eff_update_ms,
                fill_model=win_fill_model,
                liquidity_consumption=liquidity_consumption,
                use_polymarket_fee_model=use_polymarket_fee_model,
                ma_engine=rolling_ma,
                har_mr_tracker=rolling_har,
                bankroll_equity_usdc=running_eq,
                bankroll_peak_equity_usdc=running_peak,
                catalog_path=resolved_catalog,
                streaming_path=resolved_streaming,
            )
            prev_end_ns = int(window.end_ns)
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
            cancel_latency_ms=eff_cancel_ms,
            base_latency_ms=eff_base_ms + eff_insert_ms,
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
        metrics.run_info["Strategy class"] = resolved_strategy_cls.__name__
        metrics.run_info["Symbol"] = f"{params.symbol} ({params.interval_mins}m)"
        metrics.run_info["Insert latency ms"] = eff_insert_ms
        metrics.run_info["Cancel latency ms"] = eff_cancel_ms
        metrics.run_info["Maker fill prob"] = maker_fill_prob if fill_model is None else "custom"
        metrics.run_info["Liquidity consumption"] = bool(liquidity_consumption)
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


__all__ = [
    "DEFAULT_BASE_LATENCY_MS",
    "DEFAULT_CANCEL_LATENCY_MS",
    "DEFAULT_INSERT_LATENCY_MS",
    "DEFAULT_MAKER_FILL_PROB",
    "DEFAULT_SLIPPAGE_PROB",
    "DEFAULT_UPDATE_LATENCY_MS",
    "FrameworkBacktestResult",
    "build_polymarket_fill_model",
    "ingest_pg_tape_to_catalog",
    "load_catalog_windows",
    "load_causal_spot_warmup_from_pg",
    "load_windows_from_catalog",
    "load_windows_from_pg_tape",
    "run_framework_backtest",
    "write_windows_to_catalog",
]
