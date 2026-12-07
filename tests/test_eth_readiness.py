"""Deterministic zero-network Phase 1 readiness tests for ETH 5m & multi-asset isolation."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import MakerTakerFeeModel, ProbabilityPriceFeeModel
from nautilus_trader.model import (
    AccountType,
    AssetClass,
    BinaryOption,
    BookType,
    ClientOrderId,
    Currency,
    InstrumentId,
    LiquiditySide,
    Money,
    OmsType,
    OrderSide,
    Price,
    Quantity,
    StrategyId,
    Symbol,
    TraderId,
)
from typer.testing import CliRunner

from poly_mm.backtest import (
    BINANCE_VENUE,
    NS_PER_MS,
    NS_PER_SEC,
    _make_binary_option,
    _make_spot_instrument,
    _poly_quote,
    _spot_quote,
    generate_multi_regime_windows,
    run_backtest,
)
from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.ma_regime import ALL_TIMEFRAMES, TF_DURATION_NS, MultiTimeframeMAEngine
from poly_mm.ma_warmup import _normalize_binance_symbol, parse_binance_klines
from poly_mm.merge_worker import BatchMergeRedeemWorker, RelayerBackend
from poly_mm.state_machine import OrderIntent, WindowStateMachine
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

_REPO_ROOT = Path(__file__).resolve().parent.parent
_W_START = 1_735_689_600 * NS_PER_SEC
_W_END = _W_START + 300 * NS_PER_SEC


def _custom_binary_option(
    condition_id: str,
    token_suffix: str,
    outcome: str,
    *,
    description: str = "",
    info: dict[str, Any] | None = None,
    activation_ns: int = _W_START,
    expiration_ns: int = _W_END,
) -> BinaryOption:
    usdc = Currency.from_str("USDC")
    sym = f"{condition_id}-{token_suffix}"
    return BinaryOption(
        instrument_id=InstrumentId(Symbol(sym), POLYMARKET_VENUE),
        raw_symbol=Symbol(sym),
        asset_class=AssetClass.CRYPTOCURRENCY,
        currency=usdc,
        activation_ns=activation_ns,
        expiration_ns=expiration_ns,
        price_precision=2,
        size_precision=2,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.01"),
        ts_event=0,
        ts_init=0,
        outcome=outcome,
        description=description,
        info=info if info is not None else {"condition_id": condition_id},
    )


def test_matches_symbol_word_boundary_and_slug_prefix() -> None:
    """ETH strategy must reject 'whether'/'method'/'together'/'tether' BTC traps & wrong TFs."""
    assert StrategyParams(symbol="eth").symbol == "ETH"
    assert StrategyParams(symbol="ETHUSDT").symbol == "ETH"
    assert StrategyParams(symbol="btc").symbol == "BTC"
    assert StrategyParams(symbol="BTCUSDT").symbol == "BTC"

    eth_strategy = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=InstrumentId.from_str("ETHUSDT.BINANCE"),
            params=StrategyParams(symbol="ETHUSDT", interval_mins=5),
            strategy_id=StrategyId("POLY-MM-ETH5M"),
        )
    )

    # 1. BTC markets containing "eth" substrings MUST be rejected (with slug AND without slug)
    for trap_word in ("whether", "method", "together", "tether"):
        desc = f"Resolves based on {trap_word} Bitcoin closes up or down in 5m"
        btc_with_slug = _custom_binary_option(
            f"0xbtc_{trap_word}",
            "up",
            "Up",
            description=desc,
            info={
                "condition_id": f"0xbtc_{trap_word}",
                "market_slug": "btc-updown-5m-1735689600",
            },
        )
        btc_no_slug = _custom_binary_option(
            f"0xbtc_noslug_{trap_word}",
            "up",
            "Up",
            description=desc,
            info={"condition_id": f"0xbtc_noslug_{trap_word}"},
        )
        assert eth_strategy._matches_symbol(btc_with_slug) is False
        assert eth_strategy._matches_symbol(btc_no_slug) is False

    # 2. Valid ETH 5m slug & description matches; wrong timeframe (15m) rejected
    eth_5m_slug = _custom_binary_option(
        "0xeth_5m",
        "up",
        "Up",
        description="Bitcoin trap text ignored when slug is authoritative",
        info={"condition_id": "0xeth_5m", "market_slug": "eth-updown-5m-1735689600"},
    )
    eth_desc_only = _custom_binary_option(
        "0xeth_desc",
        "up",
        "Up",
        description="Ethereum Up or Down 5m",
        info={"condition_id": "0xeth_desc"},
    )
    eth_15m_slug = _custom_binary_option(
        "0xeth_15m",
        "up",
        "Up",
        description="Ethereum Up or Down 15m",
        info={"condition_id": "0xeth_15m", "market_slug": "eth-updown-15m-1735689600"},
    )
    assert eth_strategy._matches_symbol(eth_5m_slug) is True
    assert eth_strategy._matches_symbol(eth_desc_only) is True
    assert eth_strategy._matches_symbol(eth_15m_slug) is False


def test_eth_synthetic_backtest_price_scale_and_zero_sells() -> None:
    """ETH synthetic backtest runs at ~$2,500 scale with ETHUSDT.BINANCE and zero SELLs."""
    windows = generate_multi_regime_windows(n_windows=2, seed=42, interval_mins=5, symbol="ETH")
    assert len(windows) == 2
    assert windows[0].spot_instrument.id == InstrumentId.from_str("ETHUSDT.BINANCE")
    assert str(windows[0].up_instrument.info.get("market_slug", "")).startswith("eth-updown-5m-")

    summary = run_backtest(
        StrategyParams(symbol="ETH", interval_mins=5),
        n_windows=8,
        seed=42,
    )
    assert len(summary.windows) == 8
    assert summary.sell_orders_submitted == 0
    assert summary.orders_submitted > 0
    for w in summary.windows:
        assert 1_500.0 <= w.spot_open <= 3_500.0
        assert w.sell_orders_submitted == 0


def test_eth_cli_paper_and_live_dry_run() -> None:
    """CLI paper & live dry-runs for ETH configs succeed with distinct StrategyIds."""
    runner = CliRunner()
    paper_cfg = _REPO_ROOT / "config" / "eth_5m_paper_ma.json"
    live_cfg = _REPO_ROOT / "config" / "eth_5m_36u_ma_merge.json"

    res_paper = runner.invoke(
        app,
        ["paper", "--config", str(paper_cfg), "--dry-run"],
        env={"COLUMNS": "200"},
    )
    assert res_paper.exit_code == 0, res_paper.output
    assert "ETHUSDT.BINANCE" not in res_paper.output
    assert "100% Polymarket-Native" in res_paper.output
    assert "POLY-PAPER-ETH5M" in res_paper.output

    res_live = runner.invoke(
        app,
        ["live", "--config", str(live_cfg), "--dry-run"],
        env={"COLUMNS": "200"},
    )
    assert res_live.exit_code == 0, res_live.output
    assert "ETHUSDT.BINANCE" not in res_live.output
    assert "100% Polymarket-Native" in res_live.output
    assert "POLY-MM-ETH5M" in res_live.output

    # Legacy opt-in --binance-feed still wires ETHUSDT.BINANCE when explicitly requested
    res_live_binance = runner.invoke(
        app,
        ["live", "--config", str(live_cfg), "--binance-feed", "--dry-run"],
        env={"COLUMNS": "200"},
    )
    assert res_live_binance.exit_code == 0, res_live_binance.output
    assert "ETHUSDT.BINANCE" in res_live_binance.output


def test_ma_warmup_eth_symbol_normalization() -> None:
    """ETH symbol normalization and MA warmup produce scale-invariant ATR/wall snapshots."""
    assert _normalize_binance_symbol("ETH") == "ETHUSDT"
    assert _normalize_binance_symbol("eth") == "ETHUSDT"
    assert _normalize_binance_symbol("ETHUSDT") == "ETHUSDT"

    params = StrategyParams(symbol="ETH", interval_mins=5, ma_enabled=True)
    engine = MultiTimeframeMAEngine.from_params(params)

    base_ms = 1_735_689_600_000  # aligned to 1h boundary
    now_ms = base_ms + 400 * 3_600_000

    for tf in ALL_TIMEFRAMES:
        tf_ms = TF_DURATION_NS[tf] // NS_PER_MS
        raw_rows: list[list[Any]] = []
        start_ms = now_ms - 260 * tf_ms
        for i in range(260):
            open_ms = start_ms + i * tf_ms
            close_ms = open_ms + tf_ms - 1
            px = 2_480.0 + (i % 15) * 2.0
            raw_rows.append(
                [
                    open_ms,
                    f"{px:.2f}",
                    f"{px + 3.0:.2f}",
                    f"{px - 3.0:.2f}",
                    f"{px + 1.0:.2f}",
                    "100.0",
                    close_ms,
                ]
            )
        bars = parse_binance_klines(raw_rows, tf, now_ms=now_ms)
        assert len(bars) == 260
        seeded = engine.seed_klines(tf, bars, now_ns=now_ms * NS_PER_MS)
        assert seeded == 260

    snap = engine.snapshot(2_500.0, ts_ns=now_ms * NS_PER_MS)
    assert snap.warm is True
    assert snap.atr_1m > 0.0
    # ETH $6 bar range around $2,500 -> ~24 bps ATR (scale-invariant vs BTC)
    assert 5.0 <= snap.atr_1m_bps <= 60.0
    assert snap.nearest_support_atr is not None or snap.nearest_resistance_atr is not None


def test_storage_query_summary_symbol_filter_and_breakdown(tmp_path: Path) -> None:
    """TradeStore.query_summary filters by symbol and returns accurate by_symbol rollups."""
    db_path = tmp_path / "trades.db"
    store = TradeStore(db_path)

    # BTC LIVE fill + winning window
    store.record_fill(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xBTC1",
        order_id="O-BTC-1",
        outcome="Up",
        side="BUY",
        intent="BUILD_ENTRY",
        liquidity="MAKER",
        qty=5.0,
        price=0.60,
        fee=0.0,
        spot_mid=95_000.0,
    )
    store.record_window_result(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xBTC1",
        winner="Up",
        resolution_source="instrument_close",
        side_traded="Up",
        spot_open=94_900.0,
        spot_close=95_100.0,
        up_shares=5.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=3.00,
        total_fees=0.0,
        payout=5.00,
        net_pnl=2.00,
        cumulative_pnl=2.00,
        maker_fills=1,
        taker_fills=0,
        flips=0,
    )

    # ETH LIVE fill + winning window
    store.record_fill(
        mode="LIVE",
        symbol="ETH",
        interval_mins=5,
        condition_id="0xETH1",
        order_id="O-ETH-1",
        outcome="Down",
        side="BUY",
        intent="BUILD_ENTRY",
        liquidity="MAKER",
        qty=5.0,
        price=0.62,
        fee=0.0,
        spot_mid=2_500.0,
    )
    store.record_window_result(
        mode="LIVE",
        symbol="ETH",
        interval_mins=5,
        condition_id="0xETH1",
        winner="Down",
        resolution_source="instrument_close",
        side_traded="Down",
        spot_open=2_510.0,
        spot_close=2_490.0,
        up_shares=0.0,
        dn_shares=5.0,
        merged_shares=1.0,
        total_cost=3.10,
        total_fees=0.0,
        payout=5.00,
        net_pnl=1.90,
        cumulative_pnl=1.90,
        maker_fills=1,
        taker_fills=0,
        flips=0,
    )
    store.flush()
    store.close()

    eth_only = TradeStore.query_summary(db_path, symbol="ETH")
    assert eth_only["exists"] is True
    assert eth_only["windows"]["traded_windows"] == 1
    assert eth_only["windows"]["total_pnl"] == 1.90
    assert eth_only["fills"]["total_fills"] == 1
    assert len(eth_only["by_symbol"]) == 1
    assert eth_only["by_symbol"][0]["symbol"] == "ETH"

    # Normalized symbol filter ("ethusdt") also works
    eth_usdt = TradeStore.query_summary(db_path, symbol="ethusdt")
    assert eth_usdt["windows"]["total_pnl"] == 1.90

    combined = TradeStore.query_summary(db_path)
    assert combined["windows"]["traded_windows"] == 2
    assert abs(combined["windows"]["total_pnl"] - 3.90) < 1e-9
    by_sym = {row["symbol"]: row for row in combined["by_symbol"]}
    assert set(by_sym.keys()) == {"BTC", "ETH"}
    assert by_sym["BTC"]["total_pnl"] == 2.00
    assert by_sym["BTC"]["total_fills"] == 1
    assert by_sym["ETH"]["total_pnl"] == 1.90
    assert by_sym["ETH"]["total_fills"] == 1

    runner = CliRunner()
    res_all = runner.invoke(app, ["stats", "--db", str(db_path)], env={"COLUMNS": "200"})
    assert res_all.exit_code == 0, res_all.output
    assert "Per-Symbol Breakdown" in res_all.output
    assert "BTC" in res_all.output
    assert "ETH" in res_all.output

    res_eth = runner.invoke(
        app,
        ["stats", "--db", str(db_path), "--symbol", "ETH"],
        env={"COLUMNS": "200"},
    )
    assert res_eth.exit_code == 0, res_eth.output
    assert "+1.90" in res_eth.output
    assert "Per-Symbol Breakdown" not in res_eth.output


async def test_merge_worker_serializes_concurrent_merge_and_redeem() -> None:
    """Unified _relayer_tx_lock must serialize concurrent merge_batch & redeem_batch calls."""

    class _SlowOverlapTrackingBackend(RelayerBackend):
        def __init__(self) -> None:
            self.active_tx_count = 0
            self.max_concurrent_tx = 0

        async def merge_batch(self, requests: dict[str, float]) -> str | None:
            self.active_tx_count += 1
            self.max_concurrent_tx = max(self.max_concurrent_tx, self.active_tx_count)
            try:
                await asyncio.sleep(0.05)
                return "0xmerge_tx"
            finally:
                self.active_tx_count -= 1

        async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
            self.active_tx_count += 1
            self.max_concurrent_tx = max(self.max_concurrent_tx, self.active_tx_count)
            try:
                await asyncio.sleep(0.05)
                return "0xredeem_tx"
            finally:
                self.active_tx_count -= 1

    backend = _SlowOverlapTrackingBackend()
    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=1.0,
        min_redeem_usdc=1.0,
    )
    worker.enqueue_merge("0xmerge_cond", 5.0)
    worker.enqueue_redeem("0xredeem_cond", 5.0)

    merged, redeemed = await asyncio.gather(worker.flush_merges(), worker.flush_redeems())
    assert merged == 1
    assert redeemed == 1
    assert backend.max_concurrent_tx == 1


def test_strategy_live_fill_records_adverse_inflight_before_discard(tmp_path: Path) -> None:
    """Full live fill arriving after pending_cancel must persist adverse_inflight=1."""
    db_path = tmp_path / "live_inflight.db"
    store = TradeStore(db_path)

    spot_id = InstrumentId.from_str("ETHUSDT.BINANCE")
    params = StrategyParams(symbol="ETH", interval_mins=5)
    up_inst = _make_binary_option(
        "0xinflight", "up", "Up", _W_START, _W_END, symbol="ETH", interval_mins=5
    )
    dn_inst = _make_binary_option(
        "0xinflight", "dn", "Down", _W_START, _W_END, symbol="ETH", interval_mins=5
    )

    strategy = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            up_instrument_id=up_inst.id,
            down_instrument_id=dn_inst.id,
            condition_id="0xinflight",
            window_start_ns=_W_START,
            window_end_ns=_W_END,
            params=params,
            store=store,
            strategy_id=StrategyId("POLY-MM-ETH5M"),
        )
    )
    sm = WindowStateMachine(
        condition_id="0xinflight",
        window_start_ns=_W_START,
        window_end_ns=_W_END,
        params=params,
        vol_estimator=strategy._vol_estimator,
        twap_tracker=strategy._spot_twap,
    )
    ctx = _WindowContext(
        condition_id="0xinflight",
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        sm=sm,
    )
    strategy._windows["0xinflight"] = ctx
    strategy._inst_to_window[up_inst.id] = ("0xinflight", "Up")
    strategy._inst_to_window[dn_inst.id] = ("0xinflight", "Down")

    cid = "O-20261206-ETH5M-1"
    ctx.sm.on_order_acked(
        client_order_id=cid,
        outcome="Up",
        price=0.62,
        size=5.0,
        intent=OrderIntent.BUILD,
        ts_ns=_W_START + 15 * NS_PER_SEC,
    )
    strategy._order_to_window[cid] = ("0xinflight", OrderIntent.BUILD)
    strategy._last_spot_mid = 2_505.0

    # Mark order pending cancel, then deliver a full fill for the entire 5.0 qty
    strategy.on_order_pending_cancel(SimpleNamespace(client_order_id=ClientOrderId(cid)))
    assert cid in strategy._pending_cancel_cids

    fill_event = SimpleNamespace(
        client_order_id=ClientOrderId(cid),
        instrument_id=up_inst.id,
        liquidity_side=LiquiditySide.MAKER,
        commission=Money(0.0, Currency.from_str("USDC")),
        ts_event=_W_START + 16 * NS_PER_SEC,
        last_qty=Quantity.from_str("5.00"),
        last_px=Price.from_str("0.62"),
    )
    strategy.on_order_filled(fill_event)

    # Active order was fully filled so cid was cleaned from _pending_cancel_cids
    assert cid not in strategy._pending_cancel_cids
    store.flush()
    store.close()

    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT adverse_inflight, symbol FROM fills WHERE order_id = ?",
            (cid,),
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    assert row[0] == 1
    assert row[1] == "ETH"


def test_two_strategies_distinct_strategy_ids_in_single_engine() -> None:
    """POLY-MM-BTC5M and POLY-MM-ETH5M coexist in one BacktestEngine with strict isolation."""
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-DUAL-001"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdc)],
        fee_model=ProbabilityPriceFeeModel(
            maker_rate=Decimal("0"),
            taker_rate=Decimal("0.05"),
        ),
        book_type=BookType.L1_MBP,
    )

    btc_spot = _make_spot_instrument("BTC")
    eth_spot = _make_spot_instrument("ETH")
    btc_up = _custom_binary_option(
        "0xbtc_dual",
        "up",
        "Up",
        description="Resolves based on whether Bitcoin closes up or down in 5m",
        info={"condition_id": "0xbtc_dual", "market_slug": "btc-updown-5m-1735689600"},
    )
    btc_dn = _custom_binary_option(
        "0xbtc_dual",
        "dn",
        "Down",
        description="Resolves based on whether Bitcoin closes up or down in 5m",
        info={"condition_id": "0xbtc_dual", "market_slug": "btc-updown-5m-1735689600"},
    )
    eth_up = _make_binary_option(
        "0xeth_dual", "up", "Up", _W_START, _W_END, symbol="ETH", interval_mins=5
    )
    eth_dn = _make_binary_option(
        "0xeth_dual", "dn", "Down", _W_START, _W_END, symbol="ETH", interval_mins=5
    )

    for inst in (btc_spot, eth_spot, btc_up, btc_dn, eth_up, eth_dn):
        engine.add_instrument(inst)

    btc_strategy = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=btc_spot.id,
            params=StrategyParams(
                symbol="BTC", interval_mins=5, clip_shares=5.0, max_net_shares=10.0
            ),
            strategy_id=StrategyId("POLY-MM-BTC5M"),
        )
    )
    eth_strategy = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=eth_spot.id,
            params=StrategyParams(
                symbol="ETH", interval_mins=5, clip_shares=5.0, max_net_shares=10.0
            ),
            strategy_id=StrategyId("POLY-MM-ETH5M"),
        )
    )
    engine.add_strategy(btc_strategy)
    engine.add_strategy(eth_strategy)

    # Interleaved BTC + ETH ticks where BTC trends Up and ETH trends Down
    ticks = []
    btc_open = 100_000.0
    eth_open = 2_500.0
    ticks.append(_spot_quote(btc_spot.id, btc_open, _W_START))
    ticks.append(_spot_quote(eth_spot.id, eth_open, _W_START + 5 * NS_PER_MS))
    ticks.append(_poly_quote(btc_up.id, 0.49, 0.51, _W_START + 10 * NS_PER_MS))
    ticks.append(_poly_quote(btc_dn.id, 0.49, 0.51, _W_START + 15 * NS_PER_MS))
    ticks.append(_poly_quote(eth_up.id, 0.49, 0.51, _W_START + 20 * NS_PER_MS))
    ticks.append(_poly_quote(eth_dn.id, 0.49, 0.51, _W_START + 25 * NS_PER_MS))

    for sec in range(2, 120, 2):
        t_ns = _W_START + sec * NS_PER_SEC
        btc_px = btc_open * (1.0 + (sec * 0.45) / 10_000.0)
        eth_px = eth_open * (1.0 - (sec * 0.45) / 10_000.0)
        ticks.append(_spot_quote(btc_spot.id, btc_px, t_ns))
        ticks.append(_spot_quote(eth_spot.id, eth_px, t_ns + 5 * NS_PER_MS))
        ticks.append(_poly_quote(btc_up.id, 0.62, 0.64, t_ns + 10 * NS_PER_MS))
        ticks.append(_poly_quote(btc_dn.id, 0.36, 0.38, t_ns + 15 * NS_PER_MS))
        ticks.append(_poly_quote(eth_up.id, 0.36, 0.38, t_ns + 20 * NS_PER_MS))
        ticks.append(_poly_quote(eth_dn.id, 0.62, 0.64, t_ns + 25 * NS_PER_MS))

    engine.add_data(ticks, sort=True)
    engine.run()

    # Strict window isolation
    assert set(btc_strategy._windows.keys()) == {"0xbtc_dual"}
    assert set(eth_strategy._windows.keys()) == {"0xeth_dual"}

    orders = engine.cache.orders()
    assert sum(1 for o in orders if o.side == OrderSide.SELL) == 0

    btc_orders = [o for o in orders if o.strategy_id == StrategyId("POLY-MM-BTC5M")]
    eth_orders = [o for o in orders if o.strategy_id == StrategyId("POLY-MM-ETH5M")]
    assert len(btc_orders) > 0
    assert len(eth_orders) > 0
    assert all(o.instrument_id in (btc_up.id, btc_dn.id) for o in btc_orders)
    assert all(o.instrument_id in (eth_up.id, eth_dn.id) for o in eth_orders)
