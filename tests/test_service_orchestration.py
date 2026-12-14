"""Tests for Multi-Strategy Parallel Service orchestration, budget isolation & BTC 5m v5 configs."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from typing import Any

import pytest
from nautilus_trader.model import InstrumentId, StrategyId
from typer.testing import CliRunner

import poly_mm
import poly_mm.service as service_mod
from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.ma_regime import (
    ALL_TIMEFRAMES,
    NS_PER_MS,
    TF_DURATION_NS,
    MultiTimeframeMAEngine,
    OHLCBar,
)
from poly_mm.ma_warmup import WarmupReport
from poly_mm.merge_worker import BatchMergeRedeemWorker, DryRunRelayerBackend
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.service import (
    MergeRedeemRouter,
    PaperMonitorSpec,
    ServiceManifest,
    SharedWarmupCoordinator,
    StrategySlotSpec,
    build_multi_strategy_runtime,
    load_service_manifest,
)
from poly_mm.state_machine import WindowStateMachine
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
RESEARCH_DIR = CONFIG_DIR / "research"
LIVE_MULTI_MANIFEST = RESEARCH_DIR / "live_service_btc_multi.json"


def _make_closed_bars(tf: str, count: int, end_ms: int) -> list[OHLCBar]:
    tf_ms = TF_DURATION_NS[tf] // NS_PER_MS
    aligned_end = (end_ms // tf_ms) * tf_ms
    bars: list[OHLCBar] = []
    px = 90_000.0
    for i in range(count):
        open_ms = aligned_end - (count - i) * tf_ms
        close_ms = open_ms + tf_ms
        o = px + (i % 5) * 4.0
        c = o + (8.0 if i % 2 == 0 else -6.0)
        bars.append(
            OHLCBar(
                open_ns=open_ms * NS_PER_MS,
                close_ns=close_ms * NS_PER_MS,
                open=o,
                high=max(o, c) + 12.0,
                low=min(o, c) - 10.0,
                close=c,
            )
        )
    return bars


def test_public_exports_and_new_config_fields() -> None:
    for name in (
        "ServiceManifest",
        "StrategySlotSpec",
        "MergeRedeemRouter",
        "SharedWarmupCoordinator",
        "MultiStrategyRuntime",
        "build_multi_strategy_runtime",
        "load_service_manifest",
    ):
        assert hasattr(poly_mm, name), f"Missing top-level export {name}"

    default_p = StrategyParams()
    assert default_p.strategy_label is None
    assert default_p.allocated_budget_usdc is None
    assert default_p.tp_require_ev_positive is False
    assert default_p.tp_ev_min_edge_cents == pytest.approx(0.005)

    custom_p = StrategyParams(
        strategy_label="v5-Chop",
        allocated_budget_usdc=25.0,
        tp_require_ev_positive=True,
        tp_ev_min_edge_cents=0.01,
    )
    assert custom_p.strategy_label == "v5-Chop"
    assert custom_p.allocated_budget_usdc == pytest.approx(25.0)
    assert custom_p.tp_require_ev_positive is True
    assert custom_p.tp_ev_min_edge_cents == pytest.approx(0.01)

    with pytest.raises(ValueError):
        StrategyParams(allocated_budget_usdc=0.0)
    with pytest.raises(ValueError):
        BuyOnlyMMConfig(
            spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
            allocated_budget_usdc=-5.0,
        )


def test_strategy_label_precedence_live_and_paper(tmp_path: Path) -> None:
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")

    # 1. config.strategy_label wins over params.strategy_label and mtf_sniper default
    s1 = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=StrategyParams(strategy_type="mtf_sniper", strategy_label="ParamLabel"),
            strategy_label="ConfigLabel",
            strategy_id=StrategyId("TEST-LBL-1"),
        )
    )
    assert s1._tg_strategy_label() == "ConfigLabel"

    # 2. params.strategy_label wins over default
    s2 = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=StrategyParams(strategy_label="v5-Chop"),
            strategy_id=StrategyId("TEST-LBL-2"),
        )
    )
    assert s2._tg_strategy_label() == "v5-Chop"

    # 3. mtf_sniper default fallback -> "Sniper"
    s3 = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=StrategyParams(strategy_type="mtf_sniper"),
            strategy_id=StrategyId("TEST-LBL-3"),
        )
    )
    assert s3._tg_strategy_label() == "Sniper"

    # 4. favorite_mm without label -> None
    s4 = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=StrategyParams(),
            strategy_id=StrategyId("TEST-LBL-4"),
        )
    )
    assert s4._tg_strategy_label() is None

    # 5. PaperBuyOnlyMMStrategy preserves label & passes strategy_label into TG window alert
    sent_msgs: list[str] = []

    class _FakeNotifier:
        enabled = True

        def send(self, text: str) -> None:
            sent_msgs.append(text)

        def send_throttled(self, _key: str, text: str, *, min_interval_sec: float = 300.0) -> None:
            _ = min_interval_sec
            sent_msgs.append(text)

        def stop(self, wait_sec: float = 2.0) -> None:
            _ = wait_sec

    paper_strat = PaperBuyOnlyMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=StrategyParams(symbol="BTC", interval_mins=5, strategy_label="v5-Chop"),
            notifier=_FakeNotifier(),
            strategy_id=StrategyId("POLY-PAPER-LBL"),
        ),
        data_dir=tmp_path,
        enable_store=False,
    )
    assert paper_strat._tg_strategy_label() == "v5-Chop"
    sm = WindowStateMachine(
        condition_id="0xPAPER1",
        window_start_ns=1_000_000_000_000,
        window_end_ns=1_300_000_000_000,
        params=paper_strat.params,
    )
    sm.up_shares = 5.0
    sm.up_cost = 3.0
    sm.maker_fills = 1
    ctx = _WindowContext(
        condition_id="0xPAPER1",
        up_instrument_id=InstrumentId.from_str("0xPAPER1-UP.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xPAPER1-DN.POLYMARKET"),
        sm=sm,
        resolved_winner="Up",
    )
    paper_strat._window_cost["0xPAPER1"] = 3.0
    paper_strat._window_side["0xPAPER1"] = "Up"
    paper_strat._settle_window(ctx, 1_301_000_000_000)
    assert sent_msgs
    assert "\n🧩 v5-Chop\n🎯 BTC 5m\n" in sent_msgs[-1]


def test_manifest_load_filtering_and_duplicate_interval_strategy_id_isolation(
    tmp_path: Path,
) -> None:
    manifest_file = tmp_path / "svc_manifest.json"
    manifest_payload = {
        "service_name": "test-dup-svc",
        "mode": "live",
        "db_path": str(tmp_path / "trades.db"),
        "backend": "dry-run",
        "log_level": "INFO",
        "tg_summary_mins": 15,
        "strategies": [
            {
                "label": "v5-A",
                "config": "config/research/btc_5m_v5_live_canary.json",
                "enabled": True,
                "allocated_budget_usdc": 25.0,
            },
            {
                "label": "v5-Disabled",
                "config": "config/btc_15m_mtf_sniper_micro_live.json",
                "enabled": False,
                "allocated_budget_usdc": 10.0,
            },
            {
                "label": "v5-B",
                "config": "config/btc_5m_small.json",
                "enabled": True,
                "allocated_budget_usdc": 30.0,
            },
        ],
    }
    manifest_file.write_text(json.dumps(manifest_payload), encoding="utf-8")

    loaded = load_service_manifest(manifest_file)
    assert loaded.service_name == "test-dup-svc"
    assert len(loaded.strategies) == 3
    assert len(loaded.enabled_strategies) == 2
    assert all(Path(s.config).exists() for s in loaded.enabled_strategies)

    gc.collect()
    runtime = build_multi_strategy_runtime(loaded, dry_run=True)
    try:
        assert len(runtime.strategies) == 2
        sids = [str(s.strategy_id) for s in runtime.strategies]
        assert sids == ["POLY-MM-BTC5M", "POLY-MM-BTC5M-2"]
        assert runtime.strategies[0]._tg_strategy_label() == "v5-A"
        assert runtime.strategies[1]._tg_strategy_label() == "v5-B"
        assert runtime.strategies[0].effective_allocated_budget_usdc() == pytest.approx(25.0)
        assert runtime.strategies[1].effective_allocated_budget_usdc() == pytest.approx(30.0)
        # Zero-Binance default: no Binance spot/cross-asset feeds registered
        assert runtime.use_binance_feed is False
        assert runtime.extra_spot_symbols == ()
    finally:
        runtime.close()

    # Opt-in legacy Binance mode still deduplicates ETH cross-asset from v5-A
    runtime_binance = build_multi_strategy_runtime(loaded, dry_run=True, use_binance_feed=True)
    try:
        assert runtime_binance.use_binance_feed is True
        assert runtime_binance.extra_spot_symbols == ("ETH",)
    finally:
        runtime_binance.close()

    # Duplicate explicit ID must fail loudly
    dup_explicit = ServiceManifest(
        service_name="dup-explicit",
        strategies=[
            StrategySlotSpec(id="SAME-ID", config=str(CONFIG_DIR / "btc_5m_small.json")),
            StrategySlotSpec(id="SAME-ID", config=str(CONFIG_DIR / "btc_5m_small.json")),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate explicit StrategyId"):
        build_multi_strategy_runtime(dup_explicit, dry_run=True)

    # All-disabled manifest must raise
    all_disabled = ServiceManifest(
        service_name="none-enabled",
        strategies=[
            StrategySlotSpec(
                config=str(CONFIG_DIR / "btc_5m_small.json"),
                enabled=False,
            )
        ],
    )
    with pytest.raises(ValueError, match="at least one enabled strategy"):
        build_multi_strategy_runtime(all_disabled, dry_run=True)


def test_strict_allocated_budget_isolation_between_parallel_strategies() -> None:
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")
    p_a = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=5.0,
        max_net_shares=5.0,
        min_free_balance_usdc=0.0,
        max_session_loss_usdc=15.0,
        dynamic_sizing_enabled=False,
    )
    p_b = StrategyParams(
        symbol="BTC",
        interval_mins=15,
        strategy_type="mtf_sniper",
        clip_shares=5.0,
        max_net_shares=5.0,
        min_free_balance_usdc=20.0,
        max_session_loss_usdc=15.0,
        dynamic_sizing_enabled=False,
    )

    strategies: list[BuyOnlyFavoriteMMStrategy] = []
    s_a = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=p_a,
            strategy_label="v5-Chop",
            allocated_budget_usdc=25.0,
            sibling_locked_collateral_fn=lambda: strategies[1].locked_collateral_usdc(),
            sibling_cumulative_pnl_fn=lambda: strategies[1]._live_cumulative_pnl,
            strategy_id=StrategyId("POLY-MM-BTC5M"),
        )
    )
    s_b = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=p_b,
            strategy_label="Sniper-15m",
            allocated_budget_usdc=25.0,
            sibling_locked_collateral_fn=lambda: strategies[0].locked_collateral_usdc(),
            sibling_cumulative_pnl_fn=lambda: strategies[0]._live_cumulative_pnl,
            strategy_id=StrategyId("POLY-SNIPER-BTC15M"),
        )
    )
    strategies.extend([s_a, s_b])

    # Shared wallet starts at $50.00. Strategy A locks $20.00 -> wallet free drops to $30.00.
    s_a._pending_redeem_usdc["0xA1"] = (20.0, 1e18)
    s_a._account_balance_pair = lambda: (30.0, 30.0)  # type: ignore[method-assign]
    s_b._account_balance_pair = lambda: (30.0, 30.0)  # type: ignore[method-assign]

    assert s_a.strategy_available_budget_usdc() == pytest.approx(5.0)
    assert s_b.strategy_available_budget_usdc() == pytest.approx(25.0)
    assert s_a._free_collateral() == pytest.approx(5.0)
    assert s_b._free_collateral() == pytest.approx(25.0)

    eq_a, free_a = s_a._sizing_balances() or (0.0, 0.0)
    eq_b, free_b = s_b._sizing_balances() or (0.0, 0.0)
    assert eq_a == pytest.approx(25.0)
    assert free_a == pytest.approx(5.0)
    assert eq_b == pytest.approx(25.0)
    assert free_b == pytest.approx(25.0)

    ctx_a = _WindowContext(
        condition_id="0xA2",
        up_instrument_id=InstrumentId.from_str("0xA2-UP.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xA2-DN.POLYMARKET"),
        sm=WindowStateMachine("0xA2", 1_000_000, 301_000_000, p_a),
    )
    ctx_b = _WindowContext(
        condition_id="0xB1",
        up_instrument_id=InstrumentId.from_str("0xB1-UP.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xB1-DN.POLYMARKET"),
        sm=WindowStateMachine("0xB1", 1_000_000, 901_000_000, p_b),
    )
    # Strategy A cannot spend $6.00 (only $5.00 budget left), but Strategy B can spend $3.50!
    assert s_a._check_build_circuit_breakers(ctx_a, required_usdc=6.0) is False
    assert ctx_a.sm.blocked_by_reason.get("insufficient_balance", 0) == 1
    assert s_b._check_build_circuit_breakers(ctx_b, required_usdc=3.5) is True

    # Strategy A loses -$10 realized (unlocks its $20) -> A virtual equity=$15, B untouched=$25
    s_a._pending_redeem_usdc.clear()
    s_a._live_cumulative_pnl = -10.0
    s_a._account_balance_pair = lambda: (40.0, 40.0)  # type: ignore[method-assign]
    s_b._account_balance_pair = lambda: (40.0, 40.0)  # type: ignore[method-assign]
    assert s_a._sizing_balances() == pytest.approx((15.0, 15.0))
    assert s_b._sizing_balances() == pytest.approx((25.0, 25.0))
    assert s_a._sizing_cumulative_pnl() == pytest.approx(-10.0)
    assert s_b._sizing_cumulative_pnl() == pytest.approx(0.0)

    # Real wallet shortfall (< allocated budget) still caps Strategy B safely
    s_b._account_balance_pair = lambda: (12.0, 12.0)  # type: ignore[method-assign]
    assert s_b._free_collateral() == pytest.approx(12.0)
    assert s_b._sizing_balances() == pytest.approx((12.0, 12.0))


def test_merge_redeem_router_across_three_strategies() -> None:
    worker = BatchMergeRedeemWorker(backend=DryRunRelayerBackend(), min_merge_shares=1.0)
    calls: dict[int, list[tuple[str, str, float]]] = {0: [], 1: [], 2: []}

    class _FakeStrat:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self._windows: dict[str, Any] = {}
            self._merge_enqueue_acct_free: dict[str, float] = {}
            self._pending_redeem_usdc: dict[str, tuple[float, float]] = {}
            self._redeem_enqueue_acct_free: dict[str, float] = {}

        def confirm_merge(self, cid: str, shares: float) -> None:
            calls[self.idx].append(("merge", cid, shares))

        def confirm_redeem(self, cid: str, usdc: float) -> None:
            calls[self.idx].append(("redeem", cid, usdc))

        def clear_pending_redeem(self, cid: str) -> None:
            calls[self.idx].append(("dropped", cid, 0.0))

    strats = [_FakeStrat(0), _FakeStrat(1), _FakeStrat(2)]
    router = MergeRedeemRouter(worker, strats)  # type: ignore[arg-type]
    router.wire_worker()

    cb_m0 = router.make_merge_callback(0)
    cb_m1 = router.make_merge_callback(1)
    cb_r2 = router.make_redeem_callback(2)
    cb_r1 = router.make_redeem_callback(1)

    cb_m0("0xCID0", 5.0)
    cb_m1("0xCID1", 7.0)
    cb_r2("0xCID2", 4.5)
    cb_r1("0xCID1_DROP", 3.0)

    assert worker.on_merge_confirmed is not None
    assert worker.on_redeem_confirmed is not None
    assert worker.on_redeem_dropped is not None

    worker.on_merge_confirmed("0xCID0", 5.0)
    worker.on_merge_confirmed("0xCID1", 7.0)
    worker.on_redeem_confirmed("0xCID2", 4.5)
    worker.on_redeem_dropped("0xCID1_DROP")

    assert calls[0] == [("merge", "0xCID0", 5.0)]
    assert calls[1] == [("merge", "0xCID1", 7.0), ("dropped", "0xCID1_DROP", 0.0)]
    assert calls[2] == [("redeem", "0xCID2", 4.5)]
    assert "0xCID2" not in router.cid_owner
    assert "0xCID1_DROP" not in router.cid_owner

    # Fallback routing when cid_owner does not contain cid
    strats[2]._windows["0xFALLBACK_M"] = object()
    router.route_merge_confirmed("0xFALLBACK_M", 2.0)
    assert calls[2][-1] == ("merge", "0xFALLBACK_M", 2.0)


def test_shared_warmup_coordinator_deduplicates_per_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = StrategyParams(symbol="BTC", interval_mins=5, ma_enabled=True, chop_regime_enabled=True)
    p2 = StrategyParams(symbol="BTC", interval_mins=15, strategy_type="mtf_sniper")
    p3 = StrategyParams(symbol="BTC", interval_mins=60, strategy_type="mtf_sniper")

    eng1 = MultiTimeframeMAEngine.from_params(p1)
    eng2 = MultiTimeframeMAEngine.from_params(p2)
    eng3 = MultiTimeframeMAEngine.from_params(p3)
    chop1 = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    chop2 = ChopRegimeMonitor(lookback_bars=30, min_bars=10)

    coord = SharedWarmupCoordinator()
    coord.register(p1, ma_engine=eng1, chop_monitor=chop1)
    coord.register(p2, ma_engine=eng2, chop_monitor=chop2)
    coord.register(p3, ma_engine=eng3)

    assert coord.symbols == ("BTC",)
    assert coord.ma_count == 3
    assert coord.chop_count == 2

    now_ms = 1_760_000_000_000
    now_ns = now_ms * NS_PER_MS
    bars_by_tf = {tf: _make_closed_bars(tf, 60, now_ms) for tf in ALL_TIMEFRAMES}
    fetch_calls: list[str] = []

    def _fake_warmup_sync(
        engine: MultiTimeframeMAEngine,
        symbol: str,
        *,
        chop_monitor: ChopRegimeMonitor | None = None,
        **_kwargs: Any,
    ) -> WarmupReport:
        fetch_calls.append(f"sync:{symbol}")
        seeded: dict[str, int] = {}
        for tf in ALL_TIMEFRAMES:
            seeded[tf] = engine.seed_klines(tf, bars_by_tf[tf], now_ns=now_ns)
        engine.seed_partial_htf_from_1m(now_ns)
        if chop_monitor is not None:
            chop_monitor.seed_bars(bars_by_tf["1m"])
        return WarmupReport(
            symbol=f"{symbol}USDT",
            seeded_counts=seeded,
            errors={},
            elapsed_ms=1.0,
            warm=engine.snapshot().warm,
        )

    async def _fake_warmup_async(
        engine: MultiTimeframeMAEngine,
        symbol: str,
        *,
        chop_monitor: ChopRegimeMonitor | None = None,
        **_kwargs: Any,
    ) -> WarmupReport:
        fetch_calls.append(f"async:{symbol}")
        return _fake_warmup_sync(engine, symbol, chop_monitor=chop_monitor)

    monkeypatch.setattr(service_mod, "warmup_ma_engine_sync", _fake_warmup_sync)
    monkeypatch.setattr(service_mod, "warmup_ma_engine_async", _fake_warmup_async)

    reports_sync = coord.warmup_sync(now_ns=now_ns)
    assert fetch_calls == ["sync:BTC"]
    assert reports_sync["BTC"].warm is True
    assert eng1.snapshot().warm is True
    assert eng2.snapshot().warm is True
    assert eng3.snapshot().warm is True
    assert chop1.warm is True
    assert chop2.warm is True

    # Async path also deduplicates to 1 call
    fetch_calls.clear()
    eng_a1 = MultiTimeframeMAEngine.from_params(p1)
    eng_a2 = MultiTimeframeMAEngine.from_params(p2)
    chop_a1 = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    coord_async = SharedWarmupCoordinator()
    coord_async.register(p1, ma_engine=eng_a1, chop_monitor=chop_a1)
    coord_async.register(p2, ma_engine=eng_a2)
    reports_async = asyncio.run(coord_async.warmup_async(now_ns=now_ns))
    assert fetch_calls == ["async:BTC", "sync:BTC"]  # async wrapper delegates once
    assert reports_async["BTC"].warm is True
    assert eng_a1.snapshot().warm is True
    assert eng_a2.snapshot().warm is True
    assert chop_a1.warm is True


def test_btc_5m_v5_research_configs_and_multi_manifest() -> None:
    for name in ("btc_5m_v5_live_canary.json", "btc_5m_v5_candidate.json"):
        p = load_params(RESEARCH_DIR / name)
        assert p.strategy_label == "v5-Chop"
        # Negative-EV TP_LOCK disabled while SL Merge stays active
        assert p.tp_max_opp_price == pytest.approx(0.0)
        assert p.tp_dust_opp_price == pytest.approx(0.0)
        assert p.tp_taker_max_ask == pytest.approx(0.0)
        assert p.soft_sl_loss_cents > 0.0
        assert p.hard_sl_loss_cents > 0.0
        assert p.min_merge_shares > 0.0
        assert p.chop_regime_enabled is True
        assert p.cross_asset_enabled is True

    manifest = load_service_manifest(LIVE_MULTI_MANIFEST)
    assert manifest.mode == "live"
    assert manifest.use_binance_feed is False
    assert manifest.tg_notify_fills is True
    assert manifest.tg_notify_settlements is True
    assert manifest.tg_notify_circuit_breakers is True
    assert manifest.tg_notify_lifecycle is True
    assert manifest.tg_notify_summary is True
    assert manifest.tg_include_paper_monitors is True
    assert manifest.enabled_paper_monitors == []
    assert len(manifest.enabled_strategies) == 5
    ids = [s.id for s in manifest.enabled_strategies]
    labels = [s.label for s in manifest.enabled_strategies]
    modes = [s.mode for s in manifest.enabled_strategies]
    budgets = [s.allocated_budget_usdc for s in manifest.enabled_strategies]
    assert ids == [
        "POLY-PURE-BTC15M",
        "POLY-PURE-BTC5M",
        "POLY-PURE-BTC60M",
        "POLY-PAPER-ETH5M",
        "POLY-PAPER-SOL5M",
    ]
    assert labels == ["Pure-15m", "Pure-5m-FAK", "Pure-1h", "ETH-5m-Paper", "SOL-5m-Paper"]
    assert modes == ["live", "live", "live", "paper", "paper"]
    assert budgets == [pytest.approx(44.0), pytest.approx(16.0), pytest.approx(20.0), None, None]


def test_cli_service_dry_run_live_btc_multi() -> None:
    gc.collect()
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "service",
            "--manifest",
            str(LIVE_MULTI_MANIFEST),
            "--dry-run",
        ],
        env={"COLUMNS": "200"},
    )
    assert result.exit_code == 0, result.output
    out = result.output
    assert "POLY-PURE-BTC15M" in out
    assert "POLY-PURE-BTC5M" in out
    assert "POLY-PURE-BTC60M" in out
    assert "POLY-PAPER-ETH5M" in out
    assert "POLY-PAPER-SOL5M" in out
    assert "Pure-15m" in out
    assert "Pure-5m-FAK" in out
    assert "Pure-1h" in out
    assert "ETH-5m-Paper (ETH 5m, in-process shadow)" in out
    assert "SOL-5m-Paper (SOL 5m, in-process shadow)" in out
    assert "ETHUSDT.BINANCE" not in out
    assert "100% Polymarket-Native" in out
    assert "$44.00" in out
    assert "$16.00" in out
    assert "$20.00" in out
    assert "total=$80.00" in out
    assert "fills=3/5" in out
    assert "settlements=3/5" in out
    assert "paper=on (summary-only)" in out
    assert "cid-routed (5 isolated strategies)" in out


@pytest.mark.parametrize(("ask", "should_enter"), [(0.49, True), (0.50, False)])
def test_convex_ask495_paper_entry_boundary(ask: float, should_enter: bool) -> None:
    from poly_mm.convex_reversal import ConvexReversalStateMachine
    from poly_mm.state_machine import BookTop, PlaceTakerBuy
    from poly_mm.strategies.convex_reversal.ask495 import PaperConvexAsk495Strategy

    manifest = load_service_manifest(RESEARCH_DIR / "paper_service_convex495.json")
    runtime = build_multi_strategy_runtime(manifest, dry_run=True)
    try:
        slot, = runtime.slots
        assert runtime.mode == slot.mode == "paper"
        assert runtime.use_binance_feed and not runtime.include_exec_client
        assert slot.params.strategy_type == "convex_ask495"
        assert str(slot.strategy_id) == "POLY-PAPER-CREV15M495"
        assert isinstance(slot.strategy, PaperConvexAsk495Strategy)
        start = 1_800_000_000_000_000_000
        sm = slot.strategy._create_state_machine(
            condition_id="ask495", window_start_ns=start, window_end_ns=start + 900 * 10**9,
        )
        assert isinstance(sm, ConvexReversalStateMachine)
        assert sm.tracker is slot.strategy._har_mr_tracker
        assert sm.params.entry_max_price == pytest.approx(0.495)
        sm.set_spot_open(100.0)
        sm.on_spot_tick(100.0, start + 180 * 10**9)
        now = start + 190 * 10**9
        sm.on_spot_tick(100.12, now)
        actions = sm.on_book_update(
            now, BookTop(ask - 0.01, ask, 30, 30), BookTop(1 - ask, 1.01 - ask, 30, 30)
        )
        if should_enter:
            buy, = actions
            assert isinstance(buy, PlaceTakerBuy)
            assert (buy.outcome, buy.shares, buy.max_price) == ("Up", 10, 0.51)
        else:
            assert actions == []
    finally:
        runtime.close()


def test_cli_service_dry_run_paper_manifest(tmp_path: Path) -> None:
    gc.collect()
    paper_manifest = tmp_path / "paper_multi.json"
    paper_manifest.write_text(
        json.dumps(
            {
                "service_name": "paper-multi-test",
                "mode": "paper",
                "strategies": [
                    {
                        "id": "POLY-PAPER-BTC5M",
                        "label": "v5-Paper",
                        "config": str(RESEARCH_DIR / "btc_5m_v5_live_canary.json"),
                        "allocated_budget_usdc": 50.0,
                    },
                    {
                        "id": "POLY-PAPER-BTC15M",
                        "label": "Sniper-Paper",
                        "config": str(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json"),
                        "allocated_budget_usdc": 50.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["service", "--manifest", str(paper_manifest), "--dry-run"],
        env={"COLUMNS": "200"},
    )
    assert res.exit_code == 0, res.output
    assert "SandboxExecutionClient" in res.output
    assert "POLY-PAPER-BTC5M" in res.output
    assert "POLY-PAPER-BTC15M" in res.output
    assert "total=$100.00" in res.output


#: DSN that is guaranteed unreachable: simulates a missing/disconnected ledger.
PG_UNREACHABLE_DSN = "postgresql://postgres:poly_mm@127.0.0.1:59999/poly_mm_unreachable"


def test_tg_notification_switches_precedence_and_paper_monitors(
    pg_dsn: str, pg_dsn_factory,
) -> None:
    gc.collect()
    # Create a real temporary paper PG schema to verify read-only paper monitor stats
    paper_dsn = pg_dsn_factory()
    store = TradeStore(paper_dsn)
    store.record_window_result(
        mode="PAPER",
        symbol="ETH",
        interval_mins=5,
        condition_id="0xpaper1",
        winner="Up",
        resolution_source="twap_close",
        side_traded="Up",
        spot_open=3000.0,
        spot_close=3010.0,
        up_shares=5.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=3.0,
        total_fees=0.0,
        payout=5.0,
        net_pnl=2.0,
        cumulative_pnl=2.0,
        maker_fills=1,
        taker_fills=0,
        flips=0,
    )
    store.record_window_result(
        mode="PAPER",
        symbol="ETH",
        interval_mins=5,
        condition_id="0xpaper2",
        winner="Down",
        resolution_source="twap_close",
        side_traded="Up",
        spot_open=3010.0,
        spot_close=3005.0,
        up_shares=5.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=3.5,
        total_fees=0.0,
        payout=0.0,
        net_pnl=-3.5,
        cumulative_pnl=-1.5,
        maker_fills=1,
        taker_fills=0,
        flips=0,
    )

    manifest = ServiceManifest(
        service_name="tg-switch-test",
        mode="live",
        tg_summary_mins=15,
        tg_notify_fills=False,
        tg_notify_settlements=False,
        tg_notify_circuit_breakers=True,
        tg_notify_lifecycle=True,
        tg_notify_summary=True,
        tg_include_paper_monitors=True,
        paper_monitors=[
            PaperMonitorSpec(
                id="POLY-PAPER-ETH5M",
                label="ETH-Paper",
                symbol="ETH",
                interval_mins=5,
                pg_dsn=paper_dsn,
            ),
            PaperMonitorSpec(
                id="POLY-PAPER-MISSING",
                label="Missing-Paper",
                symbol="SOL",
                interval_mins=5,
                pg_dsn=PG_UNREACHABLE_DSN,
                enabled=False,
            ),
        ],
        strategies=[
            StrategySlotSpec(
                id="STRAT-INHERIT",
                label="Inherit",
                config=str(RESEARCH_DIR / "btc_5m_v5_live_canary.json"),
                allocated_budget_usdc=25.0,
            ),
            StrategySlotSpec(
                id="STRAT-OVERRIDE",
                label="Override",
                config=str(CONFIG_DIR / "btc_15m_mtf_sniper_micro_live.json"),
                allocated_budget_usdc=25.0,
                tg_notify_fills=True,
                tg_notify_circuit_breakers=False,
            ),
        ],
    )

    store.flush(timeout_sec=5.0)
    store.close()

    runtime = build_multi_strategy_runtime(manifest, dry_run=True)
    try:
        s0, s1 = runtime.strategies
        # Slot 0 inherits manifest switches (fills=False, settlements=False, cb=True)
        assert s0._tg_fills_enabled() is False
        assert s0._tg_settlements_enabled() is False
        assert s0._tg_circuit_breakers_enabled() is True
        # Slot 1 overrides fills=True and cb=False while inheriting settlements=False
        assert s1._tg_fills_enabled() is True
        assert s1._tg_settlements_enabled() is False
        assert s1._tg_circuit_breakers_enabled() is False

        # Capture emitted lifecycle & summary cards with fake notifier
        sent: list[str] = []

        class _FakeNotifier:
            enabled = True

            def send(self, text: str) -> bool:
                sent.append(text)
                return True

            def send_sync(self, text: str) -> bool:
                sent.append(text)
                return True

        runtime.notifier = _FakeNotifier()  # type: ignore[assignment]
        s0._live_wins = 2
        s0._live_losses = 1
        s0._live_cumulative_pnl = 3.20

        assert runtime._emit_lifecycle_alert("STARTED") is True
        assert runtime._emit_lifecycle_alert("SUMMARY") is True
        assert len(sent) == 2
        assert "🚀 服务启动" in sent[0]
        assert "━━ ⚡ 实盘策略 ━━" in sent[0]
        assert "1️⃣ Inherit · BTC 5m ($25)" in sent[0]
        assert "━━ 📝 模拟纸盘（仅周期）━━" in sent[0]
        assert "1️⃣ ETH-Paper · ETH 5m" in sent[0]
        assert "Missing-Paper" not in sent[0]

        assert "📊 周期汇总" in sent[1]
        assert "💰 实盘累计 +$3.20 · 2W/1L (67%)" in sent[1]
        assert "1️⃣ 🟢 Inherit · BTC 5m ($25)\n   +$3.20 · 2W/1L (67%)" in sent[1]
        assert "💼 纸盘合计 -$1.50 · 1W/1L (50%)" in sent[1]
        assert "1️⃣ 🔴 ETH-Paper · ETH 5m\n   -$1.50 · 1W/1L (50%)" in sent[1]

        # Turning off switches suppresses lifecycle/summary and hides paper monitors
        runtime.tg_include_paper_monitors = False
        assert runtime._emit_lifecycle_alert("SUMMARY") is True
        assert "ETH-Paper" not in sent[-1]
        assert "📊 实盘周期汇总" in sent[-1]

        runtime.tg_notify_summary = False
        runtime.tg_notify_lifecycle = False
        assert runtime._emit_lifecycle_alert("SUMMARY") is False
        assert runtime._emit_lifecycle_alert("STARTED") is False
    finally:
        runtime.close()


def test_cli_paper_tg_summary_only_dry_run() -> None:
    gc.collect()
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "paper",
            "--config",
            str(CONFIG_DIR / "eth_5m_paper_ma.json"),
            "--tg-summary-only",
            "--dry-run",
        ],
        env={"COLUMNS": "200"},
    )
    assert res.exit_code == 0, res.output
    assert "fills=0/1" in res.output
    assert "settlements=0/1" in res.output


def test_allocated_budget_below_wallet_min_free_does_not_false_trip_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """min_free_balance_usdc checks raw wallet free collateral, not isolated strategy budget."""
    p = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        min_free_balance_usdc=18.0,
        max_session_loss_usdc=15.0,
        dynamic_sizing_enabled=False,
        allocated_budget_usdc=25.0,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        allocated_budget_usdc=25.0,
        strategy_id=StrategyId("POLY-MM-BTC5M-CB"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    strat._live_cumulative_pnl = -9.35  # isolated remaining budget = $15.65 < $18.0 wallet floor
    monkeypatch.setattr(strat, "_wallet_free_collateral", lambda: 64.72)

    sm = WindowStateMachine(
        condition_id="0xcb_iso",
        window_start_ns=1_700_000_000 * 1_000_000_000,
        window_end_ns=1_700_000_300 * 1_000_000_000,
        params=p,
    )
    ctx = _WindowContext(
        condition_id="0xcb_iso",
        up_instrument_id=InstrumentId.from_str("0xcb_iso-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xcb_iso-dn.POLYMARKET"),
        sm=sm,
    )

    # Wallet has $64.72 (>= $18 floor) and strategy has $15.65 left (>= $3.50 order) -> ALLOWED
    assert strat._check_build_circuit_breakers(ctx, required_usdc=3.50) is True
    assert ctx.sm.blocked_by_reason.get("circuit_breaker_balance", 0) == 0

    # Order exceeding strategy's remaining isolated budget ($16.00 > $15.65) -> BLOCKED
    assert strat._check_build_circuit_breakers(ctx, required_usdc=16.00) is False
    assert ctx.sm.blocked_by_reason.get("insufficient_balance", 0) == 1

    # Real wallet drops below $18.0 floor -> circuit breaker MUST trip
    monkeypatch.setattr(strat, "_wallet_free_collateral", lambda: 17.50)
    assert strat._check_build_circuit_breakers(ctx, required_usdc=3.50) is False
    assert ctx.sm.blocked_by_reason.get("circuit_breaker_balance", 0) == 1


def test_unified_hybrid_manifest_shadow_paper_isolation_and_h1_no_tp_lock(
    tmp_path: Path,
    pg_dsn: str,
) -> None:
    """Unified 5-slot live service hosts ETH/SOL shadow paper safely with 1h TP_LOCK off."""
    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
    from poly_mm.state_machine import BookTop, OrderIntent, PlaceTakerBuy

    gc.collect()
    hybrid_manifest = load_service_manifest(RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json")
    runtime = build_multi_strategy_runtime(hybrid_manifest, dry_run=True)
    try:
        assert len(runtime.slots) == 27
        assert [s.mode for s in runtime.slots] == (
            ["live"] * 6 + ["paper"] * 21
        )
        assert all(s.spec.risk_group == "low_risk" for s in runtime.slots[:9])
        assert all(s.spec.risk_group == "medium_risk" for s in runtime.slots[9:15])
        assert all(s.spec.risk_group == "low_risk" for s in runtime.slots[15:])
        assert runtime.portfolio_risk.enabled is True
        assert runtime.slots[0].params.strategy_type == "btc_1h_har_mr"
        assert runtime.slots[1].params.strategy_type == "btc_1h_har_mr"
        assert runtime.slots[1].params.interval_mins == 240
        assert runtime.slots[2].params.strategy_type == "convex_reversal"
        assert runtime.slots[3].params.strategy_type == "regime_mm"
        assert runtime.slots[4].params.strategy_type == "convex_reversal"
        assert runtime.slots[5].params.strategy_type == "favorite_mm"
        assert runtime.slots[6].params.strategy_type == "pure_poly"
        assert runtime.slots[6].strategy.use_binance_feed is False
        assert runtime.slots[7].params.strategy_type == "almach_btc5m"
        assert runtime.slots[8].params.strategy_type == "regime_mm"
        assert runtime.slots[9].params.strategy_type == "btc_5m_preopen_mr"
        assert runtime.slots[10].params.strategy_type == "btc_5m_preopen_mr"
        assert [s.params.preopen_mr_5m["signal_version"] for s in runtime.slots[11:15]] == [
            "v2_5m",
            "v2_5m",
            "v2_15m",
            "v2_15m",
        ]
        assert all(s.strategy.use_binance_feed is True for s in runtime.slots[:6])
        assert all(s.strategy.use_binance_feed is True for s in runtime.slots[7:15])
        c1 = runtime.slots[15]
        assert str(c1.strategy_id) == "POLY-PAPER-C1FLB15M"
        assert c1.mode == "paper"
        assert c1.spec.risk_group == "low_risk"
        assert [str(s.strategy_id) for s in runtime.slots[16:]] == [
            "POLY-PAPER-APEX15M",
            "POLY-PAPER-APEX1H",
            "POLY-PAPER-APEX4H",
            "POLY-PAPER-RGMM5M-V2",
            "POLY-PAPER-MH15M",
            "POLY-PAPER-MH15M-SC2",
            "POLY-PAPER-HAR1H-NSS",
            "POLY-PAPER-CREV1H-495",
            "POLY-PAPER-MH15MV2",
            "POLY-PAPER-MH15MSC2V2",
            "POLY-PAPER-CREV15MV2",
        ]
        for apex_slot in runtime.slots[16:19]:
            assert apex_slot.mode == "paper"
            assert apex_slot.params.strategy_type == "apex_alpha"
            assert apex_slot.strategy.use_binance_feed is True
            assert isinstance(apex_slot.strategy, ShadowPaperBuyOnlyMMStrategy)
        v2_slot = runtime.slots[19]
        assert str(v2_slot.strategy_id) == "POLY-PAPER-RGMM5M-V2"
        assert v2_slot.mode == "paper"
        assert v2_slot.params.strategy_type == "regime_mm_v2"
        assert v2_slot.strategy.use_binance_feed is True
        assert isinstance(v2_slot.strategy, ShadowPaperBuyOnlyMMStrategy)
        for mh_slot in runtime.slots[20:22]:
            assert mh_slot.mode == "paper"
            assert mh_slot.params.strategy_type == "multi_horizon_15m"
            assert mh_slot.strategy.use_binance_feed is True
            assert isinstance(mh_slot.strategy, ShadowPaperBuyOnlyMMStrategy)
        assert runtime.slots[22].params.strategy_type == "btc_1h_har_mr"
        assert runtime.slots[22].params.har_mr_1h["skip_settlement_utc_hours"] == []
        assert isinstance(runtime.slots[22].strategy, ShadowPaperBuyOnlyMMStrategy)
        assert runtime.slots[23].params.strategy_type == "convex_reversal"
        assert runtime.slots[23].params.interval_mins == 60
        assert isinstance(runtime.slots[23].strategy, ShadowPaperBuyOnlyMMStrategy)
        assert c1.strategy.use_binance_feed is False
        assert c1.params.strategy_type == "pure_poly"
        assert c1.params.entry_min_price == pytest.approx(0.87)
        assert c1.params.entry_max_price == pytest.approx(0.96)
        assert c1.params.min_open_sec == pytest.approx(235.0)
        assert c1.params.entry_cutoff_sec == pytest.approx(120.0)
        assert c1.params.pure_poly["entry_mode"] == "taker_fak"
        assert c1.params.pure_poly["entry_start_sec"] == pytest.approx(240.0)
        assert c1.params.pure_poly["entry_cutoff_sec"] == pytest.approx(120.0)
        assert c1.params.pure_poly["entry_min_price"] == pytest.approx(0.87)
        assert c1.params.pure_poly["entry_max_price"] == pytest.approx(0.96)
        assert c1.params.pure_poly["min_lead_hold_sec"] == pytest.approx(0.0)
        assert c1.params.pure_poly["max_window_lead_flips"] == 1
        assert c1.params.pure_poly["max_flips"] == 0
        assert c1.params.pure_poly["tp_lock_enabled"] is False
        assert c1.params.pure_poly["sl_enabled"] is False

        # 1h TP_LOCK must be disabled
        assert runtime._h1_tp_lock_enabled() is False
        h1_pure = load_params(RESEARCH_DIR / "btc_1h_pure_poly_canary.json")
        assert h1_pure.pure_poly.get("tp_lock_enabled") is False

        # Verify simulated FAK fill + window settlement records mode='PAPER' in TradeStore
        # and ShadowPaperBuyOnlyMMStrategy NEVER touches live venue or sends real-time TG
        store = TradeStore(pg_dsn)
        eth_p = load_params(RESEARCH_DIR / "eth_5m_pure_taker_paper.json")
        cfg = BuyOnlyMMConfig(
            spot_instrument_id=None,  # type: ignore[arg-type]
            params=eth_p,
            store=store,
            strategy_label="ETH-5m-Paper",
            strategy_id=StrategyId("POLY-PAPER-ETH5M"),
        )
        shadow = ShadowPaperBuyOnlyMMStrategy(
            cfg,
            taker_latency_ms=100,
            use_binance_feed=False,
        )
        assert shadow.config.merge_callback is None
        assert shadow.config.redeem_callback is None
        assert shadow.config.notifier is None
        with pytest.raises(RuntimeError, match="must NEVER submit"):
            shadow.submit_order(object())
        with pytest.raises(RuntimeError, match="must NEVER cancel"):
            shadow.cancel_order(object())
        start_ns = 1_760_000_000 * 1_000_000_000
        end_ns = start_ns + 300 * 1_000_000_000
        sm = shadow._create_state_machine(
            condition_id="0xeth5m",
            window_start_ns=start_ns,
            window_end_ns=end_ns,
        )
        ctx = _WindowContext(
            condition_id="0xeth5m",
            up_instrument_id=InstrumentId.from_str("0xeth5m-up.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str("0xeth5m-dn.POLYMARKET"),
            sm=sm,
            book_up=BookTop(bid=0.90, ask=0.91, bid_size=50.0, ask_size=50.0),
            book_dn=BookTop(bid=0.09, ask=0.10, bid_size=50.0, ask_size=50.0),
        )
        shadow._windows["0xeth5m"] = ctx
        t_order = start_ns + 150 * 1_000_000_000
        shadow._execute_actions(
            ctx,
            [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.93, intent=OrderIntent.BUILD)],
            t_order,
        )
        shadow._step_shadow_orders(t_order + 200 * 1_000_000)
        assert ctx.sm.up_shares == pytest.approx(5.0)
        assert ctx.sm.taker_fills == 1

        shadow._settle_window(ctx, end_ns)
        store.close(wait_sec=2.0)
        assert shadow._live_wins == 1
        assert shadow._live_losses == 0
        assert shadow._live_cumulative_pnl > 0.0
        w, lo, pnl = TradeStore.query_target_stats(
            pg_dsn,
            mode="PAPER",
            symbol="ETH",
            interval_mins=5,
            strategy_id="POLY-PAPER-ETH5M",
        )
        assert (w, lo) == (1, 0)
        assert pnl == pytest.approx(shadow._live_cumulative_pnl)

        # Verify TG command poller replies cleanly with live-only summary & status cards
        poller = runtime.build_command_poller()
        sum_reply = poller.dispatch_command("/summary")
        assert sum_reply is not None
        assert "📊 周期汇总" in sum_reply
        assert "Pure-15m-FLB" in sum_reply
        assert "HAR-MR-1h" in sum_reply
        assert "HAR-MR-4h" in sum_reply
        assert "Almach-5m-Opt" in sum_reply
        assert "PreOpen-MA-BTC5m" in sum_reply
        assert "PreOpen-MA-ETH5m" in sum_reply

        paper_reply = poller.dispatch_command("/纸盘")
        assert paper_reply is not None

        status_reply = poller.dispatch_command("/status")
        assert status_reply is not None
        assert "🔒 1h 锁利：关闭" in status_reply
        assert "6 实盘" in status_reply

        # Regression test: _command_loop MUST run fetch_updates off-thread and
        # handle_updates (PyO3 Strategy access) strictly on the main thread.
        import threading

        seen_threads: dict[str, int] = {}
        main_tid = threading.get_ident()
        fetch_calls = 0

        class _ThreadCheckPoller:
            enabled = True

            def register_menu(self) -> bool:
                return True

            def drain_backlog(self) -> int:
                return 0

            def fetch_updates(self) -> list[dict[str, Any]]:
                nonlocal fetch_calls
                fetch_calls += 1
                seen_threads["fetch"] = threading.get_ident()
                if fetch_calls == 1:
                    return [{"update_id": 1, "message": {"chat": {"id": 1}, "text": "/summary"}}]
                raise asyncio.CancelledError

            def handle_updates(self, updates: list[dict[str, Any]]) -> list[str]:
                assert len(updates) == 1
                seen_threads["handle"] = threading.get_ident()
                return ["OK"]

        runtime.build_command_poller = lambda **_kw: _ThreadCheckPoller()  # type: ignore[method-assign,assignment]

        async def _run_once() -> None:
            with pytest.raises(asyncio.CancelledError):
                await runtime._command_loop()

        asyncio.run(_run_once())
        assert seen_threads["fetch"] != main_tid
        assert seen_threads["handle"] == main_tid
    finally:
        runtime.close()


def test_cli_tg_summary_preview_no_send(pg_dsn: str) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "tg-summary",
            "--manifest",
            str(RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json"),
            "--db-path",
            pg_dsn,
            "--no-send",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "📊 周期汇总" in res.output
    assert "Pure-15m-FLB" in res.output
    assert "HAR-MR-1h" in res.output
    assert "HAR-MR-4h" in res.output
    assert "Almach-5m-Opt" in res.output
    assert "ConvexRev-5m" in res.output
    assert "Regime-MM-5m" in res.output
    assert "ConvexRev-15m" in res.output
    assert "PreOpen-MA-BTC5m" in res.output
    assert "PreOpen-MA-ETH5m" in res.output


def test_cli_start_all_one_click_dry_run_and_paper() -> None:
    """`poly-mm start` launches all 4 low-risk live strategies with zero required flags."""
    gc.collect()
    runner = CliRunner()
    res_live = runner.invoke(app, ["start", "--dry-run"], env={"COLUMNS": "220"})
    assert res_live.exit_code == 0, res_live.output
    assert "All-Strategies Dry-Run" in res_live.output
    assert "27 strategies" in res_live.output
    assert "POLY-HAR-BTC60M:low_risk" in res_live.output
    assert "POLY-HAR-BTC4H:low_risk" in res_live.output
    assert "POLY-LIVE-CREV5M:low_risk" in res_live.output
    assert "POLY-LIVE-RGMM5M:low_risk" in res_live.output
    assert "POLY-LIVE-CREV15M:low_risk" in res_live.output
    assert "POLY-LIVE-CLASSIC5M:low_risk" in res_live.output
    assert "POLY-PURE-BTC15M:low_risk" in res_live.output
    assert "POLY-ALMACH-BTC5M:low_risk" in res_live.output
    assert "POLY-PAPER-RGMM15M:low_risk" in res_live.output
    assert "POLY-PAPER-PO2BTC5M:medium_risk" in res_live.output
    assert "POLY-PAPER-PO3ETH5M:medium_risk" in res_live.output
    assert "POLY-PAPER-V2BTC5M:medium_risk" in res_live.output
    assert "POLY-PAPER-V2ETH5M:medium_risk" in res_live.output
    assert "POLY-PAPER-V2BTC15M:medium_risk" in res_live.output
    assert "POLY-PAPER-V2ETH15M:medium_risk" in res_live.output
    assert "POLY-PAPER-C1FLB15M:low_risk" in res_live.output
    assert "POLY-PAPER-APEX15M:low_risk" in res_live.output
    assert "POLY-PAPER-APEX1H:low_risk" in res_live.output
    assert "POLY-PAPER-APEX4H:low_risk" in res_live.output
    assert "POLY-PAPER-MH15M:low_risk" in res_live.output
    assert "POLY-PAPER-MH15M-SC2:low_risk" in res_live.output
    assert "POLY-PAPER-HAR1H-NSS:low_risk" in res_live.output
    assert "POLY-PAPER-CREV1H-495:low_risk" in res_live.output
    assert "POLY-PAPER-MH15MV2:low_risk" in res_live.output
    assert "POLY-PAPER-MH15MSC2V2:low_risk" in res_live.output
    assert "POLY-PAPER-CREV15MV2:low_risk" in res_live.output

    gc.collect()
    res_paper = runner.invoke(app, ["start", "--paper", "--dry-run"], env={"COLUMNS": "220"})
    assert res_paper.exit_code == 0, res_paper.output
    assert "PAPER, 27 strategies" in res_paper.output
    assert "POLY-PAPER-CREV15MV2:low_risk" in res_paper.output


def test_dynamic_allocated_budget_pct_scaling_and_manifest_guard() -> None:
    """All 6 live slots use dynamic wallet-% allocation (sum=100%) and size cleanly at $94.64+."""
    from pydantic import ValidationError

    from poly_mm.sizing import compute_dynamic_sizing

    manifest = load_service_manifest(RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json")
    live_slots = [s for s in manifest.enabled_strategies if (s.mode or manifest.mode) == "live"]
    pcts = [s.allocated_budget_pct for s in live_slots]
    assert all(p is not None and 0.0 < p <= 1.0 for p in pcts)
    # 70% diversified live deployment + 30% permanent cash reserve
    assert manifest.portfolio_risk.cash_reserve_pct == pytest.approx(0.30)
    assert sum(float(p) for p in pcts if p is not None) == pytest.approx(0.70)

    # Every live strategy must be active (not paused) and bounded in single-bet risk at $90+
    for wallet_eq in (90.0, 94.64, 200.0, 500.0):
        for slot in live_slots:
            params = load_params(RESEARCH_DIR.parent.parent / slot.config)
            pool = wallet_eq * float(slot.allocated_budget_pct or 0.0)
            dec = compute_dynamic_sizing(
                equity_usdc=pool,
                free_usdc=pool,
                peak_equity_usdc=pool,
                params=params,
            )
            assert dec.pause_build is False, f"{slot.id} paused at ${wallet_eq}: {dec.reason}"
            assert dec.clip_shares >= 5.0
            assert dec.max_net_shares >= dec.clip_shares
            est_bet_usdc = dec.clip_shares * params.dynamic_ref_entry_price
            assert est_bet_usdc / wallet_eq <= 0.08, (
                f"{slot.id} single-bet risk {est_bet_usdc / wallet_eq:.1%} > 8% at ${wallet_eq}"
            )

    # Verify live strategy._free_collateral() & _sizing_balances() have zero recursion with pct
    p15 = load_params(RESEARCH_DIR / "btc_15m_pure_poly_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=p15,
        allocated_budget_pct=0.38,
        strategy_id=StrategyId("POLY-PURE-BTC15M-PCT"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)
    strat._account_balance_pair = lambda: (100.0, 100.0)  # type: ignore[method-assign]
    assert strat.effective_allocated_budget_usdc() == pytest.approx(38.0)
    assert strat.strategy_available_budget_usdc() == pytest.approx(38.0)
    assert strat._free_collateral() == pytest.approx(38.0)
    assert strat._sizing_balances() == pytest.approx((38.0, 38.0))

    # Manifest validator rejects live allocated_budget_pct sum > 100%
    with pytest.raises(ValidationError, match="exceeds 100%"):
        ServiceManifest.model_validate(
            {
                "service_name": "bad-pct",
                "mode": "live",
                "strategies": [
                    {
                        "id": "S1",
                        "config": "config/research/btc_15m_pure_poly_live.json",
                        "allocated_budget_pct": 0.60,
                    },
                    {
                        "id": "S2",
                        "config": "config/research/btc_1h_har_mr_taker.json",
                        "allocated_budget_pct": 0.50,
                    },
                ],
            }
        )


def test_crev_v2_shadow_policy_rejects_live_mode() -> None:
    raw = json.loads((RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json").read_text())
    v2 = next(s for s in raw["strategies"] if s["id"] == "POLY-PAPER-CREV15MV2")
    v2["mode"] = "live"
    with pytest.raises(ValueError, match="shadow_taker requires a paper slot"):
        ServiceManifest.model_validate(raw)


@pytest.mark.parametrize("all_paper", [False, True])
@pytest.mark.parametrize("timeout", [False, True])
def test_crev_v2_shadow_isolation_latency_and_limits(all_paper: bool, timeout: bool) -> None:
    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
    from poly_mm.state_machine import BookTop, OrderIntent, PlaceTakerBuy

    manifest = load_service_manifest(RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json")
    if all_paper:
        manifest = manifest.model_copy(update={
            "mode": "paper",
            "strategies": [s.model_copy(update={"mode": "paper"}) for s in manifest.strategies],
        })
    runtime = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        slots = {str(slot.strategy_id): slot for slot in runtime.slots}
        v2 = slots["POLY-PAPER-CREV15MV2"]
        assert v2.mode == "paper" and not v2.demoted_from_live
        assert v2.allocated_budget_pct is None and v2.allocated_budget_usdc is None
        if not all_paper:
            assert slots["POLY-LIVE-CREV15M"].mode == "live"
            assert "ConvexRev-15m-V2" in runtime.build_paper_card()
            assert slots["POLY-PAPER-CREV1H-495"].strategy._taker_latency_ns == 400_000_000
        shadow = v2.strategy
        assert isinstance(shadow, ShadowPaperBuyOnlyMMStrategy)
        assert shadow.use_binance_feed and shadow._virtual_bankroll_usdc == 350
        assert shadow.config.merge_callback is shadow.config.redeem_callback is None
        with pytest.raises(RuntimeError, match="must NEVER submit"):
            shadow.submit_order(object())
        start = 1_765_000_200_000_000_000
        sm = shadow._create_state_machine(
            condition_id="v2", window_start_ns=start, window_end_ns=start + 900_000_000_000
        )
        assert sm.params.first_signal_filter.max_l1_age_ms == 1000
        t = start + 160_000_000_000
        assert shadow._shadow_cash_veto(t, 3.51) == "shadow_order_limit"
        shadow._provisional_volume_usdc = 10.0
        assert shadow._shadow_cash_veto(t, 2) == "shadow_daily_limit"
        shadow._provisional_volume_usdc = 0
        shadow._live_cumulative_pnl = -41
        assert shadow._shadow_cash_veto(t + 86_400_000_000_000, 2) == "shadow_drawdown_limit"
        shadow._live_cumulative_pnl = 0
        ctx = _WindowContext(
            condition_id="v2",
            up_instrument_id=InstrumentId.from_str("v2-up.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str("v2-dn.POLYMARKET"),
            sm=sm,
            book_up=BookTop(0.26, 0.28, 10, 2.5),
            book_dn=BookTop(0.72, 0.74, 10, 10),
            last_poly_quote_ns=t,
        )
        shadow._windows["v2"] = ctx
        act = PlaceTakerBuy(outcome="Up", shares=6, max_price=0.32, intent=OrderIntent.BUILD)
        shadow._execute_actions(ctx, [act], t)
        ctx.last_up_quote_ns = ctx.last_poly_quote_ns = t + 1_999_000_000
        shadow._step_shadow_orders(ctx.last_poly_quote_ns)
        assert sm.up_shares == 0 and len(shadow._shadow_orders) == 1
        ctx.last_dn_quote_ns = ctx.last_poly_quote_ns = t + 2_000_000_000
        shadow._step_shadow_orders(ctx.last_poly_quote_ns)
        assert sm.up_shares == 0 and len(shadow._shadow_orders) == 1
        if timeout:
            shadow._step_shadow_orders(t + 3_500_000_000)
            assert sm.up_shares == 0 and not shadow._shadow_orders
            assert shadow._shadow_stale_book_rejects == 1
            return
        ctx.last_up_quote_ns = ctx.last_poly_quote_ns
        shadow._step_shadow_orders(ctx.last_poly_quote_ns)
        assert sm.up_shares == 2.5 and not shadow._shadow_orders
        assert sm.total_fees == pytest.approx(2.5 * 0.05 * 0.28 * 0.72)
        assert shadow._shadow_partial_taker_fills == 1
    finally:
        runtime.close()
