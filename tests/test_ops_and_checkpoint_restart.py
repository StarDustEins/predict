"""Tests for zero-loss checkpoint restart, drain mode, and ops health/latency/env audit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.model import StrategyId

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.ops.diagnostics import (
    EndpointLatency,
    NetworkLatencyReport,
    collect_server_health,
    evaluate_environment,
)
from poly_mm.ops.lifecycle import (
    clear_drain_sentinel,
    safe_upgrade_restart,
    set_drain_sentinel,
)
from poly_mm.state_machine import BookTop
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext


def _make_live_strategy(
    store: TradeStore,
    *,
    sid: str = "POLY-HAR-BTC60M",
    strategy_type: str = "btc_1h_har_mr",
    interval_mins: int = 60,
    redeem_cb: object | None = None,
) -> BuyOnlyFavoriteMMStrategy:
    params = StrategyParams(
        symbol="BTC",
        interval_mins=interval_mins,
        strategy_type=strategy_type,
        min_order_shares=5.0,
        min_redeem_usdc=1.0,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=params,
        store=store,
        redeem_callback=redeem_cb,  # type: ignore[arg-type]
        strategy_id=StrategyId(sid),
    )
    return BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)


def test_checkpoint_save_and_startup_hydration_prevents_double_entry(pg_dsn: str) -> None:
    """Mid-window restart hydrates inventory, cost basis, and entries_count without double-entry."""
    store1 = TradeStore(pg_dsn)
    try:
        s1 = _make_live_strategy(store1)
        sm1 = s1._create_state_machine(
            condition_id="0x1h_active",
            window_start_ns=1_000_000_000_000,
            window_end_ns=4_600_000_000_000,
        )
        # Simulate a live 16-share fill @ 0.72 on Up
        sm1.up_shares = 16.0
        sm1.up_cost = 16.0 * 0.72
        sm1.taker_fills = 1
        sm1.total_fees = 0.04
        sm1.entries_count = 1
        s1._live_window_cost["0x1h_active"] = 16.0 * 0.72 + 0.04
        s1._live_window_side["0x1h_active"] = "Up"
        ctx1 = _WindowContext(
            condition_id="0x1h_active",
            up_instrument_id=SimpleNamespace(value="UP.POLY"),  # type: ignore[arg-type]
            down_instrument_id=SimpleNamespace(value="DN.POLY"),  # type: ignore[arg-type]
            sm=sm1,
        )
        s1._windows["0x1h_active"] = ctx1

        saved = s1.checkpoint_open_positions()
        assert saved == 1
    finally:
        store1.close(wait_sec=2.0)

    # Boot brand-new strategy instance (simulating instant restart)
    store2 = TradeStore(pg_dsn)
    try:
        s2 = _make_live_strategy(store2)
        assert "0x1h_active" in s2._hydrated_checkpoints

        # Register the same active window -> hydrates automatically
        sm2 = s2._create_state_machine(
            condition_id="0x1h_active",
            window_start_ns=1_000_000_000_000,
            window_end_ns=4_600_000_000_000,
        )
        ctx2 = _WindowContext(
            condition_id="0x1h_active",
            up_instrument_id=SimpleNamespace(value="UP.POLY"),  # type: ignore[arg-type]
            down_instrument_id=SimpleNamespace(value="DN.POLY"),  # type: ignore[arg-type]
            sm=sm2,
        )
        s2._windows["0x1h_active"] = ctx2
        assert s2._hydrate_window_from_checkpoint(ctx2) is True

        assert sm2.up_shares == pytest.approx(16.0)
        assert sm2.dominant_vwap == pytest.approx(0.72, abs=1e-4)
        assert sm2.entries_count >= 1
        assert sm2.sizing_frozen is True
        assert s2._live_window_cost["0x1h_active"] == pytest.approx(16.0 * 0.72 + 0.04)
        assert s2._live_window_side["0x1h_active"] == "Up"

        # Settlement records exact PnL and cleans up once redeemed
        ctx2.resolved_winner = "Up"
        s2._settle_window(ctx2, 4_605_000_000_000)
        assert s2._live_wins == 1
        assert s2._live_cumulative_pnl == pytest.approx(16.0 - (16.0 * 0.72 + 0.04), abs=1e-4)
    finally:
        store2.close(wait_sec=2.0)


def test_expired_checkpoint_enqueues_post_restart_redeem_and_clears_on_confirm(
    pg_dsn: str,
) -> None:
    """Window that expired during restart downtime auto-enqueues Relayer redeem on startup."""
    db_path = pg_dsn
    TradeStore.upsert_open_position_checkpoint(
        db_path,
        strategy_id="POLY-HAR-BTC60M",
        condition_id="0xexpired_during_restart",
        symbol="BTC",
        interval_mins=60,
        window_start_ns=1_000_000_000,
        window_end_ns=2_000_000_000,
        up_shares=16.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=11.5,
        total_fees=0.04,
        side_traded="Up",
    )

    redeem_calls: list[tuple[str, float]] = []
    store = TradeStore(db_path)
    try:
        s = _make_live_strategy(
            store,
            redeem_cb=lambda cid, amt: redeem_calls.append((cid, amt)),
        )
        recovered = s.recover_expired_checkpoints(now_ns=5_000_000_000)
        assert recovered == 1
        assert redeem_calls == [("0xexpired_during_restart", 16.0)]

        # Confirming redemption deletes the checkpoint cleanly
        s.confirm_redeem("0xexpired_during_restart", 16.0)
        assert TradeStore.query_open_position_checkpoints(db_path) == []
    finally:
        store.close(wait_sec=2.0)


def test_drain_mode_blocks_new_build_orders(
    tmp_path: Path,
    pg_dsn: str,
) -> None:
    """Enabling drain mode blocks BUILD orders cleanly via circuit breaker."""
    store = TradeStore(pg_dsn)
    try:
        s = _make_live_strategy(
            store, sid="POLY-PURE-BTC5M-L1", strategy_type="pure_poly", interval_mins=5
        )
        sm = s._create_state_machine(
            condition_id="0xdrain1",
            window_start_ns=0,
            window_end_ns=300_000_000_000,
        )
        ctx = _WindowContext(
            condition_id="0xdrain1",
            up_instrument_id=SimpleNamespace(value="UP.POLY"),  # type: ignore[arg-type]
            down_instrument_id=SimpleNamespace(value="DN.POLY"),  # type: ignore[arg-type]
            sm=sm,
            book_up=BookTop(bid=0.88, ask=0.90),
            book_dn=BookTop(bid=0.09, ask=0.11),
        )
        s._windows["0xdrain1"] = ctx

        s.set_draining(True)
        assert s.is_draining is True
        assert s._check_build_circuit_breakers(ctx, 5.0) is False
        assert ctx.sm.blocked_by_reason.get("draining_upgrade", 0) == 1

        # Drain sentinel helpers work cleanly (file-based API keyed off a directory)
        sentinel = set_drain_sentinel(tmp_path, reason="unit_test")
        assert sentinel.exists()
        assert clear_drain_sentinel(tmp_path) is True
        assert not sentinel.exists()
    finally:
        store.close(wait_sec=2.0)


def test_server_health_and_environment_audit_scoring(pg_dsn: str) -> None:
    """Server health + environment evaluation produces structured grade & score."""
    store = TradeStore(pg_dsn)
    store.close(wait_sec=2.0)

    srv = collect_server_health(dsn=pg_dsn)
    assert srv.cpu_count >= 1
    assert srv.db_exists is True
    assert srv.db_integrity_ok is True
    assert srv.open_checkpoints == 0

    fake_lat = NetworkLatencyReport(
        timestamp_utc="2026-12-07T00:00:00+00:00",
        proxy_url=None,
        clock_skew_ms=12.5,
        clock_source="Binance Spot /time",
        endpoints=[
            EndpointLatency(
                name="Polymarket CLOB /time",
                url="https://clob.polymarket.com/time",
                samples=3,
                successes=3,
                tcp_p50_ms=15.0,
                tls_p50_ms=22.0,
                ttfb_min_ms=35.0,
                ttfb_p50_ms=42.0,
                ttfb_p95_ms=55.0,
                ttfb_max_ms=58.0,
                jitter_ms=13.0,
                http_status=200,
                clock_skew_ms=10.0,
            ),
            EndpointLatency(
                name="Binance Spot /time",
                url="https://api.binance.com/api/v3/time",
                samples=3,
                successes=3,
                tcp_p50_ms=20.0,
                tls_p50_ms=25.0,
                ttfb_min_ms=45.0,
                ttfb_p50_ms=55.0,
                ttfb_p95_ms=70.0,
                ttfb_max_ms=72.0,
                jitter_ms=15.0,
                http_status=200,
                clock_skew_ms=12.5,
            ),
        ],
    )
    audit = evaluate_environment(
        manifest_path="config/research/live_service_btc_hybrid_1h_har.json",
        dsn=pg_dsn,
        latency_report=fake_lat,
        include_latency=False,
    )
    assert 0 <= audit.score <= 100
    assert audit.grade in ("A", "B", "C", "FAIL")
    assert audit.failures == 0
    assert audit.score >= 85


def test_safe_upgrade_restart_preflight_dry_run_mode() -> None:
    """safe_upgrade_restart dry-run validates production manifest cleanly without restarting."""
    res = safe_upgrade_restart(
        manifest_path="config/research/live_service_btc_hybrid_1h_har.json",
        mode="checkpoint",
        execute_restart=False,
    )
    assert res.ok is True
    assert res.dry_run_ok is True
    assert res.active_state == "dry-run-only"


def test_prune_old_telemetry_preserves_fills_and_window_results(pg_dsn: str) -> None:
    """prune_old_telemetry deletes old market_tape/order_events while keeping ledgers intact."""
    import time

    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    now_ms = int(time.time() * 1000)
    old_ms = now_ms - 10 * 86_400_000
    try:
        # Insert 1 old + 1 recent market_tape row
        for ts_ms in (old_ms, now_ms):
            store.record_market_tape(
                ts_ms=ts_ms,
                symbol="BTC",
                interval_mins=5,
                condition_id=f"0xtape_{ts_ms}",
                window_start_sec=0,
                window_end_sec=300,
                t_rel=10.0,
                btc_mid=50000.0,
                eth_mid=None,
                spot_open=50000.0,
                up_bid=0.5,
                up_ask=0.51,
                dn_bid=0.49,
                dn_ask=0.5,
                sigma_1m_bps=5.0,
                p_fair_up=0.5,
                session=None,
                eth_ready=False,
                btc_ret_60s_bps=None,
                eth_ret_60s_bps=None,
                eth_rel_up_bps=None,
                phase="IDLE",
                up_shares=0.0,
                dn_shares=0.0,
                strategy_id="POLY-PURE-BTC5M-L1",
            )
        # Insert 1 window_results row (must NEVER be pruned)
        store.record_window_result(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xkeep_win",
            winner="Up",
            resolution_source="test",
            side_traded="Up",
            spot_open=50000.0,
            spot_close=50100.0,
            up_shares=5.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=4.25,
            total_fees=0.02,
            payout=5.0,
            net_pnl=0.73,
            cumulative_pnl=0.73,
            maker_fills=0,
            taker_fills=1,
            flips=0,
            strategy_id="POLY-PURE-BTC5M-L1",
        )
    finally:
        store.close(wait_sec=2.0)

    res = TradeStore.prune_old_telemetry(db_path, market_tape_days=7, order_events_days=14)
    assert res["tape_deleted"] == 1

    # Verify window_results is 100% preserved
    w, lo, pnl = TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id="POLY-PURE-BTC5M-L1"
    )
    assert (w, lo) == (1, 0)
    assert pnl == pytest.approx(0.73)


def test_active_checkpoints_filter_expired_dust_and_race_free_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_dsn: str
) -> None:
    """Expired dust checkpoints never block drain, and upgrade stops BEFORE clearing drain.flag."""
    import json
    import time

    from poly_mm.ops import lifecycle as lc
    from poly_mm.ops.diagnostics import SystemdStatus

    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    now_ns = int(time.time() * 1_000_000_000)
    try:
        # 1) Expired unmergeable dust (< 1.0sh) -> MUST be ignored by _active_open_checkpoints
        TradeStore.upsert_open_position_checkpoint(
            db_path,
            strategy_id="POLY-ALMACH-BTC5M",
            condition_id="0xdust_expired",
            symbol="BTC",
            interval_mins=5,
            window_start_ns=now_ns - 900_000_000_000,
            window_end_ns=now_ns - 600_000_000_000,
            up_shares=0.87,
            dn_shares=0.0,
            merged_shares=12.4,
            total_cost=20.0,
            total_fees=0.1,
            side_traded="Down",
            pending_redeem_usdc=0.0,
        )
        # 2) Genuinely active live position -> MUST be counted
        TradeStore.upsert_open_position_checkpoint(
            db_path,
            strategy_id="POLY-PURE-BTC15M",
            condition_id="0xactive_15m",
            symbol="BTC",
            interval_mins=15,
            window_start_ns=now_ns - 300_000_000_000,
            window_end_ns=now_ns + 600_000_000_000,
            up_shares=0.0,
            dn_shares=5.1,
            merged_shares=0.0,
            total_cost=4.6,
            total_fees=0.02,
            side_traded="Down",
            pending_redeem_usdc=0.0,
        )
    finally:
        store.close(wait_sec=2.0)

    active = lc._active_open_checkpoints(db_path, now_ns=now_ns)
    assert len(active) == 1
    assert active[0]["condition_id"] == "0xactive_15m"

    # Verify race-free order: drain.flag is PRESENT during systemctl stop, CLEARED before start!
    manifest_path = tmp_path / "manifest.json"
    cfg_src = Path("config/research/btc_15m_pure_poly_live.json").resolve()
    manifest_path.write_text(
        json.dumps(
            {
                "service_name": "test-upgrade",
                "mode": "live",
                "pg_dsn": db_path,
                "strategies": [
                    {
                        "id": "POLY-PURE-BTC15M",
                        "config": str(cfg_src),
                        "mode": "live",
                        "allocated_budget_pct": 0.20,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    events: list[tuple[str, bool]] = []
    sentinel = lc.drain_sentinel_for_manifest(manifest_path)

    def _fake_systemctl(action: str, _svc: str) -> tuple[bool, str]:
        events.append((action, sentinel.exists()))
        return (True, action)

    monkeypatch.setattr(lc, "_run_systemctl", _fake_systemctl)
    monkeypatch.setattr(
        lc,
        "_probe_systemd",
        lambda unit: SystemdStatus(
            available=True,
            unit=unit,
            active_state="active",
            sub_state="running",
            main_pid=99999,
            n_restarts=0,
            recent_error_count=0,
        ),
    )

    res = lc.safe_upgrade_restart(
        manifest_path=manifest_path,
        mode="checkpoint",
        pre_stop_drain_sec=0.05,
        verify_sec=0.01,
        skip_dry_run=True,
        execute_restart=True,
    )
    assert res.ok is True
    assert res.new_pid == 99999
    assert events == [("stop", True), ("start", False)]
    assert not sentinel.exists()


def test_almach_mid_window_checkpoint_hydration_prevents_double_entry(tmp_path: Path) -> None:
    """Hydrating Almach-5m mid-window restores fill bounds, risk cost, and locks mode."""
    import math

    from poly_mm.almach_btc5m import AlmachBtc5mParams, AlmachBtc5mStateMachine
    from poly_mm.pricing import SpotTwapTracker
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

    class _V:
        sigma_1s = 8.0 / 1e4 / math.sqrt(60.0)
        sigma_1m_bps = 8.0

    ws_ns = 1_796_641_200 * 1_000_000_000
    sm = AlmachBtc5mStateMachine(
        condition_id="0xalmach_hydrate",
        window_start_ns=ws_ns,
        window_end_ns=ws_ns + 300_000_000_000,
        params=AlmachBtc5mParams(mode_a_entry_mode="taker_fak", order_size=5.0, max_net_shares=5.0),
        twap_tracker=SpotTwapTracker(window_sec=60.0),
        vol_estimator=_V(),  # type: ignore[arg-type]
    )

    # Lightweight stub strategy to invoke real _hydrate_window_from_checkpoint
    from types import SimpleNamespace

    class _Log:
        def info(self, _msg: str) -> None:
            return None

    strat = SimpleNamespace(
        _hydrated_checkpoints={
            "0xalmach_hydrate": {
                "up_shares": 5.1,
                "dn_shares": 0.0,
                "merged_shares": 0.0,
                "total_cost": 4.45,
                "total_fees": 0.02,
                "maker_fills": 0,
                "taker_fills": 1,
                "flips": 0,
                "tp_cycles": 0,
                "dominant_vwap": 0.87,
                "spot_open": 47_000.0,
                "side_traded": "Up",
            }
        },
        _live_window_cost={},
        _live_window_side={},
        log=_Log(),
        strategy_id=SimpleNamespace(value="POLY-ALMACH-BTC5M"),
    )

    ctx = _WindowContext(
        condition_id="0xalmach_hydrate",
        up_instrument_id=object(),  # type: ignore[arg-type]
        down_instrument_id=object(),  # type: ignore[arg-type]
        sm=sm,
    )
    assert BuyOnlyFavoriteMMStrategy._hydrate_window_from_checkpoint(strat, ctx) is True  # type: ignore[arg-type]
    assert sm.up_shares == pytest.approx(5.1)
    assert sm.up_max_fill_px == pytest.approx(0.87)
    assert sm.risk_increasing_cost_usdc == pytest.approx(4.45)
    assert sm._mode_locked is True
    assert sm.sizing_frozen is True
    assert sm.spot_open == pytest.approx(47_000.0)

