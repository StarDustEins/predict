"""Deterministic unit tests for the @sharpe-shooter Split + Sell-Only Maker engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from poly_mm.sharpe_shooter import (
    DOWN,
    UP,
    BookTop,
    CancelAction,
    LatencyGuard,
    PlaceSellAction,
    RestingAskOrder,
    SharpeShooterConfig,
    SharpeShooterWindowSM,
    SpotTwapTracker,
    format_pnl_tg_message,
)


def _warm_tracker(
    ws: int, end_sec: int | None = None, base_px: float = 100_000.0
) -> SpotTwapTracker:
    tr = SpotTwapTracker(default_sigma=0.00012, min_sigma=0.00005, max_sigma=0.001)
    stop = ws if end_sec is None else end_sec
    pairs = [(t, base_px + (2.0 if t % 2 == 0 else -2.0)) for t in range(ws - 1000, stop)]
    tr.seed_second_prices(pairs)
    return tr


def _make_sm(ws: int = 1_800_000_000, **overrides) -> SharpeShooterWindowSM:
    cfg = SharpeShooterConfig(**overrides)
    cfg.validate()
    sm = SharpeShooterWindowSM(
        slug=f"btc-updown-5m-{ws}",
        condition_id="0x" + "ab" * 32,
        window_start_sec=ws,
        up_token_id="tok_up",
        down_token_id="tok_dn",
        config=cfg,
    )
    sm.on_split_confirmed(cfg.split_usdc, tx_hash="0xsplit")
    return sm


def test_config_loads_5usd_live_json():
    cfg = SharpeShooterConfig.from_json(
        Path("config/research/btc_5m_sharpe_shooter_live_5usd.json")
    )
    assert cfg.split_usdc == 5.0
    assert cfg.effective_max_window_loss_usdc == 5.0
    assert cfg.quote_shares == 5.0
    assert cfg.preopen_enabled and cfg.low_wing_enabled and cfg.high_wing_enabled
    assert cfg.dry_run is False


def test_pricing_preopen_intraday_and_closing_twap():
    ws = 1_800_000_000
    tr = _warm_tracker(ws, end_sec=ws - 10, base_px=100_000.0)

    # Before opening TWAP (-90s) -> exact 0.50
    f_early = tr.compute_fair(now_ts=ws - 90.0, window_start_sec=ws)
    assert f_early is not None
    assert f_early.fair_up == pytest.approx(0.5, abs=1e-6)

    # During opening TWAP (-10s), BTC jumps +$100 above observed opening mean -> Up > 0.50
    tr.on_tick(ws - 10.0, 100_100.0)
    f_pre = tr.compute_fair(now_ts=ws - 10.0, window_start_sec=ws)
    assert f_pre is not None
    assert f_pre.fair_up > 0.55
    assert f_pre.t_eff_sec == pytest.approx(280.0 - (50.0**3) / 10800.0, abs=0.1)

    # Finish opening TWAP [ws-10..ws)
    for t in range(ws - 9, ws):
        tr.on_tick(float(t), 100_000.0)

    # Intraday (t=+120s), BTC up +$200 -> strong Up favorite, T_eff = 260 - 120 = 140
    tr.on_tick(ws + 120.0, 100_200.0)
    f_mid = tr.compute_fair(now_ts=ws + 120.0, window_start_sec=ws)
    assert f_mid is not None
    assert f_mid.fair_up > 0.80
    assert f_mid.t_eff_sec == pytest.approx(140.0, abs=0.1)

    # Closing TWAP (t=+285s, R=15s): T_eff = 15^3 / 10800 = 0.3125s -> near-certainty!
    for t in range(ws + 240, ws + 286):
        tr.on_tick(float(t), 100_200.0)
    f_end = tr.compute_fair(now_ts=ws + 285.0, window_start_sec=ws)
    assert f_end is not None
    assert f_end.t_eff_sec == pytest.approx((15.0**3) / 10800.0, abs=0.05)
    assert f_end.fair_up > 0.999


def test_hard_15pct_risk_cap_on_5000_split():
    sm = _make_sm(
        split_usdc=5000.0, max_risk_pct=0.15, max_window_loss_usdc=None, quote_shares=5000.0
    )
    assert sm.config.effective_max_window_loss_usdc == pytest.approx(750.0)

    # At p=0.05 (risk=0.95/sh), max sellable = floor(750 / 0.95) = 789.47
    assert sm.max_sellable_shares(DOWN, 0.05) == pytest.approx(789.47, abs=0.01)
    # At p=0.95 (risk=0.05/sh), risk budget allows 15,000 sh -> capped by 5,000 split inventory!
    assert sm.max_sellable_shares(UP, 0.95) == pytest.approx(5000.0, abs=0.01)

    # Fill 789.47 Down @ 0.05 -> worst_case_loss(DOWN) = $750.00 -> no more Down sells!
    sm.on_fill(side_idx=DOWN, order_id=None, filled_delta=789.47, price=0.05)
    assert sm.worst_case_loss(DOWN) == pytest.approx(750.0, abs=0.02)
    assert sm.max_sellable_shares(DOWN, 0.05) == 0.0

    # Settlement reconciliation: if Up wins, we keep $39.4735; if Down wins, we lose $750.00
    assert sm.settle(UP) == pytest.approx(789.47 * 0.05, abs=0.01)
    assert sm.settle(DOWN) == pytest.approx(789.47 * 0.05 - 789.47, abs=0.01)


def test_5usd_canary_quotes_full_wings_and_skips_mid_and_open_cliff():
    ws = 1_800_000_000
    sm = _make_sm(ws=ws, split_usdc=5.0, max_window_loss_usdc=5.0, quote_shares=5.0)
    tr = _warm_tracker(ws, base_px=100_000.0)

    # 1. Pre-open (t=-20s): fair ~0.50, BestAsk=0.52 (+2c edge) -> quotes BOTH Up & Down!
    now = ws - 20.0
    tr.on_tick(now, 100_000.0)
    fair = tr.compute_fair(now_ts=now, window_start_sec=ws)
    books = (BookTop(0.50, 0.52, now), BookTop(0.50, 0.52, now))
    acts = sm.evaluate(now_ts=now, books=books, fair=fair)
    assert len(acts) == 2
    assert all(
        isinstance(a, PlaceSellAction)
        and a.phase == "preopen"
        and a.size == 5.0
        and a.price == 0.52
        for a in acts
    )

    # 2. Open toxicity cliff (t=+2s): ZERO new quotes!
    now = ws + 2.0
    tr.on_tick(now, 100_000.0)
    fair = tr.compute_fair(now_ts=now, window_start_sec=ws)
    acts = sm.evaluate(
        now_ts=now, books=(BookTop(0.08, 0.10, now), BookTop(0.90, 0.92, now)), fair=fair
    )
    assert acts == []

    # 3. Intraday mid toxic zone (p=0.55 / 0.45): ZERO quotes!
    now = ws + 60.0
    tr.on_tick(now, 100_000.0)
    fair = tr.compute_fair(now_ts=now, window_start_sec=ws)
    acts = sm.evaluate(
        now_ts=now, books=(BookTop(0.53, 0.55, now), BookTop(0.45, 0.47, now)), fair=fair
    )
    assert acts == []

    # 4. Intraday Low Wing (Down=0.08 vs fair_down~0.03) + High Wing (Up=0.98 vs fair_up~0.97)
    now = ws + 180.0
    tr.on_tick(now, 100_250.0)
    fair = tr.compute_fair(now_ts=now, window_start_sec=ws)
    assert fair is not None and fair.fair_down < 0.05 and fair.fair_up > 0.95
    # Down ask=0.08 (> fair_down + 1c), Up ask=0.98 (if >= fair_up + 1c)
    books = (BookTop(0.96, 0.98, now), BookTop(0.06, 0.08, now))
    acts = sm.evaluate(now_ts=now, books=books, fair=fair)
    dn_acts = [a for a in acts if isinstance(a, PlaceSellAction) and a.side_idx == DOWN]
    assert len(dn_acts) == 1
    assert dn_acts[0].phase == "low_flb"
    assert dn_acts[0].price == 0.08
    assert dn_acts[0].size == 5.0


def test_emergency_spot_shock_and_fair_breach_cancel():
    ws = 1_800_000_000
    sm = _make_sm(
        ws=ws, split_usdc=5.0, max_window_loss_usdc=5.0, quote_shares=5.0, spot_shock_cancel_bps=2.5
    )
    tr = _warm_tracker(ws, base_px=100_000.0)

    now = ws + 120.0
    tr.on_tick(now - 1.5, 100_200.0)
    tr.on_tick(now, 100_200.0)
    # Rest a Down SELL order @ 0.12
    sm.on_order_placed(
        RestingAskOrder(
            order_id="ord-dn-1",
            side_idx=DOWN,
            token_id="tok_dn",
            price=0.12,
            original_size=5.0,
            placed_ts=now,
        )
    )

    # Favorable spot jump (+5bp Up -> helps Down seller): must NOT cancel for spot shock!
    now2 = now + 0.2
    tr.on_tick(now2, 100_250.0)
    fair2 = tr.compute_fair(now_ts=now2, window_start_sec=ws)
    acts2 = sm.evaluate(
        now_ts=now2, books=(BookTop(0.92, 0.94, now2), BookTop(0.10, 0.12, now2)), fair=fair2
    )
    assert not any(isinstance(a, CancelAction) and a.reason.startswith("spot_shock") for a in acts2)

    # Adverse spot drop (-4bp Down -> hurts Down seller): MUST cancel immediately!
    now3 = now2 + 0.1
    tr.on_tick(now3, 100_160.0)
    fair3 = tr.compute_fair(now_ts=now3, window_start_sec=ws)
    acts3 = sm.evaluate(
        now_ts=now3, books=(BookTop(0.86, 0.88, now3), BookTop(0.10, 0.12, now3)), fair=fair3
    )
    assert len(acts3) == 1
    assert isinstance(acts3[0], CancelAction)
    assert acts3[0].order_id == "ord-dn-1"
    assert acts3[0].reason.startswith("spot_shock")

    # Cutoff cancel at t=290s
    sm.on_order_closed(DOWN, "ord-dn-1")
    sm.on_order_placed(
        RestingAskOrder(
            order_id="ord-up-2",
            side_idx=UP,
            token_id="tok_up",
            price=0.98,
            original_size=5.0,
            placed_ts=ws + 280.0,
        )
    )
    acts_cut = sm.evaluate(
        now_ts=ws + 290.5,
        books=(BookTop(0.96, 0.98, ws + 290.5), BookTop(0.01, 0.02, ws + 290.5)),
        fair=fair3,
    )
    assert len(acts_cut) == 1
    assert isinstance(acts_cut[0], CancelAction) and acts_cut[0].reason == "cutoff"


def test_config_loads_20usd_and_80usd_live_json():
    cfg20 = SharpeShooterConfig.from_json(
        Path("config/research/btc_5m_sharpe_shooter_live_20usd.json")
    )
    assert cfg20.split_usdc == 10.0
    assert cfg20.max_concurrent_splits == 2
    assert cfg20.max_daily_loss_usdc == 20.0
    assert cfg20.latency_guard_enabled is True
    assert cfg20.tg_pnl_only is True

    cfg80 = SharpeShooterConfig.from_json(
        Path("config/research/btc_5m_sharpe_shooter_live_80usd.json")
    )
    assert cfg80.split_usdc == 40.0
    assert cfg80.max_concurrent_splits == 2
    assert cfg80.quote_shares == 5.0
    assert cfg80.preopen_max_imbalance_shares == 5.0
    assert cfg80.high_wing_enabled is False
    assert cfg80.effective_max_window_loss_usdc == 12.0
    assert cfg80.max_daily_loss_usdc == 25.0
    assert cfg80.low_max_price == 0.18
    assert cfg80.low_min_edge_cents == 2.5
    assert cfg80.low_wing_cutoff_sec == 210.0
    assert cfg80.reprice_hysteresis_ticks == 2
    assert cfg80.reprice_min_age_sec == 1.5
    assert cfg80.fair_jump_cancel_cents == 1.5
    assert cfg80.latency_spike_exec_ms == 800.0
    assert cfg80.latency_guard_enabled is True
    assert cfg80.tg_pnl_only is True


def test_latency_guard_pause_and_hysteresis_resume():
    g = LatencyGuard(
        pause_clob_ms=120.0,
        resume_clob_ms=80.0,
        pause_cancel_ms=250.0,
        consecutive_bad=2,
        consecutive_ok=3,
        pause_min_sec=30.0,
    )
    # 1 bad probe is not enough
    assert g.on_probe(1000.0, 150.0) is None
    assert not g.paused
    # 2nd consecutive bad probe triggers pause
    tr = g.on_probe(1010.0, 180.0)
    assert tr is not None and tr.startswith("paused:")
    assert g.paused

    # Clean probes before 30s min cooldown must NOT resume yet
    assert g.on_probe(1020.0, 35.0) is None
    assert g.on_probe(1025.0, 35.0) is None
    assert g.on_probe(1030.0, 35.0) is None
    assert g.paused

    # Once >= 30s elapsed with >=3 ok probes, auto-resumes!
    tr_res = g.on_probe(1041.0, 32.0)
    assert tr_res is not None and tr_res.startswith("resumed:")
    assert not g.paused

    # Rolling cancel_ms P50 > 250ms triggers pause on 3rd sample
    assert g.on_exec_latency(1050.0, "cancel", 280.0) is None
    assert g.on_exec_latency(1051.0, "cancel", 310.0) is None
    tr_c = g.on_exec_latency(1052.0, "cancel", 290.0)
    assert tr_c is not None and "cancel_p50" in tr_c
    assert g.paused


def test_format_pnl_tg_message():
    msg = format_pnl_tg_message(
        window_end_sec=1797123900,  # 2026-12-13 01:05 UTC = 09:05 BJT
        winner_name="Down",
        window_pnl=2.10,
        daily_pnl=2.25,
        daily_wins=3,
        daily_losses=1,
        total_pnl=1.80,
        free_usdc=95.07,
        tz_offset_hours=8,
    )
    lines = msg.splitlines()
    assert len(lines) == 3
    assert lines[0] == "🟢 +2.10U | BTC-5m 09:05 (Down胜)"
    assert lines[1] == "今日: +2.25U (3胜1负 · 75%)"
    assert lines[2] == "累计: +1.80U | 可用: 95.07U"


def test_persisted_splits_preserve_old_split_size_on_config_upgrade(tmp_path):
    import json

    from poly_mm.sharpe_shooter.engine import SharpeShooterLiveEngine

    events_path = tmp_path / "events.jsonl"
    rows = [
        {"event": "split", "slug": "btc-updown-5m-100", "usdc": 5.0},
        {"event": "fill", "slug": "btc-updown-5m-100", "side": "Up", "usdc": 2.60},
        # Second window was split at $5 before upgrading config to $10, no fills yet
        {"event": "split", "slug": "btc-updown-5m-400", "usdc": 5.0},
        # Re-split preserves the full sale and split history
        {"event": "split", "slug": "btc-updown-5m-100", "usdc": 10.0},
        {"event": "fill", "slug": "btc-updown-5m-100", "side": "Down", "usdc": 0.45},
    ]
    events_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = SharpeShooterConfig(
        split_usdc=10.0,
        max_window_loss_usdc=8.0,
        max_daily_loss_usdc=20.0,
        data_dir=str(tmp_path),
        dry_run=True,
    )
    eng = SharpeShooterLiveEngine(cfg)
    assert eng._persisted_splits["btc-updown-5m-400"] == 5.0
    assert eng._persisted_proceeds["btc-updown-5m-400"] == (0.0, 0.0, 0)
    assert eng._persisted_splits["btc-updown-5m-100"] == 15.0
    assert eng._persisted_proceeds["btc-updown-5m-100"] == (2.60, 0.45, 2)

    # Also verify latency transition journaling has no duplicate `reason` kwarg collision
    import asyncio

    asyncio.run(eng._handle_latency_transition("paused:place_p50=474ms > 450ms", 1000.0))
    asyncio.run(eng._handle_latency_transition("resumed:clob_probe=40ms (3x ok)", 1040.0))
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-2])["event"] == "latency_pause"
    assert json.loads(lines[-1])["event"] == "latency_resume"


def test_p0_p1_low_wing_cutoff_fair_jump_anti_pingpong_and_spike_guard():
    from poly_mm.sharpe_shooter.pricing import FairSnapshot

    ws = 1_800_000_000
    sm = _make_sm(
        ws=ws,
        split_usdc=40.0,
        max_window_loss_usdc=12.0,
        quote_shares=10.0,
        low_max_price=0.18,
        low_min_edge_cents=2.5,
        low_wing_cutoff_sec=210.0,
        reprice_hysteresis_ticks=2,
        reprice_min_age_sec=1.5,
        min_requote_interval_ms=1000,
        fair_jump_cancel_cents=1.5,
    )

    # 1. Low wing cutoff at dt=215s (>210s): blocks low_flb even with huge edge, allows high_endgame
    f_late = FairSnapshot(
        fair_up=0.955,
        fair_down=0.045,
        sigma_per_sqrt_sec=0.0001,
        t_eff_sec=45.0,
        anchor_price=100_000.0,
        spot_price=100_200.0,
        adverse_up_bps=0.0,
        adverse_down_bps=0.0,
    )
    acts = sm.evaluate(
        now_ts=ws + 215.0,
        books=(BookTop(0.96, 0.98, ws + 215.0), BookTop(0.08, 0.10, ws + 215.0)),
        fair=f_late,
    )
    assert any(isinstance(a, PlaceSellAction) and a.phase == "high_endgame" for a in acts)
    assert not any(isinstance(a, PlaceSellAction) and a.phase == "low_flb" for a in acts)

    # 2. Anti-ping-pong: resting SELL @ 0.63 with fair=0.60, book flickers to 0.64 -> NO cancel!
    sm2 = _make_sm(
        ws=ws,
        split_usdc=40.0,
        max_window_loss_usdc=12.0,
        quote_shares=10.0,
        preopen_min_edge_cents=1.5,
        reprice_hysteresis_ticks=2,
        reprice_min_age_sec=1.5,
        min_requote_interval_ms=1000,
    )
    t0 = ws - 20.0
    sm2.on_order_placed(
        RestingAskOrder(
            order_id="ord-up-63",
            side_idx=UP,
            token_id="tok_up",
            price=0.63,
            original_size=10.0,
            placed_ts=t0,
        )
    )
    f_flat = FairSnapshot(
        fair_up=0.60,
        fair_down=0.40,
        sigma_per_sqrt_sec=0.0001,
        t_eff_sec=260.0,
        anchor_price=100_000.0,
        spot_price=100_000.0,
        adverse_up_bps=0.0,
        adverse_down_bps=0.0,
    )
    acts_flat = sm2.evaluate(
        now_ts=t0 + 0.3,
        books=(BookTop(0.62, 0.64, t0 + 0.3), BookTop(0.36, 0.38, t0 + 0.3)),
        fair=f_flat,
    )
    assert not any(isinstance(a, CancelAction) and a.side_idx == UP for a in acts_flat)

    # 3. Gamma-aware fair_jump: fair_up jumps +2.0c in 0.5s with 0.5bp spot -> INSTANT cancel!
    f_jump = FairSnapshot(
        fair_up=0.62,
        fair_down=0.38,
        sigma_per_sqrt_sec=0.0001,
        t_eff_sec=260.0,
        anchor_price=100_000.0,
        spot_price=100_005.0,
        adverse_up_bps=0.5,
        adverse_down_bps=0.0,
    )
    acts_jump = sm2.evaluate(
        now_ts=t0 + 0.8,
        books=(BookTop(0.62, 0.64, t0 + 0.8), BookTop(0.36, 0.38, t0 + 0.8)),
        fair=f_jump,
    )
    assert any(
        isinstance(a, CancelAction) and a.side_idx == UP and a.reason.startswith("fair_jump_")
        for a in acts_jump
    )

    # 4. LatencyGuard single-spike >800ms -> instant 20s cooldown pause & auto-resume!
    g = LatencyGuard(spike_exec_ms=800.0, spike_pause_sec=20.0, consecutive_ok=2)
    tr = g.on_exec_latency(2000.0, "cancel", 1100.0)
    assert tr is not None and "cancel_spike" in tr
    assert g.paused
    assert g.on_probe(2010.0, 40.0) is None
    assert g.on_probe(2015.0, 40.0) is None  # <20s cooldown
    tr_res = g.on_probe(2021.0, 40.0)
    assert tr_res is not None and tr_res.startswith("resumed:")
    assert not g.paused


def test_preopen_max_imbalance_locks_one_sided_runaway():
    sm = _make_sm(
        split_usdc=40.0,
        max_window_loss_usdc=12.0,
        quote_shares=5.0,
        preopen_max_imbalance_shares=5.0,
    )
    # Before any fills: both sides can quote 5.0 in preopen
    assert sm.max_sellable_shares(UP, 0.55, phase="preopen") == 5.0
    assert sm.max_sellable_shares(DOWN, 0.48, phase="preopen") == 5.0

    # After 5.0 Up sells: Up is BLOCKED in preopen (imbalance=5), Down stays OPEN!
    sm.on_fill(side_idx=UP, order_id=None, filled_delta=5.0, price=0.55)
    assert sm.max_sellable_shares(UP, 0.58, phase="preopen") == 0.0
    assert sm.max_sellable_shares(DOWN, 0.48, phase="preopen") == 5.0
    # Intraday low_flb is unaffected by preopen_max_imbalance
    assert sm.max_sellable_shares(UP, 0.15, phase="low_flb") == 5.0

    # Once 5.0 Down hedges: imbalance returns to 0 -> Up unlocks for next 5.0 round!
    sm.on_fill(side_idx=DOWN, order_id=None, filled_delta=5.0, price=0.48)
    assert sm.max_sellable_shares(UP, 0.55, phase="preopen") == 5.0
    assert sm.max_sellable_shares(DOWN, 0.48, phase="preopen") == 5.0


def _ten_config(tmp_path):
    cfg = SharpeShooterConfig.from_json("config/research/btc_5m_sharpe_shooter_live_10usd.json")
    cfg.data_dir = str(tmp_path)
    return cfg


def test_ten_cap_and_one_pair(tmp_path):
    cfg = _ten_config(tmp_path)
    assert cfg.settlement_only and cfg.max_concurrent_splits == 1 and not cfg.preopen_enabled
    cfg.max_window_loss_usdc = 12
    assert cfg.effective_max_window_loss_usdc == 1.5
    w = SharpeShooterWindowSM("a", "c", 100, "u", "d", cfg)
    w.on_split_confirmed(10)
    assert w.max_sellable_shares(UP, 0.20, phase="low_flb") == 0
    assert w.max_sellable_shares(UP, 0.95, phase="high_endgame") == 5
    w.on_fill(side_idx=UP, order_id=None, filled_delta=2, price=0.95)
    assert w.max_sellable_shares(UP, 0.97, phase="high_endgame") == 0
    assert w.max_sellable_shares(DOWN, 0.18, phase="low_flb") == 0
    w.on_fill(side_idx=UP, order_id=None, filled_delta=3, price=0.95)
    assert w.max_sellable_shares(DOWN, 0.06, phase="low_flb") == 0
    assert w.max_sellable_shares(DOWN, 0.07, phase="low_flb") == 5
    w.on_fill(side_idx=DOWN, order_id=None, filled_delta=5, price=0.07)
    assert w.settle(UP) == pytest.approx(0.10)
    assert w.settle(DOWN) == pytest.approx(0.10)
    cfg.split_usdc = 11
    with pytest.raises(ValueError):
        cfg.validate()


def test_recovery_overlay_budget_and_uncertain_split(tmp_path):
    import json
    from datetime import UTC, datetime

    from poly_mm.sharpe_shooter.engine import SharpeShooterLiveEngine

    cfg = _ten_config(tmp_path)
    cfg.settlement_only = False
    now = datetime.now(UTC).isoformat()
    rec = {"event": "window_settled", "slug": "s", "pnl_usdc": 3, "utc": now}
    (tmp_path / "events.jsonl").write_text((json.dumps(rec) + "\n") * 2)
    (tmp_path / "verified_settlements.json").write_text(
        json.dumps({"wallet": "w", "settled": {"s": dict(rec, pnl_usdc=-10)}})
    )
    e = SharpeShooterLiveEngine(cfg)
    assert e.halted and e._risk_blocked()
    assert e.daily_realized_pnl == e.session_realized_pnl == -10
    assert e.daily_losses == 1 and e.daily_wins == 0
    (tmp_path / "verified_settlements.json").unlink()
    e = SharpeShooterLiveEngine(cfg)
    assert e.daily_realized_pnl == 3
    e.daily_realized_pnl = -8.51
    assert e._risk_blocked()
    e.daily_realized_pnl = -8.5
    assert not e._risk_blocked()
    e.journal.write("split_intent", slug="btc-updown-5m-100")
    assert SharpeShooterLiveEngine(cfg).halted


@pytest.mark.asyncio
async def test_missed_window_recovered_without_using_wallet_net(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from poly_mm.sharpe_shooter.engine import SharpeShooterLiveEngine

    cfg = _ten_config(tmp_path)
    e = SharpeShooterLiveEngine(cfg)
    slug = "btc-updown-5m-100"
    for tx in ("tx1", "tx1", "tx2"):
        e.journal.write("split", slug=slug, condition_id="c", usdc=5, tx_hash=tx)
    for _ in range(2):
        e.journal.write("place_sell", slug=slug, side="Up", size=5, price=0.58, order_id="order1")
    e = SharpeShooterLiveEngine(cfg)
    await e._recover_inventory()
    w = e.windows[100]
    assert w.split_shares == 10
    assert e._risk_blocked()
    e.client = AsyncMock()
    e.client.get_order.return_value = SimpleNamespace(status="MATCHED", size_matched="5")
    e.http = AsyncMock()
    rows = [
        dict(condition_id="c", type="SPLIT", size=10, side=""),
        dict(condition_id="c", type="TRADE", side="SELL", size=5, usdc_size=2.9, outcome_index=0),
        dict(condition_id="c", type="TRADE", side="BUY", size=5, usdc_size=2.76, outcome_index=0),
    ]
    resp = Mock()
    resp.json.return_value = {"data": rows, "pagination": {"has_more": False}}
    e.http.get.return_value = resp
    await e._verify_sales(w)
    assert w.sold_shares == [5, 0]
    assert w.settle(UP) == pytest.approx(-2.1)
    rows[1]["size"] = 4.3
    with pytest.raises(RuntimeError, match="missing wallet sale"):
        await e._verify_sales(w)


@pytest.mark.asyncio
async def test_ambiguous_split_is_never_retried(tmp_path):
    import time
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from poly_mm.sharpe_shooter.engine import SharpeShooterLiveEngine

    cfg = _ten_config(tmp_path)
    cfg.settlement_only = False
    e = SharpeShooterLiveEngine(cfg)
    e.client = AsyncMock()
    e.client.get_balance_allowance.side_effect = [
        SimpleNamespace(balance=v) for v in ("0", "0", "50000000")
    ]
    e.client.split_position.side_effect = TimeoutError()
    ws = int(time.time())
    w = SharpeShooterWindowSM(f"btc-updown-5m-{ws}", "c", ws, "u", "d", cfg)
    await e._execute_split(w)
    await e._execute_split(w)
    e.client.split_position.assert_awaited_once_with(condition_id="c", amount=10_000_000)
    assert e.halted and SharpeShooterLiveEngine(cfg).halted


def test_ten_paper_isolated_and_locked(tmp_path):
    from poly_mm.sharpe_shooter.engine import SharpeShooterLiveEngine

    paper = SharpeShooterConfig.from_json("config/research/btc_5m_sharpe_shooter_paper_10usd.json")
    assert paper.dry_run and not paper.settlement_only
    assert paper.data_dir != _ten_config(tmp_path).data_dir
    paper.data_dir = str(tmp_path)
    one, two = SharpeShooterLiveEngine(paper), SharpeShooterLiveEngine(paper)
    one._acquire_pid_lock()
    with pytest.raises(RuntimeError):
        two._acquire_pid_lock()
    one._release_pid_lock()
    two._acquire_pid_lock()
    two._release_pid_lock()
    one.journal.write("split", slug="btc-updown-5m-100", usdc=10, dry=True)
    with pytest.raises(ValueError, match="separate data"):
        SharpeShooterLiveEngine(_ten_config(tmp_path))


@pytest.mark.asyncio
async def test_ten_no_topup_or_unsettled_overlap(tmp_path):
    from unittest.mock import AsyncMock

    from poly_mm.sharpe_shooter.engine import SharpeShooterLiveEngine

    cfg = _ten_config(tmp_path)
    cfg.settlement_only = False
    e = SharpeShooterLiveEngine(cfg)
    e.client = AsyncMock()
    w = SharpeShooterWindowSM("btc-updown-5m-100", "c", 100, "u", "d", cfg)
    w.on_split_confirmed(10)
    e.windows[100] = w
    nxt = SharpeShooterWindowSM("btc-updown-5m-400", "c2", 400, "u2", "d2", cfg)
    await e._execute_split(nxt)
    e.client.get_balance_allowance.assert_not_awaited()
    e.windows.clear()
    e._persisted_splits[nxt.slug] = 5
    await e._execute_split(nxt)
    e.client.get_balance_allowance.assert_not_awaited()
    e.client.split_position.assert_not_awaited()
