"""Unit tests for PreOpenTwapSemiLockAnalyzer and ShadowPreOpenMakerMergeSim."""

from __future__ import annotations

import json
import math

import pytest

from poly_mm.pricing import binary_fair_prob_up
from poly_mm.state_machine import BookTop
from poly_mm.twap_preopen_probe import (
    DEFAULT_CHECKPOINTS_SEC,
    PreOpenTwapSemiLockAnalyzer,
    ShadowPreOpenMakerMergeParams,
    ShadowPreOpenMakerMergeSim,
    preopen_twap_eff_tau_sec,
    preopen_twap_fair_prob_up,
    preopen_twap_locked_fraction,
)

_T0_SEC = 1_796_630_700
_T0_NS = _T0_SEC * 1_000_000_000
_T_END_NS = (_T0_SEC + 300) * 1_000_000_000


def _ns(t_rel_sec: float) -> int:
    return _T0_NS + int(round(t_rel_sec * 1_000_000_000))


def _flat_book(mid_up: float = 0.50, spread: float = 0.01) -> tuple[BookTop, BookTop]:
    half = spread / 2.0
    ub = round(max(0.01, mid_up - half), 2)
    ua = round(min(0.99, ub + spread), 2)
    db = round(max(0.01, 1.0 - ua), 2)
    da = round(min(0.99, 1.0 - ub), 2)
    return BookTop(ub, ua, 500.0, 500.0), BookTop(db, da, 500.0, 500.0)


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Identities
# ---------------------------------------------------------------------------


def test_locked_fraction_and_eff_tau_identities() -> None:
    assert preopen_twap_locked_fraction(-90.0) == 0.0
    assert preopen_twap_locked_fraction(-60.0) == 0.0
    assert math.isclose(preopen_twap_locked_fraction(-30.0), 0.5, rel_tol=1e-12)
    assert math.isclose(preopen_twap_locked_fraction(-25.0), 35.0 / 60.0, rel_tol=1e-12)
    assert math.isclose(preopen_twap_locked_fraction(-15.0), 0.75, rel_tol=1e-12)
    assert preopen_twap_locked_fraction(0.0) == 1.0
    assert preopen_twap_locked_fraction(15.0) == 1.0

    # Exact Brownian variance horizon for D=300s, W=60s:
    # t_rel = -60s -> 300 - 20*(1 + 0) = 280s
    # t_rel = -30s -> 300 - 20*(1 + 0.125) = 277.5s
    # t_rel =   0s -> 300 - 20*(1 + 1) = 260s == D - (2/3)*W
    assert math.isclose(preopen_twap_eff_tau_sec(-60.0, 300.0, 60.0), 280.0, rel_tol=1e-12)
    assert math.isclose(preopen_twap_eff_tau_sec(-30.0, 300.0, 60.0), 277.5, rel_tol=1e-12)
    assert math.isclose(preopen_twap_eff_tau_sec(0.0, 300.0, 60.0), 260.0, rel_tol=1e-12)
    # 15m contract (D=900s, W=60s): 880s at -60s -> 860s at 0s
    assert math.isclose(preopen_twap_eff_tau_sec(-60.0, 900.0, 60.0), 880.0, rel_tol=1e-12)
    assert math.isclose(preopen_twap_eff_tau_sec(0.0, 900.0, 60.0), 860.0, rel_tol=1e-12)


def test_preopen_fair_prob_matches_binary_fair_prob_at_open() -> None:
    sigma_1s = (20.0 / 10_000.0) / math.sqrt(60.0)
    # Before opening TWAP starts -> exactly 0.5 regardless of S_pre
    assert preopen_twap_fair_prob_up(100_100.0, 100_000.0, -65.0, sigma_1s) == 0.5
    assert preopen_twap_fair_prob_up(100_100.0, 100_000.0, -60.0, sigma_1s) == 0.5

    # At t_rel = 0s (f_lock = 1.0), must equal binary_fair_prob_up(tau=300, twap_window_sec=60)
    p_pre = preopen_twap_fair_prob_up(100_150.0, 100_000.0, 0.0, sigma_1s, duration_sec=300.0)
    p_inplay = binary_fair_prob_up(
        spot=100_150.0,
        spot_open=100_000.0,
        tau_sec=300.0,
        sigma_1s=sigma_1s,
        twap_window_sec=60.0,
    )
    assert math.isclose(p_pre, p_inplay, rel_tol=1e-12, abs_tol=1e-12)

    # Monotonicity in locked fraction for positive head-start
    p_m45 = preopen_twap_fair_prob_up(100_150.0, 100_000.0, -45.0, sigma_1s)
    p_m30 = preopen_twap_fair_prob_up(100_150.0, 100_000.0, -30.0, sigma_1s)
    p_m15 = preopen_twap_fair_prob_up(100_150.0, 100_000.0, -15.0, sigma_1s)
    p_m5 = preopen_twap_fair_prob_up(100_150.0, 100_000.0, -5.0, sigma_1s)
    assert 0.5 < p_m45 < p_m30 < p_m15 < p_m5 < p_pre < 1.0


# ---------------------------------------------------------------------------
# 2. PreOpenTwapSemiLockAnalyzer: Exact S_pre, Checkpoints, Zero Lookahead
# ---------------------------------------------------------------------------


def test_analyzer_exact_twap_and_delta_bps() -> None:
    az = PreOpenTwapSemiLockAnalyzer(
        condition_id="cid-math",
        window_start_ns=_T0_NS,
        window_end_ns=_T_END_NS,
        default_sigma_1m_bps=20.0,
    )
    # Piece-wise constant spot:
    #   [-60s, -30s): 50,000.0 (duration 30s)
    #   [-30s, -15s): 50,100.0 (duration 15s)
    #   [-15s,   0s]: 50,200.0 (duration 15s)
    az.on_spot_tick(50_000.0, _ns(-60.0))
    snap_m30 = az.on_spot_tick(50_100.0, _ns(-30.0))
    assert snap_m30 is not None
    # Over [-60s, -30s], S_pre = 50,000.0 exactly
    assert math.isclose(snap_m30.s_pre, 50_000.0, rel_tol=1e-9)
    expected_delta_m30 = (50_100.0 - 50_000.0) / 50_100.0 * 1e4
    assert math.isclose(snap_m30.delta_bps, expected_delta_m30, rel_tol=1e-9)
    assert math.isclose(snap_m30.f_lock, 0.5, rel_tol=1e-9)
    assert snap_m30.fav_side == "Up"

    snap_m15 = az.on_spot_tick(50_200.0, _ns(-15.0))
    assert snap_m15 is not None
    # Over [-60s, -15s]: (30 * 50_000 + 15 * 50_100) / 45 = 50_033.3333...
    exp_spre_m15 = (30.0 * 50_000.0 + 15.0 * 50_100.0) / 45.0
    assert math.isclose(snap_m15.s_pre, exp_spre_m15, rel_tol=1e-9)
    assert math.isclose(
        snap_m15.delta_bps,
        (50_200.0 - exp_spre_m15) / 50_200.0 * 1e4,
        rel_tol=1e-9,
    )

    snap_0 = az.on_spot_tick(50_200.0, _ns(0.0))
    assert snap_0 is not None
    # Over [-60s, 0s]: (30 * 50_000 + 15 * 50_100 + 15 * 50_200) / 60 = 50_075.0
    assert math.isclose(snap_0.s_pre, 50_075.0, rel_tol=1e-9)
    assert az.opening_twap_k is not None
    assert math.isclose(az.opening_twap_k, 50_075.0, rel_tol=1e-9)

    # Post-T0 massive spike must NOT mutate frozen K_60s or delta_t0_bps!
    k_before = az.opening_twap_k
    d_before = az.delta_t0_bps
    az.on_spot_tick(55_000.0, _ns(10.0))
    assert az.opening_twap_k == k_before
    assert az.delta_t0_bps == d_before


def test_analyzer_multi_checkpoint_probes_and_causality() -> None:
    def _run_sequence(future_shock: float) -> tuple[list[dict], list[float]]:
        az = PreOpenTwapSemiLockAnalyzer(
            condition_id="cid-cp",
            window_start_ns=_T0_NS,
            window_end_ns=_T_END_NS,
        )
        probs_at_m15: list[float] = []
        up_bk, dn_bk = _flat_book(0.50, 0.01)
        for sec in range(-65, 11):
            if sec <= -15:
                px = 50_000.0 + max(0, sec + 60) * 1.5
            else:
                px = 50_067.5 + future_shock * (sec + 15)
            snap, _ = az.observe(_ns(float(sec)), px, up_bk, dn_bk)
            if sec == -15 and snap is not None:
                probs_at_m15.append(snap.p0_up)
                probs_at_m15.append(snap.s_pre)
                probs_at_m15.append(snap.delta_bps)
        return az.drain_probes(), probs_at_m15

    probes_up, m15_up = _run_sequence(+25.0)
    probes_dn, m15_dn = _run_sequence(-25.0)

    # All 5 canonical checkpoints emitted strictly once
    assert len(probes_up) == len(DEFAULT_CHECKPOINTS_SEC) == 5
    assert [p["tag"] for p in probes_up] == [
        "twap_m45s",
        "twap_m30s",
        "twap_m15s",
        "twap_m5s",
        "twap_0s",
    ]
    # Zero lookahead: everything up to -15s must be bit-for-bit identical!
    assert m15_up == m15_dn
    assert probes_up[:3] == probes_dn[:3]
    # And JSON serializable for paper.py logging
    encoded = json.dumps(probes_up)
    assert "twap_m15s" in encoded

    # Backward timestamps must be ignored without corrupting state
    az = PreOpenTwapSemiLockAnalyzer("cid-bw", _T0_NS, _T_END_NS)
    az.on_spot_tick(50_000.0, _ns(-40.0))
    snap1 = az.on_spot_tick(50_050.0, _ns(-20.0))
    assert az.on_spot_tick(99_999.0, _ns(-30.0)) is None
    snap2 = az.snapshot(_ns(-20.0))
    assert snap1 is not None and snap2 is not None
    assert snap1.s_pre == snap2.s_pre and snap1.spot_mid == snap2.spot_mid


# ---------------------------------------------------------------------------
# 3. ShadowPreOpenMakerMergeSim: Entry, Cancel-on-Fade, Latency AS, Merge
# ---------------------------------------------------------------------------


def test_shadow_sim_cancel_on_fade_zero_latency_avoids_toxic_fill() -> None:
    params = ShadowPreOpenMakerMergeParams(
        delta_bps_thresh=5.0,
        cancel_delta_bps_thresh=2.0,
        entry_latency_sec=0.0,
        cancel_latency_sec=0.0,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sim = ShadowPreOpenMakerMergeSim("cid-fade", _T0_NS, _T_END_NS, params)

    # Anchor S_pre = 50,000 from -60s..-31s
    bk50_u, bk50_d = BookTop(0.50, 0.51, 500, 500), BookTop(0.49, 0.50, 500, 500)
    sim.on_spot_tick(50_000.0, _ns(-60.0), bk50_u, bk50_d)
    sim.on_spot_tick(50_000.0, _ns(-31.0), bk50_u, bk50_d)

    # At -30s, spot jumps +50 (+10 bps > 5 bps thresh) -> submits Post-Only Maker bid on Up @ 0.50
    sim.on_spot_tick(50_050.0, _ns(-30.0), bk50_u, bk50_d)
    assert sim.active_order is not None
    assert sim.active_order.outcome == "Up"
    assert sim.active_order.price == 0.50

    # At -25s, spot fades back to 50,005 (delta_bps ~ +0.8 bps < 2 bps) BEFORE book sweeps down
    sim.on_spot_tick(50_005.0, _ns(-25.0), bk50_u, bk50_d)
    assert sim.active_order is None
    assert sim.cancel_on_fade_count == 1
    assert sim.entry_filled is False

    # At -24s, book crashes to 0.44/0.45 -> because we cancelled cleanly, ZERO toxic fill!
    bk44_u, bk44_d = BookTop(0.44, 0.45, 500, 500), BookTop(0.55, 0.56, 500, 500)
    sim.on_spot_tick(49_950.0, _ns(-24.0), bk44_u, bk44_d)
    assert sim.entry_filled is False
    assert sim.adverse_inflight_fills == 0


def test_shadow_sim_cancel_latency_captures_adverse_inflight_fill() -> None:
    params = ShadowPreOpenMakerMergeParams(
        delta_bps_thresh=5.0,
        cancel_delta_bps_thresh=2.0,
        entry_latency_sec=0.5,
        cancel_latency_sec=1.0,
        merge_enabled=False,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sim = ShadowPreOpenMakerMergeSim("cid-lat", _T0_NS, _T_END_NS, params)
    bk50_u, bk50_d = BookTop(0.50, 0.51, 500, 500), BookTop(0.49, 0.50, 500, 500)
    sim.on_spot_tick(50_000.0, _ns(-60.0), bk50_u, bk50_d)
    sim.on_spot_tick(50_000.0, _ns(-31.0), bk50_u, bk50_d)

    # Submit at -30.0s -> active at -29.5s
    sim.on_spot_tick(50_060.0, _ns(-30.0), bk50_u, bk50_d)
    assert sim.active_order is not None

    # At -28.0s, spot dumps -> cancel requested, effective at -27.0s (cancel in flight!)
    sim.on_spot_tick(50_000.0, _ns(-28.0), bk50_u, bk50_d)
    assert sim.cancel_on_fade_count == 1
    assert sim.active_order is not None and sim.active_order.cancel_req_ns is not None

    # At -27.5s (0.5s after cancel request, BEFORE -27.0s effective cancel), book sweeps!
    bk47_u, bk47_d = BookTop(0.47, 0.48, 500, 500), BookTop(0.52, 0.53, 500, 500)
    sim.on_spot_tick(49_970.0, _ns(-27.5), bk47_u, bk47_d)

    assert sim.entry_filled is True
    assert sim.entry_side == "Up"
    assert sim.entry_price == 0.50
    assert sim.adverse_inflight_fills == 1

    res = sim.settle("Down")
    assert math.isclose(res.total_pnl_usdc, -2.50, abs_tol=1e-9)


def test_shadow_sim_mid_window_merge_locks_riskless_profit() -> None:
    params = ShadowPreOpenMakerMergeParams(
        delta_bps_thresh=5.0,
        cancel_delta_bps_thresh=2.0,
        merge_enabled=True,
        merge_max_combined_cost=0.98,
        merge_start_t_rel=0.0,
        merge_hedge_mode="passive_rest",
        entry_latency_sec=0.0,
        cancel_latency_sec=0.0,
        order_size=10.0,
        max_net_shares=10.0,
    )
    sim = ShadowPreOpenMakerMergeSim("cid-merge", _T0_NS, _T_END_NS, params)
    bk50_u, bk50_d = BookTop(0.50, 0.51, 500, 500), BookTop(0.49, 0.50, 500, 500)
    sim.on_spot_tick(50_000.0, _ns(-60.0), bk50_u, bk50_d)
    sim.on_spot_tick(50_000.0, _ns(-31.0), bk50_u, bk50_d)

    # Trigger Up maker @ 0.50 at -30s
    sim.on_spot_tick(50_060.0, _ns(-30.0), bk50_u, bk50_d)
    # Fill Up @ 0.50 on transient touch at -29s while signal still strong
    sim.on_spot_tick(
        50_060.0,
        _ns(-29.0),
        BookTop(0.49, 0.50, 500, 500),
        BookTop(0.50, 0.51, 500, 500),
    )
    assert sim.entry_filled is True
    assert sim.up_shares == 10.0 and sim.entry_price == 0.50

    # At t_rel = +10s, Down is at 0.48/0.49 -> combined 0.50+0.48 = 0.98 (NOT < 0.98!)
    # Simulator rests Down hedge bid strictly at 0.47 (0.50 + 0.47 = 0.97 < 0.98)
    sim.on_spot_tick(
        50_065.0,
        _ns(10.0),
        BookTop(0.51, 0.52, 500, 500),
        BookTop(0.48, 0.49, 500, 500),
    )
    assert sim.active_order is not None
    assert sim.active_order.intent == "MERGE_HEDGE"
    assert sim.active_order.outcome == "Down"
    assert sim.active_order.price == 0.47

    # Still does not fill at Down ask = 0.48 (strict < 0.98 check preserved)
    sim.on_spot_tick(
        50_065.0,
        _ns(15.0),
        BookTop(0.52, 0.53, 500, 500),
        BookTop(0.47, 0.48, 500, 500),
    )
    assert sim.merged_shares == 0.0

    # At t_rel = +25s, Up rallies and Down ask drops to 0.46 <= 0.47 -> fills Down @ 0.47 & MERGES!
    sim.on_spot_tick(
        50_090.0,
        _ns(25.0),
        BookTop(0.54, 0.55, 500, 500),
        BookTop(0.45, 0.46, 500, 500),
    )
    assert sim.merged_shares == 10.0
    assert sim.up_shares == 0.0 and sim.dn_shares == 0.0
    assert sim.merge_combined_cost == 0.97
    assert math.isclose(sim.merge_locked_pnl_usdc, 0.30, abs_tol=1e-9)

    # Locked profit is IDENTICAL regardless of whether Up or Down ultimately settles!
    res_up = sim.settle("Up")
    res_dn = sim.settle("Down")
    assert math.isclose(res_up.total_pnl_usdc, 0.30, abs_tol=1e-9)
    assert math.isclose(res_dn.total_pnl_usdc, 0.30, abs_tol=1e-9)
    assert res_up.merge_combined_cost is not None and res_up.merge_combined_cost < 0.98


def test_shadow_sim_zero_lookahead_and_param_validation() -> None:
    with pytest.raises(ValueError):
        ShadowPreOpenMakerMergeParams(delta_bps_thresh=3.0, cancel_delta_bps_thresh=5.0)
    with pytest.raises(ValueError):
        ShadowPreOpenMakerMergeParams(entry_start_t_rel=-5.0, entry_end_t_rel=-45.0)

    def _run_prefix(divergent_after_m20: float) -> dict:
        sim = ShadowPreOpenMakerMergeSim("cid-zl", _T0_NS, _T_END_NS)
        bk_u, bk_d = BookTop(0.50, 0.51, 500, 500), BookTop(0.49, 0.50, 500, 500)
        sim.on_spot_tick(50_000.0, _ns(-60.0), bk_u, bk_d)
        sim.on_spot_tick(50_000.0, _ns(-35.0), bk_u, bk_d)
        sim.on_spot_tick(50_060.0, _ns(-25.0), bk_u, bk_d)
        snap_m20 = sim.get_metrics()
        # Diverge wildly after -20s
        sim.on_spot_tick(
            50_060.0 + divergent_after_m20,
            _ns(-10.0),
            BookTop(0.20, 0.21, 500, 500),
            BookTop(0.79, 0.80, 500, 500),
        )
        return snap_m20

    assert _run_prefix(+1000.0) == _run_prefix(-1000.0)


def test_shadow_sim_taker_merge_respects_dynamic_fee() -> None:
    params = ShadowPreOpenMakerMergeParams(
        delta_bps_thresh=5.0,
        cancel_delta_bps_thresh=2.0,
        merge_enabled=True,
        merge_max_combined_cost=0.98,
        merge_start_t_rel=0.0,
        merge_hedge_mode="taker_merge",
        taker_fee_theta=0.05,
        order_size=10.0,
        max_net_shares=10.0,
    )
    sim = ShadowPreOpenMakerMergeSim("cid-tmerge", _T0_NS, _T_END_NS, params)
    bk50_u, bk50_d = BookTop(0.50, 0.51, 500, 500), BookTop(0.49, 0.50, 500, 500)
    sim.on_spot_tick(50_000.0, _ns(-60.0), bk50_u, bk50_d)
    sim.on_spot_tick(50_000.0, _ns(-31.0), bk50_u, bk50_d)
    sim.on_spot_tick(50_060.0, _ns(-30.0), bk50_u, bk50_d)
    sim.on_spot_tick(
        50_060.0,
        _ns(-29.0),
        BookTop(0.49, 0.50, 500, 500),
        BookTop(0.50, 0.51, 500, 500),
    )
    assert sim.entry_filled is True and sim.entry_price == 0.50

    # At ask=0.47, effective taker price = 0.47 + 0.05*0.47*0.53 = 0.482455 -> 0.50 + 0.4825 >= 0.98
    sim.on_spot_tick(
        50_070.0,
        _ns(10.0),
        BookTop(0.52, 0.53, 500, 500),
        BookTop(0.46, 0.47, 500, 500),
    )
    assert sim.merged_shares == 0.0

    # At ask=0.45, effective taker price = 0.45 + 0.05*0.45*0.55 = 0.462375 -> 0.50 + 0.4624 < 0.98
    sim.on_spot_tick(
        50_085.0,
        _ns(15.0),
        BookTop(0.54, 0.55, 500, 500),
        BookTop(0.44, 0.45, 500, 500),
    )
    assert sim.merged_shares == 10.0
    assert sim.merge_combined_cost is not None and sim.merge_combined_cost < 0.98
    res = sim.settle("Down")
    assert res.total_pnl_usdc > 0.35

