"""Comprehensive unit & replay tests for the BTC 1h HAR-Parkinson + Merton + Pre-Open MR engine."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from poly_mm.config import StrategyParams
from poly_mm.har_mr_1h import (
    EFF_TAU_BY_MIN,
    HAR_MERTON_WEIGHTS,
    MIN_VAR_RATIO_BY_MIN,
    MS_PER_MIN,
    NS_PER_MS,
    NS_PER_SEC,
    PRE_OPEN_MR_STATS,
    PRE_OPEN_MR_WEIGHTS,
    UTC_HOUR_VOL_MULT,
    Btc1hHarMrParams,
    Btc1hHarMrStateMachine,
    Closed1mBar,
    HarMr1hTracker,
    eff_tau_min,
    effective_taker_ask,
    fetch_binance_1m_klines,
    merton_cdf,
    norm_cdf,
    parse_binance_1m_klines,
)
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
)

# Exact UTC-aligned 1h starts (epoch seconds divisible by 3600)
# 2026-06-01 00:00:00 UTC -> 1780272000
UTC_00_START_SEC = 1_780_272_000
UTC_08_START_SEC = UTC_00_START_SEC + 8 * 3600
UTC_09_START_SEC = UTC_00_START_SEC + 9 * 3600
UTC_16_START_SEC = UTC_00_START_SEC + 16 * 3600

LIVE_DB_PATH = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "684707ea-c305-4eae-be5f-46432f759e02/scratch/gcp_live.db"
)


def _book_pair(up_bid: float, spread: float = 0.01) -> tuple[BookTop, BookTop]:
    up_ask = round(min(0.99, up_bid + spread), 4)
    dn_ask = round(max(0.01, 1.0 - up_bid), 4)
    dn_bid = round(max(0.01, dn_ask - spread), 4)
    return BookTop(up_bid, up_ask, 100.0, 100.0), BookTop(dn_bid, dn_ask, 100.0, 100.0)


def _make_synthetic_bars(
    end_open_ms: int,
    count: int = 1445,
    *,
    base_price: float = 95_000.0,
    drift_bps_per_bar: float = 0.0,
    osc_bps: float = 5.0,
    hl_bps: float = 8.0,
    volume: float = 25.0,
    taker_buy_frac: float = 0.50,
) -> list[Closed1mBar]:
    """Build deterministic contiguous 1m OHLCV bars ending at ``end_open_ms`` (inclusive)."""
    start_open_ms = end_open_ms - (count - 1) * MS_PER_MIN
    bars: list[Closed1mBar] = []
    px = base_price
    for i in range(count):
        open_ms = start_open_ms + i * MS_PER_MIN
        sign = 1.0 if (i % 2 == 0) else -1.0
        # Add mild multi-frequency variation so RV horizons differ realistically
        mod = 1.0 + 0.35 * math.sin(i / 19.0)
        ret = (drift_bps_per_bar + sign * osc_bps * mod) * 1e-4
        o_px = px
        c_px = o_px * math.exp(ret)
        span = max(o_px, c_px) * (hl_bps * (0.8 + 0.3 * abs(math.cos(i / 13.0))) * 1e-4)
        h_px = max(o_px, c_px) + 0.5 * span
        l_px = min(o_px, c_px) - 0.5 * span
        bars.append(
            Closed1mBar(
                open_ms=open_ms,
                open=o_px,
                high=h_px,
                low=l_px,
                close=c_px,
                volume=volume,
                taker_buy_base=volume * taker_buy_frac,
            )
        )
        px = c_px
    return bars


# ---------------------------------------------------------------------------
# 1. HAR-Parkinson volatility calculation & numerical parity vs alpha lab
# ---------------------------------------------------------------------------


def test_har_parkinson_constants_and_exact_lab_parity() -> None:
    """Production HAR-Parkinson + Merton + MR matches btc1h_alpha_lab.py formula to < 1e-4."""
    assert len(HAR_MERTON_WEIGHTS) == 8
    assert len(UTC_HOUR_VOL_MULT) == 24
    assert len(MIN_VAR_RATIO_BY_MIN) == 60
    assert len(EFF_TAU_BY_MIN) == 60
    assert set(PRE_OPEN_MR_STATS) == {"r_0_15", "r_15_60", "r_60_240", "ofi_1h", "mr_comp"}

    # Build 1,445 pre-open bars + 35 in-window bars at UTC 09
    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC
    m_ckpt = 35
    all_bars = _make_synthetic_bars(
        w_start_ms + (m_ckpt - 1) * MS_PER_MIN,
        count=1445 + m_ckpt,
        base_price=92_000.0,
        drift_bps_per_bar=0.05,
        osc_bps=4.8,
        hl_bps=7.5,
        volume=40.0,
        taker_buy_frac=0.56,
    )
    tracker = HarMr1hTracker(maxlen=1500)
    ts_ns = w_start_ns + m_ckpt * 60 * NS_PER_SEC
    tracker.seed_closed_1m_bars(all_bars, now_ns=ts_ns)

    # Exact reference computation mirroring scripts/btc1h_alpha_lab.py line-for-line
    s = 1445  # index of window start bar (open_ms == w_start_ms)
    assert all_bars[s].open_ms == w_start_ms
    idx = s + m_ckpt - 1
    closes = [b.close for b in all_bars]
    highs = [b.high for b in all_bars]
    lows = [b.low for b in all_bars]
    lr2 = [0.0] + [math.log(closes[k] / closes[k - 1]) ** 2 for k in range(1, len(all_bars))]
    pk_var = [
        (math.log(highs[k] / lows[k]) ** 2) / (4.0 * math.log(2.0)) for k in range(len(all_bars))
    ]

    def _ref_rms(arr: list[float], end_idx: int, win: int) -> float:
        sl = arr[end_idx - win + 1 : end_idx + 1]
        return math.sqrt(max(sum(sl) / win, 1e-12))

    rv15 = _ref_rms(lr2, idx, 15)
    rv60 = _ref_rms(lr2, idx, 60)
    rv240 = _ref_rms(lr2, idx, 240)
    rv1440 = _ref_rms(lr2, idx, 1440)
    pk60 = _ref_rms(pk_var, idx, 60)
    pk240 = _ref_rms(pk_var, idx, 240)
    w = HAR_MERTON_WEIGHTS
    sig_ref = math.exp(
        w[0]
        + w[1] * math.log(rv15)
        + w[2] * math.log(rv60)
        + w[3] * math.log(rv240)
        + w[4] * math.log(rv1440)
        + w[5] * math.log(pk60)
        + w[6] * math.log(pk240)
        + w[7] * math.log(UTC_HOUR_VOL_MULT[9])
    )
    sig_prod_bps = tracker.estimate_sigma_1m_bps(ts_ns, utc_hour=9)
    assert abs(sig_prod_bps - sig_ref * 1e4) < 1e-9

    # Reference pre-open MR strictly at s - 1
    sig_pre = _ref_rms(lr2, s - 1, 240)
    r_0_15 = max(
        -3.5, min(3.5, math.log(closes[s - 1] / closes[s - 16]) / (sig_pre * math.sqrt(15)))
    )
    r_15_60 = max(
        -3.5, min(3.5, math.log(closes[s - 16] / closes[s - 61]) / (sig_pre * math.sqrt(45)))
    )
    r_60_240 = max(
        -3.5, min(3.5, math.log(closes[s - 61] / closes[s - 241]) / (sig_pre * math.sqrt(180)))
    )
    ofi = (
        sum(b.taker_buy_base for b in all_bars[s - 60 : s])
        / sum(b.volume for b in all_bars[s - 60 : s])
        - 0.5
    )

    def _z(val: float, key: str) -> float:
        mu, sd = PRE_OPEN_MR_STATS[key]
        return max(-3.0, min(3.0, (val - mu) / sd))

    mr_raw = (
        PRE_OPEN_MR_WEIGHTS["r_0_15"] * _z(r_0_15, "r_0_15")
        + PRE_OPEN_MR_WEIGHTS["r_15_60"] * _z(r_15_60, "r_15_60")
        + PRE_OPEN_MR_WEIGHTS["r_60_240"] * _z(r_60_240, "r_60_240")
        + PRE_OPEN_MR_WEIGHTS["ofi_1h"] * _z(ofi, "ofi_1h")
    )
    mr_ref = _z(mr_raw, "mr_comp")
    assert abs(tracker.compute_pre_open_mr(w_start_ns) - mr_ref) < 1e-12

    # Reference M2 fair probability
    spot_open = all_bars[s].open
    spot_px = all_bars[idx].close
    assert tracker.get_hour_open(w_start_ns) == pytest.approx(spot_open)
    tau_eff = EFF_TAU_BY_MIN[m_ckpt]
    z_ref = math.log(spot_px / spot_open) / (sig_ref * math.sqrt(tau_eff))
    # Exact Train-fitted M2 constants from btc1h_alpha_lab.py
    p_ref_exact = merton_cdf(
        z_ref + (-0.0680859375) * mr_ref * math.sqrt(tau_eff / 60.0),
        q_jump=0.0534532915609787,
        s_jump=2.2305637698330987,
    )
    fv_prod = tracker.fair_value(
        spot_price=spot_px,
        spot_open=spot_open,
        ts_ns=ts_ns,
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
    )
    assert abs(fv_prod.p_up - p_ref_exact) < 1e-4


def test_har_vol_clamping_seasonality_and_warmup_fallback() -> None:
    """Cold start, partial warmup, extreme vol clamping, and UTC seasonality behave cleanly."""
    w_start_ms = UTC_09_START_SEC * 1000
    ts_ns = w_start_ms * NS_PER_MS

    # 0 bars -> default_sigma_1m_bps=6.0
    empty = HarMr1hTracker()
    assert empty.estimate_sigma_1m_bps(ts_ns) == pytest.approx(6.0)
    assert empty.compute_pre_open_mr(ts_ns) == pytest.approx(0.0)

    # Partial warmup (30 bars) -> finite, clamped, no NaN
    partial = HarMr1hTracker()
    partial.seed_closed_1m_bars(
        _make_synthetic_bars(w_start_ms - MS_PER_MIN, count=30, osc_bps=5.0, hl_bps=8.0),
        now_ns=ts_ns,
    )
    sig_partial = partial.estimate_sigma_1m_bps(ts_ns, utc_hour=9)
    assert math.isfinite(sig_partial)
    assert 2.0 <= sig_partial <= 65.0

    # UTC seasonality: US open UTC 14 (hr_mult=1.538) > calm UTC 10 (hr_mult=0.691)
    assert partial.estimate_sigma_1m_bps(ts_ns, utc_hour=14) > partial.estimate_sigma_1m_bps(
        ts_ns, utc_hour=10
    )

    # Extreme low vol clamped to min_sigma_1m_bps=2.0; extreme high clamped to max_sigma_1m_bps=65.0
    quiet = HarMr1hTracker()
    quiet.seed_closed_1m_bars(
        _make_synthetic_bars(w_start_ms - MS_PER_MIN, count=100, osc_bps=0.05, hl_bps=0.1),
        now_ns=ts_ns,
    )
    assert quiet.estimate_sigma_1m_bps(ts_ns, utc_hour=10) == pytest.approx(2.0)

    wild = HarMr1hTracker()
    wild.seed_closed_1m_bars(
        _make_synthetic_bars(w_start_ms - MS_PER_MIN, count=100, osc_bps=120.0, hl_bps=180.0),
        now_ns=ts_ns,
    )
    assert wild.estimate_sigma_1m_bps(ts_ns, utc_hour=14) == pytest.approx(65.0)


# ---------------------------------------------------------------------------
# 2. Intra-hour effective variance time monotonicity & late-hour decay
# ---------------------------------------------------------------------------


def test_eff_tau_min_monotonicity_interpolation_and_late_decay() -> None:
    """eff_tau_min is exact at integer minutes, strictly decreasing, and decays late-hour."""
    assert eff_tau_min(0.0) == pytest.approx(60.0, abs=1e-9)
    assert eff_tau_min(-10.0) == pytest.approx(60.0, abs=1e-9)
    assert eff_tau_min(3600.0) == pytest.approx(0.0)
    assert eff_tau_min(3700.0) == pytest.approx(0.0)

    # Exact match at every integer minute m=0..59
    for m in range(60):
        assert eff_tau_min(m * 60.0) == pytest.approx(EFF_TAU_BY_MIN[m], abs=1e-12)

    # Strict monotonicity across 5-second grid from 0s to 3600s
    vals = [eff_tau_min(float(sec)) for sec in range(0, 3601, 5)]
    for earlier, later in zip(vals[:-1], vals[1:], strict=True):
        assert earlier > later

    # Smooth midpoint interpolation inside minute 30
    mid_30 = eff_tau_min(30 * 60.0 + 30.0)
    assert mid_30 == pytest.approx(0.5 * (EFF_TAU_BY_MIN[30] + EFF_TAU_BY_MIN[31]), abs=1e-12)

    # Late-hour decay: final 5 minutes & final minute have substantially less variance than raw time
    assert eff_tau_min(55 * 60.0) < 4.0  # < 5 raw minutes
    assert eff_tau_min(59 * 60.0) == pytest.approx(MIN_VAR_RATIO_BY_MIN[59], abs=1e-12)
    assert eff_tau_min(59 * 60.0) < 0.70  # ~0.619 vs 1.0 raw minute


# ---------------------------------------------------------------------------
# 3. Merton jump-diffusion + negative-beta Pre-Open MR & strictly zero overlap
# ---------------------------------------------------------------------------


def test_merton_tails_pre_open_mr_sign_and_zero_overlap() -> None:
    """Overbought lowers P(Up), oversold raises P(Up), and c[i-1] has zero overlap with o[i]."""
    # Merton symmetry & leptokurtic tail discounting vs Gaussian
    assert merton_cdf(0.0) == pytest.approx(0.5)
    assert merton_cdf(2.5) + merton_cdf(-2.5) == pytest.approx(1.0, abs=1e-12)
    assert merton_cdf(3.0) < norm_cdf(3.0)  # Fat-tail jump discounts extreme lock probabilities
    assert merton_cdf(-3.0) > norm_cdf(-3.0)

    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC
    t_eval_ns = w_start_ns + 120 * NS_PER_SEC

    # Overbought pre-open (moderate positive drift + buyer-heavy OFI, unsaturated)
    overbought = HarMr1hTracker()
    ob_bars = _make_synthetic_bars(
        w_start_ms - MS_PER_MIN,
        count=300,
        base_price=90_000.0,
        drift_bps_per_bar=+0.55,
        osc_bps=6.0,
        hl_bps=8.0,
        volume=50.0,
        taker_buy_frac=0.62,
    )
    overbought.seed_closed_1m_bars(ob_bars, now_ns=w_start_ns)
    mr_ob = overbought.compute_pre_open_mr(w_start_ns)
    p_ob = overbought.fair_prob_up(
        spot_price=95_000.0,
        spot_open=95_000.0,
        ts_ns=t_eval_ns,
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
    )

    # Oversold pre-open (moderate negative drift + seller-heavy OFI)
    oversold = HarMr1hTracker()
    os_bars = _make_synthetic_bars(
        w_start_ms - MS_PER_MIN,
        count=300,
        base_price=98_000.0,
        drift_bps_per_bar=-0.55,
        osc_bps=6.0,
        hl_bps=8.0,
        volume=50.0,
        taker_buy_frac=0.38,
    )
    oversold.seed_closed_1m_bars(os_bars, now_ns=w_start_ns)
    mr_os = oversold.compute_pre_open_mr(w_start_ns)
    p_os = oversold.fair_prob_up(
        spot_price=95_000.0,
        spot_open=95_000.0,
        ts_ns=t_eval_ns,
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
    )

    assert 1.0 < mr_ob < 3.0
    assert -3.0 < mr_os < -1.0
    assert p_ob < 0.50 < p_os  # Negative beta_mr fades overbought / buys oversold!

    # Strictly zero overlap: adding bar i (open_ms == w_start_ms) with wild open/close MUST NOT
    # alter compute_pre_open_mr(w_start_ns) by even 1e-15!
    overbought.seed_closed_1m_bars(
        [
            Closed1mBar(
                open_ms=w_start_ms,
                open=120_000.0,
                high=125_000.0,
                low=80_000.0,
                close=82_000.0,
                volume=9999.0,
                taker_buy_base=100.0,
            )
        ],
        now_ns=w_start_ns + 2 * 60 * NS_PER_SEC,
    )
    assert overbought.compute_pre_open_mr(w_start_ns) == pytest.approx(mr_ob, abs=1e-15)

    # Quote-only stream (volume=0) gracefully defaults OFI z-score to 0.0 (no NaN)
    no_vol = HarMr1hTracker()
    no_vol.seed_closed_1m_bars(
        _make_synthetic_bars(
            w_start_ms - MS_PER_MIN,
            count=300,
            base_price=90_000.0,
            drift_bps_per_bar=+0.55,
            osc_bps=6.0,
            hl_bps=8.0,
            volume=0.0,
            taker_buy_frac=0.0,
        ),
        now_ns=w_start_ns,
    )
    mr_novol = no_vol.compute_pre_open_mr(w_start_ns)
    assert math.isfinite(mr_novol)
    assert 0.5 < mr_novol < mr_ob  # Still positive from returns, smaller without extreme OFI


# ---------------------------------------------------------------------------
# 4. Funding-hour skip (00/08/16 UTC) vs active trading hour (09 UTC)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start_sec", "should_trade"),
    [
        (UTC_00_START_SEC, False),
        (UTC_08_START_SEC, False),
        (UTC_16_START_SEC, False),
        (UTC_09_START_SEC, True),
    ],
)
def test_funding_hour_skip_and_active_utc_hour(start_sec: int, should_trade: bool) -> None:
    """UTC hours 00, 08, 16 block entry; UTC 09 emits PlaceTakerBuy under identical conditions."""
    w_start_ms = start_sec * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC
    t_eval_ns = w_start_ns + 2100 * NS_PER_SEC  # 35 min elapsed

    tracker = HarMr1hTracker()
    bars = _make_synthetic_bars(
        w_start_ms - MS_PER_MIN, count=300, base_price=95_000.0, osc_bps=4.0, hl_bps=6.0
    )
    open_px = bars[-1].close
    bars.append(
        Closed1mBar(w_start_ms, open_px, open_px * 1.0005, open_px * 0.9995, open_px * 1.0002)
    )
    tracker.seed_closed_1m_bars(bars, now_ns=t_eval_ns)

    sm = Btc1hHarMrStateMachine("0xcond", w_start_ns, w_end_ns, Btc1hHarMrParams(), tracker=tracker)
    # Spot well above open -> model P(Up) ~0.85+ while book ask is cheap at 0.72
    assert sm.on_spot_tick(open_px * 1.0025, t_eval_ns) == []
    acts = sm.on_book_update(t_eval_ns, *_book_pair(0.71, spread=0.01))

    if should_trade:
        assert len(acts) == 1
        assert isinstance(acts[0], PlaceTakerBuy)
        assert acts[0].outcome == "Up"
        assert acts[0].intent == OrderIntent.BUILD
    else:
        assert acts == []
        assert sm.blocked_by_reason["skip_utc_hour"] == 1


# ---------------------------------------------------------------------------
# 5. on_spot_tick zero micro-cancels invariant & exact spot_open anchoring
# ---------------------------------------------------------------------------


def test_on_spot_tick_always_empty_and_spot_open_not_overwritten() -> None:
    """on_spot_tick ALWAYS returns [] (zero micro-cancels); exact 1h open is never overwritten."""
    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC

    tracker = HarMr1hTracker()
    sm = Btc1hHarMrStateMachine(
        "0xcond_nomicro",
        w_start_ns,
        w_end_ns,
        Btc1hHarMrParams(tp_lock_enabled=True, tp_max_opp_price=0.05),
        tracker=tracker,
    )

    # First tick right at hour open anchors exact 1h open
    assert sm.on_spot_tick(95_000.0, w_start_ns + 500 * NS_PER_MS) == []
    assert sm.spot_open == pytest.approx(95_000.0)

    # Dirty mid-window restart set_spot_open MUST NOT overwrite anchored open
    sm.set_spot_open(99_999.0, clean=False)
    sm.set_spot_open(98_888.0, clean=True)
    assert sm.spot_open == pytest.approx(95_000.0)

    # Open a resting TP_LOCK maker order and hit it with violent spot shocks across minute rollovers
    sm.on_fill(
        "Up", 5.0, 0.75, is_taker=True, ts_ns=w_start_ns + 1500 * NS_PER_SEC, client_order_id="T1"
    )
    t_tp = w_start_ns + 1600 * NS_PER_SEC
    acts = sm.on_book_update(t_tp, BookTop(0.95, 0.96), BookTop(0.04, 0.05))
    assert (
        len(acts) == 1
        and isinstance(acts[0], PlaceMakerBid)
        and acts[0].intent == OrderIntent.TP_LOCK
    )
    sm.on_order_acked("M1", "Down", 0.04, 5.0, OrderIntent.TP_LOCK, t_tp)

    # Violent +/-2% ticks crossing minute boundaries MUST still return [] (zero micro-cancels)
    for k, px in enumerate((93_000.0, 97_500.0, 91_000.0, 98_200.0)):
        t_tick = t_tp + k * 65 * NS_PER_SEC
        assert sm.on_spot_tick(px, t_tick, BookTop(0.95, 0.96), BookTop(0.04, 0.05)) == []
    assert sm.active_order is not None
    assert sm.cancels_by_reason == {}
    assert tracker.bar_count >= 3

    # Separate mid-window restart check: dirty clean=False is rejected when no 1h open bar exists
    sm_dirty = Btc1hHarMrStateMachine("0xdirty", w_start_ns, w_end_ns, Btc1hHarMrParams())
    sm_dirty.set_spot_open(96_500.0, clean=False)
    assert sm_dirty.spot_open is None


# ---------------------------------------------------------------------------
# 6. Exact theta=0.01 EV gate, PlaceTakerBuy BUILD, 0 SELL & strategy interface
# ---------------------------------------------------------------------------


def test_ev_gate_theta_001_taker_buy_and_zero_sell_invariant() -> None:
    """Exact theta=0.01 EV gate fires PlaceTakerBuy(BUILD) and NEVER emits any SELL order."""
    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC
    t_eval_ns = w_start_ns + 2400 * NS_PER_SEC  # 40 min elapsed

    tracker = HarMr1hTracker()
    bars = _make_synthetic_bars(
        w_start_ms - MS_PER_MIN, count=300, base_price=95_000.0, osc_bps=4.0, hl_bps=6.0
    )
    open_px = bars[-1].close
    bars.append(
        Closed1mBar(w_start_ms, open_px, open_px * 1.001, open_px * 0.999, open_px * 1.0005)
    )
    tracker.seed_closed_1m_bars(bars, now_ns=t_eval_ns)

    params = Btc1hHarMrParams(
        entry_start_sec=1440.0,
        entry_cutoff_sec=120.0,
        early_p_min=0.65,
        late_p_min=0.65,
        entry_max_price=0.95,
        min_taker_ev=0.020,
        taker_slip_cap=0.02,
        taker_fee_theta=0.01,
        max_entries_per_window=1,
        order_size=5.0,
        max_net_shares=5.0,
        tp_lock_enabled=True,
        tp_max_opp_price=0.01,
        tp_min_lock_profit=0.05,
    )
    sm = Btc1hHarMrStateMachine("0xev_test", w_start_ns, w_end_ns, params, tracker=tracker)

    spot_now = open_px * 1.0016
    assert sm.on_spot_tick(spot_now, t_eval_ns) == []
    fv = tracker.fair_value(
        spot_price=spot_now,
        spot_open=open_px,
        ts_ns=t_eval_ns,
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
    )
    assert 0.72 < fv.p_up < 0.90

    # Complement desync (>= 1.5c) blocks before entry
    desync_up, desync_dn = BookTop(0.68, 0.69), BookTop(0.28, 0.29)  # 0.68 + 0.29 = 0.97
    assert sm.on_book_update(t_eval_ns, desync_up, desync_dn) == []
    assert sm.blocked_by_reason["complement_desync"] == 1

    # Find ask where EV is strictly BELOW 0.020 -> blocked with insufficient_ev
    ask_too_high = round(fv.p_up - 0.010, 2)
    assert fv.p_up - effective_taker_ask(ask_too_high, 0.01) < 0.020
    assert sm.on_book_update(t_eval_ns + NS_PER_SEC, *_book_pair(ask_too_high - 0.01)) == []
    assert sm.blocked_by_reason["insufficient_ev"] == 1

    # Ask where EV is strictly ABOVE 0.020 -> triggers PlaceTakerBuy(BUILD)
    ask_good = round(fv.p_up - 0.035, 2)
    assert fv.p_up - effective_taker_ask(ask_good, 0.01) >= 0.020
    t_buy = t_eval_ns + 2 * NS_PER_SEC
    acts = sm.on_book_update(t_buy, *_book_pair(ask_good - 0.01))
    all_actions: list[object] = list(acts)
    assert len(acts) == 1
    act = acts[0]
    assert isinstance(act, PlaceTakerBuy)
    assert act.outcome == "Up"
    assert act.shares == pytest.approx(5.0)
    assert act.max_price >= ask_good - 1e-9
    assert act.max_price <= min(0.99, round(ask_good + 0.02, 4)) + 1e-9
    assert effective_taker_ask(act.max_price, 0.01) <= fv.p_up - params.min_taker_ev + 1e-9
    assert act.intent == OrderIntent.BUILD
    assert sm.phase == WindowPhase.BUILDING

    # In-flight taker guard prevents duplicate submission on immediate next tick
    sm.on_taker_submitted("T-1", t_buy, shares=5.0, intent=OrderIntent.BUILD)
    assert sm.on_book_update(t_buy + 200 * NS_PER_MS, *_book_pair(ask_good - 0.01)) == []

    # Fill taker order -> max_entries_per_window=1 blocks any second entry
    fee = 5.0 * 0.01 * ask_good * (1.0 - ask_good)
    sm.on_fill(
        "Up",
        5.0,
        ask_good,
        is_taker=True,
        ts_ns=t_buy + 300 * NS_PER_MS,
        fee=fee,
        client_order_id="T-1",
    )
    assert sm.taker_fills == 1
    assert sm.entries_count == 1
    assert sm.up_shares == pytest.approx(5.0)
    assert sm.dominant_side == "Up"
    assert sm.opposite_side == "Down"
    assert sm.dominant_vwap == pytest.approx(ask_good)
    assert sm.sizing_frozen is True
    assert sm.open_inventory_value_usdc() == pytest.approx(5.0 * ask_good)
    assert sm.on_book_update(t_buy + 2 * NS_PER_SEC, *_book_pair(ask_good - 0.01)) == []
    assert sm.blocked_by_reason["max_entries"] >= 1

    # Optional TP_LOCK at 0.01 + merge lifecycle
    t_tp = t_buy + 30 * NS_PER_SEC
    tp_acts = sm.on_book_update(t_tp, BookTop(0.98, 0.99), BookTop(0.01, 0.02))
    all_actions.extend(tp_acts)
    assert len(tp_acts) == 1 and isinstance(tp_acts[0], PlaceMakerBid)
    assert tp_acts[0].outcome == "Down" and tp_acts[0].price == pytest.approx(0.01)
    assert tp_acts[0].intent == OrderIntent.TP_LOCK
    sm.on_order_acked("M-TP", "Down", 0.01, 5.0, OrderIntent.TP_LOCK, t_tp)
    sm.on_order_venue_accepted("M-TP", t_tp + 100 * NS_PER_MS)
    sm.on_fill("Down", 5.0, 0.01, is_taker=False, ts_ns=t_tp + NS_PER_SEC, client_order_id="M-TP")
    assert sm.tp_cycles == 1

    merge_acts = sm.on_timer(t_tp + 2 * NS_PER_SEC)
    all_actions.extend(merge_acts)
    assert any(
        isinstance(a, RequestMerge) and a.matched_shares == pytest.approx(5.0) for a in merge_acts
    )
    sm.on_merge_confirmed(5.0)
    assert sm.merged_shares == pytest.approx(5.0)
    assert sm.up_shares == 0.0 and sm.dn_shares == 0.0

    # Window expiry
    exp_acts = sm.on_timer(w_end_ns)
    all_actions.extend(exp_acts)
    assert sm.phase == WindowPhase.EXPIRED

    # Strict 0 SELL invariant across all actions
    allowed = (PlaceTakerBuy, PlaceMakerBid, CancelOrder, RequestMerge)
    for a in all_actions:
        assert isinstance(a, allowed)
        assert not hasattr(a, "side") or getattr(a, "side", "BUY") == "BUY"

    # Verify full BuyOnlyFavoriteMMStrategy interface telemetry
    snap = sm.pricing_snapshot()
    metrics = sm.get_metrics()
    assert snap["pricing_mode"] == "har_mr"
    assert snap["spot_twap_open"] == pytest.approx(open_px)
    assert snap["sigma_1m_bps"] is not None
    assert snap["p_twap_bs_up"] is not None
    assert metrics["phase"] == "EXPIRED"
    assert metrics["taker_fills"] == 1
    assert metrics["maker_fills"] == 1
    assert metrics["merged_shares"] == pytest.approx(5.0)


def test_dynamic_p_min_ramp_and_both_side_mr_entry() -> None:
    """Full-hour dynamic ramp allows early Pre-Open MR Down entry when overbought."""
    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC

    params = Btc1hHarMrParams(
        entry_start_sec=60.0,
        ramp_end_sec=2700.0,
        early_p_min=0.45,
        late_p_min=0.75,
        min_taker_ev=0.020,
    )
    assert params.dynamic_p_min(60.0) == pytest.approx(0.45)
    assert params.dynamic_p_min(1380.0) == pytest.approx(0.60)
    assert params.dynamic_p_min(2700.0) == pytest.approx(0.75)
    assert params.dynamic_p_min(3300.0) == pytest.approx(0.75)

    tracker = HarMr1hTracker()
    ob_bars = _make_synthetic_bars(
        w_start_ms - MS_PER_MIN,
        count=300,
        base_price=90_000.0,
        drift_bps_per_bar=+2.5,
        osc_bps=3.0,
        hl_bps=5.0,
        volume=60.0,
        taker_buy_frac=0.70,
    )
    open_px = ob_bars[-1].close
    ob_bars.append(Closed1mBar(w_start_ms, open_px, open_px * 1.0002, open_px * 0.9998, open_px))
    t_early = w_start_ns + 90 * NS_PER_SEC
    tracker.seed_closed_1m_bars(ob_bars, now_ns=t_early)

    sm = Btc1hHarMrStateMachine("0xmr_dn", w_start_ns, w_end_ns, params, tracker=tracker)
    sm.on_spot_tick(open_px, t_early)
    # Book prices Up/Down symmetrically at 0.50/0.51; strong overbought MR pushes P(Down) > 0.55!
    acts = sm.on_book_update(t_early, BookTop(0.50, 0.51), BookTop(0.49, 0.50))
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Down"
    assert acts[0].intent == OrderIntent.BUILD


# ---------------------------------------------------------------------------
# 7. Fail-open graceful degradation to Pure-Poly 1h when spot is stale/missing
# ---------------------------------------------------------------------------


def test_fail_open_pure_poly_when_spot_stale_or_missing() -> None:
    """When spot is stale or spot_open is missing, degrades cleanly to Pure-Poly 1h Taker."""
    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC

    # Case A: fail_open_pure_poly=False blocks cleanly on missing spot_open / stale spot
    sm_closed = Btc1hHarMrStateMachine(
        "0xfail_closed",
        w_start_ns,
        w_end_ns,
        Btc1hHarMrParams(fail_open_pure_poly=False),
    )
    t_mid = w_start_ns + 1500 * NS_PER_SEC
    assert sm_closed.on_book_update(t_mid, *_book_pair(0.83)) == []
    assert sm_closed.blocked_by_reason["spot_open_missing"] == 1
    sm_closed.set_spot_open(95_000.0, clean=True)
    sm_closed.on_spot_tick(95_500.0, t_mid - 10 * NS_PER_SEC)  # 10s stale > 5s
    assert sm_closed.on_book_update(t_mid, *_book_pair(0.83)) == []
    assert sm_closed.blocked_by_reason["spot_stale"] == 1

    # Case B: fail_open_pure_poly=True degrades to Pure-Poly 1h ([0.78, 0.94], hold>=30s, flips<=1)
    sm_open = Btc1hHarMrStateMachine(
        "0xfail_open",
        w_start_ns,
        w_end_ns,
        Btc1hHarMrParams(fail_open_pure_poly=True),
    )
    # Ask below 0.78 -> price_out_of_band
    assert sm_open.on_book_update(t_mid, *_book_pair(0.74)) == []
    assert sm_open.blocked_by_reason["price_out_of_band"] == 1

    # Ask at 0.84 -> first tick starts 30s hold timer (lead_hold_short)
    assert sm_open.on_book_update(t_mid + 5 * NS_PER_SEC, *_book_pair(0.83)) == []
    assert sm_open.blocked_by_reason["lead_hold_short"] == 1

    # After 20s (< 30s) -> still lead_hold_short
    assert sm_open.on_book_update(t_mid + 25 * NS_PER_SEC, *_book_pair(0.83)) == []
    assert sm_open.blocked_by_reason["lead_hold_short"] == 2

    # After 35s (>= 30s) -> fires Pure-Poly fallback PlaceTakerBuy(Up)
    acts = sm_open.on_book_update(t_mid + 40 * NS_PER_SEC, *_book_pair(0.83))
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Up"
    assert acts[0].max_price == pytest.approx(0.86)
    assert acts[0].intent == OrderIntent.BUILD
    assert sm_open.pricing_snapshot()["pricing_mode"] == "pure_poly_fallback"

    # Excess lead flips (> 1) blocks fail-open fallback
    sm_flip = Btc1hHarMrStateMachine("0xflip", w_start_ns, w_end_ns, Btc1hHarMrParams())
    sm_flip.on_book_update(w_start_ns + 600 * NS_PER_SEC, *_book_pair(0.62))  # lead Up
    sm_flip.on_book_update(w_start_ns + 700 * NS_PER_SEC, *_book_pair(0.35))  # flip 1 -> Down
    sm_flip.on_book_update(w_start_ns + 800 * NS_PER_SEC, *_book_pair(0.65))  # flip 2 -> Up
    assert sm_flip.total_lead_flips == 2
    assert sm_flip.on_book_update(t_mid, *_book_pair(0.83)) == []
    assert sm_flip.blocked_by_reason["max_lead_flips"] == 1


# ---------------------------------------------------------------------------
# 8. Replay on sample live gcp_live.db 1h window + REST parser + config schema
# ---------------------------------------------------------------------------


def test_live_window_replay_embedded_and_gcp_db() -> None:
    """Replay confirms exact spot_open anchoring and positive-EV execution on Dec 7 live tape."""
    # Part A: Self-contained embedded replay modeled directly on gcp_live.db window 0x012ad6f2d48e
    # (UTC 23:00, Up winner, exact 1h open = 45808.40, spot rallies to ~46050 at t_rel=1445s).
    ws_s = 1_796_598_000  # 2026-12-06 23:00:00 UTC
    ws_ms = ws_s * 1000
    ws_ns = ws_s * NS_PER_SEC
    we_ns = (ws_s + 3600) * NS_PER_SEC

    tracker = HarMr1hTracker()
    pre_bars = _make_synthetic_bars(
        ws_ms - MS_PER_MIN,
        count=240,
        base_price=45_900.0,
        drift_bps_per_bar=-0.08,
        osc_bps=8.0,
        hl_bps=11.0,
    )
    tracker.seed_closed_1m_bars(pre_bars, now_ns=ws_ns)
    exact_open = 45_808.40
    # Hour-open 1m bar anchors exact spot_open
    tracker.seed_closed_1m_bars(
        [
            Closed1mBar(
                ws_ms, exact_open, 45_840.0, 45_790.0, 45_830.0, volume=30.0, taker_buy_base=16.0
            )
        ],
        now_ns=ws_ns + 60 * NS_PER_SEC,
    )

    sm = Btc1hHarMrStateMachine("0x012ad6f2d48e", ws_ns, we_ns, Btc1hHarMrParams(), tracker=tracker)
    assert sm.spot_open == pytest.approx(exact_open)

    t_entry = ws_ns + 1445 * NS_PER_SEC
    assert sm.on_spot_tick(46_110.0, t_entry) == []
    acts = sm.on_book_update(t_entry, BookTop(0.84, 0.85), BookTop(0.15, 0.16))
    assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Up"
    assert acts[0].max_price == pytest.approx(0.86)
    snap = sm.pricing_snapshot()
    assert snap["p_model_up"] is not None
    assert snap["p_model_up"] - effective_taker_ask(0.85, 0.01) >= 0.020

    # Part B: Full tick-by-tick replay on real gcp_live.db when available on disk
    if LIVE_DB_PATH.exists():
        conn = sqlite3.connect(str(LIVE_DB_PATH))
        try:
            spot_rows = conn.execute(
                "SELECT ts_ms, btc_mid FROM market_tape "
                "WHERE symbol='BTC' AND btc_mid IS NOT NULL AND btc_mid > 0 ORDER BY ts_ms"
            ).fetchall()
            # Replay 0x012ad6f2d48e (UTC 23, Up winner) and 0x01808986a6b2 (UTC 00 funding skip)
            cids = conn.execute(
                "SELECT DISTINCT condition_id, winner FROM window_results "
                "WHERE symbol='BTC' AND interval_mins=60 "
                "AND (condition_id LIKE '0x012ad6f2d48e%' OR condition_id LIKE '0x01808986a6b2%')"
            ).fetchall()
            checked_live = 0
            for cid, winner in cids:
                tape = conn.execute(
                    "SELECT ts_ms, window_start_sec, window_end_sec, btc_mid, spot_open, "
                    "up_bid, up_ask, dn_bid, dn_ask FROM market_tape "
                    "WHERE condition_id=? AND btc_mid IS NOT NULL AND up_bid > 0 AND dn_bid > 0 "
                    "ORDER BY ts_ms",
                    (cid,),
                ).fetchall()
                if not tape:
                    continue
                checked_live += 1
                w0_s, w1_s = int(tape[0][1]), int(tape[0][2])
                t_live = HarMr1hTracker(maxlen=1500)
                for ts_ms, px in spot_rows:
                    if ts_ms < w0_s * 1000:
                        t_live.on_spot_tick(float(px), int(ts_ms) * NS_PER_MS)
                sm_live = Btc1hHarMrStateMachine(
                    cid,
                    w0_s * NS_PER_SEC,
                    w1_s * NS_PER_SEC,
                    Btc1hHarMrParams(),
                    tracker=t_live,
                )
                filled_side: str | None = None
                filled_ask: float = 0.0
                for ts_ms, _, _, bmid, _so, ub, ua, db_, da in tape:
                    ts_ns = int(ts_ms) * NS_PER_MS
                    assert sm_live.on_spot_tick(float(bmid), ts_ns) == []
                    out = sm_live.on_book_update(
                        ts_ns,
                        BookTop(float(ub), float(ua)),
                        BookTop(float(db_), float(da)),
                    )
                    if out and isinstance(out[0], PlaceTakerBuy) and filled_side is None:
                        filled_side = out[0].outcome
                        filled_ask = float(ua) if filled_side == "Up" else float(da)
                        sm_live.on_fill(
                            filled_side,
                            out[0].shares,
                            filled_ask,
                            True,
                            ts_ns,
                            client_order_id="L1",
                        )
                assert sm_live.spot_open is not None and sm_live.spot_open > 0.0
                if cid.startswith("0x01808986a6b2"):
                    # UTC 00 funding hour must be skipped cleanly
                    assert filled_side is None
                    assert sm_live.blocked_by_reason.get("skip_utc_hour", 0) > 0
                elif cid.startswith("0x012ad6f2d48e"):
                    assert filled_side == winner == "Up"
                    assert 1.0 - effective_taker_ask(filled_ask, 0.01) > 0.0
            assert checked_live == 2
        finally:
            conn.close()


def test_binance_1m_kline_parser_and_failsafe_fetch() -> None:
    """parse_binance_1m_klines drops forming bars and extracts volume/taker_buy_base."""
    t0_ms = UTC_09_START_SEC * 1000
    now_ms = t0_ms + 90_000  # 1m30s past t0: bar 0 is closed, bar 1 is STILL FORMING
    raw = [
        [
            t0_ms,
            "95000.0",
            "95100.0",
            "94950.0",
            "95050.0",
            "12.5",
            t0_ms + 59_999,
            "0",
            100,
            "7.5",
        ],
        [
            t0_ms + 60_000,
            "95050.0",
            "95200.0",
            "95040.0",
            "95180.0",
            "8.0",
            t0_ms + 119_999,
            "0",
            50,
            "5.0",
        ],
    ]
    parsed = parse_binance_1m_klines(raw, now_ms=now_ms)
    assert len(parsed) == 1
    assert parsed[0].open_ms == t0_ms
    assert parsed[0].open == pytest.approx(95_000.0)
    assert parsed[0].volume == pytest.approx(12.5)
    assert parsed[0].taker_buy_base == pytest.approx(7.5)

    # Unreachable base_urls never raises and returns []
    assert fetch_binance_1m_klines(
        "BTCUSDT", limit=10, timeout_sec=0.1, base_urls=("http://127.0.0.1:1",)
    ) == []


def test_config_json_and_params_validation() -> None:
    """config/research/btc_1h_har_mr_taker.json validates cleanly against params schemas."""
    cfg_path = (
        Path(__file__).resolve().parents[1] / "config" / "research" / "btc_1h_har_mr_taker.json"
    )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["symbol"] == "BTC"
    assert raw["interval_mins"] == 60
    assert raw["strategy_type"] == "btc_1h_har_mr"
    assert "har_mr_1h" in raw

    har_params = Btc1hHarMrParams.model_validate(raw["har_mr_1h"])
    assert har_params.entry_start_sec == pytest.approx(1800.0)
    assert har_params.entry_cutoff_sec == pytest.approx(120.0)
    assert har_params.early_p_min == pytest.approx(0.72)
    assert har_params.late_p_min == pytest.approx(0.66)
    assert har_params.entry_max_price == pytest.approx(0.94)
    assert har_params.min_taker_ev == pytest.approx(0.020)
    assert har_params.skip_utc_hours == (0, 8, 16)
    assert har_params.skip_settlement_utc_hours == (0, 8, 16)
    assert har_params.use_rv60_vol_floor is True
    assert har_params.use_student_t_cdf is True
    assert har_params.fail_open_pure_poly is False
    assert har_params.sl_enabled is False
    assert har_params.tp_lock_enabled is False
    assert har_params.min_merge_shares == pytest.approx(1.0)

    # Full StrategyParams validation now loads strategy_type="btc_1h_har_mr" natively
    sp = StrategyParams.model_validate(raw)
    assert sp.symbol == "BTC"
    assert sp.interval_mins == 60
    assert sp.strategy_type == "btc_1h_har_mr"
    assert sp.taker_fee_theta == pytest.approx(0.01)
    assert sp.har_mr_1h is not None

    # Extra unknown field in Btc1hHarMrParams must be rejected (extra="forbid")
    with pytest.raises(ValidationError):
        Btc1hHarMrParams.model_validate({"unknown_key": 123})
    with pytest.raises(ValidationError):
        Btc1hHarMrParams(skip_utc_hours=(25,))


def test_service_hybrid_manifest_per_slot_binance_isolation() -> None:
    """Per-slot use_binance_feed enables Binance ONLY for HAR-MR-1h."""
    import gc

    from poly_mm.service import build_multi_strategy_runtime, load_service_manifest

    root = Path(__file__).resolve().parents[1]
    hybrid_manifest = load_service_manifest(
        root / "config" / "research" / "live_service_btc_hybrid_1h_har.json"
    )
    rt = build_multi_strategy_runtime(hybrid_manifest, dry_run=True, tg_enabled=False)
    try:
        assert rt.use_binance_feed is True
        assert rt.warmup.har_mr_count == 23
        assert set(rt.warmup.symbols) == {"BTC", "ETH"}
        assert rt.worker is not None
        assert rt.worker.min_merge_shares == pytest.approx(1.0)

        by_id = {str(slot.strategy_id): slot for slot in rt.slots}
        assert set(by_id) == {
            "POLY-HAR-BTC60M",
            "POLY-HAR-BTC4H",
            "POLY-LIVE-CREV5M",
            "POLY-LIVE-RGMM5M",
            "POLY-LIVE-CREV15M",
            "POLY-LIVE-CLASSIC5M",
            "POLY-PURE-BTC15M",
            "POLY-ALMACH-BTC5M",
            "POLY-PAPER-RGMM15M",
            "POLY-PAPER-PO2BTC5M",
            "POLY-PAPER-PO3ETH5M",
            "POLY-PAPER-V2BTC5M",
            "POLY-PAPER-V2ETH5M",
            "POLY-PAPER-V2BTC15M",
            "POLY-PAPER-V2ETH15M",
            "POLY-PAPER-C1FLB15M",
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
        }
        for v2_id, version in (
            ("POLY-PAPER-V2BTC5M", "v2_5m"),
            ("POLY-PAPER-V2ETH5M", "v2_5m"),
            ("POLY-PAPER-V2BTC15M", "v2_15m"),
            ("POLY-PAPER-V2ETH15M", "v2_15m"),
        ):
            v2_slot = by_id[v2_id]
            assert v2_slot.mode == "paper"
            assert v2_slot.strategy.params.preopen_mr_5m["signal_version"] == version
        assert by_id["POLY-PURE-BTC15M"].strategy.use_binance_feed is False
        assert by_id["POLY-HAR-BTC60M"].strategy.use_binance_feed is True
        assert by_id["POLY-HAR-BTC4H"].strategy.use_binance_feed is True
        assert by_id["POLY-ALMACH-BTC5M"].strategy.use_binance_feed is True

        har_strat = by_id["POLY-HAR-BTC60M"].strategy
        sm = har_strat._create_state_machine(
            condition_id="0xtest_har_1h",
            window_start_ns=1_765_094_400_000_000_000,
            window_end_ns=1_765_098_000_000_000_000,
        )
        assert isinstance(sm, Btc1hHarMrStateMachine)
        assert sm.tracker is har_strat._har_mr_tracker
    finally:
        rt.close()
        del rt
        gc.collect()

    pure_manifest = load_service_manifest(
        root / "config" / "research" / "live_service_btc_multi.json"
    )
    rt_pure = build_multi_strategy_runtime(pure_manifest, dry_run=True, tg_enabled=False)
    try:
        assert rt_pure.use_binance_feed is False
        assert rt_pure.warmup.har_mr_count == 0
        assert rt_pure.worker is not None
        assert rt_pure.worker.min_merge_shares == pytest.approx(1.0)
        assert all(not slot.strategy.use_binance_feed for slot in rt_pure.slots)
    finally:
        rt_pure.close()
        del rt_pure
        gc.collect()


def test_preopen_mr_5m_spot_tick_and_probe_bounds() -> None:
    """PreOpenMr5mStateMachine accepts 4-arg on_spot_tick and bounds probes to pre-open."""
    from poly_mm.preopen_mr_5m import PreOpenMr5mParams, PreOpenMr5mStateMachine

    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 300 * NS_PER_SEC

    tracker = HarMr1hTracker()
    # Strong oversold drift -> positive MR_Price4 score (>= +0.87) -> buys Up
    bars = _make_synthetic_bars(
        w_start_ms - 2 * MS_PER_MIN,
        count=260,
        base_price=98_000.0,
        drift_bps_per_bar=-1.2,
        osc_bps=3.0,
        hl_bps=6.0,
        volume=50.0,
        taker_buy_frac=0.35,
    )
    tracker.seed_closed_1m_bars(bars, now_ns=w_start_ns - 60 * NS_PER_SEC)

    sm = PreOpenMr5mStateMachine(
        condition_id="0xpreopen_test",
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
        params=PreOpenMr5mParams(),
        tracker=tracker,
    )
    book_up = BookTop(bid=0.49, ask=0.50, bid_size=100.0, ask_size=100.0)
    book_dn = BookTop(bid=0.49, ask=0.50, bid_size=100.0, ask_size=100.0)

    # 4-arg on_spot_tick at t_rel = -90s emits probe_90s without raising TypeError
    actions_90 = sm.on_spot_tick(95_000.0, w_start_ns - 90 * NS_PER_SEC, book_up, book_dn)
    assert actions_90 == []
    probes_90 = sm.drain_probes()
    assert len(probes_90) == 1
    assert probes_90[0]["tag"] == "probe_90s"

    # 4-arg on_spot_tick at t_rel = -68s emits probe_65s and PlaceTakerBuy("Up")
    actions_68 = sm.on_spot_tick(95_000.0, w_start_ns - 68 * NS_PER_SEC, book_up, book_dn)
    probes_68 = sm.drain_probes()
    assert len(probes_68) == 1
    assert probes_68[0]["tag"] == "probe_65s"
    assert len(actions_68) == 1
    assert isinstance(actions_68[0], PlaceTakerBuy)
    assert actions_68[0].outcome == "Up"
    assert actions_68[0].max_price == pytest.approx(0.50)

    # Window created after open (t_rel = +40s) must NOT emit a bogus post-open probe_65s
    sm_late = PreOpenMr5mStateMachine(
        condition_id="0xpreopen_late",
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
        params=PreOpenMr5mParams(),
        tracker=tracker,
    )
    assert sm_late.on_spot_tick(95_000.0, w_start_ns + 40 * NS_PER_SEC, book_up, book_dn) == []
    assert sm_late.drain_probes() == []

    # Full strategy interface contract (_summarize_window / open_inventory / set_spot_open)
    sm.set_spot_open(95_123.45, clean=True)
    assert sm.spot_open == pytest.approx(95_123.45)
    assert sm.dominant_vwap is None
    assert sm.tp_cycles == 0
    assert sm.open_inventory_value_usdc() == pytest.approx(0.0)
    sm.on_fill("Up", 5.0, 0.50, is_taker=True, ts_ns=w_start_ns - 67 * NS_PER_SEC)
    assert sm.dominant_vwap == pytest.approx(0.50)
    assert sm.open_inventory_value_usdc() > 0.0

    # Module B TWAP semi-lock probes also fire seamlessly inside [-45s, 0s]
    sm.on_spot_tick(95_000.0, w_start_ns - 55 * NS_PER_SEC, book_up, book_dn)
    sm.on_spot_tick(95_050.0, w_start_ns - 45 * NS_PER_SEC, book_up, book_dn)
    twap_tags = [p["tag"] for p in sm.drain_probes()]
    assert "twap_m45s" in twap_tags


def test_har_mr_1h_taker_cap_preserves_ev_and_respects_entry_max() -> None:
    """HAR-MR-1h FAK cap_px must never exceed entry_max_price or slip into negative EV."""
    w_start_ms = UTC_09_START_SEC * 1000
    w_start_ns = w_start_ms * NS_PER_MS
    w_end_ns = w_start_ns + 3600 * NS_PER_SEC
    t_eval_ns = w_start_ns + 2400 * NS_PER_SEC

    tracker = HarMr1hTracker()
    bars = _make_synthetic_bars(
        w_start_ms - MS_PER_MIN, count=300, base_price=95_000.0, osc_bps=4.0, hl_bps=6.0
    )
    open_px = bars[-1].close
    bars.append(
        Closed1mBar(w_start_ms, open_px, open_px * 1.001, open_px * 0.999, open_px * 1.0005)
    )
    tracker.seed_closed_1m_bars(bars, now_ns=t_eval_ns)

    params = Btc1hHarMrParams(
        entry_start_sec=1440.0,
        entry_cutoff_sec=120.0,
        early_p_min=0.65,
        late_p_min=0.65,
        entry_max_price=0.95,
        min_taker_ev=0.020,
        taker_slip_cap=0.04,
        taker_fee_theta=0.01,
    )
    sm = Btc1hHarMrStateMachine("0xhar_ev_cap", w_start_ns, w_end_ns, params, tracker=tracker)
    spot_now = open_px * 1.0016
    sm.on_spot_tick(spot_now, t_eval_ns)
    fv = tracker.fair_value(
        spot_price=spot_now,
        spot_open=open_px,
        ts_ns=t_eval_ns,
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
    )
    # Pick ask with ~2.1c raw EV: +4c slip would push effective_taker_ask above fv.p_up
    ask_tight = round(fv.p_up - 0.023, 2)
    assert fv.p_up - effective_taker_ask(ask_tight, 0.01) >= 0.020
    acts = sm.on_book_update(t_eval_ns, *_book_pair(ask_tight - 0.01))
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].max_price <= params.entry_max_price + 1e-9
    assert effective_taker_ask(acts[0].max_price, 0.01) <= fv.p_up + 1e-9
    assert acts[0].max_price < round(ask_tight + 0.04, 4)


