"""Real-time causal feature extraction over rolling bar windows."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .constants import _INV_SQRT_4LN2, _SQRT_3, INPLAY_CORE_FEATURES


@dataclass(slots=True)
class BarWindowArrays:
    """Fixed-length (>= 66) aligned 1m OHLCV NumPy arrays ending at the current window checkpoint.

    Indices:
      - ``[-1]`` is the 4th minute bar ``[T+180, T+240)`` (live price enters via ``live_eff_px``)
      - ``[-4:]`` are the 4 elapsed 1m bars of the current 5m window ``[T+0 .. T+240)``
      - ``[-5]`` is the pre-open bar ``[T-60, T)``
      - ``[-6]`` is ``[T-120, T-60)`` and ``[-10]`` is ``[T-360, T-300)``
    """

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray
    trades: np.ndarray


@dataclass(slots=True)
class PerpWindowArrays:
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def extract_inplay_features_fast(
    *,
    spot: BarWindowArrays,
    perp: PerpWindowArrays,
    cross_spot: BarWindowArrays,
    cross_perp: PerpWindowArrays,
    window_start_ts: int,
    open_anchor_px: float | None = None,
    live_eff_px: float | None = None,
    cross_open_anchor_px: float | None = None,
    cross_live_eff_px: float | None = None,
    out_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, float, float]:
    """Compute exact 48 real-time features in ~35us with zero pandas allocations.

    Parameters
    ----------
    open_anchor_px, live_eff_px :
        Optional live Chainlink-anchored prices (``open_ref`` and basis-corrected spot /
        causal TWAP mean). When omitted (offline parity check), falls back to exact
        ``ohlc4[-5]`` and ``close[-1]``.

    Returns
    -------
    ``(feat_row_1x48, lead_up, sig_30m_1m, feature_us)``
    """
    t0 = time.perf_counter_ns()
    n = len(spot.close)
    if n < 61 or len(perp.close) < 60 or len(cross_spot.close) < 35 or len(cross_perp.close) < 10:
        raise ValueError("实时 K 线缓冲不足，至少需要 61 根 1m Bar")

    buf = (
        out_buf
        if out_buf is not None
        else np.empty((1, len(INPLAY_CORE_FEATURES)), dtype=np.float32)
    )
    f = buf[0]

    sc = spot.close
    sh = spot.high
    sl = spot.low
    sqv = spot.quote_volume
    stbq = spot.taker_buy_quote
    strd = spot.trades

    lr = np.log(sc[1:] / np.maximum(sc[:-1], 1e-12))
    sig_5m = max(float(np.std(lr[-5:], ddof=1)), 1e-4)
    sig_15m = max(float(np.std(lr[-15:], ddof=1)), 1e-4)
    sig_30m = max(float(np.std(lr[-30:], ddof=1)), 1e-4)
    sig_60m = max(float(np.std(lr[-60:], ddof=1)), 1e-4)

    hl = np.log(sh[-30:] / np.maximum(sl[-30:], 1e-12)) * _INV_SQRT_4LN2
    hl_vol_1m = float(hl[-1])
    hl_vol_5m = max(float(np.mean(hl[-5:])), 1e-4)
    hl_vol_30m = max(float(np.mean(hl)), 1e-4)

    open_twap = (
        float(open_anchor_px)
        if open_anchor_px is not None and open_anchor_px > 0.0
        else 0.25 * float(spot.open[-5] + sh[-5] + sl[-5] + sc[-5])
    )
    open_close = float(sc[-5])
    px_t = float(live_eff_px) if live_eff_px is not None and live_eff_px > 0.0 else float(sc[-1])
    px_spot_last = float(sc[-1])
    px_spot_prev = float(sc[-2])

    # Keep anchor ratio consistent when open_anchor_px is Chainlink USD while bars are Binance USDT
    scale_to_anchor = open_twap / max(0.25 * float(spot.open[-5] + sh[-5] + sl[-5] + sc[-5]), 1e-12)
    open_close_eff = open_close * scale_to_anchor if open_anchor_px is not None else open_close

    raw_move = math.log(px_t / max(open_twap, 1e-12))
    lead_up = raw_move >= 0.0
    s = 1.0 if lead_up else -1.0
    move_lead = s * raw_move

    z_30m = move_lead / sig_30m
    z_5m = move_lead / sig_5m
    z_15m = move_lead / sig_15m
    z_60m = move_lead / sig_60m
    z_hl5 = move_lead / hl_vol_5m
    z_hl30 = move_lead / hl_vol_30m
    z_twap = move_lead / (sig_30m / _SQRT_3)
    z_conservative = min(z_30m, z_5m, z_hl5)

    # Elapsed 4 bars [-4:]
    bar_rets = s * lr[-4:]
    ret_last1m = float(bar_rets[-1])
    ret_last2m = float(bar_rets[-1] + bar_rets[-2])
    accel_1m = ret_last1m - move_lead * 0.25
    mono_frac = float(np.mean(bar_rets > 0.0))
    path_eff = move_lead / (float(np.sum(np.abs(bar_rets))) + 1e-6)

    run_high = float(np.max(sh[-4:])) * (scale_to_anchor if open_anchor_px is not None else 1.0)
    run_low = float(np.min(sl[-4:])) * (scale_to_anchor if open_anchor_px is not None else 1.0)
    if lead_up:
        run_high = max(run_high, px_t)
        best_fav = math.log(max(run_high, px_t) / max(open_twap, 1e-12))
        worst_adv = math.log(max(open_twap, 1e-12) / max(run_low, 1e-12))
    else:
        run_low = min(run_low, px_t)
        best_fav = math.log(max(open_twap, 1e-12) / max(min(run_low, px_t), 1e-12))
        worst_adv = math.log(max(run_high, 1e-12) / max(open_twap, 1e-12))
    pullback_from_ext = (best_fav - move_lead) / (sig_30m + 1e-6)
    pullback_ratio = (best_fav - move_lead) / (best_fav + 1e-6)

    last_rng = max(float(sh[-1] - sl[-1]), 1e-9)
    bar_pos_last = (px_spot_last - float(sl[-1])) / last_rng
    last_bar_close_ext = bar_pos_last if lead_up else (1.0 - bar_pos_last)
    headstart_lead = (
        s * math.log(max(open_close_eff, 1e-12) / max(open_twap, 1e-12)) / (sig_30m + 1e-6)
    )
    pre5m_ret_lead = (
        s
        * math.log(max(open_close, 1e-12) / max(float(sc[-10]), 1e-12))
        / (sig_30m * math.sqrt(5.0) + 1e-6)
    )
    pre1m_ret_lead = (
        s * math.log(max(open_close, 1e-12) / max(float(sc[-6]), 1e-12)) / (sig_30m + 1e-6)
    )

    # Orderflow & volume
    spot_ofi_4 = np.where(
        sqv[-4:] > 0.0, 2.0 * (stbq[-4:] / np.maximum(sqv[-4:], 1e-12)) - 1.0, 0.0
    )
    perp_ofi_4 = np.where(
        perp.quote_volume[-4:] > 0.0,
        2.0 * (perp.taker_buy_quote[-4:] / np.maximum(perp.quote_volume[-4:], 1e-12)) - 1.0,
        0.0,
    )
    ofi_spot_1m = s * float(spot_ofi_4[-1])
    ofi_spot_4m = s * float(np.mean(spot_ofi_4))
    ofi_perp_1m = s * float(perp_ofi_4[-1])
    ofi_perp_4m = s * float(np.mean(perp_ofi_4))
    ofi_dual_1m = 0.5 * (ofi_spot_1m + ofi_perp_1m)

    qvol_ma60 = max(float(np.mean(sqv[-60:])), 1.0)
    vol_surge_4m = float(np.mean(sqv[-4:])) / qvol_ma60
    vol_surge_1m = float(sqv[-1]) / qvol_ma60
    last1m_vol_share = float(sqv[-1]) / (float(np.sum(sqv[-4:])) + 1.0)
    trades_ma60 = max(float(np.mean(strd[-60:])), 1.0)
    trade_surge_1m = float(strd[-1]) / trades_ma60

    # Perp basis & lead
    p_open = float(perp.close[-5])
    p_t = float(perp.close[-1])
    p_prev = float(perp.close[-2])
    perp_basis_open = (p_open - open_close) / max(open_close, 1e-12) * 1e4
    perp_basis_t = (p_t - px_spot_last) / max(px_spot_last, 1e-12) * 1e4
    perp_basis_chg_lead = s * (perp_basis_t - perp_basis_open)
    perp_basis_level_lead = s * perp_basis_t
    perp_lead_1m = (
        s
        * (math.log(p_t / max(p_prev, 1e-12)) - math.log(px_spot_last / max(px_spot_prev, 1e-12)))
        * 1e4
    )
    pqv_ma60 = max(float(np.mean(perp.quote_volume[-60:])), 1.0)
    perp_spot_vol_ratio = (float(perp.quote_volume[-1]) / pqv_ma60) / (vol_surge_1m + 0.1)

    # Cross-asset (BTC <-> ETH)
    cc = cross_spot.close
    clr = np.log(cc[1:] / np.maximum(cc[:-1], 1e-12))
    c_sig_30m = max(float(np.std(clr[-30:], ddof=1)), 1e-4)
    c_open_twap = (
        float(cross_open_anchor_px)
        if cross_open_anchor_px is not None and cross_open_anchor_px > 0.0
        else 0.25 * float(cross_spot.open[-5] + cross_spot.high[-5] + cross_spot.low[-5] + cc[-5])
    )
    c_px_t = (
        float(cross_live_eff_px)
        if cross_live_eff_px is not None and cross_live_eff_px > 0.0
        else float(cc[-1])
    )
    c_px_spot = float(cc[-1])
    cross_z_30m = s * math.log(c_px_t / max(c_open_twap, 1e-12)) / c_sig_30m
    cross_ret_1m = s * math.log(c_px_spot / max(float(cc[-2]), 1e-12)) / (c_sig_30m + 1e-6)
    c_qv_last = float(cross_spot.quote_volume[-1])
    c_ofi = (
        (2.0 * float(cross_spot.taker_buy_quote[-1]) / c_qv_last - 1.0) if c_qv_last > 0.0 else 0.0
    )
    cp_qv_last = float(cross_perp.quote_volume[-1])
    cp_ofi = (
        (2.0 * float(cross_perp.taker_buy_quote[-1]) / cp_qv_last - 1.0)
        if cp_qv_last > 0.0
        else 0.0
    )
    c_open_spot_twap = 0.25 * float(
        cross_spot.open[-5] + cross_spot.high[-5] + cross_spot.low[-5] + cc[-5]
    )
    cross_basis_chg = s * (
        (
            (float(cross_perp.close[-1]) - c_px_spot) / max(c_px_spot, 1e-12)
            - (float(cross_perp.close[-5]) - c_open_spot_twap) / max(c_open_spot_twap, 1e-12)
        )
        * 1e4
    )
    rel_z_diff = z_30m - cross_z_30m

    utc_hour = (window_start_ts % 86400) / 3600.0
    f[0] = z_30m
    f[1] = z_5m
    f[2] = z_15m
    f[3] = z_60m
    f[4] = z_hl5
    f[5] = z_hl30
    f[6] = z_twap
    f[7] = z_conservative
    f[8] = move_lead * 1e4
    f[9] = ret_last1m / (sig_30m + 1e-6)
    f[10] = ret_last2m / (sig_30m + 1e-6)
    f[11] = accel_1m / (sig_30m + 1e-6)
    f[12] = mono_frac
    f[13] = path_eff
    f[14] = pullback_from_ext
    f[15] = pullback_ratio
    f[16] = worst_adv / (sig_30m + 1e-6)
    f[17] = last_bar_close_ext
    f[18] = headstart_lead
    f[19] = pre5m_ret_lead
    f[20] = pre1m_ret_lead
    f[21] = sig_30m * 1e4
    f[22] = sig_5m / (sig_30m + 1e-6)
    f[23] = sig_5m / (sig_60m + 1e-6)
    f[24] = hl_vol_5m / (hl_vol_30m + 1e-6)
    f[25] = hl_vol_1m / (hl_vol_30m + 1e-6)
    f[26] = ofi_spot_1m
    f[27] = ofi_spot_4m
    f[28] = ofi_perp_1m
    f[29] = ofi_perp_4m
    f[30] = ofi_dual_1m
    f[31] = math.log1p(_clip(vol_surge_4m, 0.0, 50.0))
    f[32] = math.log1p(_clip(vol_surge_1m, 0.0, 50.0))
    f[33] = last1m_vol_share
    f[34] = math.log1p(_clip(trade_surge_1m, 0.0, 50.0))
    f[35] = _clip(perp_basis_chg_lead, -30.0, 30.0)
    f[36] = _clip(perp_basis_level_lead, -50.0, 50.0)
    f[37] = _clip(perp_lead_1m, -30.0, 30.0)
    f[38] = math.log1p(_clip(perp_spot_vol_ratio, 0.0, 20.0))
    f[39] = cross_z_30m
    f[40] = cross_ret_1m
    f[41] = s * c_ofi
    f[42] = s * cp_ofi
    f[43] = _clip(cross_basis_chg, -30.0, 30.0)
    f[44] = rel_z_diff
    f[45] = 1.0 if lead_up else 0.0
    f[46] = math.sin(2.0 * math.pi * utc_hour / 24.0)
    f[47] = math.cos(2.0 * math.pi * utc_hour / 24.0)

    feat_us = (time.perf_counter_ns() - t0) / 1000.0
    return buf, lead_up, sig_30m, feat_us


# ---------------------------------------------------------------------------
# Dual-switch real-time In-Play Salvage/Flip (Module A) & Tail-Snipe (Module B)
# ---------------------------------------------------------------------------


