"""Causal T-1s feature frames for preopen-alpha (1m/5m/perp microstructure)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .constants import FEATURES, MIN_WARMUP_1M_BARS
from .mathops import _centered_rsi, _ema, _ewm_taker_imbalance, _norm_cdf_array, logit


def _prepare_1m_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    bars = df.set_index("open_time").sort_index()
    bars = bars[~bars.index.duplicated(keep="last")].asfreq("min")
    return bars


def _compute_1m_feature_table(
    bars: pd.DataFrame,
    *,
    override_last_headstart: float | None = None,
    vol_7d_5m: float | None = None,
    perp_close: pd.Series | None = None,
    perp_bars: pd.DataFrame | None = None,
    override_last_perp_basis_bps: float | None = None,
    cross_bars: pd.DataFrame | None = None,
    cross_perp_bars: pd.DataFrame | None = None,
    override_last_cross_perp_basis_bps: float | None = None,
) -> pd.DataFrame:
    """Compute all 105 causal features + p_mm + vol/jump shocks on a regular 1-minute bar grid."""
    o = bars["open"].astype(float)
    h = bars["high"].astype(float)
    lo = bars["low"].astype(float)
    c = bars["close"].astype(float)
    v = bars["volume"].astype(float)
    q = bars["quote_volume"].astype(float) if "quote_volume" in bars.columns else (v * c)
    tbq = (
        bars["taker_buy_quote"].astype(float)
        if "taker_buy_quote" in bars.columns
        else (0.5 * q)
    )
    trades = (
        bars["trades"].astype(float).replace(0.0, np.nan)
        if "trades" in bars.columns
        else pd.Series(1.0, index=bars.index)
    )

    ret1 = c.pct_change(fill_method=None)
    vol60 = ret1.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    vol_med = vol60.rolling(1440, min_periods=120).median().replace(0.0, np.nan)
    vol_ratio = vol60 / vol_med

    # Rust v3 conservative multi-scale volatility: max(RMS_10m, RMS_30m, RMS_60m)
    lr = np.log(c).diff()
    sq = lr.pow(2)
    rms10 = sq.rolling(10, min_periods=10).mean().pow(0.5)
    rms30 = sq.rolling(30, min_periods=20).mean().pow(0.5)
    rms60 = sq.rolling(60, min_periods=30).mean().pow(0.5)
    max_vol_1m = pd.concat([rms10, rms30, rms60], axis=1).max(axis=1).replace(0.0, np.nan)
    sig_sec = max_vol_1m / math.sqrt(60.0)

    tr1 = pd.concat(
        [(h - lo), (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr20 = tr1.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    atr100 = tr1.rolling(100, min_periods=30).mean().replace(0.0, np.nan)

    feats: dict[str, pd.Series] = {}

    # === 1. Base Regime / Centered RSI / Multi-horizon Taker Flow (12) ===
    ema240 = c.ewm(span=240, adjust=False).mean()
    hh180 = h.rolling(180, min_periods=180).max()
    ll180 = lo.rolling(180, min_periods=180).min()
    delta_px = c.diff()
    mf_pos = (
        (delta_px.clip(lower=0.0) * q)
        .ewm(alpha=1.0 / 60.0, adjust=False, min_periods=60)
        .mean()
    )
    mf_neg = (
        ((-delta_px.clip(upper=0.0)) * q)
        .ewm(alpha=1.0 / 60.0, adjust=False, min_periods=60)
        .mean()
    )

    crsi_60 = _centered_rsi(c, 60)
    target_ts = bars.index + pd.Timedelta(minutes=1)
    is_qh_centered = pd.Series(
        (target_ts.minute % 15 == 0).astype(float) - (1.0 / 3.0),
        index=bars.index,
    )

    feats["tz_1m"] = np.tanh((c / c.shift(1) - 1.0) / vol60 / 2.0)
    feats["crsi_14"] = _centered_rsi(c, 14)
    feats["crsi_60"] = crsi_60
    feats["ema_dev_240"] = np.tanh((c / ema240 - 1.0) / (vol60 * math.sqrt(120.0)) / 2.0)
    feats["clv_180"] = 2.0 * (c - ll180) / (hh180 - ll180).replace(0.0, np.nan) - 1.0
    feats["tbi_5"] = _ewm_taker_imbalance(tbq, q, 5)
    feats["tbi_15"] = _ewm_taker_imbalance(tbq, q, 15)
    feats["tbi_60"] = _ewm_taker_imbalance(tbq, q, 60)
    feats["mfi_60"] = (mf_pos - mf_neg) / (mf_pos + mf_neg).replace(0.0, np.nan)
    feats["qh_x_crsi60"] = is_qh_centered * crsi_60
    feats["hvol_x_crsi60"] = np.maximum(vol_ratio - 1.4, 0.0) * crsi_60
    feats["crsi60_cube"] = crsi_60**3

    # === 2. Multi-scale 5m MA Ribbon & Volume-MA climax (14) ===
    mas: dict[int, pd.Series] = {}
    for k in (5, 10, 20, 30, 60, 99, 220):
        win = k * 5
        ma = c.rolling(win, min_periods=win).mean()
        mas[k] = ma
        denom = (vol60 * math.sqrt(float(win))).replace(0.0, np.nan)
        feats[f"ma_dev_{k}"] = np.tanh((c / ma - 1.0) / denom / 2.0)

    ma30, ma99, ma220 = mas[30], mas[99], mas[220]
    feats["spread_30_99"] = np.tanh((ma30 / ma99 - 1.0) / (vol60 * math.sqrt(300.0)) / 2.0)
    feats["spread_99_220"] = np.tanh((ma99 / ma220 - 1.0) / (vol60 * math.sqrt(750.0)) / 2.0)
    feats["slope_ma30_30m"] = np.tanh(
        (ma30 / ma30.shift(30) - 1.0) / (vol60 * math.sqrt(30.0)) / 1.5
    )
    feats["slope_ma99_60m"] = np.tanh(
        (ma99 / ma99.shift(60) - 1.0) / (vol60 * math.sqrt(60.0)) / 1.0
    )

    vol5 = v.rolling(5, min_periods=5).sum()
    vol5_ma10 = vol5.rolling(50, min_periods=25).mean().replace(0.0, np.nan)
    vol_spike = np.clip(vol5 / vol5_ma10 - 1.0, 0.0, 5.0)
    feats["vol_spike_x_dev30"] = vol_spike * feats["ma_dev_30"]
    feats["vol_spike_x_dev99"] = vol_spike * feats["ma_dev_99"]

    above30 = (c > ma30).astype(float)
    feats["cross_ma30_15m"] = above30 - above30.shift(15)

    # === 3. BOLL / Keltner / TTM / MACD / KDJ / CCI / VWAP (24) ===
    for tag, win in (("1m_20", 20), ("1m_60", 60), ("5m_20", 100)):
        mid = c.rolling(win, min_periods=win).mean()
        sd = c.rolling(win, min_periods=win).std().replace(0.0, np.nan)
        z_2s = (c - mid) / (2.0 * sd)
        feats[f"boll_b_{tag}"] = np.clip(z_2s, -2.5, 2.5)
        if tag in ("1m_20", "5m_20"):
            feats[f"boll_pierce_{tag}"] = np.sign(z_2s) * np.maximum(np.abs(z_2s) - 1.0, 0.0)
        if tag == "1m_20":
            bbw = (4.0 * sd) / mid.replace(0.0, np.nan)
            bbw_med = bbw.rolling(1440, min_periods=180).median().replace(0.0, np.nan)
            bbw_ratio = bbw / bbw_med
            was_out = np.sign(z_2s.shift(2)) * (np.abs(z_2s.shift(2)) > 1.0).astype(float)
            now_in = (np.abs(z_2s) <= 0.95).astype(float)
            feats["boll_reentry_1m_20"] = was_out * now_in
            feats["boll_sqz_x_b_1m_20"] = (bbw_ratio < 0.75).astype(float) * np.clip(
                z_2s, -2.0, 2.0
            )
            feats["boll_wide_x_b_1m_20"] = np.maximum(bbw_ratio - 1.3, 0.0) * np.clip(
                z_2s, -2.0, 2.0
            )

    kc_mid_20 = _ema(c, 20)
    feats["kc_z_1m_20"] = np.tanh(((c - kc_mid_20) / (2.0 * atr20 * math.sqrt(5.0))) / 2.0)

    kc_mid_100 = _ema(c, 100)
    feats["kc_z_5m_20"] = np.tanh(((c - kc_mid_100) / (2.0 * atr100 * math.sqrt(20.0))) / 2.0)

    sd20 = c.rolling(20, min_periods=20).std()
    ttm_sqz = (2.0 * sd20 < 1.5 * atr20 * math.sqrt(5.0)).astype(float)
    feats["ttm_sqz_x_boll"] = ttm_sqz * feats["boll_b_1m_20"]

    for tag, fast, slow, sig in (("1m", 12, 26, 9), ("5m", 60, 130, 45)):
        macd = (_ema(c, fast) - _ema(c, slow)) / c
        sig_line = _ema(macd, sig)
        hist = macd - sig_line
        norm = vol60 * math.sqrt(float(fast))
        feats[f"macd_hist_{tag}"] = np.tanh(hist / (norm * 0.4) / 2.0)
        if tag == "1m":
            feats["macd_hist_chg_1m"] = np.tanh((hist - hist.shift(5)) / (norm * 0.3) / 2.0)

    for tag, win in (("1m_14", 14), ("5m_9", 45)):
        hh = h.rolling(win, min_periods=win).max()
        ll = lo.rolling(win, min_periods=win).min()
        rsv = 2.0 * (c - ll) / (hh - ll).replace(0.0, np.nan) - 1.0
        k_val = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        d_val = k_val.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        feats[f"kdj_k_{tag}"] = k_val
        feats[f"kdj_j_{tag}"] = np.clip(3.0 * k_val - 2.0 * d_val, -2.0, 2.0)
        if tag == "1m_14":
            feats["kdj_kd_diff_1m_14"] = k_val - d_val

    tp = (h + lo + c) / 3.0
    for tag, win in (("1m_20", 20), ("5m_20", 100)):
        tp_ma = tp.rolling(win, min_periods=win).mean()
        tp_mad = (tp.rolling(win, min_periods=win).std() * 0.7979).replace(0.0, np.nan)
        feats[f"cci_{tag}"] = np.tanh(((tp - tp_ma) / (1.5 * tp_mad)) / 2.0)

    for w in (15, 60, 240):
        vwap = q.rolling(w, min_periods=w).sum() / v.rolling(w, min_periods=w).sum().replace(
            0.0, np.nan
        )
        feats[f"vwap_dev_{w}m"] = np.tanh((c / vwap - 1.0) / (vol60 * math.sqrt(float(w))) / 2.0)

    # === 4. 1-Minute Microstructure & CVD (18) ===
    ret_1m = c / o - 1.0
    ret_2m = c / c.shift(2) - 1.0
    ret_3m = c / c.shift(3) - 1.0
    ret_5m = c / c.shift(5) - 1.0
    ret_first3 = c.shift(2) / c.shift(5) - 1.0

    ret_1m_z = np.tanh(ret_1m / vol60 / 2.0)
    feats["m1_ret_1m_z"] = ret_1m_z
    feats["m1_ret_2m_z"] = np.tanh(ret_2m / (vol60 * math.sqrt(2.0)) / 2.0)
    feats["m1_ret_3m_z"] = np.tanh(ret_3m / (vol60 * math.sqrt(3.0)) / 2.0)
    feats["m1_ret_5m_z"] = np.tanh(ret_5m / (vol60 * math.sqrt(5.0)) / 2.0)
    feats["m1_late_vs_early"] = np.tanh(
        (ret_2m - ret_first3) / (vol60 * math.sqrt(5.0)) / 2.0
    )
    feats["m1_accel_1m"] = np.tanh((ret_1m - ret_1m.shift(1)) / (vol60 * math.sqrt(2.0)) / 2.0)

    sum_abs_1m = ret1.abs().rolling(5, min_periods=5).sum().replace(0.0, np.nan)
    feats["m1_intra5_signed_er"] = (ret_5m / sum_abs_1m).fillna(0.0)

    rng1 = (h - lo).replace(0.0, np.nan)
    clv_1m = ((2.0 * c - h - lo) / rng1).fillna(0.0)
    body_hi = pd.concat([o, c], axis=1).max(axis=1)
    body_lo = pd.concat([o, c], axis=1).min(axis=1)
    wick_asym_1m = (((body_lo - lo) - (h - body_hi)) / rng1).fillna(0.0)

    h5 = h.rolling(5, min_periods=5).max()
    l5 = lo.rolling(5, min_periods=5).min()
    rng5 = (h5 - l5).replace(0.0, np.nan)
    clv_5m = ((2.0 * c - h5 - l5) / rng5).fillna(0.0)

    tbi_1m = (2.0 * tbq / q.replace(0.0, np.nan) - 1.0).fillna(0.0)
    tbi_2m = (2.0 * tbq.rolling(2).sum() / q.rolling(2).sum().replace(0.0, np.nan) - 1.0).fillna(
        0.0
    )
    tbi_3m = (2.0 * tbq.rolling(3).sum() / q.rolling(3).sum().replace(0.0, np.nan) - 1.0).fillna(
        0.0
    )
    tbi_5m = (2.0 * tbq.rolling(5).sum() / q.rolling(5).sum().replace(0.0, np.nan) - 1.0).fillna(
        0.0
    )

    avg_sz = q / trades
    avg_sz_med = avg_sz.rolling(60, min_periods=20).median().replace(0.0, np.nan)
    sz_surge = np.clip(avg_sz / avg_sz_med - 1.0, 0.0, 4.0).fillna(0.0)

    v_med20 = v.rolling(20, min_periods=10).median().replace(0.0, np.nan)
    v_surge1 = np.clip(v / v_med20 - 1.0, 0.0, 5.0).fillna(0.0)
    v_surge4 = np.clip(v / v_med20 - 1.0, 0.0, 4.0).fillna(0.0)

    delta_q = 2.0 * tbq - q
    cvd_15m = (
        delta_q.rolling(15).sum() / q.rolling(15).sum().replace(0.0, np.nan)
    ).fillna(0.0)
    cvd_60m = (
        delta_q.rolling(60).sum() / q.rolling(60).sum().replace(0.0, np.nan)
    ).fillna(0.0)

    feats["m1_clv_1m"] = clv_1m
    feats["m1_wick_asym_1m"] = wick_asym_1m
    feats["m1_clv_5m"] = clv_5m
    feats["m1_tbi_1m"] = tbi_1m
    feats["m1_tbi_2m"] = tbi_2m
    feats["m1_tbi_3m"] = tbi_3m
    feats["m1_tbi_accel"] = tbi_1m - tbi_5m
    feats["m1_whale_x_ret1m"] = (sz_surge * ret_1m_z).fillna(0.0)
    feats["m1_volsurge_x_ret1m"] = (v_surge1 * ret_1m_z).fillna(0.0)
    feats["m1_cvd_15m"] = cvd_15m
    feats["m1_cvd_60m"] = cvd_60m

    # === 5. Rust v3 Multi-Scale Vol & T-1s Head-Start Interactions (8) ===
    ohlc4 = 0.25 * (o + h + lo + c)
    hs_diff = c - ohlc4
    if override_last_headstart is not None and len(hs_diff) > 0:
        hs_diff = hs_diff.copy()
        hs_diff.iloc[-1] = float(override_last_headstart)
    sd_261 = (c * sig_sec * math.sqrt(261.0)).replace(0.0, np.nan)
    z_hs = (hs_diff / sd_261).clip(-3.5, 3.5)

    feats["v3_ret1m_maxvol"] = np.tanh(ret_1m / max_vol_1m / 2.0)
    feats["v3_ret2m_maxvol"] = np.tanh(ret_2m / (max_vol_1m * math.sqrt(2.0)) / 2.0)
    feats["v3_ret5m_maxvol"] = np.tanh(ret_5m / (max_vol_1m * math.sqrt(5.0)) / 2.0)
    feats["v3_ma30_dev_maxvol"] = np.tanh(
        (c / ma30 - 1.0) / (max_vol_1m * math.sqrt(150.0)) / 2.0
    )
    feats["v3_vol_regime_ratio"] = np.tanh((rms10 / rms60.replace(0.0, np.nan) - 1.0) / 1.0)
    feats["v3_hs_x_boll20"] = z_hs * feats["boll_b_1m_20"].abs()
    feats["v3_hs_x_clv1m"] = z_hs * clv_1m.abs()
    feats["v3_hs_x_volsurge"] = z_hs * v_surge4

    # === 6. v3 Asymmetric 3m Volatility-Scaled Pin-Bars & 1m Volume Trend Dynamics (5) ===
    h3 = h.rolling(3, min_periods=3).max()
    l3 = lo.rolling(3, min_periods=3).min()
    o3 = o.shift(2)
    bh3 = pd.concat([o3, c], axis=1).max(axis=1)
    bl3 = pd.concat([o3, c], axis=1).min(axis=1)
    denom_3m = (c * vol60 * math.sqrt(3.0)).replace(0.0, np.nan)
    feats["pin_uw_3m"] = np.tanh(((h3 - bh3) / denom_3m) / 2.0)
    feats["pin_lw_3m"] = np.tanh(((bl3 - l3) / denom_3m) / 2.0)

    sign_bar = np.sign(c - o)
    feats["signed_vol_5m"] = (
        (v * sign_bar).rolling(5, min_periods=5).sum()
        / v.rolling(5, min_periods=5).sum().replace(0.0, np.nan)
    ).fillna(0.0)
    feats["signed_vol_15m"] = (
        (v * sign_bar).rolling(15, min_periods=15).sum()
        / v.rolling(15, min_periods=15).sum().replace(0.0, np.nan)
    ).fillna(0.0)

    v_last2 = v.rolling(2, min_periods=2).mean()
    v_first3 = v.shift(2).rolling(3, min_periods=3).mean().replace(0.0, np.nan)
    v_ramp5 = np.tanh(np.log((v_last2 / v_first3).clip(0.1, 10.0)) / 1.5)
    feats["vol_ramp5_x_ret5"] = v_ramp5 * feats["m1_ret_5m_z"]

    # === 7. v4 1h-vs-7d Volatility-Shock Regime Interactions (2) ===
    c_5m_end = c[bars.index.minute % 5 == 4]
    r5 = np.log(c_5m_end / c_5m_end.shift(1))
    sd5_1h = r5.rolling(12, min_periods=6).std().bfill()
    sd5_7d = r5.rolling(2016, min_periods=288).std().bfill()
    if sd5_7d.isna().all():
        # Graceful fallback when standalone caller supplies < 24h of 1m bars without vol_7d_5m
        sd5_7d = r5.rolling(288, min_periods=36).std().bfill()
    if vol_7d_5m is not None and math.isfinite(float(vol_7d_5m)) and float(vol_7d_5m) > 0.0:
        if len(sd5_7d) > 0:
            sd5_7d = sd5_7d.copy()
            sd5_7d.iloc[-1] = float(vol_7d_5m)
    vs_5m = np.clip(np.log((sd5_1h + 1e-12) / (sd5_7d + 1e-12)), -2.5, 2.5)
    vol_shock_1h_7d = vs_5m.reindex(bars.index).ffill().fillna(0.0)
    sd5_7d_1m = sd5_7d.reindex(bars.index).ffill().bfill().clip(lower=1e-6)
    ret_15m_abs = np.abs(np.log((c + 1e-12) / (c.shift(15) + 1e-12))).fillna(0.0)
    shock_15m_7d = (ret_15m_abs / (sd5_7d_1m * math.sqrt(3.0))).clip(0.0, 20.0).fillna(0.0)
    feats["vs7d_x_ret5"] = vol_shock_1h_7d * feats["m1_ret_5m_z"]
    feats["vs7d_x_crsi60"] = vol_shock_1h_7d * feats["crsi_60"]

    # === 8 & 10. v5/v7 Binance Perp-Spot Basis Impulse, Level & Orderflow (11) ===
    zero_s = pd.Series(0.0, index=bars.index, dtype=float)
    pb_aligned: pd.DataFrame | None = None
    if perp_bars is not None and len(perp_bars) > 0:
        pb_aligned = perp_bars.reindex(bars.index)
        pp_c: pd.Series | None = pb_aligned["close"].astype(float)
    elif perp_close is not None and len(perp_close) > 0:
        pp_c = perp_close.reindex(bars.index).astype(float)
    else:
        pp_c = None

    if pp_c is not None and len(pp_c) > 0:
        basis_bps = 10000.0 * np.log((pp_c + 1e-12) / (c + 1e-12))
        if (
            override_last_perp_basis_bps is not None
            and math.isfinite(float(override_last_perp_basis_bps))
            and len(basis_bps) > 0
        ):
            basis_bps = basis_bps.copy()
            basis_bps.iloc[-1] = float(override_last_perp_basis_bps)
        sp_vol60_bps = (lr * 10000.0).rolling(60, min_periods=20).std().clip(lower=1.0)
        for horizon in (1, 3, 5, 15):
            d_bps = (basis_bps - basis_bps.shift(horizon)).clip(-40.0, 40.0)
            feats[f"perp_basis_chg_{horizon}m_v"] = (
                np.tanh(d_bps / (sp_vol60_bps * 0.5)).fillna(0.0)
            )
        for win in (60, 360):
            min_p = max(20, win // 6)
            mu = basis_bps.rolling(win, min_periods=min_p).mean()
            sd = basis_bps.rolling(win, min_periods=min_p).std().clip(lower=0.5)
            feats[f"perp_basis_z_{win}m"] = np.tanh((basis_bps - mu) / sd / 2.0).fillna(0.0)
        out_basis_bps = basis_bps.fillna(0.0)
    else:
        for horizon in (1, 3, 5, 15):
            feats[f"perp_basis_chg_{horizon}m_v"] = zero_s
        feats["perp_basis_z_60m"] = zero_s
        feats["perp_basis_z_360m"] = zero_s
        out_basis_bps = zero_s

    if pb_aligned is not None and "taker_buy_quote" in pb_aligned.columns:
        pq = (
            pb_aligned["quote_volume"].astype(float)
            if "quote_volume" in pb_aligned.columns
            else (pb_aligned["volume"].astype(float) * pb_aligned["close"].astype(float))
        )
        ptbq = pb_aligned["taker_buy_quote"].astype(float)
        p_tbi_1m = (2.0 * ptbq / pq.replace(0.0, np.nan) - 1.0).clip(-1.0, 1.0).fillna(0.0)
        p_tbi_5m = (
            2.0
            * ptbq.rolling(5, min_periods=1).sum()
            / pq.rolling(5, min_periods=1).sum().replace(0.0, np.nan)
            - 1.0
        ).clip(-1.0, 1.0).fillna(0.0)
        p_tbi_15m = (
            2.0
            * ptbq.rolling(15, min_periods=3).sum()
            / pq.rolling(15, min_periods=3).sum().replace(0.0, np.nan)
            - 1.0
        ).clip(-1.0, 1.0).fillna(0.0)
        s_tbi_1m = (2.0 * tbq / q.replace(0.0, np.nan) - 1.0).clip(-1.0, 1.0).fillna(0.0)
        s_tbi_5m = (
            2.0
            * tbq.rolling(5, min_periods=1).sum()
            / q.rolling(5, min_periods=1).sum().replace(0.0, np.nan)
            - 1.0
        ).clip(-1.0, 1.0).fillna(0.0)
        feats["perp_tbi_1m"] = p_tbi_1m
        feats["perp_tbi_5m"] = p_tbi_5m
        feats["perp_tbi_15m"] = p_tbi_15m
        feats["perp_spot_tbi_diff_1m"] = (p_tbi_1m - s_tbi_1m).clip(-2.0, 2.0)
        feats["perp_spot_tbi_diff_5m"] = (p_tbi_5m - s_tbi_5m).clip(-2.0, 2.0)
    else:
        feats["perp_tbi_1m"] = zero_s
        feats["perp_tbi_5m"] = zero_s
        feats["perp_tbi_15m"] = zero_s
        feats["perp_spot_tbi_diff_1m"] = zero_s
        feats["perp_spot_tbi_diff_5m"] = zero_s

    # === 11. v7 Cross-Asset (ETH<->BTC) Perp Basis Impulse & Level (6) ===
    if (
        cross_bars is not None
        and len(cross_bars) > 0
        and cross_perp_bars is not None
        and len(cross_perp_bars) > 0
    ):
        xc = cross_bars["close"].astype(float).reindex(bars.index)
        xpp_c = cross_perp_bars["close"].astype(float).reindex(bars.index)
        x_basis_bps = 10000.0 * np.log((xpp_c + 1e-12) / (xc + 1e-12))
        if (
            override_last_cross_perp_basis_bps is not None
            and math.isfinite(float(override_last_cross_perp_basis_bps))
            and len(x_basis_bps) > 0
        ):
            x_basis_bps = x_basis_bps.copy()
            x_basis_bps.iloc[-1] = float(override_last_cross_perp_basis_bps)
        x_lr = np.log(xc).diff()
        x_vol60_bps = (x_lr * 10000.0).rolling(60, min_periods=20).std().clip(lower=1.0)
        x_mu60 = x_basis_bps.rolling(60, min_periods=20).mean()
        x_sd60 = x_basis_bps.rolling(60, min_periods=20).std().clip(lower=0.5)
        feats["x_perp_basis_z_60m"] = np.tanh((x_basis_bps - x_mu60) / x_sd60 / 2.0).fillna(0.0)
        for horizon in (1, 5, 15):
            xd_bps = (x_basis_bps - x_basis_bps.shift(horizon)).clip(-40.0, 40.0)
            feats[f"x_basis_chg_{horizon}m_v"] = (
                np.tanh(xd_bps / (x_vol60_bps * 0.5)).fillna(0.0)
            )
        feats["rel_basis_chg_1m_v"] = (
            feats["perp_basis_chg_1m_v"] - feats["x_basis_chg_1m_v"]
        ).fillna(0.0)
        feats["rel_basis_chg_5m_v"] = (
            feats["perp_basis_chg_5m_v"] - feats["x_basis_chg_5m_v"]
        ).fillna(0.0)
    else:
        feats["x_perp_basis_z_60m"] = zero_s
        feats["x_basis_chg_1m_v"] = zero_s
        feats["x_basis_chg_5m_v"] = zero_s
        feats["x_basis_chg_15m_v"] = zero_s
        feats["rel_basis_chg_1m_v"] = zero_s
        feats["rel_basis_chg_5m_v"] = zero_s

    # === 9. v6 Top-of-Hour Clock-Phase, NTM Final-Minute Push & Order-Flow Absorption (5) ===
    is_toh_centered = pd.Series(
        (target_ts.minute == 0).astype(float) - (1.0 / 12.0),
        index=bars.index,
    )
    feats["toh_x_ret5"] = is_toh_centered * feats["m1_ret_5m_z"]
    feats["toh_x_crsi60"] = is_toh_centered * crsi_60

    # Expiring 5m window [T-5m, T) near-the-money kernel right before final minute [T-1m, T)
    ret_prev4m = (c.shift(1) / o.shift(4) - 1.0).fillna(0.0)
    z_prev4m = (ret_prev4m / (vol60 * 2.0 + 1e-8)).clip(-5.0, 5.0).fillna(0.0)
    prev_ntm = np.exp(-0.5 * (z_prev4m**2))
    feats["ntm_x_ret1"] = prev_ntm * ret_1m_z
    feats["ntm_x_tbi1"] = prev_ntm * tbi_1m
    feats["tbi_ret_div_5m"] = (tbi_5m - feats["m1_ret_5m_z"]).clip(-2.0, 2.0)

    # === 12. v8 Wave/Swing Return & Consecutive 5m Streak Probability Distribution (18) ===
    # Strictly causal 5m bar [T-5m, T) aligns to 1m index T-1m (minute % 5 == 4).
    m5_mask = bars.index.minute % 5 == 4
    s5_o = o.shift(4)[m5_mask]
    s5_h = h.rolling(5, min_periods=5).max()[m5_mask]
    s5_l = lo.rolling(5, min_periods=5).min()[m5_mask]
    s5_c = c[m5_mask]
    n5 = len(s5_c)
    if n5 > 0:
        o5_arr = s5_o.to_numpy(dtype=float)
        c5_arr = s5_c.to_numpy(dtype=float)
        streak_arr = np.zeros(n5, dtype=float)
        sw_ret_arr = np.zeros(n5, dtype=float)
        cur_start = math.nan
        for i in range(n5):
            oi = o5_arr[i]
            ci = c5_arr[i]
            if not (math.isfinite(oi) and math.isfinite(ci) and oi > 0.0 and ci > 0.0):
                streak_arr[i] = 0.0
                cur_start = math.nan
                continue
            prev_st = streak_arr[i - 1] if i > 0 else 0.0
            if ci > oi:
                if prev_st > 0.0:
                    streak_arr[i] = prev_st + 1.0
                else:
                    streak_arr[i] = 1.0
                    cur_start = oi
            elif ci < oi:
                if prev_st < 0.0:
                    streak_arr[i] = prev_st - 1.0
                else:
                    streak_arr[i] = -1.0
                    cur_start = oi
            else:
                streak_arr[i] = 0.0
                cur_start = ci
            if math.isfinite(cur_start) and cur_start > 0.0:
                sw_ret_arr[i] = math.log(ci / cur_start)

        idx5 = s5_c.index
        st_s = pd.Series(streak_arr, index=idx5, dtype=float)
        r5_ws = np.log(s5_c / s5_c.shift(1))
        vol5_ws = r5_ws.rolling(72, min_periods=24).std().replace(0.0, np.nan)

        def _re1m(series5: pd.Series) -> pd.Series:
            return series5.reindex(bars.index).ffill().fillna(0.0)

        streak_5m_raw = _re1m(np.clip(st_s, -7.0, 7.0))
        feats["streak_emp_logit"] = zero_s
        feats["streak_5m_lin"] = _re1m(np.clip(st_s, -8.0, 8.0) / 4.0)
        st_ge2 = np.sign(st_s) * np.maximum(np.abs(st_s) - 1.0, 0.0).clip(0.0, 6.0) / 3.0
        st_ge3 = np.sign(st_s) * np.maximum(np.abs(st_s) - 2.0, 0.0).clip(0.0, 5.0) / 2.5
        st_sq = np.sign(st_s) * (np.minimum(np.abs(st_s), 7.0) ** 2) / 25.0
        feats["streak_5m_ge2"] = _re1m(st_ge2)
        feats["streak_5m_ge3"] = _re1m(st_ge3)
        feats["streak_5m_sq"] = _re1m(st_sq)
        feats["streak_wave_z"] = _re1m(
            np.tanh((pd.Series(sw_ret_arr, index=idx5, dtype=float) / vol5_ws) / 2.5)
        )
        wave_ret_30m_5: pd.Series | None = None
        for tag, k_bars in (("15m", 3), ("30m", 6), ("1h", 12), ("2h", 24), ("4h", 48)):
            wret = np.log(s5_c / s5_c.shift(k_bars))
            wz = np.tanh(wret / (vol5_ws * math.sqrt(float(k_bars))) / 2.0)
            feats[f"wave_ret_{tag}_z"] = _re1m(wz)
            if tag == "30m":
                wave_ret_30m_5 = wz.fillna(0.0)
        for tag, k_bars in (("1h", 12), ("4h", 48)):
            hh5 = s5_h.rolling(k_bars, min_periods=k_bars).max()
            ll5 = s5_l.rolling(k_bars, min_periods=k_bars).min()
            rng5_ws = (hh5 - ll5).replace(0.0, np.nan)
            pos5 = (2.0 * (s5_c - ll5) / rng5_ws - 1.0).fillna(0.0)
            amp5 = np.tanh(
                np.log((hh5 + 1e-12) / (ll5 + 1e-12))
                / (vol5_ws * math.sqrt(float(k_bars)))
                / 2.0
            ).fillna(0.0)
            feats[f"wave_pos_x_amp_{tag}"] = _re1m(pos5 * amp5)
            up_from_lo = np.log((s5_c + 1e-12) / (ll5 + 1e-12)) / (
                vol5_ws * math.sqrt(float(k_bars))
            )
            dn_from_hi = np.log((hh5 + 1e-12) / (s5_c + 1e-12)) / (
                vol5_ws * math.sqrt(float(k_bars))
            )
            feats[f"wave_excursion_{tag}"] = _re1m(np.tanh((up_from_lo - dn_from_hi) / 2.0))
        up_ind5 = (s5_c > s5_o).astype(float) * 2.0 - 1.0
        feats["up_density_30m"] = _re1m(up_ind5.rolling(6, min_periods=6).mean())
        feats["up_density_1h"] = _re1m(up_ind5.rolling(12, min_periods=12).mean())
        w30_abs = np.abs(wave_ret_30m_5) if wave_ret_30m_5 is not None else 0.0
        feats["streak_x_wave30m"] = _re1m(st_ge2 * w30_abs)
    else:
        streak_5m_raw = zero_s
        for col in (
            "streak_emp_logit",
            "streak_5m_lin",
            "streak_5m_ge2",
            "streak_5m_ge3",
            "streak_5m_sq",
            "streak_wave_z",
            "wave_ret_15m_z",
            "wave_ret_30m_z",
            "wave_ret_1h_z",
            "wave_ret_2h_z",
            "wave_ret_4h_z",
            "wave_pos_x_amp_1h",
            "wave_pos_x_amp_4h",
            "wave_excursion_1h",
            "wave_excursion_4h",
            "up_density_30m",
            "up_density_1h",
            "streak_x_wave30m",
        ):
            feats[col] = zero_s

    out = pd.DataFrame(feats, index=bars.index)
    out["streak_5m_raw"] = streak_5m_raw
    out["sig_sec"] = sig_sec
    out["z_hs"] = z_hs
    out["ohlc4"] = ohlc4
    out["close_px"] = c
    out["vol_shock_1h_7d"] = vol_shock_1h_7d
    out["shock_15m_7d"] = shock_15m_7d
    out["perp_basis_bps"] = out_basis_bps
    out["ctx_hour_utc"] = target_ts.hour.astype(float)
    out["ctx_min_in_hour"] = target_ts.minute.astype(float)
    return out


def _prepare_perp_close(raw_perp: pd.DataFrame | None) -> pd.Series | None:
    if raw_perp is None or len(raw_perp) == 0:
        return None
    df = raw_perp[["open_time", "close"]].copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    s = df.set_index("open_time")["close"].astype(float).sort_index()
    return s[~s.index.duplicated(keep="last")]


def _prepare_aux_frame(raw_aux: pd.DataFrame | None) -> pd.DataFrame | None:
    if raw_aux is None or len(raw_aux) == 0:
        return None
    cols = [
        col
        for col in ("open_time", "close", "volume", "quote_volume", "taker_buy_quote")
        if col in raw_aux.columns
    ]
    if "open_time" not in cols or "close" not in cols:
        return None
    df = raw_aux[cols].copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    bars = df.set_index("open_time").sort_index()
    return bars[~bars.index.duplicated(keep="last")].asfreq("min")


def preopen_features(
    raw: pd.DataFrame,
    *,
    raw_perp: pd.DataFrame | None = None,
    raw_cross: pd.DataFrame | None = None,
    raw_cross_perp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal T-1s pre-open features indexed by target 5m ``window_start``.

    Each row at index ``T`` uses ONLY 1m bars up through ``[T - 1m, T)``.
    """
    bars = _prepare_1m_frame(raw)
    perp_bars = _prepare_aux_frame(raw_perp)
    cross_bars = _prepare_aux_frame(raw_cross)
    cross_perp_bars = _prepare_aux_frame(raw_cross_perp)
    tbl = _compute_1m_feature_table(
        bars,
        perp_bars=perp_bars,
        cross_bars=cross_bars,
        cross_perp_bars=cross_perp_bars,
    )
    # Bar [T - 1m, T) closes at T -> aligns causally to target window [T, T + 5m)
    tbl.index = tbl.index + pd.Timedelta(minutes=1)
    windows = tbl[tbl.index == tbl.index.floor("5min")].copy()
    windows = windows.replace([np.inf, -np.inf], np.nan).dropna(subset=[*FEATURES, "z_hs"])
    windows["p_mm"] = _norm_cdf_array(windows["z_hs"].to_numpy(dtype=float))
    windows["logit_mm"] = logit(windows["p_mm"].to_numpy(dtype=float))
    return windows


_PARTIAL_FLOW_COLS = (
    "volume",
    "quote_volume",
    "taker_buy_base",
    "taker_buy_quote",
    "trades",
)


def _prorate_partial_bar(bar: dict, elapsed_secs: float | None) -> dict:
    """Causally pro-rate cumulative flow fields of an in-progress 1m bar to 60s scale.

    - Leaves ratios (``taker_buy_quote / quote_volume``, ``quote_volume / trades``) invariant.
    - Caps scaling at 4.0x (``max(elapsed_secs, 15.0)``) to avoid early-second noise blowup.
    - Returns unmodified bar when ``elapsed_secs`` is None or ``>= 57.0`` (exact T-3s..T-1s parity).
    """
    if elapsed_secs is None or not math.isfinite(elapsed_secs) or elapsed_secs >= 57.0:
        return bar
    scale = 60.0 / max(float(elapsed_secs), 15.0)
    out = dict(bar)
    for col in _PARTIAL_FLOW_COLS:
        val = out.get(col)
        if val is not None and math.isfinite(float(val)):
            out[col] = float(val) * scale
    return out


def latest_preopen_features(
    raw_1m: pd.DataFrame,
    *,
    partial_bar: dict | None = None,
    partial_elapsed_secs: float | None = None,
    live_headstart_diff: float | None = None,
    vol_7d_5m: float | None = None,
    raw_perp_1m: pd.DataFrame | None = None,
    partial_perp_bar: dict | None = None,
    live_perp_basis_bps: float | None = None,
    raw_cross_1m: pd.DataFrame | None = None,
    partial_cross_bar: dict | None = None,
    raw_cross_perp_1m: pd.DataFrame | None = None,
    partial_cross_perp_bar: dict | None = None,
    live_cross_perp_basis_bps: float | None = None,
) -> dict[str, float]:
    """Compute a single live [T-60s, T-1s] feature dict from recent 1m bars + forming bar."""
    frame = raw_1m.tail(MIN_WARMUP_1M_BARS + 150).copy()
    if partial_bar is not None:
        scaled_bar = _prorate_partial_bar(partial_bar, partial_elapsed_secs)
        frame = pd.concat([frame, pd.DataFrame([scaled_bar])], ignore_index=True)
    bars = _prepare_1m_frame(frame)

    perp_bars: pd.DataFrame | None = None
    if raw_perp_1m is not None and len(raw_perp_1m) > 0:
        pframe = raw_perp_1m.tail(480).copy()
        if partial_perp_bar is not None:
            scaled_pbar = _prorate_partial_bar(partial_perp_bar, partial_elapsed_secs)
            pframe = pd.concat([pframe, pd.DataFrame([scaled_pbar])], ignore_index=True)
        perp_bars = _prepare_aux_frame(pframe)

    cross_bars: pd.DataFrame | None = None
    if raw_cross_1m is not None and len(raw_cross_1m) > 0:
        cframe = raw_cross_1m.tail(120).copy()
        if partial_cross_bar is not None:
            cframe = pd.concat([cframe, pd.DataFrame([partial_cross_bar])], ignore_index=True)
        cross_bars = _prepare_aux_frame(cframe)

    cross_perp_bars: pd.DataFrame | None = None
    if raw_cross_perp_1m is not None and len(raw_cross_perp_1m) > 0:
        cpframe = raw_cross_perp_1m.tail(120).copy()
        if partial_cross_perp_bar is not None:
            cpframe = pd.concat(
                [cpframe, pd.DataFrame([partial_cross_perp_bar])], ignore_index=True
            )
        cross_perp_bars = _prepare_aux_frame(cpframe)

    tbl = _compute_1m_feature_table(
        bars,
        override_last_headstart=live_headstart_diff,
        vol_7d_5m=vol_7d_5m,
        perp_bars=perp_bars,
        override_last_perp_basis_bps=live_perp_basis_bps,
        cross_bars=cross_bars,
        cross_perp_bars=cross_perp_bars,
        override_last_cross_perp_basis_bps=live_cross_perp_basis_bps,
    )
    row = tbl.iloc[-1]
    out_cols = (
        *FEATURES,
        "streak_5m_raw",
        "z_hs",
        "sig_sec",
        "vol_shock_1h_7d",
        "shock_15m_7d",
        "perp_basis_bps",
        "ctx_hour_utc",
        "ctx_min_in_hour",
    )
    result = {col: float(row[col]) for col in out_cols}
    if any(not math.isfinite(val) for val in result.values()):
        raise ValueError(
            f"实时特征存在 NaN/Inf，请确认至少提供 {MIN_WARMUP_1M_BARS} 根连续 1m K 线"
        )
    result["p_mm"] = float(0.5 * (1.0 + math.erf(result["z_hs"] / math.sqrt(2.0))))
    return result


def training_frame(
    raw: pd.DataFrame,
    *,
    raw_perp: pd.DataFrame | None = None,
    raw_cross: pd.DataFrame | None = None,
    raw_cross_perp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach 60s-TWAP (OHLC4 proxy), pure-future TWAP, and spot 5m direction targets."""
    bars = _prepare_1m_frame(raw)
    ohlc4 = 0.25 * (bars["open"] + bars["high"] + bars["low"] + bars["close"])

    # Open TWAP = [T - 1m, T) shifted +1m to T; Close TWAP = [T + 4m, T + 5m) shifted -4m to T
    open_twap = ohlc4.copy()
    open_twap.index = open_twap.index + pd.Timedelta(minutes=1)
    close_twap = ohlc4.copy()
    close_twap.index = close_twap.index - pd.Timedelta(minutes=4)

    spot_5m = bars.resample("5min").agg(
        open_px=("open", "first"),
        close_px=("close", "last"),
        n=("close", "size"),
    )
    spot_5m = spot_5m[spot_5m["n"] == 5].copy()
    spot_5m["up_spot"] = (spot_5m["close_px"] > spot_5m["open_px"]).astype(float)

    twap_df = pd.DataFrame({"open_twap": open_twap, "close_twap": close_twap})
    twap_df = twap_df[twap_df.index == twap_df.index.floor("5min")].dropna()
    twap_df["up_twap"] = (twap_df["close_twap"] > twap_df["open_twap"]).astype(float)

    feats = preopen_features(
        raw,
        raw_perp=raw_perp,
        raw_cross=raw_cross,
        raw_cross_perp=raw_cross_perp,
    )
    joined = feats.join(twap_df, how="inner").join(spot_5m[["up_spot"]], how="inner")
    # Pure-future target: strictly (close_twap(T+5m) > spot_close(T)), zero headstart leakage
    joined["up_fut_twap"] = (joined["close_twap"] > joined["close_px"]).astype(float)
    sd_261 = (joined["close_px"] * joined["sig_sec"] * math.sqrt(261.0)).replace(0.0, np.nan)
    joined["fut_z"] = ((joined["close_twap"] - joined["close_px"]) / sd_261).clip(-2.5, 2.5)
    return joined.dropna(subset=[*FEATURES, "up_twap", "up_fut_twap", "logit_mm", "fut_z"])


