"""Training-frame construction from 1m spot/perp bars."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .constants import _INV_SQRT_4LN2, _SQRT_3


def _prep_spot_1m(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("open_time").drop_duplicates("open_time", keep="last").copy()
    out["ts"] = (pd.to_datetime(out["open_time"], utc=True).astype("int64") // 10**9).astype(
        np.int64
    )
    out["ohlc4"] = 0.25 * (out["open"] + out["high"] + out["low"] + out["close"])
    out["lr"] = np.log(out["close"] / out["close"].shift(1))
    out["sig_5m"] = out["lr"].rolling(5, min_periods=3).std().clip(lower=1e-4)
    out["sig_15m"] = out["lr"].rolling(15, min_periods=10).std().clip(lower=1e-4)
    out["sig_30m"] = out["lr"].rolling(30, min_periods=15).std().clip(lower=1e-4)
    out["sig_60m"] = out["lr"].rolling(60, min_periods=30).std().clip(lower=1e-4)
    hl = np.log(out["high"] / out["low"].clip(lower=1e-9)) * _INV_SQRT_4LN2
    out["hl_vol_1m"] = hl
    out["hl_vol_5m"] = hl.rolling(5, min_periods=3).mean().clip(lower=1e-4)
    out["hl_vol_30m"] = hl.rolling(30, min_periods=15).mean().clip(lower=1e-4)
    tbr = np.where(out["quote_volume"] > 0, out["taker_buy_quote"] / out["quote_volume"], 0.5)
    out["ofi_1m"] = 2.0 * tbr - 1.0
    out["qvol_ma60"] = out["quote_volume"].rolling(60, min_periods=20).mean().clip(lower=1.0)
    out["trades_ma60"] = out["trades"].rolling(60, min_periods=20).mean().clip(lower=1.0)
    rng = (out["high"] - out["low"]).clip(lower=1e-9)
    out["bar_pos"] = (out["close"] - out["low"]) / rng
    return out.set_index("ts")


def _prep_perp_1m(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("open_time").drop_duplicates("open_time", keep="last").copy()
    out["ts"] = (pd.to_datetime(out["open_time"], utc=True).astype("int64") // 10**9).astype(
        np.int64
    )
    tbr = np.where(out["quote_volume"] > 0, out["taker_buy_quote"] / out["quote_volume"], 0.5)
    out["ofi_1m"] = 2.0 * tbr - 1.0
    out["qvol_ma60"] = out["quote_volume"].rolling(60, min_periods=20).mean().clip(lower=1.0)
    return out[
        ["ts", "open", "high", "low", "close", "quote_volume", "ofi_1m", "qvol_ma60"]
    ].set_index("ts")


def build_inplay_training_frame(
    spot_1m: pd.DataFrame,
    perp_1m: pd.DataFrame,
    cross_spot_1m: pd.DataFrame,
    cross_perp_1m: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal 48-feature training frame at ``t = 240s`` (``secs_left = 60s``)."""
    k1 = _prep_spot_1m(spot_1m)
    p1 = _prep_perp_1m(perp_1m)
    c1 = _prep_spot_1m(cross_spot_1m)
    cp1 = _prep_perp_1m(cross_perp_1m)

    t_min = max(int(k1.index.min()), int(p1.index.min()), int(c1.index.min()), int(cp1.index.min()))
    t_max = min(int(k1.index.max()), int(p1.index.max()), int(c1.index.max()), int(cp1.index.max()))
    t_min = ((t_min + 3600) // 300) * 300
    t_max = ((t_max - 600) // 300) * 300
    all_ts = np.arange(t_min, t_max + 1, 300, dtype=np.int64)

    open_twap = k1["ohlc4"].reindex(all_ts - 60).to_numpy()
    open_close = k1["close"].reindex(all_ts - 60).to_numpy()
    close_twap = k1["ohlc4"].reindex(all_ts + 240).to_numpy()

    last_bar_ts = all_ts + 180  # covers [T+180, T+240), close is t=240s
    px_t = k1["close"].reindex(last_bar_ts).to_numpy()
    bar_closes = np.column_stack(
        [k1["close"].reindex(all_ts + m * 60).to_numpy() for m in range(4)]
    )
    bar_highs = np.column_stack([k1["high"].reindex(all_ts + m * 60).to_numpy() for m in range(4)])
    bar_lows = np.column_stack([k1["low"].reindex(all_ts + m * 60).to_numpy() for m in range(4)])
    bar_qvols = np.column_stack(
        [k1["quote_volume"].reindex(all_ts + m * 60).to_numpy() for m in range(4)]
    )
    bar_ofis = np.column_stack([k1["ofi_1m"].reindex(all_ts + m * 60).to_numpy() for m in range(4)])
    bar_pofis = np.column_stack(
        [p1["ofi_1m"].reindex(all_ts + m * 60).to_numpy() for m in range(4)]
    )

    sig_5m = k1["sig_5m"].reindex(last_bar_ts).to_numpy()
    sig_15m = k1["sig_15m"].reindex(last_bar_ts).to_numpy()
    sig_30m = k1["sig_30m"].reindex(last_bar_ts).to_numpy()
    sig_60m = k1["sig_60m"].reindex(last_bar_ts).to_numpy()
    hl_vol_1m = k1["hl_vol_1m"].reindex(last_bar_ts).to_numpy()
    hl_vol_5m = k1["hl_vol_5m"].reindex(last_bar_ts).to_numpy()
    hl_vol_30m = k1["hl_vol_30m"].reindex(last_bar_ts).to_numpy()
    qvol_ma60 = k1["qvol_ma60"].reindex(last_bar_ts).to_numpy()
    trades_1m = k1["trades"].reindex(last_bar_ts).to_numpy()
    trades_ma60 = k1["trades_ma60"].reindex(last_bar_ts).to_numpy()
    bar_pos_last = k1["bar_pos"].reindex(last_bar_ts).to_numpy()

    px_pre5 = k1["close"].reindex(all_ts - 360).to_numpy()
    px_pre1 = k1["close"].reindex(all_ts - 120).to_numpy()

    p_open = p1["close"].reindex(all_ts - 60).to_numpy()
    p_t = p1["close"].reindex(last_bar_ts).to_numpy()
    p_prev = p1["close"].reindex(last_bar_ts - 60).to_numpy()
    p_qvol = p1["quote_volume"].reindex(last_bar_ts).to_numpy()
    p_qvol_ma60 = p1["qvol_ma60"].reindex(last_bar_ts).to_numpy()

    c_open_twap = c1["ohlc4"].reindex(all_ts - 60).to_numpy()
    c_px_t = c1["close"].reindex(last_bar_ts).to_numpy()
    c_px_prev = c1["close"].reindex(last_bar_ts - 60).to_numpy()
    c_sig_30m = c1["sig_30m"].reindex(last_bar_ts).to_numpy()
    c_ofi_1m = c1["ofi_1m"].reindex(last_bar_ts).to_numpy()
    cp_ofi_1m = cp1["ofi_1m"].reindex(last_bar_ts).to_numpy()
    cp_open = cp1["close"].reindex(all_ts - 60).to_numpy()
    cp_t = cp1["close"].reindex(last_bar_ts).to_numpy()

    raw_move = np.log(px_t / open_twap)
    lead_up = raw_move >= 0.0
    s = np.where(lead_up, 1.0, -1.0)
    up_twap = close_twap > open_twap
    y = (lead_up == up_twap).astype(np.float64)

    move_lead = s * raw_move
    z_30m = move_lead / sig_30m
    z_5m = move_lead / sig_5m
    z_15m = move_lead / sig_15m
    z_60m = move_lead / sig_60m
    z_hl5 = move_lead / hl_vol_5m
    z_hl30 = move_lead / hl_vol_30m
    z_twap = move_lead / (sig_30m / _SQRT_3)
    z_conservative = np.minimum(z_30m, np.minimum(z_5m, z_hl5))

    prev_closes = np.column_stack([open_close, bar_closes[:, :-1]])
    bar_rets = s[:, None] * np.log(bar_closes / prev_closes)
    ret_last1m = bar_rets[:, -1]
    ret_last2m = bar_rets[:, -1] + bar_rets[:, -2]
    accel_1m = ret_last1m - (move_lead * 0.25)
    mono_frac = (bar_rets > 0.0).mean(axis=1)
    path_eff = move_lead / (np.abs(bar_rets).sum(axis=1) + 1e-6)

    run_high = bar_highs.max(axis=1)
    run_low = bar_lows.min(axis=1)
    best_fav = np.where(lead_up, np.log(run_high / open_twap), np.log(open_twap / run_low))
    worst_adv = np.where(lead_up, np.log(open_twap / run_low), np.log(run_high / open_twap))
    pullback_from_ext = (best_fav - move_lead) / (sig_30m + 1e-6)
    pullback_ratio = (best_fav - move_lead) / (best_fav + 1e-6)
    last_bar_close_ext = np.where(lead_up, bar_pos_last, 1.0 - bar_pos_last)
    headstart_lead = s * np.log(open_close / open_twap) / (sig_30m + 1e-6)
    pre5m_ret_lead = s * np.log(open_close / px_pre5) / (sig_30m * math.sqrt(5.0) + 1e-6)
    pre1m_ret_lead = s * np.log(open_close / px_pre1) / (sig_30m + 1e-6)

    vol_ratio_5_30 = sig_5m / (sig_30m + 1e-6)
    vol_ratio_5_60 = sig_5m / (sig_60m + 1e-6)
    hl_ratio_5_30 = hl_vol_5m / (hl_vol_30m + 1e-6)
    last_bar_vol_shock = hl_vol_1m / (hl_vol_30m + 1e-6)

    ofi_spot_1m = s * bar_ofis[:, -1]
    ofi_spot_4m = s * bar_ofis.mean(axis=1)
    ofi_perp_1m = s * bar_pofis[:, -1]
    ofi_perp_4m = s * bar_pofis.mean(axis=1)
    ofi_dual_1m = 0.5 * (ofi_spot_1m + ofi_perp_1m)
    vol_surge_4m = bar_qvols.mean(axis=1) / qvol_ma60
    vol_surge_1m = bar_qvols[:, -1] / qvol_ma60
    last1m_vol_share = bar_qvols[:, -1] / (bar_qvols.sum(axis=1) + 1.0)
    trade_surge_1m = trades_1m / trades_ma60

    perp_basis_open = (p_open - open_close) / open_close * 1e4
    perp_basis_t = (p_t - px_t) / px_t * 1e4
    perp_basis_chg_lead = s * (perp_basis_t - perp_basis_open)
    perp_basis_level_lead = s * perp_basis_t
    perp_lead_1m = s * (np.log(p_t / p_prev) - np.log(px_t / bar_closes[:, -2])) * 1e4
    perp_spot_vol_ratio = (p_qvol / p_qvol_ma60) / (vol_surge_1m + 0.1)

    cross_move = s * np.log(c_px_t / c_open_twap)
    cross_z_30m = cross_move / c_sig_30m
    cross_ret_1m = s * np.log(c_px_t / c_px_prev) / (c_sig_30m + 1e-6)
    cross_ofi_spot_1m = s * c_ofi_1m
    cross_ofi_perp_1m = s * cp_ofi_1m
    cross_basis_chg = s * (((cp_t - c_px_t) / c_px_t - (cp_open - c_open_twap) / c_open_twap) * 1e4)
    rel_z_diff = z_30m - cross_z_30m

    utc_hour = (all_ts % 86400) / 3600.0
    data = {
        "window_ts": all_ts,
        "lead_up": lead_up,
        "up_twap": up_twap,
        "y": y,
        "z_30m": z_30m,
        "z_5m": z_5m,
        "z_15m": z_15m,
        "z_60m": z_60m,
        "z_hl5": z_hl5,
        "z_hl30": z_hl30,
        "z_twap": z_twap,
        "z_conservative": z_conservative,
        "move_bps": move_lead * 1e4,
        "ret_last1m_z": ret_last1m / (sig_30m + 1e-6),
        "ret_last2m_z": ret_last2m / (sig_30m + 1e-6),
        "accel_1m_z": accel_1m / (sig_30m + 1e-6),
        "mono_frac": mono_frac,
        "path_eff": path_eff,
        "pullback_from_ext": pullback_from_ext,
        "pullback_ratio": pullback_ratio,
        "worst_adv_z": worst_adv / (sig_30m + 1e-6),
        "last_bar_close_ext": last_bar_close_ext,
        "headstart_lead": headstart_lead,
        "pre5m_ret_lead": pre5m_ret_lead,
        "pre1m_ret_lead": pre1m_ret_lead,
        "sig_30m_bps": sig_30m * 1e4,
        "vol_ratio_5_30": vol_ratio_5_30,
        "vol_ratio_5_60": vol_ratio_5_60,
        "hl_ratio_5_30": hl_ratio_5_30,
        "last_bar_vol_shock": last_bar_vol_shock,
        "ofi_spot_1m": ofi_spot_1m,
        "ofi_spot_4m": ofi_spot_4m,
        "ofi_perp_1m": ofi_perp_1m,
        "ofi_perp_4m": ofi_perp_4m,
        "ofi_dual_1m": ofi_dual_1m,
        "vol_surge_4m": np.log1p(np.clip(vol_surge_4m, 0.0, 50.0)),
        "vol_surge_1m": np.log1p(np.clip(vol_surge_1m, 0.0, 50.0)),
        "last1m_vol_share": last1m_vol_share,
        "trade_surge_1m": np.log1p(np.clip(trade_surge_1m, 0.0, 50.0)),
        "perp_basis_chg_lead": np.clip(perp_basis_chg_lead, -30.0, 30.0),
        "perp_basis_level_lead": np.clip(perp_basis_level_lead, -50.0, 50.0),
        "perp_lead_1m": np.clip(perp_lead_1m, -30.0, 30.0),
        "perp_spot_vol_ratio": np.log1p(np.clip(perp_spot_vol_ratio, 0.0, 20.0)),
        "cross_z_30m": cross_z_30m,
        "cross_ret_1m": cross_ret_1m,
        "cross_ofi_spot_1m": cross_ofi_spot_1m,
        "cross_ofi_perp_1m": cross_ofi_perp_1m,
        "cross_basis_chg": np.clip(cross_basis_chg, -30.0, 30.0),
        "rel_z_diff": rel_z_diff,
        "lead_is_up": lead_up.astype(float),
        "hour_sin": np.sin(2.0 * math.pi * utc_hour / 24.0),
        "hour_cos": np.cos(2.0 * math.pi * utc_hour / 24.0),
    }
    return pd.DataFrame(data).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


