"""Strictly causal In-Play ("捡漏") strategy & indicator backtest engine.

Uses the exact production probability, EWMA volatility, TWAP60 Brownian-bridge,
CLOB logit-shrinkage, and Polymarket dynamic-fee math from ``inplay.engine`` so
backtests and live execution share 100% identical decision formulas.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..execution import all_in_unit_cost, polymarket_fee
from .engine import (
    InPlayTailConfig,
    blend_prob_with_clob_mid,
    compute_causal_twap_state,
    eth_legacy_inplay_config,
    eth_optimized_inplay_config,
)
from .mathops import norm_cdf, student_t_cdf

CLEAN_OPEN_SOURCES: tuple[str, ...] = (
    "chainlink_twap60",
    "gamma_ptb",
    "binance_twap60_minus_basis",
)


@dataclass(slots=True)
class InPlayBacktestTrade:
    slug: str
    symbol: str
    horizon_min: int
    start_epoch: int
    secs_left: float
    side: str
    p_phys: float
    p_final: float
    ask: float
    fill_ask: float
    unit_cost: float
    ev: float
    won: bool
    pnl_usdc: float


@dataclass(slots=True)
class InPlayBacktestSummary:
    n_windows: int
    n_trades: int
    win_rate: float
    breakeven_wr: float
    avg_ask: float
    total_pnl: float
    roi_pct: float
    sharpe: float
    max_drawdown: float
    bootstrap_p: float
    logloss_mid: float
    logloss_model: float
    delta_logloss: float
    brier_mid: float
    brier_model: float


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _binary_brier(y: np.ndarray, p: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    return float(np.mean((y - p) ** 2))


def compute_causal_1m_vol_frame(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal closed-bar 1m volatility series (available at open_time + 60s)."""
    df = df_1m.sort_values("open_time").reset_index(drop=True)
    open_ts = pd.to_datetime(df["open_time"], utc=True)
    epoch = (open_ts.astype("int64") // 10**9).to_numpy(dtype=np.int64)
    c = df["close"].to_numpy(dtype=np.float64)

    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))
    s_lr = pd.Series(lr)
    s_lr2 = pd.Series(lr * lr)

    sig_30m_s = s_lr.rolling(30, min_periods=5).std(ddof=1).fillna(0.0005)
    sig_30m = sig_30m_s.to_numpy(dtype=np.float64)
    sig_5m = s_lr.rolling(5, min_periods=3).std(ddof=1).fillna(sig_30m_s).to_numpy(dtype=np.float64)
    ewma_v10 = (
        s_lr2.ewm(halflife=10.0, min_periods=3).mean().fillna(0.0005**2).to_numpy(dtype=np.float64)
    )
    ewma_v5 = (
        s_lr2.ewm(halflife=5.0, min_periods=3).mean().fillna(0.0005**2).to_numpy(dtype=np.float64)
    )
    sig_ewma_blend = np.sqrt(np.maximum(0.5 * ewma_v10 + 0.5 * ewma_v5, 1e-12))

    open_px = df["open"].to_numpy(dtype=np.float64) if "open" in df.columns else c.copy()
    return pd.DataFrame(
        {
            "avail_ts": (epoch + 60).astype(np.float64),
            "epoch": epoch,
            "open": open_px,
            "close": c,
            "sig_30m": sig_30m,
            "sig_5m": sig_5m,
            "sig_ewma_blend": sig_ewma_blend,
        }
    )


def load_reactive_clob_dataset(
    reactive_db: Path | str,
    vol_frames: dict[str, pd.DataFrame],
    *,
    symbol: str | None = None,
    horizon_min: int | None = None,
    clean_only: bool = True,
) -> pd.DataFrame:
    """Load real CLOB tick dataset joined with settled windows and strictly causal 1m vol."""
    con = sqlite3.connect(str(reactive_db))
    try:
        where = ["up_won IS NOT NULL", "spot_open IS NOT NULL", "spot_open > 0"]
        if clean_only:
            src_list = ",".join(f"'{s}'" for s in CLEAN_OPEN_SOURCES)
            where.append(f"open_source IN ({src_list})")
        if symbol is not None:
            where.append(f"UPPER(symbol) = '{symbol.upper()}'")
        if horizon_min is not None:
            where.append(f"horizon_min = {int(horizon_min)}")
        w = pd.read_sql_query(
            f"""
            SELECT slug, symbol, horizon_min, start_epoch, end_epoch, taker_fee_rate,
                   spot_open, up_won, open_source
            FROM windows
            WHERE {' AND '.join(where)}
            """,
            con,
        )
        t = pd.read_sql_query(
            """
            SELECT ts, slug, symbol, horizon_min, secs_to_end, spot_now,
                   yes_bid, yes_ask, no_bid, no_ask, mid_yes,
                   eth_d_slope_5s, btc_tbi_15s
            FROM market_ticks
            ORDER BY slug, ts
            """,
            con,
        )
    finally:
        con.close()

    if w.empty or t.empty:
        return pd.DataFrame()

    df = t.merge(w, on=["slug", "symbol", "horizon_min"], how="inner").dropna(
        subset=["yes_bid", "yes_ask", "no_bid", "no_ask", "mid_yes", "spot_now"]
    )
    df = df[
        (df["yes_ask"] > 0.01)
        & (df["yes_ask"] < 0.995)
        & (df["no_ask"] > 0.01)
        & (df["no_ask"] < 0.995)
    ].copy()
    if df.empty:
        return df

    parts: list[pd.DataFrame] = []
    for sym, sub in df.groupby("symbol"):
        sym_u = str(sym).upper()
        vdf = vol_frames.get(sym_u)
        if vdf is None or vdf.empty:
            continue
        s_copy = sub.sort_values("ts").copy()
        s_copy["ts"] = s_copy["ts"].astype(np.float64)
        v_sub = vdf[["avail_ts", "sig_30m", "sig_5m", "sig_ewma_blend"]].sort_values("avail_ts")
        merged = pd.merge_asof(
            s_copy, v_sub, left_on="ts", right_on="avail_ts", direction="backward"
        ).drop(columns=["avail_ts"])
        parts.append(merged)

    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True).sort_values(["slug", "ts"]).reset_index(drop=True)

    # Strictly causal per-tick 10s spot return, 10s CLOB mid change, and TWAP60 points
    n = len(out)
    r10 = np.full(n, np.nan)
    mc10 = np.full(n, np.nan)
    tw_pts_col: list[list[float]] = [[] for _ in range(n)]

    ts_a = out["ts"].to_numpy(dtype=np.float64)
    sp_a = out["spot_now"].to_numpy(dtype=np.float64)
    mid_a = out["mid_yes"].to_numpy(dtype=np.float64)
    end_a = out["end_epoch"].to_numpy(dtype=np.int64)
    hm_a = out["horizon_min"].to_numpy(dtype=np.int32)

    for _slug, idx in out.groupby("slug", sort=False).indices.items():
        m = len(idx)
        end_ep = int(end_a[idx[0]])
        hmin = int(hm_a[idx[0]])
        sec_map: dict[int, float] = {}
        for j in range(m):
            i = int(idx[j])
            cur_ts = ts_a[i]
            cur_sp = sp_a[i]
            # Look back to nearest tick 7s..25s earlier
            k = j - 1
            while k >= 0 and (cur_ts - ts_a[int(idx[k])]) < 7.0:
                k -= 1
            if k >= 0 and (cur_ts - ts_a[int(idx[k])]) <= 25.0:
                ki = int(idx[k])
                if sp_a[ki] > 0.0:
                    r10[i] = (cur_sp - sp_a[ki]) / sp_a[ki] * 10000.0
                mc10[i] = mid_a[i] - mid_a[ki]

            if hmin == 5 and cur_ts >= end_ep - 60:
                sec = min(end_ep - 1, int(cur_ts))
                sec_map[sec] = cur_sp
                items = sorted(sec_map.items())
                if len(items) >= 2:
                    s0 = max(end_ep - 60, items[0][0])
                    s1 = min(end_ep - 1, int(cur_ts))
                    pts: list[float] = []
                    pi = 0
                    val = items[0][1]
                    for s in range(s0, s1 + 1):
                        while pi < len(items) and items[pi][0] <= s:
                            val = items[pi][1]
                            pi += 1
                        pts.append(val)
                    tw_pts_col[i] = pts[-59:]
                else:
                    tw_pts_col[i] = [cur_sp]

    out["spot_ret_10s_bps"] = r10
    out["clob_mid_chg_10s"] = mc10
    out["known_twap_points"] = tw_pts_col
    return out


def replay_inplay_config(
    df: pd.DataFrame,
    config: InPlayTailConfig,
    *,
    slippage_penalty: float = 0.005,
    stake_usdc: float | None = None,
    use_twap60: bool | None = None,
    seed: int = 42,
) -> tuple[InPlayBacktestSummary, list[InPlayBacktestTrade]]:
    """Strictly causal 1-trade-per-window replay of ``InPlayTailConfig`` on real CLOB ticks."""
    if df.empty:
        empty = InPlayBacktestSummary(
            n_windows=0,
            n_trades=0,
            win_rate=0.0,
            breakeven_wr=0.0,
            avg_ask=0.0,
            total_pnl=0.0,
            roi_pct=0.0,
            sharpe=0.0,
            max_drawdown=0.0,
            bootstrap_p=1.0,
            logloss_mid=0.0,
            logloss_model=0.0,
            delta_logloss=0.0,
            brier_mid=0.0,
            brier_model=0.0,
        )
        return empty, []

    stake = float(config.snipe_stake_usdc if stake_usdc is None else stake_usdc)
    n_rows = len(df)
    p_yes_arr = np.empty(n_rows, dtype=np.float64)
    z_up_arr = np.empty(n_rows, dtype=np.float64)
    mean_fin_arr = np.empty(n_rows, dtype=np.float64)

    sp_a = df["spot_now"].to_numpy(dtype=np.float64)
    op_a = df["spot_open"].to_numpy(dtype=np.float64)
    ste_a = df["secs_to_end"].to_numpy(dtype=np.float64)
    s30_a = df["sig_30m"].to_numpy(dtype=np.float64)
    s5_a = df["sig_5m"].to_numpy(dtype=np.float64)
    sew_a = df["sig_ewma_blend"].to_numpy(dtype=np.float64)
    ya_a = df["yes_ask"].to_numpy(dtype=np.float64)
    na_a = df["no_ask"].to_numpy(dtype=np.float64)
    yb_a = df["yes_bid"].to_numpy(dtype=np.float64)
    nb_a = df["no_bid"].to_numpy(dtype=np.float64)
    mid_a = df["mid_yes"].to_numpy(dtype=np.float64)
    fee_a = df["taker_fee_rate"].to_numpy(dtype=np.float64)
    up_a = df["up_won"].to_numpy(dtype=np.int32)
    hm_a = df["horizon_min"].to_numpy(dtype=np.int32)
    ep_a = df["start_epoch"].to_numpy(dtype=np.int64)
    sym_a = df["symbol"].astype(str).to_numpy()
    r10_a = df["spot_ret_10s_bps"].to_numpy(dtype=np.float64)
    mc10_a = df["clob_mid_chg_10s"].to_numpy(dtype=np.float64)
    tbi_a = (
        df["btc_tbi_15s"].to_numpy(dtype=np.float64)
        if "btc_tbi_15s" in df.columns
        else np.full(n_rows, np.nan)
    )
    tw_pts_list = df["known_twap_points"].tolist()

    for i in range(n_rows):
        base_sig = sew_a[i] if config.vol_mode == "ewma_blend" else s30_a[i]
        tw_active = (hm_a[i] == 5) if use_twap60 is None else bool(use_twap60)
        if tw_active:
            mean_f, _sig_f, z_up, _nk = compute_causal_twap_state(
                open_ref=op_a[i],
                live_eff_px=sp_a[i],
                known_twap_points=tw_pts_list[i],
                secs_left=ste_a[i],
                sig_30m_1m=base_sig,
                cl_lag_secs=0.35,
                sig_5m_1m=s5_a[i],
                vol_5m_mult=config.vol_5m_mult,
                basis_noise_bps=config.basis_noise_bps,
                min_sig_1m=config.min_sig_1m,
            )
        else:
            # 15m boundary settlement: pure terminal Brownian motion
            sig_1m = max(float(base_sig), max(0.0, float(config.min_sig_1m)))
            if config.vol_5m_mult > 0.0 and math.isfinite(s5_a[i]) and s5_a[i] > 0.0:
                sig_1m = max(sig_1m, config.vol_5m_mult * float(s5_a[i]))
            sig_sec = max(sig_1m / math.sqrt(60.0), 1e-6)
            mean_f = sp_a[i]
            bm_var = (mean_f * sig_sec) ** 2 * max(0.5, ste_a[i])
            bstd = abs(op_a[i]) * max(0.0, float(config.basis_noise_bps)) * 1e-4
            sf = max(math.sqrt(bm_var + bstd * bstd), 1e-6)
            z_up = (mean_f - op_a[i]) / sf

        mean_fin_arr[i] = mean_f
        z_up_arr[i] = z_up
        p_raw = student_t_cdf(z_up, config.tail_df) if config.tail_df else norm_cdf(z_up)
        p_yes_arr[i] = blend_prob_with_clob_mid(
            max(0.001, min(0.999, p_raw)), mid_a[i], config.clob_blend_weight
        )

    # 每个窗口只计一个最早可用 tick，避免把同一结果重复计分。
    score_idx = (
        df.assign(_row=np.arange(n_rows))
        .sort_values(["slug", "ts", "_row"])
        .groupby("slug", sort=False)
        .head(1)["_row"]
        .to_numpy(dtype=np.int64)
    )
    y_score = up_a[score_idx].astype(np.float64)
    mid_score = mid_a[score_idx]
    model_score = p_yes_arr[score_idx]
    ll_mid = _binary_logloss(y_score, mid_score)
    ll_mod = _binary_logloss(y_score, model_score)
    br_mid = _binary_brier(y_score, mid_score)
    br_mod = _binary_brier(y_score, model_score)

    trades: list[InPlayBacktestTrade] = []
    slug_order = df.groupby("slug", sort=False)["start_epoch"].first().sort_values().index.tolist()
    idx_map = df.groupby("slug", sort=False).indices

    for slug in slug_order:
        idxs = idx_map[slug]
        for idx_raw in idxs:
            i = int(idx_raw)
            fee = fee_a[i] if math.isfinite(fee_a[i]) else 0.01
            if config.max_fee_rate is not None and fee > config.max_fee_rate + 1e-9:
                continue
            ste = ste_a[i]
            if not (config.min_secs_left <= ste <= config.max_secs_left):
                continue

            z_up = z_up_arr[i]
            lead_up = z_up >= 0.0
            side_sign = 1.0 if lead_up else -1.0
            z_abs = abs(z_up)
            z_need = config.z_v3_60_30_min if ste > 30.0 else config.z_v3_30_5_min
            if z_abs < z_need:
                continue

            spot_ok = (sp_a[i] > op_a[i]) if lead_up else (sp_a[i] < op_a[i])
            if not spot_ok:
                continue
            if config.min_gap_bps > 0.0:
                live_gap = abs(sp_a[i] - op_a[i]) / op_a[i] * 10000.0
                twap_gap = abs(mean_fin_arr[i] - op_a[i]) / op_a[i] * 10000.0
                if min(live_gap, twap_gap) < config.min_gap_bps:
                    continue

            if config.min_spot_ret_10s_bps is not None and math.isfinite(r10_a[i]):
                if side_sign * r10_a[i] < config.min_spot_ret_10s_bps:
                    continue
            if config.max_adverse_ofi is not None and config.max_adverse_ofi > 0.0:
                if math.isfinite(tbi_a[i]) and (side_sign * tbi_a[i]) < -config.max_adverse_ofi:
                    continue
            if config.max_clob_drop_10s is not None and config.max_clob_drop_10s > 0.0:
                if math.isfinite(mc10_a[i]) and (side_sign * mc10_a[i]) < -config.max_clob_drop_10s:
                    continue

            ask = ya_a[i] if lead_up else na_a[i]
            bid = yb_a[i] if lead_up else nb_a[i]
            if not (config.min_ask <= ask <= config.max_ask):
                continue
            if config.max_spread is not None and (ask - bid) > config.max_spread + 1e-9:
                continue

            p_raw_side = student_t_cdf(z_abs, config.tail_df) if config.tail_df else norm_cdf(z_abs)
            p_phys = max(0.001, min(0.999, p_raw_side))
            rev_mid = 0.5 * (bid + ask) if bid > 0.0 and ask > bid else None
            p_final = blend_prob_with_clob_mid(p_phys, rev_mid, config.clob_blend_weight)

            if (p_final - ask) > config.max_divergence + 1e-9:
                continue
            unit_top = all_in_unit_cost(ask, fee, config.execution_buffer)
            if (1.0 - unit_top) < config.min_net:
                continue
            ev = p_final - unit_top
            if ev < config.min_ev:
                continue

            fill_ask = min(0.99, ask + max(0.0, float(slippage_penalty)))
            unit_cost = fill_ask + polymarket_fee(fill_ask, fee)
            if unit_cost >= 0.995:
                continue
            shares = stake / unit_cost
            won = (up_a[i] == 1) if lead_up else (up_a[i] == 0)
            pnl = shares * (1.0 - unit_cost) if won else -stake

            trades.append(
                InPlayBacktestTrade(
                    slug=str(slug),
                    symbol=str(sym_a[i]),
                    horizon_min=int(hm_a[i]),
                    start_epoch=int(ep_a[i]),
                    secs_left=round(float(ste), 2),
                    side="YES" if lead_up else "NO",
                    p_phys=round(p_phys, 5),
                    p_final=round(p_final, 5),
                    ask=round(float(ask), 4),
                    fill_ask=round(float(fill_ask), 4),
                    unit_cost=round(float(unit_cost), 5),
                    ev=round(float(ev), 5),
                    won=bool(won),
                    pnl_usdc=round(float(pnl), 4),
                )
            )
            break

    n_win = len(score_idx)
    if not trades:
        return (
            InPlayBacktestSummary(
                n_windows=n_win,
                n_trades=0,
                win_rate=0.0,
                breakeven_wr=0.0,
                avg_ask=0.0,
                total_pnl=0.0,
                roi_pct=0.0,
                sharpe=0.0,
                max_drawdown=0.0,
                bootstrap_p=1.0,
                logloss_mid=round(ll_mid, 5),
                logloss_model=round(ll_mod, 5),
                delta_logloss=round(ll_mod - ll_mid, 5),
                brier_mid=round(br_mid, 5),
                brier_model=round(br_mod, 5),
            ),
            trades,
        )

    pnls = np.array([tr.pnl_usdc for tr in trades], dtype=np.float64)
    n_tr = len(trades)
    tot = float(pnls.sum())
    wr = float(np.mean([1.0 if tr.won else 0.0 for tr in trades])) * 100.0
    be = float(np.mean([tr.unit_cost for tr in trades])) * 100.0
    avg_ask = float(np.mean([tr.fill_ask for tr in trades]))
    std = float(np.std(pnls, ddof=1)) if n_tr > 1 else 0.0
    sharpe = (float(np.mean(pnls)) / std * math.sqrt(n_tr)) if std > 1e-9 else 0.0
    eq = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    maxdd = float(np.max(peak - eq))
    rng = np.random.default_rng(seed)
    boots = rng.choice(pnls, size=(3000, n_tr), replace=True).mean(axis=1)
    p_boot = float(np.mean(boots <= 0.0))

    summary = InPlayBacktestSummary(
        n_windows=n_win,
        n_trades=n_tr,
        win_rate=round(wr, 2),
        breakeven_wr=round(be, 2),
        avg_ask=round(avg_ask, 4),
        total_pnl=round(tot, 3),
        roi_pct=round(tot / (n_tr * stake) * 100.0, 2),
        sharpe=round(sharpe, 2),
        max_drawdown=round(maxdd, 3),
        bootstrap_p=round(p_boot, 4),
        logloss_mid=round(ll_mid, 5),
        logloss_model=round(ll_mod, 5),
        delta_logloss=round(ll_mod - ll_mid, 5),
        brier_mid=round(br_mid, 5),
        brier_model=round(br_mod, 5),
    )
    return summary, trades


def run_chronological_oos_split(
    df: pd.DataFrame,
    config: InPlayTailConfig,
    *,
    split_frac: float = 0.5,
    slippage_penalty: float = 0.005,
    stake_usdc: float | None = None,
) -> tuple[InPlayBacktestSummary, InPlayBacktestSummary]:
    """Evaluate a config on chronological first-half (dev) vs second-half (blind OOS)."""
    epochs = sorted(df["start_epoch"].unique())
    if len(epochs) < 2:
        s, _ = replay_inplay_config(
            df, config, slippage_penalty=slippage_penalty, stake_usdc=stake_usdc
        )
        return s, s
    cut_idx = max(1, min(len(epochs) - 1, int(len(epochs) * split_frac)))
    cut_ep = epochs[cut_idx]
    h1 = df[df["start_epoch"] < cut_ep].reset_index(drop=True)
    h2 = df[df["start_epoch"] >= cut_ep].reset_index(drop=True)
    s1, _ = replay_inplay_config(
        h1, config, slippage_penalty=slippage_penalty, stake_usdc=stake_usdc
    )
    s2, _ = replay_inplay_config(
        h2, config, slippage_penalty=slippage_penalty, stake_usdc=stake_usdc
    )
    return s1, s2


def compare_configs_report(
    df: pd.DataFrame,
    named_configs: list[tuple[str, InPlayTailConfig]],
    *,
    slippage_penalty: float = 0.005,
) -> list[dict[str, Any]]:
    """Run standardized A/B comparison with full, +1c stress slip, and 50/50 chronological OOS."""
    rows: list[dict[str, Any]] = []
    for name, cfg in named_configs:
        s_all, _ = replay_inplay_config(df, cfg, slippage_penalty=slippage_penalty)
        s_stress, _ = replay_inplay_config(df, cfg, slippage_penalty=max(slippage_penalty, 0.010))
        s_h1, s_h2 = run_chronological_oos_split(df, cfg, slippage_penalty=slippage_penalty)
        rows.append(
            {
                "name": name,
                "all": s_all,
                "stress_1c": s_stress,
                "h1": s_h1,
                "h2_oos": s_h2,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly causal In-Play (捡漏) CLOB backtest")
    parser.add_argument(
        "--reactive-db", required=True, type=Path, help="Path to reactive_paper.sqlite3"
    )
    parser.add_argument("--eth-1m", required=True, type=Path, help="Path to ETH 1m OHLCV parquet")
    parser.add_argument("--btc-1m", type=Path, default=None, help="Optional BTC 1m OHLCV parquet")
    parser.add_argument("--symbol", default="ETH", help="Symbol (ETH or BTC)")
    parser.add_argument("--horizon-min", type=int, default=5, help="Horizon in minutes (5 or 15)")
    parser.add_argument(
        "--slippage", type=float, default=0.005, help="Execution slippage penalty ($)"
    )
    args = parser.parse_args()

    vol_frames: dict[str, pd.DataFrame] = {
        "ETH": compute_causal_1m_vol_frame(pd.read_parquet(args.eth_1m)),
    }
    if args.btc_1m is not None and args.btc_1m.exists():
        vol_frames["BTC"] = compute_causal_1m_vol_frame(pd.read_parquet(args.btc_1m))

    df = load_reactive_clob_dataset(
        args.reactive_db, vol_frames, symbol=args.symbol, horizon_min=args.horizon_min
    )
    if df.empty:
        print("No matching clean CLOB windows found.")
        return

    v1 = eth_legacy_inplay_config()
    v2 = eth_optimized_inplay_config()
    if args.horizon_min == 15:
        v2 = replace(v2, max_secs_left=600.0)
    if args.symbol.upper() == "BTC":
        v1 = replace(v1, max_fee_rate=0.06)
        v2 = replace(v2, max_fee_rate=0.06)

    v2_no_ofi = replace(v2, max_adverse_ofi=None)
    v2_no_mom = replace(v2, min_spot_ret_10s_bps=None, max_adverse_ofi=None)
    v2_no_shrink = replace(v2, clob_blend_weight=1.0)
    v2_with_clob_guard = replace(v2, max_clob_drop_10s=0.02)

    report = compare_configs_report(
        df,
        [
            ("v1_legacy (old_max t6 [5,50s] ask[.75,.96])", v1),
            ("v2_core (ewma_blend t8 w=0.80, no mom/ofi)", v2_no_mom),
            ("v2_mom  (+ ret10s>=-1bp)", v2_no_ofi),
            ("v2_prod (+ ret10s>=-1bp + ofi>=-0.30)", v2),
            ("v2_clob (+ clob_drop<=2c)", v2_with_clob_guard),
            ("v2_nosh (w=1.0 pure physics ablation)", v2_no_shrink),
        ],
        slippage_penalty=args.slippage,
    )
    n_win = df["slug"].nunique()
    print(
        f"\n=== In-Play Backtest: {args.symbol.upper()} {args.horizon_min}m "
        f"(windows={n_win}, ticks={len(df)}) ==="
    )
    for row in report:
        a: InPlayBacktestSummary = row["all"]
        st: InPlayBacktestSummary = row["stress_1c"]
        h1: InPlayBacktestSummary = row["h1"]
        h2: InPlayBacktestSummary = row["h2_oos"]
        print(
            f"  {row['name']:<44s} | dLL={a.delta_logloss:+.4f} | n={a.n_trades:2d} "
            f"WR={a.win_rate:5.1f}% (BE={a.breakeven_wr:4.1f}%) PnL={a.total_pnl:+6.2f}u "
            f"ROI={a.roi_pct:+6.1f}% Sh={a.sharpe:+4.2f} DD={a.max_drawdown:4.1f}u "
            f"p={a.bootstrap_p:.3f} | +1c:{st.roi_pct:+5.1f}% | "
            f"H1:{h1.roi_pct:+5.1f}%(n={h1.n_trades:2d}) "
            f"H2:{h2.roi_pct:+5.1f}%(n={h2.n_trades:2d})"
        )


if __name__ == "__main__":
    main()
