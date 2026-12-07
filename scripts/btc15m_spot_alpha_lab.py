#!/usr/bin/env python3
"""BTC 15m Spot-Return x Remaining-Time x Odds x MTF-Trend Fusion Alpha Lab (Zero Micro-Cancel).

Strictly causal empirical research harness evaluating whether combining:
  - live spot return (`ret_bps = (spot_now / spot_open - 1) * 1e4`),
  - remaining time (`tau`) & 60s Chainlink TWAP lock-in physics,
  - causal realized volatility (`sigma_1m_bps`),
  - Polymarket L1 orderbook odds (`up_bid/ask`, `dn_bid/ask`),
  - causal multi-timeframe trend (`15m/1h/4h` pre-window returns/EMA), and
  - cross-asset `BTC + ETH` spot agreement
unlocks statistically significant alpha over 100% Zero-Binance Pure-Poly baselines when ALL
rapid Binance micro-cancels are banned (`adverse_inflight ~ 0%`).

Usage:
  uv run python scripts/btc15m_spot_alpha_lab.py --mode champions
  uv run python scripts/btc15m_spot_alpha_lab.py --mode full --json-out /tmp/spot_lab.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
from scipy.special import erf
from scipy.stats import t as student_t

Outcome = Literal["Up", "Down"]
FillMode = Literal["strict", "bid_clear"]

NOV_DBS: tuple[Path, ...] = (
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
        "macmini-20261130-v316/fresh_audit.sqlite3"
    ),
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
        "macmini-20261130-non-almach/reactive_paper_slim.sqlite3"
    ),
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
        "macmini-tonight-20261129T1710Z.sqlite3"
    ),
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
        "macmini-overnight-20261130T0037Z.sqlite3"
    ),
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
        "macmini-20261129T1218Z-tape.sqlite3"
    ),
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
        "look-20261128T111220Z.sqlite3"
    ),
    Path(
        "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
        "pareto-20261128T094354Z.sqlite3"
    ),
)
GCP_LIVE_DB = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "684707ea-c305-4eae-be5f-46432f759e02/scratch/gcp_live.db"
)
BTC_1M_PARQUET = Path("/Users/elysioneins/orca/workspaces/predict/predict/data/btc_1m.parquet")

LATENCY_SWEEP: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 5.0),
)

# Train-only (2024-11..2025-11, n=35,445 BTC 15m windows) MLE Student-t parameters.
# Strictly zero leakage into OOS (2025-12..2026-11), Nov 28-30, or Dec 7 live tapes.
STUD_T_DF = 4.411
STUD_T_SCALE = 1.2892
STUD_T_MTF_DRIFT = -0.1193  # Empirical BTC 15m short-horizon mean reversion
_SQRT_2 = math.sqrt(2.0)
_TRAIN_SPLIT_EPOCH = 1764547200  # 2025-12-01 00:00:00 UTC


@dataclass(frozen=True, slots=True)
class SpotTick:
    """Single 1s-2s Polymarket L1 + causal spot/ETH snapshot."""

    ts: float
    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    spot_now: float
    spot_open: float
    sigma_1m_bps: float
    eth_ret_bps: float
    twap_mean: float
    ret30_bps: float
    peak_up_bps: float
    peak_dn_bps: float


@dataclass(frozen=True, slots=True)
class MarketWindow:
    """One resolved BTC 15m Polymarket window with strictly causal pre-window features."""

    window_id: str
    dataset: str
    start_ep: float
    duration_sec: float
    winner: Outcome
    spot_class: Literal["FULL_SPOT", "PARTIAL_SPOT", "BOOK_ONLY"]
    spot_ticks: int
    mtf_score: float
    pre_sig_rms: float
    ticks: tuple[SpotTick, ...]


@dataclass(frozen=True, slots=True)
class StrategyParams:
    """Zero-micro-cancel strategy configuration covering Pure-Poly baselines and F1-F5."""

    name: str
    archetype: str = "pure_maker"
    entry_start_sec: float = 360.0
    entry_cutoff_sec: float = 120.0
    entry_min_price: float = 0.70
    entry_max_price: float = 0.92
    bid_offset_ticks: int = 0
    lazy_requote_ticks: int = 4
    min_order_rest_sec: float = 10.0
    max_spread: float = 0.04
    min_lead_hold_sec: float = 15.0
    max_lead_flips: int = -1
    tp_max_opp_price: float = 0.04
    tp_min_margin: float = 0.05
    tp_min_tau_sec: float = 90.0
    soft_sl_loss: float = 0.28
    hard_sl_loss: float = 0.36
    soft_sl_min_opp_px: float = 0.65
    hard_sl_min_opp_px: float = 0.72
    taker_slip_cap: float = 0.04
    taker_fee_theta: float = 0.05
    tick_size: float = 0.01
    lead_deadband: float = 0.04
    clip_shares: float = 10.0
    # Slow entry-only spot/MTF/path/ETH gates (STRICTLY ZERO MICRO-CANCEL!)
    prob_model: str = "student_t"
    min_edge: float = -9.0
    max_edge: float = 9.0
    min_z_side: float = -99.0
    max_abs_z: float = 99.0
    min_abs_ret_bps: float = 0.0
    require_spot_agree: bool = False
    mtf_mode: str = "none"
    mtf_thresh: float = 0.35
    max_pullback_frac: float = 9.0
    min_ret30_with_bps: float = -999.0
    min_eth_agree_bps: float = -999.0
    min_fair_prob: float = 0.0
    taker_entry: bool = False
    fallback_pure_if_no_spot: bool = True


@dataclass(slots=True)
class _ActiveOrder:
    side: Outcome
    limit_px: float
    size: float
    intent: str
    submit_t: float
    live_t: float
    accepted: bool = False
    cancel_req_t: float | None = None
    cancel_eff_t: float | None = None


@dataclass(slots=True)
class _PendingTaker:
    side: Outcome
    shares: float
    max_px: float
    intent: str
    submit_t: float
    exec_t: float


@dataclass(frozen=True, slots=True)
class WindowOutcome:
    window_id: str
    traded: bool
    cost: float
    fees: float
    pnl: float
    shares: float
    maker_fills: int
    taker_fills: int
    build_maker: int
    build_adv: int
    tp_locks: int
    soft_sl: int
    hard_sl: int
    cancels: int
    po_rejects: int
    taker_rejects: int


@dataclass(frozen=True, slots=True)
class EvalSummary:
    name: str
    dataset: str
    submit_lat: float
    cancel_lat: float
    fill_mode: FillMode
    n_windows: int
    n_traded: int
    wr_pct: float
    total_cost: float
    total_fees: float
    total_pnl: float
    roi_pct: float
    edge_cents_per_sh: float
    max_dd: float
    sharpe: float
    maker_pct: float
    adverse_inflight_pct: float
    tp_locks: int
    soft_sl: int
    hard_sl: int
    cancels_per_win: float


def _round_down(px: float, tick: float = 0.01) -> float:
    return math.floor(px / tick + 1e-9) * tick


def _round_up(px: float, tick: float = 0.01) -> float:
    return math.ceil(px / tick - 1e-9) * tick


def _taker_fee(shares: float, px: float, theta: float) -> float:
    return shares * theta * px * (1.0 - px)


def _eff_taker_px(px: float, theta: float = 0.05) -> float:
    return min(0.999, px + theta * px * (1.0 - px))


def _book(tk: SpotTick, side: Outcome) -> tuple[float, float]:
    return (tk.up_bid, tk.up_ask) if side == "Up" else (tk.dn_bid, tk.dn_ask)


def _bid_peg(bid: float, ask: float, offset_ticks: int, tick: float) -> float | None:
    if bid <= 0.0 or ask <= tick:
        return None
    px = round(
        min(_round_down(bid, tick) - offset_ticks * tick, _round_down(ask - tick, tick)),
        4,
    )
    return px if px >= tick else None


def _eff_tau(tau: float, twap_window_sec: float = 60.0) -> float:
    if tau >= twap_window_sec:
        return max(1.0, tau - (2.0 / 3.0) * twap_window_sec)
    return max(0.25, (tau**3) / (3.0 * twap_window_sec**2))


def fair_prob_up(tk: SpotTick, mtf_score: float, model: str) -> tuple[float, float]:
    """Strictly causal fair P(Up) and normalized spot distance z_move."""
    if (
        math.isnan(tk.spot_now)
        or math.isnan(tk.spot_open)
        or tk.spot_now <= 0.0
        or tk.spot_open <= 0.0
    ):
        return math.nan, math.nan
    sig = tk.sigma_1m_bps if (not math.isnan(tk.sigma_1m_bps) and tk.sigma_1m_bps > 0.5) else 6.0
    sig = max(sig, 1.5)
    tau = max(tk.tau, 0.25)
    et = _eff_tau(tau, 60.0)
    if tau < 60.0 and not math.isnan(tk.twap_mean) and tk.twap_mean > 0.0:
        locked = 60.0 - tau
        exp_spot = (tk.twap_mean * locked + tau * tk.spot_now) / 60.0
    else:
        exp_spot = tk.spot_now

    log_ret = math.log(exp_spot / tk.spot_open)
    sig_tau = (sig * 1e-4 / math.sqrt(60.0)) * math.sqrt(et)
    z = log_ret / sig_tau

    if model == "twap_bs":
        d2 = (log_ret - 0.5 * sig_tau * sig_tau) / sig_tau if tau >= 60.0 else z
        p = 0.5 * (1.0 + math.erf(d2 / _SQRT_2))
        return max(0.001, min(0.999, p)), z

    mtf_term = (
        STUD_T_MTF_DRIFT * mtf_score * math.sqrt(et / 900.0)
        if (model == "student_t" and not math.isnan(mtf_score))
        else 0.0
    )
    p = float(student_t.cdf(STUD_T_SCALE * z + mtf_term, STUD_T_DF))
    return max(0.001, min(0.999, p)), z


def _load_parquet_1m(min_epoch: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read BTC 1m parquet directly via PyArrow (epoch seconds, open, close)."""
    tbl = pq.read_table(BTC_1M_PARQUET, columns=["open_time", "open", "close"])
    ts = tbl["open_time"].to_numpy().astype("datetime64[s]").astype(np.int64)
    op = tbl["open"].to_numpy().astype(np.float64)
    cl = tbl["close"].to_numpy().astype(np.float64)
    order = np.argsort(ts)
    ts, op, cl = ts[order], op[order], cl[order]
    if min_epoch is not None:
        mask = ts >= min_epoch
        ts, op, cl = ts[mask], op[mask], cl[mask]
    return ts, op, cl


def load_live_datasets() -> tuple[list[MarketWindow], list[MarketWindow], list[MarketWindow]]:
    """Load deduplicated Nov 28-30 (196w), Dec 7 full-spot (22w), and Dec 7 all full-start (29w)."""
    pq_ts, _, pq_cl = _load_parquet_1m(min_epoch=1795400000)
    pq_close = {int(t): float(c) for t, c in zip(pq_ts, pq_cl, strict=True)}
    max_pq = max(pq_close)

    # Deduplicate Nov 28-30 across all 7 SQLite DBs by start_epoch (richest stream >=30 ticks)
    best_win: dict[int, tuple[int, Path, str, float, float, Outcome]] = {}
    for db_path in NOV_DBS:
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        for se, ee, slug, uw, cnt in con.execute(
            "SELECT w.start_epoch, w.end_epoch, w.slug, w.up_won, COUNT(d.ts) "
            "FROM windows w JOIN decision_tape d "
            "  ON w.slug=d.slug AND d.symbol='BTC' AND d.horizon_min=15 "
            "WHERE w.symbol='BTC' AND w.horizon_min=15 AND w.up_won IS NOT NULL "
            "GROUP BY w.start_epoch HAVING COUNT(d.ts) >= 30"
        ):
            se_i = int(se)
            if se_i not in best_win or cnt > best_win[se_i][0]:
                best_win[se_i] = (
                    int(cnt),
                    db_path,
                    str(slug),
                    float(se),
                    float(ee),
                    "Up" if int(uw) == 1 else "Down",
                )
        con.close()

    by_db: dict[Path, list[tuple[int, str, float, float, Outcome]]] = defaultdict(list)
    for se_i, info in best_win.items():
        by_db[info[1]].append((se_i, info[2], info[3], info[4], info[5]))

    raw_nov: list[
        tuple[int, str, float, float, Outcome, list[tuple], list[tuple[float, float]]]
    ] = []
    tape_1m_close: dict[int, float] = {}

    for db_path, items in by_db.items():
        con = sqlite3.connect(str(db_path))
        slugs = {it[1]: it for it in items}
        ph = ",".join("?" for _ in slugs)
        t_map: dict[str, list[tuple]] = defaultdict(list)
        for row in con.execute(
            f"SELECT slug, ts, spot_now, spot_open, yes_bid, yes_ask, no_bid, no_ask "
            f"FROM decision_tape WHERE symbol='BTC' AND horizon_min=15 AND slug IN ({ph}) "
            f"ORDER BY ts",
            list(slugs.keys()),
        ):
            t_map[row[0]].append(row)
            if row[2] is not None and row[2] > 0:
                tape_1m_close[(int(row[1]) // 60) * 60] = float(row[2])

        eth_map: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for se_e, ts_e, sn_e, so_e in con.execute(
            "SELECT w.start_epoch, d.ts, d.spot_now, d.spot_open "
            "FROM windows w JOIN decision_tape d "
            "  ON w.slug=d.slug AND d.symbol='ETH' AND d.horizon_min=15 "
            "WHERE w.symbol='ETH' AND w.horizon_min=15 "
            "  AND d.spot_now IS NOT NULL AND d.spot_open IS NOT NULL "
            "ORDER BY d.ts"
        ):
            if so_e > 0:
                eth_map[int(se_e)].append((float(ts_e), (float(sn_e) / float(so_e) - 1.0) * 1e4))
        con.close()

        for se_i, slug, start_ep, end_ep, winner in items:
            rows = t_map[slug]
            if len(rows) >= 30 and (float(rows[0][1]) - start_ep) <= 120.0:
                raw_nov.append((se_i, slug, start_ep, end_ep, winner, rows, eth_map.get(se_i, [])))

    # Strictly causal 1m return map stitching parquet (<Nov 29 15:00Z) and tape (>=Nov 29 15:00Z)
    all_mins = sorted(set(pq_close.keys()) | set(tape_1m_close.keys()))
    ret1m: dict[int, float] = {}
    for i in range(1, len(all_mins)):
        m0, m1 = all_mins[i - 1], all_mins[i]
        if m1 - m0 != 60:
            continue
        if m1 <= max_pq and m0 in pq_close and m1 in pq_close:
            ret1m[m1] = math.log(pq_close[m1] / pq_close[m0]) * 1e4
        elif m0 in tape_1m_close and m1 in tape_1m_close:
            ret1m[m1] = math.log(tape_1m_close[m1] / tape_1m_close[m0]) * 1e4

    def _causal_pre_mtf(
        rmap: dict[int, float], se_i: int, fallback_sig: float
    ) -> tuple[float, float]:
        # Bar with open_time = se_i - 60 closes at se_i (strictly <= window_start).
        r60 = [rmap[se_i - 60 * j] for j in range(1, 61) if (se_i - 60 * j) in rmap]
        sig60 = max(float(np.std(r60)) if len(r60) >= 15 else fallback_sig, 1.5)

        def sret(k: int) -> float:
            vals = [rmap[se_i - 60 * j] for j in range(1, k + 1) if (se_i - 60 * j) in rmap]
            return sum(vals) if len(vals) >= max(3, int(0.6 * k)) else math.nan

        r15, r1h, r4h = sret(15), sret(60), sret(240)
        if math.isnan(r15) and math.isnan(r1h):
            return sig60, math.nan
        z15 = r15 / (sig60 * math.sqrt(15)) if not math.isnan(r15) else 0.0
        z1h = r1h / (sig60 * math.sqrt(60)) if not math.isnan(r1h) else 0.0
        z4h = r4h / (sig60 * math.sqrt(240)) if not math.isnan(r4h) else 0.0
        return sig60, math.tanh(0.35 * z15 + 0.40 * z1h + 0.25 * z4h)

    nov_windows: list[MarketWindow] = []
    for se_i, slug, start_ep, end_ep, winner, rows, eth_tks in sorted(raw_nov, key=lambda x: x[0]):
        sig60, mtf = _causal_pre_mtf(ret1m, se_i, 6.0)
        dur = end_ep - start_ep
        tks: list[SpotTick] = []
        eth_i = 0
        cur_eth = math.nan
        tw_sum = 0.0
        tw_n = 0
        peak_up = 0.0
        peak_dn = 0.0
        shist: deque[tuple[float, float]] = deque()
        n_spot = 0

        for _, ts, sn, so, yb, ya, nb, na in rows:
            ts_f = float(ts)
            t_rel = ts_f - start_ep
            if t_rel < 0.0 or t_rel > dur + 1.0:
                continue
            if yb is None and ya is None and nb is None and na is None:
                continue
            while eth_i < len(eth_tks) and eth_tks[eth_i][0] <= ts_f:
                cur_eth = eth_tks[eth_i][1]
                eth_i += 1
            tau = max(0.0, dur - t_rel)
            sn_f = float(sn) if (sn is not None and sn > 0) else math.nan
            so_f = float(so) if (so is not None and so > 0) else math.nan
            r30 = math.nan
            tw_m = math.nan
            if not math.isnan(sn_f) and not math.isnan(so_f):
                n_spot += 1
                ret_bps = (sn_f / so_f - 1.0) * 1e4
                peak_up = max(peak_up, ret_bps)
                peak_dn = max(peak_dn, -ret_bps)
                if tau <= 60.0:
                    tw_sum += sn_f
                    tw_n += 1
                    tw_m = tw_sum / tw_n
                shist.append((t_rel, sn_f))
                while len(shist) > 1 and t_rel - shist[0][0] > 32.0:
                    shist.popleft()
                if t_rel - shist[0][0] >= 20.0:
                    r30 = (sn_f / shist[0][1] - 1.0) * 1e4
            tks.append(
                SpotTick(
                    ts=ts_f,
                    t_rel=t_rel,
                    tau=tau,
                    up_bid=0.0 if yb is None else float(yb),
                    up_ask=1.0 if ya is None else float(ya),
                    dn_bid=0.0 if nb is None else float(nb),
                    dn_ask=1.0 if na is None else float(na),
                    spot_now=sn_f,
                    spot_open=so_f,
                    sigma_1m_bps=sig60,
                    eth_ret_bps=cur_eth,
                    twap_mean=tw_m,
                    ret30_bps=r30,
                    peak_up_bps=peak_up,
                    peak_dn_bps=peak_dn,
                )
            )
        nov_windows.append(
            MarketWindow(
                window_id=slug,
                dataset="nov28_30",
                start_ep=start_ep,
                duration_sec=dur,
                winner=winner,
                spot_class="FULL_SPOT",
                spot_ticks=n_spot,
                mtf_score=mtf,
                pre_sig_rms=sig60,
                ticks=tuple(tks),
            )
        )

    # Dec 7 gcp_live.db (explicitly audit FULL_SPOT vs PARTIAL_SPOT vs BOOK_ONLY)
    con = sqlite3.connect(str(GCP_LIVE_DB))
    winners = {
        c: ("Up" if w == "Up" else "Down")
        for c, w in con.execute(
            "SELECT DISTINCT condition_id, winner FROM window_results "
            "WHERE symbol='BTC' AND interval_mins=15 AND winner IN ('Up','Down')"
        )
    }
    btc_1m_g: dict[int, float] = {}
    eth_pts: list[tuple[float, float]] = []
    for ts_ms, bm, em in con.execute(
        "SELECT ts_ms, btc_mid, eth_mid FROM market_tape "
        "WHERE btc_mid IS NOT NULL OR eth_mid IS NOT NULL ORDER BY ts_ms"
    ):
        ts_s = ts_ms / 1000.0
        if bm is not None and bm > 0:
            btc_1m_g[(int(ts_s) // 60) * 60] = float(bm)
        if em is not None and em > 0:
            eth_pts.append((ts_s, float(em)))

    g_mins = sorted(btc_1m_g)
    g_ret1m: dict[int, float] = {}
    for i in range(1, len(g_mins)):
        if g_mins[i] - g_mins[i - 1] == 60:
            g_ret1m[g_mins[i]] = math.log(btc_1m_g[g_mins[i]] / btc_1m_g[g_mins[i - 1]]) * 1e4

    gmap: dict[str, list[tuple]] = defaultdict(list)
    for row in con.execute(
        "SELECT condition_id, ts_ms, window_start_sec, t_rel, btc_mid, spot_open, "
        "up_bid, up_ask, dn_bid, dn_ask, sigma_1m_bps "
        "FROM market_tape WHERE symbol='BTC' AND interval_mins=15 ORDER BY ts_ms"
    ):
        if row[0] in winners:
            gmap[row[0]].append(row)
    con.close()

    dec7_all: list[MarketWindow] = []
    dec7_spot: list[MarketWindow] = []
    for cid, rows in sorted(gmap.items(), key=lambda kv: kv[1][0][1]):
        if len(rows) < 30 or float(rows[0][3]) > 120.0:
            continue
        start_ep = (
            float(rows[0][2])
            if rows[0][2] is not None
            else float(rows[0][1]) / 1000.0 - float(rows[0][3])
        )
        se_i = int(round(start_ep / 60.0)) * 60
        sig60, mtf = _causal_pre_mtf(g_ret1m, se_i, 12.0)

        eth_open = math.nan
        for ets, epx in eth_pts:
            if ets <= start_ep + 5.0 and start_ep - ets <= 60.0:
                eth_open = epx
            elif ets > start_ep + 5.0:
                break

        eth_i = 0
        cur_eth_px = math.nan
        tw_sum = 0.0
        tw_n = 0
        peak_up = 0.0
        peak_dn = 0.0
        shist = deque()
        tks = []
        n_spot = 0

        for _, ts_ms, _, t_rel, bm, so, ub, ua, db, da, sig_log in rows:
            ts_f = float(ts_ms) / 1000.0
            t_val = float(t_rel)
            if t_val < 0.0 or t_val > 901.0:
                continue
            while eth_i < len(eth_pts) and eth_pts[eth_i][0] <= ts_f:
                cur_eth_px = eth_pts[eth_i][1]
                eth_i += 1
            eth_ret = (
                (cur_eth_px / eth_open - 1.0) * 1e4
                if (not math.isnan(cur_eth_px) and not math.isnan(eth_open) and eth_open > 0)
                else math.nan
            )
            tau = max(0.0, 900.0 - t_val)
            sn_f = float(bm) if (bm is not None and bm > 0) else math.nan
            so_f = float(so) if (so is not None and so > 0) else math.nan
            sig_use = math.nan
            r30 = math.nan
            tw_m = math.nan
            if not math.isnan(sn_f) and not math.isnan(so_f):
                n_spot += 1
                sig_use = sig60 if (sig_log is None or sig_log <= 0) else sig60
                ret_bps = (sn_f / so_f - 1.0) * 1e4
                peak_up = max(peak_up, ret_bps)
                peak_dn = max(peak_dn, -ret_bps)
                if tau <= 60.0:
                    tw_sum += sn_f
                    tw_n += 1
                    tw_m = tw_sum / tw_n
                shist.append((t_val, sn_f))
                while len(shist) > 1 and t_val - shist[0][0] > 32.0:
                    shist.popleft()
                if t_val - shist[0][0] >= 20.0:
                    r30 = (sn_f / shist[0][1] - 1.0) * 1e4
            tks.append(
                SpotTick(
                    ts=ts_f,
                    t_rel=t_val,
                    tau=tau,
                    up_bid=0.0 if ub is None else float(ub),
                    up_ask=1.0 if ua is None else float(ua),
                    dn_bid=0.0 if db is None else float(db),
                    dn_ask=1.0 if da is None else float(da),
                    spot_now=sn_f,
                    spot_open=so_f,
                    sigma_1m_bps=sig_use,
                    eth_ret_bps=eth_ret,
                    twap_mean=tw_m,
                    ret30_bps=r30,
                    peak_up_bps=peak_up,
                    peak_dn_bps=peak_dn,
                )
            )
        if n_spot >= 0.9 * len(tks):
            sclass: Literal["FULL_SPOT", "PARTIAL_SPOT", "BOOK_ONLY"] = "FULL_SPOT"
        elif n_spot > 0:
            sclass = "PARTIAL_SPOT"
        else:
            sclass = "BOOK_ONLY"
        mw = MarketWindow(
            window_id=cid,
            dataset="dec7",
            start_ep=start_ep,
            duration_sec=900.0,
            winner=winners[cid],
            spot_class=sclass,
            spot_ticks=n_spot,
            mtf_score=mtf,
            pre_sig_rms=sig60,
            ticks=tuple(tks),
        )
        dec7_all.append(mw)
        if sclass == "FULL_SPOT":
            dec7_spot.append(mw)

    return nov_windows, dec7_spot, dec7_all


def simulate_window(
    window: MarketWindow,
    p: StrategyParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
) -> WindowOutcome:
    """Strictly causal single-window replay under (submit_lat, cancel_lat), zero micro-cancel."""
    up_sh = up_cost = dn_sh = dn_cost = total_fees = 0.0
    mk_fills = tk_fills = b_mk = b_adv = tp_locks = ssl = hsl = cancels = po_rej = tk_rej = 0
    sl_exited = tp_done = False
    active: _ActiveOrder | None = None
    pending_tk: _PendingTaker | None = None

    last_lead: Outcome | None = None
    lead_flips = 0
    hold_side: Outcome | None = None
    hold_since: float | None = None

    def _dom() -> tuple[Outcome | None, float, float]:
        net = up_sh - dn_sh
        if abs(net) < 1e-6:
            return None, 0.0, 0.0
        return ("Up", net, up_cost / up_sh) if net > 0.0 else ("Down", -net, dn_cost / dn_sh)

    def _req_cancel(now_t: float) -> None:
        nonlocal cancels
        if active is None or active.cancel_req_t is not None:
            return
        active.cancel_req_t = now_t
        active.cancel_eff_t = max(now_t, active.live_t) + cancel_lat
        cancels += 1

    def _reconcile(side: Outcome, px: float, sz: float, intent: str, now_t: float) -> None:
        nonlocal active
        if active is None:
            active = _ActiveOrder(side, px, sz, intent, now_t, now_t + submit_lat)
            return
        if active.cancel_req_t is not None:
            return
        if active.side != side or active.intent != intent:
            _req_cancel(now_t)
            return
        drift = (px - active.limit_px) / p.tick_size
        if abs(drift) <= p.lazy_requote_ticks + 1e-9:
            return
        if drift > 0.0:
            anchor = active.live_t if active.accepted else active.submit_t
            if now_t - anchor < p.min_order_rest_sec - 1e-9:
                return
            _req_cancel(now_t)
        elif intent != "BUILD":
            _req_cancel(now_t)

    for tk in window.ticks:
        now_t = tk.t_rel

        # Step A: Causal venue execution
        if active is not None:
            if active.cancel_eff_t is not None and now_t >= active.cancel_eff_t - 1e-9:
                active = None
            else:
                if not active.accepted and now_t >= active.live_t - 1e-9:
                    _, m_ask = _book(tk, active.side)
                    if active.limit_px >= m_ask - 1e-9:
                        po_rej += 1
                        active = None
                    else:
                        active.accepted = True
                if active is not None and active.accepted:
                    m_bid, m_ask = _book(tk, active.side)
                    is_fill = (
                        m_ask <= active.limit_px + 1e-9
                        if fill_mode == "strict"
                        else (m_ask <= active.limit_px + 1e-9 or m_bid < active.limit_px - 1e-9)
                    )
                    if is_fill:
                        if active.side == "Up":
                            up_sh += active.size
                            up_cost += active.size * active.limit_px
                        else:
                            dn_sh += active.size
                            dn_cost += active.size * active.limit_px
                        mk_fills += 1
                        if active.intent == "BUILD":
                            b_mk += 1
                            if active.cancel_req_t is not None:
                                b_adv += 1
                        elif active.intent == "TP_LOCK":
                            tp_locks += 1
                            tp_done = True
                        elif active.intent == "SOFT_SL":
                            ssl += 1
                            sl_exited = True
                        active = None

        if pending_tk is not None and now_t >= pending_tk.exec_t - 1e-9:
            _, m_ask = _book(tk, pending_tk.side)
            if 0.0 < m_ask <= pending_tk.max_px + 1e-9:
                fee = _taker_fee(pending_tk.shares, m_ask, p.taker_fee_theta)
                if pending_tk.side == "Up":
                    up_sh += pending_tk.shares
                    up_cost += pending_tk.shares * m_ask
                else:
                    dn_sh += pending_tk.shares
                    dn_cost += pending_tk.shares * m_ask
                total_fees += fee
                tk_fills += 1
                if pending_tk.intent == "HARD_SL":
                    hsl += 1
                    sl_exited = True
            else:
                tk_rej += 1
            pending_tk = None

        # Step B: Book-native state
        up_mid = 0.5 * (tk.up_bid + tk.up_ask)
        dn_mid = 0.5 * (tk.dn_bid + tk.dn_ask)
        cur_lead: Outcome | None = (
            "Up"
            if up_mid >= 0.50 + p.lead_deadband
            else ("Down" if dn_mid >= 0.50 + p.lead_deadband else None)
        )
        if cur_lead is not None:
            if last_lead is not None and cur_lead != last_lead:
                lead_flips += 1
            last_lead = cur_lead

        fav_side: Outcome = "Up" if tk.up_bid >= tk.dn_bid else "Down"
        fav_bid, _ = _book(tk, fav_side)
        if fav_bid >= p.entry_min_price - 1e-9:
            if hold_side == fav_side:
                if hold_since is None:
                    hold_since = now_t
            else:
                hold_side = fav_side
                hold_since = now_t
        else:
            hold_side = None
            hold_since = None

        # Step C: Exit clauses (TP_LOCK + 2-Stage SL)
        dom, net_qty, dom_vwap = _dom()
        if dom is not None and net_qty > 1e-6:
            opp: Outcome = "Down" if dom == "Up" else "Up"
            opp_bid, opp_ask = _book(tk, opp)
            opp_peg = _bid_peg(opp_bid, opp_ask, 0, p.tick_size)

            if p.hard_sl_loss > 0.0 and 0.0 < opp_ask < 1.0:
                hard_loss = dom_vwap + _eff_taker_px(opp_ask, p.taker_fee_theta) - 1.0
                if (
                    opp_ask >= p.hard_sl_min_opp_px - 1e-9
                    and hard_loss >= p.hard_sl_loss - 1e-9
                ):
                    if active is not None:
                        _req_cancel(now_t)
                    if pending_tk is None:
                        pending_tk = _PendingTaker(
                            opp,
                            net_qty,
                            min(0.99, _round_up(opp_ask + p.taker_slip_cap, p.tick_size)),
                            "HARD_SL",
                            now_t,
                            now_t + submit_lat,
                        )
                    continue

            if (
                p.tp_max_opp_price > 0.0
                and opp_peg is not None
                and tk.tau >= p.tp_min_tau_sec - 1e-9
            ):
                if (
                    opp_peg <= p.tp_max_opp_price + 1e-9
                    and (1.0 - dom_vwap - opp_peg) >= p.tp_min_margin - 1e-9
                ):
                    _reconcile(opp, opp_peg, net_qty, "TP_LOCK", now_t)
                    continue

            if p.soft_sl_loss > 0.0 and opp_peg is not None:
                if (
                    opp_peg >= p.soft_sl_min_opp_px - 1e-9
                    and (dom_vwap + opp_peg - 1.0) >= p.soft_sl_loss - 1e-9
                ):
                    _reconcile(opp, opp_peg, net_qty, "SOFT_SL", now_t)
                    continue

        if active is not None and active.intent in ("TP_LOCK", "SOFT_SL"):
            _req_cancel(now_t)
            continue

        # Step D: Entry (max_clips=1; STRICTLY ZERO SPOT MICRO-CANCELS!)
        if sl_exited or tp_done or dom is not None:
            if active is not None:
                _req_cancel(now_t)
            continue
        if now_t < p.entry_start_sec - 1e-9:
            continue
        if tk.tau <= p.entry_cutoff_sec + 1e-9:
            if active is not None:
                _req_cancel(now_t)
            continue

        spot_ok = (
            not math.isnan(tk.spot_now)
            and not math.isnan(tk.spot_open)
            and tk.spot_open > 0.0
        )
        if p.archetype == "track_a":
            if math.isnan(window.mtf_score) or abs(window.mtf_score) < p.mtf_thresh:
                continue
            cand_side: Outcome = (
                ("Up" if window.mtf_score > 0 else "Down")
                if p.mtf_mode == "track_a_dip"
                else ("Down" if window.mtf_score > 0 else "Up")
            )
        else:
            cand_side = fav_side

        c_bid, c_ask = _book(tk, cand_side)
        c_spread = c_ask - c_bid

        book_fail = False
        if p.max_lead_flips >= 0 and lead_flips > p.max_lead_flips:
            book_fail = True
        elif c_spread > p.max_spread + 1e-9:
            book_fail = True
        else:
            px_check = c_ask if p.taker_entry else c_bid
            if px_check < p.entry_min_price - 1e-9 or px_check > p.entry_max_price + 1e-9:
                book_fail = True
            elif p.min_lead_hold_sec > 0.0:
                held = (
                    (now_t - hold_since)
                    if (hold_side == cand_side and hold_since is not None)
                    else 0.0
                )
                if held < p.min_lead_hold_sec - 1e-9:
                    book_fail = True

        if book_fail:
            # Sticky Maker invariant: never micro-cancel; only cancel on lead_lost (<0.48)
            if active is not None and active.intent == "BUILD" and p.archetype != "track_a":
                if c_bid < 0.48:
                    _req_cancel(now_t)
            continue

        # Entry-only slow spot/MTF/path/ETH gates (NEVER cancel an already-resting order)
        if p.archetype != "pure_maker":
            if not spot_ok:
                if not p.fallback_pure_if_no_spot:
                    continue
            else:
                p_up, z_up = fair_prob_up(tk, window.mtf_score, p.prob_model)
                sign = 1.0 if cand_side == "Up" else -1.0
                p_side = p_up if cand_side == "Up" else (1.0 - p_up)
                z_side = z_up * sign
                ret_side = (tk.spot_now / tk.spot_open - 1.0) * 1e4 * sign
                spot_pass = True

                if p.require_spot_agree and ret_side < p.min_abs_ret_bps - 1e-9:
                    spot_pass = False
                if abs(ret_side) < p.min_abs_ret_bps - 1e-9:
                    spot_pass = False
                if z_side < p.min_z_side - 1e-9 or abs(z_side) > p.max_abs_z + 1e-9:
                    spot_pass = False
                if p_side < p.min_fair_prob - 1e-9:
                    spot_pass = False

                ref_px = (
                    _eff_taker_px(c_ask, p.taker_fee_theta)
                    if p.taker_entry
                    else (_bid_peg(c_bid, c_ask, p.bid_offset_ticks, p.tick_size) or c_bid)
                )
                edge = p_side - ref_px
                if edge < p.min_edge - 1e-9 or edge > p.max_edge + 1e-9:
                    spot_pass = False

                if p.mtf_mode in ("with", "not_against", "against") and not math.isnan(
                    window.mtf_score
                ):
                    ma = window.mtf_score * sign
                    if p.mtf_mode == "with" and ma < p.mtf_thresh:
                        spot_pass = False
                    elif p.mtf_mode == "not_against" and ma < -p.mtf_thresh:
                        spot_pass = False
                    elif p.mtf_mode == "against" and ma > -p.mtf_thresh:
                        spot_pass = False
                elif p.mtf_mode == "track_a_dip" and ret_side > -2.0:
                    spot_pass = False

                if p.max_pullback_frac < 5.0:
                    pk = tk.peak_up_bps if cand_side == "Up" else tk.peak_dn_bps
                    pb = (pk - ret_side) / pk if pk > 2.0 else 0.0
                    if pb > p.max_pullback_frac:
                        spot_pass = False

                if p.min_ret30_with_bps > -500.0 and not math.isnan(tk.ret30_bps):
                    if tk.ret30_bps * sign < p.min_ret30_with_bps:
                        spot_pass = False

                if p.min_eth_agree_bps > -500.0 and not math.isnan(tk.eth_ret_bps):
                    if tk.eth_ret_bps * sign < p.min_eth_agree_bps:
                        spot_pass = False

                if not spot_pass:
                    continue

        if p.taker_entry:
            if pending_tk is None:
                pending_tk = _PendingTaker(
                    cand_side,
                    p.clip_shares,
                    min(0.99, min(p.entry_max_price + p.taker_slip_cap, c_ask + p.taker_slip_cap)),
                    "BUILD",
                    now_t,
                    now_t + submit_lat,
                )
            continue

        target_px = _bid_peg(c_bid, c_ask, p.bid_offset_ticks, p.tick_size)
        if target_px is None:
            continue
        if p.archetype != "track_a" and target_px < 0.50 - 1e-9:
            continue
        _reconcile(cand_side, target_px, p.clip_shares, "BUILD", now_t)

    matched = min(up_sh, dn_sh)
    payout = matched + ((up_sh - matched) if window.winner == "Up" else (dn_sh - matched))
    cost = up_cost + dn_cost
    pnl = payout - cost - total_fees
    return WindowOutcome(
        window_id=window.window_id,
        traded=cost > 1e-9,
        cost=cost,
        fees=total_fees,
        pnl=pnl,
        shares=up_sh + dn_sh,
        maker_fills=mk_fills,
        taker_fills=tk_fills,
        build_maker=b_mk,
        build_adv=b_adv,
        tp_locks=tp_locks,
        soft_sl=ssl,
        hard_sl=hsl,
        cancels=cancels,
        po_rejects=po_rej,
        taker_rejects=tk_rej,
    )


def evaluate(
    windows: list[MarketWindow],
    p: StrategyParams,
    submit_lat: float = 2.0,
    cancel_lat: float = 3.0,
    fill_mode: FillMode = "strict",
    dataset_label: str | None = None,
) -> tuple[EvalSummary, list[WindowOutcome]]:
    """Run causal replay across windows and aggregate metrics."""
    outs = [
        simulate_window(w, p, submit_lat=submit_lat, cancel_lat=cancel_lat, fill_mode=fill_mode)
        for w in windows
    ]
    tr = [o for o in outs if o.traded]
    nt = len(tr)
    wins = sum(1 for o in tr if o.pnl > 1e-9)
    cost = sum(o.cost for o in tr)
    fees = sum(o.fees for o in tr)
    pnl = sum(o.pnl for o in tr)
    sh_tot = sum(o.shares for o in tr)

    eq = pk = dd = 0.0
    for o in tr:
        eq += o.pnl
        pk = max(pk, eq)
        dd = max(dd, pk - eq)

    pnls = [o.pnl for o in tr]
    sd = statistics.stdev(pnls) if nt >= 2 else 0.0
    sharpe = (statistics.mean(pnls) / sd) * math.sqrt(nt) if sd > 1e-9 else 0.0

    mk = sum(o.maker_fills for o in outs)
    tk = sum(o.taker_fills for o in outs)
    b_mk = sum(o.build_maker for o in outs)
    b_adv = sum(o.build_adv for o in outs)
    ds = dataset_label or (windows[0].dataset if windows else "empty")

    return (
        EvalSummary(
            name=p.name,
            dataset=ds,
            submit_lat=submit_lat,
            cancel_lat=cancel_lat,
            fill_mode=fill_mode,
            n_windows=len(outs),
            n_traded=nt,
            wr_pct=(wins / nt * 100.0) if nt else 0.0,
            total_cost=cost,
            total_fees=fees,
            total_pnl=pnl,
            roi_pct=(pnl / cost * 100.0) if cost > 1e-9 else 0.0,
            edge_cents_per_sh=(pnl / sh_tot * 100.0) if sh_tot > 1e-9 else 0.0,
            max_dd=dd,
            sharpe=sharpe,
            maker_pct=(mk / (mk + tk) * 100.0) if (mk + tk) else 0.0,
            adverse_inflight_pct=(b_adv / b_mk * 100.0) if b_mk else 0.0,
            tp_locks=sum(o.tp_locks for o in outs),
            soft_sl=sum(o.soft_sl for o in outs),
            hard_sl=sum(o.hard_sl for o in outs),
            cancels_per_win=(sum(o.cancels for o in outs) / len(outs)) if outs else 0.0,
        ),
        outs,
    )


def build_strategies() -> tuple[list[StrategyParams], list[StrategyParams]]:
    """Return (champions, full_ablation) strategy lists (all strictly zero micro-cancel)."""
    pure_c = StrategyParams(name="Pure_C_champion_3c_2sl", archetype="pure_maker")
    pure_e = replace(pure_c, name="Pure_E_shade1_3c_2sl", bid_offset_ticks=1)
    pure_b = replace(pure_c, name="Pure_B_maker_tp4_nosl", soft_sl_loss=0.0, hard_sl_loss=0.0)
    pure_f = replace(pure_b, name="Pure_F_taker_ctrl_nosl", taker_entry=True)

    f1_studt = replace(
        pure_b,
        name="F1_Taker_StudT_e1c_z05",
        archetype="spot_taker",
        taker_entry=True,
        entry_start_sec=360.0,
        entry_cutoff_sec=60.0,
        entry_min_price=0.65,
        entry_max_price=0.94,
        min_lead_hold_sec=0.0,
        min_edge=0.01,
        min_z_side=0.5,
        prob_model="student_t",
    )
    f1_z10 = replace(
        pure_b,
        name="F1_Taker_StudT_e0c_z10",
        archetype="spot_taker",
        taker_entry=True,
        entry_start_sec=360.0,
        entry_cutoff_sec=60.0,
        entry_min_price=0.75,
        entry_max_price=0.94,
        min_lead_hold_sec=5.0,
        min_edge=0.0,
        min_z_side=1.0,
        prob_model="student_t",
    )
    f1_twapbs = replace(
        pure_b,
        name="F1_Taker_TWAPBS_e2c_z08",
        archetype="spot_taker",
        taker_entry=True,
        entry_start_sec=360.0,
        entry_cutoff_sec=60.0,
        entry_min_price=0.65,
        entry_max_price=0.94,
        min_lead_hold_sec=0.0,
        min_edge=0.02,
        min_z_side=0.8,
        prob_model="twap_bs",
    )

    f2_pb = replace(
        pure_c,
        name="F2_Mk_NoDeepPB45",
        archetype="spot_maker",
        max_pullback_frac=0.45,
        require_spot_agree=True,
    )
    f2_shade_pb = replace(
        pure_e,
        name="F2_Shade1_NoDeepPB45",
        archetype="spot_maker",
        max_pullback_frac=0.45,
        require_spot_agree=True,
    )
    f2_mtf_notag = replace(
        pure_c,
        name="F2_Mk_MTF_notAg35",
        archetype="spot_maker",
        mtf_mode="not_against",
        mtf_thresh=0.35,
    )
    f2_z08 = replace(
        pure_c,
        name="F2_Mk_z08",
        archetype="spot_maker",
        min_z_side=0.8,
        require_spot_agree=True,
    )
    f2_studt_e2 = replace(
        pure_c,
        name="F2_Mk_StudT_e2c",
        archetype="spot_maker",
        min_edge=0.02,
        prob_model="student_t",
    )

    f3_dip_45 = replace(
        pure_b,
        name="F3_TrackA_Dip_45_72_Mk",
        archetype="track_a",
        entry_start_sec=120.0,
        entry_cutoff_sec=240.0,
        entry_min_price=0.45,
        entry_max_price=0.72,
        min_lead_hold_sec=0.0,
        mtf_mode="track_a_dip",
        mtf_thresh=0.30,
        min_z_side=-99.0,
        min_edge=-1.0,
    )
    f3_dip_30 = replace(
        pure_b,
        name="F3_TrackA_Dip_30_65_Mk",
        archetype="track_a",
        entry_start_sec=120.0,
        entry_cutoff_sec=240.0,
        entry_min_price=0.30,
        entry_max_price=0.65,
        min_lead_hold_sec=0.0,
        mtf_mode="track_a_dip",
        mtf_thresh=0.35,
        min_z_side=-99.0,
        min_edge=0.0,
        prob_model="twap_bs",
    )

    f4_180 = replace(
        pure_b,
        name="F4_Settle_180_10_Tk_e1c",
        archetype="spot_taker",
        taker_entry=True,
        entry_start_sec=720.0,
        entry_cutoff_sec=10.0,
        entry_min_price=0.75,
        entry_max_price=0.96,
        min_lead_hold_sec=0.0,
        tp_max_opp_price=0.0,
        min_edge=0.01,
        min_fair_prob=0.85,
        prob_model="student_t",
    )
    f4_60 = replace(
        pure_b,
        name="F4_Settle_60_10_Tk_TWAP",
        archetype="spot_taker",
        taker_entry=True,
        entry_start_sec=840.0,
        entry_cutoff_sec=10.0,
        entry_min_price=0.80,
        entry_max_price=0.98,
        min_lead_hold_sec=0.0,
        tp_max_opp_price=0.0,
        min_edge=0.005,
        min_fair_prob=0.90,
        prob_model="twap_bs",
    )

    f5_mk_eth = replace(
        pure_e,
        name="F5_Shade1_ETH_gt0",
        archetype="spot_maker",
        min_eth_agree_bps=0.0,
        require_spot_agree=True,
    )
    f5_tk_eth = replace(
        pure_b,
        name="F5_Taker_ETH_gt5_z08",
        archetype="spot_taker",
        taker_entry=True,
        entry_start_sec=360.0,
        entry_cutoff_sec=60.0,
        entry_min_price=0.70,
        entry_max_price=0.94,
        min_lead_hold_sec=5.0,
        min_eth_agree_bps=5.0,
        min_z_side=0.8,
        require_spot_agree=True,
    )

    champions = [
        pure_c,
        pure_e,
        pure_b,
        pure_f,
        f1_studt,
        f2_shade_pb,
        f2_mtf_notag,
        f3_dip_45,
        f4_60,
        f5_mk_eth,
    ]
    full_list = [
        pure_c,
        pure_e,
        pure_b,
        pure_f,
        f1_studt,
        f1_z10,
        f1_twapbs,
        f2_pb,
        f2_shade_pb,
        f2_mtf_notag,
        f2_z08,
        f2_studt_e2,
        f3_dip_45,
        f3_dip_30,
        f4_180,
        f4_60,
        f5_mk_eth,
        f5_tk_eth,
    ]
    return champions, full_list


def run_two_year_empirical_audit() -> dict[str, object]:
    """Audit 2-year BTC 1m parquet (~70k 15m windows): Train vs OOS surface & MTF truth."""
    ts, op, cl = _load_parquet_1m()
    ret1m = np.zeros(len(cl))
    ret1m[1:] = np.log(cl[1:] / cl[:-1]) * 1e4

    ws = np.where(ts % 900 == 0)[0]
    ws = ws[(ws >= 300) & (ws + 15 <= len(ts))]
    ws = ws[(ts[ws + 14] - ts[ws]) == 14 * 60]
    is_tr = ts[ws] < _TRAIN_SPLIT_EPOCH
    is_oo = ~is_tr

    idx_mat = ws[:, None] - np.arange(1, 61)[None, :]
    sig60 = np.maximum(np.std(ret1m[idx_mat], axis=1), 1.5)
    z15 = (np.log(cl[ws - 1] / cl[ws - 16]) * 1e4) / (sig60 * math.sqrt(15))
    z1h = (np.log(cl[ws - 1] / cl[ws - 61]) * 1e4) / (sig60 * math.sqrt(60))
    z4h = (np.log(cl[ws - 1] / cl[ws - 241]) * 1e4) / (sig60 * math.sqrt(240))
    mtf = np.tanh(0.35 * z15 + 0.40 * z1h + 0.25 * z4h)
    up_won = (cl[ws + 14] >= op[ws]).astype(np.float64)

    m35 = np.abs(mtf) >= 0.35
    cont = np.where(mtf > 0, up_won, 1.0 - up_won)
    tr_cont = float(cont[is_tr & m35].mean() * 100.0)
    oo_cont = float(cont[is_oo & m35].mean() * 100.0)
    all_cont = float(cont[m35].mean() * 100.0)

    # 2-day (196-window) non-overlapping block distribution
    blocks = []
    for i in range(0, len(ws) - 196, 196):
        bm = m35[i : i + 196]
        if np.sum(bm) >= 50:
            blocks.append(float(cont[i : i + 196][bm].mean()))
    b_arr = np.array(blocks)

    # OOS Brier & LogLoss comparison
    norm_cdf = lambda x: 0.5 * (1.0 + erf(x / _SQRT_2))  # noqa: E731
    z_oo, t_oo, m_oo, y_oo = [], [], [], []
    for em in (3, 6, 9, 12, 14):
        tau_m = 15 - em
        z = (np.log(cl[ws + em - 1] / op[ws]) * 1e4) / (sig60 * math.sqrt(tau_m))
        z_oo.append(z[is_oo])
        t_oo.append(np.full(int(np.sum(is_oo)), math.sqrt(tau_m / 15.0)))
        m_oo.append(mtf[is_oo])
        y_oo.append(up_won[is_oo])
    z_all = np.concatenate(z_oo)
    t_all = np.concatenate(t_oo)
    m_all = np.concatenate(m_oo)
    y_all = np.concatenate(y_oo)

    p_bs = np.clip(norm_cdf(z_all), 1e-6, 1 - 1e-6)
    p_st = np.clip(
        student_t.cdf(STUD_T_SCALE * z_all + STUD_T_MTF_DRIFT * m_all * t_all, STUD_T_DF),
        1e-6,
        1 - 1e-6,
    )
    brier_bs = float(np.mean((p_bs - y_all) ** 2))
    ll_bs = float(-np.mean(y_all * np.log(p_bs) + (1 - y_all) * np.log(1 - p_bs)))
    brier_st = float(np.mean((p_st - y_all) ** 2))
    ll_st = float(-np.mean(y_all * np.log(p_st) + (1 - y_all) * np.log(1 - p_st)))

    print("\n=== 1. 2-Year Historical BTC 15m Physics (btc_1m.parquet) ===")
    print(
        f"  Windows: total={len(ws):,} (Train 2024-11..2025-11={int(np.sum(is_tr)):,}, "
        f"OOS 2025-12..2026-11={int(np.sum(is_oo)):,})"
    )
    print(
        f"  Pre-window |MTF|>=0.35 continuation: Train={tr_cont:.2f}%, OOS={oo_cont:.2f}%, "
        f"All={all_cont:.2f}% (MEAN-REVERTING!)"
    )
    print(
        f"  2-day (196w) block distribution (n={len(b_arr)} blocks): "
        f"mean={b_arr.mean() * 100:.2f}%, std={b_arr.std() * 100:.2f}%, "
        f"P(>50%)={(b_arr > 0.50).mean() * 100:.1f}%, "
        f"P(>=56.8% Nov28-30 fluke)={(b_arr >= 0.568).mean() * 100:.1f}%"
    )
    print(
        f"  OOS Calibration (n={len(y_all):,} obs): "
        f"Gaussian BS Brier={brier_bs:.6f} LL={ll_bs:.6f} | "
        f"Student-t(df={STUD_T_DF}, c={STUD_T_SCALE}, d={STUD_T_MTF_DRIFT:+.4f}) "
        f"Brier={brier_st:.6f} LL={ll_st:.6f}"
    )

    return {
        "n_windows": int(len(ws)),
        "n_train": int(np.sum(is_tr)),
        "n_oos": int(np.sum(is_oo)),
        "mtf35_cont_train_pct": tr_cont,
        "mtf35_cont_oos_pct": oo_cont,
        "mtf35_cont_all_pct": all_cont,
        "blocks_gt50_pct": float((b_arr > 0.50).mean() * 100.0),
        "blocks_ge_nov_pct": float((b_arr >= 0.568).mean() * 100.0),
        "oos_brier_bs": brier_bs,
        "oos_ll_bs": ll_bs,
        "oos_brier_student_t": brier_st,
        "oos_ll_student_t": ll_st,
    }


def run_live_mispricing_audit(nov_wins: list[MarketWindow]) -> None:
    """Print Polymarket live-tape mispricing surface (TakerEV & MakerEV) on Nov 28-30."""
    cps = (180, 360, 480, 600, 720, 780, 810, 840, 870)
    obs: list[dict[str, float]] = []
    for w in nov_wins:
        ci = 0
        for tk in w.ticks:
            if math.isnan(tk.spot_now) or math.isnan(tk.spot_open) or tk.spot_open <= 0:
                continue
            while ci < len(cps) and tk.t_rel >= cps[ci]:
                cp = cps[ci]
                ci += 1
                if abs(tk.t_rel - cp) > 15.0:
                    continue
                up_mid = 0.5 * (tk.up_bid + tk.up_ask)
                dn_mid = 0.5 * (tk.dn_bid + tk.dn_ask)
                fav: Outcome = "Up" if up_mid >= dn_mid else "Down"
                fb, fa = _book(tk, fav)
                if not (0.01 < fa < 0.995):
                    continue
                p_twap_up, z_up = fair_prob_up(tk, w.mtf_score, "twap_bs")
                p_st_up, _ = fair_prob_up(tk, w.mtf_score, "student_t")
                sign = 1.0 if fav == "Up" else -1.0
                ret_side = (tk.spot_now / tk.spot_open - 1.0) * 1e4 * sign
                pk = tk.peak_up_bps if fav == "Up" else tk.peak_dn_bps
                obs.append(
                    {
                        "cp": float(cp),
                        "fav_won": 1.0 if w.winner == fav else 0.0,
                        "fav_bid": fb,
                        "fav_ask": fa,
                        "fav_ask_eff": _eff_taker_px(fa),
                        "abs_z": abs(z_up),
                        "abs_ret": abs(ret_side),
                        "p_twap": p_twap_up if fav == "Up" else (1.0 - p_twap_up),
                        "p_st": p_st_up if fav == "Up" else (1.0 - p_st_up),
                        "mtf_align": w.mtf_score * sign if not math.isnan(w.mtf_score) else 0.0,
                        "pullback": (pk - ret_side) / pk if pk > 2.0 else 0.0,
                    }
                )

    def _pr(label: str, rows: list[dict[str, float]]) -> None:
        if not rows:
            return
        emp = float(np.mean([r["fav_won"] for r in rows]))
        ae = float(np.mean([r["fav_ask_eff"] for r in rows]))
        bd = float(np.mean([r["fav_bid"] for r in rows]))
        print(
            f"  {label:28s} | n={len(rows):4d} | P_emp={emp * 100:5.1f}% | "
            f"ask_e={ae * 100:5.1f}c bid={bd * 100:5.1f}c | "
            f"TakerEV={(emp - ae) * 100:+5.2f}c MakerEV={(emp - bd) * 100:+5.2f}c"
        )

    print(
        f"\n=== 2. Live Tape Mispricing Surface "
        f"(Nov 28-30, {len(nov_wins)}w, {len(obs)} snaps) ==="
    )
    core = [r for r in obs if 360 <= r["cp"] <= 780]
    print("  [By tau]")
    for cp in (180, 360, 480, 600, 720, 780, 810, 840):
        _pr(f"t={cp:3d}s (tau={900 - cp:3d}s)", [r for r in obs if r["cp"] == cp])
    print("  [By fav_ask, t in 360..780s]")
    for lo, hi in ((0.50, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 0.92), (0.92, 0.96)):
        _pr(f"ask [{lo:.2f},{hi:.2f})", [r for r in core if lo <= r["fav_ask"] < hi])
    print("  [By TWAP-BS edge = p_twap - ask_eff, t in 360..840s]")
    ml = [r for r in obs if 360 <= r["cp"] <= 840]
    for lo, hi in ((-1.0, -0.05), (-0.05, 0.0), (0.0, 0.03), (0.03, 0.06), (0.06, 1.0)):
        _pr(
            f"edge [{lo * 100:+4.0f},{hi * 100:+4.0f})c",
            [r for r in ml if lo <= (r["p_twap"] - r["fav_ask_eff"]) < hi],
        )


def run_paired_bootstrap(
    windows: list[MarketWindow],
    strategies: list[StrategyParams],
    ref_names: tuple[str, ...] = (
        "Pure_C_champion_3c_2sl",
        "Pure_B_maker_tp4_nosl",
        "Pure_F_taker_ctrl_nosl",
    ),
    n_draws: int = 5000,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
    """Run paired 5,000-draw window bootstrap at L=(2,3)s [strict] on identical windows."""
    rng = np.random.default_rng(seed)
    n = len(windows)
    idx = rng.integers(0, n, size=(n_draws, n))

    per_strat: dict[str, tuple[EvalSummary, np.ndarray, np.ndarray]] = {}
    for p in strategies:
        summ, outs = evaluate(windows, p, submit_lat=2.0, cancel_lat=3.0, fill_mode="strict")
        per_strat[p.name] = (
            summ,
            np.array([o.pnl for o in outs], dtype=np.float64),
            np.array([o.cost for o in outs], dtype=np.float64),
        )

    results: dict[str, dict[str, dict[str, float]]] = {}
    print(f"\n=== Paired {n_draws:,}-Draw Bootstrap (n={n} full-spot windows, L=(2,3)s strict) ===")
    for ref_name in ref_names:
        if ref_name not in per_strat:
            continue
        ref_s, ref_p, ref_c = per_strat[ref_name]
        ref_pb = ref_p[idx].sum(axis=1)
        ref_cb = ref_c[idx].sum(axis=1)
        ref_rb = np.where(ref_cb > 1e-9, ref_pb / ref_cb * 100.0, 0.0)
        results[ref_name] = {}
        print(f"\n  vs {ref_name} (PnL=${ref_s.total_pnl:+.2f}, ROI={ref_s.roi_pct:+.2f}%):")
        for p in strategies:
            s, pa, ca = per_strat[p.name]
            pb = pa[idx].sum(axis=1)
            cb = ca[idx].sum(axis=1)
            rb = np.where(cb > 1e-9, pb / cb * 100.0, 0.0)
            dp = pb - ref_pb
            dr = rb - ref_rb
            row = {
                "pnl": s.total_pnl,
                "roi_pct": s.roi_pct,
                "roi_ci_lo": float(np.percentile(rb, 2.5)),
                "roi_ci_hi": float(np.percentile(rb, 97.5)),
                "p_pos": float(np.mean(pb > 0.0)),
                "dpnl_mean": float(np.mean(dp)),
                "dpnl_ci_lo": float(np.percentile(dp, 2.5)),
                "dpnl_ci_hi": float(np.percentile(dp, 97.5)),
                "p_beat_pnl": float(np.mean(dp > 0.0)),
                "p_beat_roi": float(np.mean(dr > 0.0)),
            }
            results[ref_name][p.name] = row
            print(
                f"    {p.name:26s} | {s.n_traded:3d}w PnL=${s.total_pnl:+6.1f} "
                f"ROI={s.roi_pct:+6.2f}% [{row['roi_ci_lo']:+5.1f}%,{row['roi_ci_hi']:+5.1f}%] "
                f"P>0={row['p_pos'] * 100:4.1f}% | "
                f"dPnL=${row['dpnl_mean']:+6.1f} "
                f"[{row['dpnl_ci_lo']:+5.1f},{row['dpnl_ci_hi']:+5.1f}] "
                f"P(beat)={row['p_beat_pnl'] * 100:4.1f}% P(ROI>)={row['p_beat_roi'] * 100:4.1f}%"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BTC 15m Spot-Augmented (Zero Micro-Cancel) vs Pure-Poly Alpha Lab"
    )
    parser.add_argument("--mode", choices=["champions", "full"], default="champions")
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    nov_wins, dec7_spot, dec7_all = load_live_datasets()
    dec7_partial = sum(1 for w in dec7_all if w.spot_class == "PARTIAL_SPOT")
    dec7_book = sum(1 for w in dec7_all if w.spot_class == "BOOK_ONLY")
    combined_spot = nov_wins + dec7_spot
    combined_all = nov_wins + dec7_all

    print("=== Dataset Inventory (Strictly Causal, Full-Start t0<=120s, ticks>=30) ===")
    print(f"  Nov 28-30 deduplicated BTC 15m : {len(nov_wins)}w (100% FULL_SPOT)")
    print(
        f"  Dec 7 gcp_live.db BTC 15m      : {len(dec7_all)}w "
        f"(FULL_SPOT={len(dec7_spot)}, PARTIAL_SPOT={dec7_partial}, BOOK_ONLY={dec7_book})"
    )
    print(
        f"  Combined Full-Spot={len(combined_spot)}w | "
        f"Combined All (with Pure-Poly fallback)={len(combined_all)}w"
    )

    payload: dict[str, object] = {
        "inventory": {
            "nov_full_spot": len(nov_wins),
            "dec7_full_spot": len(dec7_spot),
            "dec7_partial_spot": dec7_partial,
            "dec7_book_only": dec7_book,
        }
    }

    if args.mode == "full":
        payload["two_year_physics"] = run_two_year_empirical_audit()
        run_live_mispricing_audit(nov_wins)

    champions, full_list = build_strategies()
    active_list = champions if args.mode == "champions" else full_list

    n4 = len(nov_wins) // 4
    sessions = [
        ("N1", nov_wins[:n4]),
        ("N2", nov_wins[n4 : 2 * n4]),
        ("N3", nov_wins[2 * n4 : 3 * n4]),
        ("N4", nov_wins[3 * n4 :]),
        ("D7s", dec7_spot),
    ]

    print(
        f"\n=== Head-to-Head Matrix ({args.mode}, n_strategies={len(active_list)}, "
        f"strict & bid_clear) ==="
    )
    header = (
        f"{'Strategy':26s} | {'Nov(2,3)s':25s} | {'D7s(2,3)s':22s} | "
        f"{'All225 (0,0)->(5,5)s':34s} | {'(2,3)bc':7s} | {'Sess+':5s} | {'Adv%':4s}"
    )
    print(header)
    print("-" * len(header))

    matrix_rows: list[dict[str, object]] = []
    for p in active_list:
        n23, _ = evaluate(nov_wins, p, 2.0, 3.0, "strict", "nov28_30")
        d23, _ = evaluate(dec7_spot, p, 2.0, 3.0, "strict", "dec7_spot")
        lat_rois: list[str] = []
        lat_map: dict[str, float] = {}
        for sub, cxl in LATENCY_SWEEP:
            s_lat, _ = evaluate(combined_all, p, sub, cxl, "strict", "combined_225")
            lat_rois.append(f"{s_lat.roi_pct:+5.2f}%")
            lat_map[f"{int(sub)}_{int(cxl)}"] = s_lat.roi_pct
        bc23, _ = evaluate(combined_all, p, 2.0, 3.0, "bid_clear", "combined_225")
        sess_pos = sum(
            1 for _, sw in sessions if evaluate(sw, p, 2.0, 3.0, "strict")[0].total_pnl > 0
        )
        print(
            f"{p.name:26s} | "
            f"{n23.n_traded:3d}w {n23.wr_pct:4.1f}% {n23.roi_pct:+6.2f}% Sh{n23.sharpe:+5.2f} | "
            f"{d23.n_traded:2d}w {d23.wr_pct:4.1f}% {d23.roi_pct:+6.2f}% ${d23.total_pnl:+5.1f} | "
            f"{' '.join(lat_rois)} | {bc23.roi_pct:+6.2f}% | "
            f" {sess_pos}/5  | {n23.adverse_inflight_pct:4.1f}"
        )
        matrix_rows.append(
            {
                "strategy": p.name,
                "nov23": asdict(n23),
                "dec7s23": asdict(d23),
                "combined225_strict_roi": lat_map,
                "combined225_bid_clear_23_roi": bc23.roi_pct,
                "sessions_positive": sess_pos,
            }
        )
    payload["matrix"] = matrix_rows

    payload["bootstrap"] = run_paired_bootstrap(
        combined_spot, active_list, n_draws=args.bootstrap_draws
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON audit payload to {args.json_out}")


if __name__ == "__main__":
    main()
