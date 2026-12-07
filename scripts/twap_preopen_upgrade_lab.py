#!/usr/bin/env python3
"""Module B Research & Existing Strategy Upgrade Lab (Strictly Causal, Zero Lookahead).

Evaluates four rigorous quantitative questions across:
  - 2-Year 1m Binance BTC dataset (211,071 contiguous 5m windows; 70,350 15m windows),
  - 460 deduplicated resolved real Polymarket BTC 5m windows across 5 sessions (S1..S5),
  - ~220 deduplicated resolved real Polymarket BTC 15m windows (Nov 28-30 + Dec 7),
  - Real-time live Polymarket pre-open CLOB boundary traces (t_rel = -75s..+10s).

Questions answered:
  1. Resolve Bonereaper +4.12% ROI vs -9.05c AS paradox (Module B latency & flow sweep).
  2. Upgrade #1: PreOpen-5m-MR (-70s..-65s) + (-45s..-5s) TWAP confirmation / rescue / merge.
  3. Upgrade #2: Live Pure-5m-L1+L0 & Pure-15m-FLB + causal T0 TWAP head-start delta_T0.
  4. Upgrade #3: Pure Hold vs TP_LOCK @ 0.04 vs Mid-Window Merge < 0.98 on PreOpen & L1.

Usage:
    PYTHONPATH=src /Users/elysioneins/orca/workspaces/predict/predict/.venv/bin/python \
        scripts/twap_preopen_upgrade_lab.py --out-json /tmp/twap_preopen_upgrade_results.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sqlite3
import sys
import types
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))
if "poly_mm" not in sys.modules and importlib.util.find_spec("nautilus_trader") is None:
    _nt = types.ModuleType("nautilus_trader")
    _nt.__path__ = []
    _nt_m = types.ModuleType("nautilus_trader.model")
    _nt_m.InstrumentId = Any  # type: ignore[attr-defined]
    _nt_t = types.ModuleType("nautilus_trader.trading")
    _nt_t.StrategyConfig = type("StrategyConfig", (), {})  # type: ignore[attr-defined]
    sys.modules["nautilus_trader"] = _nt
    sys.modules["nautilus_trader.model"] = _nt_m
    sys.modules["nautilus_trader.trading"] = _nt_t
    _pkg = types.ModuleType("poly_mm")
    _pkg.__path__ = [str(_REPO_SRC / "poly_mm")]
    sys.modules["poly_mm"] = _pkg

from poly_mm.preopen_mr_5m import compute_mr_price4_from_closes  # noqa: E402
from poly_mm.pricing import effective_taker_price, round_down_tick  # noqa: E402
from poly_mm.state_machine import BookTop, Outcome  # noqa: E402
from poly_mm.twap_preopen_probe import (  # noqa: E402
    PreOpenTwapSemiLockAnalyzer,
    ShadowPreOpenMakerMergeParams,
    ShadowPreOpenMakerMergeSim,
    preopen_twap_fair_prob_up,
)

DEFAULT_DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
DEFAULT_DEC7_DB = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "7ff9596d-40d0-4f7a-b2a0-6f9e5de7e87a/scratch/gcp_live_latest.db"
)
LIVE_PROBE_PATHS: tuple[Path, ...] = (
    Path(
        "/Users/elysioneins/.gemini/antigravity-cli/brain/"
        "f861a01c-a75d-4e64-9451-ad9f68988969/scratch/live_preopen_probe.jsonl"
    ),
    Path(
        "/Users/elysioneins/.gemini/antigravity-cli/brain/"
        "171cdc56-22ba-430b-a083-cd1f810c28b1/scratch/live_preopen_probe_b.jsonl"
    ),
)

NOV_DB_PATHS: tuple[tuple[str, Path], ...] = (
    (
        "look-20261128T111220Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "look-20261128T111220Z.sqlite3"
        ),
    ),
    (
        "macmini-20261129T1218Z-tape",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-20261129T1218Z-tape.sqlite3"
        ),
    ),
    (
        "macmini-v41-inc-20261129T1424Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-v41-inc-20261129T1424Z.sqlite3"
        ),
    ),
    (
        "macmini-tonight-20261129T1710Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-tonight-20261129T1710Z.sqlite3"
        ),
    ),
    (
        "macmini-overnight-20261130T0037Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-overnight-20261130T0037Z.sqlite3"
        ),
    ),
    (
        "reactive_paper_slim-20261130T0225Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-non-almach/reactive_paper_slim.sqlite3"
        ),
    ),
    (
        "fresh_audit-20261130T1040Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-v316/fresh_audit.sqlite3"
        ),
    ),
)

SESSIONS_5M: tuple[str, ...] = (
    "S1_Nov29_AM",
    "S2_Nov29_PM",
    "S3_Nov30",
    "S4_Dec7_AM",
    "S5_Dec7_PM",
)
OOS_SPLIT_UTC = pd.Timestamp("2025-12-01 00:00:00+00:00")
TAKER_THETA = 0.05
LATENCY_SWEEP: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.5, 0.5),
    (1.0, 1.0),
    (2.0, 3.0),
)


def classify_session_5m(start_epoch: int) -> str:
    """Chronological 5-session classification matching btc5m_lowcost_timing_lab.py."""
    if start_epoch < 1_795_968_000:  # < 2026-11-29 16:00 UTC
        return "S1_Nov29_AM"
    if start_epoch < 1_795_996_800:  # < 2026-11-30 00:00 UTC
        return "S2_Nov29_PM"
    if start_epoch < 1_796_400_000:  # < 2026-12-04 16:00 UTC
        return "S3_Nov30"
    if start_epoch < 1_796_601_600:  # < 2026-12-07 00:00 UTC
        return "S4_Dec7_AM"
    return "S5_Dec7_PM"


def classify_session_15m(start_epoch: int) -> str:
    if start_epoch < 1_795_968_000:
        return "Nov28_29_AM"
    if start_epoch < 1_795_996_800:
        return "Nov29_PM"
    if start_epoch < 1_796_400_000:
        return "Nov30"
    return "Dec7"


def taker_fee(px: float, theta: float = TAKER_THETA) -> float:
    return theta * px * (1.0 - px)


def max_drawdown(pnls: np.ndarray) -> float:
    if len(pnls) == 0:
        return 0.0
    eq = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float(np.max(peak - eq))


def daily_sharpe_and_t(days: np.ndarray, pnls: np.ndarray) -> tuple[float, float, float]:
    """Daily-clustered (t_stat, ann_sharpe, pct_pos_days) for 2-year OOS."""
    if len(pnls) == 0:
        return 0.0, 0.0, 0.0
    s = pd.Series(pnls).groupby(days).sum()
    n_d = len(s)
    if n_d < 2:
        return 0.0, 0.0, 0.0
    mu = float(s.mean())
    sd = float(s.std(ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.0, float((s > 0).mean() * 100.0)
    t_stat = mu / (sd / math.sqrt(n_d))
    ann_sh = (mu / sd) * math.sqrt(365.0)
    return t_stat, ann_sh, float((s > 0).mean() * 100.0)


@dataclass(frozen=True, slots=True)
class TapeTick:
    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    spot_now: float | None
    spot_open: float | None
    mid_up: float | None
    lead_flips: int
    whipsaw_crosses_30s: int


@dataclass(slots=True)
class RealWindow:
    window_id: str
    interval_mins: int
    start_epoch: int
    session: str
    source_db: str
    winner: Outcome
    ticks: list[TapeTick]
    pre_spot_1s: list[tuple[int, float]]  # strictly causal (epoch_sec, spot) in [T0-60, T0]
    delta_t0_bps: float | None  # strictly causal (S_T0 - K_60s) / K_60s * 1e4
    delta_t0_source: str  # "1s_twap", "open_tick", or "none"
    k_60s: float | None
    spot_t0: float | None
    sigma_1m_bps: float
    mr_score_price4: float | None


# ---------------------------------------------------------------------------
# Data Loading (Strictly Causal, Zero Lookahead)
# ---------------------------------------------------------------------------


def _build_tape_ticks(
    duration_sec: float,
    raw_rows: list[tuple[float, float, float, float, float, float | None, float | None]],
) -> list[TapeTick]:
    """Precompute causal mid_up, lead_flips (4c deadband), and 30s whipsaw crosses."""
    ticks: list[TapeTick] = []
    lead_side: Outcome | None = None
    lead_flips = 0
    whip_sign = 0
    cross_times: list[float] = []
    cross_head = 0

    for t_rel, ub, ua, db, da, sn, so in raw_rows:
        u_ok = 0.0 < ub < ua < 1.0
        d_ok = 0.0 < db < da < 1.0
        if u_ok and d_ok:
            mid_up: float | None = 0.25 * (ub + ua + 2.0 - db - da)
        elif u_ok:
            mid_up = 0.5 * (ub + ua)
        elif d_ok:
            mid_up = 1.0 - 0.5 * (db + da)
        else:
            mid_up = None

        if mid_up is not None:
            ls: Outcome | None = "Up" if mid_up >= 0.54 else ("Down" if mid_up <= 0.46 else None)
            if ls is not None:
                if lead_side is not None and ls != lead_side:
                    lead_flips += 1
                lead_side = ls

            s = 1 if mid_up >= 0.505 else (-1 if mid_up <= 0.495 else 0)
            if s != 0 and whip_sign not in (0, s):
                cross_times.append(t_rel)
            if s != 0:
                whip_sign = s
            while cross_head < len(cross_times) and cross_times[cross_head] < t_rel - 30.0:
                cross_head += 1

        ticks.append(
            TapeTick(
                t_rel=t_rel,
                tau=max(0.0, duration_sec - t_rel),
                up_bid=ub,
                up_ask=ua,
                dn_bid=db,
                dn_ask=da,
                spot_now=sn,
                spot_open=so,
                mid_up=mid_up,
                lead_flips=lead_flips,
                whipsaw_crosses_30s=len(cross_times) - cross_head,
            )
        )
    return ticks


def load_real_polymarket_windows(
    interval_mins: int,
    data_dir: Path = DEFAULT_DATA_DIR,
    dec7_db: Path = DEFAULT_DEC7_DB,
) -> list[RealWindow]:
    """Load deduplicated real Polymarket BTC 5m or 15m windows with causal pre-open 1s spot."""
    duration_sec = float(interval_mins * 60)

    # 1. Gather global 1s spot tape across all archives for strictly causal [-60s, 0s] lookup
    spot_by_sec: dict[int, float] = {}
    for _, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        for ts, sp in con.execute(
            "SELECT ts, spot_now FROM decision_tape "
            "WHERE symbol='BTC' AND spot_now IS NOT NULL AND spot_now > 0"
        ):
            spot_by_sec[int(round(float(ts)))] = float(sp)
        con.close()

    if dec7_db.exists():
        con = sqlite3.connect(str(dec7_db))
        for ts_ms, sp in con.execute(
            "SELECT ts_ms, btc_mid FROM market_tape "
            "WHERE symbol='BTC' AND btc_mid IS NOT NULL AND btc_mid > 0"
        ):
            spot_by_sec[int(round(float(ts_ms) / 1000.0))] = float(sp)
        con.close()

    # Also build causal 1m close map (parquet + tape) for MR_Price4 and rolling sigma_1m_bps
    btc_pq = pd.read_parquet(data_dir / "btc_1m.parquet", columns=["open_time", "close"])
    pq_sec = (btc_pq["open_time"].astype("int64") // 10**9).to_numpy()
    pq_cl = btc_pq["close"].to_numpy(dtype=np.float64)
    close_1m: dict[int, float] = {
        int(t): float(c) for t, c in zip(pq_sec, pq_cl, strict=True) if int(t) >= 1_795_400_000
    }
    max_pq_sec = max(close_1m) if close_1m else 0
    for sec, sp in sorted(spot_by_sec.items()):
        bar_open = (sec // 60) * 60
        if bar_open > max_pq_sec:
            close_1m[bar_open] = sp

    # 2. Load resolved windows (Nov 28-30 + Dec 7), deduplicated by start_epoch
    raw_wins: dict[
        int,
        tuple[
            str,
            Outcome,
            str,
            list[tuple[float, float, float, float, float, float | None, float | None]],
        ],
    ] = {}

    for label, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        wins: dict[str, tuple[int, int, Outcome]] = {}
        for slug, s_ep, e_ep, up_won in con.execute(
            "SELECT slug, start_epoch, end_epoch, up_won FROM windows "
            "WHERE symbol='BTC' AND horizon_min=? AND up_won IS NOT NULL",
            (interval_mins,),
        ):
            wins[str(slug)] = (int(s_ep), int(e_ep), "Up" if int(up_won) == 1 else "Down")

        tmap: dict[
            str, list[tuple[float, float, float, float, float, float | None, float | None]]
        ] = defaultdict(list)
        for slug, ts, yb, ya, nb, na, sn, so in con.execute(
            "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask, spot_now, spot_open "
            "FROM decision_tape WHERE symbol='BTC' AND horizon_min=? ORDER BY ts",
            (interval_mins,),
        ):
            meta = wins.get(str(slug))
            if meta is None:
                continue
            s_ep, e_ep, _ = meta
            t_rel = float(ts) - float(s_ep)
            if t_rel < 0.0 or t_rel > float(e_ep - s_ep) + 1.0:
                continue
            if yb is None and ya is None and nb is None and na is None:
                continue
            tmap[str(slug)].append(
                (
                    t_rel,
                    0.0 if yb is None else float(yb),
                    1.0 if ya is None else float(ya),
                    0.0 if nb is None else float(nb),
                    1.0 if na is None else float(na),
                    float(sn) if (sn is not None and sn > 0) else None,
                    float(so) if (so is not None and so > 0) else None,
                )
            )
        con.close()

        min_ticks = 20 if interval_mins == 5 else 30
        for slug, (s_ep, _, winner) in wins.items():
            tks = tmap.get(slug, [])
            if len(tks) < min_ticks:
                continue
            if interval_mins == 15 and tks[0][0] > 120.0:
                continue
            prev = raw_wins.get(s_ep)
            if prev is None or len(tks) > len(prev[3]):
                raw_wins[s_ep] = (slug, winner, label, tks)

    if dec7_db.exists():
        con = sqlite3.connect(str(dec7_db))
        wr_map: dict[str, Outcome] = {}
        for cid, winner in con.execute(
            "SELECT condition_id, winner FROM window_results "
            "WHERE symbol='BTC' AND interval_mins=? AND winner IN ('Up', 'Down')",
            (interval_mins,),
        ):
            wr_map[str(cid)] = "Up" if winner == "Up" else "Down"

        tmap_dec: dict[
            tuple[int, str],
            list[tuple[float, float, float, float, float, float | None, float | None]],
        ] = defaultdict(list)
        cid_map: dict[tuple[int, str], str] = {}
        for ws, sid, cid, t_rel, ub, ua, db, da, bm, so in con.execute(
            "SELECT window_start_sec, strategy_id, condition_id, t_rel, "
            "up_bid, up_ask, dn_bid, dn_ask, btc_mid, spot_open "
            "FROM market_tape WHERE symbol='BTC' AND interval_mins=? "
            "ORDER BY window_start_sec, strategy_id, t_rel",
            (interval_mins,),
        ):
            if ub is None and ua is None and db is None and da is None:
                continue
            key = (int(ws), str(sid))
            cid_map[key] = str(cid)
            tmap_dec[key].append(
                (
                    float(t_rel),
                    0.0 if ub is None else float(ub),
                    1.0 if ua is None else float(ua),
                    0.0 if db is None else float(db),
                    1.0 if da is None else float(da),
                    float(bm) if (bm is not None and bm > 0) else None,
                    float(so) if (so is not None and so > 0) else None,
                )
            )
        con.close()

        min_ticks = 20 if interval_mins == 5 else 30
        best_dec: dict[
            int,
            tuple[
                str,
                list[tuple[float, float, float, float, float, float | None, float | None]],
            ],
        ] = {}
        for (ws_i, _sid), tks in tmap_dec.items():
            if len(tks) < min_ticks:
                continue
            cid = cid_map[(ws_i, _sid)]
            if cid not in wr_map:
                continue
            if interval_mins == 15 and tks[0][0] > 120.0:
                continue
            prev_d = best_dec.get(ws_i)
            # Prefer richer stream, breaking ties by spot availability
            if prev_d is None or len(tks) > len(prev_d[1]):
                best_dec[ws_i] = (cid, tks)

        for ws_i, (cid, tks) in best_dec.items():
            prev = raw_wins.get(ws_i)
            if prev is None or len(tks) > len(prev[3]):
                raw_wins[ws_i] = (
                    f"dec7-{interval_mins}m-{ws_i}",
                    wr_map[cid],
                    "gcp_live_latest.db",
                    tks,
                )

    # 3. Assemble RealWindow objects with strictly causal pre-open 1s TWAP & MR_Price4
    windows: list[RealWindow] = []
    for s_ep in sorted(raw_wins):
        slug, winner, src_db, raw_tks = raw_wins[s_ep]
        ticks = _build_tape_ticks(duration_sec, raw_tks)

        # Strictly causal 1s spot in [T0 - 60, T0]
        pre_spot = [
            (sec, spot_by_sec[sec]) for sec in range(s_ep - 60, s_ep + 1) if sec in spot_by_sec
        ]

        # Strictly causal rolling 60m vol (sigma_1m_bps) and MR_Price4 at ref = T0 - 120s
        # Bar with open_time = s_ep - 120 closes at s_ep - 60 (strictly pre-TWAP!).
        closes_245: list[float] = []
        for k in range(245, 0, -1):
            m_ep = s_ep - 60 * (k + 1)
            if m_ep in close_1m:
                closes_245.append(close_1m[m_ep])
        mr_score: float | None = None
        sigma_1m_bps = 16.0
        if len(closes_245) >= 242:
            res = compute_mr_price4_from_closes(closes_245)
            if res is not None:
                mr_score, sigma_1m_bps = res
        else:
            # Fallback 60m vol from available prior 1m bars
            r1 = []
            for k in range(2, 62):
                p0 = close_1m.get(s_ep - 60 * (k + 1))
                p1 = close_1m.get(s_ep - 60 * k)
                if p0 and p1 and p0 > 0 and p1 > 0:
                    r1.append(math.log(p1 / p0) * 1e4)
            if len(r1) >= 15:
                sigma_1m_bps = max(3.0, float(np.std(r1)))

        # Compute strictly causal delta_T0 = (S_T0 - K_60s) / K_60s * 1e4
        delta_t0: float | None = None
        delta_src = "none"
        k_60s: float | None = None
        spot_t0: float | None = None

        if len(pre_spot) >= 15 and pre_spot[-1][0] >= s_ep - 5:
            az = PreOpenTwapSemiLockAnalyzer(
                condition_id=slug,
                window_start_ns=s_ep * 1_000_000_000,
                window_end_ns=int((s_ep + duration_sec) * 1_000_000_000),
                default_sigma_1m_bps=sigma_1m_bps,
            )
            for sec, sp in pre_spot:
                az.on_spot_tick(sp, sec * 1_000_000_000)
            # Trigger open freeze at T0 using only ticks <= T0
            if pre_spot[-1][0] < s_ep:
                az.on_spot_tick(pre_spot[-1][1], s_ep * 1_000_000_000)
            if az.opening_twap_k is not None and az.spot_at_open is not None:
                k_60s = az.opening_twap_k
                spot_t0 = az.spot_at_open
                delta_t0 = az.head_start_t0_bps
                delta_src = "1s_twap"

        if delta_t0 is None:
            # Fallback: strictly causal opening tick (t_rel <= 5s) with spot_open & spot_now
            for tk in ticks:
                if tk.t_rel > 5.0:
                    break
                if tk.spot_now is not None and tk.spot_open is not None and tk.spot_open > 0:
                    k_60s = tk.spot_open
                    spot_t0 = tk.spot_now
                    delta_t0 = ((spot_t0 - k_60s) / k_60s) * 1e4
                    delta_src = "open_tick"
                    break

        sess = classify_session_5m(s_ep) if interval_mins == 5 else classify_session_15m(s_ep)
        windows.append(
            RealWindow(
                window_id=slug,
                interval_mins=interval_mins,
                start_epoch=s_ep,
                session=sess,
                source_db=src_db,
                winner=winner,
                ticks=ticks,
                pre_spot_1s=pre_spot,
                delta_t0_bps=delta_t0,
                delta_t0_source=delta_src,
                k_60s=k_60s,
                spot_t0=spot_t0,
                sigma_1m_bps=sigma_1m_bps,
                mr_score_price4=mr_score,
            )
        )
    return windows


# ---------------------------------------------------------------------------
# Q1: Live Pre-Open CLOB Repricing Audit & Module B Latency/Flow Paradox
# ---------------------------------------------------------------------------


def analyze_live_preopen_probes(probe_paths: tuple[Path, ...]) -> dict[str, Any]:
    """Analyze real-time Polymarket pre-open CLOB repricing speed during [-45s, -5s]."""
    by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in probe_paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            by_window[int(rec["target_start"])].append(rec)

    win_summaries: list[dict[str, Any]] = []
    all_p0: list[float] = []
    all_mid: list[float] = []
    all_t: list[float] = []
    all_d_bps: list[float] = []
    lag_mae: dict[int, list[float]] = {lag: [] for lag in (0, 1, 2, 3, 5)}

    for target_start in sorted(by_window):
        recs = sorted(by_window[target_start], key=lambda r: float(r["t_rel"]))
        if len(recs) < 15:
            continue
        az = PreOpenTwapSemiLockAnalyzer(
            condition_id=f"live-{target_start}",
            window_start_ns=target_start * 1_000_000_000,
            window_end_ns=(target_start + 300) * 1_000_000_000,
            default_sigma_1m_bps=16.0,
        )
        # First pass: estimate realized 1m vol from pre-open spot ticks if possible
        pts: list[
            tuple[float, float, float, float, float]
        ] = []  # (t_rel, p0_up, up_mid, delta_bps, fav_edge_c)
        for r in recs:
            ts_ns = int(round((target_start + float(r["t_rel"])) * 1e9))
            bk_u = BookTop(
                float(r["up_bid"]),
                float(r["up_ask"]),
                float(r.get("up_bid_sz", 0)),
                float(r.get("up_ask_sz", 0)),
            )
            bk_d = BookTop(
                float(r["dn_bid"]),
                float(r["dn_ask"]),
                float(r.get("dn_bid_sz", 0)),
                float(r.get("dn_ask_sz", 0)),
            )
            snap, _ = az.observe(ts_ns, float(r["btc_mid"]), bk_u, bk_d)
            if snap is None or not (-60.0 <= snap.t_rel <= 0.5):
                continue
            if 0.0 < bk_u.bid < bk_u.ask < 1.0:
                u_mid = 0.5 * (bk_u.bid + bk_u.ask)
                fav_edge_c = 0.0
                if snap.fav_side == "Up":
                    fav_edge_c = (snap.p0_up - bk_u.ask) * 100.0
                elif snap.fav_side == "Down":
                    fav_edge_c = ((1.0 - snap.p0_up) - bk_d.ask) * 100.0
                pts.append((snap.t_rel, snap.p0_up, u_mid, snap.delta_bps, fav_edge_c))
                if -45.0 <= snap.t_rel <= -5.0:
                    all_p0.append(snap.p0_up)
                    all_mid.append(u_mid)
                    all_t.append(snap.t_rel)
                    all_d_bps.append(snap.delta_bps)

        # Lag analysis: compare up_mid(t) vs P0(t - lag) on [-45s, 0s]
        for idx, (t_i, _p0_i, mid_i, _, _) in enumerate(pts):
            if not (-45.0 <= t_i <= 0.0):
                continue
            for lag in (0, 1, 2, 3, 5):
                target_t = t_i - float(lag)
                # Find nearest prior point <= target_t
                best_p0 = None
                for j in range(idx, -1, -1):
                    if pts[j][0] <= target_t + 0.35:
                        best_p0 = pts[j][1]
                        break
                if best_p0 is not None:
                    lag_mae[lag].append(abs(best_p0 - mid_i) * 100.0)

        probes = az.drain_probes()
        in_band = [x for x in pts if -45.0 <= x[0] <= -5.0]
        pre_twap = [r for r in recs if float(r["t_rel"]) <= -65.0]
        corr_val = (
            float(np.corrcoef([x[1] for x in in_band], [x[2] for x in in_band])[0, 1])
            if len(in_band) >= 5
            and np.std([x[1] for x in in_band]) > 1e-6
            and np.std([x[2] for x in in_band]) > 1e-6
            else math.nan
        )
        win_summaries.append(
            {
                "target_start": target_start,
                "n_total_snaps": len(recs),
                "n_pre_twap": len(pre_twap),
                "n_m45_m5": len(in_band),
                "max_abs_delta_bps": round(max((abs(x[3]) for x in in_band), default=0.0), 2),
                "corr_p0_mid_m45_m5": None if math.isnan(corr_val) else round(corr_val, 4),
                "mae_p0_mid_c": round(
                    float(np.mean([abs(x[1] - x[2]) * 100.0 for x in in_band])), 2
                )
                if in_band
                else None,
                "pct_fav_ask_edge_gt_0": round(
                    float(np.mean([x[4] > 0.0 for x in in_band]) * 100.0), 1
                )
                if in_band
                else None,
                "max_fav_ask_edge_c": round(max((x[4] for x in in_band), default=0.0), 2),
                "checkpoints": probes,
            }
        )

    pooled_corr = (
        float(np.corrcoef(all_p0, all_mid)[0, 1])
        if len(all_p0) >= 10 and np.std(all_p0) > 1e-6 and np.std(all_mid) > 1e-6
        else None
    )
    return {
        "n_live_windows": len(win_summaries),
        "pooled_m45_m5_n": len(all_p0),
        "pooled_corr_p0_vs_clob": None if pooled_corr is None else round(pooled_corr, 4),
        "pooled_mae_p0_vs_clob_c": round(
            float(np.mean(np.abs(np.array(all_p0) - np.array(all_mid)) * 100.0)), 2
        )
        if all_p0
        else None,
        "lag_mae_c": {
            str(k): (round(float(np.mean(v)), 3) if v else None) for k, v in lag_mae.items()
        },
        "windows": win_summaries,
    }


def _synth_preopen_books(
    p0_up_delayed: float,
    spread: float = 0.01,
) -> tuple[BookTop, BookTop]:
    """Synthesize calibrated L1 Polymarket books from lagged fair value P0(t - mm_lag)."""
    p_c = max(0.05, min(0.95, p0_up_delayed))
    ub = round_down_tick(p_c - 0.5 * spread + 1e-9, 0.01)
    ub = max(0.01, min(0.98, ub))
    ua = round(min(0.99, ub + spread), 2)
    db = round(max(0.01, 1.0 - ua), 2)
    da = round(min(0.99, 1.0 - ub), 2)
    return BookTop(ub, ua, 400.0, 400.0), BookTop(db, da, 400.0, 400.0)


def simulate_module_b_latency_sweep(
    windows_5m: list[RealWindow],
) -> dict[str, Any]:
    """Simulate Module B across 372+ real 1s pre-open spot paths + real post-open CLOB tapes.

    Compares:
      1. Naive Resting Maker (no cancel-on-fade, resting 0.50 through [-45s, 0s])
      2. Module B Cancel-on-Fade Maker Only (merge=False)
      3. Module B Cancel-on-Fade Maker + Mid-Window Merge < 0.98 (merge=True)
    Under:
      - Scenario A: Pure Informed Flow (fills ONLY when lagged CLOB crosses limit)
      - Scenario B: Mixed Retail + Informed Flow (calibrated 25% passive non-toxic retail
        queue fill during signal + full informed reversal sweeps; represents Bonereaper's
        maker queue capture)
    Across latencies (0,0)s, (0.5,0.5)s, (1,1)s, (2,3)s and MM repricing lag 1.0s.
    """
    elig = [
        w
        for w in windows_5m
        if len(w.pre_spot_1s) >= 30 and w.pre_spot_1s[-1][0] >= w.start_epoch - 5
    ]
    rng = np.random.default_rng(42)

    # Precompute 0.5s grid from -60.0 to 0.0 using strictly causal LOCF for mm_lag in (0.0, 1.0)
    pre_paths: list[tuple[RealWindow, list[tuple[float, float, float, float]]]] = []
    # tuple: (t_rel, spot_t, p0_lag0s, p0_lag1s)
    for w in elig:
        az = PreOpenTwapSemiLockAnalyzer(
            condition_id=w.window_id,
            window_start_ns=w.start_epoch * 1_000_000_000,
            window_end_ns=(w.start_epoch + 300) * 1_000_000_000,
            default_sigma_1m_bps=w.sigma_1m_bps,
        )
        sp_map = dict(w.pre_spot_1s)
        cur_sp = w.pre_spot_1s[0][1]
        p0_hist: list[tuple[float, float]] = []
        path: list[tuple[float, float, float, float]] = []
        for step in range(0, 121):  # 0.5s increments: -60.0 .. 0.0
            t_rel = -60.0 + 0.5 * step
            sec_i = w.start_epoch + int(math.floor(t_rel))
            if sec_i in sp_map:
                cur_sp = sp_map[sec_i]
            ts_ns = w.start_epoch * 1_000_000_000 + int(round(t_rel * 1e9))
            snap = az.on_spot_tick(cur_sp, ts_ns)
            p0_now = snap.p0_up if snap is not None else 0.5
            p0_hist.append((t_rel, p0_now))
            p0_lag1 = 0.5
            for t_h, p_h in reversed(p0_hist):
                if t_h <= t_rel - 1.0 + 1e-9:
                    p0_lag1 = p_h
                    break
            path.append((t_rel, cur_sp, p0_now, p0_lag1))
        pre_paths.append((w, path))

    retail_draws: dict[str, np.ndarray] = {w.window_id: rng.random(121) for w, _ in pre_paths}

    def _run_config(
        *,
        entry_lat: float,
        cancel_lat: float,
        merge_enabled: bool,
        cancel_on_fade: bool,
        retail_prob_per_step: float,
        mm_lag_sec: float = 0.0,
        delta_thresh: float = 3.0,
        cancel_thresh: float = 1.0,
    ) -> dict[str, Any]:
        params = ShadowPreOpenMakerMergeParams(
            entry_start_t_rel=-45.0,
            entry_end_t_rel=-5.0,
            delta_bps_thresh=delta_thresh,
            cancel_delta_bps_thresh=cancel_thresh if cancel_on_fade else 0.0,
            min_p0_edge_cents=0.0,
            min_bid_price=0.35,
            max_bid_price=0.65,
            max_book_spread=0.04,
            requote_max_ticks=1 if cancel_on_fade else 10,
            order_size=5.0,
            max_net_shares=5.0,
            merge_enabled=merge_enabled,
            merge_max_combined_cost=0.98,
            merge_start_t_rel=0.0,
            merge_cutoff_tau_sec=30.0,
            merge_hedge_mode="passive_rest",
            entry_latency_sec=entry_lat,
            cancel_latency_sec=cancel_lat,
            fill_mode="strict",
        )
        n_fills = 0
        n_wins_unhedged = 0
        n_unhedged = 0
        n_merged = 0
        adv_inflight = 0
        stale_cap = 0
        cancel_fades = 0
        pnls: list[float] = []
        costs: list[float] = []
        entry_pxs: list[float] = []
        p0_at_fills: list[float] = []
        uncond_wins: list[int] = []

        for w, path in pre_paths:
            az_check = PreOpenTwapSemiLockAnalyzer(
                condition_id=w.window_id,
                window_start_ns=w.start_epoch * 1_000_000_000,
                window_end_ns=(w.start_epoch + 300) * 1_000_000_000,
                default_sigma_1m_bps=w.sigma_1m_bps,
            )
            sim = ShadowPreOpenMakerMergeSim(
                condition_id=w.window_id,
                window_start_ns=w.start_epoch * 1_000_000_000,
                window_end_ns=(w.start_epoch + 300) * 1_000_000_000,
                params=params,
                analyzer=az_check,
            )
            draws = retail_draws[w.window_id]
            first_sig_side: Outcome | None = None

            for step_idx, (t_rel, sp_t, p0_lag0, p0_lag1) in enumerate(path):
                ts_ns = w.start_epoch * 1_000_000_000 + int(round(t_rel * 1e9))
                p0_mm = p0_lag0 if mm_lag_sec <= 0.0 else p0_lag1
                bk_u, bk_d = _synth_preopen_books(p0_mm, spread=0.01)

                # In Scenario B/C (retail flow), occasional retail sells cross our resting bid
                if (
                    retail_prob_per_step > 0.0
                    and sim.active_order is not None
                    and sim.active_order.intent == "ENTRY"
                    and sim.active_order.cancel_req_ns is None
                    and ts_ns >= sim.active_order.active_ns
                    and draws[step_idx] < retail_prob_per_step
                ):
                    ao = sim.active_order
                    # Transient 1-tick retail fill at resting bid without fair-value adverse move
                    if ao.outcome == "Up" and bk_u.bid >= ao.price - 1e-9:
                        bk_u = BookTop(max(0.01, ao.price - 0.01), ao.price, 400.0, 50.0)
                    elif ao.outcome == "Down" and bk_d.bid >= ao.price - 1e-9:
                        bk_d = BookTop(max(0.01, ao.price - 0.01), ao.price, 400.0, 50.0)

                sim.on_spot_tick(sp_t, ts_ns, bk_u, bk_d)
                if first_sig_side is None and -45.0 <= t_rel <= -5.0:
                    sn = az_check.snapshot(ts_ns)
                    if sn is not None and abs(sn.delta_bps) >= delta_thresh:
                        first_sig_side = "Up" if sn.delta_bps > 0 else "Down"

            if first_sig_side is not None:
                uncond_wins.append(1 if first_sig_side == w.winner else 0)

            # Replay REAL 1s post-open Polymarket CLOB book for mid-window Merge (< 0.98)
            if sim.entry_filled and merge_enabled:
                for tk in w.ticks:
                    ts_ns = w.start_epoch * 1_000_000_000 + int(round(tk.t_rel * 1e9))
                    sim.on_book_update(
                        ts_ns,
                        BookTop(tk.up_bid, tk.up_ask, 200.0, 200.0),
                        BookTop(tk.dn_bid, tk.dn_ask, 200.0, 200.0),
                    )

            res = sim.settle(w.winner)
            cancel_fades += res.cancel_on_fade_count
            if res.entry_filled:
                n_fills += 1
                pnls.append(res.total_pnl_usdc)
                costs.append(res.total_cost_usdc)
                if res.entry_price is not None:
                    entry_pxs.append(res.entry_price)
                if res.entry_p0_fav is not None:
                    p0_at_fills.append(res.entry_p0_fav)
                adv_inflight += res.adverse_inflight_fills
                stale_cap += res.stale_quote_captures
                if res.merged_shares > 0.0:
                    n_merged += 1
                else:
                    n_unhedged += 1
                    if res.entry_side == w.winner:
                        n_wins_unhedged += 1

        n_sig = len(uncond_wins)
        uncond_wr = float(np.mean(uncond_wins) * 100.0) if uncond_wins else 0.0
        tot_pnl = float(sum(pnls))
        tot_cost = float(sum(costs))
        roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0
        ev_c_sh = (tot_pnl / (n_fills * 5.0) * 100.0) if n_fills > 0 else 0.0
        sh_trade = (
            float(np.mean(pnls) / np.std(pnls, ddof=1))
            if len(pnls) >= 3 and np.std(pnls, ddof=1) > 1e-12
            else 0.0
        )
        wr_filled = (
            float(
                sum(1 for w_i, p_i in zip(range(n_fills), pnls, strict=True) if p_i > 0.0)
                / n_fills
                * 100.0
            )
            if n_fills > 0
            else 0.0
        )
        as_cost_c = (
            float(np.mean(p0_at_fills) - np.mean(entry_pxs)) * 100.0
            if entry_pxs and p0_at_fills
            else 0.0
        )
        return {
            "n_windows": len(pre_paths),
            "n_signals": n_sig,
            "uncond_signal_wr_pct": round(uncond_wr, 2),
            "n_fills": n_fills,
            "fill_rate_pct": round(n_fills / max(n_sig, 1) * 100.0, 1),
            "avg_entry_px": round(float(np.mean(entry_pxs)), 4) if entry_pxs else None,
            "avg_p0_at_fill": round(float(np.mean(p0_at_fills)), 4) if p0_at_fills else None,
            "fill_edge_p0_minus_px_c": round(as_cost_c, 2),
            "positive_trade_rate_pct": round(wr_filled, 2),
            "unhedged_wr_pct": round(n_wins_unhedged / max(n_unhedged, 1) * 100.0, 2)
            if n_unhedged
            else None,
            "adverse_inflight_fills": adv_inflight,
            "adverse_inflight_pct": round(adv_inflight / max(n_fills, 1) * 100.0, 1),
            "stale_quote_capture_pct": round(stale_cap / max(n_fills, 1) * 100.0, 1),
            "cancel_on_fade_total": cancel_fades,
            "merge_count": n_merged,
            "merge_rate_pct": round(n_merged / max(n_fills, 1) * 100.0, 1),
            "ev_c_per_sh": round(ev_c_sh, 2),
            "roi_pct": round(roi_pct, 2),
            "total_pnl_usdc": round(tot_pnl, 2),
            "sharpe_per_trade": round(sh_trade, 3),
            "max_dd_usdc": round(max_drawdown(np.array(pnls, dtype=float)), 2) if pnls else 0.0,
        }

    results: dict[str, Any] = {
        "n_real_1s_preopen_windows": len(pre_paths),
        "delta_thresh_bps": 3.0,
        "cancel_thresh_bps": 1.0,
        "scenario_a_fast_mm_0s_pure_informed": [],
        "scenario_b_fast_mm_0s_mixed_retail": [],
        "scenario_c_lag1s_mm_mixed_retail": [],
    }

    for sc_name, r_prob, mm_l in (
        ("scenario_a_fast_mm_0s_pure_informed", 0.0, 0.0),
        ("scenario_b_fast_mm_0s_mixed_retail", 0.025, 0.0),
        ("scenario_c_lag1s_mm_mixed_retail", 0.025, 1.0),
    ):
        sc_rows: list[dict[str, Any]] = []
        for el, cl in ((0.0, 0.0), (1.0, 1.0)):
            row = _run_config(
                entry_lat=el,
                cancel_lat=cl,
                merge_enabled=False,
                cancel_on_fade=False,
                retail_prob_per_step=r_prob,
                mm_lag_sec=mm_l,
            )
            row["variant"] = f"Naive_NoCancel_lat({el},{cl})"
            sc_rows.append(row)

        for merge_flag in (False, True):
            tag = "ModB_CancelFade_Merge98" if merge_flag else "ModB_CancelFade_Hold"
            for el, cl in LATENCY_SWEEP:
                row = _run_config(
                    entry_lat=el,
                    cancel_lat=cl,
                    merge_enabled=merge_flag,
                    cancel_on_fade=True,
                    retail_prob_per_step=r_prob,
                    mm_lag_sec=mm_l,
                )
                row["variant"] = f"{tag}_lat({el},{cl})"
                sc_rows.append(row)
        results[sc_name] = sc_rows

    return results


# ---------------------------------------------------------------------------
# Q2: Upgrade #1 — Upgrading PreOpen-5m-MR (-70s..-65s)
# ---------------------------------------------------------------------------


def analyze_upgrade1_preopen_mr(
    data_dir: Path,
    windows_5m: list[RealWindow],
) -> dict[str, Any]:
    """Test (-45s..-5s) TWAP semi-lock confirmation / rescue / merge overlay on PreOpen-5m-MR."""
    # Part A: 2-Year 1m BTC dataset (211k 5m windows, Train vs Strict OOS)
    btc = (
        pd.read_parquet(data_dir / "btc_1m.parquet").sort_values("open_time").reset_index(drop=True)
    )
    ts_sec = (btc["open_time"].astype("int64") // 10**9).to_numpy()
    dt_diff = np.diff(ts_sec, prepend=ts_sec[0] - 60)
    o = btc["open"].to_numpy(dtype=np.float64)
    h = btc["high"].to_numpy(dtype=np.float64)
    lo = btc["low"].to_numpy(dtype=np.float64)
    c = btc["close"].to_numpy(dtype=np.float64)
    twap4 = 0.25 * (o + h + lo + c)

    bad = (dt_diff != 60).astype(np.int64)
    bad_cs = np.concatenate([[0], np.cumsum(bad)])
    idx_all = np.where(ts_sec % 300 == 0)[0]
    idx = idx_all[(idx_all >= 250) & (idx_all + 4 < len(btc))]
    idx = idx[(bad_cs[idx + 5] - bad_cs[idx - 249]) == 0]

    times = btc["open_time"].iloc[idx].reset_index(drop=True)
    oos_mask = (times >= OOS_SPLIT_UTC).to_numpy()
    days = times.dt.strftime("%Y-%m-%d").to_numpy()

    # Exact MR_Price4 at ref = idx - 2 (strictly pre-TWAP, t_rel = -60s)
    lr1 = np.zeros(len(c), dtype=np.float64)
    lr1[1:] = np.log(c[1:] / c[:-1])
    lr1_sq_cs = np.concatenate([[0.0], np.cumsum(lr1 * lr1)])
    ref = idx - 2
    rv60 = np.maximum(np.sqrt((lr1_sq_cs[ref + 1] - lr1_sq_cs[ref - 59]) / 60.0) * 1e4, 0.5)

    r_0_5 = np.log(c[ref] / c[ref - 5]) * 1e4 / (rv60 * math.sqrt(5.0))
    r_5_15 = np.log(c[ref - 5] / c[ref - 15]) * 1e4 / (rv60 * math.sqrt(10.0))
    r_15_60 = np.log(c[ref - 15] / c[ref - 60]) * 1e4 / (rv60 * math.sqrt(45.0))
    r_60_240 = np.log(c[ref - 60] / c[ref - 240]) * 1e4 / (rv60 * math.sqrt(180.0))

    # Frozen Train stats matching src/poly_mm/preopen_mr_5m.py exactly
    z0 = np.clip((r_0_5 - (-0.0002)) / 1.0230, -5.0, 5.0)
    z1 = np.clip((r_5_15 - 0.0015) / 0.9907, -5.0, 5.0)
    z2 = np.clip((r_15_60 - 0.0160) / 0.9114, -5.0, 5.0)
    z3 = np.clip((r_60_240 - 0.0506) / 1.0140, -5.0, 5.0)
    score_p4 = -(0.30 * z0 + 0.30 * z1 + 0.30 * z2 + 0.10 * z3)

    # Opening 60s TWAP semi-lock head-start at T0: bar (idx - 1) is [T0 - 60s, T0]
    k_open = twap4[idx - 1]
    s_t0 = c[idx - 1]
    delta_t0_bps = ((s_t0 - k_open) / k_open) * 1e4
    y_twap = (twap4[idx + 4] >= k_open).astype(np.float64)

    # Fair P_0(T0) at window open using exact 60s TWAP variance (eff_tau = 260s)
    sigma_1s_arr = (rv60 / 1e4) / math.sqrt(60.0)
    p0_up_arr = np.array(
        [
            preopen_twap_fair_prob_up(float(s_t0[k]), float(k_open[k]), 0.0, float(sigma_1s_arr[k]))
            for k in range(len(idx))
        ],
        dtype=np.float64,
    )

    # Restrict to Strict OOS P05/P95 triggers (|score_p4| >= 0.87)
    entry_cost = 0.505 + taker_fee(0.505)  # 51.75c exact all-in cost
    trig_oos = oos_mask & (np.abs(score_p4) >= 0.87)
    side_up = score_p4[trig_oos] > 0.0
    won = np.where(side_up, y_twap[trig_oos], 1.0 - y_twap[trig_oos])
    d_aligned = np.where(side_up, delta_t0_bps[trig_oos], -delta_t0_bps[trig_oos])
    p0_fav = np.where(side_up, p0_up_arr[trig_oos], 1.0 - p0_up_arr[trig_oos])
    days_trig = days[trig_oos]

    # Conditional breakdown by aligned delta_T0 bucket
    buckets: list[dict[str, Any]] = []
    for label, lo_b, hi_b in (
        ("Strongly Opposed (<-10 bps)", -1e9, -10.0),
        ("Mildly Opposed [-10, -3)", -10.0, -3.0),
        ("Neutral [-3, +3]", -3.0, 3.0),
        ("Mildly Confirmed (+3, +10]", 3.0, 10.0),
        ("Strongly Confirmed (>+10 bps)", 10.0, 1e9),
    ):
        m = (d_aligned >= lo_b) & (d_aligned < hi_b)
        n_b = int(m.sum())
        if n_b == 0:
            continue
        wr_b = float(won[m].mean() * 100.0)
        ev_hold_c = (float(won[m].mean()) - entry_cost) * 100.0
        # If we rescue-hedge (buy opponent at T0): opp_ask ≈ (1 - p0_fav) + 0.005 + fee
        opp_ask = np.clip((1.0 - p0_fav[m]) + 0.005, 0.02, 0.98)
        opp_eff = opp_ask + TAKER_THETA * opp_ask * (1.0 - opp_ask)
        ev_hedge_c = float(np.mean(1.0 - entry_cost - opp_eff) * 100.0)
        # Incremental value of hedging vs holding: (1 - opp_eff) - won_i
        delta_hedge_vs_hold_c = ev_hedge_c - ev_hold_c
        buckets.append(
            {
                "bucket": label,
                "n": n_b,
                "pct_of_triggers": round(n_b / len(won) * 100.0, 1),
                "avg_p0_fav": round(float(p0_fav[m].mean()), 4),
                "actual_wr_pct": round(wr_b, 2),
                "ev_hold_c": round(ev_hold_c, 2),
                "ev_t0_taker_hedge_c": round(ev_hedge_c, 2),
                "hedge_minus_hold_c": round(delta_hedge_vs_hold_c, 2),
            }
        )

    # Compare concrete full-strategy overlays on Strict OOS (n ~ 9,393)
    pnl_base = won - entry_cost
    t_base, sh_base, posd_base = daily_sharpe_and_t(days_trig, pnl_base)
    overlays_2yr: list[dict[str, Any]] = [
        {
            "overlay": "Baseline_PreOpenMR_Hold",
            "n": int(len(won)),
            "act_rate_pct": 0.0,
            "ev_c_sh": round(float(pnl_base.mean() * 100.0), 2),
            "daily_t": round(t_base, 2),
            "ann_sharpe": round(sh_base, 2),
            "max_dd_sh": round(max_drawdown(pnl_base), 2),
            "pos_days_pct": round(posd_base, 1),
        }
    ]

    # (1) Rescue Cut when opposing delta_T0 <= -X bps (buy opponent @ T0 taker or maker)
    for thr in (5.0, 10.0, 15.0):
        opp_ask = np.clip((1.0 - p0_fav) + 0.005, 0.02, 0.98)
        opp_eff = opp_ask + TAKER_THETA * opp_ask * (1.0 - opp_ask)
        cut_m = d_aligned <= -thr
        pnl_cut = np.where(cut_m, 1.0 - entry_cost - opp_eff, pnl_base)
        t_c, sh_c, pd_c = daily_sharpe_and_t(days_trig, pnl_cut)
        overlays_2yr.append(
            {
                "overlay": f"Rescue_TakerCut_opp_gt_{int(thr)}bps",
                "n": int(len(won)),
                "act_rate_pct": round(float(cut_m.mean() * 100.0), 1),
                "ev_c_sh": round(float(pnl_cut.mean() * 100.0), 2),
                "daily_t": round(t_c, 2),
                "ann_sharpe": round(sh_c, 2),
                "max_dd_sh": round(max_drawdown(pnl_cut), 2),
                "pos_days_pct": round(pd_c, 1),
            }
        )

    # (2) Early Merge Lock at T0 when CONFIRMED and combined cost < 0.98
    opp_ask_all = np.clip((1.0 - p0_fav) + 0.005, 0.02, 0.98)
    opp_eff_all = opp_ask_all + TAKER_THETA * opp_ask_all * (1.0 - opp_ask_all)
    merge_t0_m = (entry_cost + opp_eff_all) < 0.98
    pnl_m_t0 = np.where(merge_t0_m, 1.0 - entry_cost - opp_eff_all, pnl_base)
    t_m, sh_m, pd_m = daily_sharpe_and_t(days_trig, pnl_m_t0)
    overlays_2yr.append(
        {
            "overlay": "Confirm_T0_TakerMerge_lt98",
            "n": int(len(won)),
            "act_rate_pct": round(float(merge_t0_m.mean() * 100.0), 1),
            "ev_c_sh": round(float(pnl_m_t0.mean() * 100.0), 2),
            "daily_t": round(t_m, 2),
            "ann_sharpe": round(sh_m, 2),
            "max_dd_sh": round(max_drawdown(pnl_m_t0), 2),
            "pos_days_pct": round(pd_m, 1),
        }
    )

    # (3) Confirmation Pyramid (+1x clip at T0 when aligned >= +X bps, paying p0_fav + 0.5c + fee)
    for thr in (5.0, 10.0):
        fav_ask = np.clip(p0_fav + 0.005, 0.02, 0.98)
        fav_eff = fav_ask + TAKER_THETA * fav_ask * (1.0 - fav_ask)
        add_m = d_aligned >= thr
        pnl_add = np.where(add_m, pnl_base + (won - fav_eff), pnl_base)
        # Per-share EV normalized by average shares deployed
        avg_sh = float(1.0 + add_m.mean())
        t_a, sh_a, pd_a = daily_sharpe_and_t(days_trig, pnl_add)
        overlays_2yr.append(
            {
                "overlay": f"Confirm_T0_Pyramid_ge_{int(thr)}bps",
                "n": int(len(won)),
                "act_rate_pct": round(float(add_m.mean() * 100.0), 1),
                "ev_c_sh": round(float(pnl_add.mean() / avg_sh * 100.0), 2),
                "daily_t": round(t_a, 2),
                "ann_sharpe": round(sh_a, 2),
                "max_dd_sh": round(max_drawdown(pnl_add), 2),
                "pos_days_pct": round(pd_a, 1),
            }
        )

    # Part B: Real Polymarket 5m Tape Replay (scored windows with real 1s CLOB books)
    real_replay: dict[str, Any] = {}
    for tier_name, thr_mr in (("P05_P95_0.87", 0.87), ("D10_D90_0.65", 0.65)):
        elig = [
            w
            for w in windows_5m
            if w.mr_score_price4 is not None
            and abs(w.mr_score_price4) >= thr_mr
            and w.delta_t0_bps is not None
            and w.ticks
        ]
        hold_pnls: list[float] = []
        cut5_pnls: list[float] = []
        cut10_pnls: list[float] = []
        merge98_t0_pnls: list[float] = []
        n_cut5 = n_cut10 = n_m98 = 0
        for w in elig:
            side: Outcome = "Up" if (w.mr_score_price4 or 0.0) > 0 else "Down"
            win_i = 1.0 if side == w.winner else 0.0
            d_al = (w.delta_t0_bps or 0.0) if side == "Up" else -(w.delta_t0_bps or 0.0)
            p_hold = win_i - entry_cost
            hold_pnls.append(p_hold)

            # First real opening tick (t_rel <= 5s) opponent ask
            tk0 = next((tk for tk in w.ticks if tk.t_rel <= 5.0), w.ticks[0])
            opp_ask0 = tk0.dn_ask if side == "Up" else tk0.up_ask
            opp_eff0 = effective_taker_price(opp_ask0, TAKER_THETA) if 0.0 < opp_ask0 < 1.0 else 1.0

            if d_al <= -5.0 and opp_eff0 < 1.0:
                cut5_pnls.append(1.0 - entry_cost - opp_eff0)
                n_cut5 += 1
            else:
                cut5_pnls.append(p_hold)

            if d_al <= -10.0 and opp_eff0 < 1.0:
                cut10_pnls.append(1.0 - entry_cost - opp_eff0)
                n_cut10 += 1
            else:
                cut10_pnls.append(p_hold)

            if entry_cost + opp_eff0 < 0.98:
                merge98_t0_pnls.append(1.0 - entry_cost - opp_eff0)
                n_m98 += 1
            else:
                merge98_t0_pnls.append(p_hold)

        real_replay[tier_name] = {
            "n": len(elig),
            "hold_wr_pct": round(float(np.mean([p > 0 for p in hold_pnls]) * 100.0), 2)
            if elig
            else 0.0,
            "hold_ev_c": round(float(np.mean(hold_pnls) * 100.0), 2) if elig else 0.0,
            "cut5_n": n_cut5,
            "cut5_ev_c": round(float(np.mean(cut5_pnls) * 100.0), 2) if elig else 0.0,
            "cut10_n": n_cut10,
            "cut10_ev_c": round(float(np.mean(cut10_pnls) * 100.0), 2) if elig else 0.0,
            "t0_merge98_n": n_m98,
            "t0_merge98_ev_c": round(float(np.mean(merge98_t0_pnls) * 100.0), 2) if elig else 0.0,
        }

    return {
        "oos_n_windows_total": int(oos_mask.sum()),
        "oos_n_p05_p95_triggers": int(len(won)),
        "two_year_oos_delta_buckets": buckets,
        "two_year_oos_overlays": overlays_2yr,
        "real_polymarket_replay": real_replay,
    }


# ---------------------------------------------------------------------------
# Q3: Upgrade #2 — Live Pure-5m-L1+L0 & Pure-15m-FLB + Causal delta_T0 Filter
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrancheTrade:
    window_id: str
    session: str
    tranche: str
    side: Outcome
    entry_t_rel: float
    entry_px: float
    entry_eff_px: float
    shares: float
    won: bool
    exit_mode: str  # "HOLD", "TP_LOCK", "MERGE_MAKER", "MERGE_TAKER"
    exit_t_rel: float
    opp_px: float | None
    pnl_usdc: float
    cost_usdc: float
    delta_t0_aligned: float | None
    flipped_after_entry: bool


def _simulate_tranche_on_window(
    w: RealWindow,
    *,
    tranche_name: str,
    start_sec: float,
    end_sec: float,
    min_px: float,
    max_px: float,
    max_spread: float,
    min_hold_sec: float,
    max_lead_flips: int,
    max_whipsaw: int | None,
    shares: float,
    slip_cap: float,
    latency_sec: float,
    exit_policy: Literal[
        "hold", "tp04", "merge98_maker", "merge98_taker", "merge95_maker", "merge92_maker"
    ],
    tp_min_tau: float,
    delta_filter_mode: Literal["none", "aligned_only", "block_opposed", "boost_aligned"] = "none",
    delta_filter_bps: float = 0.0,
    boost_mult: float = 1.5,
) -> TrancheTrade | None:
    """Strictly causal simulator matching PurePolyStateMachine live taker_fak mechanics."""
    tks = w.ticks
    n_t = len(tks)
    hold_side: Outcome | None = None
    hold_since: float | None = None
    entry_idx: int | None = None
    entry_side: Outcome | None = None
    entry_px = 0.0
    entry_cap = 0.0
    eff_shares = shares

    for i, tk in enumerate(tks):
        # Update causal lead-hold tracker
        fav_now: Outcome = "Up" if tk.up_bid >= tk.dn_bid else "Down"
        fav_ask = tk.up_ask if fav_now == "Up" else tk.dn_ask
        if fav_ask >= min_px - 1e-9:
            if hold_side != fav_now or hold_since is None:
                hold_side, hold_since = fav_now, tk.t_rel
        else:
            hold_side, hold_since = None, None

        if tk.t_rel < start_sec - 1e-9 or tk.t_rel > end_sec + 1e-9:
            continue
        if tk.mid_up is None:
            continue
        if tk.lead_flips > max_lead_flips:
            continue
        if max_whipsaw is not None and tk.whipsaw_crosses_30s > max_whipsaw:
            continue
        if tk.up_bid > 0 and tk.dn_ask > 0 and abs(tk.up_bid + tk.dn_ask - 1.0) >= 0.015:
            continue

        side: Outcome = "Up" if tk.mid_up >= 0.50 else "Down"
        sb_bid, sb_ask = (tk.up_bid, tk.up_ask) if side == "Up" else (tk.dn_bid, tk.dn_ask)
        if sb_bid <= 0 or sb_ask <= 0 or sb_ask >= 0.99:
            continue
        if sb_ask - sb_bid > max_spread + 1e-9:
            continue
        if sb_ask < min_px - 1e-9 or sb_ask > max_px + 1e-9:
            continue
        held = (tk.t_rel - hold_since) if (hold_side == side and hold_since is not None) else 0.0
        if min_hold_sec > 0.0 and held < min_hold_sec - 1e-9:
            continue

        # Causal T0 TWAP head-start filter (strictly known at t_rel = 0s!)
        d_al = (
            (w.delta_t0_bps if side == "Up" else -w.delta_t0_bps)
            if w.delta_t0_bps is not None
            else None
        )
        if delta_filter_mode == "aligned_only":
            if d_al is not None and d_al < delta_filter_bps - 1e-9:
                continue
        elif delta_filter_mode == "block_opposed":
            if d_al is not None and d_al < -delta_filter_bps - 1e-9:
                continue
        elif delta_filter_mode == "boost_aligned":
            if d_al is not None and d_al >= delta_filter_bps - 1e-9:
                eff_shares = shares * boost_mult

        # Causal Capped-FAK execution at t_rel + latency_sec
        cap = min(0.99, round(math.ceil((sb_ask + slip_cap) / 0.01 - 1e-9) * 0.01, 4))
        exec_t = tk.t_rel + latency_sec
        fill_i = i
        if latency_sec > 0.0:
            while fill_i < n_t and tks[fill_i].t_rel < exec_t - 1e-9:
                fill_i += 1
            if fill_i >= n_t:
                break
        ftk = tks[fill_i]
        f_ask = ftk.up_ask if side == "Up" else ftk.dn_ask
        if f_ask <= 0.0 or f_ask > cap + 1e-9:
            continue

        entry_idx = fill_i
        entry_side = side
        entry_px = f_ask
        entry_cap = cap
        _ = entry_cap
        break

    if entry_idx is None or entry_side is None:
        return None

    eff_px = effective_taker_price(entry_px, TAKER_THETA)
    d_al_final = (
        (w.delta_t0_bps if entry_side == "Up" else -w.delta_t0_bps)
        if w.delta_t0_bps is not None
        else None
    )
    dur_sec = float(w.interval_mins * 60)

    # Check whether lead flipped against us post-entry
    flipped = False
    for j in range(entry_idx + 1, n_t):
        m = tks[j].mid_up
        if m is not None:
            if (entry_side == "Up" and m <= 0.46) or (entry_side == "Down" and m >= 0.54):
                flipped = True
                break

    # Exit policy simulation (strictly causal after entry_idx)
    exit_mode = "HOLD"
    exit_t = dur_sec
    opp_px: float | None = None
    pnl_usdc = eff_shares * ((1.0 if entry_side == w.winner else 0.0) - eff_px)
    cost_usdc = eff_shares * eff_px

    if exit_policy == "tp04":
        # Live TP_LOCK @ 0.04 Maker bid on opponent (with realistic latency_sec order arrival)
        order_px: float | None = None
        order_active_t = 0.0
        for j in range(entry_idx + 1, n_t):
            tk = tks[j]
            if tk.tau < tp_min_tau:
                break
            ob_b, ob_a = (tk.dn_bid, tk.dn_ask) if entry_side == "Up" else (tk.up_bid, tk.up_ask)
            if order_px is not None and tk.t_rel >= order_active_t - 1e-9:
                if 0.0 < ob_a <= order_px + 1e-9:
                    exit_mode = "TP_LOCK"
                    exit_t = tk.t_rel
                    opp_px = order_px
                    pnl_usdc = eff_shares * (1.0 - eff_px - order_px)
                    cost_usdc = eff_shares * (eff_px + order_px)
                    break
            peg = (
                min(
                    math.floor(ob_b / 0.01 + 1e-9),
                    math.floor((ob_a - 0.01) / 0.01 + 1e-9),
                )
                * 0.01
            )
            tp_cap = min(0.04, 1.0 - eff_px - 0.03)
            if order_px is None and ob_b > 0 and ob_a > 0.01 and 0.01 <= peg <= tp_cap + 1e-9:
                order_px = round(peg, 2)
                order_active_t = tk.t_rel + latency_sec

    elif exit_policy in ("merge98_maker", "merge95_maker", "merge92_maker"):
        comb_cap = {"merge98_maker": 0.98, "merge95_maker": 0.95, "merge92_maker": 0.92}[
            exit_policy
        ]
        max_opp_bid = round_down_tick(comb_cap - eff_px - 1e-6, 0.01)
        if max_opp_bid >= 0.01:
            # Passive Maker bid posted immediately at t_entry + latency_sec (capped post-only)
            order_px = None
            order_active_t = 0.0
            for j in range(entry_idx + 1, n_t):
                tk = tks[j]
                if tk.tau < tp_min_tau:
                    break
                ob_b, ob_a = (
                    (tk.dn_bid, tk.dn_ask) if entry_side == "Up" else (tk.up_bid, tk.up_ask)
                )
                if order_px is not None and tk.t_rel >= order_active_t - 1e-9:
                    if 0.0 < ob_a <= order_px + 1e-9:
                        exit_mode = exit_policy.upper()
                        exit_t = tk.t_rel
                        opp_px = order_px
                        pnl_usdc = eff_shares * (1.0 - eff_px - order_px)
                        cost_usdc = eff_shares * (eff_px + order_px)
                        break
                if order_px is None and ob_a > 0.01:
                    # Strictly post-only: <= ob_a - 0.01 and <= max_opp_bid
                    po_px = min(max_opp_bid, round_down_tick(ob_a - 0.01, 0.01))
                    if po_px >= 0.01:
                        order_px = round(po_px, 2)
                        order_active_t = tk.t_rel + latency_sec

    elif exit_policy == "merge98_taker":
        for j in range(entry_idx + 1, n_t):
            tk = tks[j]
            if tk.tau < tp_min_tau:
                break
            ob_a = tk.dn_ask if entry_side == "Up" else tk.up_ask
            if 0.0 < ob_a < 1.0:
                eff_opp = effective_taker_price(ob_a, TAKER_THETA)
                if eff_px + eff_opp < 0.98 - 1e-9:
                    # Execute after latency_sec
                    exec_t = tk.t_rel + latency_sec
                    fj = j
                    while fj < n_t and tks[fj].t_rel < exec_t - 1e-9:
                        fj += 1
                    if fj >= n_t:
                        break
                    fa = tks[fj].dn_ask if entry_side == "Up" else tks[fj].up_ask
                    if 0.0 < fa < 1.0:
                        eff_fa = effective_taker_price(fa, TAKER_THETA)
                        if eff_px + eff_fa < 0.98 - 1e-9:
                            exit_mode = "MERGE98_TAKER"
                            exit_t = tks[fj].t_rel
                            opp_px = eff_fa
                            pnl_usdc = eff_shares * (1.0 - eff_px - eff_fa)
                            cost_usdc = eff_shares * (eff_px + eff_fa)
                            break

    return TrancheTrade(
        window_id=w.window_id,
        session=w.session,
        tranche=tranche_name,
        side=entry_side,
        entry_t_rel=tks[entry_idx].t_rel,
        entry_px=entry_px,
        entry_eff_px=eff_px,
        shares=eff_shares,
        won=(entry_side == w.winner),
        exit_mode=exit_mode,
        exit_t_rel=exit_t,
        opp_px=opp_px,
        pnl_usdc=pnl_usdc,
        cost_usdc=cost_usdc,
        delta_t0_aligned=d_al_final,
        flipped_after_entry=flipped,
    )


def _summarize_trades(
    trades: list[TrancheTrade],
    sessions: tuple[str, ...],
    duration_sec: float,
) -> dict[str, Any]:
    if not trades:
        return {"n": 0, "roi_pct": 0.0, "pnl_usdc": 0.0}
    pnls = np.array([t.pnl_usdc for t in trades], dtype=float)
    costs = np.array([t.cost_usdc for t in trades], dtype=float)
    shares_arr = np.array([t.shares for t in trades], dtype=float)
    tot_pnl = float(pnls.sum())
    tot_cost = float(costs.sum())
    roi = tot_pnl / tot_cost * 100.0 if tot_cost > 0 else 0.0
    ev_c = tot_pnl / float(shares_arr.sum()) * 100.0
    wr = float(np.mean([t.won for t in trades]) * 100.0)
    sh = (
        float(np.mean(pnls) / np.std(pnls, ddof=1) * math.sqrt(len(pnls)))
        if len(pnls) >= 3 and np.std(pnls, ddof=1) > 1e-12
        else 0.0
    )
    dd = max_drawdown(pnls)
    hold_secs = [max(1.0, t.exit_t_rel - t.entry_t_rel) for t in trades]
    avg_hold = float(np.mean(hold_secs))
    lock_rate = float(np.mean([t.exit_mode != "HOLD" for t in trades]) * 100.0)

    sess_roi: dict[str, float] = {}
    pos_sess = 0
    for s in sessions:
        st = [t for t in trades if t.session == s]
        sc = sum(t.cost_usdc for t in st)
        sp = sum(t.pnl_usdc for t in st)
        sr = (sp / sc * 100.0) if sc > 0 else 0.0
        sess_roi[s] = round(sr, 2)
        if sp > 0.0:
            pos_sess += 1

    return {
        "n": len(trades),
        "wr_pct": round(wr, 2),
        "avg_entry_px": round(float(np.mean([t.entry_px for t in trades])), 4),
        "ev_c_sh": round(ev_c, 2),
        "roi_pct": round(roi, 2),
        "pnl_usdc": round(tot_pnl, 2),
        "sharpe_t": round(sh, 2),
        "max_dd_usdc": round(dd, 2),
        "lock_rate_pct": round(lock_rate, 1),
        "avg_hold_sec": round(avg_hold, 1),
        "turnover_mult": round(duration_sec / max(avg_hold, 1.0), 2),
        "pos_sessions": f"{pos_sess}/{len(sessions)}",
        "session_roi": sess_roi,
    }


def _paired_bootstrap_delta(
    windows: list[RealWindow],
    base_by_win: dict[str, tuple[float, float]],
    cand_by_win: dict[str, tuple[float, float]],
    n_boot: int = 5000,
) -> dict[str, float]:
    """Paired window-level bootstrap for ΔROI (cand - base) and ΔPnL."""
    rng = np.random.default_rng(12345)
    wids = [w.window_id for w in windows]
    b_pnl = np.array([base_by_win.get(wid, (0.0, 0.0))[0] for wid in wids], dtype=float)
    b_cost = np.array([base_by_win.get(wid, (0.0, 0.0))[1] for wid in wids], dtype=float)
    c_pnl = np.array([cand_by_win.get(wid, (0.0, 0.0))[0] for wid in wids], dtype=float)
    c_cost = np.array([cand_by_win.get(wid, (0.0, 0.0))[1] for wid in wids], dtype=float)

    n = len(wids)
    idx = rng.integers(0, n, size=(n_boot, n))
    bp = b_pnl[idx].sum(axis=1)
    bc = np.maximum(b_cost[idx].sum(axis=1), 1e-9)
    cp = c_pnl[idx].sum(axis=1)
    cc = np.maximum(c_cost[idx].sum(axis=1), 1e-9)

    d_roi = (cp / cc - bp / bc) * 100.0
    d_pnl = cp - bp
    return {
        "delta_roi_pct": round(
            float(
                (c_pnl.sum() / max(c_cost.sum(), 1e-9) - b_pnl.sum() / max(b_cost.sum(), 1e-9))
                * 100.0
            ),
            2,
        ),
        "p_roi_gt_base": round(float((d_roi > 0.0).mean() * 100.0), 1),
        "roi_ci95_lo": round(float(np.percentile(d_roi, 2.5)), 2),
        "roi_ci95_hi": round(float(np.percentile(d_roi, 97.5)), 2),
        "delta_pnl_usdc": round(float(c_pnl.sum() - b_pnl.sum()), 2),
        "p_pnl_gt_base": round(float((d_pnl > 0.0).mean() * 100.0), 1),
    }


def analyze_upgrade2_live_strategies(
    windows_5m: list[RealWindow],
    windows_15m: list[RealWindow],
    data_dir: Path,
) -> dict[str, Any]:
    """Run causal delta_T0 ablations on Pure-5m-L1+L0 (n=460) and Pure-15m-FLB."""
    # --- A. BTC 5m Pure-5m-L1+L0 (460 windows, @(2,3)s realistic latency) ---
    lat_5m = 2.0

    def _run_5m_portfolio(
        l1_filter_mode: Literal["none", "aligned_only", "block_opposed", "boost_aligned"] = "none",
        l1_filter_bps: float = 0.0,
        l1_exit: Literal[
            "hold", "tp04", "merge98_maker", "merge98_taker", "merge95_maker", "merge92_maker"
        ] = "tp04",
    ) -> tuple[list[TrancheTrade], list[TrancheTrade], dict[str, tuple[float, float]]]:
        l1_trades: list[TrancheTrade] = []
        all_trades: list[TrancheTrade] = []
        by_win: dict[str, tuple[float, float]] = {}

        for w in windows_5m:
            t_l1 = _simulate_tranche_on_window(
                w,
                tranche_name="L1",
                start_sec=15.0,
                end_sec=120.0,
                min_px=0.75,
                max_px=0.85,
                max_spread=0.02,
                min_hold_sec=5.0,
                max_lead_flips=0,
                max_whipsaw=0,
                shares=5.0,
                slip_cap=0.04,
                latency_sec=lat_5m,
                exit_policy=l1_exit,
                tp_min_tau=25.0,
                delta_filter_mode=l1_filter_mode,
                delta_filter_bps=l1_filter_bps,
            )
            t_l0 = _simulate_tranche_on_window(
                w,
                tranche_name="L0",
                start_sec=120.0,
                end_sec=240.0,
                min_px=0.88,
                max_px=0.96,
                max_spread=0.03,
                min_hold_sec=0.0,
                max_lead_flips=1,
                max_whipsaw=0,
                shares=5.0,
                slip_cap=0.04,
                latency_sec=lat_5m,
                exit_policy="tp04",
                tp_min_tau=25.0,
            )
            # In live Pure-5m-L1+L0, if L1 already filled, L0 only pyramids on SAME side
            if t_l1 is not None and t_l0 is not None and t_l0.side != t_l1.side:
                t_l0 = None

            wp = 0.0
            wc = 0.0
            if t_l1 is not None:
                l1_trades.append(t_l1)
                all_trades.append(t_l1)
                wp += t_l1.pnl_usdc
                wc += t_l1.cost_usdc
            if t_l0 is not None:
                all_trades.append(t_l0)
                wp += t_l0.pnl_usdc
                wc += t_l0.cost_usdc
            if wc > 0:
                by_win[w.window_id] = (wp, wc)
        return l1_trades, all_trades, by_win

    base_l1, base_all, base_by_win = _run_5m_portfolio("none", 0.0)
    base_l1_by_win = {t.window_id: (t.pnl_usdc, t.cost_usdc) for t in base_l1}

    # Stratified head-start persistence table for Early L1 breakouts
    l1_strata: list[dict[str, Any]] = []
    for label, lo_b, hi_b in (
        ("Opposed (<-8 bps)", -1e9, -8.0),
        ("Mildly Opposed [-8, -3)", -8.0, -3.0),
        ("Neutral [-3, +3]", -3.0, 3.0),
        ("Mildly Aligned (+3, +8]", 3.0, 8.0),
        ("Strongly Aligned (>+8 bps)", 8.0, 1e9),
    ):
        sub = [
            t
            for t in base_l1
            if t.delta_t0_aligned is not None and lo_b <= t.delta_t0_aligned < hi_b
        ]
        if not sub:
            continue
        tot_p = sum(t.pnl_usdc for t in sub)
        tot_c = sum(t.cost_usdc for t in sub)
        l1_strata.append(
            {
                "bucket": label,
                "n": len(sub),
                "wr_pct": round(float(np.mean([t.won for t in sub]) * 100.0), 2),
                "flip_rate_pct": round(
                    float(np.mean([t.flipped_after_entry for t in sub]) * 100.0), 1
                ),
                "avg_px": round(float(np.mean([t.entry_px for t in sub])), 4),
                "ev_c_sh": round(tot_p / sum(t.shares for t in sub) * 100.0, 2),
                "roi_pct": round(tot_p / tot_c * 100.0, 2),
            }
        )
    no_spot_sub = [t for t in base_l1 if t.delta_t0_aligned is None]
    if no_spot_sub:
        l1_strata.append(
            {
                "bucket": "No Spot Data (Pass-through)",
                "n": len(no_spot_sub),
                "wr_pct": round(float(np.mean([t.won for t in no_spot_sub]) * 100.0), 2),
                "flip_rate_pct": round(
                    float(np.mean([t.flipped_after_entry for t in no_spot_sub]) * 100.0), 1
                ),
                "avg_px": round(float(np.mean([t.entry_px for t in no_spot_sub])), 4),
                "ev_c_sh": round(
                    sum(t.pnl_usdc for t in no_spot_sub)
                    / sum(t.shares for t in no_spot_sub)
                    * 100.0,
                    2,
                ),
                "roi_pct": round(
                    sum(t.pnl_usdc for t in no_spot_sub)
                    / sum(t.cost_usdc for t in no_spot_sub)
                    * 100.0,
                    2,
                ),
            }
        )

    ablations_5m: list[dict[str, Any]] = [
        {
            "name": "Baseline_ZeroBinance_L1_only",
            "l1_metrics": _summarize_trades(base_l1, SESSIONS_5M, 300.0),
            "port_metrics": _summarize_trades(base_all, SESSIONS_5M, 300.0),
            "boot_l1_vs_base": {"delta_roi_pct": 0.0, "p_roi_gt_base": 50.0},
            "boot_port_vs_base": {"delta_roi_pct": 0.0, "p_roi_gt_base": 50.0},
        }
    ]

    for name, fmode, fbps in (
        ("L1_StrictAligned_ge_0bps", "aligned_only", 0.0),
        ("L1_StrictAligned_ge_3bps", "aligned_only", 3.0),
        ("L1_BlockOpposed_gt_3bps", "block_opposed", 3.0),
        ("L1_BlockOpposed_gt_5bps", "block_opposed", 5.0),
        ("L1_BlockOpposed_gt_8bps", "block_opposed", 8.0),
        ("L1_BlockOpposed_gt_10bps", "block_opposed", 10.0),
        ("L1_Boost1.5x_Aligned_ge_5bps", "boost_aligned", 5.0),
        ("L1_Boost1.5x_Aligned_ge_8bps", "boost_aligned", 8.0),
    ):
        cl1, call, c_by_win = _run_5m_portfolio(fmode, fbps)
        cl1_by_win = {t.window_id: (t.pnl_usdc, t.cost_usdc) for t in cl1}
        ablations_5m.append(
            {
                "name": name,
                "l1_metrics": _summarize_trades(cl1, SESSIONS_5M, 300.0),
                "port_metrics": _summarize_trades(call, SESSIONS_5M, 300.0),
                "boot_l1_vs_base": _paired_bootstrap_delta(windows_5m, base_l1_by_win, cl1_by_win),
                "boot_port_vs_base": _paired_bootstrap_delta(windows_5m, base_by_win, c_by_win),
            }
        )

    # --- B. BTC 15m Pure-15m-FLB (real Polymarket 15m windows + 2-year persistence check) ---
    sess_15m = ("Nov28_29_AM", "Nov29_PM", "Nov30", "Dec7")

    def _run_15m(
        fmode: Literal["none", "aligned_only", "block_opposed", "boost_aligned"] = "none",
        fbps: float = 0.0,
    ) -> tuple[list[TrancheTrade], dict[str, tuple[float, float]]]:
        trades: list[TrancheTrade] = []
        by_w: dict[str, tuple[float, float]] = {}
        for w in windows_15m:
            tr = _simulate_tranche_on_window(
                w,
                tranche_name="Pure15m",
                start_sec=240.0,
                end_sec=780.0,
                min_px=0.85,
                max_px=0.96,
                max_spread=0.04,
                min_hold_sec=15.0,
                max_lead_flips=1,
                max_whipsaw=None,
                shares=14.0,
                slip_cap=0.04,
                latency_sec=2.0,
                exit_policy="tp04",
                tp_min_tau=90.0,
                delta_filter_mode=fmode,
                delta_filter_bps=fbps,
            )
            if tr is not None:
                trades.append(tr)
                by_w[w.window_id] = (tr.pnl_usdc, tr.cost_usdc)
        return trades, by_w

    base_15m, base_15m_map = _run_15m("none", 0.0)
    strata_15m: list[dict[str, Any]] = []
    for label, lo_b, hi_b in (
        ("Opposed (<-5 bps)", -1e9, -5.0),
        ("Neutral [-5, +5]", -5.0, 5.0),
        ("Aligned (>+5 bps)", 5.0, 1e9),
    ):
        sub = [
            t
            for t in base_15m
            if t.delta_t0_aligned is not None and lo_b <= t.delta_t0_aligned < hi_b
        ]
        if not sub:
            continue
        strata_15m.append(
            {
                "bucket": label,
                "n": len(sub),
                "wr_pct": round(float(np.mean([t.won for t in sub]) * 100.0), 2),
                "flip_rate_pct": round(
                    float(np.mean([t.flipped_after_entry for t in sub]) * 100.0), 1
                ),
                "ev_c_sh": round(
                    sum(t.pnl_usdc for t in sub) / sum(t.shares for t in sub) * 100.0, 2
                ),
                "roi_pct": round(
                    sum(t.pnl_usdc for t in sub) / sum(t.cost_usdc for t in sub) * 100.0, 2
                ),
            }
        )

    ablations_15m: list[dict[str, Any]] = [
        {
            "name": "Baseline_ZeroBinance_Pure15m",
            "metrics": _summarize_trades(base_15m, sess_15m, 900.0),
            "boot_vs_base": {"delta_roi_pct": 0.0, "p_roi_gt_base": 50.0},
        }
    ]
    for name, fmode, fbps in (
        ("Pure15m_StrictAligned_ge_0bps", "aligned_only", 0.0),
        ("Pure15m_BlockOpposed_gt_5bps", "block_opposed", 5.0),
        ("Pure15m_BlockOpposed_gt_10bps", "block_opposed", 10.0),
        ("Pure15m_Boost1.5x_Aligned_ge_5bps", "boost_aligned", 5.0),
    ):
        c15, c15_map = _run_15m(fmode, fbps)
        ablations_15m.append(
            {
                "name": name,
                "metrics": _summarize_trades(c15, sess_15m, 900.0),
                "boot_vs_base": _paired_bootstrap_delta(windows_15m, base_15m_map, c15_map),
            }
        )

    # --- C. 2-Year Macro Confirmation: Does delta_T0 predict early-breakout persistence? ---
    btc = (
        pd.read_parquet(data_dir / "btc_1m.parquet").sort_values("open_time").reset_index(drop=True)
    )
    ts_sec = (btc["open_time"].astype("int64") // 10**9).to_numpy()
    o = btc["open"].to_numpy(dtype=np.float64)
    h = btc["high"].to_numpy(dtype=np.float64)
    lo = btc["low"].to_numpy(dtype=np.float64)
    c = btc["close"].to_numpy(dtype=np.float64)
    twap4 = 0.25 * (o + h + lo + c)
    lr1 = np.zeros(len(c), dtype=np.float64)
    lr1[1:] = np.log(c[1:] / c[:-1])
    lr1_sq_cs = np.concatenate([[0.0], np.cumsum(lr1 * lr1)])

    macro_persistence: dict[str, Any] = {}
    for horizon_m, check_min, z_thr in ((5, 1, 1.0), (15, 5, 1.2)):
        step_sec = horizon_m * 60
        idx_h = np.where(ts_sec % step_sec == 0)[0]
        idx_h = idx_h[(idx_h >= 65) & (idx_h + horizon_m - 1 < len(btc))]
        times_h = btc["open_time"].iloc[idx_h]
        oos_h = (times_h >= OOS_SPLIT_UTC).to_numpy()
        idx_oos = idx_h[oos_h]

        rv = np.maximum(np.sqrt((lr1_sq_cs[idx_oos] - lr1_sq_cs[idx_oos - 60]) / 60.0) * 1e4, 1.0)
        k_o = twap4[idx_oos - 1]
        d_t0 = ((c[idx_oos - 1] - k_o) / k_o) * 1e4
        # Early breakout at minute `check_min`: spot vs K_open in units of sigma
        ret_early = ((c[idx_oos + check_min - 1] - k_o) / k_o) * 1e4
        z_early = ret_early / (rv * math.sqrt(float(horizon_m)))
        y_h = (twap4[idx_oos + horizon_m - 1] >= k_o).astype(np.float64)

        brk = np.abs(z_early) >= z_thr
        side_u = z_early[brk] > 0
        won_h = np.where(side_u, y_h[brk], 1.0 - y_h[brk])
        d_al_h = np.where(side_u, d_t0[brk], -d_t0[brk])
        z_abs = np.abs(z_early[brk])

        # Control for exact z-score bin (matched breakout strength!) to test if delta_T0 adds
        # ANY incremental persistence BEYOND the already-known total distance (S_t - K)!
        mid_z = (z_abs >= z_thr) & (z_abs < z_thr + 0.35)
        opp_m = mid_z & (d_al_h < -3.0)
        neu_m = mid_z & (np.abs(d_al_h) <= 3.0)
        ali_m = mid_z & (d_al_h > 3.0)
        macro_persistence[f"BTC_{horizon_m}m_OOS_matched_z"] = {
            "n_matched_breakouts": int(mid_z.sum()),
            "opposed_lt_m3bps": {
                "n": int(opp_m.sum()),
                "wr_pct": round(float(won_h[opp_m].mean() * 100.0), 2) if opp_m.sum() else None,
                "mean_z": round(float(z_abs[opp_m].mean()), 3) if opp_m.sum() else None,
            },
            "neutral_m3_p3bps": {
                "n": int(neu_m.sum()),
                "wr_pct": round(float(won_h[neu_m].mean() * 100.0), 2) if neu_m.sum() else None,
                "mean_z": round(float(z_abs[neu_m].mean()), 3) if neu_m.sum() else None,
            },
            "aligned_gt_p3bps": {
                "n": int(ali_m.sum()),
                "wr_pct": round(float(won_h[ali_m].mean() * 100.0), 2) if ali_m.sum() else None,
                "mean_z": round(float(z_abs[ali_m].mean()), 3) if ali_m.sum() else None,
            },
        }

    return {
        "btc5m_total_windows": len(windows_5m),
        "btc5m_with_causal_delta_t0": sum(1 for w in windows_5m if w.delta_t0_bps is not None),
        "btc5m_delta_sources": {
            src: sum(1 for w in windows_5m if w.delta_t0_source == src)
            for src in ("1s_twap", "open_tick", "none")
        },
        "btc5m_l1_strata": l1_strata,
        "btc5m_ablations": ablations_5m,
        "btc15m_total_windows": len(windows_15m),
        "btc15m_with_causal_delta_t0": sum(1 for w in windows_15m if w.delta_t0_bps is not None),
        "btc15m_strata": strata_15m,
        "btc15m_ablations": ablations_15m,
        "two_year_macro_persistence_matched_z": macro_persistence,
    }


# ---------------------------------------------------------------------------
# Q4: Upgrade #3 — Pure Hold vs TP_LOCK @ 0.04 vs Merge Lock < 0.98
# ---------------------------------------------------------------------------


def analyze_upgrade3_merge_overlay(windows_5m: list[RealWindow]) -> dict[str, Any]:
    """Compare Pure Hold vs TP_LOCK @ 0.04 vs Merge Lock < 0.98 on PreOpen-MR and L1."""
    # Part A: On Real Polymarket PreOpen-5m-MR entries (P05/P95 and D10/D90)
    entry_cost = 0.505 + taker_fee(0.505)  # 51.75c all-in
    preopen_results: dict[str, list[dict[str, Any]]] = {}

    for tier_name, mr_thr in (("P05_P95_0.87", 0.87), ("D10_D90_0.65", 0.65)):
        elig = [
            w
            for w in windows_5m
            if w.mr_score_price4 is not None and abs(w.mr_score_price4) >= mr_thr
        ]
        rows: list[dict[str, Any]] = []
        for policy in (
            "Pure_Hold",
            "TP_LOCK_0.04_Maker",
            "Merge_lt0.98_Maker",
            "Merge_lt0.98_Taker",
            "Merge_lt0.95_Maker",
            "Merge_lt0.90_Maker",
            "Merge_lt0.80_Maker",
        ):
            pnls: list[float] = []
            costs: list[float] = []
            holds: list[float] = []
            locked_cnt = 0
            for w in elig:
                side: Outcome = "Up" if (w.mr_score_price4 or 0.0) > 0 else "Down"
                win_i = 1.0 if side == w.winner else 0.0
                sh = 5.0
                pnl = sh * (win_i - entry_cost)
                cost = sh * entry_cost
                hold_sec = 300.0
                locked = False

                if policy == "TP_LOCK_0.04_Maker":
                    for tk in w.ticks:
                        if tk.tau < 25.0:
                            break
                        oa = tk.dn_ask if side == "Up" else tk.up_ask
                        if 0.0 < oa <= 0.04 + 1e-9:
                            pnl = sh * (1.0 - entry_cost - 0.04)
                            cost = sh * (entry_cost + 0.04)
                            hold_sec = max(1.0, tk.t_rel)
                            locked = True
                            break
                elif policy.startswith("Merge_lt") and policy.endswith("_Maker"):
                    cap = float(policy.split("_")[1].replace("lt", ""))
                    max_opp = round_down_tick(cap - entry_cost - 1e-6, 0.01)
                    for tk in w.ticks:
                        if tk.tau < 25.0:
                            break
                        oa = tk.dn_ask if side == "Up" else tk.up_ask
                        if 0.0 < oa <= max_opp + 1e-9:
                            fill_opp = min(max_opp, round_down_tick(oa, 0.01))
                            pnl = sh * (1.0 - entry_cost - fill_opp)
                            cost = sh * (entry_cost + fill_opp)
                            hold_sec = max(1.0, tk.t_rel)
                            locked = True
                            break
                elif policy == "Merge_lt0.98_Taker":
                    for tk in w.ticks:
                        if tk.tau < 25.0:
                            break
                        oa = tk.dn_ask if side == "Up" else tk.up_ask
                        if 0.0 < oa < 1.0:
                            eff_oa = effective_taker_price(oa, TAKER_THETA)
                            if entry_cost + eff_oa < 0.98 - 1e-9:
                                pnl = sh * (1.0 - entry_cost - eff_oa)
                                cost = sh * (entry_cost + eff_oa)
                                hold_sec = max(1.0, tk.t_rel)
                                locked = True
                                break

                if locked:
                    locked_cnt += 1
                pnls.append(pnl)
                costs.append(cost)
                holds.append(hold_sec)

            p_arr = np.array(pnls, dtype=float)
            c_arr = np.array(costs, dtype=float)
            avg_h = float(np.mean(holds)) if holds else 300.0
            sh_t = (
                float(np.mean(p_arr) / np.std(p_arr, ddof=1) * math.sqrt(len(p_arr)))
                if len(p_arr) >= 3 and np.std(p_arr, ddof=1) > 1e-12
                else 0.0
            )
            rows.append(
                {
                    "policy": policy,
                    "n": len(elig),
                    "lock_rate_pct": round(locked_cnt / max(len(elig), 1) * 100.0, 1),
                    "ev_c_sh": round(float(p_arr.sum()) / max(len(elig) * 5.0, 1.0) * 100.0, 2),
                    "roi_pct": round(float(p_arr.sum() / max(c_arr.sum(), 1e-9) * 100.0), 2),
                    "total_pnl_usdc": round(float(p_arr.sum()), 2),
                    "sharpe_t": round(sh_t, 2),
                    "max_dd_usdc": round(max_drawdown(p_arr), 2),
                    "avg_hold_sec": round(avg_h, 1),
                    "turnover_mult": round(300.0 / max(avg_h, 1.0), 2),
                }
            )
        preopen_results[tier_name] = rows

    # Part B: On Live Pure-5m-L1 ([0.75, 0.85], n=460 real windows, @(2,3)s latency)
    l1_rows: list[dict[str, Any]] = []
    for pol_label, pol_code in (
        ("Pure_Hold", "hold"),
        ("TP_LOCK_0.04_Maker", "tp04"),
        ("Merge_lt0.98_Maker", "merge98_maker"),
        ("Merge_lt0.98_Taker", "merge98_taker"),
        ("Merge_lt0.95_Maker", "merge95_maker"),
        ("Merge_lt0.92_Maker", "merge92_maker"),
    ):
        trades_l1: list[TrancheTrade] = []
        for w in windows_5m:
            tr = _simulate_tranche_on_window(
                w,
                tranche_name="L1",
                start_sec=15.0,
                end_sec=120.0,
                min_px=0.75,
                max_px=0.85,
                max_spread=0.02,
                min_hold_sec=5.0,
                max_lead_flips=0,
                max_whipsaw=0,
                shares=5.0,
                slip_cap=0.04,
                latency_sec=2.0,
                exit_policy=pol_code,  # type: ignore[arg-type]
                tp_min_tau=25.0,
            )
            if tr is not None:
                trades_l1.append(tr)
        summ = _summarize_trades(trades_l1, SESSIONS_5M, 300.0)
        summ["policy"] = pol_label
        l1_rows.append(summ)

    return {
        "preopen_mr_real_tape": preopen_results,
        "pure_5m_l1_real_tape": l1_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module B & Existing Strategy Upgrade Lab")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dec7-db", type=Path, default=DEFAULT_DEC7_DB)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    print("[1/5] Loading deduplicated real Polymarket BTC 5m and 15m archives...")
    windows_5m = load_real_polymarket_windows(5, args.data_dir, args.dec7_db)
    windows_15m = load_real_polymarket_windows(15, args.data_dir, args.dec7_db)
    print(f"      Loaded BTC 5m: {len(windows_5m)} windows | BTC 15m: {len(windows_15m)} windows")

    print("[2/5] Q1: Analyzing live pre-open CLOB probes & Module B latency/flow sweep...")
    q1_live = analyze_live_preopen_probes(LIVE_PROBE_PATHS)
    q1_modb = simulate_module_b_latency_sweep(windows_5m)

    print("[3/5] Q2: Running Upgrade #1 (PreOpen-5m-MR + TWAP semi-lock overlay)...")
    q2_upg1 = analyze_upgrade1_preopen_mr(args.data_dir, windows_5m)

    print("[4/5] Q3: Running Upgrade #2 (Pure-5m-L1+L0 & Pure-15m-FLB + delta_T0 ablations)...")
    q3_upg2 = analyze_upgrade2_live_strategies(windows_5m, windows_15m, args.data_dir)

    print("[5/5] Q4: Running Upgrade #3 (Pure Hold vs TP_LOCK @ 0.04 vs Merge < 0.98)...")
    q4_upg3 = analyze_upgrade3_merge_overlay(windows_5m)

    payload = {
        "q1_live_preopen_clob": q1_live,
        "q1_module_b_latency_sweep": q1_modb,
        "q2_upgrade1_preopen_mr": q2_upg1,
        "q3_upgrade2_live_strategies": q3_upg2,
        "q4_upgrade3_merge_overlay": q4_upg3,
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved full JSON results to {args.out_json}")

    print("\n=== SUMMARY SNAPSHOT ===")
    print(json.dumps(payload, indent=2)[:4000])


if __name__ == "__main__":
    main()
