#!/usr/bin/env python3
"""Strictly causal backtest, latency audit, sensitivity sweep, 2-year basis-shock stress test,
and live-portfolio complementarity audit for Module A (`TwapEndgameStateMachine`).

Replays the ACTUAL production `TwapEndgameStateMachine` (and `PurePolyStateMachine` for
complementarity) on:
  1. All deduplicated real Polymarket BTC 5m windows (Nov 28-30 + Dec 7 live tape).
  2. All deduplicated real Polymarket BTC 15m windows (Nov 28-30 + Dec 7 live tape).
  3. 2-year 1m BTC spot dataset (~211k 5m windows + ~70k 15m windows) with synthetic
     Chainlink-vs-Binance basis noise (`sigma=3bps` and `sigma=6bps`).
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotTwapTracker,
    polymarket_taker_fee,
)
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
)
from poly_mm.twap_endgame import TwapEndgameParams, TwapEndgameStateMachine

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
BTC_1M_PARQUET = DATA_DIR / "btc_1m.parquet"

NOV_DB_PATHS: tuple[tuple[str, Path], ...] = (
    ("look-20261128", DATA_DIR / "live_series/look-20261128T111220Z.sqlite3"),
    ("pareto-20261128", DATA_DIR / "live_series/pareto-20261128T094354Z.sqlite3"),
    ("tape-20261129T1218Z", DATA_DIR / "live_series/macmini-20261129T1218Z-tape.sqlite3"),
    ("v41-inc-20261129T1424Z", DATA_DIR / "live_series/macmini-v41-inc-20261129T1424Z.sqlite3"),
    ("tonight-20261129T1710Z", DATA_DIR / "live_series/macmini-tonight-20261129T1710Z.sqlite3"),
    ("overnight-20261130T0037Z", DATA_DIR / "live_series/macmini-overnight-20261130T0037Z.sqlite3"),
    (
        "reactive_paper_slim",
        DATA_DIR / "research/macmini-20261130-non-almach/reactive_paper_slim.sqlite3",
    ),
    ("fresh_audit", DATA_DIR / "research/macmini-20261130-v316/fresh_audit.sqlite3"),
)

DEC7_DB_PATH = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "7ff9596d-40d0-4f7a-b2a0-6f9e5de7e87a/scratch/gcp_live_latest.db"
)

PURE_5M_CFG = REPO_ROOT / "config/research/btc_5m_pure_taker_canary.json"
PURE_15M_CFG = REPO_ROOT / "config/research/btc_15m_pure_poly_live.json"

LATENCIES: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 1.0),
    (2.0, 3.0),
    (5.0, 5.0),
)

FillMode = Literal["strict", "bid_clear"]
NS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class TapeTick:
    abs_sec: float
    t_rel: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    spot: float


@dataclass(frozen=True, slots=True)
class ReplayWindow:
    window_id: str
    interval_mins: int
    start_epoch: int
    end_epoch: int
    session: str
    source_db: str
    winner: Outcome
    spot_open: float
    reaches_last60: bool
    ticks: tuple[TapeTick, ...]


@dataclass(slots=True)
class _SimMaker:
    cid: str
    side: Outcome
    price: float
    size: float
    intent: OrderIntent
    live_ns: int
    accepted: bool = False
    cancel_eff_ns: int | None = None


@dataclass(slots=True)
class _SimTaker:
    cid: str
    side: Outcome
    shares: float
    max_price: float
    intent: OrderIntent
    exec_ns: int


@dataclass(frozen=True, slots=True)
class WindowOutcome:
    window_id: str
    start_epoch: int
    session: str
    winner: Outcome
    traded: bool
    side: Outcome | None
    shares: float
    avg_entry_px: float
    cost: float
    fees: float
    payout: float
    net_pnl: float
    win: bool
    maker_fills: int
    taker_fills: int
    adverse_fills: int
    cancels: int
    entry_tau: float | None


def _clean_book(ub: Any, ua: Any, db: Any, da: Any) -> tuple[float, float, float, float] | None:
    ub_f = 0.0 if (ub is None or not math.isfinite(float(ub))) else float(ub)
    ua_f = 1.0 if (ua is None or not math.isfinite(float(ua))) else float(ua)
    db_f = 0.0 if (db is None or not math.isfinite(float(db))) else float(db)
    da_f = 1.0 if (da is None or not math.isfinite(float(da))) else float(da)
    if ub_f < 0.0 or ua_f > 1.0 or db_f < 0.0 or da_f > 1.0:
        return None
    if ua_f < ub_f - 1e-6 or da_f < db_f - 1e-6:
        return None
    if ub_f == 0.0 and ua_f == 1.0 and db_f == 0.0 and da_f == 1.0:
        return None
    return ub_f, ua_f, db_f, da_f


def _classify_session(epoch_sec: int) -> str:
    dt = datetime.fromtimestamp(epoch_sec, tz=UTC)
    if dt.month == 11 and dt.day == 28:
        return "S0_Nov28"
    if dt.month == 11 and dt.day == 29:
        return "S1_Nov29_AM" if dt.hour < 16 else "S2_Nov29_PM"
    if dt.month == 11 and dt.day == 30:
        return "S3_Nov30"
    return "S4_Dec7"


def load_real_windows(interval_mins: int) -> list[ReplayWindow]:
    """Load all deduplicated real Polymarket BTC 5m or 15m windows with 1s spot ticks."""
    dur = interval_mins * 60
    best_by_epoch: dict[int, ReplayWindow] = {}

    # 1. Nov 28-30 live_series + research SQLite DBs
    for db_name, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            continue
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        w_rows = con.execute(
            "SELECT slug, start_epoch, spot_open, up_won FROM windows "
            "WHERE symbol='BTC' AND horizon_min=? AND up_won IS NOT NULL",
            (interval_mins,),
        ).fetchall()
        for slug, start_ep, w_so, up_won in w_rows:
            t_rows = con.execute(
                "SELECT ts, yes_bid, yes_ask, no_bid, no_ask, spot_now, spot_open "
                "FROM decision_tape WHERE slug=? ORDER BY ts",
                (slug,),
            ).fetchall()
            if len(t_rows) < 20:
                continue
            so_fb = float(w_so) if (w_so is not None and float(w_so) > 0.0) else 0.0
            first_so = 0.0
            ticks: list[TapeTick] = []
            for ts, yb, ya, nb, na, s_now, d_so in t_rows:
                t_so = float(d_so) if (d_so is not None and float(d_so) > 0.0) else 0.0
                if first_so <= 0.0 and t_so > 0.0:
                    first_so = t_so
                bk = _clean_book(yb, ya, nb, na)
                if bk is None or s_now is None or float(s_now) <= 0.0:
                    continue
                ts_f = float(ts)
                t_rel = ts_f - float(start_ep)
                if -2.0 <= t_rel <= dur + 2.0:
                    ticks.append(
                        TapeTick(
                            abs_sec=ts_f,
                            t_rel=max(0.0, t_rel),
                            up_bid=bk[0],
                            up_ask=bk[1],
                            dn_bid=bk[2],
                            dn_ask=bk[3],
                            spot=float(s_now),
                        )
                    )
            so_eff = first_so if first_so > 0.0 else so_fb
            if len(ticks) < 20 or so_eff <= 0.0:
                continue
            ep_i = int(start_ep)
            reaches_last60 = ticks[-1].t_rel >= (dur - 60.0)
            cand = ReplayWindow(
                window_id=str(slug),
                interval_mins=interval_mins,
                start_epoch=ep_i,
                end_epoch=ep_i + dur,
                session=_classify_session(ep_i),
                source_db=db_name,
                winner="Up" if int(up_won) == 1 else "Down",
                spot_open=so_eff,
                reaches_last60=reaches_last60,
                ticks=tuple(ticks),
            )
            prev = best_by_epoch.get(ep_i)
            if prev is None or (cand.reaches_last60, len(cand.ticks)) > (
                prev.reaches_last60,
                len(prev.ticks),
            ):
                best_by_epoch[ep_i] = cand
        con.close()

    # 2. Dec 7 gcp_live_latest.db (direct 1s spot + causal cross-strategy spot alignment)
    if DEC7_DB_PATH.exists():
        con = sqlite3.connect(f"file:{DEC7_DB_PATH}?mode=ro", uri=True)
        wr_rows = con.execute(
            "SELECT condition_id, MAX(winner), MAX(spot_open) FROM window_results "
            "WHERE symbol='BTC' AND interval_mins=? AND winner IN ('Up','Down') "
            "GROUP BY condition_id",
            (interval_mins,),
        ).fetchall()
        wr_map = {str(cid): (str(w), float(so or 0.0)) for cid, w, so in wr_rows}

        # Global causal spot timeline across all strategies in gcp_live_latest.db
        sp_rows = con.execute(
            "SELECT ts_ms, btc_mid FROM market_tape WHERE btc_mid > 0 ORDER BY ts_ms"
        ).fetchall()
        sp_ts = [int(r[0]) for r in sp_rows]
        sp_px = [float(r[1]) for r in sp_rows]

        def _causal_spot_at(ts_ms: int, max_stale_ms: int = 5000) -> float:
            idx = bisect.bisect_right(sp_ts, ts_ms) - 1
            if idx >= 0 and ts_ms - sp_ts[idx] <= max_stale_ms:
                return sp_px[idx]
            return 0.0

        def _causal_open_twap(start_sec: int) -> float:
            end_ms = start_sec * 1000
            beg_ms = end_ms - 60_000
            i0 = bisect.bisect_left(sp_ts, beg_ms)
            i1 = bisect.bisect_right(sp_ts, end_ms)
            if i1 - i0 < 10:
                return 0.0
            span_ms = sp_ts[i1 - 1] - sp_ts[i0]
            if span_ms < 45_000:
                return 0.0
            return float(np.mean(sp_px[i0:i1]))

        direct_sid = "POLY-MM-BTC5M" if interval_mins == 5 else "POLY-SNIPER-BTC15M"
        pure_sid = "POLY-PURE-BTC5M" if interval_mins == 5 else "POLY-PURE-BTC15M"

        for sid in (direct_sid, pure_sid):
            cids = [
                r[0]
                for r in con.execute(
                    "SELECT condition_id FROM market_tape WHERE strategy_id=? "
                    "GROUP BY condition_id ORDER BY MIN(window_start_sec)",
                    (sid,),
                ).fetchall()
            ]
            for cid in cids:
                if cid not in wr_map:
                    continue
                winner_s, wr_so = wr_map[cid]
                rows = con.execute(
                    "SELECT ts_ms, window_start_sec, t_rel, up_bid, up_ask, dn_bid, dn_ask, "
                    "btc_mid, spot_open FROM market_tape "
                    "WHERE strategy_id=? AND condition_id=? ORDER BY ts_ms",
                    (sid, cid),
                ).fetchall()
                if len(rows) < 20:
                    continue
                ws = int(rows[0][1])
                first_so = 0.0
                ticks = []
                for ts_ms, _, tr, ub, ua, db, da, bm, mso in rows:
                    t_so = float(mso) if (mso is not None and float(mso) > 0.0) else 0.0
                    if first_so <= 0.0 and t_so > 0.0:
                        first_so = t_so
                    bk = _clean_book(ub, ua, db, da)
                    if bk is None:
                        continue
                    spot = (
                        float(bm)
                        if (bm is not None and float(bm) > 0.0)
                        else _causal_spot_at(int(ts_ms))
                    )
                    if spot <= 0.0:
                        continue
                    tr_f = float(tr)
                    if 0.0 <= tr_f <= dur + 2.0:
                        ticks.append(
                            TapeTick(
                                abs_sec=int(ts_ms) / 1000.0,
                                t_rel=tr_f,
                                up_bid=bk[0],
                                up_ask=bk[1],
                                dn_bid=bk[2],
                                dn_ask=bk[3],
                                spot=spot,
                            )
                        )
                if first_so > 0.0:
                    so_eff = first_so
                elif wr_so > 0.0:
                    so_eff = wr_so
                else:
                    so_eff = _causal_open_twap(ws)
                if len(ticks) < 20 or so_eff <= 0.0:
                    continue
                reaches_last60 = ticks[-1].t_rel >= (dur - 60.0)
                cand = ReplayWindow(
                    window_id=str(cid),
                    interval_mins=interval_mins,
                    start_epoch=ws,
                    end_epoch=ws + dur,
                    session="S4_Dec7",
                    source_db=f"gcp_live_latest:{sid}",
                    winner="Up" if winner_s == "Up" else "Down",
                    spot_open=so_eff,
                    reaches_last60=reaches_last60,
                    ticks=tuple(ticks),
                )
                prev = best_by_epoch.get(ws)
                if prev is None or (cand.reaches_last60, len(cand.ticks)) > (
                    prev.reaches_last60,
                    len(prev.ticks),
                ):
                    best_by_epoch[ws] = cand
        con.close()

    return [best_by_epoch[k] for k in sorted(best_by_epoch.keys())]


def replay_twap_endgame(
    windows: list[ReplayWindow],
    params: TwapEndgameParams,
    *,
    submit_lat_sec: float = 1.0,
    cancel_lat_sec: float = 1.0,
    fill_mode: FillMode = "strict",
) -> list[WindowOutcome]:
    """Replay the ACTUAL production TwapEndgameStateMachine strictly causally."""
    vol_est = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=max(params.min_sigma_1m_bps, 18.0),
        lookback_sec=900.0,
        sample_sec=15.0,
        iv_scale=1.0,
        min_sigma_1m_bps=params.min_sigma_1m_bps,
        max_sigma_1m_bps=80.0,
    )
    twap_tracker = SpotTwapTracker(window_sec=max(params.twap_window_sec, 60.0), bucket_ms=200)
    submit_lat_ns = int(round(submit_lat_sec * NS))
    cancel_lat_ns = int(round(cancel_lat_sec * NS))

    results: list[WindowOutcome] = []
    cid_seq = 0
    prev_end_sec = -1

    for w in windows:
        # Reset TWAP tracker across session gaps > 10s
        if prev_end_sec > 0 and w.start_epoch - prev_end_sec > 10:
            twap_tracker.reset()

        sm = TwapEndgameStateMachine(
            condition_id=w.window_id,
            window_start_ns=w.start_epoch * NS,
            window_end_ns=w.end_epoch * NS,
            params=params,
            vol_estimator=vol_est,
            twap_tracker=twap_tracker,
        )

        # If continuous pre-open 60s TWAP has < 45s coverage (session boundary),
        # use the live-recorded opening benchmark `w.spot_open`.
        _, cov_sec = twap_tracker.interval_stats((w.start_epoch - 60) * 1000, w.start_epoch * 1000)
        if cov_sec < params.min_open_twap_coverage_sec:
            sm.set_spot_open(w.spot_open, clean=True)

        active_maker: _SimMaker | None = None
        active_taker: _SimTaker | None = None
        adverse_fills = 0
        entry_tau: float | None = None

        def _process_actions(
            acts: list[Any],
            ts_ns: int,
            cur_sm: TwapEndgameStateMachine = sm,
        ) -> None:
            nonlocal active_maker, active_taker, cid_seq
            for act in acts:
                if isinstance(act, CancelOrder):
                    if (
                        active_maker is not None
                        and active_maker.cid == act.client_order_id
                        and active_maker.cancel_eff_ns is None
                    ):
                        active_maker.cancel_eff_ns = ts_ns + cancel_lat_ns
                elif isinstance(act, PlaceMakerBid):
                    cid_seq += 1
                    cid = f"M-{cid_seq}"
                    cur_sm.on_order_acked(
                        cid, act.outcome, act.price, act.size, act.intent, ts_ns
                    )
                    active_maker = _SimMaker(
                        cid=cid,
                        side=act.outcome,
                        price=act.price,
                        size=act.size,
                        intent=act.intent,
                        live_ns=ts_ns + submit_lat_ns,
                    )
                elif isinstance(act, PlaceTakerBuy):
                    cid_seq += 1
                    cid = f"T-{cid_seq}"
                    cur_sm.on_taker_submitted(cid, ts_ns, shares=act.shares, intent=act.intent)
                    active_taker = _SimTaker(
                        cid=cid,
                        side=act.outcome,
                        shares=act.shares,
                        max_price=act.max_price,
                        intent=act.intent,
                        exec_ns=ts_ns + submit_lat_ns,
                    )

        for tk in w.ticks:
            ts_ns = int(round(tk.abs_sec * NS))
            ts_ms = ts_ns // 1_000_000
            b_up = BookTop(bid=tk.up_bid, ask=tk.up_ask)
            b_dn = BookTop(bid=tk.dn_bid, ask=tk.dn_ask)

            # 1. Resolve in-flight taker IOC arrival at current live book
            if active_taker is not None and ts_ns >= active_taker.exec_ns:
                sb = b_up if active_taker.side == "Up" else b_dn
                if 0.0 < sb.ask <= active_taker.max_price + 1e-9:
                    fill_px = sb.ask
                    fee = polymarket_taker_fee(active_taker.shares, fill_px, params.taker_fee_theta)
                    sm.on_fill(
                        active_taker.side,
                        active_taker.shares,
                        fill_px,
                        True,
                        ts_ns,
                        fee=fee,
                        client_order_id=active_taker.cid,
                        intent=active_taker.intent,
                    )
                    if entry_tau is None:
                        entry_tau = max(0.0, w.end_epoch - tk.abs_sec)
                else:
                    sm.on_order_rejected(
                        active_taker.cid,
                        reason="fak_no_match",
                        ts_ns=ts_ns,
                        intent=active_taker.intent,
                    )
                active_taker = None

            # 2. Resolve resting maker acceptance, fills (strict / bid_clear), & cancels
            if active_maker is not None:
                if not active_maker.accepted and ts_ns >= active_maker.live_ns:
                    active_maker.accepted = True
                    sm.on_order_venue_accepted(active_maker.cid, ts_ns)

                sb = b_up if active_maker.side == "Up" else b_dn
                filled_now = False
                if active_maker.accepted and sb.ask > 0.0:
                    if sb.ask <= active_maker.price + 1e-9:
                        filled_now = True
                    elif (
                        fill_mode == "bid_clear"
                        and sb.bid > 0.0
                        and sb.bid < active_maker.price - 1e-9
                    ):
                        filled_now = True

                if filled_now:
                    if active_maker.cancel_eff_ns is not None:
                        adverse_fills += 1
                    sm.on_fill(
                        active_maker.side,
                        active_maker.size,
                        active_maker.price,
                        False,
                        ts_ns,
                        fee=0.0,
                        client_order_id=active_maker.cid,
                        intent=active_maker.intent,
                    )
                    if entry_tau is None:
                        entry_tau = max(0.0, w.end_epoch - tk.abs_sec)
                    active_maker = None
                elif active_maker.cancel_eff_ns is not None and ts_ns >= active_maker.cancel_eff_ns:
                    sm.on_order_canceled(active_maker.cid)
                    active_maker = None

            # 3. Update shared causal spot trackers (exact live strategy.py order!)
            twap_tracker.update(tk.spot, ts_ms)
            vol_est.update(tk.spot, ts_ms)

            # 4. Feed spot tick -> fast Cancel-on-Spike, then book update -> Maker/Taker
            acts_spot = sm.on_spot_tick(tk.spot, ts_ns, b_up, b_dn)
            if acts_spot:
                _process_actions(acts_spot, ts_ns)

            # Instantaneous 0s-latency taker execution on same tick
            if submit_lat_ns == 0 and active_taker is not None:
                sb = b_up if active_taker.side == "Up" else b_dn
                if 0.0 < sb.ask <= active_taker.max_price + 1e-9:
                    fill_px = sb.ask
                    fee = polymarket_taker_fee(active_taker.shares, fill_px, params.taker_fee_theta)
                    sm.on_fill(
                        active_taker.side,
                        active_taker.shares,
                        fill_px,
                        True,
                        ts_ns,
                        fee=fee,
                        client_order_id=active_taker.cid,
                        intent=active_taker.intent,
                    )
                    if entry_tau is None:
                        entry_tau = max(0.0, w.end_epoch - tk.abs_sec)
                else:
                    sm.on_order_rejected(
                        active_taker.cid,
                        reason="fak_no_match",
                        ts_ns=ts_ns,
                        intent=active_taker.intent,
                    )
                active_taker = None

            acts_book = sm.on_book_update(ts_ns, b_up, b_dn)
            if acts_book:
                _process_actions(acts_book, ts_ns)

            if submit_lat_ns == 0 and active_taker is not None:
                sb = b_up if active_taker.side == "Up" else b_dn
                if 0.0 < sb.ask <= active_taker.max_price + 1e-9:
                    fill_px = sb.ask
                    fee = polymarket_taker_fee(active_taker.shares, fill_px, params.taker_fee_theta)
                    sm.on_fill(
                        active_taker.side,
                        active_taker.shares,
                        fill_px,
                        True,
                        ts_ns,
                        fee=fee,
                        client_order_id=active_taker.cid,
                        intent=active_taker.intent,
                    )
                    if entry_tau is None:
                        entry_tau = max(0.0, w.end_epoch - tk.abs_sec)
                else:
                    sm.on_order_rejected(
                        active_taker.cid,
                        reason="fak_no_match",
                        ts_ns=ts_ns,
                        intent=active_taker.intent,
                    )
                active_taker = None

        sm.on_timer(w.end_epoch * NS)
        prev_end_sec = w.end_epoch

        traded = (sm.up_shares + sm.dn_shares) > 1e-6
        cost = sm.up_cost + sm.dn_cost + sm.total_fees
        payout = sm.up_shares if w.winner == "Up" else sm.dn_shares
        net_pnl = payout - cost
        shares = max(sm.up_shares, sm.dn_shares)
        avg_px = (sm.up_cost + sm.dn_cost) / shares if shares > 1e-6 else 0.0
        results.append(
            WindowOutcome(
                window_id=w.window_id,
                start_epoch=w.start_epoch,
                session=w.session,
                winner=w.winner,
                traded=traded,
                side=sm.dominant_side,
                shares=shares,
                avg_entry_px=avg_px,
                cost=cost,
                fees=sm.total_fees,
                payout=payout,
                net_pnl=net_pnl,
                win=bool(traded and net_pnl > 0.0),
                maker_fills=sm.maker_fills,
                taker_fills=sm.taker_fills,
                adverse_fills=adverse_fills,
                cancels=sum(sm.cancels_by_reason.values()),
                entry_tau=entry_tau,
            )
        )
    return results


def replay_pure_poly(
    windows: list[ReplayWindow],
    cfg_path: Path,
    *,
    submit_lat_sec: float = 1.0,
    cancel_lat_sec: float = 1.0,
) -> list[WindowOutcome]:
    """Replay the ACTUAL live PurePolyStateMachine (Pure-5m-L1+L0 / Pure-15m-FLB)."""
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    overrides: dict[str, Any] = {
        "order_size": float(raw["clip_shares"]),
        "max_net_shares": float(raw["max_net_shares"]),
        "taker_fee_theta": float(raw.get("taker_fee_theta", 0.05)),
    }
    overrides.update(raw.get("pure_poly", {}))
    pp = PurePolyParams.for_interval(int(raw["interval_mins"]), **overrides)

    submit_lat_ns = int(round(submit_lat_sec * NS))
    cancel_lat_ns = int(round(cancel_lat_sec * NS))
    results: list[WindowOutcome] = []
    cid_seq = 0

    for w in windows:
        sm = PurePolyStateMachine(
            condition_id=w.window_id,
            window_start_ns=w.start_epoch * NS,
            window_end_ns=w.end_epoch * NS,
            params=pp,
        )
        active_maker: _SimMaker | None = None
        active_taker: _SimTaker | None = None
        entry_tau: float | None = None

        def _proc(
            acts: list[Any],
            ts_ns: int,
            cur_sm: PurePolyStateMachine = sm,
        ) -> None:
            nonlocal active_maker, active_taker, cid_seq
            for act in acts:
                if isinstance(act, CancelOrder):
                    if (
                        active_maker is not None
                        and active_maker.cid == act.client_order_id
                        and active_maker.cancel_eff_ns is None
                    ):
                        active_maker.cancel_eff_ns = ts_ns + cancel_lat_ns
                elif isinstance(act, PlaceMakerBid):
                    cid_seq += 1
                    cid = f"PM-{cid_seq}"
                    cur_sm.on_order_acked(
                        cid, act.outcome, act.price, act.size, act.intent, ts_ns
                    )
                    active_maker = _SimMaker(
                        cid=cid,
                        side=act.outcome,
                        price=act.price,
                        size=act.size,
                        intent=act.intent,
                        live_ns=ts_ns + submit_lat_ns,
                    )
                elif isinstance(act, PlaceTakerBuy):
                    cid_seq += 1
                    cid = f"PT-{cid_seq}"
                    cur_sm.on_taker_submitted(cid, ts_ns, shares=act.shares, intent=act.intent)
                    active_taker = _SimTaker(
                        cid=cid,
                        side=act.outcome,
                        shares=act.shares,
                        max_price=act.max_price,
                        intent=act.intent,
                        exec_ns=ts_ns + submit_lat_ns,
                    )

        for tk in w.ticks:
            ts_ns = int(round(tk.abs_sec * NS))
            b_up = BookTop(bid=tk.up_bid, ask=tk.up_ask)
            b_dn = BookTop(bid=tk.dn_bid, ask=tk.dn_ask)

            if active_taker is not None and ts_ns >= active_taker.exec_ns:
                sb = b_up if active_taker.side == "Up" else b_dn
                if 0.0 < sb.ask <= active_taker.max_price + 1e-9:
                    fill_px = sb.ask
                    fee = polymarket_taker_fee(active_taker.shares, fill_px, pp.taker_fee_theta)
                    sm.on_fill(
                        active_taker.side,
                        active_taker.shares,
                        fill_px,
                        True,
                        ts_ns,
                        fee=fee,
                        client_order_id=active_taker.cid,
                        intent=active_taker.intent,
                    )
                    if entry_tau is None:
                        entry_tau = max(0.0, w.end_epoch - tk.abs_sec)
                else:
                    sm.on_order_rejected(
                        active_taker.cid,
                        reason="fak_no_match",
                        ts_ns=ts_ns,
                        intent=active_taker.intent,
                    )
                active_taker = None

            if active_maker is not None:
                if not active_maker.accepted and ts_ns >= active_maker.live_ns:
                    active_maker.accepted = True
                    sm.on_order_venue_accepted(active_maker.cid, ts_ns)
                sb = b_up if active_maker.side == "Up" else b_dn
                if active_maker.accepted and 0.0 < sb.ask <= active_maker.price + 1e-9:
                    sm.on_fill(
                        active_maker.side,
                        active_maker.size,
                        active_maker.price,
                        False,
                        ts_ns,
                        fee=0.0,
                        client_order_id=active_maker.cid,
                        intent=active_maker.intent,
                    )
                    active_maker = None
                elif active_maker.cancel_eff_ns is not None and ts_ns >= active_maker.cancel_eff_ns:
                    sm.on_order_canceled(active_maker.cid)
                    active_maker = None

            acts = sm.on_book_update(ts_ns, b_up, b_dn)
            if acts:
                _proc(acts, ts_ns)

            if submit_lat_ns == 0 and active_taker is not None:
                sb = b_up if active_taker.side == "Up" else b_dn
                if 0.0 < sb.ask <= active_taker.max_price + 1e-9:
                    fill_px = sb.ask
                    fee = polymarket_taker_fee(active_taker.shares, fill_px, pp.taker_fee_theta)
                    sm.on_fill(
                        active_taker.side,
                        active_taker.shares,
                        fill_px,
                        True,
                        ts_ns,
                        fee=fee,
                        client_order_id=active_taker.cid,
                        intent=active_taker.intent,
                    )
                    if entry_tau is None:
                        entry_tau = max(0.0, w.end_epoch - tk.abs_sec)
                else:
                    sm.on_order_rejected(
                        active_taker.cid,
                        reason="fak_no_match",
                        ts_ns=ts_ns,
                        intent=active_taker.intent,
                    )
                active_taker = None

        traded = (sm.up_shares + sm.dn_shares) > 1e-6
        cost = sm.up_cost + sm.dn_cost + sm.total_fees
        payout = sm.merged_shares + (sm.up_shares if w.winner == "Up" else sm.dn_shares)
        net_pnl = payout - cost
        shares = max(sm.up_shares, sm.dn_shares)
        avg_px = (sm.up_cost + sm.dn_cost) / (sm.up_shares + sm.dn_shares) if traded else 0.0
        results.append(
            WindowOutcome(
                window_id=w.window_id,
                start_epoch=w.start_epoch,
                session=w.session,
                winner=w.winner,
                traded=traded,
                side=sm.dominant_side,
                shares=shares,
                avg_entry_px=avg_px,
                cost=cost,
                fees=sm.total_fees,
                payout=payout,
                net_pnl=net_pnl,
                win=bool(traded and net_pnl > 0.0),
                maker_fills=sm.maker_fills,
                taker_fills=sm.taker_fills,
                adverse_fills=0,
                cancels=sum(sm.cancels_by_reason.values()),
                entry_tau=entry_tau,
            )
        )
    return results


def summarize_outcomes(outcomes: list[WindowOutcome]) -> dict[str, Any]:
    traded = [o for o in outcomes if o.traded]
    n_total = len(outcomes)
    n_tr = len(traded)
    wins = sum(1 for o in traded if o.win)
    losses = n_tr - wins
    tot_cost = sum(o.cost for o in traded)
    tot_fees = sum(o.fees for o in traded)
    tot_pnl = sum(o.net_pnl for o in traded)
    roi_pct = (tot_pnl / tot_cost * 100.0) if tot_cost > 0.0 else 0.0
    avg_px = (
        sum(o.avg_entry_px * o.shares for o in traded) / sum(o.shares for o in traded)
        if traded and sum(o.shares for o in traded) > 0.0
        else 0.0
    )
    maker_n = sum(1 for o in traded if o.maker_fills > 0)
    taker_n = sum(1 for o in traded if o.taker_fills > 0)
    adv_n = sum(o.adverse_fills for o in outcomes)
    cancels = sum(o.cancels for o in outcomes)

    # Equity curve Max DD & per-trade Sharpe
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    pnls = [o.net_pnl for o in traded]
    for p in pnls:
        eq += p
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd
    if len(pnls) >= 2:
        mean_p = float(np.mean(pnls))
        std_p = float(np.std(pnls, ddof=1))
        sharpe_trade = (mean_p / std_p) * math.sqrt(len(pnls)) if std_p > 1e-12 else 99.0
    else:
        sharpe_trade = 0.0

    # Session breakdown
    sess_pnl: dict[str, dict[str, Any]] = {}
    for o in traded:
        rec = sess_pnl.setdefault(o.session, {"n": 0, "wins": 0, "losses": 0, "pnl": 0.0})
        rec["n"] += 1
        rec["wins"] += 1 if o.win else 0
        rec["losses"] += 0 if o.win else 1
        rec["pnl"] = round(rec["pnl"] + o.net_pnl, 4)

    return {
        "windows": n_total,
        "trades": n_tr,
        "fill_rate_pct": round(100.0 * n_tr / max(1, n_total), 2),
        "wins": wins,
        "losses": losses,
        "wr_pct": round(100.0 * wins / max(1, n_tr), 2) if n_tr else 0.0,
        "maker_trades": maker_n,
        "taker_trades": taker_n,
        "adverse_fills": adv_n,
        "cancels": cancels,
        "avg_entry_px": round(avg_px, 4),
        "total_cost": round(tot_cost, 3),
        "total_fees": round(tot_fees, 4),
        "net_pnl": round(tot_pnl, 4),
        "roi_pct": round(roi_pct, 3),
        "max_dd": round(max_dd, 4),
        "sharpe_sample": round(sharpe_trade, 2),
        "sessions": sess_pnl,
    }


def run_2yr_basis_stress_test(
    *,
    seed: int = 42,
    min_sigma_1m_bps: float = 10.0,
    vol_safety_mult: float = 1.25,
    basis_sigma_bps: float = 2.0,
) -> dict[str, Any]:
    """2-year 1m BTC tail-risk & synthetic Chainlink-vs-Binance basis-shock stress test.

    Evaluates ALL ~211k BTC 5m windows and ~70k BTC 15m windows in `btc_1m.parquet`
    at two checkpoints:
      - `r = 60s` (exact 1m bar close before final 60s TWAP begins, 0% locked yet)
      - `r = 20s` (40s/60s of final minute locked, calibrated using actual final-minute
        OHLC trajectory to preserve real intra-minute flash wicks and reversals!)

    Injects synthetic Chainlink-vs-Binance basis noise at `sigma_basis in {0, 3, 6}` bps
    independently on BOTH opening and closing 60s TWAPs (net std = sqrt(2) * sigma_basis).
    """
    df = pd.read_parquet(BTC_1M_PARQUET)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)

    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo = df["low"].to_numpy(np.float64)
    c = df["close"].to_numpy(np.float64)
    ohlc4 = 0.25 * (o + h + lo + c)
    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()

    # Causal 15m realized volatility (1m log-returns)
    lr = np.zeros_like(c)
    lr[1:] = np.log(c[1:] / c[:-1])
    lr2 = lr * lr
    cs = np.concatenate([[0.0], np.cumsum(lr2)])
    rv15 = np.full(len(c), min_sigma_1m_bps * 1e-4, dtype=np.float64)
    rv15[14:] = np.sqrt(np.maximum((cs[15:] - cs[:-15]) / 15.0, 1e-12))
    sigma_1m_cons = np.maximum(rv15, min_sigma_1m_bps * 1e-4) * vol_safety_mult
    sigma_1s_cons = sigma_1m_cons / math.sqrt(60.0)

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}

    z_grid = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    buf_grid = (0.0, 4.0, 6.0, 8.0)

    for interval_mins in (5, 15):
        dur = interval_mins * 60
        m_mod = (ts_sec % dur) // 60
        cand = np.where(m_mod == 0)[0]
        valid = np.array(
            [
                i
                for i in cand
                if i >= 20
                and i + interval_mins - 1 < len(df)
                and ts_sec[i + interval_mins - 1] - ts_sec[i] == dur - 60
                and ts_sec[i] - ts_sec[i - 1] == 60
            ],
            dtype=np.int64,
        )
        n_win = len(valid)
        # Opening 60s TWAP proxy: bar i-1 ohlc4; Closing 60s TWAP proxy: bar i+interval-1 ohlc4
        k_bin = ohlc4[valid - 1]
        close_twap_bin = ohlc4[valid + interval_mins - 1]

        # Checkpoint A: r = 60s (end of bar i + interval_mins - 2, strictly causal)
        idx_r60 = valid + interval_mins - 2
        spot_r60 = c[idx_r60]
        sig1s_r60 = sigma_1s_cons[idx_r60]
        # Remaining TWAP std at r=60s: sigma_1s * sqrt(60/3) = sigma_1s * sqrt(20)
        sig_twap_r60 = sig1s_r60 * math.sqrt(20.0)

        # Checkpoint B: r = 20s inside final minute (bar idx_fin = valid + interval_mins - 1)
        # Construct realistic 40s-locked partial TWAP + spot at t=40s of final minute using
        # actual final-minute OHLC (with randomized extreme ordering: open -> e1 -> e2 -> close)
        idx_fin = valid + interval_mins - 1
        o_f, h_f, lo_f, c_f = o[idx_fin], h[idx_fin], lo[idx_fin], c[idx_fin]
        up_first = rng.random(n_win) < 0.5
        e1 = np.where(up_first, h_f, lo_f)
        e2 = np.where(up_first, lo_f, h_f)
        # Piecewise linear 0s->20s (o->e1), 20s->40s (e1->e2), 40s->60s (e2->c)
        # Exact partial TWAP over [0, 40s] = 0.5*((o+e1)/2 + (e1+e2)/2) = (o + 2*e1 + e2)/4
        locked_mean_40s = 0.25 * (o_f + 2.0 * e1 + e2)
        spot_40s = e2
        expected_twap_r20 = (40.0 * locked_mean_40s + 20.0 * spot_40s) / 60.0
        # Exact full-minute TWAP of this piecewise trajectory = (o + 2*e1 + 2*e2 + c) / 6
        close_twap_traj = (o_f + 2.0 * e1 + 2.0 * e2 + c_f) / 6.0
        sig_twap_r20 = sig1s_r60 * math.sqrt((20.0**3) / (3.0 * 3600.0))

        hz_res: dict[str, Any] = {"n_windows": n_win, "checkpoints": {}}

        for ckpt_name, exp_twap, true_close_bin, sig_rem in (
            ("r60s_bar_close", spot_r60, close_twap_bin, sig_twap_r60),
            ("r20s_40s_locked", expected_twap_r20, close_twap_traj, sig_twap_r20),
        ):
            ckpt_res: dict[str, Any] = {}
            raw_log = np.log(exp_twap / k_bin)
            pred_up = raw_log > 0.0
            raw_abs = np.abs(raw_log)

            for noise_bps in (0.0, 3.0, 6.0):
                if noise_bps > 0.0:
                    # Independent Chainlink-vs-Binance basis noise on open & close TWAPs
                    eps_open = rng.normal(0.0, noise_bps * 1e-4, size=n_win)
                    eps_close = rng.normal(0.0, noise_bps * 1e-4, size=n_win)
                    k_cl = k_bin * np.exp(eps_open)
                    close_cl = true_close_bin * np.exp(eps_close)
                else:
                    k_cl = k_bin
                    close_cl = true_close_bin
                actual_up = close_cl >= k_cl
                correct = pred_up == actual_up

                grid_rows: list[dict[str, Any]] = []
                for buf_bps in buf_grid:
                    # When buf_bps == 0, test zero basis quadrature too so the marginal
                    # protective value of basis buffering is crystal clear.
                    b_sig = (basis_sigma_bps * 1e-4) if buf_bps > 0.0 else 0.0
                    sig_eff = np.hypot(sig_rem, b_sig)
                    net_abs = np.maximum(0.0, raw_abs - buf_bps * 1e-4)
                    z_arr = np.where(sig_eff > 0.0, net_abs / sig_eff, 0.0)
                    for z_thr in z_grid:
                        mask = z_arr >= z_thr
                        n_trig = int(mask.sum())
                        n_loss = int((~correct[mask]).sum()) if n_trig > 0 else 0
                        loss_rate = (n_loss / n_trig) if n_trig > 0 else 0.0
                        # Net ROI at 0.965 maker (0 fee) and 0.975 maker (0 fee)
                        ev_965 = (1.0 - loss_rate) - 0.965
                        ev_975 = (1.0 - loss_rate) - 0.975
                        grid_rows.append(
                            {
                                "basis_buffer_bps": buf_bps,
                                "min_z": z_thr,
                                "triggers": n_trig,
                                "trigger_pct": round(100.0 * n_trig / n_win, 2),
                                "losses": n_loss,
                                "loss_rate_pct": round(100.0 * loss_rate, 4),
                                "ev_965_c": round(100.0 * ev_965, 3),
                                "ev_975_c": round(100.0 * ev_975, 3),
                            }
                        )
                ckpt_res[f"noise_{int(noise_bps)}bps"] = grid_rows
            hz_res["checkpoints"][ckpt_name] = ckpt_res
        out[f"btc_{interval_mins}m"] = hz_res

    return out


def compute_complementarity(
    pure_outcomes: list[WindowOutcome],
    endgame_outcomes: list[WindowOutcome],
) -> dict[str, Any]:
    """Compare standalone Pure vs Endgame vs Combined Portfolio on identical windows."""
    by_ep_p = {o.start_epoch: o for o in pure_outcomes}
    by_ep_e = {o.start_epoch: o for o in endgame_outcomes}
    epochs = sorted(set(by_ep_p.keys()) & set(by_ep_e.keys()))

    both_tr = 0
    pure_only = 0
    endgame_only = 0
    neither = 0
    comb_pnls: list[float] = []
    pure_pnls: list[float] = []
    end_pnls: list[float] = []
    inc_wins = 0
    inc_losses = 0
    inc_pnl = 0.0

    for ep in epochs:
        op = by_ep_p[ep]
        oe = by_ep_e[ep]
        if op.traded and oe.traded:
            both_tr += 1
        elif op.traded:
            pure_only += 1
        elif oe.traded:
            endgame_only += 1
            inc_pnl += oe.net_pnl
            if oe.win:
                inc_wins += 1
            else:
                inc_losses += 1
        else:
            neither += 1

        pure_pnls.append(op.net_pnl)
        end_pnls.append(oe.net_pnl)
        comb_pnls.append(op.net_pnl + oe.net_pnl)

    def _stats(arr: list[float]) -> dict[str, Any]:
        eq = 0.0
        peak = 0.0
        mdd = 0.0
        for x in arr:
            eq += x
            if eq > peak:
                peak = eq
            if peak - eq > mdd:
                mdd = peak - eq
        active = [x for x in arr if abs(x) > 1e-9]
        std_a = float(np.std(active, ddof=1)) if len(active) >= 2 else 0.0
        sh_a = (
            (float(np.mean(active)) / std_a) * math.sqrt(len(active))
            if std_a > 1e-12
            else 0.0
        )
        std_all = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
        sh_all = (
            (float(np.mean(arr)) / std_all) * math.sqrt(len(arr))
            if std_all > 1e-12
            else 0.0
        )
        return {
            "total_pnl": round(sum(arr), 4),
            "max_dd": round(mdd, 4),
            "active_windows": len(active),
            "sharpe_active": round(sh_a, 2),
            "sharpe_all_windows": round(sh_all, 2),
        }

    return {
        "n_windows": len(epochs),
        "both_traded": both_tr,
        "pure_only": pure_only,
        "endgame_only_incremental": endgame_only,
        "neither": neither,
        "incremental_wins": inc_wins,
        "incremental_losses": inc_losses,
        "incremental_pnl": round(inc_pnl, 4),
        "pure_standalone": _stats(pure_pnls),
        "endgame_standalone": _stats(end_pnls),
        "combined_portfolio": _stats(comb_pnls),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal backtest for TwapEndgameStateMachine")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report: dict[str, Any] = {}

    for interval_mins, pure_cfg in ((5, PURE_5M_CFG), (15, PURE_15M_CFG)):
        label = f"btc_{interval_mins}m"
        windows = load_real_windows(interval_mins)
        n_last60 = sum(1 for w in windows if w.reaches_last60)
        by_sess: dict[str, int] = {}
        for w in windows:
            by_sess[w.session] = by_sess.get(w.session, 0) + 1

        print(f"\n{'=' * 78}")
        print(
            f"DATASET {label.upper()}: {len(windows)} deduplicated spot windows "
            f"({n_last60} reach final 60s) | sessions={by_sess}"
        )
        print("=" * 78)

        # Base conservative candidate for latency & mode audit
        base_params = TwapEndgameParams(
            interval_mins=interval_mins,
            entry_last_sec=90.0,
            cancel_cutoff_sec=2.0,
            min_sigma_1m_bps=10.0,
            vol_safety_mult=1.25,
            min_z_score=3.0,
            cancel_z_score=2.2,
            basis_buffer_bps=6.0,
            basis_sigma_bps=2.0,
            jump_prob=0.03,
            jump_vol_mult=2.5,
            min_entry_price=0.95,
            max_entry_price=0.985,
            min_maker_ev=0.010,
            min_taker_ev=0.010,
            order_size=5.0,
            max_net_shares=5.0,
        )

        # 1. Multi-latency execution audit (Maker-Only vs Maker+EV-Taker vs EV-Hybrid)
        exec_modes = [
            ("maker_only_strict", True, False, True, "strict"),
            ("maker_only_bid_clear", True, False, True, "bid_clear"),
            ("maker_primary_plus_taker_strict", True, True, True, "strict"),
            ("ev_hybrid_taker_first_strict", True, True, False, "strict"),
        ]
        latency_table: list[dict[str, Any]] = []
        print(
            "\n[1] MULTI-LATENCY EXECUTION AUDIT "
            "(min_z=3.0, basis=6+2bp, fl=10bp*1.25, last=90s, [0.95, 0.985])"
        )
        print(
            f"{'Mode':34s} {'Lat':7s} {'Tr':>4s} {'W/L':>7s} {'WR%':>6s} "
            f"{'M/T':>7s} {'Adv':>3s} {'AvgPx':>6s} {'ROI%':>7s} {'PnL$':>7s} {'MDD$':>6s}"
        )
        for m_name, a_mak, a_tak, pref_mak, fmode in exec_modes:
            p_mode = base_params.model_copy(
                update={
                    "allow_maker": a_mak,
                    "allow_taker": a_tak,
                    "prefer_maker": pref_mak,
                }
            )
            for s_lat, c_lat in LATENCIES:
                res = replay_twap_endgame(
                    windows,
                    p_mode,
                    submit_lat_sec=s_lat,
                    cancel_lat_sec=c_lat,
                    fill_mode=fmode,  # type: ignore[arg-type]
                )
                smry = summarize_outcomes(res)
                row = {
                    "mode": m_name,
                    "latency": f"({int(s_lat)},{int(c_lat)})s",
                    **smry,
                }
                latency_table.append(row)
                print(
                    f"{m_name:34s} {row['latency']:7s} {smry['trades']:4d} "
                    f"{smry['wins']:3d}/{smry['losses']:<3d} {smry['wr_pct']:6.1f} "
                    f"{smry['maker_trades']:3d}/{smry['taker_trades']:<3d} "
                    f"{smry['adverse_fills']:3d} {smry['avg_entry_px']:6.4f} "
                    f"{smry['roi_pct']:7.2f} {smry['net_pnl']:7.3f} {smry['max_dd']:6.3f}"
                )

        # 2. Parameter Sensitivity Sweeps at realistic live latency (1, 1)s (Maker+EV-Taker)
        print("\n[2] PARAMETER SENSITIVITY SWEEPS @ (1,1)s latency (EV-Hybrid Maker+Taker, strict)")
        hyb_base = base_params.model_copy(
            update={"allow_maker": True, "allow_taker": True, "prefer_maker": False}
        )

        # 2a. 2D grid: min_z_score x basis_buffer_bps
        z_buf_grid: list[dict[str, Any]] = []
        print(
            f"  {'min_z':>5s} {'buf':>4s} {'Tr':>4s} {'W/L':>7s} {'WR%':>6s} "
            f"{'AvgPx':>6s} {'ROI%':>7s} {'PnL$':>7s} {'MDD$':>6s}"
        )
        for z_val in (2.5, 3.0, 3.5, 4.0):
            for buf_val in (0.0, 4.0, 6.0, 8.0):
                b_sig = 2.0 if buf_val > 0.0 else 0.0
                p_cur = hyb_base.model_copy(
                    update={
                        "min_z_score": z_val,
                        "cancel_z_score": max(1.5, z_val - 0.8),
                        "basis_buffer_bps": buf_val,
                        "basis_sigma_bps": b_sig,
                    }
                )
                smry = summarize_outcomes(
                    replay_twap_endgame(windows, p_cur, submit_lat_sec=1.0, cancel_lat_sec=1.0)
                )
                z_buf_grid.append({"min_z": z_val, "basis_buffer_bps": buf_val, **smry})
                print(
                    f"  {z_val:5.1f} {buf_val:4.0f} {smry['trades']:4d} "
                    f"{smry['wins']:3d}/{smry['losses']:<3d} {smry['wr_pct']:6.1f} "
                    f"{smry['avg_entry_px']:6.4f} {smry['roi_pct']:7.2f} "
                    f"{smry['net_pnl']:7.3f} {smry['max_dd']:6.3f}"
                )

        # 2b. entry_last_sec sweep
        last_sec_sweep: list[dict[str, Any]] = []
        print("\n  entry_last_sec sweep (min_z=3.0, basis=6+2bp):")
        for lsec in (45.0, 60.0, 75.0, 90.0):
            p_cur = hyb_base.model_copy(update={"entry_last_sec": lsec})
            smry = summarize_outcomes(
                replay_twap_endgame(windows, p_cur, submit_lat_sec=1.0, cancel_lat_sec=1.0)
            )
            last_sec_sweep.append({"entry_last_sec": lsec, **smry})
            print(
                f"    last={lsec:4.0f}s | tr={smry['trades']:3d} "
                f"W/L={smry['wins']}/{smry['losses']} "
                f"WR={smry['wr_pct']:5.1f}% avg={smry['avg_entry_px']:.4f} "
                f"ROI={smry['roi_pct']:6.2f}% PnL=${smry['net_pnl']:.3f}"
            )

        # 2c. min_entry_price sweep
        min_px_sweep: list[dict[str, Any]] = []
        print("\n  min_entry_price sweep (min_z=3.0, basis=6+2bp, last=90s):")
        for mpx in (0.94, 0.95, 0.96):
            p_cur = hyb_base.model_copy(update={"min_entry_price": mpx})
            smry = summarize_outcomes(
                replay_twap_endgame(windows, p_cur, submit_lat_sec=1.0, cancel_lat_sec=1.0)
            )
            min_px_sweep.append({"min_entry_price": mpx, **smry})
            print(
                f"    min_px={mpx:.2f} | tr={smry['trades']:3d} "
                f"W/L={smry['wins']}/{smry['losses']} "
                f"WR={smry['wr_pct']:5.1f}% avg={smry['avg_entry_px']:.4f} "
                f"ROI={smry['roi_pct']:6.2f}% PnL=${smry['net_pnl']:.3f}"
            )

        # 3. Complementarity vs existing live Pure-5m-L1+L0 / Pure-15m-FLB
        print(f"\n[3] COMPLEMENTARITY VS LIVE {pure_cfg.name} @ (1,1)s and (2,3)s")
        comp_by_lat: dict[str, Any] = {}
        for s_lat, c_lat in ((1.0, 1.0), (2.0, 3.0)):
            pure_res = replay_pure_poly(
                windows, pure_cfg, submit_lat_sec=s_lat, cancel_lat_sec=c_lat
            )
            end_res = replay_twap_endgame(
                windows, hyb_base, submit_lat_sec=s_lat, cancel_lat_sec=c_lat
            )
            comp = compute_complementarity(pure_res, end_res)
            lat_k = f"({int(s_lat)},{int(c_lat)})s"
            comp_by_lat[lat_k] = comp
            print(
                f"  {lat_k}: Pure=${comp['pure_standalone']['total_pnl']:.2f} "
                f"(Sh={comp['pure_standalone']['sharpe_all_windows']:.2f}, "
                f"DD=${comp['pure_standalone']['max_dd']:.2f}) | "
                f"Endgame=${comp['endgame_standalone']['total_pnl']:.2f} "
                f"(inc={comp['endgame_only_incremental']} wins={comp['incremental_wins']}/"
                f"loss={comp['incremental_losses']}, +${comp['incremental_pnl']:.2f}) | "
                f"Combined=${comp['combined_portfolio']['total_pnl']:.2f} "
                f"(Sh={comp['combined_portfolio']['sharpe_all_windows']:.2f}, "
                f"DD=${comp['combined_portfolio']['max_dd']:.2f})"
            )

        report[label] = {
            "n_windows": len(windows),
            "n_reaches_last60": n_last60,
            "sessions": by_sess,
            "latency_audit": latency_table,
            "z_buf_grid": z_buf_grid,
            "last_sec_sweep": last_sec_sweep,
            "min_px_sweep": min_px_sweep,
            "complementarity": comp_by_lat,
        }

    # 4. 2-year 1m BTC Tail-Risk & Chainlink Basis-Shock Stress Test
    print(f"\n{'=' * 78}")
    print("[4] 2-YEAR 1m BTC TAIL-RISK & CHAINLINK BASIS-SHOCK STRESS TEST")
    print("=" * 78)
    stress = run_2yr_basis_stress_test()
    report["stress_2yr"] = stress

    for hz in ("btc_5m", "btc_15m"):
        hz_d = stress[hz]
        print(f"\n--- {hz.upper()} (N = {hz_d['n_windows']:,} windows) ---")
        for ckpt in ("r60s_bar_close", "r20s_40s_locked"):
            print(f"  Checkpoint: {ckpt}")
            for nk in ("noise_0bps", "noise_3bps", "noise_6bps"):
                rows = hz_d["checkpoints"][ckpt][nk]
                sel = [
                    r
                    for r in rows
                    if r["min_z"] in (3.0, 3.5, 4.0)
                    and r["basis_buffer_bps"] in (0.0, 4.0, 6.0, 8.0)
                ]
                print(f"    {nk}:")
                for r in sel:
                    print(
                        f"      buf={r['basis_buffer_bps']:2.0f}bp z>={r['min_z']:.1f}: "
                        f"n={r['triggers']:6d} ({r['trigger_pct']:5.2f}%) "
                        f"losses={r['losses']:4d} P(loss)={r['loss_rate_pct']:6.3f}% "
                        f"EV@96.5={r['ev_965_c']:+6.2f}c EV@97.5={r['ev_975_c']:+6.2f}c"
                    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON results to {args.out_json}")


if __name__ == "__main__":
    main()
