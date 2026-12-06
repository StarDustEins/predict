#!/usr/bin/env python3
"""De-skewed, realistic-latency Polymarket BTC 5m v5 backtest & controlled ablation suite.

Key improvements over the legacy /tmp/poly_mm_ma_core.py replay:
1. Audits and removes the +2s Binance-to-Polymarket clock skew in macmini sqlite series.
2. Models physical Swiss GCP latencies on EVERY CancelOrder (on_book_update, bar.open,
   and bar.close) plus submit delay and HARD_SL taker slippage.
3. Synchronizes real Binance ETHUSDT 1s spot alongside BTCUSDT 1s spot for causal
   CrossAssetConfirmMonitor testing.
4. Evaluates BOTH STRICT ask-cross (ask <= bid) and optimistic bid-clear fill models.
5. Uses the exact production WindowStateMachine, MultiTimeframeMAEngine,
   RollingSubsampledVolEstimator, and BankrollTracker (zero forked state machine).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.config import StrategyParams, load_params
from poly_mm.cross_asset import CrossAssetConfirmMonitor
from poly_mm.ma_regime import NS_PER_SEC, MultiTimeframeMAEngine, OHLCBar
from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotShockMonitor,
    SpotTwapTracker,
    polymarket_taker_fee,
)
from poly_mm.session_regime import evaluate_session_regime
from poly_mm.sizing import BankrollTracker
from poly_mm.state_machine import (
    Action,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowStateMachine,
)

BJ_TZ = timezone(timedelta(hours=8))
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config/btc_5m_compounding_ma_merge.json"
DEFAULT_NOV29_KLINES_PATH = Path("/tmp/poly_mm_ma_klines_nov29.json")
DEFAULT_SECONDARY_DBS = (
    Path("/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/macmini-tonight-20261129T1710Z.sqlite3"),
    Path("/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/macmini-overnight-20261130T0037Z.sqlite3"),
)


@dataclass(slots=True)
class RecordedWindow:
    slug: str
    start_sec: int
    end_sec: int
    winner: Outcome
    books_by_sec: dict[int, tuple[BookTop, BookTop]]


@dataclass(slots=True)
class RecordedDataset:
    windows: list[RecordedWindow]
    btc_1s: dict[int, tuple[float, float, float, float, float]]
    eth_1s: dict[int, tuple[float, float, float, float, float]]


@dataclass(slots=True)
class WindowOutcome:
    slug: str
    start_sec: int
    bj_hour: int
    net_pnl: float
    total_cost: float
    total_fees: float
    merged_shares: float
    payout: float
    maker_fills: int
    taker_fills: int
    adv_cancel_fills: int
    orders_submitted: int
    cancels_submitted: int
    build_fills: int
    flips: int


def load_recorded_dataset(
    db_paths: tuple[Path, ...] = DEFAULT_SECONDARY_DBS,
) -> RecordedDataset:
    """Load unique resolved BTC 5m windows, 1s Polymarket L1 CLOB, and aligned BTC+ETH 1s spot."""
    win_meta: dict[str, tuple[int, int, Outcome]] = {}
    ticks_by_slug: dict[str, dict[int, tuple[BookTop, BookTop]]] = {}
    btc_1s: dict[int, tuple[float, float, float, float, float]] = {}
    eth_1s: dict[int, tuple[float, float, float, float, float]] = {}

    for db in db_paths:
        if not db.exists():
            msg = f"Dataset sqlite not found: {db}"
            raise FileNotFoundError(msg)
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for slug, s_ep, e_ep, up_won in con.execute(
            "SELECT slug, start_epoch, end_epoch, up_won FROM windows "
            "WHERE symbol='BTC' AND horizon_min=5 AND up_won IS NOT NULL"
        ):
            if slug not in win_meta:
                win_meta[slug] = (int(s_ep), int(e_ep), "Up" if int(up_won) == 1 else "Down")

        for sym, target in (("BTCUSDT", btc_1s), ("ETHUSDT", eth_1s)):
            for (pl,) in con.execute(
                "SELECT payload FROM feed_events WHERE kind='spot_1s' AND symbol=?",
                (sym,),
            ):
                d = json.loads(pl)
                sec = int(d["t"] // 1000)
                target[sec] = (
                    float(d["o"]),
                    float(d["h"]),
                    float(d["l"]),
                    float(d["c"]),
                    float(d["v"]),
                )

        cur_books: dict[str, dict[int, tuple[BookTop, BookTop]]] = {}
        for slug, ts_f, yb, ya, nb, na in con.execute(
            "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask FROM decision_tape "
            "WHERE symbol='BTC' AND horizon_min=5 ORDER BY ts"
        ):
            if yb is None or ya is None or nb is None or na is None:
                continue
            cur_books.setdefault(slug, {})[int(ts_f)] = (
                BookTop(bid=float(yb), ask=float(ya), bid_size=500.0, ask_size=500.0),
                BookTop(bid=float(nb), ask=float(na), bid_size=500.0, ask_size=500.0),
            )
        for slug, bmap in cur_books.items():
            if slug not in ticks_by_slug or len(bmap) > len(ticks_by_slug[slug]):
                ticks_by_slug[slug] = bmap
        con.close()

    windows: list[RecordedWindow] = []
    for slug in sorted(win_meta.keys(), key=lambda s: win_meta[s][0]):
        if slug not in ticks_by_slug:
            continue
        s_ep, e_ep, winner = win_meta[slug]
        windows.append(
            RecordedWindow(
                slug=slug,
                start_sec=s_ep,
                end_sec=e_ep,
                winner=winner,
                books_by_sec=ticks_by_slug[slug],
            )
        )
    return RecordedDataset(windows=windows, btc_1s=btc_1s, eth_1s=eth_1s)


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx > 0.0 and vy > 0.0 else 0.0


def print_clock_skew_audit(ds: RecordedDataset) -> None:
    """Measure and display Binance spot vs Polymarket book lag & BTC-ETH sync."""
    d_btc: dict[tuple[str, int], float] = {}
    d_poly: dict[tuple[str, int], float] = {}
    d_eth: dict[tuple[str, int], float] = {}
    for w in ds.windows:
        for s in range(w.start_sec + 15, w.end_sec - 15):
            b0, b1 = ds.btc_1s.get(s - 1), ds.btc_1s.get(s)
            bk0, bk1 = w.books_by_sec.get(s - 1), w.books_by_sec.get(s)
            e0, e1 = ds.eth_1s.get(s - 1), ds.eth_1s.get(s)
            if b0 and b1 and bk0 and bk1:
                m0 = 0.5 * (bk0[0].bid + bk0[0].ask)
                m1 = 0.5 * (bk1[0].bid + bk1[0].ask)
                if 0.15 < m0 < 0.85 and 0.15 < m1 < 0.85:
                    d_btc[(w.slug, s)] = (b1[3] - b0[3]) / b0[3] * 10_000.0
                    d_poly[(w.slug, s)] = (m1 - m0) * 100.0
            if e0 and e1:
                d_eth[(w.slug, s)] = (e1[3] - e0[3]) / e0[3] * 10_000.0

    poly_lags: list[str] = []
    for lag in (-1, 0, 1, 2, 3, 4):
        xs: list[float] = []
        ys: list[float] = []
        for (slug, s), bx in d_btc.items():
            py = d_poly.get((slug, s + lag))
            if py is not None:
                xs.append(bx)
                ys.append(py)
        poly_lags.append(f"lag={lag:+d}s:{_pearson_corr(xs, ys):+.4f}")

    eth_lags: list[str] = []
    for lag in (0, 1):
        xs_e: list[float] = []
        ys_e: list[float] = []
        for (slug, s), bx in d_btc.items():
            ey = d_eth.get((slug, s + lag))
            if ey is not None:
                xs_e.append(bx)
                ys_e.append(ey)
        eth_lags.append(f"lag={lag:+d}s:{_pearson_corr(xs_e, ys_e):+.4f}")

    t0 = datetime.fromtimestamp(ds.windows[0].start_sec, BJ_TZ).strftime("%Y-%m-%d %H:%M")
    t1 = datetime.fromtimestamp(ds.windows[-1].end_sec, BJ_TZ).strftime("%Y-%m-%d %H:%M")
    print(
        f"Dataset: {len(ds.windows)} windows ({t0} -> {t1} BJ), "
        f"BTC_1s={len(ds.btc_1s)}, ETH_1s={len(ds.eth_1s)}"
    )
    print(f"Clock-Skew Audit corr(BTC_1s[s], Poly_dmid[s+lag]): {' | '.join(poly_lags)}")
    print(f"Cross-Asset Sync corr(BTC_1s[s], ETH_1s[s+lag]):    {' | '.join(eth_lags)}")


def _build_ma_engine(
    params: StrategyParams,
    ds: RecordedDataset,
    start_sec: int,
    klines_path: Path,
) -> MultiTimeframeMAEngine | None:
    if not params.ma_enabled:
        return None
    eng = MultiTimeframeMAEngine.from_params(params)
    now_ns = start_sec * NS_PER_SEC
    if klines_path.exists():
        raw = json.loads(klines_path.read_text(encoding="utf-8"))
        for tf in ("1m", "5m", "15m", "1h"):
            bars = [
                OHLCBar(
                    open_ns=int(r[0]) * NS_PER_SEC,
                    close_ns=int(r[1]) * NS_PER_SEC,
                    open=float(r[2]),
                    high=float(r[3]),
                    low=float(r[4]),
                    close=float(r[5]),
                )
                for r in raw["full"][tf]
                if int(r[1]) <= start_sec
            ]
            eng.seed_klines(tf, bars, now_ns=now_ns)  # type: ignore[arg-type]
        eng.seed_partial_htf_from_1m(now_ns)
        return eng

    # Fallback: build causal 1m bars directly from recorded 1s spot before start_sec
    buckets_1m: dict[int, list[tuple[int, tuple[float, float, float, float, float]]]] = {}
    for sec, bar in ds.btc_1s.items():
        if sec < start_sec:
            bopen = (sec // 60) * 60
            if bopen + 60 <= start_sec:
                buckets_1m.setdefault(bopen, []).append((sec, bar))
    bars_1m: list[OHLCBar] = []
    for bopen in sorted(buckets_1m):
        items = sorted(buckets_1m[bopen], key=lambda x: x[0])
        bars_1m.append(
            OHLCBar(
                open_ns=bopen * NS_PER_SEC,
                close_ns=(bopen + 60) * NS_PER_SEC,
                open=items[0][1][0],
                high=max(x[1][1] for x in items),
                low=min(x[1][2] for x in items),
                close=items[-1][1][3],
            )
        )
    eng.seed_klines("1m", bars_1m, now_ns=now_ns)
    eng.seed_partial_htf_from_1m(now_ns)
    return eng


def run_replay(
    ds: RecordedDataset,
    params: StrategyParams,
    *,
    book_shift_sec: int = 2,
    submit_delay_sec: int = 1,
    cancel_exposure_sec: int = 1,
    taker_slip_cents: float = 0.02,
    bid_clear_fill: bool = False,
    realistic_latency: bool = True,
    use_dynamic_sizing: bool = False,
    initial_equity: float = 38.10,
    klines_path: Path = DEFAULT_NOV29_KLINES_PATH,
) -> tuple[list[WindowOutcome], dict[str, int], dict[str, int]]:
    """Replay production WindowStateMachine over recorded real 1s Polymarket + Binance feeds."""
    if not ds.windows:
        return [], {}, {}

    twap = SpotTwapTracker(window_sec=max(1.0, params.twap_window_sec))
    vol = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=params.default_sigma_1m_bps,
        lookback_sec=params.vol_lookback_sec,
        sample_sec=params.vol_sample_sec,
        iv_scale=params.vol_iv_scale,
        min_sigma_1m_bps=params.min_sigma_1m_bps,
        max_sigma_1m_bps=params.max_sigma_1m_bps,
        fast_lookback_sec=params.vol_fast_lookback_sec,
    )
    shock = SpotShockMonitor(cross_deadband_bps=params.cross_deadband_bps)
    cross_mon = (
        CrossAssetConfirmMonitor(
            lookback_sec=params.cross_asset_lookback_sec,
            max_stale_ms=params.cross_asset_max_stale_ms,
        )
        if params.cross_asset_enabled
        else None
    )
    chop_mon = (
        ChopRegimeMonitor(
            lookback_bars=params.chop_lookback_bars,
            min_bars=params.chop_min_bars,
        )
        if params.chop_regime_enabled
        else None
    )

    first_s = ds.windows[0].start_sec
    ma_eng = _build_ma_engine(params, ds, first_s, klines_path)
    bankroll = BankrollTracker(initial_equity_usdc=initial_equity) if use_dynamic_sizing else None
    sim_cash = initial_equity
    cum_pnl = 0.0

    def feed_trackers(sec: int, *, update_ma: bool) -> None:
        b = ds.btc_1s.get(sec)
        e = ds.eth_1s.get(sec)
        if b is not None:
            o, h, lo, c, _ = b
            if chop_mon is not None:
                chop_mon.on_spot_tick(o, (sec * 1000 + 250) * 1_000_000)
                chop_mon.on_spot_tick(h, (sec * 1000 + 500) * 1_000_000)
                chop_mon.on_spot_tick(lo, (sec * 1000 + 750) * 1_000_000)
                chop_mon.on_spot_tick(c, (sec * 1000 + 999) * 1_000_000)
            for px, ts_ms in ((o, sec * 1000 + 500), (c, sec * 1000 + 999)):
                twap.update(px, ts_ms)
                vol.update(px, ts_ms)
                shock.update(px, ts_ms, count_open_crosses=False)
                if cross_mon is not None:
                    cross_mon.update_primary(px, ts_ms)
                if update_ma and ma_eng is not None:
                    ma_eng.on_spot_tick(px, ts_ms * 1_000_000)
        if e is not None and cross_mon is not None:
            eo, _, _, ec, _ = e
            cross_mon.update_reference(eo, sec * 1000 + 500)
            cross_mon.update_reference(ec, sec * 1000 + 999)

    for sec in range(first_s - 2100, first_s):
        feed_trackers(sec, update_ma=False)

    last_fed_sec = first_s - 1
    outcomes: list[WindowOutcome] = []
    agg_cancels: dict[str, int] = {}
    agg_blocks: dict[str, int] = {}

    for w in ds.windows:
        for sec in range(last_fed_sec + 1, w.start_sec):
            feed_trackers(sec, update_ma=True)

        sm = WindowStateMachine(
            condition_id=w.slug,
            window_start_ns=w.start_sec * NS_PER_SEC,
            window_end_ns=w.end_sec * NS_PER_SEC,
            params=params,
            vol_estimator=vol,
            shock_monitor=shock,
            twap_tracker=twap,
            ma_engine=ma_eng,
            cross_asset_monitor=cross_mon,
            chop_monitor=chop_mon,
        )
        anc = twap.twap(end_ms=w.start_sec * 1000, window_sec=params.twap_window_sec)
        if anc is not None and anc > 0.0:
            sm.set_spot_open(anc)
        elif w.start_sec in ds.btc_1s:
            sm.set_spot_open(ds.btc_1s[w.start_sec][0])

        pending_merges: list[tuple[int, float]] = []
        order_seq = 0
        pending_cancel: tuple[str, Outcome, float, float, OrderIntent, int] | None = None
        active_ready_sec = 0
        total_cost = 0.0
        n_orders = n_cancels = n_adv = n_build_fills = 0

        def do_fill(
            oc: Outcome,
            qty: float,
            px: float,
            is_tk: bool,
            fee: float,
            ts_ns: int,
            cid: str | None,
            it: OrderIntent,
            _sm: WindowStateMachine = sm,
        ) -> None:
            nonlocal total_cost, n_build_fills
            _sm.on_fill(oc, qty, px, is_tk, ts_ns, fee=fee, client_order_id=cid, intent=it)
            total_cost += qty * px
            if it == OrderIntent.BUILD:
                n_build_fills += 1

        def crossed(ob: BookTop, px: float) -> bool:
            if ob.ask <= 0.0:
                return False
            if ob.ask <= px + 1e-9:
                return True
            return bid_clear_fill and ob.bid > 0.0 and ob.bid < px - 1e-9

        def handle_actions(
            acts: list[Action],
            ts_ns: int,
            sec: int,
            b_up: BookTop,
            b_dn: BookTop,
            _sm: WindowStateMachine = sm,
            _start_sec: int = w.start_sec,
            _merges: list[tuple[int, float]] = pending_merges,
        ) -> bool:
            nonlocal order_seq, n_orders, n_cancels, active_ready_sec, pending_cancel
            need_req = False
            for act in acts:
                if isinstance(act, CancelOrder):
                    n_cancels += 1
                    nr = act.reason in ("requote", "stale_order", "intent_change", "hedge_resize")
                    if not realistic_latency:
                        _sm.on_order_canceled(act.client_order_id)
                        if nr:
                            need_req = True
                    else:
                        ao = _sm.active_order
                        if (
                            ao is not None
                            and ao.client_order_id == act.client_order_id
                            and pending_cancel is None
                        ):
                            done_s = max(sec, active_ready_sec) + cancel_exposure_sec
                            pending_cancel = (
                                ao.client_order_id,
                                ao.outcome,
                                ao.price,
                                ao.size,
                                ao.intent,
                                done_s,
                            )
                        elif pending_cancel is None:
                            _sm.on_order_canceled(act.client_order_id)
                elif isinstance(act, PlaceMakerBid):
                    n_orders += 1
                    order_seq += 1
                    cid = f"M-{_start_sec}-{order_seq}"
                    _sm.on_order_acked(cid, act.outcome, act.price, act.size, act.intent, ts_ns)
                    active_ready_sec = sec + submit_delay_sec
                elif isinstance(act, PlaceTakerBuy):
                    n_orders += 1
                    order_seq += 1
                    cid = f"T-{_start_sec}-{order_seq}"
                    _sm.on_taker_submitted(cid, ts_ns)
                    ob = b_up if act.outcome == "Up" else b_dn
                    fpx = min(0.99, ob.ask + taker_slip_cents) if ob.ask > 0.0 else 0.0
                    if fpx > 0.0 and fpx <= act.max_price + 1e-9:
                        fee = polymarket_taker_fee(act.shares, fpx, params.taker_fee_theta)
                        do_fill(act.outcome, act.shares, fpx, True, fee, ts_ns, cid, act.intent)
                    else:
                        _sm.on_order_canceled(cid)
                elif isinstance(act, RequestMerge):
                    _merges.append((sec + 5, act.matched_shares))
            return need_req

        for sec in range(w.start_sec, w.end_sec + 1):
            ts_mid_ns = (sec * 1000 + 500) * 1_000_000
            ts_end_ns = (sec * 1000 + 999) * 1_000_000

            if pending_merges:
                still: list[tuple[int, float]] = []
                for rs, ms in pending_merges:
                    if sec >= rs:
                        sm.on_merge_confirmed(ms)
                    else:
                        still.append((rs, ms))
                pending_merges = still

            if bankroll is not None and not sm.sizing_frozen and sec > w.start_sec:
                sess = evaluate_session_regime(ts_end_ns, params)
                dec, _ = bankroll.evaluate(
                    equity_usdc=sim_cash,
                    free_usdc=sim_cash,
                    params=params,
                    sigma_1m_bps=vol.sigma_1m_bps,
                    is_flat=(sm.dominant_side is None),
                    cumulative_pnl=cum_pnl,
                    session_risk_mult=sess.risk_mult,
                )
                sm.set_unfrozen_sizing(dec)

            bpair = w.books_by_sec.get(sec + book_shift_sec)

            # Check realistic cancel-in-flight exposure BEFORE cancel completes
            if pending_cancel is not None:
                cid, oc, px, sz, it, done_s = pending_cancel
                if bpair is not None and active_ready_sec <= sec < w.end_sec:
                    if crossed(bpair[0] if oc == "Up" else bpair[1], px):
                        n_adv += 1
                        pending_cancel = None
                        do_fill(oc, sz, px, False, 0.0, ts_end_ns, cid, it)
                if pending_cancel is not None and sec >= done_s:
                    pending_cancel = None
                    sm.on_order_canceled(cid)

            ebar = ds.eth_1s.get(sec)
            if ebar is not None and cross_mon is not None:
                cross_mon.update_reference(ebar[0], sec * 1000 + 500)

            bbar = ds.btc_1s.get(sec)
            if bbar is not None:
                o, h, lo, c, _ = bbar
                if chop_mon is not None:
                    chop_mon.on_spot_tick(o, (sec * 1000 + 250) * 1_000_000)
                    chop_mon.on_spot_tick(h, (sec * 1000 + 500) * 1_000_000)
                    chop_mon.on_spot_tick(lo, (sec * 1000 + 750) * 1_000_000)
                if cross_mon is not None:
                    cross_mon.update_primary(o, sec * 1000 + 500)
                if ma_eng is not None:
                    ma_eng.on_spot_tick(o, ts_mid_ns)
                a1 = sm.on_spot_tick(o, ts_mid_ns)
                if a1 and bpair is not None:
                    handle_actions(a1, ts_mid_ns, sec, bpair[0], bpair[1])

                if ebar is not None and cross_mon is not None:
                    cross_mon.update_reference(ebar[3], sec * 1000 + 999)
                if cross_mon is not None:
                    cross_mon.update_primary(c, sec * 1000 + 999)
                if chop_mon is not None:
                    chop_mon.on_spot_tick(c, ts_end_ns)
                if ma_eng is not None:
                    ma_eng.on_spot_tick(c, ts_end_ns)
                a2 = sm.on_spot_tick(c, ts_end_ns)
                if a2 and bpair is not None:
                    handle_actions(a2, ts_end_ns, sec, bpair[0], bpair[1])
            elif ebar is not None and cross_mon is not None:
                cross_mon.update_reference(ebar[3], sec * 1000 + 999)

            if bpair is None:
                continue
            b_up, b_dn = bpair

            ao = sm.active_order
            if ao is not None and pending_cancel is None and active_ready_sec <= sec < w.end_sec:
                if crossed(b_up if ao.outcome == "Up" else b_dn, ao.price):
                    do_fill(
                        ao.outcome,
                        ao.size,
                        ao.price,
                        False,
                        0.0,
                        ts_end_ns,
                        ao.client_order_id,
                        ao.intent,
                    )

            if pending_cancel is None:
                ts_book_ns = ts_end_ns + 200_000
                ba = sm.on_book_update(ts_book_ns, b_up, b_dn)
                need_req = handle_actions(ba, ts_book_ns, sec, b_up, b_dn)
                if (not realistic_latency) and need_req and sec < w.end_sec:
                    ba2 = sm.on_book_update(ts_book_ns + 120_000_000, b_up, b_dn)
                    handle_actions(ba2, ts_book_ns + 120_000_000, sec, b_up, b_dn)

        for _, ms in pending_merges:
            sm.on_merge_confirmed(ms)

        payout = (sm.up_shares if w.winner == "Up" else sm.dn_shares) + sm.merged_shares
        net_pnl = payout - total_cost - sm.total_fees
        sim_cash += net_pnl
        cum_pnl += net_pnl

        for k, v in sm.cancels_by_reason.items():
            agg_cancels[k] = agg_cancels.get(k, 0) + v
        for k, v in sm.blocked_by_reason.items():
            agg_blocks[k] = agg_blocks.get(k, 0) + v

        outcomes.append(
            WindowOutcome(
                slug=w.slug,
                start_sec=w.start_sec,
                bj_hour=datetime.fromtimestamp(w.start_sec, BJ_TZ).hour,
                net_pnl=net_pnl,
                total_cost=total_cost,
                total_fees=sm.total_fees,
                merged_shares=sm.merged_shares,
                payout=payout,
                maker_fills=sm.maker_fills,
                taker_fills=sm.taker_fills,
                adv_cancel_fills=n_adv,
                orders_submitted=n_orders,
                cancels_submitted=n_cancels,
                build_fills=n_build_fills,
                flips=sm.flips,
            )
        )
        last_fed_sec = w.end_sec

    return outcomes, agg_cancels, agg_blocks


def block_bootstrap(
    outcomes: list[WindowOutcome],
    *,
    start_cash: float = 38.10,
    block_size: int = 4,
    n_iter: int = 500,
    seed: int = 20261206,
) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(outcomes)
    pnls = [o.net_pnl for o in outcomes]
    troughs: list[float] = []
    ends: list[float] = []
    mdds: list[float] = []
    for _ in range(n_iter):
        sample: list[float] = []
        while len(sample) < n:
            i0 = rng.randrange(n)
            for k in range(block_size):
                sample.append(pnls[(i0 + k) % n])
                if len(sample) >= n:
                    break
        eq = pk = tr = start_cash
        mdd = 0.0
        for p in sample:
            eq += p
            pk = max(pk, eq)
            tr = min(tr, eq)
            mdd = max(mdd, pk - eq)
        troughs.append(tr)
        ends.append(eq)
        mdds.append(mdd)
    troughs.sort()
    ends.sort()
    mdds.sort()
    p5_idx = max(0, int(round(0.05 * (n_iter - 1))))
    p50_idx = int(round(0.50 * (n_iter - 1)))
    return {
        "p_loss": round(sum(1 for x in ends if x < start_cash) / n_iter * 100.0, 1),
        "trough_p05": round(troughs[p5_idx], 2),
        "mdd_med": round(mdds[p50_idx], 2),
    }


def summarize_outcomes(outcomes: list[WindowOutcome]) -> dict[str, Any]:
    traded = [o for o in outcomes if (o.maker_fills + o.taker_fills) > 0]
    wins = sum(1 for o in traded if o.net_pnl > 1e-6)
    pnl = sum(o.net_pnl for o in outcomes)
    cost = sum(o.total_cost for o in outcomes)
    eq = pk = mdd = 0.0
    for o in outcomes:
        eq += o.net_pnl
        pk = max(pk, eq)
        mdd = max(mdd, pk - eq)
    c1 = [o for o in traded if o.build_fills <= 1]
    c2 = [o for o in traded if o.build_fills >= 2]
    night = [o for o in traded if o.bj_hour in (21, 22, 23, 0)]
    other = [o for o in traded if o.bj_hour not in (21, 22, 23, 0)]
    boot = block_bootstrap(outcomes)
    return {
        "traded": len(traded),
        "wins": wins,
        "wr": (100.0 * wins / len(traded)) if traded else 0.0,
        "pnl": pnl,
        "roi": (100.0 * pnl / cost) if cost > 0.0 else 0.0,
        "mdd": mdd,
        "mk": sum(o.maker_fills for o in outcomes),
        "tk": sum(o.taker_fills for o in outcomes),
        "adv": sum(o.adv_cancel_fills for o in outcomes),
        "can": sum(o.cancels_submitted for o in outcomes),
        "c1_n": len(c1),
        "c1_pnl": sum(o.net_pnl for o in c1),
        "c2_n": len(c2),
        "c2_pnl": sum(o.net_pnl for o in c2),
        "ng_n": len(night),
        "ng_pnl": sum(o.net_pnl for o in night),
        "ot_n": len(other),
        "ot_pnl": sum(o.net_pnl for o in other),
        "boot_ploss": boot["p_loss"],
        "boot_tr5": boot["trough_p05"],
    }


def print_table(title: str, rows: list[tuple[str, dict[str, Any]]]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Scenario':<42} | {'Trd':>3} {'WR%':>5} {'PnL':>7} {'ROI%':>6} {'MDD':>5} | "
        f"{'Mk':>3} {'Tk':>2} {'Adv':>3} {'Can':>3} | {'1Clip':>11} {'2+Clip':>10} | "
        f"{'Night21-01':>11} {'Other':>11} | {'PLoss':>5} {'Tr5':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, s in rows:
        print(
            f"{name:<42} | {s['traded']:3d} {s['wr']:5.1f} {s['pnl']:+7.2f} "
            f"{s['roi']:+6.2f} {s['mdd']:5.2f} | "
            f"{s['mk']:3d} {s['tk']:2d} {s['adv']:3d} {s['can']:3d} | "
            f"{s['c1_n']:2d}:{s['c1_pnl']:+7.2f} {s['c2_n']:2d}:{s['c2_pnl']:+6.2f} | "
            f"{s['ng_n']:2d}:{s['ng_pnl']:+7.2f} {s['ot_n']:2d}:{s['ot_pnl']:+7.2f} | "
            f"{s['boot_ploss']:4.1f}% {s['boot_tr5']:6.2f}"
        )


def build_scenarios(
    base: StrategyParams, v5_cand: StrategyParams
) -> list[tuple[str, StrategyParams, dict[str, Any]]]:
    p_1clip = base.model_copy(update={"max_net_shares": base.clip_shares})
    p_vol = p_1clip.model_copy(
        update={
            "vol_iv_scale": 1.00,
            "vol_fast_lookback_sec": 180.0,
            "max_fair_overpay": -0.015,
        }
    )
    p_sess = p_vol.model_copy(
        update={
            "session_regime_enabled": True,
            "session_night_utc_hours": (13, 14, 15, 16),
            "session_night_risk_mult": 0.50,
            "session_night_min_sigma_1m_bps": 14.0,
        }
    )
    p_v5_static = p_sess.model_copy(
        update={
            "cross_asset_enabled": True,
            "cross_asset_lookback_sec": 60.0,
            "cross_asset_block_opposite": True,
            "cross_asset_min_rel_bps": None,
            "session_night_min_eth_rel_bps": -2.0,
        }
    )
    p_v5_chop = p_v5_static.model_copy(
        update={
            "chop_regime_enabled": True,
            "chop_wick_ratio_thresh": 1.65,
            "chop_dead_rv_max_bps": 6.0,
            "chop_dead_pause_build": True,
            "chop_wide_block_eth_opposite": True,
        }
    )
    p_v5_eth30 = p_v5_static.model_copy(update={"cross_asset_lookback_sec": 30.0})
    p_v5_noma = p_v5_static.model_copy(update={"ma_enabled": False})
    p_v5_anti_neg = p_v5_static.model_copy(
        update={
            "keep_cheap_resting_bid": True,
            "min_order_rest_sec": 2.0,
            "lazy_requote_max_ticks": 2,
        }
    )
    p_v5_dyn_static_view = v5_cand.model_copy(update={"dynamic_sizing_enabled": False})

    return [
        (
            "0. C8 [OLD BUGGY: shift=0, 0ms, 0c]",
            base,
            {"book_shift_sec": 0, "realistic_latency": False, "taker_slip_cents": 0.0},
        ),
        ("1. C8 [HONEST: shift=+2, 1s, 2c]", base, {}),
        ("2. +P1: 1-Clip only (7/7)", p_1clip, {}),
        ("3. +P2: HonestVol (1.0+f180+ov-1.5c)", p_vol, {}),
        ("4. +P3: Session (night21-01 0.5x+fl14)", p_sess, {}),
        ("5. +P4: v5 Clean [ETH60 opp+ng>=-2bp]", p_v5_static, {}),
        ("6. +P5: v5 + ChopRegime [DEAD stand-down]", p_v5_chop, {}),
        ("7. v5 Alt: ETH 30s (opp+ng>=-2bp)", p_v5_eth30, {}),
        ("8. v5 Alt: MA=OFF (w/ ETH60)", p_v5_noma, {}),
        (
            "9. v5 Dyn$100 (candidate JSON)",
            v5_cand,
            {"use_dynamic_sizing": True, "initial_equity": 100.0},
        ),
        ("10. v5 Static check (cand JSON dyn=F)", p_v5_dyn_static_view, {}),
        ("11. [NegTest] +keep_cheap+rest2s", p_v5_anti_neg, {}),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 5m v5 de-skewed realistic-latency ablation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--book-shift", type=int, default=2)
    parser.add_argument("--submit-delay", type=int, default=1)
    parser.add_argument("--cancel-exposure", type=int, default=1)
    parser.add_argument("--taker-slip", type=float, default=0.02)
    args = parser.parse_args()

    base = load_params(args.config)
    cand_path = REPO_ROOT / "config/research/btc_5m_v5_candidate.json"
    v5_cand = load_params(cand_path) if cand_path.exists() else base
    ds = load_recorded_dataset()
    print_clock_skew_audit(ds)

    scenarios = build_scenarios(base, v5_cand)

    for fill_label, bid_clear in (
        ("STRICT ASK-CROSS (ask <= bid)", False),
        ("BID-CLEAR (ask <= bid or bid < px)", True),
    ):
        rows: list[tuple[str, dict[str, Any]]] = []
        v5_diag: tuple[str, dict[str, int], dict[str, int]] | None = None
        for name, prm, kw in scenarios:
            run_kw = {
                "book_shift_sec": args.book_shift,
                "submit_delay_sec": args.submit_delay,
                "cancel_exposure_sec": args.cancel_exposure,
                "taker_slip_cents": args.taker_slip,
                "bid_clear_fill": bid_clear,
                "realistic_latency": True,
                "use_dynamic_sizing": False,
                "initial_equity": 38.10,
            }
            run_kw.update(kw)
            outcomes, cancels, blocks = run_replay(ds, prm, **run_kw)
            rows.append((name, summarize_outcomes(outcomes)))
            if name.startswith("5. "):
                v5_diag = (name, cancels, blocks)
        print_table(fill_label, rows)
        if not bid_clear and v5_diag is not None:
            _, cs, bs = v5_diag
            top_c = ", ".join(f"{k}:{v}" for k, v in sorted(cs.items(), key=lambda kv: -kv[1])[:8])
            top_b = ", ".join(f"{k}:{v}" for k, v in sorted(bs.items(), key=lambda kv: -kv[1])[:8])
            print(f"\n[{v5_diag[0]}] top cancels: {top_c}")
            print(f"[{v5_diag[0]}] top blocks:  {top_b}")

    # Leave-One-Out around 5. Clean v5 (ETH 60s + Session + HonestVol + 1-Clip)
    v5_base = scenarios[5][1]
    loo_specs = [
        ("v5 Clean (1Clip+HonestVol+Sess+ETH60)", v5_base),
        ("- Drop ETH cross-asset", v5_base.model_copy(update={"cross_asset_enabled": False})),
        (
            "- Drop Session regime",
            v5_base.model_copy(update={"session_regime_enabled": False}),
        ),
        (
            "- Drop Fast-vol 180s (keep iv=1.0)",
            v5_base.model_copy(update={"vol_fast_lookback_sec": 0.0}),
        ),
        ("- Revert overpay -> -0.035", v5_base.model_copy(update={"max_fair_overpay": -0.035})),
        (
            "- Revert 1-Clip -> 2-Clip (7/14)",
            v5_base.model_copy(update={"max_net_shares": base.max_net_shares}),
        ),
        ("- Drop MA walls (ma_enabled=False)", v5_base.model_copy(update={"ma_enabled": False})),
        (
            "+ Add NegTest (keep_cheap+rest2s)",
            v5_base.model_copy(
                update={
                    "keep_cheap_resting_bid": True,
                    "min_order_rest_sec": 2.0,
                    "lazy_requote_max_ticks": 2,
                }
            ),
        ),
    ]
    for fill_label, bid_clear in (
        ("LEAVE-ONE-OUT [STRICT ASK-CROSS]", False),
        ("LEAVE-ONE-OUT [BID-CLEAR]", True),
    ):
        loo_rows = []
        for name, prm in loo_specs:
            outs, _, _ = run_replay(
                ds,
                prm,
                book_shift_sec=args.book_shift,
                submit_delay_sec=args.submit_delay,
                cancel_exposure_sec=args.cancel_exposure,
                taker_slip_cents=args.taker_slip,
                bid_clear_fill=bid_clear,
                realistic_latency=True,
            )
            loo_rows.append((name, summarize_outcomes(outs)))
        print_table(fill_label, loo_rows)


if __name__ == "__main__":
    main()
