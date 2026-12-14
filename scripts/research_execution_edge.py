"""Offline BTC first-signal experiments. Uses the historical ETL and audit helpers only."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import audit_historical_tape_parity as audit
import numpy as np
import pandas as pd

from poly_mm.config import load_params
from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine
from poly_mm.har_mr_1h import (
    Btc1hHarMrParams,
    Btc1hHarMrStateMachine,
    Closed1mBar,
    HarMr1hTracker,
)
from poly_mm.state_machine import BookTop, PlaceTakerBuy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/research/historical_tape_90d"
CONFIG = ROOT / "config/research"
SNAP = ROOT / "data/research/pg_snapshot_20261211_0115"
MS = 1_000_000
SEC = 1_000_000_000
PATH_SEC = 15


class MinuteTracker(HarMr1hTracker):
    """HAR inputs use only closed bars. Invalidate on bar edits or DVOL changes."""

    def estimate_sigma_1m_bps(self, ts_ns, **kwargs):
        key = (self._version, ts_ns // (60 * SEC), kwargs)
        if getattr(self, "_sigma_key", None) != key:
            self._sigma_value = super().estimate_sigma_1m_bps(ts_ns, **kwargs)
            self._sigma_key = key
        return self._sigma_value


def first_signal(g, params, bars, closes, intel_ts, intel, lag):
    iv = int(g.interval_mins.iloc[0])
    ws = int(g.window_start_sec.iloc[0])
    t = g.ts_ms.to_numpy(dtype=np.int64)
    # The ETL grid is exact one-second spacing, including the closing sample.
    if len(t) != iv * 60 + 1 or t[0] != ws * 1000 or np.any(np.diff(t) != 1000):
        raise ValueError(f"Incomplete grid at {ws}/{iv}")
    tracker = MinuteTracker()
    p = params[iv]
    start = int(p.entry_start_sec)
    # No pre-entry position or lead-history filters in these two configs.
    lo = start - 65
    j = bisect_right(closes, t[lo] - lag * 1000)
    tracker.seed_closed_1m_bars(bars[max(0, j - 1500) : j], now_ns=int(t[lo]) * MS)
    args = (g.condition_id.iloc[0], ws * SEC, (ws + 60 * iv) * SEC, p)
    if iv == 15:
        sm = ConvexReversalStateMachine(*args, har_tracker=tracker)
    else:
        sm = Btc1hHarMrStateMachine(*args, tracker=tracker)
    if pd.notna(g.btc_mid.iloc[0]):
        sm.set_spot_open(float(g.btc_mid.iloc[0]))
    fields = [
        "up_bid",
        "up_ask",
        "up_bid_sz",
        "up_ask_sz",
        "dn_bid",
        "dn_ask",
        "dn_bid_sz",
        "dn_ask_sz",
    ]
    book = g[fields].to_numpy(dtype=float)
    spot = g.btc_mid.to_numpy(dtype=float)
    change = g.last_book_change_ms.to_numpy(dtype=float)
    for i in range(lo, iv * 60 - int(p.entry_cutoff_sec)):
        now = int(t[i])
        observed = now - lag * 1000
        j = audit._advance_bars(tracker, bars, closes, j, observed)
        # Spot comes from the ETL backward join (1s close stamped at xx:xx:xx.999).
        if math.isfinite(spot[i - lag]):
            sm.on_spot_tick(float(spot[i - lag]), (observed - 1) * MS)
        if i < start:
            continue
        k = bisect_right(intel_ts, observed) - 1
        if k >= 0 and now - intel_ts[k] <= 180000:
            sm.set_intel_snapshot(intel[k])
        if not np.isfinite(book[i]).all():
            continue
        up_top, dn_top = BookTop(*book[i, :4]), BookTop(*book[i, 4:])
        if iv == 15 and p.first_signal_filter is not None:
            # Use the original subsecond event time, not the rounded 1 Hz grid time.
            changed_ns = int(change[i]) * MS if math.isfinite(change[i]) else 0
            sm.record_l1_change(changed_ns, up_top, dn_top)
        acts = sm.on_book_update(now * MS, up_top, dn_top)
        for act in acts:
            if not isinstance(act, PlaceTakerBuy):
                continue
            up = act.outcome == "Up"
            x = book[i : i + PATH_SEC + 1, :4] if up else book[i : i + PATH_SEC + 1, 4:]
            snap = sm.pricing_snapshot()
            fair = snap["p_model_up"]
            rec = dict(
                lag=lag,
                iv=iv,
                ws=ws,
                sec=i,
                up=int(up),
                win=int(act.outcome == g.official_winner.iloc[0]),
                cap=act.max_price,
                qty=act.shares,
                theta=p.taker_fee_theta,
                fair=fair if up else 1 - fair,
                sigma=snap["sigma_1m_bps"],
                age=now - change[i],
                impulse=abs(snap.get("impulse_up_bps", 0)),
                vr=snap.get("vr_5m"),
                er=snap.get("er_30m"),
            )
            for h, (bid, ask, _, size) in enumerate(x):
                rec[f"b{h}"] = bid
                rec[f"a{h}"] = ask
                rec[f"q{h}"] = size
                rec[f"r{h}"] = (1 if up else -1) * 1e4 * math.log(spot[i + h - lag] / spot[i - lag])
            return rec
    return None


def day_signals(file, v2=False):
    os.environ.setdefault("OPENCODE_TMP", tempfile.gettempdir())
    read = audit.read_duckdb_sql
    day = file.stem[3:]
    start = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()) * 1000
    end = start + 86400000
    df = read(f"""SELECT a.*, c.official_winner FROM '{file}' a
        JOIN '{DATA}/catalog.parquet' c USING(condition_id)
        WHERE c.official_winner IN ('Up','Down')
        ORDER BY a.window_start_sec,a.interval_mins,a.condition_id,a.ts_ms""")
    minutes = read(f"""SELECT * FROM '{DATA}/spot_1m.parquet' WHERE symbol='BTC'
             AND open_ms BETWEEN {start - 1500 * 60000} AND {end} ORDER BY open_ms""")
    bars = [
        Closed1mBar(
            open_ms=int(r.open_ms),
            open=r.open,
            high=r.high,
            low=r.low,
            close=r.close,
            volume=r.volume,
            taker_buy_base=r.taker_buy_base,
        )
        for r in minutes.itertuples(index=False)
    ]
    closes = [b.open_ms + 60000 for b in bars]
    intel_ts, intel = audit._intel_df_to_snaps(
        read(f"""SELECT * FROM '{DATA}/intel.parquet'
        WHERE symbol='BTC' AND ts_ms BETWEEN {start - 180000} AND {end}""")
    )
    config = "btc_15m_convex_rev_v2_paper.json" if v2 else "btc_15m_convex_rev_live.json"
    params = {
        15: ConvexReversalParams(**load_params(CONFIG / config).convex_reversal),
        60: Btc1hHarMrParams(**load_params(CONFIG / "btc_1h_har_mr_taker.json").har_mr_1h),
    }
    rows = []
    seen = set()
    for _, g in df.groupby("condition_id", sort=False):
        key = (g.interval_mins.iloc[0], g.window_start_sec.iloc[0])
        if key in seen:
            continue
        seen.add(key)
        if v2 and key[0] != 15:
            continue
        for lag in (0, 1) if key[0] == 15 and not v2 else (0,):
            row = first_signal(g, params, bars, closes, intel_ts, intel, lag)
            if row:
                rows.append(row)
    print(day, len(seen), len(rows), flush=True)
    return rows


def extract(workers, v2=False):
    files = sorted((DATA / "tape").glob("dt=*.parquet"))
    if len(files) != 90:
        raise ValueError("Expected the full historical_tape_90d archive")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = pool.map(day_signals, files, [v2] * len(files))
        return pd.DataFrame([row for group in groups for row in group])


def verify_v2(signals, workers):
    """Compare paper state machine entries with the original offline selection."""
    expected = signals[
        (signals.iv == 15) & (signals.lag == 0) & signals.age.between(0, 1000)
        & (signals.b0 < signals.a0) & signals.sigma.between(6, 10)
    ]
    observed = extract(workers, v2=True)
    keys = ["ws", "sec", "up", "qty", "cap"]
    pd.testing.assert_frame_equal(
        expected[keys].sort_values("ws").reset_index(drop=True),
        observed[keys].sort_values("ws").reset_index(drop=True),
        check_exact=True,
    )
    print(f"V2 matched {len(observed)} signals against the research selection")
    summary("V2 +2s snapshot, before cash limits", taker(observed, 2))


def taker(signals, delay):
    """One FAK per window, partial fill at displayed best level, no retry."""
    px = signals[f"a{delay}"]
    qty = np.minimum(signals.qty, signals[f"q{delay}"])
    valid = (qty > 0) & (px > 0) & (px <= signals.cap + 1e-9)
    trades = signals.loc[valid].copy()
    trades["filled"] = qty[valid]
    trades["price"] = px[valid]
    trades["fee"] = trades.filled * trades.theta * trades.price * (1 - trades.price)
    trades["cost"] = trades.filled * trades.price + trades.fee
    trades["pnl"] = trades.filled * trades.win - trades.cost
    return trades


def maker(signals, delay, *, touch=False):
    """Counterfactual passive entry only. 1Hz path, not a reconstruction of queue priority."""
    rows = []
    for row in signals.to_dict("records"):
        bid = row["b0"]
        if not (0 < bid < row["a1"] < 1):
            continue  # Post-only arrives at +1s. Crossed or invalid book.
        # Acceptance visible at +2. An earlier cancel waits for that ACK.
        decision = 3
        for h in (1, 2):
            if row[f"r{h}"] <= -1 or row[f"b{h}"] <= bid - 0.02 + 1e-9:
                decision = h
                break
        # At equal timestamps process the observed book before a cancel confirmation.
        end = max(2, decision) + delay
        for h in range(2, end + 1):
            ask = row[f"a{h}"]
            depth = row[f"q{h}"]
            if not (0 < ask <= bid - (0 if touch else 0.01) + 1e-9 and depth > 0):
                continue
            size = min(depth, row["qty"])
            rows.append(
                dict(
                    ws=row["ws"],
                    filled=size,
                    price=bid,
                    fee=0,
                    win=row["win"],
                    cost=size * bid,
                    pnl=size * (row["win"] - bid),
                    race=h > decision,
                )
            )
            break
    return pd.DataFrame(
        rows, columns=["ws", "filled", "price", "fee", "win", "cost", "pnl", "race"]
    )


def daily(trades):
    days = pd.date_range("2026-09-13", "2026-12-11", freq="D")
    return (
        trades.groupby(pd.to_datetime(trades.ws, unit="s").dt.normalize())
        .pnl.sum()
        .reindex(days, fill_value=0)
        .to_numpy()
    )


def interval(pnl):
    # Three consecutive UTC days per block. Include no-trade days.
    blocks = pnl.reshape(-1, 3).sum(axis=1)
    rng = np.random.default_rng(1212)
    sims = rng.choice(blocks, (10000, len(blocks))).sum(axis=1)
    return np.quantile(sims, [0.025, 0.975]).round(2)


def summary(name, g):
    if g.empty:
        print(name, "no fills")
        return
    cum = g.pnl.cumsum()
    dd = (cum.cummax().clip(lower=0) - cum).max()
    pnl = g.pnl.sum()
    qty = g.filled.sum()
    cost = g.cost.sum()
    monthly = g.groupby(pd.to_datetime(g.ws, unit="s").dt.month).pnl.sum().round(2).tolist()
    races = g[g.race] if "race" in g else g.iloc[:0]
    print(
        f"{name:21s} n={len(g):4} WR={g.win.mean():.2%} cost={cost:.2f} fees={g.fee.sum():.2f}"
        f" pnl={pnl:.2f} ROI={pnl / cost:.2%} DD={dd:.2f} edge={100 * pnl / qty:.2f}c"
        f" monthly={monthly} CI={interval(daily(g))} -1c={pnl - 0.01 * qty:.2f}"
        f" race={len(races)}/{races.pnl.sum():.2f}"
    )


def apply_limits(signals, trades, bank=350, settlement_delay=3600):
    """Single BTC 15m sleeve. Release cash and PnL only at assumed settlement."""
    cash = bank
    peak = bank
    day = None
    day_capital = bank
    pending = []
    keep = []
    for r in signals.sort_values("ws").itertuples():
        now = r.ws + r.sec
        if now // 86400 != day:
            day = now // 86400
            # Move any prior-day settlements into opening capital.
            while pending and pending[0][0] < day * 86400:
                cash += pending.pop(0)[1]
            day_capital = cash
        while pending and pending[0][0] <= now:
            cash += pending.pop(0)[1]
        peak = max(cash, peak)
        # Count every outstanding bet as a total loss. Bound before placing, not at fill.
        worst = r.qty * (r.cap + r.theta * r.cap * (1 - r.cap))
        if worst > 0.01 * cash or cash - worst < max(0.97 * day_capital, 0.88 * peak):
            continue
        if r.Index in trades.index:
            t = trades.loc[r.Index]
            keep.append(r.Index)
            cash -= t.cost
            pending.append((r.ws + 900 + settlement_delay, t.filled * t.win))
    return trades.loc[keep]


def experiments(s):
    if s.duplicated(["iv", "ws", "lag"]).any() or (s.cap < s.a0 - 1e-9).any():
        raise ValueError("Duplicate window or a signal outside its order cap")
    c = s[(s.iv == 15) & (s.lag == 0)]
    lagged = s[
        (s.iv == 15)
        & (s.lag == 1)
        & s.age.between(0, 1000)
        & (s.b0 < s.a0)
        & s.sigma.between(6, 10)
    ]
    for delay in (1, 2, 3, 5):
        summary(f"spot lag 1s +{delay}s", taker(lagged, delay))
    har = s[s.iv == 60]
    clean = c[c.age.between(0, 1000) & (c.b0 < c.a0)]
    candidate = clean[clean.sigma.between(6, 10)]
    for name, signals in [("HAR", har), ("CREV", c), ("CREV-age", clean), ("moderate", candidate)]:
        print(name, "signals", len(signals))
        for delay in (1, 2, 3, 5):
            trades = taker(signals, delay)
            summary(f"{name} +{delay}s", trades)
            if delay == 2:
                print(
                    "mean fair",
                    trades.fair.mean(),
                    "mean ask",
                    trades.price.mean(),
                    "partial",
                    sum(trades.filled < trades.qty),
                    "qty",
                    trades.filled.sum(),
                    "wins",
                    trades.win.sum(),
                    "best 3 days removed",
                    np.sort(daily(trades))[:-3].sum(),
                )
    base = taker(c, 2)
    chosen = taker(candidate, 2)
    for delay in (60, 900, 3600):
        summary(f"risk settle +{delay}s", apply_limits(candidate, chosen, settlement_delay=delay))
    print("signal misses WR", candidate.loc[~candidate.index.isin(chosen.index)].win.mean())
    print("winner/loser mean", chosen.groupby("win").pnl.mean())
    print(
        "win weighted",
        sum(chosen.win * chosen.filled) / sum(chosen.filled),
        "avg cost",
        chosen.cost.sum() / chosen.filled.sum(),
    )
    print("worst loss run", (1 - chosen.win).groupby(chosen.win.cumsum()).sum().max())
    print("paired PnL difference CI", interval(daily(chosen) - daily(base)))
    for lo, hi in [(5, 10), (7, 10), (6, 9), (6, 11), (5, 11)]:
        summary(f"sigma {lo}..{hi}", taker(clean[clean.sigma.between(lo, hi)], 2))
    for touch in (False, True):
        for delay in (0, 1, 3, 5, 8):
            summary(
                f"{'touch' if touch else 'cross'} cancel +{delay}s",
                maker(candidate, delay, touch=touch),
            )


def snapshot():
    def read(name):
        return pd.read_csv(SNAP / f"{name}.csv.gz")

    manifest = json.loads((CONFIG / "live_service_btc_hybrid_1h_har.json").read_text())
    ids = [x["id"] for x in manifest["strategies"] if x["enabled"] and x["mode"] == "live"]
    w = read("window_results")
    w = w[(w["mode"] == "LIVE") & w.strategy_id.isin(ids) & (w.total_cost > 0)].copy()
    cat = audit.read_duckdb_sql(
        f"SELECT condition_id, official_winner FROM '{DATA}/catalog.parquet'"
    )
    w = w.merge(cat, on="condition_id", how="left", validate="many_to_one")
    w["mismatch"] = w.official_winner.notna() & (w.winner != w.official_winner)
    w["checked"] = np.where(
        w.mismatch,
        w.merged_shares
        + np.where(w.official_winner == "Up", w.up_shares, w.dn_shares)
        - w.total_cost,
        w.net_pnl,
    )
    print(
        w.assign(win=w.net_pnl > 0)
        .groupby("strategy_id")
        .agg(
            windows=("win", "size"),
            wins=("win", "sum"),
            cost=("total_cost", "sum"),
            pnl=("net_pnl", "sum"),
            matched=("official_winner", "count"),
            diff=("mismatch", "sum"),
            checked=("checked", "sum"),
        )
        .round(4)
        .to_string()
    )
    print(w[["net_pnl", "total_cost", "checked"]].sum())
    print(w[w.mismatch][["settled_at_bj", "net_pnl", "checked", "resolution_source"]])
    f = read("fills")
    f = f[(f["mode"] == "LIVE") & f.strategy_id.isin(ids)].merge(
        w[["strategy_id", "condition_id", "winner"]],
        on=["strategy_id", "condition_id"],
        validate="many_to_one",
    )
    # Historical fills.notional includes fees. Do not subtract them twice.
    f["leg"] = f.qty * (f.outcome == f.winner) - f.notional
    print(
        "deep discount",
        f[(f.price < 0.35) & (f.qty > 10) & (f.liquidity == "TAKER")]
        .groupby("strategy_id")
        .leg.agg(["size", "sum"]),
    )
    classic = f[f.strategy_id == "POLY-LIVE-CLASSIC5M"]
    print(classic.groupby(["liquidity", "intent", "adverse_inflight"]).leg.agg(["size", "sum"]))
    build = classic[(classic.intent == "BUILD") & (classic.liquidity == "MAKER")].copy()
    build["ts_ms"] = (
        pd.to_datetime(build.ts_utc, utc=True, format="mixed")
        .astype("datetime64[ms, UTC]")
        .astype("int64")
    )
    cols = ["condition_id", "strategy_id", "ts_ms", "up_bid", "up_ask", "dn_bid", "dn_ask"]
    tape = pd.read_csv(SNAP / "market_tape.csv.gz", usecols=cols)
    b = tape[tape.strategy_id == "POLY-ALMACH-BTC5M"].sort_values("ts_ms")
    for h in [1, 3, 5, 10]:
        build["target"] = build.ts_ms + 1000 * h
        m = pd.merge_asof(
            build.sort_values("target"),
            b,
            by="condition_id",
            left_on="target",
            right_on="ts_ms",
            tolerance=1500,
            direction="forward",
        )
        m["mark"] = 100 * (
            (m.up_bid + m.up_ask).where(m.outcome == "Up", m.dn_bid + m.dn_ask) / 2 - m.price
        )
        print(h, m.groupby("adverse_inflight").mark.agg(["count", "mean"]))
    e = read("order_events")
    keys = ["strategy_id", "condition_id", "order_id"]
    v = e.pivot_table(index=keys, columns="event_type", values="ts_ms", aggfunc="min")
    v = v[v.SUBMIT_MAKER.notna()].copy()
    v["decision"] = v[["CANCEL_QUEUED", "CANCEL_SENT"]].min(axis=1)
    v["exposure"] = v.CANCELED - v.decision
    v["sent"] = v.CANCELED - v.CANCEL_SENT
    v["last_fill"] = e[e.event_type == "FILLED"].groupby(keys).ts_ms.max()
    v["race"] = v.last_fill >= v.decision
    print(
        "fill report lag after first cancel ack (ms)",
        (v.last_fill - v.CANCELED)[v.last_fill > v.CANCELED].tolist(),
    )
    print(v[["sent", "exposure"]].describe(percentiles=[0.5, 0.9, 0.95, 0.99]))
    print(v[v.decision.notna()].groupby(v.CANCEL_QUEUED.notna()).race.agg(["size", "sum"]))
    old = v.xs("POLY-MM-BTC5M")
    print(old.groupby(old.CANCEL_QUEUED.notna()).exposure.describe(percentiles=[0.5, 0.95]))
    # Stress old accepted BUILD quotes on their own 5m tape. Never assume all crosses fill.
    orders = e[(e.event_type == "SUBMIT_MAKER") & (e.intent == "BUILD")].set_index(keys)
    orders = (
        orders.join(v[["ACCEPTED", "decision"]])
        .xs("POLY-MM-BTC5M")
        .dropna(subset=["ACCEPTED", "decision"])
    )
    books = tape[tape.strategy_id == "POLY-MM-BTC5M"].groupby("condition_id")
    probes = []
    for (cid, _), r in orders.iterrows():
        if cid not in books.groups:
            continue
        book = books.get_group(cid)
        t0 = max(r.ACCEPTED, r.decision)
        ask = book.up_ask if r.outcome == "Up" else book.dn_ask
        dt = book.ts_ms - t0
        path = dt[(dt > 0) & (dt <= 8000) & (ask > 0)].sort_values()
        # Require coverage throughout the stress horizon, using the same cohort.
        if path.empty or path.max() < 6500 or np.diff(np.r_[0, path]).max() > 1800:
            continue
        crossed = path[ask.loc[path.index] <= r.price + 1e-9]
        probes.append(crossed.min() if len(crossed) else math.inf)
    print(
        "old 5m exposure probes",
        len(probes),
        {h: int(sum(t <= 1000 * h for t in probes)) for h in (1, 3, 5, 8)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", type=Path, default=DATA.parent / "first_signal.csv")
    parser.add_argument("--reuse", action="store_true", help="Read previous extract")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-v2", action="store_true", help="Compare V2 with cached signals")
    args = parser.parse_args()
    os.environ.setdefault("OPENCODE_TMP", tempfile.gettempdir())
    if args.verify_v2:
        verify_v2(pd.read_csv(args.signals), args.workers)
        raise SystemExit(0)
    if not args.reuse:
        extract(args.workers).to_csv(args.signals, index=False)
    experiments(pd.read_csv(args.signals))
    snapshot()
