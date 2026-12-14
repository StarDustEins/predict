"""Offline audit for filled ConvexRev 5m orders. Does not load a trading node or account."""

import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import fmean

from poly_mm.convex_reversal import compute_causal_regime_stats
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker, effective_taker_ask
from poly_mm.intel import student_t_cdf_df12


def timers(lines, condition):
    hits = []
    for line in lines:
        if condition not in line:
            continue
        m = re.search(
            r"(\d{4}-\d\d-\d\dT[\d:.]+Z).*?Order(Initialized|Filled|Rejected)\(.*?client_order_id=([^,]+)",
            line,
        )
        if m:
            hits.append((datetime.fromisoformat(m[1]).timestamp(), m[2], m[3]))
    if not hits:
        return None, 0
    (final,) = [h[2] for h in hits if h[1] == "Filled"]
    (when,) = [h[0] for h in hits if h[1] == "Initialized" and h[2] == final]
    return when, sum(t < when and typ == "Rejected" for t, typ, _ in hits)


def bp(a, b):
    return 10000 * math.log(a / b)


def prior_average(prices, start):
    # End times of closed seconds, including the close just before the start.
    return fmean(prices[t] for t in range(start - 59, start + 1))


def post_entry_path(prices, start, sec, side, anchor):
    """Ex-post path diagnostic. Never used to compute a signal."""
    gaps = [side * bp(prices[i], anchor) for i in range(sec + 1, start + 301)]
    return dict(
        best_gap=max(gaps),
        favorable_seconds=sum(x > 0 for x in gaps),
        final_minute_best_gap=max(gaps[-60:]),
    )


def reprice(old, gap, sigma, tau, ask):
    """Hold cost and the Student-t link fixed. Vary only anchor and time scale."""
    if tau < 60:
        return {}
    unit = effective_taker_ask(ask, 0.05)
    # With a final 60s average, Brownian variance scales with tau-60+60/3.
    return dict(
        instant=student_t_cdf_df12(old / (sigma * math.sqrt(tau / 60))) - unit,
        anchor_only=student_t_cdf_df12(gap / (sigma * math.sqrt(tau / 60))) - unit,
        averaged=student_t_cdf_df12(gap / (sigma * math.sqrt((tau - 40) / 60))) - unit,
    )


def audit(path, fill, lines):
    f = fill
    when = datetime.fromisoformat(f["ts_utc"]).timestamp()
    s = int(when) // 300 * 300

    def load(k):
        return json.loads((path / f"{s}.{k}.json").read_text())

    submit, rejected = timers(lines, f["condition_id"])
    precise = submit is not None
    if not precise:
        if f["submit_to_fill_ms"] is not None:
            raise ValueError("Missing order history")
        submit = when
    elif abs(when - submit - f["submit_to_fill_ms"] / 1000) > 0.05:
        raise ValueError("Bad order pairing")
    tau = s + 300 - submit
    sec = int(submit)
    side = 1 if f["outcome"] == "Up" else -1
    bars = load("sec")
    prices = {int(x[6] + 1) // 1000: float(x[4]) for x in bars}
    if len(bars) != 960 or set(prices) != set(range(s - 659, s + 301)):
        raise ValueError("Spot gap")
    anchor = prior_average(prices, s)
    spot = prices[sec]
    ret = {str(n): side * bp(spot, prices[sec - n]) for n in (3, 10, 30, 60, 120, 300)}
    if precise:
        ticks = load("trades")

        def last(ms):
            point = next(x for x in reversed(ticks) if x["T"] <= ms)
            if ms - point["T"] > 3000:
                raise ValueError("Stale proxy")
            return float(point["p"])

        at = int(submit * 1000)
        spot = last(at)
        for n in (3, 10):
            ret[str(n)] = side * bp(spot, last(at - n * 1000))
    minute = [
        Closed1mBar(x[0], *map(float, x[1:6])) for x in load("minute") if x[6] + 1 <= submit * 1000
    ]
    if len(minute) < 60 or any(
        b.open_ms - a.open_ms != 60000 for a, b in zip(minute, minute[1:], strict=False)
    ):
        raise ValueError("Bar gap")
    tracker = HarMr1hTracker()
    tracker.seed_closed_1m_bars(minute, now_ns=int(submit * 1e9))
    stats = compute_causal_regime_stats(tracker, int(submit * 1e9))
    sigma = stats.sigma_1m_bps
    old = side * bp(spot, f["spot_open"])
    gap = side * bp(spot, anchor)
    ev = reprice(old, gap, sigma, tau, f["signal_ask"]) if precise else {}
    # Outcomes are accessed only after building features.
    (event,) = load("gamma")
    (market,) = event["markets"]
    label = json.loads(market["outcomes"])[
        list(map(float, json.loads(market["outcomePrices"]))).index(1.0)
    ]
    meta = event["eventMetadata"]
    ptb, final = map(float, (meta["priceToBeat"], meta["finalPrice"]))
    if (
        market["conditionId"] != f["condition_id"]
        or not market["closed"]
        or label != f["winner"]
        or label != ("Up" if final >= ptb else "Down")
    ):
        raise ValueError("Resolution mismatch")
    return dict(
        t=f["ts_bj"],
        s=s,
        side=f["outcome"],
        winner=label,
        net=f["net_pnl"],
        ask=f["signal_ask"],
        price=f["price"],
        ts_source="initialized" if precise else "fill",
        tau=tau,
        rejected=rejected,
        spot=spot,
        ledger_anchor=f["spot_open"],
        twap=anchor,
        instant_gap=old,
        twap_gap=gap,
        ret=ret,
        sigma=sigma,
        vr=stats.vr_5m,
        er=stats.er_30m,
        ev=ev,
        ptb=ptb,
        final=final,
        proxy_close=prior_average(prices, s + 300),
        post_entry=post_entry_path(prices, s, sec, side, anchor),
        fingerprint=f["config_fingerprint"],
    )


def main(path):
    lines = (path / "orders.log").read_text().splitlines()
    rows = [audit(path, f, lines) for f in json.loads((path / "history.json").read_text())]
    if len({r["s"] for r in rows}) != len(rows):
        raise ValueError("Duplicate settlement")
    (path / "review.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(
            r["t"],
            r["side"],
            round(r["tau"]),
            r["rejected"],
            *[
                round(x, 2)
                for x in (
                    r["instant_gap"],
                    r["twap_gap"],
                    *r["ret"].values(),
                    r["sigma"],
                    r["vr"],
                    r["er"],
                    *r["ev"].values(),
                )
            ],
            round(r["net"], 2),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
