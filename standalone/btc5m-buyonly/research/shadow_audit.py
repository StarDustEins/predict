"""Evaluate only fully captured windows, with local receipt clocks separate from venue labels."""

import gzip
import json
import math
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from almach_signal import Context, decide, settle

from btc5m_buyonly.state_machine import BookTop


def stream(path):
    with gzip.open(path, "rt") as f:
        for row in f:
            yield json.loads(row)


def quantiles(xs):
    if not xs:
        return {}
    ordered = sorted(xs)
    return {str(k): ordered[math.ceil(len(ordered) * k / 100) - 1] for k in (50, 90, 95, 99)}


def spot_data(path, start=None):
    bars = {}
    history = path / "seed.json"
    for file in (history, path / "warm.json"):
        if not file.exists():
            continue
        data = json.loads(file.read_text())
        for k in data["bars"][:-1]:
            end = k[6] + 1
            if end <= data["received"]:
                bars.setdefault(end // 1000, (data["received"], float(k[4])))
    lags = []
    for arrival, msg in stream(path / "spot.jsonl.gz"):
        if not isinstance(msg, dict) or not msg["k"]["x"]:
            continue
        k = msg["k"]
        end = k["T"] + 1
        if end % 1000 or k["i"] != "1s":
            raise ValueError("Invalid closed candle")
        if end // 1000 not in bars or arrival < bars[end // 1000][0]:
            bars[end // 1000] = (arrival, float(k["c"]))
        if start is None or start * 1000 < end <= (start + 300) * 1000:
            lags.append(arrival - end)
    return bars, lags


class Depth:
    def __init__(self):
        self.sides = {"BUY": {}, "SELL": {}}
        self.ready = False

    def update(self, event, kind):
        if kind == "book":
            for side, field in (("BUY", "bids"), ("SELL", "asks")):
                self.sides[side] = {float(x["price"]): float(x["size"]) for x in event[field]}
            self.ready = True
            bid = max(self.sides["BUY"], default=0.0)
            ask = min(self.sides["SELL"], default=1.0)
        else:
            if kind == "price_change":
                self.sides[event["side"]][float(event["price"])] = float(event["size"])
            bid = float(event["best_bid"])
            ask = float(event["best_ask"])
        if not self.ready or not 0 < bid < ask < 1:
            return BookTop(0, 0)
        return BookTop(bid, ask, self.sides["BUY"].get(bid, 0.0), self.sides["SELL"].get(ask, 0.0))


def boundary_quote(event, kind):
    """Keep a diagnostic copy of the endpoints that Depth rejects for trading."""
    if kind == "book":
        bid = max((float(x["price"]) for x in event["bids"]), default=0)
        ask = min((float(x["price"]) for x in event["asks"]), default=1)
    else:
        bid, ask = float(event["best_bid"]), float(event["best_ask"])
    if 0 <= bid < ask <= 1 and (bid == 0 or ask == 1):
        return bid, ask
    return None


def orderbooks(path, tokens, start):
    levels = defaultdict(Depth)
    changes = defaultdict(list)
    lags = []
    for recv, payload in stream(path / "poly.jsonl.gz"):
        if isinstance(payload, str):
            levels.clear()
            for asset in tokens.values():
                changes[asset].append((recv, recv, BookTop(0, 0)))
            continue
        for event in payload if isinstance(payload, list) else [payload]:
            kind = event.get("event_type")
            if kind not in ("price_change", "book", "best_bid_ask"):
                continue
            stamp = int(event["timestamp"])
            for item in event.get("price_changes", [event]):
                asset = item["asset_id"]
                if asset not in tokens.values():
                    continue
                top = levels[asset].update(item, kind)
                boundary = None
                if not top.ask and levels[asset].ready:
                    boundary = boundary_quote(item, kind)
                changes[asset].append((recv, stamp, top, boundary))
                if (
                    kind == "price_change"
                    and asset == tokens["Up"]
                    and start * 1000 <= stamp < (start + 300) * 1000
                ):
                    lags.append(recv - stamp)
    return changes, lags


def venue_at(path, token, at):
    """Event-clock label only. Rebuild depth in timestamp order through the target."""
    updates = []
    last_full = -1
    for recv, payload in stream(path / "poly.jsonl.gz"):
        if isinstance(payload, str):
            if recv <= at:
                updates.clear()
                last_full = -1
            continue
        for event in payload if isinstance(payload, list) else [payload]:
            kind = event.get("event_type")
            if kind not in ("price_change", "book", "best_bid_ask"):
                continue
            stamp = int(event["timestamp"])
            if not last_full <= stamp <= at:
                continue
            for item in event.get("price_changes", [event]):
                if item["asset_id"] != token:
                    continue
                if kind == "book":
                    last_full = stamp
                    updates = [r for r in updates if r[0] > stamp]
                updates.append((stamp, kind, item))
    if last_full < 0:
        return BookTop(0, 0), None
    depth = Depth()
    for stamp, kind, item in sorted(updates, key=lambda r: r[0]):
        top = depth.update(item, kind)
        age = at - stamp
    return (top if age <= 1500 else BookTop(0, 0)), age


def timeline(events, column, *, diagnostics=False):
    ordered = sorted(events, key=lambda x: x[column])
    times = [r[column] for r in ordered]

    def at(ms):
        idx = bisect_right(times, ms) - 1
        if idx < 0:
            return (BookTop(0, 0), None, None) if diagnostics else (BookTop(0, 0), None)
        row = ordered[idx]
        recv, stamp, top = row[:3]
        age = ms - stamp
        if not 0 <= age <= 1500 or ms - recv > 1500:
            return (BookTop(0, 0), age, None) if diagnostics else (BookTop(0, 0), age)
        if diagnostics:
            return top, age, row[3] if len(row) > 3 else None
        return top, age

    return at


def explain(tick, prob, move, up, down, ages):
    """Attribute each scheduled check to one reason. Only decide() can emit an intent."""
    side = up if move > 0 else down
    fair = prob if move > 0 else 1 - prob
    record = dict(
        tick=tick,
        ages=ages,
        up=asdict(up),
        down=asdict(down),
        move=move,
        fair=fair,
        possible=abs(move) >= 2 and fair >= 0.58,
    )
    intent = None
    if not up.ask or not down.ask:
        if None in ages:
            reason = "book_absent"
        elif min(ages) < 0:
            reason = "future_timestamp"
        elif max(ages) > 1500:
            reason = "book_stale"
        else:
            reason = "book_invalid"
    else:
        intent = decide(tick, prob, move, up, down)
        if intent:
            reason = "qualified"
        elif abs(move) < 2:
            reason = "move"
        elif not 0.53 <= side.ask <= 0.82:
            reason = "price"
        elif side.ask_size <= 0:
            reason = "depth"
        elif side.ask - side.bid > 0.030001:
            reason = "spread"
        elif fair - side.ask < 0.05:
            reason = "edge"
        else:
            reason = "other"
    return intent, dict(record, reason=reason)


def audit(path):
    ids = json.loads((path / "ids.json").read_text())
    # The first market was already open when capture began.
    slug = max(ids, key=lambda x: int(x.split("-")[-1]))
    s = int(slug.split("-")[-1])
    bars, lags = spot_data(path, s)
    changes, book_lags = orderbooks(path, ids[slug], s)
    if any(t not in bars for t in range(s - 900, s + 270)):
        raise ValueError("Spot gap, do not backfill from future prices")
    if any(
        not changes[asset]
        or changes[asset][0][0] > s * 1000
        or changes[asset][-1][0] < (s + 270) * 1000
        for asset in ids[slug].values()
    ):
        raise ValueError("Incomplete market capture")
    local = {
        side: timeline(changes[asset], 0, diagnostics=True) for side, asset in ids[slug].items()
    }
    ctx = Context.at_open([bars[t][1] for t in range(s - 900, s + 1)])
    warm_ready = max(bars[t][0] for t in range(s - 900, s + 1))
    report = dict(
        s=s,
        spot_count=len(lags),
        spot_ms=quantiles(lags),
        market_count=len(book_lags),
        poly_ms=quantiles(book_lags),
        anchor=ctx.anchor,
        decisions={},
    )
    for delay in (100, 300, 600):
        counts = defaultdict(int)
        checks = []
        signal = None
        trace = []
        for sec in range(12, 270):
            trace.append(None)
            now = (s + sec) * 1000 + delay
            tick = sec * 10 + delay // 100
            counts["seconds"] += 1
            if warm_ready > now or max(bars[t][0] for t in range(s, s + sec + 1)) > now:
                counts["late_spot"] += 1
                checks.append(dict(tick=tick, reason="late_spot"))
                continue
            up, age_u, limit_u = local["Up"](now)
            down, age_d, limit_d = local["Down"](now)
            closes = [bars[t][1] for t in range(s, s + sec + 1)]
            move = math.log(closes[-1] / closes[-4]) * 1e4
            prob = ctx.fair(closes, sec + delay / 1000)
            intent, detail = explain(tick, prob, move, up, down, (age_u, age_d))
            if detail["reason"] == "book_invalid" and (limit_u or limit_d):
                detail.update(reason="book_boundary", boundary={"Up": limit_u, "Down": limit_d})
            checks.append(detail)
            if not up.ask or not down.ask:
                counts["missing_book"] += 1
                counts["missing_at_possible_move"] += int(detail["possible"])
                continue
            counts["both"] += 1
            trace[-1] = [age_u, age_d]
            if max(age_u, age_d) <= 300:
                counts["fresh"] += 1
            if intent and signal is None:
                side = "Up" if intent.up else "Down"
                signal = dict(**asdict(intent), age=age_u if intent.up else age_d, arrival={})
                for lag in (500, 1000, 2000):
                    book, age = venue_at(path, ids[slug][side], now + lag)
                    q, c = settle(book, intent)
                    signal["arrival"][lag] = dict(qty=q, cost=c, age=age)
        (path / f"trace_{delay}.json").write_text(json.dumps(trace))
        (path / f"checks_{delay}.json").write_text(json.dumps(checks))
        report["decisions"][delay] = dict(
            counts=counts, first=signal, reasons=Counter(r["reason"] for r in checks)
        )
    (path / "audit.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
