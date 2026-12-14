"""Read-only Turn fill mirror. Public market data in, local paper ledger out."""

import asyncio
import json
import math
import os
import subprocess
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import psycopg
import websockets
import websockets.exceptions

if __package__:
    from .btc5m_public_quotes import WS, market_for
else:
    from btc5m_public_quotes import WS, market_for

PARENT = "POLY-PAPER-RGMM5TURN"
VERSION = "55228fc78fdb"
STRATEGY = "POLY-PAPER-RGMM5REFILL"
ROOT = Path("data/refill")
FILLS = """SELECT id,condition_id,outcome,qty,price,fee,notional,
extract(epoch from ts_utc::timestamptz),submit_to_fill_ms
FROM fills WHERE strategy_id=%s AND mode='PAPER' AND config_fingerprint=%s
AND symbol='BTC' AND interval_mins=5 AND side='BUY' AND intent='BUILD'
AND ts_utc::timestamptz>=to_timestamp(%s) ORDER BY id"""
WINNER = """SELECT winner FROM window_results
WHERE strategy_id=%s AND mode='PAPER' AND config_fingerprint=%s AND condition_id=%s
AND resolution_source IN ('onchain_instrument_close','onchain_position_closed',
'onchain_clob_resolved') AND winner IN ('Up','Down')"""


def save(name, data):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def px(value):
    return round(float(value) * 10000)


class Feed:
    def __init__(self, cid, labels):
        self.cid = cid
        self.labels = labels
        self.levels = {"Up": {}, "Down": {}}
        self.books = {"Up": deque(maxlen=50000), "Down": deque(maxlen=50000)}
        self.prints = deque(maxlen=50000)
        self.count = 0

    def update(self, event, ms):
        if event.get("market") != self.cid:
            return
        kind = event.get("event_type")
        rows = event["price_changes"] if kind == "price_change" else [event]
        for row in rows:
            side = self.labels.get(row.get("asset_id"))
            if not side:
                continue
            levels = self.levels[side]
            if kind == "last_trade_price":
                if row["side"] in ("BUY", "SELL") and float(row["size"]) > 0:
                    self.prints.append(
                        (ms, side, row["side"], px(row["price"]), float(row["size"]))
                    )
                continue
            if kind == "book":
                levels.clear()
                levels.update(
                    (px(x["price"]), float(x["size"])) for x in row["bids"] if float(x["size"]) > 0
                )
                bid = max(levels, default=0)
            elif kind in ("price_change", "best_bid_ask"):
                if kind == "price_change" and row["side"] == "BUY":
                    price, size = px(row["price"]), float(row["size"])
                    if size > 0:
                        levels[price] = size
                    else:
                        levels.pop(price, None)
                bid = px(row.get("best_bid") or 0)
            else:
                continue
            self.books[side].append((ms, bid, levels.get(bid, 0)))
            self.count += 1

    def quote(self, side, at):
        for ms, bid, qty in reversed(self.books[side].copy()):
            if ms <= at:
                if at - ms <= 1500 and 0 < bid < 10000 and 0 < qty < math.inf:
                    return bid, qty
                break
        return None

    def classify(self, side, signal):
        tick = int(signal) // 100 * 100
        start = tick - 10000
        first, last = self.quote(side, start), self.quote(side, tick)
        if not first or not last:
            return {"reason": "missing_depth"}
        buckets = defaultdict(float)
        hits = set()
        for stamp, token, action, price, size in self.prints.copy():
            if start <= stamp < tick:
                t = stamp // 100 * 100
                buy = (token == side) == (action == "BUY")
                buckets[t] += size if buy else -size
                prior = self.quote(side, t)
                if not buy and prior and prior[0] == (price if token == side else 10000 - price):
                    hits.add(t)
        refills = 0
        for t in hits:
            if t + 1000 > tick:
                continue
            prev = self.quote(side, t)
            after = self.quote(side, t + 100)
            restored = self.quote(side, t + 1000)
            if (
                after
                and restored
                and prev[0] == after[0] == restored[0]
                and after[1] < prev[1] <= restored[1]
            ):
                refills += 1
        pressure = len({(t - start) // 1000 for t, q in buckets.items() if q < 0})
        flow = sum(buckets.values())
        held = last[0] >= first[0]
        passed = flow < 0 and pressure >= 3 and held and refills > 0
        return dict(
            reason="refill" if passed else "filtered",
            flow=flow,
            pressure=pressure,
            held=held,
            refills=refills,
        )


def exit_fill(position, decision, arrival):
    sold = proceeds = fee = 0.0
    if decision and arrival and arrival[0] >= decision[0] - 200:
        sold = min(position["qty"], arrival[1])
        price = arrival[0] / 10000
        fee = round(sold * 0.05 * price * (1 - price), 5)
        proceeds = sold * price - fee
    position.update(
        sold=sold,
        exit_fee=fee,
        proceeds=proceeds,
        remaining=position["qty"] - sold,
        decision=decision,
        arrival=arrival,
        state="pending",
    )
    if sold == position["qty"]:
        position["exit_net"] = round(proceeds - position["cost"], 6)


def settle(position, winner):
    won = float(position["side"] == winner)
    position.update(
        winner=winner,
        state="settled",
        net=round(position["proceeds"] + position["remaining"] * won - position["cost"], 6),
        hold_net=round(position["qty"] * won - position["cost"], 6),
    )


async def stream(state):
    while True:
        start = int(time.time()) // 300 * 300
        try:
            cid, labels = await asyncio.to_thread(market_for, start)
            if set(labels.values()) != {"Up", "Down"}:
                raise ValueError("unexpected market outcomes")
            async with websockets.connect(WS, open_timeout=6, close_timeout=2) as ws:
                await ws.send(
                    json.dumps(
                        dict(assets_ids=list(labels), type="market", custom_feature_enabled=True)
                    )
                )
                feed = Feed(cid, labels)
                state["feed"] = feed
                ping = time.monotonic() + 8
                while time.time() < start + 300:
                    if time.monotonic() >= ping:
                        await ws.send("PING")
                        ping = time.monotonic() + 8
                    raw = await asyncio.wait_for(ws.recv(), timeout=6)
                    stamp = time.time_ns() // 1000000
                    if raw == "PONG":
                        continue
                    events = json.loads(raw)
                    for event in events if isinstance(events, list) else [events]:
                        feed.update(event, stamp)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            subprocess.CalledProcessError,
            websockets.exceptions.WebSocketException,
        ) as exc:
            state["disconnects"] += 1
            print("feed reset", type(exc).__name__, flush=True)
            state["feed"] = None
            await asyncio.sleep(1)
        finally:
            state["feed"] = None


def row_to_position(row, feed, now):
    fid, cid, side, qty, price, fee, cost, ts, delay = row
    at = round(float(ts) * 1000)
    p = dict(
        strategy=STRATEGY,
        mode="PAPER",
        parent_id=fid,
        cid=cid,
        side=side,
        qty=float(qty),
        price=float(price),
        fee=float(fee),
        cost=float(cost),
        fill_ms=at,
        state="skip",
    )
    if (
        not feed
        or feed.cid != cid
        or delay is None
        or not 0 <= float(delay) < 5000
        or not 0 < float(qty) <= 5
    ):
        return p | {"reason": "invalid_source"}
    if now >= at + 10000:
        return p | {"reason": "late_source"}
    p.update(feed.classify(side, at - float(delay)))
    if p["reason"] == "refill":
        p["state"] = "open"
    return p


def monitor(state, stop):
    ROOT.mkdir(parents=True, exist_ok=True)
    records = {int(f.stem): json.loads(f.read_text()) for f in ROOT.glob("[0-9]*.json")}
    since = int(time.time())
    poll = 0
    with psycopg.connect(
        os.environ["POLY_MM_PG_DSN"],
        autocommit=True,
        options="-c default_transaction_read_only=on -c statement_timeout=3000",
    ) as db:
        while not stop.is_set():
            feed = state["feed"]
            for row in db.execute(FILLS, (PARENT, VERSION, max(since, int(time.time()) - 60))):
                if row[0] not in records:
                    p = row_to_position(row, feed, time.time() * 1000)
                    save(f"{row[0]}.json", p)
                    records[row[0]] = p
            for fid, p in records.items():
                if p["state"] == "open" and time.time() * 1000 >= p["fill_ms"] + 10400:
                    due = p["fill_ms"] + 10000
                    valid = feed and feed.cid == p["cid"]
                    exit_fill(
                        p,
                        feed.quote(p["side"], due) if valid else None,
                        feed.quote(p["side"], due + 400) if valid else None,
                    )
                    save(f"{fid}.json", p)
                if p["state"] == "pending" and poll % 30 == 0:
                    result = db.execute(WINNER, (PARENT, VERSION, p["cid"])).fetchone()
                    if result:
                        settle(p, result[0])
                        save(f"{fid}.json", p)
            if poll % 5 == 0:
                save(
                    "status.json",
                    dict(
                        strategy=STRATEGY,
                        mode="PAPER",
                        updated=time.time(),
                        cid=feed.cid if feed else None,
                        quotes=feed.count if feed else 0,
                        trades=len(feed.prints) if feed else 0,
                        disconnects=state["disconnects"],
                        parent_fills=len(records),
                        accepted=sum(x["state"] != "skip" for x in records.values()),
                        settled=sum(x["state"] == "settled" for x in records.values()),
                        net=sum(x.get("net", 0) for x in records.values()),
                    ),
                )
            poll += 1
            stop.wait(1)


async def main():
    state = {"feed": None, "disconnects": 0}
    stop = threading.Event()
    try:
        await asyncio.gather(stream(state), asyncio.to_thread(monitor, state, stop))
    finally:
        stop.set()


if __name__ == "__main__":
    asyncio.run(main())
