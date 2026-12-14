"""Finite public BTC paper trial. No wallet, user feed, key loading or order methods."""

import asyncio
import gzip
import json
import math
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import httpx
import websockets
from almach_signal import Context
from public_shadow import MARKET, SPOT, now
from shadow_audit import BookTop, Depth, boundary_quote, explain

GAMMA = "https://gamma-api.polymarket.com/markets"
BARS = "https://data-api.binance.vision/api/v3/klines"
BLOCKED = {13, 14, 15, 16, 21, 22, 23}
PERIOD = 14 * 86400
SCENARIOS = ((500, False), (500, True), (1000, False), (1000, True), (2000, False))
MAIN = "1000_persist"


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def store(path, data):
    atomic(path, json.dumps(data, separators=(",", ":"), allow_nan=False).encode())


def emit(event, **info):
    print(json.dumps(dict(event=event, at=now(), **info)), flush=True)


async def until(target):
    await asyncio.sleep(max(0, (target - now()) / 1000))


async def fetch(client, url, **params):
    r = await client.get(url, params=params)
    r.raise_for_status()
    return r.json()


async def market(client, s):
    slug = f"btc-updown-5m-{s}"
    (m,) = await fetch(client, GAMMA, slug=slug)
    terms = m["feeSchedule"]
    if (
        m["slug"] != slug
        or m["closed"]
        or not m["acceptingOrders"]
        or terms["rate"] != 0.05
        or terms["exponent"] != 1
        or not terms["takerOnly"]
    ):
        raise ValueError("Market or fee change")
    tokens = dict(zip(json.loads(m["outcomes"]), json.loads(m["clobTokenIds"]), strict=True))
    if set(tokens) != {"Up", "Down"} or len(set(tokens.values())) != 2:
        raise ValueError("Unknown outcomes")
    return m["conditionId"], tokens


async def seed(client, s):
    data = await fetch(
        client, BARS, symbol="BTCUSDT", interval="1s", endTime=s * 1000 - 1, limit=901
    )
    if [x[6] + 1 for x in data] != list(range((s - 900) * 1000, (s + 1) * 1000, 1000)):
        raise ValueError("Missing history")
    return [float(x[4]) for x in data]


class Tape:
    """One last received update per 100ms slot. No raw feed stored between markets."""

    def __init__(self, s, tokens):
        self.start = s * 1000
        self.sides = {token: side for side, token in tokens.items()}
        self.depth = {k: Depth() for k in self.sides}
        self.events = {side: {} for side in tokens}
        self.spot = {}

    def push(self, received, data):
        # Round up. Data received even 1ms late cannot influence the earlier decision.
        slot = max(0, (received - self.start + 99) // 100)
        if slot > 2730:
            return
        for e in data if isinstance(data, list) else [data]:
            kind = e.get("event_type")
            if kind not in ("book", "price_change", "best_bid_ask"):
                continue
            for item in e.get("price_changes", [e]):
                asset = item["asset_id"]
                if asset not in self.sides:
                    continue
                depth = self.depth[asset]
                top = depth.update(item, kind)
                endpoint = boundary_quote(item, kind) if depth.ready and not top.ask else None
                self.events[self.sides[asset]][slot] = (
                    received,
                    int(e["timestamp"]),
                    top,
                    endpoint,
                )

    def at(self, side, tick):
        at = self.start + tick * 100
        for i in range(tick, max(-1, tick - 16), -1):
            row = self.events[side].get(i)
            if row:
                recv, stamp, book, endpoint = row
                age = at - stamp
                if 0 <= age <= 1500 and 0 <= at - recv <= 1500:
                    return book, age, endpoint
                return BookTop(0, 0), age, None
        return BookTop(0, 0), None, None


async def stream(tape, spot):
    async with websockets.connect(SPOT if spot else MARKET, open_timeout=7, close_timeout=1) as ws:
        if not spot:
            await ws.send(
                json.dumps(
                    dict(type="market", assets_ids=list(tape.sides), custom_feature_enabled=True)
                )
            )
        ping = time.monotonic() + 7
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=9)
            received = now()
            if raw != "PONG":
                data = json.loads(raw)
                if spot:
                    k = data["k"]
                    if k["x"] and k["s"] == "BTCUSDT" and k["i"] == "1s":
                        tape.spot.setdefault(
                            (k["T"] + 1 - tape.start) // 1000, (received, float(k["c"]))
                        )
                else:
                    tape.push(received, data)
            if not spot and time.monotonic() >= ping:
                await ws.send("PING")
                ping = time.monotonic() + 7


def simulate(tape, intent, lag, persist):
    side = "Up" if intent.up else "Down"
    snapshots = []
    qty = 1 / intent.limit
    for i in range(3 if persist else 1):
        book, age, _ = tape.at(side, intent.tick + lag // 100 + i)
        snapshots.append([age, book.ask, book.ask_size])
        if (
            age is None
            or (persist and age > 300)
            or not 0 < book.ask <= intent.limit
            or not book.ask_size > 0
        ):
            qty = 0
        else:
            qty = min(qty, book.ask_size)
    p = intent.limit
    return dict(qty=qty, cost=qty * (p + 0.05 * p * (1 - p)), snapshots=snapshots)


def inspect(tape, ctx, last, sec, actual):
    tick = sec * 10 + 3
    target = tape.start + tick * 100
    if not 0 <= actual - target < 80:
        return None, dict(tick=tick, reason="scheduler")
    if any(t not in tape.spot or tape.spot[t][0] > target for t in range(1, sec + 1)):
        return None, dict(tick=tick, reason="late_spot")
    closes = [last] + [tape.spot[t][1] for t in range(1, sec + 1)]
    up, a, u = tape.at("Up", tick)
    down, b, d = tape.at("Down", tick)
    move = math.log(closes[-1] / closes[-4]) * 1e4
    sig, detail = explain(tick, ctx.fair(closes, sec + 0.3), move, up, down, (a, b))
    if detail["reason"] == "book_invalid" and (u or d):
        detail.update(reason="book_boundary", boundary=[u, d])
    detail.update(scheduler_ms=actual - target, spot_ms=tape.spot[sec][0] - target + 300)
    return sig, detail


async def observe(client, s, path):
    condition, tokens = await market(client, s)
    tape = Tape(s, tokens)
    jobs = [asyncio.create_task(stream(tape, spot)) for spot in (False, True)]
    try:
        await until(s * 1000 + 2000)
        history = await seed(client, s)
        ctx = Context.at_open(history)
        checks = []
        first = None
        for sec in range(12, 270):
            await until((s + sec) * 1000 + 300)
            if any(j.done() for j in jobs):
                raise RuntimeError("Feed stopped")
            sig, detail = inspect(tape, ctx, history[-1], sec, now())
            checks.append(detail)
            if sig and first is None:
                first = sig
                emit("paper_intent", s=s, **asdict(first))
        await until(s * 1000 + 272000)
        if any(j.done() for j in jobs):
            raise RuntimeError("Feed stopped")
        fills = {}
        if first:
            for lag, persist in SCENARIOS:
                fills[str(lag) + ("_persist" if persist else "")] = simulate(
                    tape, first, lag, persist
                )
        trace = dict(s=s, condition=condition, anchor=ctx.anchor, sigma=ctx.sigma, checks=checks)
        atomic(
            path / f"{s}.json.gz",
            gzip.compress(json.dumps(trace, separators=(",", ":")).encode(), compresslevel=3),
        )
        return dict(
            s=s,
            condition=condition,
            status="observed",
            counts=Counter(x["reason"] for x in checks),
            intent=asdict(first) if first else None,
            fills=fills,
        )
    finally:
        for j in jobs:
            j.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


def settle(row, m):
    if (
        not m["closed"]
        or m["conditionId"] != row["condition"]
        or m["slug"] != f"btc-updown-5m-{row['s']}"
    ):
        raise ValueError("Not resolved")
    prices = list(map(float, json.loads(m["outcomePrices"])))
    outcomes = json.loads(m["outcomes"])
    if sorted(prices) != [0, 1] or sorted(outcomes) != ["Down", "Up"]:
        raise ValueError("No unique winner")
    winner = outcomes[prices.index(1)]
    for fill in row["fills"].values():
        fill["net"] = fill["qty"] * (row["intent"]["up"] == (winner == "Up")) - fill["cost"]
    row.update(status="settled", winner=winner)


async def resolve(client, path, waiting):
    due = [s for s in sorted(waiting, reverse=True) if time.time() >= s + 360][:20]
    if not due:
        return
    labels = await fetch(
        client, GAMMA, slug=[f"btc-updown-5m-{s}" for s in due], closed="true", limit=30
    )
    for m in labels:
        s = int(m["slug"].split("-")[-1])
        if s in due and s in waiting:
            row = waiting[s]
            settle(row, m)
            store(path / f"{s}.json", row)
            del waiting[s]
            emit("settled", s=s, net=row["fills"].get(MAIN, {}).get("net", 0))


async def run(path, start):
    if start % 300:
        raise ValueError("Unaligned start")
    end = start + PERIOD
    waiting = {}
    emit("public_only", start=start, end=end)
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        for s in range(start, end, 300):
            if s // 3600 % 24 in BLOCKED:
                continue
            file = path / f"{s}.json"
            if file.exists():
                row = json.loads(file.read_text())
                if row["status"] == "observed":
                    waiting[s] = row
                continue
            if (path / "HALT").exists() or shutil.disk_usage(path).free < 900_000_000:
                emit("halt")
                return
            if time.time() >= s:
                store(file, dict(s=s, status="gap", reason="missed_start"))
                continue
            await until((s - 19) * 1000)
            if (path / "HALT").exists():
                return
            try:
                async with asyncio.timeout_at(
                    asyncio.get_running_loop().time() + max(0, s + 277 - time.time())
                ):
                    row = await observe(client, s, path)
                waiting[s] = row
            except Exception as exc:
                row = dict(s=s, status="gap", reason=type(exc).__name__)
            store(file, row)
            emit(
                "window",
                s=s,
                status=row["status"],
                counts=row.get("counts"),
                reason=row.get("reason"),
            )
            try:
                async with asyncio.timeout(3):
                    await resolve(client, path, waiting)
            except Exception as exc:
                emit("label_pending", reason=type(exc).__name__)
        while waiting and time.time() < end + 600 and not (path / "HALT").exists():
            try:
                await resolve(client, path, waiting)
            except Exception as exc:
                emit("label_pending", reason=type(exc).__name__)
            if waiting:
                await asyncio.sleep(30)
        emit("complete", pending=len(waiting))


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), int(sys.argv[2])))
