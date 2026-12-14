"""Time-boxed public BTC 5m quote logger. Run on the execution host for clock alignment."""

import argparse
import asyncio
import csv
import json
import subprocess
import sys
import time

import websockets

WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"


def market_for(start):
    slug = f"btc-updown-5m-{start}"
    url = f"https://gamma-api.polymarket.com/markets?slug={slug}"
    result = json.loads(subprocess.check_output(["curl", "-fsS", "--max-time", "6", url]))
    market = next((m for m in result if m["slug"] == slug), None)
    if not market:
        raise ValueError("market unavailable")
    tokens = json.loads(market["clobTokenIds"])
    outcomes = json.loads(market["outcomes"])
    return market["conditionId"], dict(zip(tokens, outcomes, strict=True))


async def watch(start, stop, writer):
    condition, labels = market_for(start)
    async with websockets.connect(WS, open_timeout=6, close_timeout=2) as ws:
        await ws.send(
            json.dumps(
                {
                    "assets_ids": list(labels),
                    "type": "market",
                    "custom_feature_enabled": True,
                }
            )
        )
        ping = time.monotonic() + 9
        while time.time() < stop:
            if time.monotonic() >= ping:
                await ws.send("PING")
                ping = time.monotonic() + 9
            raw = await asyncio.wait_for(ws.recv(), timeout=6)
            ns = time.time_ns()
            if raw == "PONG":
                continue
            events = json.loads(raw)
            for e in events if isinstance(events, list) else [events]:
                if e.get("market") != condition or e.get("asset_id") not in labels:
                    continue
                kind = e.get("event_type")
                if kind == "book":
                    ask = min((float(x["price"]) for x in e["asks"]), default=None)
                elif kind == "best_bid_ask":
                    ask = e.get("best_ask")
                else:
                    continue
                writer.writerow(
                    [ns, e["timestamp"], condition, labels[e["asset_id"]], ask, kind, e["asset_id"]]
                )
                sys.stdout.flush()


async def main(duration):
    out = csv.writer(sys.stdout)
    out.writerow(["receive_ns", "event_ms", "condition_id", "outcome", "ask", "source", "asset_id"])
    stop = time.time() + duration
    while time.time() < stop:
        start = int(time.time()) // 300 * 300
        try:
            await watch(start, min(start + 300, stop), out)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            websockets.ConnectionClosed,
            subprocess.CalledProcessError,
        ) as exc:
            print(start, type(exc).__name__, file=sys.stderr, flush=True)
            await asyncio.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=900)
    asyncio.run(main(parser.parse_args().seconds))
