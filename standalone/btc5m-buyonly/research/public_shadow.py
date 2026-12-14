"""Finite public-only capture. No credentials, order client, user channel or order submission."""

import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

import httpx
import websockets

MARKET = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
SPOT = "wss://data-stream.binance.vision/ws/btcusdt@kline_1s"


def now():
    return time.time_ns() // 1_000_000


async def capture(path, start, stop):
    path.mkdir(parents=True, exist_ok=False)
    slugs = [f"btc-updown-5m-{t}" for t in range(start, stop, 300)]
    async with httpx.AsyncClient(timeout=15) as client:
        result = await client.get(
            "https://gamma-api.polymarket.com/markets", params={"slug": slugs}
        )
        result.raise_for_status()
        ids = {
            m["slug"]: {
                side: token
                for side, token in zip(
                    json.loads(m["outcomes"]), json.loads(m["clobTokenIds"]), strict=True
                )
            }
            for m in result.json()
            if m["slug"] in slugs
        }
        if set(ids) != set(slugs):
            raise ValueError("Missing market")
        (path / "ids.json").write_text(json.dumps(ids))
        print(slugs, now(), flush=True)

        async def history(file, wait):
            await asyncio.sleep(wait)
            result = await client.get(
                "https://data-api.binance.vision/api/v3/klines",
                params=dict(symbol="BTCUSDT", interval="1s", limit=1000, endTime=now() - 1),
            )
            result.raise_for_status()
            (path / file).write_text(json.dumps(dict(received=now(), bars=result.json())))

        async def collect(name, url):
            with gzip.open(path / f"{name}.jsonl.gz", "wt", compresslevel=1) as out:

                def write(data, received=None):
                    out.write(
                        json.dumps(
                            [now() if received is None else received, data], separators=(",", ":")
                        )
                        + "\n"
                    )

                while time.time() < stop + 3:
                    try:
                        async with websockets.connect(url, open_timeout=8, close_timeout=2) as ws:
                            if name == "poly":
                                await ws.send(
                                    json.dumps(
                                        dict(
                                            type="market",
                                            assets_ids=[
                                                x for p in ids.values() for x in p.values()
                                            ],
                                            custom_feature_enabled=True,
                                        )
                                    )
                                )
                            write("connected")
                            ping = time.monotonic() + 8
                            while time.time() < stop + 3:
                                raw = await asyncio.wait_for(ws.recv(), timeout=10)
                                if raw != "PONG":
                                    received = now()
                                    write(json.loads(raw), received)
                                if time.monotonic() >= ping:
                                    if name == "poly":
                                        await ws.send("PING")
                                    ping = time.monotonic() + 8
                                    out.flush()
                    except (OSError, TimeoutError, websockets.WebSocketException, ValueError) as e:
                        print(name, type(e).__name__, str(e)[:120], flush=True)
                        write("disconnected")
                        await asyncio.sleep(1)

        await asyncio.gather(
            history("seed.json", 0),
            history("warm.json", 10),
            collect("spot", SPOT),
            collect("poly", MARKET),
        )
        print("complete", now(), flush=True)


if __name__ == "__main__":
    start = int(time.time()) // 300 * 300
    asyncio.run(capture(Path(sys.argv[1]), start, start + 600))
