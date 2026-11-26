"""只读采集 Binance 逐笔成交与本地订单簿增量。"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import websockets

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "binance_microstructure"
LOG = logging.getLogger("predict.microstructure")
MARKETS = {
    "spot": ("wss://stream.binance.com:9443/stream", "https://api.binance.com/api/v3/depth"),
    "perp": ("wss://fstream.binance.com", "https://fapi.binance.com/fapi/v1/depth"),
}


def aggressor_side(event: dict[str, Any]) -> str:
    """Binance m 表示买方是否为 maker，反向即主动成交方向。"""
    return "SELL" if event["m"] else "BUY"


def depth_contiguous(last_update_id: int, event: dict[str, Any], market: str) -> bool:
    if market == "perp" and event.get("pu") is not None:
        return event["pu"] == last_update_id
    return event["U"] <= last_update_id + 1 <= event["u"]


def depth_bridges_snapshot(last_update_id: int, event: dict[str, Any], market: str) -> bool:
    target = last_update_id if market == "perp" else last_update_id + 1
    return event["U"] <= target <= event["u"]


class JsonlWriter:
    def __init__(self, directory: Path, symbol: str, market: str, kind: str) -> None:
        self.directory = directory
        self.symbol = symbol
        self.market = market
        self.kind = kind
        self.day = ""
        self.file: Any = None

    def write(self, record: dict[str, Any]) -> None:
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        if day != self.day:
            if self.file:
                self.file.close()
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{day}.{self.symbol}.{self.market}.{self.kind}.jsonl.gz"
            self.file = gzip.open(path, "at", encoding="utf-8")
            self.day = day
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.file.flush()

    def close(self) -> None:
        if self.file:
            self.file.close()


async def _collect_pair(
    symbol: str, market: str, data_dir: Path, snapshot_limit: int = 1000
) -> None:
    ws_base, snapshot_url = MARKETS[market]
    stream = f"{symbol.lower()}usdt"
    streams = f"{stream}@aggTrade/{stream}@depth@100ms"
    urls = (
        [f"{ws_base}?streams={streams}"]
        if market == "spot"
        else [
            f"{ws_base}/market/stream?streams={stream}@aggTrade",
            f"{ws_base}/public/stream?streams={stream}@depth@100ms",
        ]
    )
    trade_writer = JsonlWriter(data_dir / "aggtrade", symbol, market, "aggtrade")
    depth_writer = JsonlWriter(data_dir / "depth", symbol, market, "depth")
    retry = 1
    try:
        while True:
            queue: asyncio.Queue[tuple[dict[str, Any], int]] = asyncio.Queue(maxsize=200_000)
            readers: list[asyncio.Task[None]] = []
            try:
                async with AsyncExitStack() as connections:
                    sockets = []
                    for url in urls:
                        socket = await connections.enter_async_context(
                            websockets.connect(url, ping_interval=20, ping_timeout=20)
                        )
                        sockets.append(socket)

                    async def read_stream(
                        ws: Any, stream_queue: asyncio.Queue[tuple[dict[str, Any], int]]
                    ) -> None:
                        try:
                            async for message in ws:
                                payload = json.loads(message)
                                await stream_queue.put((payload["data"], time.time_ns()))
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            await stream_queue.put(({"_error": str(exc)}, time.time_ns()))

                    readers = [asyncio.create_task(read_stream(ws, queue)) for ws in sockets]
                    async with httpx.AsyncClient(timeout=10) as client:
                        response = await client.get(
                            snapshot_url,
                            params={"symbol": f"{symbol}USDT", "limit": snapshot_limit},
                        )
                        response.raise_for_status()
                        snapshot = response.json()

                    last_id = int(snapshot["lastUpdateId"])
                    synced = False
                    depth_writer.write({
                        "kind": "snapshot", "source": market, "symbol": symbol,
                        "recv_ts_ns": time.time_ns(), "lastUpdateId": last_id,
                        "raw": snapshot,
                    })
                    depth_writer.write({
                        "kind": "sync", "source": market, "symbol": symbol,
                        "recv_ts_ns": time.time_ns(), "synced": False,
                        "reason": "awaiting_snapshot_bridge", "lastUpdateId": last_id,
                    })

                    while True:
                        event, received_ns = await queue.get()
                        if "_error" in event:
                            raise ConnectionError(event["_error"])
                        if event.get("e") == "aggTrade":
                            trade_writer.write({
                                "kind": "aggTrade", "source": market, "symbol": symbol,
                                "recv_ts_ns": received_ns, "event_ts_ms": event["E"],
                                "trade_ts_ms": event["T"], "trade_id": event["a"],
                                "price": event["p"], "quantity": event["q"],
                                "aggressor": aggressor_side(event), "raw": event,
                            })
                            continue
                        if event.get("e") != "depthUpdate":
                            continue
                        if not synced:
                            if event["u"] <= last_id:
                                continue
                            if not depth_bridges_snapshot(last_id, event, market):
                                depth_writer.write({
                                    "kind": "gap", "source": market, "symbol": symbol,
                                    "recv_ts_ns": received_ns, "lastUpdateId": last_id,
                                    "first_update_id": event["U"], "final_update_id": event["u"],
                                })
                                raise RuntimeError("depth snapshot bridge missing")
                            synced = True
                            depth_writer.write({
                                "kind": "sync", "source": market, "symbol": symbol,
                                "recv_ts_ns": received_ns, "synced": True,
                                "lastUpdateId": last_id,
                            })
                        elif not depth_contiguous(last_id, event, market):
                            depth_writer.write({
                                "kind": "gap", "source": market, "symbol": symbol,
                                "recv_ts_ns": received_ns, "lastUpdateId": last_id,
                                "first_update_id": event["U"], "final_update_id": event["u"],
                            })
                            raise RuntimeError("depth update sequence gap")
                        last_id = event["u"]
                        depth_writer.write({
                            "kind": "depthUpdate", "source": market, "symbol": symbol,
                            "recv_ts_ns": received_ns, "event_ts_ms": event["E"],
                            "first_update_id": event["U"], "final_update_id": event["u"],
                            "previous_final_update_id": event.get("pu"), "raw": event,
                        })
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning(
                    "%s %s disconnected; reconnecting in %ss: %s",
                    market,
                    symbol,
                    retry,
                    exc,
                )
                await asyncio.sleep(retry)
                retry = min(retry * 2, 30)
            else:
                retry = 1
            finally:
                for reader in readers:
                    reader.cancel()
                await asyncio.gather(*readers, return_exceptions=True)
    finally:
        trade_writer.close()
        depth_writer.close()


async def collect(data_dir: Path = DATA_DIR, symbols: tuple[str, ...] = ("BTC", "ETH")) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    await asyncio.gather(*(
        _collect_pair(symbol, market, data_dir)
        for symbol in symbols
        for market in MARKETS
    ))


def main() -> None:
    try:
        asyncio.run(collect())
    except KeyboardInterrupt:
        LOG.info("collector stopped")


if __name__ == "__main__":
    main()
