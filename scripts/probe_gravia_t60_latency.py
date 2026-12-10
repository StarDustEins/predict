#!/usr/bin/env python3
"""Benchmark gravia.trade live-v2 (Chainlink spot & T60 60s TWAP) vs Binance direct WS.

Measures:
1. End-to-end delivery latency of Gravia ``btc/usd`` (Chainlink) and ``btc/usd_twap_60s`` (T60)
   relative to each message's embedded payload timestamp.
2. Live basis between Chainlink (``btc/usd``) and Binance direct ``btcusdt@bookTicker``.
3. Update cadence (Hz) and connection reliability without authentication.

Usage::

    uv run python scripts/probe_gravia_t60_latency.py --duration 15
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import websockets

GRAVIA_WS_URL = "wss://api.gravia.trade/ws/live-v2"
BINANCE_WS_URL = "wss://stream.binance.com:9443/ws/btcusdt@bookTicker"


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(len(ordered) * q)))
    return ordered[idx]


async def run_probe(duration_sec: float) -> None:
    t_end = time.monotonic() + duration_sec
    gravia_cl: list[tuple[float, float, int, float]] = []
    gravia_t60: list[tuple[float, float, int, float]] = []
    binance_pts: list[tuple[float, float]] = []

    async def _gravia() -> None:
        async with websockets.connect(
            GRAVIA_WS_URL,
            additional_headers={
                "Origin": "https://gravia.trade",
                "User-Agent": "Mozilla/5.0",
            },
            open_timeout=8,
        ) as ws:
            await ws.send(
                json.dumps(
                    {
                        "action": "subscribe",
                        "subscriptions": [{"channel": "cryptoPrices"}],
                    }
                )
            )
            while time.monotonic() < t_end:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                except TimeoutError:
                    continue
                recv_ms = time.time() * 1000.0
                if not isinstance(raw, str) or not raw.startswith("{"):
                    continue
                data = json.loads(raw)
                payload = data.get("payload") or {}
                sym = str(payload.get("symbol", "")).lower()
                val = payload.get("value")
                ts = payload.get("timestamp")
                if not isinstance(val, (int, float)) or not ts:
                    continue
                ts_ms = int(ts if ts > 1e12 else ts * 1000)
                sample = (recv_ms - ts_ms, float(val), ts_ms, recv_ms)
                if sym == "btc/usd":
                    gravia_cl.append(sample)
                elif sym == "btc/usd_twap_60s":
                    gravia_t60.append(sample)

    async def _binance() -> None:
        async with websockets.connect(BINANCE_WS_URL, open_timeout=8) as ws:
            while time.monotonic() < t_end:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                except TimeoutError:
                    continue
                recv_ms = time.time() * 1000.0
                data = json.loads(raw)
                mid = 0.5 * (float(data["b"]) + float(data["a"]))
                binance_pts.append((recv_ms, mid))

    await asyncio.gather(_gravia(), _binance())

    for label, arr in (("gravia_chainlink", gravia_cl), ("gravia_t60", gravia_t60)):
        if not arr:
            print(f"{label:18s}: n=0")
            continue
        lags = [x[0] for x in arr]
        hz = len(arr) / max(duration_sec, 1e-6)
        print(
            f"{label:18s}: n={len(arr):4d} ({hz:.2f}Hz)  "
            f"min={min(lags):6.1f}ms  p50={statistics.median(lags):6.1f}ms  "
            f"mean={statistics.mean(lags):6.1f}ms  p95={_percentile(lags, 0.95):6.1f}ms  "
            f"last={arr[-1][1]:.2f}"
        )

    if binance_pts:
        hz = len(binance_pts) / max(duration_sec, 1e-6)
        print(
            f"{'binance_direct':18s}: n={len(binance_pts):4d} ({hz:.1f}Hz)  "
            f"last={binance_pts[-1][1]:.2f}"
        )

    if binance_pts and gravia_cl:
        basis_at_ts: list[float] = []
        basis_at_recv: list[float] = []
        for _, cl_px, ts_ms, recv_ms in gravia_cl:
            b_ts = min(binance_pts, key=lambda x: abs(x[0] - ts_ms))
            b_rx = min(binance_pts, key=lambda x: abs(x[0] - recv_ms))
            basis_at_ts.append(cl_px - b_ts[1])
            basis_at_recv.append(cl_px - b_rx[1])
        print(
            f"basis (CL - Bin)  : at_payload_ts={statistics.mean(basis_at_ts):+.2f} USD  "
            f"at_recv_ts={statistics.mean(basis_at_recv):+.2f} USD"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=15.0, help="Probe duration in seconds")
    args = parser.parse_args()
    asyncio.run(run_probe(args.duration))


if __name__ == "__main__":
    main()
