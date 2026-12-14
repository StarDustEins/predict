"""Independent read-only user stream. Persist only redacted events for the trial market."""

import json
import os
import time
from pathlib import Path

from live_probe import short
from websockets.sync.client import connect

ROOT = Path("/var/lib/btc5m-ab5-trial-1212")
URL = "wss://ws-subscriptions-clob.polymarket.com/ws/user"


def filter_event(item, condition, received):
    if (
        not condition
        or item.get("market") != condition
        or item.get("event_type") not in ("order", "trade")
    ):
        return None
    row = {
        k: item.get(k)
        for k in (
            "event_type",
            "timestamp",
            "match_time",
            "last_update",
            "type",
            "order_type",
            "status",
            "outcome",
            "side",
            "price",
            "size",
            "original_size",
            "size_matched",
        )
    }
    row["received_ns"] = received
    if item["event_type"] == "trade":
        row["trade_hash"] = short(item["id"])
        row["venue_hash"] = short(item["taker_order_id"])
        row["levels"] = [
            {"amount": m.get("matched_amount"), "px": m.get("price")}
            for m in item.get("maker_orders", [])
        ]
    else:
        row["venue_hash"] = short(item["id"])
    return row


def append(row):
    with (ROOT / "user_stream.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def watch():
    auth = {
        "apiKey": os.environ["POLYMARKET_API_KEY"],
        "secret": os.environ["POLYMARKET_API_SECRET"],
        "passphrase": os.environ["POLYMARKET_PASSPHRASE"],
    }
    with connect(URL, open_timeout=10, close_timeout=3, proxy=None, ping_interval=None) as sock:
        sock.send(json.dumps({"auth": auth, "type": "user"}))
        append({"kind": "connect", "time_ns": time.time_ns()})
        condition = None
        sent = 0
        last_pong = time.monotonic()
        while True:
            now = time.monotonic()
            if now - last_pong > 30:
                raise TimeoutError("Heartbeat expired")
            if now - sent >= 10:
                sock.send("PING")
                sent = now
            try:
                raw = sock.recv(timeout=1)
                received = time.time_ns()
            except TimeoutError:
                continue
            if raw == "PONG":
                last_pong = time.monotonic()
                append(
                    {
                        "kind": "pong",
                        "time_ns": received,
                        "rtt_ms": round((last_pong - sent) * 1000, 3),
                    }
                )
                continue
            if not condition and (ROOT / "BUILD.json").is_file():
                condition = json.loads((ROOT / "BUILD.json").read_text())["condition"]
            body = json.loads(raw)
            for item in body if isinstance(body, list) else [body]:
                row = filter_event(item, condition, received)
                if row:
                    append(row)


if __name__ == "__main__":
    os.umask(0o077)
    while True:
        try:
            watch()
        except Exception as exc:
            append({"kind": "disconnect", "reason": type(exc).__name__, "time_ns": time.time_ns()})
            time.sleep(4)
