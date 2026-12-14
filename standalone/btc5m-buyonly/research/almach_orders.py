"""Read public ExchangeV3 match calldata. Keep only Almach's unsigned order fields and amounts."""

import hashlib
import json
import sys
import time
from pathlib import Path

import httpx
from almach_fetch import WALLET
from almach_review import account

EXCHANGE = "0xe3333700ca9d93003f00f0f71f8515005f6c00aa"
RPC = "https://polygon-bor-rpc.publicnode.com"
UPDATE = 1797056400
OUT = "almach_next"


def parse(tx, h):
    if tx["hash"].lower() != "0x" + h or not tx["blockHash"] or tx["to"].lower() != EXCHANGE:
        raise ValueError("Unknown transaction")
    if not tx["input"].startswith("0x0fb25ba4"):
        raise ValueError("Unknown selector")
    b = bytes.fromhex(tx["input"][10:])

    def num(i):
        if i % 32 or not 0 <= i <= len(b) - 32:
            raise ValueError("Invalid ABI offset")
        return int.from_bytes(b[i : i + 32], "big")

    makers, cash, fees = num(32), num(64), num(96)
    n = num(makers)
    if not 1 <= n == num(cash) == num(fees) <= 1000:
        raise ValueError("Array mismatch")
    out = []
    for i in range(-1, n):
        start = num(0) if i < 0 else makers + 32 + num(makers + 32 + i * 32)
        if num(start + 32) != int(WALLET, 16):
            continue
        if num(start + 6 * 32) != 0 or num(start + 11 * 32) != 384:
            raise ValueError("Unknown order")
        paid = num(128) if i < 0 else num(cash + 32 + i * 32)
        fee = num(192) if i < 0 else num(fees + 32 + i * 32)
        cost = num(start + 128)
        qty = num(start + 160)
        if not 0 < paid <= cost < qty:
            raise ValueError("Unexpected fill")
        out.append(
            dict(
                order=hashlib.sha256(b[start : start + 352]).hexdigest(),
                token=str(num(start + 96)),
                taker=i < 0,
                qty=qty / 1e6,
                limit=cost / qty,
                paid=paid,
                fee=fee,
                stamp=num(start + 256),
            )
        )
    if not out:
        raise ValueError("Wrong maker")
    return out


def check_window(s):
    return 1796918400 <= s < UPDATE and s % 3600 == 1800 and not 1797004800 < s < 1797008400


def selected(root):
    paths = [
        root / "almach_1212",
        root / "momentum_follow_1212/bridge",
        root / "momentum_follow_1212/almach",
    ]
    for p in paths:
        for r in account(p, include_hash=True):
            if (
                r["s"] % 3600 == 0
                or r["s"] >= UPDATE
                or 1797004800 < r["s"] < 1797008400
                or check_window(r["s"])
            ):
                yield r


def fetch(root):
    path = root / OUT / "chain"
    path.mkdir(parents=True, exist_ok=True)
    hashes = sorted(
        {
            f["tx"]
            for row in selected(root)
            for f in row["fills"]
            if not (path / f"{f['tx']}.json").exists()
        }
    )
    print(len(hashes), flush=True)
    with httpx.Client(timeout=15) as c:
        for begin in range(0, len(hashes), 10):
            keys = hashes[begin : begin + 10]
            jobs = [
                dict(jsonrpc="2.0", id=i, method="eth_getTransactionByHash", params=["0x" + h])
                for i, h in enumerate(keys)
            ]
            for trial in range(4):
                try:
                    resp = c.post(RPC, json=jobs)
                    resp.raise_for_status()
                    replies = resp.json()
                    if not isinstance(replies, list):
                        raise ValueError("RPC error")
                    for reply in replies:
                        if not reply.get("result"):
                            continue
                        h = keys[reply["id"]]
                        try:
                            rows = parse(reply["result"], h)
                        except ValueError:
                            continue
                        tmp = path / (h + ".tmp")
                        tmp.write_text(json.dumps(rows))
                        tmp.replace(path / (h + ".json"))
                    break
                except httpx.HTTPError, ValueError:
                    time.sleep(2**trial)
            if begin % 300 == 0:
                print(begin, len(list(path.glob("*.json"))), flush=True)
            time.sleep(0.32)
    print("complete", len(list(path.glob("*.json"))), flush=True)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
