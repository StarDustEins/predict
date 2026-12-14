"""Reconcile account quantities, public prints, strategy fills and assumed maker hits."""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from history_books import sql_csv
from profit_lab import archive


def check_cost(leg):
    if leg["status"] != "CONFIRMED" or leg["side"] != "BUY":
        raise ValueError("Unconfirmed or non-buy trade")
    if leg["liquidity"] == "MAKER":
        return leg["qty"] * leg["price"]
    if not leg["cuts"] or abs(sum(q for q, p in leg["cuts"]) - leg["qty"]) > 1e-6:
        raise ValueError("Unreconciled taker size")
    return sum(q * p for q, p in leg["cuts"])


def reconcile(root):
    folder = root / "compare_dec6"
    acct = json.loads((folder / "dec6-account-detail.json").read_text())
    live = json.loads((folder / "live.json").read_text())
    markets = json.loads((root / "btc5_dec6/catalog.json").read_text())
    seen = set()
    overview = []
    for r in live:
        cid, winner, *_ = markets[str(r["s"])]
        seen.add(cid)
        venue = [o for o in acct if o["cid"] == cid]
        cost = sum(map(check_cost, venue))
        fee = sum(f["fee"] for f in r["fills"])
        for side in ("Up", "Down"):
            if r["fills"]:
                a = sum(o["qty"] for o in venue if o["outcome"] == side)
                b = sum(f["qty"] for f in r["fills"] if f["side"] == side)
                if abs(a - b) > 1e-6:
                    raise ValueError(f"Size mismatch {cid}")
        if r["fills"] and abs(cost + fee - r["cost"]) > 1e-4:
            raise ValueError(f"Cost mismatch {cid}")
        if not r["fills"] and any(o["liquidity"] != "MAKER" for o in venue):
            raise ValueError("Missing fee records")
        pnl = sum(o["qty"] for o in venue if o["outcome"] == winner) - cost - fee
        overview.append(
            dict(
                s=r["s"],
                winner=winner,
                window_book=r["book"],
                local_legs=len(r["fills"]),
                account_legs=len(venue),
                account_qty=round(sum(o["qty"] for o in venue), 6),
                local_pnl=round(r["pnl"], 6),
                account_pnl=round(pnl, 6),
                account_cost=round(cost + fee, 6),
            )
        )
    if set(o["cid"] for o in acct) - seen:
        raise ValueError("Unknown market")
    return overview


def public_events(root):
    folder = root / "compare_dec6"
    acct = json.loads((folder / "dec11-account-detail.json").read_text())
    fills = {
        f["order_id"]: f for f in csv.DictReader((root / "ab5_execution_1212/orders.csv").open())
    }
    keyed = {v["venue_hash"]: v for v in fills.values() if v["venue_hash"]}
    txs = {o["tx"] for o in acct}
    if not all(re.fullmatch("[0-9a-f]{20}", k) for k in txs):
        raise ValueError("Invalid transaction key")
    values = ",".join(f"'{k}'" for k in txs)
    files = str((root / "btc5_dec11/2026-12-11T0[6-9].parquet").resolve()).replace("'", "''")
    events = defaultdict(list)
    for tx, market, stamp, lag in sql_csv(f"""
        SELECT left(sha256('0x'||lower(hex(transaction_hash))),20) AS tx,
               '0x'||lower(hex(market)),epoch_ms(timestamp),recv_lag_ms
        FROM '{files}' WHERE event_type='last_trade_price' and tx IN ({values})"""):
        events[tx, market].append((int(stamp), int(lag)))
    rows = []
    for o in acct:
        f = keyed[o["order"]]
        if o["cid"] != f["condition"] or o["status"] != "CONFIRMED":
            raise ValueError("Bad trade join")
        vals = events[o["tx"], o["cid"]]
        t = int(f["submit_ns"]) / 1e6
        first = min(vals) if vals else None
        rows.append(
            dict(
                order_id=f["order_id"],
                intent=f["intent"],
                qty=o["qty"],
                prints=len(vals),
                printed_ms=round(first[0] - t, 3) if vals else None,
                public_minus_private_ms=round(first[0] - int(f["first_fill_ns"]) / 1e6, 3)
                if vals
                else None,
                capture_lag_ms=first[1] if vals else None,
                confirmed_time_s=o["matched"],
            )
        )
    return rows


def maker_hit(rows, side, price, submitted, cancel, lag, wait, strict):
    arrival = submitted + lag
    deadline = max(cancel, arrival) + wait if cancel else None
    resting = False
    for ts, _, _, up, dn in rows:
        if ts < arrival:
            continue
        if deadline and ts >= deadline:
            break
        b = up if side == "Up" else dn
        if not resting:
            if not b.ask or b.ask <= price + 1e-9:
                return False
            resting = True
        elif b.ask > 0 and b.ask <= price - 0.01 * strict + 1e-9 and b.ask_size > 0:
            return True
    return False


def validate_hits(root):
    text = (root / "buyonly1212/orders.log").read_text()
    pairs = re.findall(
        r"SubmitOrder\(instrument_id=(0x[0-9a-f]+)-(\d+)\.POLYMARKET, client_order_id=([^,]+),",
        text,
    )
    tokens = {oid: (cid, f"{int(token):064X}") for cid, token, oid in pairs}
    catalog = json.loads((root / "btc5_dec11/catalog.json").read_text())
    by_market = defaultdict(list)
    for f in csv.DictReader((root / "ab5_execution_1212/orders.csv").open()):
        if f["intent"] == "BUILD" and f["order_id"].startswith("O-20261211-"):
            by_market[f["condition"]].append(f)
    records = []
    for s, cid, winner, rows, _ in archive(root / "btc5_dec11", 10):
        for o in by_market.pop(cid, []):
            market, token = tokens[o["order_id"]]
            if market != cid or token not in catalog[str(s)][2:]:
                raise ValueError("Token mismatch")
            side = "Up" if token == catalog[str(s)][2] else "Down"
            actual = float(o["filled"])
            r = dict(
                order_id=o["order_id"],
                s=s,
                side=side,
                actual=actual > 0,
                realized=actual * (side == winner) - float(o["cost"]) - float(o["fees"]),
            )
            for tag, lag, wait, strict in [
                ("base", 500, 500, 0),
                ("cross", 500, 500, 1),
                ("slower", 800, 400, 0),
            ]:
                r[tag] = maker_hit(
                    rows,
                    side,
                    float(o["limit"]),
                    int(o["submit_ns"]),
                    int(o["cancel_intent_ns"] or 0),
                    lag * 10**6,
                    wait * 10**6,
                    strict,
                )
            records.append(r)
    if by_market:
        raise ValueError("Missing books")
    return records


def save(root, name, rows):
    with (root / "compare_dec6" / name).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = reconcile(root)
    save(root, "venue.csv", rows)
    print(
        "venue",
        sum(r["account_pnl"] for r in rows),
        sum(r["account_cost"] for r in rows),
        sum(r["account_qty"] for r in rows),
        sum(r["account_legs"] for r in rows),
    )
    rows = public_events(root)
    save(root, "prints.csv", rows)
    print("events", Counter(r["prints"] for r in rows))
    for k in ("printed_ms", "public_minus_private_ms", "capture_lag_ms"):
        v = [r[k] for r in rows if r[k] is not None]
        if v:
            print(k, len(v), min(v), median(v), max(v))
    rows = validate_hits(root)
    save(root, "hits.csv", rows)
    for name in ("base", "cross", "slower"):
        print(name, len(rows), Counter((r["actual"], r[name]) for r in rows))
