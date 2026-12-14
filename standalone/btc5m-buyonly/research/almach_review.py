"""Reconcile public buy fills, then compare equal windows without scaling wallet dollars."""

import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from almach_fetch import PREFIX, WALLET


def key(x):
    return tuple(
        x[k] for k in ("transaction_hash", "condition_id", "token_id", "side", "size", "price")
    )


def account(path, *, include_hash=False):
    def load(name):
        return json.loads((path / f"{name}.json").read_text())

    meta = load("snapshot")
    if meta["wallet"] != WALLET:
        raise ValueError("Wrong wallet")
    groups = defaultdict(list)
    takers = Counter(map(key, load("trades")))
    for x in load("activity"):
        if x["type"] != "TRADE":
            continue
        k = key(x)
        x["taker"] = takers[k] > 0
        takers[k] -= int(x["taker"])
        if x["slug"].startswith(PREFIX):
            s = int(x["slug"].removeprefix(PREFIX))
            if meta["start"] <= s < meta["end"]:
                if x["side"] != "BUY" or x["outcome"] not in ("Up", "Down"):
                    raise ValueError("Non-binary or sell")
                groups[s].append(x)
    if sum(takers.values()):
        raise ValueError("Unmatched taker fill")
    markets = load("markets")
    mapping = {int(m["slug"].removeprefix(PREFIX)): m for m in markets}
    if len(mapping) != len(markets) or set(mapping) != set(range(meta["start"], meta["end"], 300)):
        raise ValueError("Incomplete market coverage")
    result = []
    for s, m in sorted(mapping.items()):
        prices = list(map(float, json.loads(m["outcomePrices"])))
        sides = json.loads(m["outcomes"])
        if not m["closed"] or sorted(prices) != [0, 1] or sorted(sides) != ["Down", "Up"]:
            raise ValueError("Unsettled window")
        if any(x["condition_id"] != m["conditionId"] for x in groups[s]):
            raise ValueError("Market mismatch")
        fills = [
            dict(
                side=x["outcome"],
                qty=x["size"],
                cost=x["usdc_size"],
                price=x["price"],
                elapsed=x["timestamp"] - s,
                taker=x["taker"],
                **({"tx": x["transaction_hash"][2:].lower()} if include_hash else {}),
            )
            for x in groups[s]
        ]
        result.append(
            dict(
                s=s, winner=sides[prices.index(1)], fills=sorted(fills, key=lambda x: x["elapsed"])
            )
        )
    return result


def split(row):
    fs = row["fills"]
    q = Counter()
    c = Counter()
    for f in fs:
        q[f["side"]] += f["qty"]
        c[f["side"]] += f["cost"]
    pair = min(q["Up"], q["Down"])
    pc = sum(c[k] / q[k] for k in q if q[k])
    net = q[row["winner"]] - sum(c.values())
    first = [f for f in fs if f["elapsed"] == fs[0]["elapsed"]]
    side = first[0]["side"] if len({f["side"] for f in first}) == 1 else None
    px = sum(f["price"] * f["qty"] for f in first) / sum(f["qty"] for f in first) if side else None
    return dict(
        s=row["s"],
        winner=row["winner"],
        cost=sum(c.values()),
        net=net,
        pair=pair,
        locked=pair * (1 - pc),
        residual=net - pair * (1 - pc),
        initial_qty=sum(f["qty"] for f in first),
        side=side,
        price=px,
        elapsed=fs[0]["elapsed"] if fs else None,
        n=len(fs),
        taker=sum(f.get("taker", f.get("fee", 0) > 0) for f in fs),
    )


def summary(rows):
    def total(k):
        return sum(r[k] for r in rows)

    t = [r for r in rows if r["n"]]
    f = [r for r in t if r["side"]]
    peak = dd = balance = 0
    for r in sorted(rows, key=lambda r: r["s"]):
        balance += r["net"]
        peak = max(peak, balance)
        dd = max(dd, peak - balance)
    out = dict(
        equal_cost_roi=100 * sum(r["net"] / r["cost"] for r in t) / len(t) if t else None,
        hold_first5=sum(5 * ((r["side"] == r["winner"]) - r["price"]) for r in f),
        without_best10=sum(sorted(r["net"] for r in t)[:-10]) if len(t) > 10 else None,
        windows=len(rows),
        traded=len(t),
        wins=sum(r["net"] > 1e-6 for r in t),
        dual=sum(r["pair"] > 0 for r in t),
        fills=total("n"),
        taker=total("taker"),
        cost=total("cost"),
        net=total("net"),
        roi=100 * balance / total("cost") if t else None,
        dd=dd,
        paired=total("locked"),
        residual=total("residual"),
        pair_cost=1 - total("locked") / total("pair") if total("pair") else None,
        first=len(f),
        cheap=sum(r["price"] < 0.50 - 1e-6 for r in f),
        correct=sum(r["side"] == r["winner"] for r in f),
        sec=median(r["elapsed"] for r in t) if t else None,
        px=median(r["price"] for r in f) if f else None,
    )
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in out.items()}


def compare(a, b):
    if a.keys() != b.keys() or any(a[s]["winner"] != b[s]["winner"] for s in a):
        raise ValueError("Unpaired markets")
    common = [s for s in a if a[s]["side"] and b[s]["side"]]
    out = {}
    for name, subset in [
        ("all", list(a)),
        ("common", common),
        ("same", [s for s in common if a[s]["side"] == b[s]["side"]]),
        ("opposite", [s for s in common if a[s]["side"] != b[s]["side"]]),
    ]:
        out[name] = [summary([d[s] for s in subset]) for d in (a, b)]
    return out


def leg_totals(raw):
    """Ex-post cash contributions. No invented order inside an exchange second."""
    legs = defaultdict(Counter)
    for row in raw:
        z = split(row)
        if not z["side"]:
            continue
        group = "cheap" if z["price"] < 0.5 - 1e-6 else "favorite"
        for f in row["fills"]:
            kind = (
                "initial"
                if f["elapsed"] == z["elapsed"]
                else ("same" if f["side"] == z["side"] else "opposite")
            )
            legs[group + "_" + kind].update(
                cost=f["cost"],
                qty=f["qty"],
                net=f["qty"] * (f["side"] == row["winner"]) - f["cost"],
            )
    return legs


def main(root):
    path = root / "almach_1212"
    raw = account(path)
    (path / "legs.json").write_text(json.dumps(leg_totals(raw), indent=2))
    rows = [split(x) for x in raw]
    (path / "windows.json").write_text(json.dumps(rows))
    groups = defaultdict(list)
    for r in rows:
        groups[datetime.fromtimestamp(r["s"], UTC).date().isoformat()].append(r)
        if r["n"]:
            groups["dual" if r["pair"] else "one_side"].append(r)
        if r["side"]:
            if r["price"] < 0.5 - 1e-6:
                bucket = (
                    "small"
                    if r["initial_qty"] < 50
                    else ("mid" if r["initial_qty"] < 200 else "large")
                )
                groups["cheap_" + bucket].append(r)
            groups["cheap" if r["price"] < 0.5 - 1e-6 else "favorite"].append(r)
    report = {k: summary(v) for k, v in {"all": rows, **groups}.items()}
    lookup = {r["s"]: r for r in rows}
    for name, src in [
        ("live", root / "compare_dec6/live.json"),
        ("dec11", root / "ab6_warm/btc5_dec11.ref.500.json"),
    ]:
        b = {x["s"]: split(x) for x in json.loads(src.read_text())}
        report[name] = compare({s: lookup[s] for s in b}, b)
    # Actual independent optimized service, including zero-fill windows.
    market_ids = {
        m["conditionId"]: int(m["slug"].removeprefix(PREFIX))
        for m in json.loads((path / "markets.json").read_text())
    }
    ledger = json.loads((root / "buyonly1212/ledger.json").read_text())["btc5m-buyonly-opt-live"]
    b = {}
    for w in ledger["window_results"]:
        if w["mode"] != "LIVE" or not w["settled_at_bj"].startswith("2026-12-11"):
            continue
        cid = w["condition_id"]
        s = market_ids[cid]
        fills = [
            dict(
                side=f["outcome"],
                qty=f["qty"],
                price=f["price"],
                cost=f["notional"],
                fee=f["fee"],
                elapsed=datetime.fromisoformat(f["ts_utc"]).timestamp() - s,
            )
            for f in ledger["fills"]
            if f["condition_id"] == cid and f["mode"] == "LIVE"
        ]
        if abs(sum(f["cost"] for f in fills) - w["total_cost"]) > 1e-4:
            raise ValueError("Cost mismatch")
        b[s] = split(
            dict(s=s, winner=lookup[s]["winner"], fills=sorted(fills, key=lambda x: x["elapsed"]))
        )
    report["optimized_live"] = compare({s: lookup[s] for s in b}, b)
    (path / "summary.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(k, v if "all" not in v else v["all"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
