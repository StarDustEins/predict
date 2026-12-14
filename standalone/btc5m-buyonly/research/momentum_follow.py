"""Reconcile public wallet results and replay one dollar per first intent. No order access."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from almach_paths import sequence
from almach_review import account, split, summary
from profit_check import DELAYS, NAME, fill, metrics
from profit_lab import archive
from venue_clock import books

OUT = "momentum_follow_1212"
DATASETS = (NAME, "almach_books", "almach_check", "btc5_dec11")
BLOCKED = {13, 14, 15, 16, 21, 22, 23}


def one_dollar(available, limit, won):
    """Size to the cap, take no price improvement and charge taker fees on actual size."""
    if not (0 <= available <= 5 and 0.53 <= limit <= 0.82):
        raise ValueError("Unsupported depth or price")
    qty = min(available, 1 / limit)
    cost = qty * (limit + 0.05 * limit * (1 - limit))
    return qty, cost, qty * won - cost


def quiet_blocks(rows):
    # The probe observed the first four markets and the last of a six-market interval.
    # Only consider contiguous eligible markets. Overlapping intervals are descriptive.
    obs = {r[0]: r[3:5] for r in rows}
    blocks = signals = fills = 0
    for s in obs:
        if not all(s + 300 * i in obs for i in range(6)):
            continue
        test = [obs[s + 300 * i] for i in (0, 1, 2, 3, 5)]
        blocks += 1
        signals += not any(x for x, _ in test)
        fills += not any(y for _, y in test)
    return dict(total=blocks, no_intent=signals, no_fill=fills)


def scenarios(root, dataset):
    path = root / dataset
    if dataset == NAME:
        fees = json.loads((path / "terms.json").read_text())
    else:
        table = root / "almach_1212/terms" / (dataset + ".json")
        fees = {k: v[0] for k, v in json.loads(table.read_text()).items()}
    stamps = {}
    depth = dict(books(path, stamps=stamps))
    for s, _, winner, rows, warm in archive(path, 10):
        if s // 3600 % 24 in BLOCKED:
            continue
        fee = fees[str(s)]
        if not (fee["rate"] == 0.05 and fee["exponent"] == 1 and fee["takerOnly"]):
            raise ValueError("Unexpected fee")
        if winner not in ("Up", "Down"):
            raise ValueError("Missing resolution")
        intent = next(sequence(rows, warm, 3, 0), None)
        for lag in DELAYS:
            for strict in (False, True):
                key = str(lag * 100) + ("_persist" if strict else "")
                q = cost = net = 0.0
                if intent:
                    size, _, _ = fill(depth, stamps, s, intent, lag, strict)
                    q, cost, net = one_dollar(size, intent.limit, intent.up == (winner == "Up"))
                yield key, [s, dataset, lag, int(bool(intent)), q, cost, net, net]


def replay(root):
    data = defaultdict(list)
    expected = set()
    for name in DATASETS:
        ids = json.loads((root / name / "catalog.json").read_text())
        keys = {int(k) for k in ids if int(k) // 3600 % 24 not in BLOCKED}
        if expected & keys:
            raise ValueError("Duplicate market")
        expected.update(keys)
        for key, row in scenarios(root, name):
            data[key].append(row)
    if len(expected) != 900:
        raise ValueError("Incomplete archive")
    result = {}
    for key, rows in data.items():
        rows.sort()
        result[key] = dict(**metrics(rows, expected), blocks=quiet_blocks(rows))
        for name, subset in (
            ("previous420", [r for r in rows if r[1] == NAME]),
            ("other480", [r for r in rows if r[1] != NAME]),
        ):
            result[key][name] = metrics(subset, {r[0] for r in subset})
    (root / OUT / "rows.json").write_text(json.dumps(data))
    return result


def benchmark(root):
    base = root / OUT
    old = account(root / "almach_1212")
    new = account(base / "bridge") + account(base / "almach")
    complete = old + new
    if [r["s"] for r in complete] != list(range(1796515200, 1797065700, 300)):
        raise ValueError("Overlapping or incomplete public markets")
    groups = dict(
        full=complete,
        update=new,
        observed=[x for x in new if 1797061500 <= x["s"] < 1797063300 and x["s"] != 1797062700],
        trial=[x for x in new if 1797061500 <= x["s"] < 1797063300],
        since_trial=[x for x in new if x["s"] >= 1797063300],
    )
    report = {}
    for name, raw in groups.items():
        rows = [split(r) for r in raw]
        fills = [f for r in raw for f in r["fills"]]
        report[name] = dict(
            **summary(rows),
            in_price_band=sum(0.53 <= f["price"] <= 0.82 for f in fills),
            without_best_window=round(sum(r["net"] for r in rows) - max(r["net"] for r in rows), 5),
        )
    (base / "wallet_windows.json").write_text(json.dumps([split(x) for x in new], indent=2))
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = dict(wallet=benchmark(root), replay=replay(root))
    (root / OUT / "report.json").write_text(json.dumps(report, indent=2))
    for name, values in report["replay"].items():
        print(name, {k: values[k] for k in ("attempts", "n", "net", "extra_no_best_day", "blocks")})
