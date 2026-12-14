"""Link fills to distinct order terms. Never infer placement time from a fill."""

import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from almach_orders import OUT, UPDATE, check_window, selected
from almach_review import split


def orders(row, txs, tokens):
    if any(f["tx"] not in txs for f in row["fills"]):
        return None
    groups = defaultdict(list)
    pool = {f["tx"]: list(txs[f["tx"]]) for f in row["fills"]}
    pos = 0
    for _t, batch in groupby(row["fills"], key=lambda f: f["elapsed"]):
        same = list(batch)
        for f in same:
            token = tokens[row["s"], f["side"]]
            choices = pool[f["tx"]]
            hits = [
                x
                for x in choices
                if x["token"] == token
                and x["taker"] == f["taker"]
                and x["paid"] + x["fee"] == round(f["cost"] * 1e6)
            ]
            if len(hits) != 1:
                return None
            order = hits[0]
            choices.remove(order)
            if not f["taker"] and abs(order["limit"] * f["qty"] - f["cost"]) > 2e-6:
                raise ValueError("Maker limit mismatch")
            groups[order["order"]].append((order, f, pos))
        pos += sum(x["qty"] * (1 if x["side"] == "Up" else -1) for x in same)
    if any(pool.values()):
        raise ValueError("Unassigned matched order")
    out = []
    for order_id, pieces in groups.items():
        o, f, pre = pieces[0]
        same_side = pre * (1 if f["side"] == "Up" else -1)
        t = f["elapsed"]
        kind = (
            "initial"
            if t == row["fills"][0]["elapsed"]
            else "reopen"
            if abs(pre) < 1e-5
            else "add"
            if same_side > 0
            else "opposite"
        )
        qty = sum(x["qty"] for _, x, _ in pieces)
        cost = sum(x["cost"] for _, x, _ in pieces)
        if not f["taker"] and qty > o["qty"] + 0.001:
            raise ValueError("Overfilled")
        out.append(
            dict(
                s=row["s"],
                id=order_id,
                t=t,
                last=pieces[-1][1]["elapsed"],
                kind=kind,
                side=f["side"],
                taker=any(x["taker"] for _, x, _ in pieces),
                mixed=len({x["taker"] for _, x, _ in pieces}) > 1,
                limit=o["limit"],
                ordered=o["qty"],
                filled=qty,
                first_fill=sum(x["qty"] for _, x, _ in pieces if x["elapsed"] == t),
                net=qty * (row["winner"] == f["side"]) - cost,
                cost=cost,
                n=len(pieces),
                stamp=o["stamp"],
                prior=same_side,
            )
        )
    if abs(sum(x["net"] for x in out) - split(row)["net"]) > 1e-5:
        raise ValueError("PnL mismatch")
    return out


def stats(rows):
    if not rows:
        return {}
    actual = sum(x["filled"] for x in rows)
    cash = sum(x["cost"] for x in rows)
    net = sum(x["net"] for x in rows)
    return dict(
        n=len(rows),
        fills=sum(x["n"] for x in rows),
        markets=len({x["s"] for x in rows}),
        repeated=sum(x["n"] > 1 for x in rows),
        multi_sec=sum(x["t"] != x["last"] for x in rows),
        sizes=Counter(x["ordered"] for x in rows).most_common(6),
        standard=sum(x["ordered"] in (500, 750) for x in rows),
        complete=sum(abs(x["filled"] - x["ordered"]) < 0.01 for x in rows),
        tiny=sum(x["filled"] < 50 for x in rows),
        tiny_standard=sum(x["filled"] < 50 and x["ordered"] in (500, 750) for x in rows),
        flat_qty=sum(
            abs(x["prior"] + x["ordered"]) < 0.011 for x in rows if x["kind"] == "opposite"
        ),
        median_requested=median(x["ordered"] for x in rows),
        median_actual=median(x["filled"] for x in rows),
        median_first=median(x["first_fill"] for x in rows),
        units=actual,
        spend=cash,
        net=net,
        per100=100 * net / actual,
        cap5=sum(x["net"] * min(1, 5 / x["filled"]) for x in rows),
        flat_fill_fraction5=sum(x["net"] * 5 / x["ordered"] for x in rows),
    )


def analyze(root):
    d = root / OUT
    path = d / "chain"
    txs = {p.stem: json.loads(p.read_text()) for p in path.glob("*.json")}
    tokens = {}
    for p in [
        root / "almach_1212",
        root / "momentum_follow_1212/bridge",
        root / "momentum_follow_1212/almach",
    ]:
        for f in json.loads((p / "activity.json").read_text()):
            if f["type"] != "TRADE" or not f["slug"].startswith("btc-updown-5m-"):
                continue
            k = (int(f["slug"].split("-")[-1]), f["outcome"])
            if tokens.setdefault(k, f["token_id"]) != f["token_id"]:
                raise ValueError("Bad token")
    report = {}
    outputs = []
    raw = list(selected(root))
    for sample, rows in [
        ("hourly", [x for x in raw if x["s"] < UPDATE and x["s"] % 3600 == 0]),
        ("transition", [x for x in raw if 1797004800 < x["s"] < 1797008400]),
        ("recent", [x for x in raw if x["s"] >= UPDATE]),
        ("check", [x for x in raw if check_window(x["s"])]),
    ]:
        active = [x for x in rows if x["fills"]]
        groups = [orders(row, txs, tokens) for row in active]
        full = [x for g in groups if g for x in g]
        makers = [x for x in full if not x["taker"]]
        outputs.extend(full)
        report[sample] = dict(
            markets=len(rows),
            active=len(active),
            used=sum(bool(x) for x in groups),
            target_fills=sum(len(row["fills"]) for row in active),
            all=stats(full),
            maker=stats(makers),
            mixed=sum(x["mixed"] for x in full),
            small_late=sum(x["ordered"] in (100, 150) and 180 <= x["t"] <= 250 for x in makers),
            small=sum(x["ordered"] in (100, 150) for x in makers),
            off_regime=sum(
                (x["s"] >= 1797007800) != (x["ordered"] in (750, 150))
                for x in makers
                if x["ordered"] in (100, 150, 500, 750)
            ),
            zero_stamp=sum(x["stamp"] == 0 for x in makers),
            **{
                k: stats([x for x in makers if x["kind"] == k])
                for k in ("initial", "add", "opposite", "reopen")
            },
            **{str(q): stats([x for x in makers if x["ordered"] == q]) for q in (500, 750)},
        )
    (d / "distinct.json").write_text(json.dumps(outputs))
    (d / "size.json").write_text(json.dumps(report, indent=2))
    for name, v in report.items():
        print(name, v["markets"], v["active"], v["used"], v["target_fills"])
        for k in ("maker", "initial", "add", "opposite"):
            r = v[k]
            if r:
                print(
                    k,
                    *[
                        r[x]
                        for x in (
                            "n",
                            "fills",
                            "median_requested",
                            "median_actual",
                            "standard",
                            "complete",
                            "flat_qty",
                            "net",
                            "cap5",
                        )
                    ],
                    r["sizes"][:3],
                )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
