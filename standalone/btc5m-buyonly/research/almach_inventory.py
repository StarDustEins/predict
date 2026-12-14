"""Reconstruct signed inventory, splitting every flip at flat without inventing tick order."""

import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from almach_review import account, split, summary


def actions(row):
    net = avg = 0.0
    seen = False
    for t, it in groupby(row["fills"], key=lambda f: f["elapsed"]):
        fills = list(it)
        sides = {f["side"] for f in fills}
        # Crossed seconds have known cash flows but unknown sequence. Keep signed position,
        # discard the reference basis until completely back to flat or flipped.
        crossed = len(sides) > 1
        for side in sorted(sides):
            legs = [f for f in fills if f["side"] == side]
            qty = sum(f["qty"] for f in legs)
            cost = sum(f["cost"] for f in legs)
            if qty <= 0:
                raise ValueError("Nonpositive fill")
            sign = 1 if side == "Up" else -1
            px = cost / qty
            leg = (
                "mixed"
                if len({f["taker"] for f in legs}) > 1
                else "taker"
                if legs[0]["taker"]
                else "maker"
            )

            def step(kind, q, pre, t=t, side=side, leg=leg, px=px, batch=qty):
                return dict(
                    s=row["s"],
                    t=t,
                    side=side,
                    kind=kind,
                    route=leg,
                    pre=pre,
                    qty=q,
                    cost=px * q,
                    price=px,
                    net=q * ((side == row["winner"]) - px),
                    batch=batch,
                )

            if crossed:
                yield step("ambiguous", qty, net)
                net += sign * qty
                avg = None
                seen = True
                continue
            if net * sign < 0:
                q = min(abs(net), qty)
                yield step(
                    "unpriced" if avg is None else "lock" if avg + px <= 1 else "loss", q, net
                )
                net += q * sign
                qty -= q
                if abs(net) < 1e-8:
                    net = 0.0
                if qty > 1e-8:
                    yield step("flip", qty, net)
                    avg = px
                    net = sign * qty
            else:
                if not net:
                    kind = "reopen" if seen else "initial"
                    avg = px
                elif avg is None:
                    kind = "unknown_add"
                else:
                    kind = (
                        "add_up"
                        if px - avg >= 0.005
                        else "add_down"
                        if px - avg <= -0.005
                        else "flat_add"
                    )
                    avg = (abs(net) * avg + cost) / (abs(net) + qty)
                yield step(kind, qty, net)
                net += sign * qty
            seen = True


def metrics(group):
    by_window = Counter()
    for f in group:
        by_window[f["s"]] += f["net"]
    cost = sum(f["cost"] for f in group)
    qty = sum(f["qty"] for f in group)
    net = sum(by_window.values())
    return dict(
        n=len(group),
        windows=len(by_window),
        qty=round(qty, 2),
        cost=round(cost, 2),
        net=round(net, 2),
        per100=round(net / qty * 100, 3) if qty else None,
        no_top5=round(sum(sorted(by_window.values())[:-5]), 2),
        median_sec=median(f["t"] for f in group) if group else None,
    )


def analyze(rows):
    groups = defaultdict(list)
    peak = []
    for r in rows:
        steps = list(actions(r))
        z = split(r)
        if (
            abs(sum(f["net"] for f in steps) - z["net"]) > 1e-4
            or abs(sum(f["cost"] for f in steps) - z["cost"]) > 1e-4
        ):
            raise ValueError("Cash mismatch")
        x = 0.0
        for idx, f in enumerate(steps):
            x += f["qty"] * (1 if f["side"] == "Up" else -1)
            if idx + 1 == len(steps) or f["t"] != steps[idx + 1]["t"]:
                peak.append(abs(x))
            groups[f["kind"]].append(f)
            groups[f["route"]].append(f)
            groups[f["route"] + "_" + f["kind"]].append(f)
            if abs(f["batch"] - 500) < 0.01 and f["kind"] != "ambiguous":
                groups["block500"].append(f)
            if f["price"] < 0.1:
                groups["dust"].append(f)
            if 0.1 <= f["price"] < 0.4:
                groups["cheap"].append(f)
            if f["price"] >= 0.95:
                groups["expensive"].append(f)
    return dict(
        all=summary([split(r) for r in rows]),
        peak=max(peak),
        groups={k: metrics(v) for k, v in groups.items()},
    )


def main(root):
    old = account(root / "almach_prior")
    new = account(root / "almach_1212")
    periods = {
        "prior": old,
        "recent": new,
        "nov23_dec4": old[: 12 * 288],
        "dec5": old[12 * 288 :],
        "dec6_8": new[: 3 * 288],
        "dec9_11": new[3 * 288 : 6 * 288],
        "dec12": new[6 * 288 :],
    }
    report = {k: analyze(v) for k, v in periods.items()}
    (root / "almach_1212/inventory.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(k, v["peak"], v["all"]["net"], v["all"]["paired"], v["all"]["residual"])
        print(
            {
                g: x["net"]
                for g, x in v["groups"].items()
                if "_" not in g or g.startswith("add") or g == "flat_add"
            }
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
