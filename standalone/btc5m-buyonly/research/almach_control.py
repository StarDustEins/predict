"""Wallet-vs-other passive prints, standardized by date, price and remaining time."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from almach_prints import read
from almach_ticks import orders
from profit_lab import archive

SAMPLES = ("almach_books", "btc5_dec11", "almach_check", "almach_reserve")


def band(p):
    if p < 0.10:
        return "under10"
    if p < 0.40:
        return "10_40"
    if p < 0.95:
        return "40_95"
    return "95plus"


def run(root, name):
    path = root / name
    wallet = orders(root)
    prints = defaultdict(list)
    for s, t, _lag, h, u, p, q in read(path):
        prints[s].append((t, h, u, p, q))
    other = defaultdict(Counter)
    ours = defaultdict(Counter)
    for sample in archive(path, 10):
        s, _, winner, rows, _ = sample
        for t, h, u, p, q in prints[s]:
            if t < 2000 or t >= 298000:
                continue
            b = rows[t // 100 - 6][4 - u]
            post = rows[t // 100 + 20][4 - u]
            if not b.ask or not b.bid or not post.ask or not post.bid:
                continue
            win = int(u == (winner == "Up"))
            mid = (post.ask + post.bid) / 2
            xs = wallet.get((s, h), [])
            if xs:
                target = ours
                legs = [
                    (round(x["price"], 3), x["size"]) for x in xs if u == (x["outcome"] == "Up")
                ]
            else:
                target = other
                legs = [(p, q)]
            for price, qty in legs:
                if qty <= 0:
                    continue
                k = (s // 86400, t // 30000, round(price, 2), band(price))
                target[k].update(q=qty, gain=qty * (win - price), move=qty * (mid - price))
    groups = defaultdict(Counter)
    for k, x in ours.items():
        for label in (k[-1], "all"):
            dest = groups[label]
            dest.update(total=x["q"])
            y = other[k]
            if not y["q"]:
                continue
            scale = x["q"] / y["q"]
            dest.update(
                q=x["q"],
                gain=x["gain"],
                move=x["move"],
                control=y["gain"] * scale,
                control_move=y["move"] * scale,
            )
    return groups


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = {n: run(root, n) for n in SAMPLES}
    (root / "almach_1212/control.json").write_text(json.dumps(result, indent=2))
    for name, groups in result.items():
        for k, v in groups.items():
            print(
                name,
                k,
                round(v["q"] / v["total"], 3),
                *[
                    round(100 * v[key] / v["q"], 2)
                    for key in ("gain", "control", "move", "control_move")
                ],
            )
