"""Save matched reserve results and raw price bands separately from inventory batches."""

import json
import sys
from collections import Counter
from pathlib import Path

from almach_inventory import actions
from almach_review import account, summary


def attribution(root):
    path = root / "almach_1212"
    out = {}
    for name in ("almach_prior", "almach_1212"):
        rows = account(root / name)
        levels = [0, 0.10, 0.40, 0.60, 0.70, 0.95, 1.01]
        stats = {}
        for low, high in zip(levels[:-1], levels[1:], strict=True):
            group = Counter()
            for r in rows:
                for f in r["fills"]:
                    if low - 1e-6 <= f["price"] < high - 1e-6:
                        group.update(
                            count=1,
                            qty=f["qty"],
                            cost=f["cost"],
                            pnl=f["qty"] * (f["side"] == r["winner"]) - f["cost"],
                        )
            stats[str(low)] = group
        blocks = {
            (r["s"], f["t"])
            for r in rows
            for f in actions(r)
            if f["kind"] != "ambiguous" and abs(f["batch"] - 500) < 0.01
        }
        out[name] = dict(bands=stats, blocks=len(blocks))
    base = {x["s"]: x for x in json.loads((path / "almach_reserve.touch.base.json").read_text())}
    fills = {
        s: (q, pnl)
        for s, d, lag, _, q, _, pnl, _ in json.loads(
            (path / "checks_almach_reserve.json").read_text()
        )
        if d == "1" and lag == "5"
    }
    wallet = [r for r in json.loads((path / "windows.json").read_text()) if r["s"] in base]
    if (
        base.keys() != fills.keys()
        or len(wallet) != len(base)
        or any(r["winner"] != base[r["s"]]["winner"] for r in wallet)
    ):
        raise ValueError("Mismatched reserve")
    out["wallet"] = summary(wallet)
    out["base"] = summary(list(base.values()))
    for a, b in ((1, 1), (1, 0), (0, 1), (0, 0)):
        ids = [s for s, r in base.items() if bool(r["n"]) == a and bool(fills[s][0]) == b]
        out[f"base{a}_candidate{b}"] = dict(
            windows=len(ids),
            base=sum(base[s]["net"] for s in ids),
            candidate=sum(fills[s][1] for s in ids),
        )
    (path / "attribution.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    attribution(Path(sys.argv[1]))
