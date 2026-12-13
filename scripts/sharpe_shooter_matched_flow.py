"""Same dataset, price tick and 30s time cell. Reference vs public passive seller prints."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from sharpe_shooter_book_sim import PRINT_DATASETS
from sharpe_shooter_inventory_study import band, load


def stats():
    ref = {ws: (w, fs) for ws, c, w, fs, *_ in load()}
    for dataset in PRINT_DATASETS[1:]:
        folder = Path(dataset)
        cat = json.loads((folder / "catalog.json").read_text())
        selected = {int(s) for s in cat if int(s) in ref}
        matches = {}
        keys = defaultdict(list)
        totals = defaultdict(Counter)
        base = defaultdict(lambda: [0.0, 0.0])
        gross = defaultdict(Counter)
        for ws in selected:
            winner, fs = ref[ws]
            assert (cat[str(ws)][1] == "Up") == (winner == 0)
            for t, i, p, q, cash, tx in fs:
                keys[ws, tx.removeprefix("0x").lower(), i, round(p, 3)].append((t, q, cash))
        with gzip.open(folder / "prints.csv.gz", "rt") as f:
            for line in f:
                fields = line.split(",")
                ws, ms = int(fields[0]), int(fields[1])
                if ws not in selected or not 0 <= ms < 300000:
                    continue
                buyer = fields[6] == "BUY"
                i = 0 if (fields[5] == "1") == buyer else 1
                p = float(fields[7])
                p = round(p if buyer else 1 - p, 3)
                q = float(fields[8])
                key = ws, fields[4].removeprefix("0x").lower(), i, p
                cell = p, ms // 30000
                totals[cell][ws] += q
                profit = q * (p - (i == ref[ws][0]))
                gross[cell][ws] += profit
                base[cell][0] += q
                base[cell][1] += profit
                if key in keys:
                    matches.setdefault(key, (ms, cell))
        rows = defaultdict(list)
        for key, (ms, cell) in matches.items():
            ws, _, i, p = key
            won = ref[ws][0] == i
            for t, q, _cash in keys[key]:
                rows[band(p)].append((ws, cell, p, q, won, 1000 * t - ms))
        print(
            folder.name,
            len(selected),
            "matched",
            sum(map(len, rows.values())),
            "of",
            sum(0 <= x[0] < 300 for v in keys.values() for x in v),
        )
        for b, rs in rows.items():
            comp = []
            for ws, cell, p, q, won, delay in rs:
                # Use other windows only. Need side-specific outcome counts, not just volume.
                volume, profits = base[cell]
                v = volume - totals[cell][ws]
                if v < 100 or len(totals[cell]) < 6:
                    continue
                expected = (profits - gross[cell][ws]) / v
                comp.append((q, q * (p - won), q * expected, delay))
            if not comp:
                continue
            q, p, m, delta = zip(*comp, strict=True)
            print(
                b,
                len(comp),
                round(sum(q)),
                round(100 * sum(p) / sum(q), 3),
                round(100 * sum(m) / sum(q), 3),
                sorted(delta)[len(delta) // 2],
            )


if __name__ == "__main__":
    stats()
