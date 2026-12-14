"""Generate paired scenario metrics. Overlapping study periods stay separate."""

import json
import sys
from pathlib import Path

from almach_replay import POLICIES, SCENARIOS
from almach_review import compare, summary

BATCHES = {
    "dec6": ["btc5_dec6"],
    "dec11": ["btc5_dec11"],
    "prior": ["btc5_prior"],
    "nov23_dec7": ["btc5_hist", "btc5_confirm"],
    "dec8_10": ["almach_books"],
}


def aggregate(path):
    report = {}
    wallet = {r["s"]: r for r in json.loads((path / "windows.json").read_text())}
    for batch, datasets in BATCHES.items():
        report[batch] = {}
        for scenario in SCENARIOS:
            results = {}
            for name in (*POLICIES, "passive"):
                rows = [
                    r
                    for d in datasets
                    for r in json.loads((path / f"{d}.{scenario}.{name}.json").read_text())
                ]
                indexed = {r["s"]: r for r in rows}
                if len(indexed) != len(rows):
                    raise ValueError("Duplicate market")
                if name == "base":
                    base = indexed
                    if batch == "dec8_10" and scenario == "touch":
                        report[batch]["wallet_vs_base"] = compare(
                            {s: wallet[s] for s in base}, base
                        )
                if base.keys() != indexed.keys() or any(
                    base[s]["winner"] != r["winner"] for s, r in indexed.items()
                ):
                    raise ValueError("Misaligned replay")
                if name != "passive" and any(
                    (base[s]["side"], base[s]["elapsed"]) != (r["side"], r["elapsed"])
                    for s, r in indexed.items()
                ):
                    raise ValueError("Changed initial entry")
                stat = summary(rows)
                stat["stress_net"] = round(sum(r["net"] - 0.01 * r["shares"] for r in rows), 4)
                stat["tp_windows"] = sum(r.get("tp", 0) for r in rows)
                stat["improved"] = sum(r["net"] > base[r["s"]]["net"] + 1e-6 for r in rows)
                stat["worse"] = sum(r["net"] < base[r["s"]]["net"] - 1e-6 for r in rows)
                if name == "passive":
                    stat["hold"] = round(sum(r["hold"] for r in rows), 4)
                results[name] = stat
            report[batch][scenario] = results
            print(batch, scenario, *[round(v["net"], 2) for v in results.values()])
    (path / "scenarios.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    aggregate(Path(sys.argv[1]) / "almach_1212")
