"""Produce aggregate scorecards and a local interactive chart without account identifiers."""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from original_compare import LATE, SPLIT, attribution, summarize

SERIES = {
    "fixed.5.5.0": "原版 5/5",
    "ab5.5.5.0": "AB5 0.5 秒",
    "ab5.10.5.0": "AB5 1 秒",
    "ab5.20.5.0": "AB5 2 秒",
    "original.5.5.0": "原版动态",
    "five_ten.5.5.0": "原版 5/10",
    "v42.5.5.0": "早版 v4.2",
    "fixed.5.5.1": "原版穿价 1¢",
    "early.5.5.0": "AB5 提前入场",
    "fixed.8.4.0": "原版 0.8 / 0.4 秒",
    "fixed.35.34.0": "原版 3.5 / 3.4 秒",
}
GROUPS = {
    "btc5_dec6": "12/06 原版实盘同期",
    "btc5_prior": "11/16–22 独立复核",
    "btc5_hist": "11/23–12/07 第一批",
    "btc5_confirm": "11/23–12/07 第二批",
    "both": "11/23–12/07 两批合并",
    "btc5_dec11": "12/11 白天",
    "overnight": "12/11–12 本地夜盘",
}


def stats(rows):
    out = summarize(rows)
    daily = defaultdict(float)
    for r in rows:
        daily[r["s"] // 86400] += r["pnl"]
    qty = sum(r["qty"] if "qty" in r else sum(f["qty"] for f in r.get("fills", [])) for r in rows)
    return dict(
        windows=len(rows),
        **out,
        builds=sum(r.get("attempts", 0) for r in rows),
        after_cent=round(out["net"] - 0.01 * qty, 6),
        drop_day=round(out["net"] - max(daily.values()), 6),
        hedges=sum(r.get("hedge", 0) for r in rows),
        hold=round(sum(r.get("hold", 0) for r in rows), 6)
        if any("hold" in r for r in rows)
        else None,
    )


def paired(a, b):
    """AB5 less fixed maker. Resample whole UTC days and retain inactive markets."""
    if [(r["s"], r["winner"]) for r in a] != [(r["s"], r["winner"]) for r in b]:
        raise ValueError("Mismatched sample")
    daily = defaultdict(float)
    for x, y in zip(a, b, strict=True):
        daily[x["s"] // 86400] += x["pnl"] - y["pnl"]
    rng = random.Random(42)
    values = list(daily.values())
    nets = sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))
    return [round(z, 4) for z in (sum(values), nets[249], nets[9749])]


def report(root):
    data = {}
    table = []

    def load(key):
        return json.loads((root / f"{key}.json").read_text())

    live = load("live")
    details = {
        "attribution": attribution(live),
        "before_split": summarize([r for r in live if r["s"] < SPLIT]),
    }
    for name, title in GROUPS.items():
        samples = {}
        for key in SERIES:
            parts = ["btc5_hist", "btc5_confirm"] if name == "both" else [name]
            samples[key] = sorted(
                [r for part in parts for r in load(f"{part}.{key}")], key=lambda r: r["s"]
            )
        if name == "btc5_dec6":
            samples = {"live": live, **samples}
        base = samples["fixed.5.5.0"]
        if len(set(r["s"] for r in base)) != len(base):
            raise ValueError("Duplicate markets")
        for rows in samples.values():
            if [(r["s"], r["winner"]) for r in rows] != [(r["s"], r["winner"]) for r in base]:
                raise ValueError("Mismatched sample")
        if name in ("both", "btc5_prior", "btc5_hist", "btc5_confirm"):
            details[name] = dict(paired=paired(samples["ab5.5.5.0"], base))
            if name == "both":
                details[name]["early_days"] = {
                    k: stats([r for r in v if r["s"] < LATE]) for k, v in samples.items()
                }
        series = []
        for key, rows in samples.items():
            s = stats(rows)
            table.append(dict(sample=name, model=key, **s))
            series.append(
                dict(
                    label=SERIES.get(key, "原版 LIVE"),
                    **s,
                    values=[round(r["pnl"], 6) for r in rows],
                )
            )
        data[name] = dict(title=title, times=[r["s"] for r in base], series=series)
    with (root / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (root / "comparison.json").write_text(json.dumps(details, indent=2))
    template = Path(__file__).with_name("comparison.html.in").read_text()
    (root / "comparison.html").write_text(
        template.replace("__SERIES__", json.dumps(data, ensure_ascii=False))
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]) / "compare_dec6")
