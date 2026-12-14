"""Pair every window, including misses. Freeze on development markets before comparison."""

import csv
import json
import sys
from pathlib import Path

from ab6 import DEV, MODELS, params
from compare_report import paired, stats
from replay import ROOT

from btc5m_buyonly.config import load_params

SETS = {
    "btc5_hist": "开发 A",
    "btc5_prior": "开发 B",
    "btc5_confirm": "复核",
    "btc5_ab6_holdout": "11/09–15 首次留出",
    "btc5_late_holdout": "11/02–08 二次留出",
    "btc5_dec6": "原版同期",
    "btc5_dec11": "12/11 白天",
}
LABELS = {"ref": "原版固定 5 份", "ab5": "AB5", "wide": "AB6", "late": "仅延后截止"}
DELAYS = ("500", "1000", "2000", "slow_ack")


def load(root, dataset, variant, delay, warm=False):
    path = root / ("ab6_warm" if warm else "ab6") / f"{dataset}.{variant}.{delay}.json"
    if not path.exists() and variant == "ref" and not warm:
        path = root / "compare_dec6" / f"{dataset}.fixed.5.5.0.json"
    return json.loads(path.read_text())


def select(root):
    scores = {}
    for name in MODELS:
        if name == "maker":
            continue
        scores[name] = min(
            stats(load(root, d, name, delay))["after_cent"]
            for d in DEV
            for delay in ("500", "1000")
        )
    return scores


def compare(a, b):
    # a = candidate, b = AB5. Identical settlement labels, no re-ordering.
    if [(r["s"], r["winner"]) for r in a] != [(r["s"], r["winner"]) for r in b]:
        raise ValueError("Market or settlement mismatch")
    diff = {}
    for key, mask in {
        "added": lambda x, y: x and not y,
        "lost": lambda x, y: y and not x,
        "both": lambda x, y: x and y,
    }.items():
        subset = [
            x["pnl"] - y["pnl"] for x, y in zip(a, b, strict=True) if mask(x["traded"], y["traded"])
        ]
        diff[key] = len(subset)
        diff[key + "_net"] = round(sum(subset), 6)
    return diff


def verify_extension(candidate, baseline):
    """Without a timeout pause, extending the deadline must preserve every prior order."""
    for a, b in zip(candidate, baseline, strict=True):
        if b["attempts"] and a != b:
            raise ValueError("Existing AB5 attempt changed")
        if not b["attempts"] and a["attempts"] and not 178 <= a["elapsed"] < 268:
            raise ValueError("New attempt outside extension")


def write(root):
    scores = select(root)
    best = max(scores, key=scores.get)
    if best != "wide" or load_params(ROOT / "configs/btc_5m_ab6_paper.json") != params(best):
        raise ValueError("Frozen rule mismatch")
    chart = dict(
        ab6=dict(
            intro=(
                "全部为模拟净收益。11/09–15 用于检验 AB6，11/02–08 用于复核延后截止。"
                "日期按 UTC 抽样，图中时间为北京时间。"
            ),
            note=(
                "原版为固定 5 份挂单。AB5 在第 60–178 秒尝试一次 IOC，"
                "AB6 在第 12–268 秒寻找第一个可提交报价。截止秒不包含在内。"
                "仅延后截止沿用 AB5 的规则，只将截止从 178 秒推迟到 268 秒。"
                "默认 500 毫秒，慢回报为 500 毫秒到达、2 秒终态。"
                "两批合并时按时间重排，独立运行的暂停状态不共享。"
                "历史回放不能准确还原挂单队列与真实成交。"
            ),
        )
    )
    table = []
    diffs = []
    seen = set()
    for name in SETS:
        if name in ("btc5_dec6", "btc5_dec11"):
            continue
        catalog = json.loads((root / name / "catalog.json").read_text())
        cids = {v[0] for v in catalog.values()}
        if len(cids) != len(catalog) or seen & cids:
            raise ValueError("Overlapping evaluation markets")
        seen.update(cids)
    for warm in (False, True):
        for d in (*SETS, "both"):
            if not warm and d == "btc5_late_holdout":
                continue
            sets = (d,) if d != "both" else ("btc5_hist", "btc5_confirm")

            def get(v, t, sets=sets, warm=warm):
                return sorted(
                    [r for name in sets for r in load(root, name, v, t, warm)], key=lambda r: r["s"]
                )

            ref = get("ref", "500")
            series = []

            def add(label, rows, series=series):
                series.append(
                    dict(label=label, **stats(rows), values=[round(r["pnl"], 6) for r in rows])
                )

            add(LABELS["ref"], ref)
            for tag in DELAYS:
                baseline = get("ab5", tag)
                if tag == "500":
                    compare(ref, baseline)
                    table.append(dict(warm=warm, sample=d, policy="ref", ms=tag, **stats(ref)))
                for key in ("ab5", "wide", "late") if warm else ("ab5", "wide"):
                    rows = baseline if key == "ab5" else get(key, tag)
                    table.append(dict(warm=warm, sample=d, policy=key, ms=tag, **stats(rows)))
                    suffix = "慢回报" if tag == "slow_ack" else tag + " ms"
                    add(LABELS[key] + " " + suffix, rows)
                    if key == "ab5":
                        continue
                    if key == "late" and tag in ("500", "1000"):
                        verify_extension(rows, baseline)
                    change, low, high = paired(rows, baseline)
                    many_days = len({r["s"] // 86400 for r in rows}) > 1
                    diffs.append(
                        dict(
                            warm=warm,
                            sample=d,
                            ms=tag,
                            policy=key,
                            delta=change,
                            low=low if many_days else None,
                            high=high if many_days else None,
                            **compare(rows, baseline),
                        )
                    )
            title = SETS.get(d, "两批合并") + (" · 提前订阅" if warm else " · 从开盘开始")
            detail = "使用开盘前 60 秒预热动量。" if warm else "动量从本窗开盘开始累计。"
            chart[f"{d}_{warm}"] = dict(
                title=title,
                detail=detail,
                visible=4 if warm else 3,
                times=[r["s"] for r in ref],
                series=series,
            )
    chart = {"ab6": chart.pop("ab6"), "holdout": chart.pop("btc5_ab6_holdout_True"), **chart}
    template = Path(__file__).with_name("comparison.html.in").read_text()
    (root / "ab6" / "comparison.html").write_text(
        template.replace("__SERIES__", json.dumps(chart, ensure_ascii=False))
    )
    for filename, rows in [("scores.csv", table), ("paired.csv", diffs)]:
        with (root / "ab6" / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (root / "ab6" / "selection.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    write(Path(sys.argv[1]))
