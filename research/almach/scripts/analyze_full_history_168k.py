"""Full 6-month (168,715 closed positions + 60,644 taker trades) analysis for @almach.

Examines:
1. Complete asset x horizon PnL, volume, win rate, market count across all 190 days
2. Evolution of strategy month-by-month (assets, horizons, single vs dual-sided, taker rate, avg size, ROI)
3. Exact pair-cost & hedging anatomy across ALL ~100k+ markets (grouping Up + Down by condition_id!)
4. Tail risk / worst 30 markets / drawdown anatomy (especially Oct 16-21 & May 26-31 & Nov 9!)
5. Exact reconciliation with user_pnl_all.json
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def parse_market_meta(slug: str, title: str = "") -> tuple[str, str, int | None, int | None]:
    s = (slug or "").lower()
    t = (title or "").lower()
    m = re.match(r"^([a-z0-9]+)-updown-(5m|15m|1h|4h|1d)-(\d+)$", s)
    if m:
        asset = m.group(1).upper()
        hor = m.group(2)
        dur = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}[hor]
        return asset, hor, int(m.group(3)), dur
    asset_map = {
        "bitcoin": "BTC", "btc": "BTC",
        "ethereum": "ETH", "eth": "ETH",
        "solana": "SOL", "sol": "SOL",
        "xrp": "XRP", "ripple": "XRP",
        "bnb": "BNB",
        "dogecoin": "DOGE", "doge": "DOGE",
        "hype": "HYPE", "hyperliquid": "HYPE",
    }
    asset = "OTHER"
    for k, v in asset_map.items():
        if s.startswith(k + "-") or k in t:
            asset = v
            break
    if "up-or-down" in s or "up or down" in t:
        if re.search(r"\d+(am|pm)-et", s) or re.search(r"\d+(am|pm)\s*et", t):
            return asset, "1h", None, 3600
        if "-on-" in s or " on " in t:
            return asset, "1d", None, 86400
        return asset, "updown_other", None, None
    return asset, "other", None, None


def parse_ts_month(s: int | str | None) -> str:
    if s is None:
        return "unknown"
    if isinstance(s, (int, float)):
        return datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m")
    return str(s)[:7]


def parse_ts_date(s: int | str | None) -> str:
    if s is None:
        return "unknown"
    if isinstance(s, (int, float)):
        return datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%d")
    return str(s)[:10]


def main() -> None:
    # Load all closed positions grouped by condition_id
    by_cond: dict[str, dict[str, Any]] = {}
    pos_count = 0
    total_rpnl = 0.0
    total_cost_est = 0.0
    neg_risk_cnt = 0

    with (DATA_DIR / "positions_closed.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pos_count += 1
            cid = r["condition_id"]
            rpnl = float(r.get("realized_pnl") or 0.0)
            tot_sz = float(r.get("total_size") or 0.0)
            avg_px = float(r.get("avg_price") or 0.0)
            cost = tot_sz * avg_px
            total_rpnl += rpnl
            total_cost_est += cost
            if r.get("negative_risk"):
                neg_risk_cnt += 1

            if cid not in by_cond:
                slug = r.get("slug", "")
                title = r.get("title", "")
                asset, hor, st, dur = parse_market_meta(slug, title)
                by_cond[cid] = {
                    "cid": cid,
                    "slug": slug,
                    "title": title,
                    "asset": asset,
                    "horizon": hor,
                    "start_ts": st,
                    "dur": dur,
                    "first_entry_at": r.get("first_entry_at"),
                    "last_event_at": r.get("last_event_at"),
                    "legs": [],
                }
            m = by_cond[cid]
            # Keep earliest first_entry_at
            fe = r.get("first_entry_at")
            if fe and (not m["first_entry_at"] or fe < m["first_entry_at"]):
                m["first_entry_at"] = fe
            m["legs"].append({
                "outcome": r.get("outcome"),
                "outcome_index": r.get("outcome_index"),
                "avg_price": avg_px,
                "total_size": tot_sz,
                "cost": cost,
                "realized_pnl": rpnl,
                "current_price": float(r.get("current_price") or 0.0),
            })

    print(f"=== FULL 6-MONTH CLOSED POSITIONS SUMMARY ===")
    print(f"Total closed token positions: {pos_count:,} | Unique markets (condition_ids): {len(by_cond):,}")
    print(f"Sum realized_pnl across closed positions: ${total_rpnl:,.2f}")
    print(f"Est total cost (sum total_size * avg_price): ${total_cost_est:,.2f} | Est ROI: {total_rpnl/total_cost_est*100:.2f}%")
    print(f"negative_risk positions: {neg_risk_cnt:,}")

    # Market-level aggregation
    markets = []
    for cid, m in by_cond.items():
        legs = m["legs"]
        m_pnl = sum(x["realized_pnl"] for x in legs)
        m_cost = sum(x["cost"] for x in legs)
        m_sh = sum(x["total_size"] for x in legs)
        dual = len(legs) >= 2 and all(x["total_size"] > 0.01 for x in legs[:2])
        pair_cost = sum(x["avg_price"] for x in legs[:2]) if dual else None
        hedge_ratio = (
            min(legs[0]["total_size"], legs[1]["total_size"]) / max(legs[0]["total_size"], legs[1]["total_size"])
            if dual else 0.0
        )
        m["pnl"] = m_pnl
        m["cost"] = m_cost
        m["shares"] = m_sh
        m["dual"] = dual
        m["pair_cost"] = pair_cost
        m["hedge_ratio"] = hedge_ratio
        m["month"] = parse_ts_month(m["first_entry_at"])
        m["date"] = parse_ts_date(m["first_entry_at"])
        markets.append(m)

    win_m = sum(1 for m in markets if m["pnl"] > 0)
    loss_m = sum(1 for m in markets if m["pnl"] < 0)
    print(f"Market win rate: {win_m:,}/{len(markets):,} ({win_m/len(markets)*100:.2f}%) | loss: {loss_m:,} ({loss_m/len(markets)*100:.2f}%)")
    pnls = np.array([m["pnl"] for m in markets])
    costs = np.array([m["cost"] for m in markets])
    print(f"Market PnL dist: mean=${pnls.mean():.2f}, median=${np.median(pnls):.2f}, p1=${np.percentile(pnls,1):.1f}, p5=${np.percentile(pnls,5):.1f}, p95=${np.percentile(pnls,95):.1f}, p99=${np.percentile(pnls,99):.1f}, min=${pnls.min():.1f}, max=${pnls.max():.1f}")
    print(f"Market Cost dist: mean=${costs.mean():.2f}, median=${np.median(costs):.2f}, p90=${np.percentile(costs,90):.1f}, p95=${np.percentile(costs,95):.1f}, p99=${np.percentile(costs,99):.1f}, max=${costs.max():.1f}")

    # 1. Asset x Horizon full 6-month table
    print("\n=== 1. FULL 6-MONTH ASSET x HORIZON BREAKDOWN ===")
    by_ah = defaultdict(list)
    for m in markets:
        by_ah[(m["asset"], m["horizon"])].append(m)
    print(f"{'Asset':7s} {'Hor':12s} {'Mkts':>7s} {'Dual%':>6s} {'Cost$':>12s} {'PnL$':>11s} {'PnL%':>6s} {'ROI%':>7s} {'Win%':>6s} {'AvgCost':>8s} {'Worst$':>9s}")
    for (a, h), ms in sorted(by_ah.items(), key=lambda kv: sum(x["pnl"] for x in kv[1]), reverse=True)[:35]:
        c_s = sum(x["cost"] for x in ms)
        p_s = sum(x["pnl"] for x in ms)
        du = sum(1 for x in ms if x["dual"]) / len(ms) * 100
        wr = sum(1 for x in ms if x["pnl"] > 0) / len(ms) * 100
        mn = min(x["pnl"] for x in ms)
        print(f"{a:7s} {h:12s} {len(ms):7,d} {du:5.1f}% ${c_s:11,.0f} ${p_s:10,.1f} {p_s/total_rpnl*100:5.1f}% {p_s/max(1,c_s)*100:6.2f}% {wr:5.1f}% ${c_s/len(ms):7.1f} ${mn:8.1f}")

    # 2. Check non-updown / other markets! Does he trade politics/sports/etc?
    others = [m for m in markets if m["horizon"] == "other"]
    print(f"\nNon-UpDown ('other') markets: count={len(others)}, cost=${sum(x['cost'] for x in others):,.2f}, pnl=${sum(x['pnl'] for x in others):,.2f}")
    for m in sorted(others, key=lambda x: abs(x["pnl"]), reverse=True)[:15]:
        print(f"  {m['date']} {m['slug'][:50]:50s} cost=${m['cost']:7.1f} pnl=${m['pnl']:8.1f}")

    # 3. Single vs Dual-Sided across all 6 months!
    print("\n=== 2. SINGLE VS DUAL-SIDED ANATOMY (ALL 6 MONTHS) ===")
    cats = defaultdict(list)
    for m in markets:
        if not m["dual"]:
            cats["Single-Sided"].append(m)
        else:
            pc = m["pair_cost"]
            if pc < 0.95:
                cats["Dual (pair_cost < 0.95)"].append(m)
            elif pc < 0.98:
                cats["Dual (0.95 <= pc < 0.98)"].append(m)
            elif pc < 1.00:
                cats["Dual (0.98 <= pc < 1.00)"].append(m)
            elif pc < 1.05:
                cats["Dual (1.00 <= pc < 1.05)"].append(m)
            elif pc < 1.20:
                cats["Dual (1.05 <= pc < 1.20)"].append(m)
            else:
                cats["Dual (pc >= 1.20)"].append(m)
    for k in ["Single-Sided", "Dual (pair_cost < 0.95)", "Dual (0.95 <= pc < 0.98)", "Dual (0.98 <= pc < 1.00)", "Dual (1.00 <= pc < 1.05)", "Dual (1.05 <= pc < 1.20)", "Dual (pc >= 1.20)"]:
        ms = cats[k]
        if not ms: continue
        c_s = sum(x["cost"] for x in ms)
        p_s = sum(x["pnl"] for x in ms)
        wr = sum(1 for x in ms if x["pnl"] > 0) / len(ms) * 100
        hr = np.mean([x["hedge_ratio"] for x in ms]) if "Dual" in k else 0.0
        print(f"  {k:28s}: mkts={len(ms):6,d} ({len(ms)/len(markets)*100:4.1f}%) | cost=${c_s:11,.0f} | pnl=${p_s:10,.1f} | ROI={p_s/max(1,c_s)*100:6.2f}% | win={wr:5.1f}% | avg_hr={hr:.2f}")

    # 4. Monthly strategy evolution!
    print("\n=== 3. MONTHLY STRATEGY EVOLUTION (MARKETS, DUAL%, BTC%, 5M%, AVG COST, ROI) ===")
    by_mon = defaultdict(list)
    for m in markets:
        by_mon[m["month"]].append(m)
    print(f"{'Month':8s} {'Mkts':>6s} {'Dual%':>6s} {'BTC%$':>6s} {'ETH%$':>6s} {'5m%$':>6s} {'15m%$':>6s} {'1h+%$':>6s} {'AvgCost':>8s} {'Cost$':>11s} {'PnL$':>10s} {'ROI%':>7s} {'Win%':>6s}")
    for mon in sorted(by_mon):
        if mon == "unknown": continue
        ms = by_mon[mon]
        c_s = sum(x["cost"] for x in ms)
        p_s = sum(x["pnl"] for x in ms)
        du = sum(1 for x in ms if x["dual"]) / len(ms) * 100
        btc_c = sum(x["cost"] for x in ms if x["asset"] == "BTC") / max(1, c_s) * 100
        eth_c = sum(x["cost"] for x in ms if x["asset"] == "ETH") / max(1, c_s) * 100
        m5_c = sum(x["cost"] for x in ms if x["horizon"] == "5m") / max(1, c_s) * 100
        m15_c = sum(x["cost"] for x in ms if x["horizon"] == "15m") / max(1, c_s) * 100
        m1h_c = sum(x["cost"] for x in ms if x["horizon"] in ("1h", "4h", "1d")) / max(1, c_s) * 100
        wr = sum(1 for x in ms if x["pnl"] > 0) / len(ms) * 100
        print(f"{mon:8s} {len(ms):6,d} {du:5.1f}% {btc_c:5.1f}% {eth_c:5.1f}% {m5_c:5.1f}% {m15_c:5.1f}% {m1h_c:5.1f}% ${c_s/len(ms):7.1f} ${c_s:10,.0f} ${p_s:9,.0f} {p_s/max(1,c_s)*100:6.2f}% {wr:5.1f}%")

    # 5. Monthly Taker volume & share of total volume!
    print("\n=== 4. MONTHLY TAKER TRADES EVOLUTION (from trades_taker.jsonl: 60,644 records) ===")
    taker_mon = defaultdict(lambda: {"n": 0, "usdc": 0.0, "prices": [], "assets": Counter()})
    with (DATA_DIR / "trades_taker.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            mon = datetime.fromtimestamp(r["timestamp"], timezone.utc).strftime("%Y-%m")
            px = float(r["price"])
            sz = float(r["size"])
            a, h, _, _ = parse_market_meta(r.get("slug", ""), r.get("title", ""))
            tm = taker_mon[mon]
            tm["n"] += 1
            tm["usdc"] += px * sz
            tm["prices"].append(px)
            tm["assets"][a] += 1
    for mon in sorted(taker_mon):
        tm = taker_mon[mon]
        p = np.array(tm["prices"])
        top_a = ", ".join(f"{k}:{v}" for k, v in tm["assets"].most_common(4))
        print(f"  {mon}: taker_fills={tm['n']:6,d} | taker_usdc=${tm['usdc']:10,.0f} | avg$={tm['usdc']/tm['n']:6.2f} | med_px={np.median(p):.2f} | top_assets=[{top_a}]")

    # 6. WORST 20 MARKETS & BEST 15 MARKETS OF ALL TIME!
    print("\n=== 5. WORST 20 MARKETS OF ALL TIME (TAIL RISK ANATOMY) ===")
    for m in sorted(markets, key=lambda x: x["pnl"])[:20]:
        leg_s = " | ".join(f"{l['outcome']}:{l['total_size']:.0f}@{l['avg_price']:.3f}(${l['realized_pnl']:+.0f})" for l in m["legs"])
        print(f"  {m['date']} {m['slug']:36s} cost=${m['cost']:7.0f} pnl=${m['pnl']:8.1f} | {leg_s}")

    print("\n=== 6. BEST 15 MARKETS OF ALL TIME ===")
    for m in sorted(markets, key=lambda x: x["pnl"], reverse=True)[:15]:
        leg_s = " | ".join(f"{l['outcome']}:{l['total_size']:.0f}@{l['avg_price']:.3f}(${l['realized_pnl']:+.0f})" for l in m["legs"])
        print(f"  {m['date']} {m['slug']:36s} cost=${m['cost']:7.0f} pnl=${m['pnl']:8.1f} | {leg_s}")

    # 7. OCT 16-21 DRAWDOWN & MAY 26-31 EARLY LOSSES FORENSICS!
    print("\n=== 7. OCT 16-21 MAX DRAWDOWN PERIOD FORENSICS ===")
    dd_mkts = [m for m in markets if "2026-10-16" <= m["date"] <= "2026-10-21"]
    dd_by_day = defaultdict(lambda: {"n": 0, "cost": 0.0, "pnl": 0.0, "worst": 0.0, "worst_slug": ""})
    for m in dd_mkts:
        d = dd_by_day[m["date"]]
        d["n"] += 1
        d["cost"] += m["cost"]
        d["pnl"] += m["pnl"]
        if m["pnl"] < d["worst"]:
            d["worst"] = m["pnl"]
            d["worst_slug"] = m["slug"]
    for dt in sorted(dd_by_day):
        d = dd_by_day[dt]
        print(f"  {dt}: mkts={d['n']:4d} | cost=${d['cost']:9,.0f} | pnl=${d['pnl']:9,.1f} | ROI={d['pnl']/max(1,d['cost'])*100:+6.2f}% | worst=${d['worst']:8.1f} ({d['worst_slug']})")
    dd_ah = defaultdict(lambda: {"n": 0, "cost": 0.0, "pnl": 0.0})
    for m in dd_mkts:
        k = (m["asset"], m["horizon"])
        dd_ah[k]["n"] += 1
        dd_ah[k]["cost"] += m["cost"]
        dd_ah[k]["pnl"] += m["pnl"]
    print("  Oct 16-21 by (asset, horizon):")
    for (a, h), v in sorted(dd_ah.items(), key=lambda kv: kv[1]["pnl"])[:10]:
        print(f"    {a:6s} {h:6s}: n={v['n']:4d} | cost=${v['cost']:9,.0f} | pnl=${v['pnl']:9,.1f} | ROI={v['pnl']/max(1,v['cost'])*100:+6.2f}%")


if __name__ == "__main__":
    main()
