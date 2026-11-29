"""Deep 7-day microstructure & strategy dissection for @almach.

Combines:
- activity_trade_7d.jsonl (all fills: Maker + Taker)
- taker_trades_all.jsonl (exact Taker fills from v2/trades default takerOnly=true)
- activity_merge_30d.jsonl & activity_redeem_30d.jsonl
- maker_rebates_all.jsonl & rewards_all.jsonl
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
    """Return (asset, horizon, start_ts, duration_sec) from slug/title."""
    s = (slug or "").lower()
    t = (title or "").lower()

    # Standard crypto updown slug: {asset}-updown-{horizon}-{start_ts}
    m = re.match(r"^([a-z0-9]+)-updown-(5m|15m|1h|4h|1d)-(\d+)$", s)
    if m:
        asset = m.group(1).upper()
        horizon = m.group(2)
        start_ts = int(m.group(3))
        dur_map = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
        return asset, horizon, start_ts, dur_map[horizon]

    # Long-form up-or-down slugs: bitcoin-up-or-down-november-28-2026-4pm-et or on-november-28-2026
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
            return asset, "1h_named", None, 3600
        if "-on-" in s or " on " in t:
            return asset, "1d_named", None, 86400
        return asset, "updown_other", None, None

    return asset, "non_updown", None, None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    trades_7d = load_jsonl(DATA_DIR / "activity_trade_14d.jsonl")
    taker_all = load_jsonl(DATA_DIR / "trades_taker.jsonl")
    merges_30d = load_jsonl(DATA_DIR / "activity_merge.jsonl")
    redeems_30d = load_jsonl(DATA_DIR / "activity_redeem.jsonl")
    rebates = load_jsonl(DATA_DIR / "activity_maker_rebate.jsonl")
    rewards = load_jsonl(DATA_DIR / "activity_reward.jsonl")

    print(f"Loaded: trades_7d={len(trades_7d):,}, taker_all={len(taker_all):,}, merges_30d={len(merges_30d):,}, redeems_30d={len(redeems_30d):,}")

    ts_min = min(r["timestamp"] for r in trades_7d)
    ts_max = max(r["timestamp"] for r in trades_7d)
    print(f"7d window: {datetime.fromtimestamp(ts_min, timezone.utc)} -> {datetime.fromtimestamp(ts_max, timezone.utc)} ({(ts_max-ts_min)/86400:.2f} days)")

    # Build exact taker lookup keys: (tx_hash, token_id, round(price,6), round(size,4)) and fallback (tx_hash, token_id)
    taker_tx_tok = set()
    taker_tx_only = set()
    for r in taker_all:
        taker_tx_tok.add((r["transaction_hash"], r["token_id"]))
        taker_tx_only.add(r["transaction_hash"])

    # Classify each fill in trades_7d
    sides = Counter()
    roles = Counter()
    role_usdc = defaultdict(float)
    role_shares = defaultdict(float)

    by_cond: dict[str, dict[str, Any]] = {}
    asset_hor_stats = defaultdict(lambda: {"fills": 0, "taker": 0, "usdc": 0.0, "shares": 0.0, "conds": set()})

    for r in trades_7d:
        side = r.get("side", "UNKNOWN")
        sides[side] += 1
        is_taker = (r["transaction_hash"], r["token_id"]) in taker_tx_tok
        role = "TAKER" if is_taker else "MAKER"
        r["_role"] = role
        roles[role] += 1
        usdc = float(r.get("usdc_size") or (float(r["size"]) * float(r["price"])))
        size = float(r["size"])
        price = float(r["price"])
        role_usdc[role] += usdc
        role_shares[role] += size

        slug = r.get("slug", "")
        title = r.get("title", "")
        asset, hor, start_ts, dur = parse_market_meta(slug, title)
        r["_asset"] = asset
        r["_horizon"] = hor
        r["_start_ts"] = start_ts
        r["_dur"] = dur

        st = asset_hor_stats[(asset, hor)]
        st["fills"] += 1
        if is_taker:
            st["taker"] += 1
        st["usdc"] += usdc
        st["shares"] += size
        st["conds"].add(r["condition_id"])

        cid = r["condition_id"]
        if cid not in by_cond:
            by_cond[cid] = {
                "cid": cid,
                "slug": slug,
                "title": title,
                "asset": asset,
                "horizon": hor,
                "start_ts": start_ts,
                "dur": dur,
                "fills": [],
                "merges": [],
                "redeems": [],
            }
        by_cond[cid]["fills"].append(r)

    print("\n=== 1. SIDE & ROLE BREAKDOWN (7d full fills) ===")
    print("Sides:", dict(sides))
    tot_fills = sum(roles.values())
    tot_usdc = sum(role_usdc.values())
    for rl in ["MAKER", "TAKER"]:
        print(f"  {rl:6s}: fills={roles[rl]:6,d} ({roles[rl]/tot_fills*100:5.2f}%) | usdc=${role_usdc[rl]:11,.2f} ({role_usdc[rl]/tot_usdc*100:5.2f}%) | avg_fill=${role_usdc[rl]/max(1,roles[rl]):6.2f} | shares={role_shares[rl]:11,.1f}")

    print("\n=== 2. ASSET x HORIZON UNIVERSE (7d) ===")
    print(f"{'Asset':7s} {'Horizon':12s} {'Markets':>7s} {'Fills':>7s} {'Taker%':>7s} {'USDC_Vol':>12s} {'Vol%':>6s} {'Avg$/Mkt':>9s}")
    for (a, h), st in sorted(asset_hor_stats.items(), key=lambda kv: kv[1]["usdc"], reverse=True):
        mkts = len(st["conds"])
        print(f"{a:7s} {h:12s} {mkts:7,d} {st['fills']:7,d} {st['taker']/st['fills']*100:6.2f}% ${st['usdc']:11,.2f} {st['usdc']/tot_usdc*100:5.2f}% ${st['usdc']/mkts:8.2f}")

    # Attach merges and redeems to by_cond
    for m in merges_30d:
        cid = m.get("condition_id")
        if cid in by_cond:
            by_cond[cid]["merges"].append(m)
    for rd in redeems_30d:
        cid = rd.get("condition_id")
        if cid in by_cond:
            by_cond[cid]["redeems"].append(rd)

    # Infer market settlement outcome & exact PnL for completed windows inside 7d!
    # A market is cleanly settled inside 7d if:
    # 1) It has start_ts and dur, and start_ts >= ts_min + 600 and start_ts + dur <= ts_max - 600
    # 2) We can determine winner from REDEEM payout (usdc_size vs shares held on Up vs Down) or from exact cashflow!
    # WAIT: Cashflow accounting is EXACT without even needing winner if all shares were either MERGED or REDEEMED!
    # Cashflow:
    #   cash_out = sum(BUY usdc_size) - sum(SELL usdc_size)
    #   cash_in  = sum(MERGE usdc_size) + sum(REDEEM usdc_size)
    #   Wait: What if he lost 100% on a single-sided bet? Then REDEEM has usdc_size = 0 (or no REDEEM event at all)!
    # Let's check whether losing positions generate a REDEEM event with usdc_size=0 or no REDEEM event!
    redeem_zero = sum(1 for r in redeems_30d if float(r.get("usdc_size", 0)) == 0)
    redeem_pos = sum(1 for r in redeems_30d if float(r.get("usdc_size", 0)) > 0)
    print(f"\n=== 3. REDEEM & MERGE MECHANICS (30d) ===")
    print(f"Redeems: total={len(redeems_30d):,}, usdc==0: {redeem_zero:,}, usdc>0: {redeem_pos:,}")
    print(f"Merges : total={len(merges_30d):,}, total_usdc=${sum(float(m['usdc_size']) for m in merges_30d):,.2f}, avg_merge=${np.mean([float(m['usdc_size']) for m in merges_30d]):.2f}")

    # Check merge timing relative to market window for standard markets
    merge_elapsed_pct = defaultdict(list)
    merge_secs_left = defaultdict(list)
    for m in merges_30d:
        a, h, st, dur = parse_market_meta(m.get("slug", ""), m.get("title", ""))
        if st and dur:
            ts = m["timestamp"]
            merge_elapsed_pct[h].append((ts - st) / dur)
            merge_secs_left[h].append((st + dur) - ts)
    print("Merge timing (secs_left = end_ts - merge_ts):")
    for h in ["5m", "15m", "1h", "4h", "1d"]:
        arr = merge_secs_left.get(h)
        if arr:
            a_np = np.array(arr)
            in_play = (a_np > 0).mean() * 100
            print(f"  {h:4s}: n={len(a_np):5,d} | in-play(>0s left)={in_play:5.1f}% | p10={np.percentile(a_np,10):7.1f}s | p50={np.percentile(a_np,50):7.1f}s | p90={np.percentile(a_np,90):7.1f}s")

    # Clean settled markets inside 7d (started >= ts_min + 300, ended <= ts_max - 1800 so redeem has happened!)
    # Let's check lag between market end and redeem timestamp first
    redeem_lags = []
    for rd in redeems_30d:
        _, h, st, dur = parse_market_meta(rd.get("slug", ""), rd.get("title", ""))
        if st and dur and h in ("5m", "15m"):
            redeem_lags.append(rd["timestamp"] - (st + dur))
    if redeem_lags:
        rl = np.array(redeem_lags)
        print(f"Redeem lag after close (5m/15m): p10={np.percentile(rl,10):.0f}s, p50={np.percentile(rl,50):.0f}s, p90={np.percentile(rl,90):.0f}s, p99={np.percentile(rl,99):.0f}s")

    # Reconstruct settled markets cleanly (start_ts >= ts_min + 300, end_ts <= ts_max - 3600)
    settled = []
    for cid, m in by_cond.items():
        if m["start_ts"] is None or m["dur"] is None:
            continue
        end_ts = m["start_ts"] + m["dur"]
        if m["start_ts"] < ts_min + 60 or end_ts > ts_max - 3600:
            continue

        up_sh = down_sh = up_cost = down_cost = 0.0
        sell_usdc = 0.0
        up_fills = down_fills = 0
        taker_fills = 0
        fills_sorted = sorted(m["fills"], key=lambda x: x["timestamp"])
        for f in fills_sorted:
            out = (f.get("outcome") or "").strip().lower()
            idx = f.get("outcome_index")
            is_up = (out == "up") or (idx == 0 and out != "down")
            sh = float(f["size"])
            uc = float(f.get("usdc_size") or sh * float(f["price"]))
            if f["side"] == "BUY":
                if is_up:
                    up_sh += sh
                    up_cost += uc
                    up_fills += 1
                else:
                    down_sh += sh
                    down_cost += uc
                    down_fills += 1
            else:
                sell_usdc += uc
                if is_up:
                    up_sh -= sh
                else:
                    down_sh -= sh
            if f["_role"] == "TAKER":
                taker_fills += 1

        merge_usdc = sum(float(x.get("usdc_size") or x.get("size") or 0) for x in m["merges"])
        redeem_usdc = sum(float(x.get("usdc_size") or 0) for x in m["redeems"])
        total_cost = up_cost + down_cost - sell_usdc
        total_payout = merge_usdc + redeem_usdc
        cash_pnl = total_payout - total_cost

        # Determine winner!
        # Remaining shares after merge:
        rem_up = up_sh - merge_usdc
        rem_dn = down_sh - merge_usdc
        winner = None
        if abs(rem_up - rem_dn) > 0.5:
            # Compare redeem_usdc against rem_up and rem_dn
            if abs(redeem_usdc - max(0.0, rem_up)) < max(1.0, 0.05 * max(rem_up, 1.0)) and abs(redeem_usdc - max(0.0, rem_dn)) > 0.5:
                winner = "Up"
            elif abs(redeem_usdc - max(0.0, rem_dn)) < max(1.0, 0.05 * max(rem_dn, 1.0)) and abs(redeem_usdc - max(0.0, rem_up)) > 0.5:
                winner = "Down"

        m["up_sh"] = up_sh
        m["down_sh"] = down_sh
        m["up_cost"] = up_cost
        m["down_cost"] = down_cost
        m["up_avg"] = up_cost / up_sh if up_sh > 1e-9 else None
        m["down_avg"] = down_cost / down_sh if down_sh > 1e-9 else None
        m["total_cost"] = total_cost
        m["merge_usdc"] = merge_usdc
        m["redeem_usdc"] = redeem_usdc
        m["cash_pnl"] = cash_pnl
        m["dual"] = (up_sh > 0.01 and down_sh > 0.01)
        m["winner"] = winner
        m["taker_fills"] = taker_fills
        m["fills_sorted"] = fills_sorted
        settled.append(m)

    print(f"\n=== 4. SETTLED MARKET RECONSTRUCTION (7d clean windows: n={len(settled):,}) ===")
    tot_cost = sum(m["total_cost"] for m in settled)
    tot_pnl = sum(m["cash_pnl"] for m in settled)
    win_mkts = sum(1 for m in settled if m["cash_pnl"] > 0)
    loss_mkts = sum(1 for m in settled if m["cash_pnl"] < 0)
    print(f"Total Cost=${tot_cost:,.2f} | Total Cash PnL=${tot_pnl:,.2f} | ROI={tot_pnl/tot_cost*100:.2f}% | Win Mkts={win_mkts:,}/{len(settled):,} ({win_mkts/len(settled)*100:.1f}%)")
    print(f"Winner uniquely inferred for {sum(1 for m in settled if m['winner'])}/{len(settled)} markets")

    # Breakdown by Asset x Horizon (Settled PnL!)
    print("\n--- Settled PnL by Asset x Horizon (7d) ---")
    by_ah = defaultdict(list)
    for m in settled:
        by_ah[(m["asset"], m["horizon"])].append(m)
    print(f"{'Asset':6s} {'Hor':5s} {'Mkts':>5s} {'Dual%':>6s} {'Mrg%':>6s} {'Cost$':>11s} {'PnL$':>10s} {'ROI%':>7s} {'MktWin%':>8s} {'Avg$/Mkt':>9s} {'MaxLoss$':>9s}")
    for (a, h), ms in sorted(by_ah.items(), key=lambda kv: sum(x["total_cost"] for x in kv[1]), reverse=True):
        c_sum = sum(x["total_cost"] for x in ms)
        p_sum = sum(x["cash_pnl"] for x in ms)
        dual_pct = sum(1 for x in ms if x["dual"]) / len(ms) * 100
        mrg_pct = sum(1 for x in ms if x["merge_usdc"] > 0.01) / len(ms) * 100
        mw = sum(1 for x in ms if x["cash_pnl"] > 0) / len(ms) * 100
        min_p = min(x["cash_pnl"] for x in ms)
        print(f"{a:6s} {h:5s} {len(ms):5,d} {dual_pct:5.1f}% {mrg_pct:5.1f}% ${c_sum:10,.0f} ${p_sum:9,.1f} {p_sum/c_sum*100:6.2f}% {mw:7.1f}% ${c_sum/len(ms):8.1f} ${min_p:8.1f}")

    # Single-sided vs Dual-sided breakdown!
    print("\n--- Single-Sided vs Dual-Sided Mechanics (7d settled) ---")
    cats = defaultdict(list)
    for m in settled:
        if not m["dual"]:
            cats["Single-Sided"].append(m)
        else:
            pc = m["up_avg"] + m["down_avg"]
            if pc < 0.98:
                cats["Dual (pair_cost < 0.98, Arb/Lock)"].append(m)
            elif pc < 1.00:
                cats["Dual (0.98 <= pair_cost < 1.00)"].append(m)
            elif pc < 1.05:
                cats["Dual (1.00 <= pair_cost < 1.05)"].append(m)
            else:
                cats["Dual (pair_cost >= 1.05, Flip/Loss-Hedge)"].append(m)
    for name in ["Single-Sided", "Dual (pair_cost < 0.98, Arb/Lock)", "Dual (0.98 <= pair_cost < 1.00)", "Dual (1.00 <= pair_cost < 1.05)", "Dual (pair_cost >= 1.05, Flip/Loss-Hedge)"]:
        ms = cats[name]
        if not ms: continue
        c_sum = sum(x["total_cost"] for x in ms)
        p_sum = sum(x["cash_pnl"] for x in ms)
        mw = sum(1 for x in ms if x["cash_pnl"] > 0) / len(ms) * 100
        hr = np.mean([min(x["up_sh"], x["down_sh"]) / max(x["up_sh"], x["down_sh"]) for x in ms]) if "Dual" in name else 0.0
        print(f"  {name:44s}: n={len(ms):4,d} ({len(ms)/len(settled)*100:4.1f}%) | cost=${c_sum:10,.0f} | pnl=${p_sum:9,.1f} | ROI={p_sum/c_sum*100:6.2f}% | win={mw:5.1f}% | avg_hedge_ratio={hr:.2f}")

    # For Dual-sided markets: WHICH SIDE DOES HE BUY FIRST? Strong (p>0.5) or Cheap (p<0.5)?
    print("\n--- Dual-Sided Entry Sequencing (First Fill vs Second Side First Fill) ---")
    seq_stats = defaultdict(lambda: {"n": 0, "cost": 0.0, "pnl": 0.0, "pc": []})
    for m in settled:
        if not m["dual"]:
            continue
        fs = m["fills_sorted"]
        first = fs[0]
        first_side = first.get("outcome")
        first_px = float(first["price"])
        # Find first fill on opposite side
        opp = next((x for x in fs if x.get("outcome") != first_side), None)
        if not opp:
            continue
        opp_px = float(opp["price"])
        dt_opp = opp["timestamp"] - first["timestamp"]
        if first_px >= 0.60 and opp_px <= 0.35:
            tag = "1st Strong(>=0.60) -> 2nd Cheap(<=0.35) [Winner-Lock]"
        elif first_px >= 0.60 and opp_px >= 0.55:
            tag = "1st Strong(>=0.60) -> 2nd Strong(>=0.55) [Reversal-Flip]"
        elif first_px <= 0.40 and opp_px >= 0.60:
            tag = "1st Cheap(<=0.40) -> 2nd Strong(>=0.60) [Cheap-to-Fav]"
        elif first_px <= 0.40 and opp_px <= 0.40:
            tag = "1st Cheap(<=0.40) -> 2nd Cheap(<=0.40) [Straddle/Arb]"
        else:
            tag = "Mid-range (0.40-0.60) / Other"
        s = seq_stats[tag]
        s["n"] += 1
        s["cost"] += m["total_cost"]
        s["pnl"] += m["cash_pnl"]
        s["pc"].append(m["up_avg"] + m["down_avg"])
    for tag, s in sorted(seq_stats.items(), key=lambda kv: kv[1]["n"], reverse=True):
        print(f"  {tag:55s}: n={s['n']:4d} | cost=${s['cost']:9,.0f} | pnl=${s['pnl']:8,.1f} | ROI={s['pnl']/s['cost']*100:6.2f}% | avg_pc={np.mean(s['pc']):.3f}")

    # 5. FILL-LEVEL PRICE-BAND CALIBRATION (Maker vs Taker) on markets with uniquely known winner!
    print("\n=== 5. FILL-LEVEL PRICE-BAND EDGE & FLB CALIBRATION (7d, known winner) ===")
    bins = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 0.50),
            (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 1.01)]
    for role_filter in ["ALL", "MAKER", "TAKER"]:
        print(f"\n--- Price Calibration [{role_filter}] ---")
        print(f"{'PriceBin':11s} {'Fills':>6s} {'Shares':>10s} {'USDC':>10s} {'AvgPx':>7s} {'WinRate':>8s} {'Edge(pp)':>9s} {'GrossPnL':>10s} {'ROI%':>7s}")
        for lo, hi in bins:
            fills_n = 0
            sh_sum = 0.0
            usdc_sum = 0.0
            win_sh = 0.0
            for m in settled:
                w = m["winner"]
                if not w:
                    continue
                for f in m["fills_sorted"]:
                    if f["side"] != "BUY":
                        continue
                    if role_filter != "ALL" and f["_role"] != role_filter:
                        continue
                    px = float(f["price"])
                    if lo <= px < hi:
                        sh = float(f["size"])
                        uc = float(f.get("usdc_size") or sh * px)
                        fills_n += 1
                        sh_sum += sh
                        usdc_sum += uc
                        out = (f.get("outcome") or "").strip().lower()
                        is_win = (out == w.lower())
                        if is_win:
                            win_sh += sh
            if fills_n == 0:
                continue
            avg_px = usdc_sum / sh_sum
            wr = win_sh / sh_sum
            edge_pp = (wr - avg_px) * 100
            gpnl = win_sh - usdc_sum
            roi = gpnl / usdc_sum * 100
            print(f"[{lo:.2f},{hi:.2f}) {fills_n:6,d} {sh_sum:10,.1f} ${usdc_sum:9,.0f} {avg_px:7.4f} {wr*100:7.2f}% {edge_pp:+8.2f} ${gpnl:9,.1f} {roi:+6.2f}%")

    # 6. TIMING ANATOMY (5m and 15m elapsed seconds!)
    print("\n=== 6. TIMING ANATOMY BY ELAPSED SECONDS (5m & 15m, known winner) ===")
    for hor, t_bins in [
        ("5m", [(-9999, 0), (0, 15), (15, 30), (30, 60), (60, 120), (120, 180), (180, 240), (240, 270), (270, 300), (300, 9999)]),
        ("15m", [(-9999, 0), (0, 30), (30, 60), (60, 180), (180, 360), (360, 540), (540, 720), (720, 840), (840, 900), (900, 9999)]),
    ]:
        print(f"\n--- Horizon {hor} Elapsed Time ---")
        print(f"{'Elapsed(s)':13s} {'Fills':>6s} {'Taker%':>7s} {'USDC':>10s} {'AvgPx':>7s} {'WinRate':>8s} {'Edge(pp)':>9s} {'GrossPnL':>10s} {'ROI%':>7s}")
        for lo, hi in t_bins:
            fills_n = taker_n = 0
            sh_sum = usdc_sum = win_sh = 0.0
            for m in settled:
                if m["horizon"] != hor or not m["winner"]:
                    continue
                st = m["start_ts"]
                w = m["winner"].lower()
                for f in m["fills_sorted"]:
                    if f["side"] != "BUY":
                        continue
                    el = f["timestamp"] - st
                    if lo <= el < hi:
                        sh = float(f["size"])
                        uc = float(f.get("usdc_size") or sh * float(f["price"]))
                        fills_n += 1
                        if f["_role"] == "TAKER":
                            taker_n += 1
                        sh_sum += sh
                        usdc_sum += uc
                        if (f.get("outcome") or "").strip().lower() == w:
                            win_sh += sh
            if fills_n == 0:
                continue
            avg_px = usdc_sum / sh_sum
            wr = win_sh / sh_sum
            gpnl = win_sh - usdc_sum
            lbl = f"[{lo},{hi})" if lo > -999 and hi < 999 else ("<0 (pre)" if lo < 0 else f">={lo}")
            print(f"{lbl:13s} {fills_n:6,d} {taker_n/fills_n*100:6.2f}% ${usdc_sum:9,.0f} {avg_px:7.4f} {wr*100:7.2f}% {(wr-avg_px)*100:+8.2f} ${gpnl:9,.1f} {gpnl/usdc_sum*100:+6.2f}%")

    # 7. SAME-SIDE SCALE-IN BEHAVIOR (averaging down vs averaging up!)
    print("\n=== 7. SAME-SIDE MULTIPLE FILLS: AVERAGING DOWN (KNIFE) VS AVERAGING UP (PYRAMID) ===")
    scale_stats = defaultdict(lambda: {"n": 0, "sh": 0.0, "usdc": 0.0, "win_sh": 0.0})
    for m in settled:
        if not m["winner"]:
            continue
        w = m["winner"].lower()
        first_px_side: dict[str, float] = {}
        for f in m["fills_sorted"]:
            if f["side"] != "BUY":
                continue
            out = (f.get("outcome") or "").strip().lower()
            px = float(f["price"])
            sh = float(f["size"])
            uc = float(f.get("usdc_size") or sh * px)
            is_win = (out == w)
            if out not in first_px_side:
                first_px_side[out] = px
                cat = "1st_fill_on_side"
            else:
                diff = px - first_px_side[out]
                if diff <= -0.02:
                    cat = "Add_LOWER (<= -2c, Avg Down / Knife)"
                elif diff >= 0.02:
                    cat = "Add_HIGHER (>= +2c, Avg Up / Pyramid)"
                else:
                    cat = "Add_FLAT (-2c to +2c)"
            s = scale_stats[cat]
            s["n"] += 1
            s["sh"] += sh
            s["usdc"] += uc
            if is_win:
                s["win_sh"] += sh
    for cat in ["1st_fill_on_side", "Add_FLAT (-2c to +2c)", "Add_LOWER (<= -2c, Avg Down / Knife)", "Add_HIGHER (>= +2c, Avg Up / Pyramid)"]:
        s = scale_stats[cat]
        if s["n"] == 0: continue
        avg_px = s["usdc"] / s["sh"]
        wr = s["win_sh"] / s["sh"]
        gpnl = s["win_sh"] - s["usdc"]
        print(f"  {cat:40s}: fills={s['n']:5,d} | usdc=${s['usdc']:9,.0f} | avg_px={avg_px:.3f} | wr={wr*100:5.2f}% | edge={(wr-avg_px)*100:+6.2f}pp | gpnl=${gpnl:9,.1f} | ROI={gpnl/s['usdc']*100:+6.2f}%")

    # 8. ORDER SIZE & MARKET EXPOSURE CAP DISTRIBUTION
    print("\n=== 8. FILL SIZE & PER-MARKET EXPOSURE DISTRIBUTION (7d) ===")
    fill_usd = np.array([float(r.get("usdc_size") or float(r["size"])*float(r["price"])) for r in trades_7d])
    fill_sh = np.array([float(r["size"]) for r in trades_7d])
    mkt_usd = np.array([m["total_cost"] for m in settled])
    mkt_fills = np.array([len(m["fills"]) for m in settled])
    for name, arr in [("Fill USDC", fill_usd), ("Fill Shares", fill_sh), ("Market Cost USDC", mkt_usd), ("Fills per Market", mkt_fills)]:
        print(f"  {name:18s}: mean={arr.mean():8.2f} | p10={np.percentile(arr,10):6.1f} | p50={np.percentile(arr,50):6.1f} | p90={np.percentile(arr,90):7.1f} | p95={np.percentile(arr,95):7.1f} | p99={np.percentile(arr,99):8.1f} | max={arr.max():9.1f}")

    # 9. MAKER REBATES & REWARDS HISTORY
    print("\n=== 9. MAKER REBATES & REWARDS HISTORY ===")
    reb_vals = [float(r["usdc_size"]) for r in rebates]
    rew_vals = [float(r["usdc_size"]) for r in rewards]
    print(f"Maker rebates: n={len(reb_vals)} payouts, sum=${sum(reb_vals):,.2f}, mean=${np.mean(reb_vals):.2f}, max=${max(reb_vals):.2f}")
    if rebates:
        r_sorted = sorted(rebates, key=lambda x: x["timestamp"])
        print(f"  First rebate: {datetime.fromtimestamp(r_sorted[0]['timestamp'], timezone.utc).strftime('%Y-%m-%d')} ${float(r_sorted[0]['usdc_size']):.2f}")
        print(f"  Last  rebate: {datetime.fromtimestamp(r_sorted[-1]['timestamp'], timezone.utc).strftime('%Y-%m-%d')} ${float(r_sorted[-1]['usdc_size']):.2f}")
        # Recent 14 days rebates
        rec14 = [float(x["usdc_size"]) for x in r_sorted[-14:]]
        print(f"  Last 14 daily rebates avg=${np.mean(rec14):.2f} (vs overall ${np.mean(reb_vals):.2f})")
    print(f"Rewards: n={len(rew_vals)} payouts, sum=${sum(rew_vals):,.2f}")
    if rewards:
        rw_sorted = sorted(rewards, key=lambda x: x["timestamp"])
        print(f"  First reward: {datetime.fromtimestamp(rw_sorted[0]['timestamp'], timezone.utc).strftime('%Y-%m-%d')} ${float(rw_sorted[0]['usdc_size']):.2f}")
        print(f"  Last  reward: {datetime.fromtimestamp(rw_sorted[-1]['timestamp'], timezone.utc).strftime('%Y-%m-%d')} ${float(rw_sorted[-1]['usdc_size']):.2f}")


if __name__ == "__main__":
    main()
