"""Forensic case studies, capital-at-risk simulation, maker/taker matrix, and spot-price alignment."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def parse_market_meta(slug: str, title: str = "") -> tuple[str, str, int | None, int | None]:
    s = (slug or "").lower()
    m = re.match(r"^([a-z0-9]+)-updown-(5m|15m|1h|4h|1d)-(\d+)$", s)
    if m:
        asset, hor = m.group(1).upper(), m.group(2)
        dur = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}[hor]
        return asset, hor, int(m.group(3)), dur
    return "OTHER", "other", None, None


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> None:
    trades_7d = load_jsonl(DATA_DIR / "activity_trade_14d.jsonl")
    taker_all = load_jsonl(DATA_DIR / "trades_taker.jsonl")
    merges_30d = load_jsonl(DATA_DIR / "activity_merge.jsonl")
    redeems_30d = load_jsonl(DATA_DIR / "activity_redeem.jsonl")

    taker_keys = {(r["transaction_hash"], r["token_id"]) for r in taker_all}
    ts_min = min(r["timestamp"] for r in trades_7d)
    ts_max = max(r["timestamp"] for r in trades_7d)

    # Group by condition_id
    by_cond: dict[str, dict[str, Any]] = {}
    for r in trades_7d:
        r["_role"] = "TAKER" if (r["transaction_hash"], r["token_id"]) in taker_keys else "MAKER"
        cid = r["condition_id"]
        if cid not in by_cond:
            a, h, st, dur = parse_market_meta(r.get("slug", ""), r.get("title", ""))
            by_cond[cid] = {
                "cid": cid, "slug": r.get("slug", ""), "title": r.get("title", ""),
                "asset": a, "horizon": h, "start_ts": st, "dur": dur,
                "fills": [], "merges": [], "redeems": [],
            }
        by_cond[cid]["fills"].append(r)

    for m in merges_30d:
        if m.get("condition_id") in by_cond:
            by_cond[m["condition_id"]]["merges"].append(m)
    for rd in redeems_30d:
        if rd.get("condition_id") in by_cond:
            by_cond[rd["condition_id"]]["redeems"].append(rd)

    # Compute exact settled stats & winner
    settled = []
    for m in by_cond.values():
        if not m["start_ts"] or not m["dur"]:
            continue
        end_ts = m["start_ts"] + m["dur"]
        if m["start_ts"] < ts_min + 60 or end_ts > ts_max - 3600:
            continue
        fs = sorted(m["fills"], key=lambda x: x["timestamp"])
        up_sh = dn_sh = up_c = dn_c = 0.0
        for f in fs:
            sh = float(f["size"])
            uc = float(f.get("usdc_size") or sh * float(f["price"]))
            if (f.get("outcome") or "").lower() == "up":
                up_sh += sh; up_c += uc
            else:
                dn_sh += sh; dn_c += uc
        mrg = sum(float(x.get("usdc_size") or x.get("size") or 0) for x in m["merges"])
        rdm = sum(float(x.get("usdc_size") or 0) for x in m["redeems"])
        rem_up = up_sh - mrg
        rem_dn = dn_sh - mrg
        winner = None
        if abs(rem_up - rem_dn) > 0.5:
            if abs(rdm - max(0.0, rem_up)) < max(1.0, 0.05 * max(rem_up, 1.0)) and abs(rdm - max(0.0, rem_dn)) > 0.5:
                winner = "Up"
            elif abs(rdm - max(0.0, rem_dn)) < max(1.0, 0.05 * max(rem_dn, 1.0)) and abs(rdm - max(0.0, rem_up)) > 0.5:
                winner = "Down"
        m.update({
            "fills_sorted": fs, "up_sh": up_sh, "dn_sh": dn_sh, "up_c": up_c, "dn_c": dn_c,
            "cost": up_c + dn_c, "mrg": mrg, "rdm": rdm, "pnl": mrg + rdm - (up_c + dn_c),
            "winner": winner, "end_ts": end_ts,
        })
        settled.append(m)

    # 1. WHY WAS [0.70, 0.80) MAKER NEGATIVE? Price x Elapsed-Time Matrix for BTC 5m MAKER!
    print("=== 1. BTC 5m MAKER: PRICE BAND x ELAPSED TIME EDGE MATRIX (pp / $PnL) ===")
    pbins = [(0.00, 0.05), (0.05, 0.20), (0.20, 0.40), (0.40, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 1.01)]
    tbins = [(0, 30), (30, 120), (120, 210), (210, 270), (270, 305)]
    header = f"{'PriceBin':12s} | " + " | ".join(f"{f'[{a},{b}s)':^20s}" for a, b in tbins)
    print(header)
    print("-" * len(header))
    for plo, phi in pbins:
        row_cells = []
        for tlo, thi in tbins:
            sh_s = uc_s = w_s = 0.0
            for m in settled:
                if m["asset"] != "BTC" or m["horizon"] != "5m" or not m["winner"]:
                    continue
                w = m["winner"].lower()
                for f in m["fills_sorted"]:
                    if f["_role"] != "MAKER":
                        continue
                    px = float(f["price"])
                    el = f["timestamp"] - m["start_ts"]
                    if plo <= px < phi and tlo <= el < thi:
                        sh = float(f["size"])
                        uc = float(f.get("usdc_size") or sh * px)
                        sh_s += sh; uc_s += uc
                        if (f.get("outcome") or "").lower() == w:
                            w_s += sh
            if uc_s < 100:
                row_cells.append(f"{'--':^20s}")
            else:
                edge = (w_s / sh_s - uc_s / sh_s) * 100
                gp = w_s - uc_s
                row_cells.append(f"{edge:+5.1f}pp (${gp:+7.0f})")
        print(f"[{plo:.2f},{phi:.2f}) | " + " | ".join(row_cells))

    # 2. CONCURRENT CAPITAL DEPLOYMENT & PEAK WORKING CAPITAL SIMULATION (7d)
    print("\n=== 2. CONCURRENT CAPITAL DEPLOYMENT & RETURN ON WORKING CAPITAL (7d) ===")
    # Events: (+cost at buy fill), (-cost_released at merge, -remaining_cost at redeem/close+90s)
    events: list[tuple[int, float]] = []
    for m in settled:
        # Track cost deployed and released
        tot_sh = m["up_sh"] + m["dn_sh"]
        avg_pair_cost = (m["up_c"] / m["up_sh"] if m["up_sh"] > 0 else 0) + (m["dn_c"] / m["dn_sh"] if m["dn_sh"] > 0 else 0)
        for f in m["fills_sorted"]:
            uc = float(f.get("usdc_size") or float(f["size"]) * float(f["price"]))
            events.append((f["timestamp"], +uc))
        released = 0.0
        for mg in m["merges"]:
            mg_sh = float(mg.get("usdc_size") or mg.get("size") or 0)
            rel = min(m["cost"] - released, mg_sh * min(1.0, avg_pair_cost))
            events.append((mg["timestamp"], -rel))
            released += rel
        # Release remaining capital at earliest redeem or end_ts + 90
        rel_ts = min((rd["timestamp"] for rd in m["redeems"]), default=m["end_ts"] + 90)
        events.append((rel_ts, -(m["cost"] - released)))

    events.sort(key=lambda x: x[0])
    cur_cap = 0.0
    caps = []
    # Sample every 60s
    idx = 0
    for t in range(ts_min + 3600, ts_max - 3600, 60):
        while idx < len(events) and events[idx][0] <= t:
            cur_cap += events[idx][1]
            idx += 1
        caps.append(max(0.0, cur_cap))
    caps_np = np.array(caps)
    print(f"Active Working Capital (sampled 1-min over 7d):")
    print(f"  mean=${caps_np.mean():,.1f} | p50=${np.percentile(caps_np,50):,.1f} | p90=${np.percentile(caps_np,90):,.1f} | p95=${np.percentile(caps_np,95):,.1f} | p99=${np.percentile(caps_np,99):,.1f} | MAX=${caps_np.max():,.1f}")
    # Also simulate WITHOUT in-play merge (all capital locked until end_ts + 90s)
    events_nomrg = []
    for m in settled:
        for f in m["fills_sorted"]:
            uc = float(f.get("usdc_size") or float(f["size"]) * float(f["price"]))
            events_nomrg.append((f["timestamp"], +uc))
        events_nomrg.append((m["end_ts"] + 90, -m["cost"]))
    events_nomrg.sort(key=lambda x: x[0])
    cur_cap = 0.0; idx = 0; caps_nm = []
    for t in range(ts_min + 3600, ts_max - 3600, 60):
        while idx < len(events_nomrg) and events_nomrg[idx][0] <= t:
            cur_cap += events_nomrg[idx][1]
            idx += 1
        caps_nm.append(max(0.0, cur_cap))
    caps_nm_np = np.array(caps_nm)
    print(f"Without In-Play MERGE (locked until settlement):")
    print(f"  mean=${caps_nm_np.mean():,.1f} | p95=${np.percentile(caps_nm_np,95):,.1f} | MAX=${caps_nm_np.max():,.1f}")
    print(f"Capital Efficiency Gain from MERGE: mean saved {(1 - caps_np.mean()/caps_nm_np.mean())*100:.1f}%, peak saved {(1 - caps_np.max()/caps_nm_np.max())*100:.1f}%")

    # 3. FILL INTER-ARRIVAL TIME & QUOTING BOT FINGERPRINT
    print("\n=== 3. QUOTING BOT MICRO-FINGERPRINT (BTC 5m) ===")
    same_sec_fills = 0
    tot_pairs = 0
    price_decimals = Counter()
    share_round = Counter()
    usdc_round = Counter()
    gaps = []
    for m in settled:
        if m["asset"] != "BTC" or m["horizon"] != "5m":
            continue
        fs = m["fills_sorted"]
        for i, f in enumerate(fs):
            px = float(f["price"])
            sh = float(f["size"])
            uc = float(f.get("usdc_size") or sh * px)
            price_decimals[round(px * 100) % 10] += 1
            if abs(sh - round(sh)) < 0.01:
                share_round[int(round(sh))] += 1
            if abs(uc - round(uc)) < 0.05:
                usdc_round[int(round(uc))] += 1
            if i > 0:
                g = f["timestamp"] - fs[i-1]["timestamp"]
                gaps.append(g)
                tot_pairs += 1
                if g == 0:
                    same_sec_fills += 1
    gaps_np = np.array(gaps)
    print(f"Intra-market inter-fill gaps (BTC 5m): n={tot_pairs:,} | same-sec={same_sec_fills/tot_pairs*100:.1f}% | p25={np.percentile(gaps_np,25):.0f}s | p50={np.percentile(gaps_np,50):.0f}s | p75={np.percentile(gaps_np,75):.0f}s | p90={np.percentile(gaps_np,90):.0f}s")
    print("Top 15 exact integer share sizes:", share_round.most_common(15))
    print("Top 15 exact integer USDC sizes :", usdc_round.most_common(15))

    # 4. CHECK CORRELATED MULTI-HORIZON EXPOSURE (BTC 5m + 15m + 1h + 4h simultaneously!)
    print("\n=== 4. CORRELATED MULTI-HORIZON SIMULTANEOUS LOSS CHECK (15-min buckets) ===")
    pnl_15m = defaultdict(float)
    cnt_15m = defaultdict(int)
    for m in settled:
        b = (m["end_ts"] // 900) * 900
        pnl_15m[b] += m["pnl"]
        cnt_15m[b] += 1
    worst_15m = sorted(pnl_15m.items(), key=lambda kv: kv[1])[:10]
    best_15m = sorted(pnl_15m.items(), key=lambda kv: kv[1], reverse=True)[:5]
    print("Worst 10 15-min settlement buckets (correlated cross-horizon blowups!):")
    for b, p in worst_15m:
        dt_s = datetime.fromtimestamp(b, timezone.utc).strftime("%Y-%m-%d %H:%M")
        # List contributing markets
        contrib = [m for m in settled if (m["end_ts"] // 900) * 900 == b]
        c_str = ", ".join(f"{m['asset']}-{m['horizon']}(${m['pnl']:+.0f})" for m in sorted(contrib, key=lambda x: x["pnl"])[:4])
        print(f"  {dt_s} UTC: total=${p:+8.1f} ({cnt_15m[b]} mkts) | {c_str}")
    print("Best 5 15-min settlement buckets:")
    for b, p in best_15m:
        dt_s = datetime.fromtimestamp(b, timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"  {dt_s} UTC: total=${p:+8.1f} ({cnt_15m[b]} mkts)")

    # 5. FORENSIC TICK-BY-TICK CASE STUDIES
    def print_case(label: str, m: dict[str, Any]) -> None:
        print(f"\n>>> CASE [{label}]: {m['slug']} | winner={m['winner']} | cost=${m['cost']:.1f} | mrg=${m['mrg']:.1f} | rdm=${m['rdm']:.1f} | PnL=${m['pnl']:+.1f}")
        print(f"    Up: {m['up_sh']:.1f}sh @ {m['up_c']/m['up_sh'] if m['up_sh'] else 0:.3f} (${m['up_c']:.1f}) | Dn: {m['dn_sh']:.1f}sh @ {m['dn_c']/m['dn_sh'] if m['dn_sh'] else 0:.3f} (${m['dn_c']:.1f})")
        # Combine fills and merges chronologically
        timeline = []
        for f in m["fills_sorted"]:
            timeline.append((f["timestamp"], "FILL", f))
        for mg in m["merges"]:
            timeline.append((mg["timestamp"], "MERGE", mg))
        timeline.sort(key=lambda x: x[0])
        c_up = c_dn = 0.0
        for idx, (ts, kind, obj) in enumerate(timeline):
            el = ts - m["start_ts"]
            if kind == "FILL":
                out = obj.get("outcome", "")
                sh = float(obj["size"])
                px = float(obj["price"])
                uc = float(obj.get("usdc_size") or sh * px)
                if out.lower() == "up": c_up += sh
                else: c_dn += sh
                if len(timeline) <= 30 or idx < 15 or idx >= len(timeline) - 10 or obj["_role"] == "TAKER" or uc >= 150:
                    print(f"    t={el:+5d}s | {obj['_role']:5s} BUY {out:4s} {sh:6.1f}sh @ {px:.3f} (${uc:6.1f}) | inv Up={c_up:6.1f} Dn={c_dn:6.1f}")
            else:
                msh = float(obj.get("usdc_size") or obj.get("size") or 0)
                c_up -= msh; c_dn -= msh
                print(f"    t={el:+5d}s | *** MERGE {msh:6.1f} pairs -> +${msh:.1f} USDC | inv Up={c_up:6.1f} Dn={c_dn:6.1f}")

    # Pick 4 iconic cases from 7d settled
    worst_5m = min([m for m in settled if m["asset"] == "BTC" and m["horizon"] == "5m"], key=lambda x: x["pnl"])
    worst_1h = min([m for m in settled if m["asset"] == "BTC" and m["horizon"] == "1h"], key=lambda x: x["pnl"])
    best_arb = max([m for m in settled if m["asset"] == "BTC" and m["horizon"] == "5m" and m["mrg"] > 100], key=lambda x: x["pnl"])
    best_taker = max([m for m in settled if m["asset"] == "BTC" and m["horizon"] == "5m" and any(f["_role"] == "TAKER" for f in m["fills_sorted"])], key=lambda x: x["pnl"])
    btc_1d_best = max([m for m in settled if m["asset"] == "BTC" and m["horizon"] == "1d"], key=lambda x: x["pnl"])

    print_case("WORST BTC 5m BLOWUP", worst_5m)
    print_case("WORST BTC 1h BLOWUP", worst_1h)
    print_case("BEST BTC 5m DUAL-SIDED MERGE", best_arb)
    print_case("BEST BTC 5m TAKER SNIPE", best_taker)
    print_case("BTC 1d MULTI-MERGE MARKET", btc_1d_best)

    # 6. CROSS-CHECK TAKER FILLS AGAINST LOCAL BTC 1m SPOT PARQUET (OR BINANCE SPOT API)!
    print("\n=== 5. SPOT PRICE ALIGNMENT FOR BTC 5m TAKER SNIPES (vs local btc_1m.parquet) ===")
    try:
        import pyarrow.parquet as pq
        tbl = pq.read_table("data/btc_1m.parquet")
        df = tbl.to_pandas()
        print("btc_1m.parquet cols:", list(df.columns), "rows:", len(df))
        # Identify timestamp column
        ts_col = next((c for c in df.columns if "time" in c.lower() or "ts" in c.lower()), df.columns[0])
        print("btc_1m range:", df[ts_col].iloc[0], "->", df[ts_col].iloc[-1])
    except Exception as e:
        print("Could not load btc_1m.parquet:", e)

    # Fetch live Binance 1-second klines for 20 recent BTC 5m TAKER fills to test latency-sniping hypothesis!
    btc_5m_takers = []
    for m in settled:
        if m["asset"] == "BTC" and m["horizon"] == "5m" and m["winner"]:
            for f in m["fills_sorted"]:
                if f["_role"] == "TAKER" and float(f.get("usdc_size") or 0) >= 50:
                    btc_5m_takers.append((m, f))
    btc_5m_takers.sort(key=lambda x: x[1]["timestamp"], reverse=True)
    sample_takers = btc_5m_takers[:20]
    print(f"\nTesting Binance 1s spot momentum around {len(sample_takers)} recent BTC 5m TAKER fills (>=$50):")
    aligned_hits = 0
    checked = 0
    ret_5s_signed = []
    ret_open_signed = []
    with httpx.Client(timeout=15.0) as client:
        for m, f in sample_takers:
            t_fill = f["timestamp"]
            t_open = m["start_ts"]
            out = f.get("outcome", "")
            sgn = 1.0 if out.lower() == "up" else -1.0
            try:
                # Query Binance 1s klines from t_fill - 10 to t_fill + 5 AND 1m kline at t_open
                r1 = client.get("https://api.binance.com/api/v3/klines", params={
                    "symbol": "BTCUSDT", "interval": "1s",
                    "startTime": (t_fill - 10) * 1000, "endTime": (t_fill + 5) * 1000, "limit": 20
                })
                r0 = client.get("https://api.binance.com/api/v3/klines", params={
                    "symbol": "BTCUSDT", "interval": "1m",
                    "startTime": t_open * 1000, "limit": 1
                })
                if r1.status_code != 200 or r0.status_code != 200:
                    continue
                k1 = {int(x[0] // 1000): float(x[4]) for x in r1.json()}
                k0 = r0.json()
                if not k0 or t_fill not in k1:
                    continue
                p_open = float(k0[0][1])
                p_now = k1[t_fill]
                p_prev5 = k1.get(t_fill - 5, k1.get(t_fill - 4))
                p_after3 = k1.get(t_fill + 3)
                if not p_prev5:
                    continue
                r_open = (p_now / p_open - 1.0) * 10000 * sgn
                r_5s = (p_now / p_prev5 - 1.0) * 10000 * sgn
                r_after = ((p_after3 / p_now - 1.0) * 10000 * sgn) if p_after3 else 0.0
                checked += 1
                ret_5s_signed.append(r_5s)
                ret_open_signed.append(r_open)
                if r_5s > 0:
                    aligned_hits += 1
                is_win = (out.lower() == m["winner"].lower())
                print(f"  {m['slug']} t={t_fill-t_open:3d}s BUY {out:4s} @{float(f['price']):.2f} ${float(f['usdc_size']):5.0f} win={str(is_win)[0]} | spot_vs_open={r_open:+6.1f}bp | 5s_mom={r_5s:+5.1f}bp | +3s_after={r_after:+5.1f}bp")
            except Exception as e:
                print(f"  Binance probe error: {e}")
                break
    if checked > 0:
        print(f"  SUMMARY ({checked} BTC 5m taker snipes): 5s_mom aligned={aligned_hits}/{checked} ({aligned_hits/checked*100:.1f}%) | mean_signed_5s_mom={np.mean(ret_5s_signed):+.2f} bps | mean_signed_vs_open={np.mean(ret_open_signed):+.2f} bps")


if __name__ == "__main__":
    main()
