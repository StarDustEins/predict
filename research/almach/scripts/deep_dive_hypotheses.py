"""Deep forensic hypothesis testing across ALL 6 months:
1. Full 6-month Taker alpha decay & edge by month, price bin, asset, horizon, elapsed time (using 60,644 taker trades + exact winners from 168k closed positions!)
2. Full 6-month Maker vs Taker volume & PnL split + Rebate/Fee economics decomposition!
3. Adverse selection forensics on BTC 5m Maker [0.70,0.80) vs [0.80,0.95) using local btc_1m.parquet & fill price direction!
4. Full 6-month volatility regime sensitivity (does Almach make money in high-vol or low-vol BTC regimes? Check daily BTC realized vol from btc_1m.parquet vs daily Almach PnL across 190 days!!)
5. Exact audit of dual-sided stop-loss merge vs profit-lock merge vs spread-capture merge!
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def parse_market_meta(slug: str, title: str = "") -> tuple[str, str, int | None, int | None]:
    s = (slug or "").lower()
    m = re.match(r"^([a-z0-9]+)-updown-(5m|15m|1h|4h|1d)-(\d+)$", s)
    if m:
        asset, hor = m.group(1).upper(), m.group(2)
        dur = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}[hor]
        return asset, hor, int(m.group(3)), dur
    return "OTHER", "other", None, None


def main() -> None:
    # 1. Build exact winner map from positions_closed.jsonl: condition_id -> winning outcome ("Up"/"Down" etc.)
    winner_map: dict[str, str] = {}
    token_win: dict[str, float] = {}
    with (DATA_DIR / "positions_closed.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cp = float(r.get("current_price") or 0.0)
            cid = r["condition_id"]
            tok = r["token_id"]
            if cp >= 0.99:
                winner_map[cid] = (r.get("outcome") or "").strip().lower()
                token_win[tok] = 1.0
            elif cp <= 0.01:
                opp = (r.get("opposite_outcome") or "").strip().lower()
                if opp:
                    winner_map[cid] = opp
                token_win[tok] = 0.0
    print(f"Winner map built: {len(winner_map):,} condition_ids, {len(token_win):,} tokens")

    # 2. FULL 6-MONTH TAKER ANALYSIS (60,644 fills!)
    print("\n=== 1. FULL 6-MONTH TAKER PERFORMANCE BY MONTH (60,644 fills) ===")
    taker_mon = defaultdict(lambda: {"n": 0, "matched": 0, "sh": 0.0, "usdc": 0.0, "win_sh": 0.0})
    taker_pbin = defaultdict(lambda: {"n": 0, "sh": 0.0, "usdc": 0.0, "win_sh": 0.0})
    taker_ah = defaultdict(lambda: {"n": 0, "sh": 0.0, "usdc": 0.0, "win_sh": 0.0})
    taker_el5 = defaultdict(lambda: {"n": 0, "sh": 0.0, "usdc": 0.0, "win_sh": 0.0})

    pbins = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 0.50),
             (0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 1.01)]
    ebins5 = [(-9999, 0), (0, 15), (15, 30), (30, 60), (60, 120), (120, 180), (180, 240), (240, 270), (270, 300), (300, 9999)]

    with (DATA_DIR / "trades_taker.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("side") != "BUY":
                continue
            cid = r["condition_id"]
            mon = datetime.fromtimestamp(r["timestamp"], timezone.utc).strftime("%Y-%m")
            tm = taker_mon[mon]
            tm["n"] += 1
            w = winner_map.get(cid)
            if not w:
                continue
            tm["matched"] += 1
            px = float(r["price"])
            sh = float(r["size"])
            uc = px * sh
            is_win = ((r.get("outcome") or "").strip().lower() == w)

            tm["sh"] += sh; tm["usdc"] += uc
            if is_win: tm["win_sh"] += sh

            for lo, hi in pbins:
                if lo <= px < hi:
                    pb = taker_pbin[(lo, hi)]
                    pb["n"] += 1; pb["sh"] += sh; pb["usdc"] += uc
                    if is_win: pb["win_sh"] += sh
                    break

            a, h, st, dur = parse_market_meta(r.get("slug", ""), r.get("title", ""))
            ah = taker_ah[(a, h)]
            ah["n"] += 1; ah["sh"] += sh; ah["usdc"] += uc
            if is_win: ah["win_sh"] += sh

            if h == "5m" and st is not None:
                el = r["timestamp"] - st
                for lo, hi in ebins5:
                    if lo <= el < hi:
                        eb = taker_el5[(lo, hi)]
                        eb["n"] += 1; eb["sh"] += sh; eb["usdc"] += uc
                        if is_win: eb["win_sh"] += sh
                        break

    tot_t_usdc = tot_t_gpnl = 0.0
    print(f"{'Month':8s} {'Fills':>7s} {'USDC':>11s} {'AvgPx':>7s} {'WinRate':>8s} {'Edge(pp)':>9s} {'GrossPnL':>10s} {'GrossROI':>9s}")
    for mon in sorted(taker_mon):
        x = taker_mon[mon]
        if x["sh"] == 0: continue
        ap = x["usdc"] / x["sh"]
        wr = x["win_sh"] / x["sh"]
        gp = x["win_sh"] - x["usdc"]
        tot_t_usdc += x["usdc"]; tot_t_gpnl += gp
        print(f"{mon:8s} {x['matched']:7,d} ${x['usdc']:10,.0f} {ap:7.4f} {wr*100:7.2f}% {(wr-ap)*100:+8.2f} ${gp:9,.0f} {gp/x['usdc']*100:+8.2f}%")
    print(f"TOTAL TAKER (6m): USDC=${tot_t_usdc:,.0f} | GrossPnL=${tot_t_gpnl:,.0f} | GrossROI={tot_t_gpnl/tot_t_usdc*100:+.2f}%")

    print("\n=== 2. FULL 6-MONTH TAKER CALIBRATION BY PRICE BIN ===")
    print(f"{'PriceBin':11s} {'Fills':>7s} {'USDC':>11s} {'AvgPx':>7s} {'WinRate':>8s} {'Edge(pp)':>9s} {'GrossPnL':>10s} {'GrossROI':>9s}")
    for lo, hi in pbins:
        x = taker_pbin[(lo, hi)]
        if x["sh"] == 0: continue
        ap = x["usdc"] / x["sh"]
        wr = x["win_sh"] / x["sh"]
        gp = x["win_sh"] - x["usdc"]
        print(f"[{lo:.2f},{hi:.2f}) {x['n']:7,d} ${x['usdc']:10,.0f} {ap:7.4f} {wr*100:7.2f}% {(wr-ap)*100:+8.2f} ${gp:9,.0f} {gp/x['usdc']*100:+8.2f}%")

    print("\n=== 3. FULL 6-MONTH TAKER BY ASSET x HORIZON (TOP 15) ===")
    print(f"{'Asset':6s} {'Hor':6s} {'Fills':>7s} {'USDC':>11s} {'AvgPx':>7s} {'WinRate':>8s} {'Edge(pp)':>9s} {'GrossPnL':>10s} {'GrossROI':>9s}")
    for (a, h), x in sorted(taker_ah.items(), key=lambda kv: kv[1]["usdc"], reverse=True)[:15]:
        ap = x["usdc"] / x["sh"]
        wr = x["win_sh"] / x["sh"]
        gp = x["win_sh"] - x["usdc"]
        print(f"{a:6s} {h:6s} {x['n']:7,d} ${x['usdc']:10,.0f} {ap:7.4f} {wr*100:7.2f}% {(wr-ap)*100:+8.2f} ${gp:9,.0f} {gp/x['usdc']*100:+8.2f}%")

    print("\n=== 4. FULL 6-MONTH 5m TAKER BY ELAPSED TIME ===")
    for lo, hi in ebins5:
        x = taker_el5[(lo, hi)]
        if x["sh"] == 0: continue
        ap = x["usdc"] / x["sh"]
        wr = x["win_sh"] / x["sh"]
        gp = x["win_sh"] - x["usdc"]
        lbl = f"[{lo},{hi})" if lo > -999 and hi < 999 else ("<0" if lo < 0 else f">={lo}")
        print(f"  {lbl:10s}: fills={x['n']:6,d} | usdc=${x['usdc']:9,.0f} | avg_px={ap:.3f} | wr={wr*100:5.2f}% | edge={(wr-ap)*100:+6.2f}pp | gpnl=${gp:9,.0f} | ROI={gp/x['usdc']*100:+6.2f}%")

    # 3. DAILY BTC VOLATILITY & TREND REGIME vs DAILY ALMACH PNL (190 DAYS!)
    print("\n=== 5. BTC REALIZED VOLATILITY & RETURN REGIME vs ALMACH DAILY PNL (190 DAYS) ===")
    df_btc = pd.read_parquet("data/btc_1m.parquet")
    df_btc["date"] = pd.to_datetime(df_btc["open_time"], utc=True).dt.strftime("%Y-%m-%d")
    df_btc["ret"] = np.log(df_btc["close"] / df_btc["open"])
    daily_btc = df_btc.groupby("date").agg(
        open_px=("open", "first"),
        close_px=("close", "last"),
        high_px=("high", "max"),
        low_px=("low", "min"),
        rv_1m=("ret", lambda s: float(np.sqrt((s ** 2).sum()) * 100)),  # daily realized vol in %
        vol_usd=("quote_volume", "sum"),
    ).reset_index()
    daily_btc["abs_ret_pct"] = (daily_btc["close_px"] / daily_btc["open_px"] - 1.0).abs() * 100
    daily_btc["range_pct"] = (daily_btc["high_px"] / daily_btc["low_px"] - 1.0) * 100
    # Choppiness index: realized vol / abs(daily return) -> high means choppy/whipsaw, low means clean trend!
    daily_btc["chop_ratio"] = daily_btc["rv_1m"] / (daily_btc["abs_ret_pct"] + 0.25)

    # Load daily Almach PnL from user_pnl_all.json
    pts = json.loads((DATA_DIR / "user_pnl_all.json").read_text())["data"]["points"]
    by_day = {}
    for pt in pts:
        d = datetime.fromtimestamp(pt["timestamp"], timezone.utc).strftime("%Y-%m-%d")
        by_day[d] = pt
    days = sorted(by_day.keys())
    rows_d = []
    for i in range(1, len(days)):
        a, b = by_day[days[i-1]], by_day[days[i]]
        dv = b["volume_usdc"] - a["volume_usdc"]
        dm = b["realized_market_pnl"] - a["realized_market_pnl"]
        de = b["economic_pnl"] - a["economic_pnl"]
        rows_d.append({"date": days[i], "mkt_pnl": dm, "econ_pnl": de, "vol_usdc": dv, "roi": dm / dv * 100 if dv > 0 else 0})
    df_al = pd.DataFrame(rows_d).merge(daily_btc, on="date", how="inner")
    print(f"Matched days with BTC spot: {len(df_al)}")
    for col in ["rv_1m", "abs_ret_pct", "range_pct", "chop_ratio", "vol_usd"]:
        c_pnl = df_al["mkt_pnl"].corr(df_al[col])
        c_roi = df_al["roi"].corr(df_al[col])
        c_vol = df_al["vol_usdc"].corr(df_al[col])
        print(f"  Corr with {col:12s}: mkt_pnl={c_pnl:+.3f} | roi={c_roi:+.3f} | almach_vol={c_vol:+.3f}")

    # Quartile breakdown by BTC daily realized volatility (rv_1m)!
    df_al["rv_q"] = pd.qcut(df_al["rv_1m"], 4, labels=["Q1_Calm", "Q2_Mod", "Q3_Actv", "Q4_HighVol"])
    print("\nAlmach Daily Performance by BTC Realized Volatility Quartile:")
    for q, g in df_al.groupby("rv_q", observed=True):
        print(f"  {str(q):12s} (rv={g['rv_1m'].min():.2f}%-{g['rv_1m'].max():.2f}%): n={len(g):2d} | avg_vol=${g['vol_usdc'].mean():8,.0f} | avg_mkt=${g['mkt_pnl'].mean():7,.0f} | ROI={g['mkt_pnl'].sum()/g['vol_usdc'].sum()*100:5.2f}% | win={(g['mkt_pnl']>0).mean()*100:5.1f}% | worst=${g['mkt_pnl'].min():7,.0f}")

    df_al["chop_q"] = pd.qcut(df_al["chop_ratio"], 4, labels=["Q1_CleanTrend", "Q2_MildTrend", "Q3_Choppy", "Q4_HyperChop"])
    print("\nAlmach Daily Performance by BTC Choppiness Quartile (rv / |day_ret|):")
    for q, g in df_al.groupby("chop_q", observed=True):
        print(f"  {str(q):14s}: n={len(g):2d} | avg_vol=${g['vol_usdc'].mean():8,.0f} | avg_mkt=${g['mkt_pnl'].mean():7,.0f} | ROI={g['mkt_pnl'].sum()/g['vol_usdc'].sum()*100:5.2f}% | win={(g['mkt_pnl']>0).mean()*100:5.1f}%")

    # Check Oct 16-21 BTC market regime!
    print("\nOct 15-22 BTC Spot vs Almach PnL:")
    sub = df_al[(df_al["date"] >= "2026-10-15") & (df_al["date"] <= "2026-10-22")]
    for _, r in sub.iterrows():
        print(f"  {r['date']}: BTC_open={r['open_px']:8.0f} close={r['close_px']:8.0f} rv={r['rv_1m']:.2f}% rng={r['range_pct']:.2f}% | almach_vol=${r['vol_usdc']:8,.0f} mkt_pnl=${r['mkt_pnl']:+8,.0f} ROI={r['roi']:+5.2f}%")

    # 4. CHECK WHY [0.70, 0.80) MAKER LOST MONEY IN 14d (65,672 fills!): FIRST FILL vs ADD LOWER vs ADD HIGHER vs REVERSAL!
    print("\n=== 6. DEEP DISSECTION OF BTC 5m MAKER OVER FULL 14 DAYS (65,672 fills) ===")
    trades_14d = [json.loads(l) for l in (DATA_DIR / "activity_trade_14d.jsonl").open()]
    taker_keys = {(r["transaction_hash"], r["token_id"]) for r in (json.loads(l) for l in (DATA_DIR / "trades_taker.jsonl").open())}
    by_c = defaultdict(list)
    for r in trades_14d:
        a, h, st, dur = parse_market_meta(r.get("slug", ""))
        if a == "BTC" and h == "5m" and r["condition_id"] in winner_map:
            r["_role"] = "TAKER" if (r["transaction_hash"], r["token_id"]) in taker_keys else "MAKER"
            r["_st"] = st
            by_c[r["condition_id"]].append(r)

    # First: 14-day BTC 5m MAKER full price-bin calibration (double sample!)
    print("\n  [14-DAY BTC 5m MAKER PRICE-BIN CALIBRATION]")
    print(f"  {'PriceBin':11s} {'Fills':>6s} {'USDC':>10s} {'AvgPx':>7s} {'WinRate':>8s} {'Edge(pp)':>9s} {'GrossPnL':>10s} {'ROI%':>7s}")
    for lo, hi in pbins:
        fn = 0; sh_s = uc_s = w_s = 0.0
        for cid, fs in by_c.items():
            w = winner_map[cid]
            for f in fs:
                if f["_role"] != "MAKER" or f.get("side") != "BUY": continue
                px = float(f["price"])
                if lo <= px < hi:
                    sh = float(f["size"])
                    uc = float(f.get("usdc_size") or sh * px)
                    fn += 1; sh_s += sh; uc_s += uc
                    if (f.get("outcome") or "").strip().lower() == w: w_s += sh
        if fn == 0: continue
        ap = uc_s / sh_s; wr = w_s / sh_s; gp = w_s - uc_s
        print(f"  [{lo:.2f},{hi:.2f}) {fn:6,d} ${uc_s:9,.0f} {ap:7.4f} {wr*100:7.2f}% {(wr-ap)*100:+8.2f} ${gp:9,.0f} {gp/uc_s*100:+6.2f}%")

    # Also 14-day BTC 5m MAKER by elapsed time
    print("\n  [14-DAY BTC 5m MAKER ELAPSED TIME]")
    for lo, hi in ebins5:
        fn = 0; sh_s = uc_s = w_s = 0.0
        for cid, fs in by_c.items():
            w = winner_map[cid]
            for f in fs:
                if f["_role"] != "MAKER" or f.get("side") != "BUY": continue
                el = f["timestamp"] - f["_st"]
                if lo <= el < hi:
                    sh = float(f["size"])
                    uc = float(f.get("usdc_size") or sh * float(f["price"]))
                    fn += 1; sh_s += sh; uc_s += uc
                    if (f.get("outcome") or "").strip().lower() == w: w_s += sh
        if fn == 0: continue
        ap = uc_s / sh_s; wr = w_s / sh_s; gp = w_s - uc_s
        lbl = f"[{lo},{hi})" if lo > -999 and hi < 999 else ("<0" if lo < 0 else f">={lo}")
        print(f"    {lbl:10s}: fills={fn:6,d} | usdc=${uc_s:9,.0f} | avg={ap:.3f} | wr={wr*100:5.2f}% | edge={(wr-ap)*100:+6.2f}pp | gpnl=${gp:+8,.0f} | ROI={gp/uc_s*100:+6.2f}%")

    for band_name, blo, bhi in [("[0.40,0.60)", 0.40, 0.60), ("[0.70,0.80)", 0.70, 0.80), ("[0.80,0.90)", 0.80, 0.90), ("[0.90,0.95)", 0.90, 0.95)]:
        stats = defaultdict(lambda: {"n": 0, "sh": 0.0, "usdc": 0.0, "wsh": 0.0})
        for cid, fs in by_c.items():
            fs.sort(key=lambda x: x["timestamp"])
            w = winner_map[cid]
            seen_side: dict[str, list[float]] = defaultdict(list)
            had_opp_before: set[str] = set()
            for f in fs:
                out = (f.get("outcome") or "").strip().lower()
                px = float(f["price"])
                sh = float(f["size"])
                uc = float(f.get("usdc_size") or sh * px)
                opp = "down" if out == "up" else "up"
                is_win = (out == w)
                if f["_role"] == "MAKER" and blo <= px < bhi:
                    prev_list = seen_side[out]
                    if not prev_list and opp not in had_opp_before:
                        tag = "1_Fresh_First_Entry"
                    elif not prev_list and opp in had_opp_before:
                        tag = "2_Flip_To_Opposite_Side"
                    else:
                        prev_max = max(prev_list)
                        if px <= prev_max - 0.02:
                            tag = "3_Add_LOWER_than_prev_peak (Knife)"
                        elif px >= prev_list[-1] + 0.02:
                            tag = "4_Add_HIGHER (Pyramid)"
                        else:
                            tag = "5_Add_FLAT"
                    s = stats[tag]
                    s["n"] += 1; s["sh"] += sh; s["usdc"] += uc
                    if is_win: s["wsh"] += sh
                seen_side[out].append(px)
                had_opp_before.add(out)
        print(f"\n  BTC 5m MAKER {band_name}:")
        for tag in sorted(stats):
            s = stats[tag]
            ap = s["usdc"] / s["sh"]
            wr = s["wsh"] / s["sh"]
            gp = s["wsh"] - s["usdc"]
            print(f"    {tag:36s}: fills={s['n']:4d} | usdc=${s['usdc']:8,.0f} | avg={ap:.3f} | wr={wr*100:5.2f}% | edge={(wr-ap)*100:+6.2f}pp | gpnl=${gp:+7.0f}")


if __name__ == "__main__":
    main()
