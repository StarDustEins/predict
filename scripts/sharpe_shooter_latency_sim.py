"""Millisecond print-level latency & toxic-flow stress test for @sharpe-shooter replication."""

from __future__ import annotations

import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

DATASETS = [
    "data/research/btc5_late_holdout",
    "data/research/btc5_ab6_holdout",
    "data/research/btc5_prior",
    "data/research/btc5_dec11",
]


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def load_windows():
    windows = []
    seen_ws = set()
    for folder in DATASETS:
        p = Path(folder)
        if not (p / "catalog.json").exists() or not (p / "prints.csv.gz").exists():
            continue
        cat = json.loads((p / "catalog.json").read_text())
        spot = {}
        with gzip.open(p / "spot.csv.gz", "rt") as f:
            for line in f:
                ts_s, px = line.strip().split(",")
                spot[int(ts_s)] = float(px)

        # Precompute 1s log-returns squared for fast RV15
        min_t = min(spot)
        max_t = max(spot)
        rv_by_min = {}
        for m in range(min_t // 60, max_t // 60 + 1):
            t0 = m * 60
            s2 = 0.0
            n = 0
            for t in range(t0 - 900, t0):
                p0 = spot.get(t)
                p1 = spot.get(t + 1)
                if p0 and p1:
                    r = math.log(p1 / p0)
                    s2 += r * r
                    n += 1
            rv_by_min[m] = math.sqrt(s2 / n) if n >= 100 else 0.00012

        # Group prints by ws
        prints_by_ws = defaultdict(list)
        with gzip.open(p / "prints.csv.gz", "rt") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 9:
                    continue
                ws = int(parts[0])
                if str(ws) not in cat:
                    continue
                ms_off = int(parts[1])
                if ms_off < 0 or ms_off >= 300_000:
                    continue
                print_is_up = int(parts[5]) == 1
                side = parts[6]
                px = float(parts[7])
                qty = float(parts[8])
                # Maker SELL equivalent side & price
                sell_is_up = print_is_up if side == "BUY" else (not print_is_up)
                sell_px = px if side == "BUY" else round(1.0 - px, 4)
                prints_by_ws[ws].append((ms_off, sell_is_up, sell_px, qty))

        for k, v in sorted(cat.items(), key=lambda kv: int(kv[0])):
            ws = int(k)
            if ws in seen_ws:
                continue
            open_px = [spot.get(t) for t in range(ws - 60, ws)]
            if any(x is None for x in open_px):
                continue
            K = sum(open_px) / 60.0
            # Precompute 1s fair_up array for dt = 0..299
            fair_up = []
            valid = True
            c_sum = 0.0
            for dt in range(300):
                ts = ws + dt
                S = spot.get(ts)
                if S is None:
                    valid = False
                    break
                sig = rv_by_min.get(ts // 60, 0.00012)
                if dt < 240:
                    mu = math.log(S / K)
                    t_eff = 260.0 - dt
                else:
                    el = dt - 240
                    R = 300 - dt
                    e_st = (c_sum + R * S) / 60.0
                    mu = math.log(e_st / K)
                    t_eff = (R ** 3) / 10800.0
                    c_sum += S
                denom = sig * math.sqrt(max(t_eff, 1e-6))
                fair_up.append(norm_cdf(mu / denom) if denom > 0 else (1.0 if mu >= 0 else 0.0))
            if not valid:
                continue
            pr = sorted(prints_by_ws.get(ws, []), key=lambda x: x[0])
            if not pr:
                continue
            seen_ws.add(ws)
            windows.append({
                "ws": ws,
                "folder": p.name,
                "w_up": v[1] == "Up",
                "fair_up": fair_up,
                "prints": pr,
            })
    return windows


def simulate(
    windows,
    *,
    latency_ms: int,
    min_edge_cents: float,
    price_zones: list[tuple[float, float]],
    fill_mode: str = "touch",  # "touch" | "fifo_age" | "through"
    max_risk_usd: float = 150.0,  # e.g. $1,000 split -> 15% = $150 risk cap
    quote_size: float = 50.0,
    min_t_sec: int = 10,
    max_t_sec: int = 290,
    reprice_cadence_ms: int = 200,
):
    """
    Causal simulation:
    - Our bot reads spot/fair_up at time `t_obs = t_now - latency_ms`!
    - So at actual CLOB match millisecond `ms_off`, the quote STILL RESTING on the CLOB
      is the quote our bot calculated at `t_decision = ms_off - latency_ms`!
      (If fair jumped UP in the last `latency_ms` ms, our stale lower ask is STILL sitting
      on the book and gets picked off by toxic flow!)
    - Also track quote age for `fifo_age` (must have rested at same price >= 1000ms to get at-touch fill).
    """
    tot_pnl = 0.0
    tot_sh = 0.0
    tot_u = 0.0
    tot_fills = 0
    win_pnls = []
    by_zone = defaultdict(lambda: {"sh": 0.0, "pnl": 0.0, "fills": 0, "u": 0.0})

    def in_zones(px):
        for lo, hi in price_zones:
            if lo <= px <= hi + 1e-9:
                return f"{lo:.2f}-{hi:.2f}"
        return None

    for w in windows:
        fair_up = w["fair_up"]
        w_up = w["w_up"]
        sh_sold = [0.0, 0.0]  # 0=Down, 1=Up
        u_sold = [0.0, 0.0]
        # Track last resting ask price & when it was placed per side (for fifo_age)
        # Discretize decision clock by reprice_cadence_ms
        # Even cleaner: for any print at ms_off, compute the quote active on CLOB at ms_off:
        #   decision_ms = ms_off - latency_ms (rounded down to reprice_cadence_ms)
        #   check if decision_ms is within [min_t_sec*1000, max_t_sec*1000]
        #   Wait: if spot/fair moved in the last `latency_ms` ms, the quote at `decision_ms` is stale!
        #   Also track per-second fair at `sec = decision_ms // 1000`.
        #   Note: since spot is 1s resolution, let's linearly interpolate fair_up between sec and sec+1
        #   so 100ms / 200ms / 350ms / 500ms latency steps have smooth sub-second resolution!
        def get_fair_up_ms(ms: int) -> float:
            if ms <= 0:
                return fair_up[0]
            if ms >= 299_000:
                return fair_up[299]
            s0 = ms // 1000
            frac = (ms - s0 * 1000) / 1000.0
            return fair_up[s0] * (1.0 - frac) + fair_up[s0 + 1] * frac

        def desired_ask(ms_dec: int, is_up: bool) -> float | None:
            if ms_dec < min_t_sec * 1000 or ms_dec > max_t_sec * 1000:
                return None
            fu = get_fair_up_ms(ms_dec)
            f = fu if is_up else (1.0 - fu)
            raw = f + min_edge_cents / 100.0
            px = math.ceil(raw * 100.0 - 1e-9) / 100.0
            if px < 0.01 or px > 0.99:
                return None
            if in_zones(px) is None:
                return None
            return px

        mkt_pnl = 0.0
        for ms_off, sell_is_up, print_px, print_qty in w["prints"]:
            dec_ms = ms_off - latency_ms
            if dec_ms < min_t_sec * 1000:
                continue
            # Snap decision to cadence
            dec_ms = (dec_ms // reprice_cadence_ms) * reprice_cadence_ms
            my_ask = desired_ask(dec_ms, sell_is_up)
            if my_ask is None:
                continue

            # Check if print matches our resting ask
            if fill_mode == "through":
                if print_px < my_ask + 0.0099:
                    continue
            elif fill_mode == "fifo_age":
                # If print strictly through, always fills; if at touch, require quote was unchanged 1000ms earlier
                if print_px < my_ask - 1e-9:
                    continue
                if print_px < my_ask + 0.0099:
                    prev_ask = desired_ask(dec_ms - 1000, sell_is_up)
                    if prev_ask != my_ask:
                        continue
            else:  # "touch"
                if print_px < my_ask - 1e-9:
                    continue

            # Check hard risk cap (same 15% worst-case loss cap as @sharpe-shooter!)
            idx = 1 if sell_is_up else 0
            # Current worst-case loss if `idx` wins:
            cur_wc = sh_sold[idx] - u_sold[0] - u_sold[1]
            rem_risk = max_risk_usd - cur_wc
            if rem_risk <= 0.5:
                continue
            risk_per_sh = max(1.0 - my_ask, 0.01)
            max_sh_risk = rem_risk / risk_per_sh
            # Assume we capture up to min(quote_size, print_qty, max_sh_risk)
            # For realistic partial queue share at touch, cap at 50% of print_qty if touch-only
            avail = print_qty if (print_px >= my_ask + 0.0099) else (0.5 * print_qty)
            fill_q = min(quote_size, avail, max_sh_risk)
            if fill_q < 1.0:
                continue

            # Fill at our resting limit price `my_ask` (Maker NEVER gets worse than limit, and doesn't get better on resting limit)
            proceeds = fill_q * my_ask
            sh_sold[idx] += fill_q
            u_sold[idx] += proceeds
            sold_winner = (sell_is_up == w_up)
            pnl = proceeds - (fill_q if sold_winner else 0.0)
            mkt_pnl += pnl
            tot_pnl += pnl
            tot_sh += fill_q
            tot_u += proceeds
            tot_fills += 1
            zname = in_zones(my_ask)
            by_zone[zname]["sh"] += fill_q
            by_zone[zname]["pnl"] += pnl
            by_zone[zname]["fills"] += 1
            by_zone[zname]["u"] += proceeds

        win_pnls.append(mkt_pnl)

    # Stats
    eq = 0.0; pk = 0.0; dd = 0.0
    for p in win_pnls:
        eq += p
        if eq > pk: pk = eq
        if pk - eq > dd: dd = pk - eq
    mean_w = statistics.mean(win_pnls)
    std_w = statistics.stdev(win_pnls) if len(win_pnls) > 1 else 1.0
    sharpe_ann = (mean_w / std_w) * math.sqrt(288 * 365) if std_w > 0 else 0.0
    edge_c = 100.0 * tot_pnl / tot_sh if tot_sh > 0 else 0.0
    return {
        "pnl": tot_pnl, "sh": tot_sh, "u": tot_u, "fills": tot_fills,
        "edge_c": edge_c, "dd": dd, "sharpe": sharpe_ann, "by_zone": dict(by_zone),
    }


def main():
    windows = load_windows()
    print(f"Loaded {len(windows)} complete 5m windows with millisecond prints + 1s spot!")
    by_f = defaultdict(int)
    for w in windows:
        by_f[w["folder"]] += 1
    print("  By dataset:", dict(by_f))

    # 1. Latency sweep across 4 zone configurations under `fifo_age` (realistic queue!)
    configs = [
        ("A. Full Wings [0.01-0.45 & 0.95-0.99], edge=+1.5c", [(0.01, 0.45), (0.95, 0.99)], 1.5),
        ("B. Low FLB Only [0.01-0.30], edge=+1.5c", [(0.01, 0.30)], 1.5),
        ("C. Ultra-Low [0.01-0.15], edge=+1.0c", [(0.01, 0.15)], 1.0),
        ("D. High Endgame [0.95-0.99], edge=+1.0c", [(0.95, 0.99)], 1.0),
        ("E. Mid-Delta [0.30-0.48], edge=+1.5c", [(0.30, 0.48)], 1.5),
    ]

    for name, zones, edge in configs:
        print(f"\n=== {name} (fill_mode=fifo_age, risk_cap=$150/win) ===")
        print(f"{'Latency':>9s} {'Fills':>7s} {'Shares':>10s} {'Proceeds$':>10s} {'NetPnL$':>10s} {'Edge/sh':>8s} {'MaxDD$':>9s} {'AnnShrp':>8s}")
        for lat in [0, 100, 200, 350, 500, 1000, 2000]:
            r = simulate(windows, latency_ms=lat, min_edge_cents=edge, price_zones=zones, fill_mode="fifo_age")
            print(f"{lat:7d}ms {r['fills']:7d} {r['sh']:10,.0f} {r['u']:10,.0f} {r['pnl']:+10,.2f} {r['edge_c']:+7.2f}c {r['dd']:9,.1f} {r['sharpe']:+8.2f}")

    # 2. Queue-position / adverse-selection stress test at our live latency (350ms & 500ms)
    print("\n=== QUEUE REALISM STRESS TEST (Low FLB [0.01-0.30], edge=+1.5c & +2.5c) ===")
    print(f"{'Mode':12s} {'Edge':>6s} {'Lat':>6s} {'Fills':>7s} {'Shares':>10s} {'NetPnL$':>10s} {'Edge/sh':>8s} {'MaxDD$':>9s} {'AnnShrp':>8s}")
    for fm in ["touch", "fifo_age", "through"]:
        for edge in [1.5, 2.5]:
            for lat in [0, 350, 500, 1000]:
                r = simulate(windows, latency_ms=lat, min_edge_cents=edge, price_zones=[(0.01, 0.30)], fill_mode=fm)
                print(f"{fm:12s} +{edge:4.1f}c {lat:4d}ms {r['fills']:7d} {r['sh']:10,.0f} {r['pnl']:+10,.2f} {r['edge_c']:+7.2f}c {r['dd']:9,.1f} {r['sharpe']:+8.2f}")

    # 3. Also test `through` (100% worst-case toxic/back-of-queue!) on Ultra-Low [0.01-0.15] & High [0.95-0.99]
    print("\n=== WORST-CASE BACK-OF-QUEUE (fill_mode=through) ACROSS ALL ZONES AT 350ms & 500ms ===")
    for name, zones, edge in [
        ("Ultra-Low [0.01-0.15] +1.0c", [(0.01, 0.15)], 1.0),
        ("Ultra-Low [0.01-0.15] +2.0c", [(0.01, 0.15)], 2.0),
        ("Low FLB   [0.01-0.30] +2.0c", [(0.01, 0.30)], 2.0),
        ("Low FLB   [0.01-0.30] +3.0c", [(0.01, 0.30)], 3.0),
        ("High End  [0.95-0.99] +1.0c", [(0.95, 0.99)], 1.0),
        ("High End  [0.95-0.99] +2.0c", [(0.95, 0.99)], 2.0),
    ]:
        for lat in [0, 350, 500, 1000]:
            r = simulate(windows, latency_ms=lat, min_edge_cents=edge, price_zones=zones, fill_mode="through")
            print(f"  {name:28s} {lat:4d}ms | sh={r['sh']:9,.0f} PnL=${r['pnl']:+9,.2f} edge={r['edge_c']:+6.2f}c DD=${r['dd']:7,.1f} Shrp={r['sharpe']:+6.2f}")


if __name__ == "__main__":
    main()
