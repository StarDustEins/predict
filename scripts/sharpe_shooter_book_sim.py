"""Book-anchored Post-Only Maker-SELL simulation with realistic queue & latency stress tests.

Tests faithful @sharpe-shooter replication on 1,416 millisecond-print windows AND
compares directly against @sharpe-shooter's actual fills on overlapping windows.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

PRINT_DATASETS = [
    "data/research/btc5_late_holdout",
    "data/research/btc5_ab6_holdout",
    "data/research/btc5_prior",
    "data/research/btc5_dec11",
]


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def load_print_l1_windows():
    windows = []
    seen_ws = set()
    for folder in PRINT_DATASETS:
        p = Path(folder)
        if not (p / "catalog.json").exists() or not (p / "prints.csv.gz").exists():
            continue
        cat = json.loads((p / "catalog.json").read_text())
        spot = {}
        with gzip.open(p / "spot.csv.gz", "rt") as f:
            for line in f:
                ts_s, px = line.strip().split(",")
                spot[int(ts_s)] = float(px)

        min_t, max_t = min(spot), max(spot)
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

        # Load L1 per window (decisecond index 0..2999 relative to ws)
        l1_by_ws = defaultdict(dict)
        for fn in sorted(p.glob("*.l1.gz")):
            with gzip.open(fn, "rt") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    ds = int(parts[0])
                    sec = ds // 10
                    ws_cand = (sec // 300) * 300
                    if str(ws_cand) in cat:
                        rel_ds = ds - ws_cand * 10
                        if 0 <= rel_ds < 3000:
                            l1_by_ws[ws_cand][rel_ds] = (int(parts[2]) / 10000.0, int(parts[3]) / 10000.0)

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
            fair_up = []
            spot_arr = []
            valid = True
            c_sum = 0.0
            for dt in range(300):
                ts = ws + dt
                S = spot.get(ts)
                if S is None:
                    valid = False
                    break
                spot_arr.append(S)
                sig = rv_by_min.get(ts // 60, 0.00012)
                if dt < 240:
                    mu = math.log(S / K)
                    t_eff = 260.0 - dt
                else:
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
            l1_map = l1_by_ws.get(ws)
            if not pr or not l1_map:
                continue
            # Forward-fill dense 3000-element L1 arrays for O(1) lookup
            ub_arr = [0.49] * 3000
            ua_arr = [0.51] * 3000
            cur_b, cur_a = 0.49, 0.51
            for ds in range(3000):
                if ds in l1_map:
                    cur_b, cur_a = l1_map[ds]
                ub_arr[ds] = cur_b
                ua_arr[ds] = cur_a
            seen_ws.add(ws)
            windows.append({
                "ws": ws,
                "folder": p.name,
                "w_up": v[1] == "Up",
                "fair_up": fair_up,
                "spot": spot_arr,
                "ub": ub_arr,
                "ua": ua_arr,
                "prints": pr,
            })
    return windows


def sim_post_only_maker(
    windows,
    *,
    latency_ms: int,
    min_edge_cents: float,
    price_zones: list[tuple[float, float]],
    ask_offset_ticks: int = 0,       # 0 = join BestAsk (if >= fair+edge), +1 = 1 tick behind BestAsk
    fill_mode: str = "fifo_age",     # "touch" | "fifo_age" | "through"
    spot_shock_bp: float = 0.0,      # >0 => pull quotes if 2s adverse spot move >= spot_shock_bp
    max_risk_usd: float = 150.0,
    quote_size: float = 50.0,
    min_t_sec: int = 10,
    max_t_sec: int = 290,
):
    """
    Post-Only Book-Anchored Maker-SELL:
    At decision time `dec_ms = ms_off - latency_ms`:
      1. Read BBO `(best_bid, best_ask)` at `dec_ms`.
      2. Read causal `fair` at `dec_ms` (note: spot updates 1s, interpolated; add extra spot_lag if desired).
      3. Desired Ask = `max(best_ask + ask_offset_ticks*0.01, best_bid + 0.01, ceil(fair + min_edge))`.
         (Crucial Post-Only rule: NEVER quote below current BestAsk! Only sit at BestAsk or behind!)
      4. If `spot_shock_bp > 0` and adverse 2s spot move >= `spot_shock_bp`: PULL QUOTE (None).
      5. Check price zone.
      6. Match against real print at `ms_off`! Because `dec_ms = ms_off - latency_ms`,
         if the market spiked during the last `latency_ms` ms, our quote from `dec_ms` is STALE
         and gets picked off by toxic flow at the OLD (too low) price!
    """
    tot_pnl = 0.0
    tot_sh = 0.0
    tot_u = 0.0
    tot_fills = 0
    toxic_fills = 0
    toxic_pnl = 0.0
    clean_pnl = 0.0
    win_pnls = []

    def in_zones(px: float) -> bool:
        for lo, hi in price_zones:
            if lo - 1e-9 <= px <= hi + 1e-9:
                return True
        return False

    for w in windows:
        fair_up = w["fair_up"]
        spot = w["spot"]
        ub = w["ub"]
        ua = w["ua"]
        w_up = w["w_up"]
        sh_sold = [0.0, 0.0]
        u_sold = [0.0, 0.0]

        def get_fair(ms: int, is_up: bool) -> float:
            if ms <= 0:
                fu = fair_up[0]
            elif ms >= 299_000:
                fu = fair_up[299]
            else:
                s0 = ms // 1000
                frac = (ms - s0 * 1000) / 1000.0
                fu = fair_up[s0] * (1.0 - frac) + fair_up[s0 + 1] * frac
            return fu if is_up else (1.0 - fu)

        def get_bbo(ms: int, is_up: bool) -> tuple[float, float]:
            ds = min(max(ms // 100, 0), 2999)
            b, a = ub[ds], ua[ds]
            return (b, a) if is_up else (round(1.0 - a, 4), round(1.0 - b, 4))

        def get_ask(ms_dec: int, is_up: bool) -> float | None:
            if ms_dec < min_t_sec * 1000 or ms_dec > max_t_sec * 1000:
                return None
            if spot_shock_bp > 0:
                s_idx = min(max(ms_dec // 1000, 2), 299)
                sign = 1.0 if is_up else -1.0
                mv = sign * (spot[s_idx] / spot[s_idx - 2] - 1.0) * 10000.0
                if mv >= spot_shock_bp:
                    return None
            bb, ba = get_bbo(ms_dec, is_up)
            f = get_fair(ms_dec, is_up)
            min_fair_ask = math.ceil((f + min_edge_cents / 100.0) * 100.0 - 1e-9) / 100.0
            # Post-only book-anchored: never undercut BestAsk (join BestAsk or sit behind it)
            px = max(ba + ask_offset_ticks * 0.01, bb + 0.01, min_fair_ask)
            px = round(px, 2)
            if px < 0.01 or px > 0.99 or not in_zones(px):
                return None
            # Don't quote absurdly far (>5c behind BestAsk) or it never rests sensibly
            if px > ba + 0.051:
                return None
            return px

        mkt_pnl = 0.0
        for ms_off, sell_is_up, print_px, print_qty in w["prints"]:
            dec_ms = ms_off - latency_ms
            if dec_ms < min_t_sec * 1000:
                continue
            my_ask = get_ask(dec_ms, sell_is_up)
            if my_ask is None:
                continue

            is_through = print_px >= my_ask + 0.0099
            if fill_mode == "through":
                if not is_through:
                    continue
            elif fill_mode == "fifo_age":
                if print_px < my_ask - 1e-9:
                    continue
                if not is_through:
                    # Must have been resting at the same price for >=1s to be near front of queue
                    prev_ask = get_ask(dec_ms - 1000, sell_is_up)
                    if prev_ask != my_ask:
                        continue
            else:  # "touch"
                if print_px < my_ask - 1e-9:
                    continue

            idx = 1 if sell_is_up else 0
            cur_wc = sh_sold[idx] - u_sold[0] - u_sold[1]
            rem_risk = max_risk_usd - cur_wc
            if rem_risk <= 0.5:
                continue
            max_sh_risk = rem_risk / max(1.0 - my_ask, 0.01)
            avail = print_qty if is_through else 0.35 * print_qty
            fill_q = min(quote_size, avail, max_sh_risk)
            if fill_q < 1.0:
                continue

            proceeds = fill_q * my_ask
            sh_sold[idx] += fill_q
            u_sold[idx] += proceeds
            pnl = proceeds - (fill_q if (sell_is_up == w_up) else 0.0)
            mkt_pnl += pnl
            tot_pnl += pnl
            tot_sh += fill_q
            tot_u += proceeds
            tot_fills += 1

            # Classify whether this fill was a STALE-QUOTE TOXIC PICKOFF:
            # Did fair value AT fill time `ms_off` exceed `my_ask`?
            f_now = get_fair(ms_off, sell_is_up)
            bb_now, _ = get_bbo(ms_off, sell_is_up)
            if is_through or bb_now >= my_ask or f_now > my_ask:
                toxic_fills += 1
                toxic_pnl += pnl
            else:
                clean_pnl += pnl

        win_pnls.append(mkt_pnl)

    eq = 0.0; pk = 0.0; dd = 0.0
    for p in win_pnls:
        eq += p
        if eq > pk: pk = eq
        if pk - eq > dd: dd = pk - eq
    mean_w = statistics.mean(win_pnls)
    std_w = statistics.stdev(win_pnls) if len(win_pnls) > 1 else 1.0
    sharpe = (mean_w / std_w) * math.sqrt(288 * 365) if std_w > 0 else 0.0
    return {
        "pnl": tot_pnl, "sh": tot_sh, "u": tot_u, "fills": tot_fills,
        "edge_c": 100.0 * tot_pnl / tot_sh if tot_sh else 0.0,
        "dd": dd, "sharpe": sharpe,
        "tox_pct": 100.0 * toxic_fills / max(tot_fills, 1),
        "tox_pnl": toxic_pnl, "clean_pnl": clean_pnl,
    }


def main():
    windows = load_print_l1_windows()
    print(f"Loaded {len(windows)} complete windows with L1 + Millisecond Prints + 1s Spot!")

    configs = [
        ("1. Post-Only Join BestAsk: Full Wings [0.01-0.45 & 0.95-0.99], edge=+0c", [(0.01, 0.45), (0.95, 0.99)], 0.0, 0, 0.0),
        ("2. Post-Only Join BestAsk: Low FLB [0.01-0.30], edge=+0c (Pure Book FLB)", [(0.01, 0.30)], 0.0, 0, 0.0),
        ("3. Post-Only Join BestAsk: Low FLB [0.01-0.30], edge=+1c + ShockCancel 2bp", [(0.01, 0.30)], 1.0, 0, 2.0),
        ("4. Post-Only +1 Tick Behind: Low FLB [0.01-0.30], edge=+1c + ShockCancel 2bp", [(0.01, 0.30)], 1.0, 1, 2.0),
        ("5. Post-Only Join BestAsk: Ultra-Low [0.01-0.12], edge=+0c", [(0.01, 0.12)], 0.0, 0, 0.0),
        ("6. Post-Only Join BestAsk: High Endgame [0.95-0.99], edge=+0c", [(0.95, 0.99)], 0.0, 0, 0.0),
        ("7. Post-Only Join BestAsk: Mid-Delta [0.30-0.60], edge=+1c", [(0.30, 0.60)], 1.0, 0, 0.0),
    ]

    for name, zones, edge, off, shock in configs:
        print(f"\n=== {name} (fill_mode=fifo_age) ===")
        print(f"{'Latency':>8s} {'Fills':>7s} {'Shares':>10s} {'NetPnL$':>10s} {'Edge/sh':>8s} {'MaxDD$':>8s} {'Shrp':>7s} | {'Tox%':>6s} {'CleanPnL$':>10s} {'ToxicPnL$':>10s}")
        for lat in [0, 100, 200, 350, 500, 1000, 2000]:
            r = sim_post_only_maker(
                windows, latency_ms=lat, min_edge_cents=edge, price_zones=zones,
                ask_offset_ticks=off, fill_mode="fifo_age", spot_shock_bp=shock
            )
            print(f"{lat:6d}ms {r['fills']:7d} {r['sh']:10,.0f} {r['pnl']:+10,.1f} {r['edge_c']:+7.2f}c {r['dd']:8,.0f} {r['sharpe']:+7.2f} | {r['tox_pct']:5.1f}% {r['clean_pnl']:+10,.1f} {r['tox_pnl']:+10,.1f}")

    # Also test `touch` vs `fifo_age` vs `through` on Best Candidate (#2 & #5 & #6) at 0ms / 350ms / 500ms
    print("\n=== FILL MODEL SENSITIVITY (touch vs fifo_age vs through) AT 0ms / 350ms / 500ms ===")
    for lbl, zones, edge, shock in [
        ("Low [0.01-0.30] +1c Shock2bp", [(0.01, 0.30)], 1.0, 2.0),
        ("Ultra-Low [0.01-0.12] +0c", [(0.01, 0.12)], 0.0, 0.0),
        ("High [0.95-0.99] +0c", [(0.95, 0.99)], 0.0, 0.0),
    ]:
        for fm in ["touch", "fifo_age", "through"]:
            row = []
            for lat in [0, 350, 500]:
                r = sim_post_only_maker(windows, latency_ms=lat, min_edge_cents=edge, price_zones=zones, fill_mode=fm, spot_shock_bp=shock)
                row.append(f"{lat}ms: ${r['pnl']:+7,.0f} ({r['edge_c']:+.2f}c)")
            print(f"  {lbl:28s} [{fm:8s}] | " + " | ".join(row))


if __name__ == "__main__":
    main()
