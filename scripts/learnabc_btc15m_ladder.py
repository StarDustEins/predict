#!/usr/bin/env python3
"""Offline BTC 15m replication of learnabc's T-90s pre-open passive Maker ladder.

Forensic analysis of learnabc's public activity and CLOB last_trade_price prints
showed two structural mechanisms missing from the naive 44c T-0s baseline:
1. A hard CLOB cutoff at T-90s (on-chain min lead 86s minus ~2.1s Polygon settlement
   lag -> lowest CLOB match lead 89.5s across 380 matched fills) that avoids the
   severe last-minute adverse selection in [T-30s..T-0s].
2. A simultaneous 5-level passive Maker bid ladder (0.44/0.42/0.40/0.38/0.36, 10
   shares per rung) placed early (>= T-1200s..T-1800s) on both sides.

This script replays the ladder with strict price-time priority (no volume
double-counting across rungs) and evaluates both queue-calibrated fills and a
queue-free strict price-through lower bound (fill at rung L only when a trade
executes strictly below L). It never submits orders.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

LADDER_5 = (0.44, 0.42, 0.40, 0.38, 0.36)
LADDER_4 = (0.44, 0.42, 0.40, 0.38)
LADDER_1 = (0.44,)
DEFAULT_SHARES = 10.0
DEFAULT_START_LEAD_SEC = 1800
DEFAULT_CANCEL_LEAD_SEC = 90
PRICE_EPS = 0.005


def load_replication() -> ModuleType:
    path = Path(__file__).resolve().with_name("learnabc_btc15m_replicate.py")
    spec = importlib.util.spec_from_file_location("learnabc_btc15m_replicate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True, slots=True)
class LadderFill:
    ws: int
    condition_id: str
    side: str
    rung: float
    ts_ms: int
    lead_sec: float
    shares: float
    outcome: float
    cost: float
    pnl: float


def effective_sell_event(market: Any, row: Any) -> tuple[str, float] | None:
    """Return (bid_side_hit, effective_bid_price_hit) for an incoming print."""
    if row.asset == market.up_token:
        if row.side == "SELL":
            return ("Up", round(row.price, 4))
        if row.side == "BUY":
            return ("Down", round(1.0 - row.price, 4))
    elif row.asset == market.down_token:
        if row.side == "SELL":
            return ("Down", round(row.price, 4))
        if row.side == "BUY":
            return ("Up", round(1.0 - row.price, 4))
    return None


def replay_market_ladder(
    market: Any,
    prints: list[Any],
    *,
    levels: tuple[float, ...] = LADDER_5,
    shares_per_level: float = DEFAULT_SHARES,
    start_lead_sec: int = DEFAULT_START_LEAD_SEC,
    cancel_lead_sec: int = DEFAULT_CANCEL_LEAD_SEC,
    queue_ahead: float = 100.0,
    price_through_only: bool = False,
    cancel_opposite_on_fill: bool = True,
) -> list[LadderFill]:
    """Replay a pre-open passive Maker bid ladder with price-time priority.

    - Orders rest strictly in [ws - start_lead_sec, ws - cancel_lead_sec).
    - If a print trades strictly below rung L (eff_price <= L - 0.005), rung L fills
      immediately by CLOB price-time priority regardless of queue_ahead.
    - If a print trades at rung L (|eff_price - L| < 0.005) and price_through_only is
      False, its size is credited ONLY to rung L's queue (no cross-rung double counting).
    """
    start_ms = (market.ws - start_lead_sec) * 1000
    end_ms = (market.ws - cancel_lead_sec) * 1000
    cum_at_level = {(side, lv): 0.0 for side in ("Up", "Down") for lv in levels}
    filled: dict[tuple[str, float], int] = {}
    locked_side: str | None = None

    for row in prints:
        if row.ts_ms < start_ms or row.ts_ms >= end_ms:
            continue
        event = effective_sell_event(market, row)
        if event is None:
            continue
        hit_side, eff_price = event
        if locked_side is not None and hit_side != locked_side:
            continue
        for lv in levels:
            if (hit_side, lv) in filled:
                continue
            if eff_price <= lv - PRICE_EPS:
                filled[(hit_side, lv)] = row.ts_ms
                if cancel_opposite_on_fill and locked_side is None:
                    locked_side = hit_side
            elif not price_through_only and abs(eff_price - lv) < PRICE_EPS:
                cum_at_level[(hit_side, lv)] += row.size
                if cum_at_level[(hit_side, lv)] + 1e-9 >= queue_ahead + shares_per_level:
                    filled[(hit_side, lv)] = row.ts_ms
                    if cancel_opposite_on_fill and locked_side is None:
                        locked_side = hit_side

    out: list[LadderFill] = []
    for (side, lv), ts_ms in sorted(filled.items(), key=lambda kv: (kv[1], -kv[0][1])):
        outcome = float(side == market.winner)
        cost = shares_per_level * lv
        out.append(
            LadderFill(
                ws=market.ws,
                condition_id=market.condition_id,
                side=side,
                rung=lv,
                ts_ms=ts_ms,
                lead_sec=round((market.ws * 1000 - ts_ms) / 1000.0, 3),
                shares=shares_per_level,
                outcome=outcome,
                cost=round(cost, 6),
                pnl=round(shares_per_level * outcome - cost, 6),
            )
        )
    return out


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def summarize_fills(
    fills: list[LadderFill],
    total_markets: int,
    actual_by_ws: dict[int, set[str]],
    split_ws: set[int],
) -> dict[str, Any]:
    by_ws: dict[int, list[LadderFill]] = defaultdict(list)
    for f in fills:
        by_ws[f.ws].append(f)

    n_mkts = len(by_ws)
    cost = math.fsum(f.cost for f in fills)
    pnl = math.fsum(f.pnl for f in fills)
    shares = math.fsum(f.shares for f in fills)
    payout = math.fsum(f.shares * f.outcome for f in fills)

    daily: dict[int, float] = defaultdict(float)
    eq = peak = max_dd = 0.0
    mkt_wins = 0
    same_actual = 0
    for ws in sorted(by_ws):
        rows = sorted(by_ws[ws], key=lambda x: (x.ts_ms, -x.rung))
        first_side = rows[0].side
        if rows[0].outcome > 0.5:
            mkt_wins += 1
        if first_side in actual_by_ws.get(ws, set()):
            same_actual += 1
        m_pnl = math.fsum(r.pnl for r in rows)
        daily[ws // 86400] += m_pnl
        eq += m_pnl
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)

    top_days = sorted(daily.values(), reverse=True)
    ci_lo, ci_hi = wilson_ci(mkt_wins, n_mkts)
    actual_mkts = sum(1 for ws in split_ws if ws in actual_by_ws)

    return {
        "total_markets": total_markets,
        "filled_markets": n_mkts,
        "fill_rate_pct": round(100.0 * n_mkts / total_markets, 3) if total_markets else 0.0,
        "rungs_filled": len(fills),
        "shares": round(shares, 4),
        "avg_price": round(cost / shares, 4) if shares else 0.0,
        "cost_usdc": round(cost, 6),
        "pnl_usdc": round(pnl, 6),
        "roi_pct": round(100.0 * pnl / cost, 4) if cost else 0.0,
        "market_win_rate_pct": round(100.0 * mkt_wins / n_mkts, 3) if n_mkts else 0.0,
        "market_wr_wilson95_pct": [ci_lo, ci_hi],
        "share_win_rate_pct": round(100.0 * payout / shares, 3) if shares else 0.0,
        "pnl_ex_best_day_usdc": round(pnl - (top_days[0] if top_days else 0.0), 6),
        "pnl_ex_top3_days_usdc": round(pnl - math.fsum(top_days[:3]), 6),
        "max_drawdown_usdc": round(max_dd, 6),
        "active_days": len(daily),
        "actual_markets": actual_mkts,
        "actual_same_side_markets": same_actual,
        "actual_recall_pct": round(100.0 * same_actual / actual_mkts, 3) if actual_mkts else 0.0,
        "simulated_precision_pct": round(100.0 * same_actual / n_mkts, 3) if n_mkts else 0.0,
    }


def _load_actual_btc15m(
    activity: Path | None, markets: list[Any]
) -> tuple[dict[int, set[str]], dict[int, list[dict[str, Any]]]]:
    if activity is None:
        return {}, {}
    valid_ws = {m.ws for m in markets}
    sides: dict[int, set[str]] = defaultdict(set)
    rows_by_ws: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in json.loads(activity.read_text()):
        if row.get("type") != "TRADE" or row.get("side") != "BUY":
            continue
        slug = str(row.get("slug", ""))
        if not slug.startswith("btc-updown-15m-"):
            continue
        ws = int(slug.rsplit("-", 1)[1])
        if ws not in valid_ws:
            continue
        sides[ws].add(str(row["outcome"]))
        rows_by_ws[ws].append(row)
    return dict(sides), dict(rows_by_ws)


def _clob_lag_diagnostics(
    markets: list[Any],
    prints: dict[str, list[Any]],
    actual_rows: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    lags: list[float] = []
    clob_leads: list[float] = []
    for m in markets:
        rows = actual_rows.get(m.ws)
        if not rows:
            continue
        m_prints = prints.get(m.condition_id, [])
        for r in rows:
            act_ts = int(r["timestamp"])
            side = str(r["outcome"])
            p = round(float(r["price"]), 2)
            best_dt: float | None = None
            best_lead: float | None = None
            for pr in m_prints:
                ev = effective_sell_event(m, pr)
                if ev is None or ev[0] != side or ev[1] > p + 1e-6:
                    continue
                dt = act_ts - pr.ts_ms / 1000.0
                if -2.0 <= dt <= 10.0 and (best_dt is None or abs(dt - 2.0) < abs(best_dt - 2.0)):
                    best_dt = dt
                    best_lead = m.ws - pr.ts_ms / 1000.0
            if best_dt is not None and best_lead is not None:
                lags.append(best_dt)
                clob_leads.append(best_lead)
    lags.sort()
    clob_leads.sort()
    n = len(lags)
    if n == 0:
        return {"matched_fills": 0}
    return {
        "matched_fills": n,
        "activity_minus_clob_sec": {
            "p10": round(lags[int(0.10 * n)], 3),
            "p25": round(lags[int(0.25 * n)], 3),
            "p50": round(lags[int(0.50 * n)], 3),
            "p75": round(lags[int(0.75 * n)], 3),
            "p90": round(lags[int(0.90 * n)], 3),
        },
        "lowest_10_clob_leads_sec": [round(x, 2) for x in clob_leads[:10]],
    }


def _volume_capped_capacity(
    markets: list[Any],
    prints: dict[str, list[Any]],
    bounds: dict[str, int],
    *,
    levels: tuple[float, ...] = LADDER_5,
    start_lead_sec: int = DEFAULT_START_LEAD_SEC,
    cancel_lead_sec: int = DEFAULT_CANCEL_LEAD_SEC,
    queue_ahead: float = 100.0,
    max_volume_share: float = 0.25,
) -> list[dict[str, Any]]:
    """Estimate size scaling where each market's filled shares are also capped by
    max_volume_share * total eligible <=0.44 sweep volume in [start..cancel)."""
    rows_out = []
    for size_per_rung in (5.0, 10.0, 25.0, 50.0, 100.0):
        split_pnl = defaultdict(float)
        split_cost = defaultdict(float)
        filled_mkts = 0
        for m in markets:
            start_ms = (m.ws - start_lead_sec) * 1000
            end_ms = (m.ws - cancel_lead_sec) * 1000
            m_prints = prints.get(m.condition_id, [])
            # Compute raw waterfall fills first
            fills = replay_market_ladder(
                m,
                m_prints,
                levels=levels,
                shares_per_level=size_per_rung,
                start_lead_sec=start_lead_sec,
                cancel_lead_sec=cancel_lead_sec,
                queue_ahead=queue_ahead,
            )
            if not fills:
                continue
            side = fills[0].side
            elig_vol = 0.0
            for pr in m_prints:
                if start_ms <= pr.ts_ms < end_ms:
                    ev = effective_sell_event(m, pr)
                    if ev is not None and ev[0] == side and ev[1] <= levels[0] + 1e-9:
                        elig_vol += pr.size
            vol_cap = max(0.0, (elig_vol - queue_ahead) * max_volume_share)
            raw_sh = math.fsum(f.shares for f in fills)
            scale = min(1.0, vol_cap / raw_sh) if raw_sh > 0 else 0.0
            if scale <= 1e-9:
                continue
            filled_mkts += 1
            sp = (
                "train"
                if m.ws < bounds["validation"]
                else ("validation" if m.ws < bounds["test"] else "test")
            )
            split_cost[sp] += math.fsum(f.cost for f in fills) * scale
            split_pnl[sp] += math.fsum(f.pnl for f in fills) * scale
        tot_c = math.fsum(split_cost.values())
        tot_p = math.fsum(split_pnl.values())
        rows_out.append(
            {
                "shares_per_rung": size_per_rung,
                "max_volume_share": max_volume_share,
                "filled_markets": filled_mkts,
                "cost_usdc": round(tot_c, 2),
                "pnl_usdc": round(tot_p, 2),
                "roi_pct": round(100.0 * tot_p / tot_c, 2) if tot_c else 0.0,
                "train_pnl_usdc": round(split_pnl["train"], 2),
                "validation_pnl_usdc": round(split_pnl["validation"], 2),
                "test_pnl_usdc": round(split_pnl["test"], 2),
            }
        )
    return rows_out


def run(replication_dir: Path, out_dir: Path, activity: Path | None = None) -> dict[str, Any]:
    replication = load_replication()
    source = json.loads((replication_dir / "summary.json").read_text())
    markets = replication._read_markets(replication_dir / "markets.csv")
    archive = replication._validate_archive(replication_dir, markets)
    prints = replication._read_prints(replication_dir)
    bounds = source["method"]["split_boundaries"]
    actual_sides, actual_rows = _load_actual_btc15m(activity, markets)

    split_markets = {
        "train": [m for m in markets if m.ws < bounds["validation"]],
        "validation": [m for m in markets if bounds["validation"] <= m.ws < bounds["test"]],
        "test": [m for m in markets if m.ws >= bounds["test"]],
        "all": markets,
    }
    split_ws = {sp: {m.ws for m in ms} for sp, ms in split_markets.items()}

    scenarios = [
        ("5rung_T90_price_through", LADDER_5, 1800, 90, 0.0, True, True),
        ("4rung_T90_price_through", LADDER_4, 1800, 90, 0.0, True, True),
        ("5rung_T90_q0", LADDER_5, 1800, 90, 0.0, False, True),
        ("5rung_T90_q50", LADDER_5, 1800, 90, 50.0, False, True),
        ("5rung_T90_q100", LADDER_5, 1800, 90, 100.0, False, True),
        ("5rung_T90_q200", LADDER_5, 1800, 90, 200.0, False, True),
        ("5rung_T90_q500", LADDER_5, 1800, 90, 500.0, False, True),
        ("5rung_T90_q100_keep_opp", LADDER_5, 1800, 90, 100.0, False, False),
        ("4rung_T90_q100", LADDER_4, 1800, 90, 100.0, False, True),
        ("1rung_44c_T90_q100", LADDER_1, 1800, 90, 100.0, False, True),
        ("5rung_T120_q100", LADDER_5, 1800, 120, 100.0, False, True),
        ("5rung_T120_price_through", LADDER_5, 1800, 120, 0.0, True, True),
        ("5rung_T60_q100", LADDER_5, 1800, 60, 100.0, False, True),
        ("5rung_T0_q100_no_cancel", LADDER_5, 1800, 0, 100.0, False, True),
        ("5rung_start900_T90_q100", LADDER_5, 900, 90, 100.0, False, True),
        ("5rung_start600_T90_q100", LADDER_5, 600, 90, 100.0, False, True),
        ("5rung_start300_T90_q100", LADDER_5, 300, 90, 100.0, False, True),
    ]

    scenario_results: dict[str, Any] = {}
    canonical_fills: list[LadderFill] = []
    for name, levels, start_s, cancel_s, q, pt, copp in scenarios:
        all_fills: list[LadderFill] = []
        for m in markets:
            all_fills.extend(
                replay_market_ladder(
                    m,
                    prints.get(m.condition_id, []),
                    levels=levels,
                    shares_per_level=DEFAULT_SHARES,
                    start_lead_sec=start_s,
                    cancel_lead_sec=cancel_s,
                    queue_ahead=q,
                    price_through_only=pt,
                    cancel_opposite_on_fill=copp,
                )
            )
        if name == "5rung_T90_q100":
            canonical_fills = all_fills
        per_split = {}
        for sp in ("train", "validation", "test", "all"):
            sub = all_fills if sp == "all" else [f for f in all_fills if f.ws in split_ws[sp]]
            per_split[sp] = summarize_fills(sub, len(split_markets[sp]), actual_sides, split_ws[sp])
        scenario_results[name] = {
            "params": {
                "levels": levels,
                "start_lead_sec": start_s,
                "cancel_lead_sec": cancel_s,
                "queue_ahead": q,
                "price_through_only": pt,
                "cancel_opposite_on_fill": copp,
            },
            "splits": per_split,
        }

    # Monthly & per-rung breakdown for canonical 5rung_T90_q100
    monthly: dict[str, list[LadderFill]] = defaultdict(list)
    by_rung: dict[float, list[LadderFill]] = defaultdict(list)
    for f in canonical_fills:
        monthly[datetime.fromtimestamp(f.ws, UTC).strftime("%Y-%m")].append(f)
        by_rung[f.rung].append(f)

    monthly_summary = {}
    for ym in sorted(monthly):
        sub = monthly[ym]
        c = math.fsum(f.cost for f in sub)
        p = math.fsum(f.pnl for f in sub)
        sh = math.fsum(f.shares for f in sub)
        pay = math.fsum(f.shares * f.outcome for f in sub)
        monthly_summary[ym] = {
            "markets": len({f.ws for f in sub}),
            "rungs": len(sub),
            "share_win_rate_pct": round(100.0 * pay / sh, 2) if sh else 0.0,
            "avg_price": round(c / sh, 4) if sh else 0.0,
            "cost_usdc": round(c, 2),
            "pnl_usdc": round(p, 2),
            "roi_pct": round(100.0 * p / c, 2) if c else 0.0,
        }

    rung_summary = {}
    for lv in LADDER_5:
        sub = by_rung[lv]
        wins = sum(1 for f in sub if f.outcome > 0.5)
        c = math.fsum(f.cost for f in sub)
        p = math.fsum(f.pnl for f in sub)
        rung_summary[f"{lv:.2f}"] = {
            "fills": len(sub),
            "win_rate_pct": round(100.0 * wins / len(sub), 2) if sub else 0.0,
            "wilson95_pct": list(wilson_ci(wins, len(sub))),
            "cost_usdc": round(c, 2),
            "pnl_usdc": round(p, 2),
            "roi_pct": round(100.0 * p / c, 2) if c else 0.0,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "fills_5rung_T90_q100.csv").open("w", newline="") as handle:
        fields = list(LadderFill.__dataclass_fields__)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(f) for f in canonical_fills)

    report = {
        "method": {
            "markets": len(markets),
            "range": [markets[0].slug, markets[-1].slug],
            "archive": archive,
            "split_boundaries": bounds,
            "fill_model": (
                "price-time priority waterfall ladder; strict price-through guarantees fill "
                "at rung L when eff_price <= L - 0.005; exact-price prints consume only rung L "
                "queue (no cross-rung volume double-counting); hard cancel at ws - cancel_lead_sec"
            ),
        },
        "clob_lag_diagnostics": _clob_lag_diagnostics(markets, prints, actual_rows),
        "scenarios": scenario_results,
        "canonical_monthly": monthly_summary,
        "canonical_per_rung": rung_summary,
        "volume_capped_capacity_25pct": _volume_capped_capacity(
            markets, prints, bounds, max_volume_share=0.25
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--activity", type=Path)
    args = parser.parse_args()
    report = run(args.replication_dir, args.out_dir, args.activity)
    for key in (
        "5rung_T90_price_through",
        "5rung_T90_q0",
        "5rung_T90_q100",
        "5rung_T90_q500",
        "5rung_T0_q100_no_cancel",
    ):
        print(key, json.dumps(report["scenarios"][key]["splits"]["all"]))
    print("capacity_25pct:", json.dumps(report["volume_capped_capacity_25pct"], indent=2))


if __name__ == "__main__":
    main()
