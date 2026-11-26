"""Causal historical backtest engine for Tail Certainty Sweep (Baseline v1 vs Optimized v2).

Reuses production ``pricing``, ``execution``, and ``whitelist`` modules to guarantee
zero strategy/backtest drift:
- Real Polymarket Gamma v1 + v2 resolved markets + 10-minute CLOB ``prices-history``
- Real Binance 1-minute spot OHLCV (``data/{btc,eth,sol}_1m.parquet``) for causal
  trailing 24h / 7d realized hourly volatility and Student-t(df=4) barrier pricing
- Event-driven 60% capital-pool portfolio simulator with concurrent capital lockup
- Strict chronological 50/50 In-Sample vs Out-of-Sample walk-forward split
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_DIR, TailSweepConfig
from .execution import official_resolution_yes, polymarket_fee
from .pricing import (
    ASSET_VOL_FLOORS,
    evaluate_crypto_tail_safety,
    evaluate_price_stability,
    parse_crypto_contract,
)
from .scanner import (
    GAMMA_EVENTS_URL,
    _parse_float,
    _parse_iso_dt,
    _parse_json_list,
    extract_asset_ids,
)
from .whitelist import UserWhitelist, classify_market_source, parse_gamma_fee_schedule

DEFAULT_BACKTEST_CACHE = DEFAULT_DATA_DIR / "backtest_90d_cache.json"
DEFAULT_PARQUET_DIR = Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True, slots=True)
class BacktestVariant:
    """Named strategy parameter set evaluated in the causal backtest."""

    name: str
    config: TailSweepConfig
    half_spread: float = 0.002
    crypto_min_hours: float | None = None
    apply_v2_whitelist_clean: bool = True
    apply_event_cap: bool = True
    inject_synthetic_losses: int = 0


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    """Portfolio and trade-level performance summary."""

    trades: int
    wins: int
    losses: int
    win_rate: float
    wilson_95_low: float
    avg_trade_roi: float
    pool_roi: float
    annualized_pool_roi: float
    portfolio_roi: float
    max_drawdown: float
    profit_factor: float
    sharpe_daily: float
    total_pnl_usdc: float
    final_equity_usdc: float
    avg_hold_hours: float
    span_days: float
    skipped_budget: int
    by_category: dict[str, dict[str, float | int]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BacktestVariantResult:
    """Full-period + chronological IS/OOS walk-forward report for one variant."""

    name: str
    full: BacktestMetrics
    in_sample: BacktestMetrics
    out_of_sample: BacktestMetrics


@dataclass(frozen=True, slots=True)
class BacktestReport:
    """Complete comparative backtest report."""

    dataset_markets: int
    universe_markets: int
    date_start: str
    date_end: str
    split_date: str
    initial_equity_usdc: float
    pool_capital_usdc: float
    variants: tuple[BacktestVariantResult, ...]


def wilson_lower_bound(wins: int, total: int, z: float = 1.96) -> float:
    """Conservative 95% Wilson score lower bound for binomial win rate."""
    if total <= 0:
        return 0.0
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)


def load_spot_vol_db(
    parquet_dir: Path = DEFAULT_PARQUET_DIR,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load local 1m Binance spot parquet files into causal 10-min spot & realized-vol arrays."""
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sym in ("btc", "eth", "sol"):
        path = parquet_dir / f"{sym}_1m.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["open_time", "close"]).sort_values("open_time")
        df = df.set_index("open_time")
        c10 = df["close"].resample("10min").last().dropna()
        c60 = df["close"].resample("1h").last().dropna()
        r60 = np.log(c60 / c60.shift(1)).dropna()
        vol24 = r60.rolling(24, min_periods=12).std()
        vol168 = r60.rolling(168, min_periods=48).std()
        floor = ASSET_VOL_FLOORS.get(sym, 0.0095)
        vol24_10 = vol24.reindex(c10.index, method="ffill").fillna(floor)
        vol168_10 = vol168.reindex(c10.index, method="ffill").fillna(floor)
        ts_arr = (c10.index.astype("int64") // 10**9).to_numpy(dtype=np.int64)
        out[sym] = (
            ts_arr,
            c10.to_numpy(dtype=np.float64),
            vol24_10.to_numpy(dtype=np.float64),
            vol168_10.to_numpy(dtype=np.float64),
        )
    return out


def lookup_causal_spot_vol(
    spot_db: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    symbol: str,
    ts: int,
) -> tuple[float, float] | None:
    """Strictly causal lookup of ``(spot_price, conservative_sigma_h)`` at ``<= ts``."""
    entry = spot_db.get(symbol.lower())
    if entry is None:
        return None
    ts_arr, px_arr, v24_arr, v168_arr = entry
    idx = int(np.searchsorted(ts_arr, ts, side="right")) - 1
    if idx < 0 or abs(int(ts_arr[idx]) - ts) > 3600:
        return None
    floor = ASSET_VOL_FLOORS.get(symbol.lower(), 0.0095)
    sigma_h = max(float(v24_arr[idx]), float(v168_arr[idx]), floor)
    return (float(px_arr[idx]), sigma_h)


def _is_clean_macro_record(rec: dict[str, Any]) -> bool:
    if rec.get("category") != "macro_econ":
        return False
    if not rec.get("matched_domain"):
        return False
    text = f"{rec.get('event_title', '')} {rec.get('question', '')}".lower()
    return not any(
        kw in text for kw in ("hormuz", "ships transit", "ship transit", "vessel", "tanker")
    )


def simulate_variant_trades(
    records: list[dict[str, Any]],
    variant: BacktestVariant,
    spot_db: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    """Run strictly causal 10-minute bar-by-bar simulation for one strategy variant."""
    cfg = variant.config
    raw_trades: list[dict[str, Any]] = []

    for m in records:
        cat = str(m.get("category") or "")
        if cat not in cfg.categories:
            continue
        if variant.apply_v2_whitelist_clean and cat == "macro_econ":
            if not _is_clean_macro_record(m):
                continue

        parsed = (
            parse_crypto_contract(str(m.get("question") or ""))
            if cat == "crypto_expiry"
            else None
        )
        if cfg.enable_crypto_spot_model and cat == "crypto_expiry" and parsed is None:
            continue

        end_ts = int(m["end_ts"])
        hist = sorted(m.get("yes_history") or [], key=lambda x: x["t"])
        if len(hist) < 3:
            continue
        fee_r = float(m.get("fee_rate", 0.0))
        fee_e = int(m.get("fee_exponent", 1))
        if fee_r > cfg.max_fee_rate + 1e-12:
            continue

        min_h = (
            variant.crypto_min_hours
            if (variant.crypto_min_hours is not None and cat == "crypto_expiry")
            else cfg.min_hours_to_expiry
        )
        min_px = cfg.macro_min_price if cat == "macro_econ" else cfg.min_price

        for idx, pt in enumerate(hist):
            t_now = int(pt["t"])
            rem_h = (end_ts - t_now) / 3600.0
            if not (min_h < rem_h < cfg.max_hours_to_expiry):
                continue

            yp = float(pt["p"])
            entered = False
            for side, mid_p in (("YES", yp), ("NO", 1.0 - yp)):
                ask = min(0.999, mid_p + variant.half_spread)
                bid = max(0.001, mid_p - variant.half_spread)
                if not (
                    min_px - 1e-12 <= bid <= cfg.max_price + 1e-12
                    and min_px - 1e-12 <= ask <= cfg.max_price + 1e-12
                ):
                    continue

                fee = polymarket_fee(ask, fee_r, fee_e)
                unit_cost = ask + fee
                if 1.0 - unit_cost < cfg.min_net_profit - 1e-12:
                    continue

                # Causal stability filter (uses only hist[:idx+1])
                if cfg.enable_stability_filter:
                    stab = evaluate_price_stability(
                        hist[: idx + 1],
                        now_ts=t_now,
                        lookback_hours=cfg.stability_lookback_hours,
                        max_range=cfg.max_stability_range,
                        min_dwell_hours=cfg.min_dwell_hours,
                        dwell_floor=min_px - 0.005,
                        invert_price=(side == "NO"),
                    )
                    if not stab.allowed:
                        continue

                z_val = 99.0
                p_fair = 1.0
                if cfg.enable_crypto_spot_model and parsed is not None:
                    sv = lookup_causal_spot_vol(spot_db, parsed.symbol, t_now)
                    if sv is None:
                        continue
                    verdict = evaluate_crypto_tail_safety(
                        parsed,
                        side=side,
                        spot=sv[0],
                        sigma_h=sv[1],
                        hours_to_expiry=rem_h,
                        unit_cost=unit_cost,
                        min_z_european=cfg.min_crypto_z_european,
                        min_z_barrier=cfg.min_crypto_z_barrier,
                        min_fair_prob=cfg.min_model_fair_prob,
                        min_model_edge=cfg.min_model_edge,
                    )
                    if not verdict.allowed:
                        continue
                    z_val = verdict.z_safety
                    p_fair = verdict.p_fair

                won = bool(m["resolved_yes"]) if side == "YES" else (not bool(m["resolved_yes"]))
                roi = ((1.0 - unit_cost) if won else (-unit_cost)) / unit_cost
                raw_trades.append(
                    {
                        "slug": str(m.get("slug") or ""),
                        "event_slug": str(m.get("event_slug") or m.get("slug") or ""),
                        "question": str(m.get("question") or ""),
                        "category": cat,
                        "side": side,
                        "entry_ts": t_now,
                        "end_ts": end_ts,
                        "rem_h": rem_h,
                        "ask": ask,
                        "unit_cost": unit_cost,
                        "z_safety": z_val,
                        "p_fair": p_fair,
                        "won": won,
                        "roi": roi,
                    }
                )
                entered = True
                break
            if entered:
                break

    raw_trades.sort(key=lambda x: (x["entry_ts"], -x["p_fair"], x["unit_cost"]))
    if not variant.apply_event_cap:
        return raw_trades

    ev_counts: Counter[str] = Counter()
    capped: list[dict[str, Any]] = []
    for trade in raw_trades:
        ev = trade["event_slug"]
        if ev_counts[ev] >= cfg.max_positions_per_event:
            continue
        ev_counts[ev] += 1
        capped.append(trade)
    return capped


def simulate_portfolio_metrics(
    trades: list[dict[str, Any]],
    *,
    config: TailSweepConfig,
    initial_equity_usdc: float = 10000.0,
    inject_synthetic_losses: int = 0,
) -> BacktestMetrics:
    """Simulate 60% capital-pool execution with concurrent lockup & drawdown tracking."""
    if not trades:
        return BacktestMetrics(
            trades=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            wilson_95_low=0.0,
            avg_trade_roi=0.0,
            pool_roi=0.0,
            annualized_pool_roi=0.0,
            portfolio_roi=0.0,
            max_drawdown=0.0,
            profit_factor=0.0,
            sharpe_daily=0.0,
            total_pnl_usdc=0.0,
            final_equity_usdc=initial_equity_usdc,
            avg_hold_hours=0.0,
            span_days=0.0,
            skipped_budget=0,
            by_category={},
        )

    ordered = [dict(t) for t in sorted(trades, key=lambda x: x["entry_ts"])]
    # Optional stress test: flip N mid-period wins into total -100% black-swan losses
    if inject_synthetic_losses > 0 and ordered:
        step = max(1, len(ordered) // (inject_synthetic_losses + 1))
        flipped = 0
        for k in range(1, inject_synthetic_losses + 1):
            idx = min(len(ordered) - 1, k * step)
            if ordered[idx]["won"]:
                ordered[idx]["won"] = False
                ordered[idx]["roi"] = -1.0
                flipped += 1
            if flipped >= inject_synthetic_losses:
                break

    eq = initial_equity_usdc
    open_positions: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []
    skipped_budget = 0
    curve: list[tuple[int, float]] = [(ordered[0]["entry_ts"], eq)]

    def _settle_due(now_ts: int) -> None:
        nonlocal eq, open_positions
        due = sorted(
            [p for p in open_positions if p["end_ts"] <= now_ts],
            key=lambda x: x["end_ts"],
        )
        open_positions = [p for p in open_positions if p["end_ts"] > now_ts]
        for pos in due:
            eq += pos["pnl_usdc"]
            curve.append((pos["end_ts"], eq))

    for t in ordered:
        _settle_due(t["entry_ts"])
        pool_cap = eq * config.capital_allocation_pct
        open_exp = sum(p["stake"] for p in open_positions)
        pool_rem = max(0.0, pool_cap - open_exp)
        single_cap = pool_cap * config.max_single_market_pct
        stake = min(pool_rem, single_cap)
        if stake < 10.0:
            skipped_budget += 1
            continue
        pos = {**t, "stake": stake, "pnl_usdc": stake * t["roi"]}
        open_positions.append(pos)
        executed.append(pos)

    if open_positions:
        _settle_due(max(p["end_ts"] for p in open_positions) + 1)

    if not executed:
        return BacktestMetrics(
            trades=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            wilson_95_low=0.0,
            avg_trade_roi=0.0,
            pool_roi=0.0,
            annualized_pool_roi=0.0,
            portfolio_roi=0.0,
            max_drawdown=0.0,
            profit_factor=0.0,
            sharpe_daily=0.0,
            total_pnl_usdc=0.0,
            final_equity_usdc=initial_equity_usdc,
            avg_hold_hours=0.0,
            span_days=0.0,
            skipped_budget=skipped_budget,
            by_category={},
        )

    wins = sum(1 for x in executed if x["won"])
    losses = len(executed) - wins
    gross_win = sum(x["pnl_usdc"] for x in executed if x["pnl_usdc"] > 0)
    gross_loss = abs(sum(x["pnl_usdc"] for x in executed if x["pnl_usdc"] < 0))
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else float("inf")

    peak = initial_equity_usdc
    max_dd = 0.0
    for _, v in curve:
        peak = max(peak, v)
        if peak > 0:
            max_dd = max(max_dd, (peak - v) / peak)

    span_days = max(
        1.0,
        (max(x["end_ts"] for x in executed) - min(x["entry_ts"] for x in executed)) / 86400.0,
    )
    total_pnl = eq - initial_equity_usdc
    pool_base = initial_equity_usdc * config.capital_allocation_pct
    pool_roi = total_pnl / pool_base
    port_roi = total_pnl / initial_equity_usdc
    ann_pool_roi = pool_roi * (365.0 / span_days)
    avg_roi = sum(x["roi"] for x in executed) / len(executed)
    avg_hold = sum(x["rem_h"] for x in executed) / len(executed)

    daily_ret: dict[str, float] = defaultdict(float)
    for x in executed:
        day = datetime.fromtimestamp(x["end_ts"], UTC).strftime("%Y-%m-%d")
        daily_ret[day] += x["pnl_usdc"] / pool_base
    dr = list(daily_ret.values())
    if len(dr) >= 3:
        std_d = float(np.std(dr, ddof=1))
        sharpe = (float(np.mean(dr)) / std_d * math.sqrt(252.0)) if std_d > 1e-12 else float("inf")
    else:
        sharpe = 0.0

    by_cat_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in executed:
        by_cat_raw[x["category"]].append(x)
    by_cat: dict[str, dict[str, float | int]] = {}
    for cat, items in sorted(by_cat_raw.items()):
        cw = sum(1 for x in items if x["won"])
        by_cat[cat] = {
            "trades": len(items),
            "wins": cw,
            "losses": len(items) - cw,
            "win_rate": round(cw / len(items), 6),
            "avg_roi": round(sum(x["roi"] for x in items) / len(items), 6),
            "pnl_usdc": round(sum(x["pnl_usdc"] for x in items), 2),
        }

    return BacktestMetrics(
        trades=len(executed),
        wins=wins,
        losses=losses,
        win_rate=wins / len(executed),
        wilson_95_low=wilson_lower_bound(wins, len(executed)),
        avg_trade_roi=avg_roi,
        pool_roi=pool_roi,
        annualized_pool_roi=ann_pool_roi,
        portfolio_roi=port_roi,
        max_drawdown=max_dd,
        profit_factor=pf,
        sharpe_daily=sharpe,
        total_pnl_usdc=total_pnl,
        final_equity_usdc=eq,
        avg_hold_hours=avg_hold,
        span_days=span_days,
        skipped_budget=skipped_budget,
        by_category=by_cat,
    )


def default_comparison_variants() -> list[BacktestVariant]:
    """Build standard Baseline v1 vs Optimized v2 vs Stress-Test variant suite."""
    baseline_cfg = TailSweepConfig(
        max_single_market_pct=0.20,
        macro_min_price=0.950,
        enable_stability_filter=False,
        enable_crypto_spot_model=False,
    )
    opt_v2_cfg = TailSweepConfig()  # Strict 6h-72h, 95c-98.5c, v2 defaults
    return [
        BacktestVariant(
            name="Baseline v1 (原规则 6-72h, 无稳定度/现货模型)",
            config=baseline_cfg,
            half_spread=0.002,
            apply_v2_whitelist_clean=False,
            apply_event_cap=False,
        ),
        BacktestVariant(
            name="Optimized v2 (严格 6-72h, 95-98.5¢ 生产默认)",
            config=opt_v2_cfg,
            half_spread=0.002,
        ),
        BacktestVariant(
            name="Optimized v2+ (加密放宽至 2-72h, 宏观 6-72h)",
            config=opt_v2_cfg,
            half_spread=0.002,
            crypto_min_hours=2.0,
        ),
        BacktestVariant(
            name="v2 压力测试 (2x滑点0.8¢ + 注入1笔黑天鹅全损)",
            config=opt_v2_cfg,
            half_spread=0.004,
            inject_synthetic_losses=1,
        ),
    ]


def run_tail_sweep_backtest(
    records: list[dict[str, Any]],
    *,
    spot_db: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    variants: list[BacktestVariant] | None = None,
    initial_equity_usdc: float = 10000.0,
    parquet_dir: Path = DEFAULT_PARQUET_DIR,
) -> BacktestReport:
    """Run full-period and 50/50 chronological IS/OOS walk-forward backtest."""
    db = spot_db if spot_db is not None else load_spot_vol_db(parquet_dir)
    universe = sorted(
        [r for r in records if r.get("category") in ("crypto_expiry", "macro_econ")],
        key=lambda x: int(x["end_ts"]),
    )
    if not universe:
        raise ValueError("历史数据集中没有可用的 crypto_expiry / macro_econ 已结算市场")

    mid = len(universe) // 2
    is_slice = universe[:mid]
    oos_slice = universe[mid:]

    date_start = datetime.fromtimestamp(int(universe[0]["end_ts"]), UTC).strftime("%Y-%m-%d")
    date_end = datetime.fromtimestamp(int(universe[-1]["end_ts"]), UTC).strftime("%Y-%m-%d")
    split_date = datetime.fromtimestamp(int(universe[mid]["end_ts"]), UTC).strftime("%Y-%m-%d")

    var_list = variants or default_comparison_variants()
    results: list[BacktestVariantResult] = []
    for var in var_list:
        full_t = simulate_variant_trades(universe, var, db)
        is_t = simulate_variant_trades(is_slice, var, db)
        oos_t = simulate_variant_trades(oos_slice, var, db)
        results.append(
            BacktestVariantResult(
                name=var.name,
                full=simulate_portfolio_metrics(
                    full_t,
                    config=var.config,
                    initial_equity_usdc=initial_equity_usdc,
                    inject_synthetic_losses=var.inject_synthetic_losses,
                ),
                in_sample=simulate_portfolio_metrics(
                    is_t,
                    config=var.config,
                    initial_equity_usdc=initial_equity_usdc,
                    inject_synthetic_losses=var.inject_synthetic_losses,
                ),
                out_of_sample=simulate_portfolio_metrics(
                    oos_t,
                    config=var.config,
                    initial_equity_usdc=initial_equity_usdc,
                    inject_synthetic_losses=var.inject_synthetic_losses,
                ),
            )
        )

    pool_cap = initial_equity_usdc * (
        var_list[0].config.capital_allocation_pct if var_list else 0.6
    )
    return BacktestReport(
        dataset_markets=len(records),
        universe_markets=len(universe),
        date_start=date_start,
        date_end=date_end,
        split_date=split_date,
        initial_equity_usdc=initial_equity_usdc,
        pool_capital_usdc=pool_cap,
        variants=tuple(results),
    )


def fetch_historical_dataset(
    *,
    cache_path: Path = DEFAULT_BACKTEST_CACHE,
    days: int = 90,
    max_markets: int = 1200,
) -> list[dict[str, Any]]:
    """Fetch resolved Polymarket v1+v2 low-fee markets & 10m CLOB histories and cache to JSON."""
    now = datetime.now(UTC)
    end_max = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_min = (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _fetch_page(
        ver: str, page: int, order: str, tag_slug: str | None
    ) -> list[tuple[str, dict[str, Any]]]:
        params: dict[str, Any] = {
            "closed": "true",
            "limit": 100,
            "offset": page * 100,
            "end_date_min": end_min,
            "end_date_max": end_max,
            "order": order,
            "ascending": "false",
        }
        if ver == "v2":
            params["version"] = "v2"
        if tag_slug:
            params["tag_slug"] = tag_slug
        for attempt in range(3):
            try:
                with httpx.Client(timeout=20.0) as http:
                    resp = http.get(GAMMA_EVENTS_URL, params=params)
                    if resp.status_code == 429:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    batch = resp.json()
                if isinstance(batch, list):
                    return [(ver, ev) for ev in batch if isinstance(ev, dict)]
                return []
            except Exception:
                time.sleep(0.4 * (attempt + 1))
        return []

    jobs: list[tuple[str, int, str, str | None]] = []
    for ver in ("v1", "v2"):
        for page in range(8):
            jobs.append((ver, page, "volume", None))
    for tag in ("crypto-prices", "bitcoin", "ethereum", "solana", "economy", "fed"):
        for page in range(6):
            jobs.append(("v1", page, "endDate", tag))
        for page in range(2):
            jobs.append(("v2", page, "endDate", tag))

    events: list[tuple[str, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_fetch_page, v, p, o, t) for v, p, o, t in jobs]
        for fut in as_completed(futs):
            events.extend(fut.result())

    wl = UserWhitelist()
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for ver, ev in events:
        ev_slug = str(ev.get("slug") or "")
        ev_title = str(ev.get("title") or "")
        tags = [
            str(t.get("slug") or t.get("label") or "")
            for t in (ev.get("tags") or [])
            if isinstance(t, dict)
        ]
        for m in ev.get("markets") or []:
            if not isinstance(m, dict):
                continue
            cid = str(m.get("conditionId") or m.get("id") or "")
            if not cid or cid in seen:
                continue
            seen.add(cid)

            op = _parse_json_list(m.get("outcomePrices"))
            if len(op) < 2:
                continue
            res = official_resolution_yes(
                closed=bool(m.get("closed")),
                yes_price=_parse_float(op[0]),
                no_price=_parse_float(op[1]),
                resolution_status=m.get("resolutionStatus"),
                uma_status=m.get("umaResolutionStatus"),
            )
            if res is None:
                continue
            fee_r, fee_e, _ = parse_gamma_fee_schedule(m)
            if fee_r is None or fee_e is None or fee_r > 0.02:
                continue
            vol = _parse_float(m.get("volumeNum") or m.get("volume")) or 0.0
            if vol < 1500.0:
                continue
            end_dt = _parse_iso_dt(m.get("endDate") or ev.get("endDate"))
            if end_dt is None:
                continue
            start_dt = _parse_iso_dt(
                m.get("startDate") or m.get("createdAt") or ev.get("startDate")
            )
            if start_dt is not None and (end_dt - start_dt).total_seconds() < 8 * 3600:
                continue
            verdict = classify_market_source(
                event_slug=ev_slug,
                market_slug=str(m.get("slug") or ""),
                event_title=ev_title,
                question=str(m.get("question") or ""),
                description=str(m.get("description") or ""),
                resolution_source=m.get("resolutionSource") or ev.get("resolutionSource"),
                uma_status=m.get("umaResolutionStatus"),
                tags=tags,
                allowed_categories=("macro_econ", "crypto_expiry"),
                user_whitelist=wl,
                require_resolution_source=True,
            )
            if not verdict.allowed:
                continue
            aids = extract_asset_ids(m)
            if len(aids) < 2:
                continue
            candidates.append(
                {
                    "version": ver,
                    "condition_id": cid,
                    "slug": str(m.get("slug") or ""),
                    "event_slug": ev_slug,
                    "event_title": ev_title,
                    "question": str(m.get("question") or ""),
                    "category": verdict.category,
                    "matched_domain": verdict.matched_domain,
                    "fee_rate": fee_r,
                    "fee_exponent": fee_e,
                    "volume": vol,
                    "end_ts": int(end_dt.timestamp()),
                    "end_iso": end_dt.isoformat(),
                    "resolved_yes": bool(res),
                    "yes_token": aids[0],
                    "no_token": aids[1],
                }
            )

    rng = random.Random(42)
    rng.shuffle(candidates)
    selected = candidates[:max_markets]

    limits = httpx.Limits(max_connections=10, max_keepalive_connections=10)
    records: list[dict[str, Any]] = []
    with httpx.Client(timeout=15.0, limits=limits) as http:

        def _fetch_hist(item: dict[str, Any]) -> dict[str, Any] | None:
            end_ts = item["end_ts"]
            start_ts = end_ts - 84 * 3600
            for attempt in range(3):
                try:
                    r = http.get(
                        "https://clob.polymarket.com/prices-history",
                        params={
                            "market": item["yes_token"],
                            "startTs": start_ts,
                            "endTs": end_ts,
                            "fidelity": 10,
                        },
                    )
                    if r.status_code == 200:
                        hist = (r.json() or {}).get("history") or []
                        if isinstance(hist, list) and hist:
                            item["yes_history"] = hist
                            return item
                        return None
                    if r.status_code == 429:
                        time.sleep(0.8 * (attempt + 1))
                        continue
                    return None
                except Exception:
                    time.sleep(0.3 * (attempt + 1))
            return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_fetch_hist, m) for m in selected]
            for fut in as_completed(futs):
                row = fut.result()
                if row is not None:
                    records.append(row)

    records.sort(key=lambda x: x["end_ts"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return records
