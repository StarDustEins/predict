"""Almach 严格因果订单簿回放器（基于 ``data/live_series/*.sqlite3``）。

回放原则：
1. 严格按 ``ts`` 因果顺序推进，不读取未来价格或外部补充 K 线。
2. Maker 买单仅在 ``ts >= posted_ts + maker_latency_sec`` 且盘口真实穿透
   （``ask <= limit_px`` 或 ``bid < limit_px``）时判定成交（支持 ``touch`` 敏感度模式）。
3. Taker 买单在 ``ts >= trigger_ts + taker_latency_sec`` 走真实卖盘五档深度计算 VWAP，
   并扣除精确的 Polymarket 抛物线手续费 ``polymarket_fee(px, fee_rate)``。
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .config import AlmachConfig
from .engine import AlmachTick, AlmachWindowEngine, FillEvent, MergeEvent, Side, WindowSummary

FillMode = Literal["strict", "touch"]
TapeSource = Literal["auto", "decision_tape", "market_ticks"]


def _parse_ladder(raw: str | None) -> tuple[tuple[float, float], ...]:
    if not raw:
        return ()
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return ()
    out: list[tuple[float, float]] = []
    for row in items:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            px, sz = float(row[0]), float(row[1])
            if px > 0 and sz > 0:
                out.append((px, sz))
    return tuple(out)


def _walk_asks(
    asks: tuple[tuple[float, float], ...],
    fallback_ask: float | None,
    shares_needed: float,
    max_price: float,
) -> tuple[float, float] | None:
    """按卖盘深度走簿，返回 ``(vwap, filled_shares)``。"""
    if shares_needed <= 0:
        return None
    if not asks:
        if fallback_ask is None or fallback_ask > max_price + 1e-9:
            return None
        return (fallback_ask, shares_needed)

    rem = shares_needed
    cost = 0.0
    filled = 0.0
    for px, sz in sorted(asks, key=lambda x: x[0]):
        if px > max_price + 1e-9:
            break
        take = min(rem, sz)
        cost += take * px
        filled += take
        rem -= take
        if rem <= 1e-9:
            break
    if filled < 1.0:
        return None
    return (cost / filled, filled)


@dataclass
class _PendingTaker:
    trigger_ts: float
    eligible_ts: float
    expire_ts: float
    side: Side
    ask_t0: float
    shares: float
    tag: Literal["mom_taker", "flip_taker"]
    fair_prob: float
    ev: float


@dataclass(frozen=True)
class ReplayResult:
    db_path: str
    fill_mode: FillMode
    config: AlmachConfig
    windows: list[WindowSummary]
    fills: list[FillEvent]
    merges: list[MergeEvent]
    summary: dict[str, Any]


def _check_maker_fill(
    *,
    tick: AlmachTick,
    side: Side,
    limit_px: float,
    posted_ts: float,
    eligible_ts: float,
    fill_mode: FillMode,
) -> bool:
    if tick.ts < eligible_ts:
        return False
    bid = tick.yes_bid if side == "UP" else tick.no_bid
    ask = tick.yes_ask if side == "UP" else tick.no_ask
    # 严格穿透：对手卖一 <= 我们的买单价，或买一跌破我们的挂单价（说明队列被击穿）
    if ask is not None and ask <= limit_px + 1e-9:
        return True
    if bid is not None and bid < limit_px - 1e-9:
        return True
    if fill_mode == "touch":
        # 温和模式：在买一位置静置 >= 3s 且买卖价差仅 1 tick 时，近似认为被动排队成交
        if (
            bid is not None
            and ask is not None
            and abs(bid - limit_px) <= 1e-9
            and (ask - bid) <= 0.0105
            and (tick.ts - posted_ts) >= 3.0
        ):
            return True
    return False


def _summarize_replay(
    windows: list[WindowSummary],
    fills: list[FillEvent],
    merges: list[MergeEvent],
    win_outcomes: dict[str, bool],
) -> dict[str, Any]:
    traded = [w for w in windows if w.fills_count > 0]
    total_pnl = sum(w.net_pnl_usdc for w in traded)
    total_spent = sum(w.total_usdc_spent for w in traded)
    total_fees = sum(w.total_fees_usdc for w in traded)
    total_rebates = sum(w.total_rebates_usdc for w in traded)
    total_recycled = sum(w.recycled_usdc for w in traded)
    total_merged_pnl = sum(w.merged_pnl_usdc for w in traded)
    total_settle_pnl = sum(w.settlement_pnl_usdc for w in traded)
    peak_win_cap = max((w.peak_capital_usdc for w in traded), default=0.0)
    avg_peak_cap = sum(w.peak_capital_usdc for w in traded) / len(traded) if traded else 0.0

    # 窗口序列回撤与简易夏普
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    pnls = [w.net_pnl_usdc for w in traded]
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        max_dd = min(max_dd, cum - peak)

    win_rate = sum(1 for p in pnls if p > 0) / len(pnls) if pnls else 0.0
    mean_pnl = sum(pnls) / len(pnls) if pnls else 0.0
    if len(pnls) >= 2:
        var = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
        std = math.sqrt(var)
        per_win_sharpe = mean_pnl / std if std > 1e-9 else 0.0
    else:
        per_win_sharpe = 0.0

    # 按市场 (symbol, horizon_min) 分组
    by_market: dict[str, dict[str, Any]] = {}
    mk_groups: dict[str, list[WindowSummary]] = defaultdict(list)
    for w in traded:
        mk_groups[f"{w.symbol}_{w.horizon_min}m"].append(w)
    for mk, grp in sorted(mk_groups.items()):
        spent = sum(x.total_usdc_spent for x in grp)
        pnl = sum(x.net_pnl_usdc for x in grp)
        by_market[mk] = {
            "windows": len(grp),
            "dual_pct": round(sum(1 for x in grp if x.dual_sided) / len(grp) * 100, 1),
            "fills": sum(x.fills_count for x in grp),
            "merges": sum(x.merges_count for x in grp),
            "spent_usd": round(spent, 2),
            "net_pnl": round(pnl, 2),
            "roi_pct": round(pnl / spent * 100, 2) if spent > 0 else 0.0,
            "win_rate_pct": round(sum(1 for x in grp if x.net_pnl_usdc > 0) / len(grp) * 100, 1),
        }

    # 按成交角色与 tag 无偏分解
    by_tag: dict[str, dict[str, Any]] = {}
    tag_groups: dict[str, list[FillEvent]] = defaultdict(list)
    for f in fills:
        tag_groups[f"{f.role}:{f.tag}"].append(f)
    for key, grp in sorted(tag_groups.items()):
        sh = sum(x.shares for x in grp)
        usdc = sum(x.usdc_cost for x in grp)
        fees = sum(x.fee_usdc for x in grp)
        gross = 0.0
        for x in grp:
            up_won = win_outcomes.get(x.slug)
            if up_won is not None:
                won = 1.0 if ((x.side == "UP") == up_won) else 0.0
                gross += x.shares * (won - x.price)
        net = gross - fees + sum(x.rebate_usdc for x in grp)
        vwap = usdc / sh * 100 if sh > 0 else 0.0
        w_wr = (gross + usdc) / sh * 100 if sh > 0 else 0.0
        by_tag[key] = {
            "fills": len(grp),
            "shares": round(sh, 1),
            "usdc": round(usdc, 2),
            "vwap_c": round(vwap, 2),
            "w_wr_pct": round(w_wr, 2),
            "edge_pp": round(w_wr - vwap, 2),
            "fees": round(fees, 2),
            "net_pnl": round(net, 2),
        }

    # 按 UTC 小时汇总（以窗口首笔成交时间归属）
    by_utc_hour: dict[str, dict[str, Any]] = {}
    hr_groups: dict[int, list[WindowSummary]] = defaultdict(list)
    first_fill_ts: dict[str, float] = {}
    for f in fills:
        if f.slug not in first_fill_ts or f.ts < first_fill_ts[f.slug]:
            first_fill_ts[f.slug] = f.ts
    for w in traded:
        ts0 = first_fill_ts.get(w.slug)
        if ts0 is not None:
            hr_groups[int((ts0 // 3600) % 24)].append(w)
    for hr in sorted(hr_groups):
        grp = hr_groups[hr]
        spent = sum(x.total_usdc_spent for x in grp)
        pnl = sum(x.net_pnl_usdc for x in grp)
        by_utc_hour[f"{hr:02d}"] = {
            "windows": len(grp),
            "spent_usd": round(spent, 2),
            "net_pnl": round(pnl, 2),
            "roi_pct": round(pnl / spent * 100, 2) if spent > 0 else 0.0,
        }

    maker_cnt = sum(1 for f in fills if f.role == "MAKER")
    taker_cnt = sum(1 for f in fills if f.role == "TAKER")
    maker_usdc = sum(f.usdc_cost for f in fills if f.role == "MAKER")
    return {
        "total_windows_seen": len(windows),
        "traded_windows": len(traded),
        "coverage_pct": round(len(traded) / len(windows) * 100, 1) if windows else 0.0,
        "dual_sided_pct": (
            round(sum(1 for w in traded if w.dual_sided) / len(traded) * 100, 1) if traded else 0.0
        ),
        "total_fills": len(fills),
        "maker_fills": maker_cnt,
        "taker_fills": taker_cnt,
        "maker_fill_pct": round(maker_cnt / len(fills) * 100, 1) if fills else 0.0,
        "maker_usdc_pct": round(maker_usdc / total_spent * 100, 1) if total_spent > 0 else 0.0,
        "total_merges": len(merges),
        "recycled_usdc": round(total_recycled, 2),
        "total_spent_usdc": round(total_spent, 2),
        "peak_window_capital_usdc": round(peak_win_cap, 2),
        "avg_window_peak_capital_usdc": round(avg_peak_cap, 2),
        "total_fees_usdc": round(total_fees, 2),
        "total_rebates_usdc": round(total_rebates, 2),
        "effective_fee_rate_pct": (
            round(total_fees / total_spent * 100, 3) if total_spent > 0 else 0.0
        ),
        "merged_pnl_usdc": round(total_merged_pnl, 2),
        "settlement_pnl_usdc": round(total_settle_pnl, 2),
        "net_pnl_usdc": round(total_pnl, 2),
        "roi_pct": round(total_pnl / total_spent * 100, 2) if total_spent > 0 else 0.0,
        "win_rate_pct": round(win_rate * 100, 1),
        "mean_pnl_per_window": round(mean_pnl, 2),
        "max_drawdown_usdc": round(max_dd, 2),
        "per_window_sharpe": round(per_win_sharpe, 3),
        "by_market": by_market,
        "by_tag": by_tag,
        "by_utc_hour": by_utc_hour,
    }


def _symbol_active_net_delta(
    engines: dict[str, AlmachWindowEngine],
    end_epochs: dict[str, float],
    symbol: str,
    now_ts: float,
) -> float:
    total = 0.0
    for slug, eng in engines.items():
        if eng.symbol != symbol:
            continue
        end_ts = end_epochs.get(slug)
        if end_ts is not None and now_ts >= end_ts:
            continue
        total += eng.net_delta_usd
    return total


def replay_live_series(
    db_path: Path | str,
    config: AlmachConfig | None = None,
    *,
    symbols: set[str] | None = None,
    horizons: set[int] | None = None,
    fill_mode: FillMode = "strict",
    taker_slip_cap: float = 0.02,
    source: TapeSource = "auto",
) -> ReplayResult:
    """在本地 ``live_series`` SQLite 真实盘口录像上严格因果回放 Almach 策略。

    ``source="auto"`` 默认优先回放高精度 ``decision_tape``；若仅含 ``market_ticks``
    （如 24 小时录像）或显式指定 ``source="market_ticks"``，则从 ``market_ticks``
    按严格因果顺序构建切片并实时滚动计算 ``ret3_bps``。
    """
    cfg = config or AlmachConfig()
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 live_series 数据库: {path}")

    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        win_cols = {row[1] for row in con.execute("PRAGMA table_info(windows)").fetchall()}
        extra_win_cols = []
        if "spot_open" in win_cols:
            extra_win_cols.append("spot_open")
        if "taker_fee_rate" in win_cols:
            extra_win_cols.append("taker_fee_rate")
        if "end_epoch" in win_cols:
            extra_win_cols.append("end_epoch")
        sel_cols = ", ".join(["slug", "symbol", "horizon_min", "up_won", *extra_win_cols])
        win_rows = con.execute(
            f"SELECT {sel_cols} FROM windows WHERE up_won IS NOT NULL"
        ).fetchall()
        win_outcomes: dict[str, bool] = {}
        win_spot_open: dict[str, float] = {}
        win_fee_rate: dict[str, float] = {}
        win_end_epoch: dict[str, float] = {}
        for r in win_rows:
            sym = str(r["symbol"]).upper()
            hor = int(r["horizon_min"])
            if symbols and sym not in symbols:
                continue
            if horizons and hor not in horizons:
                continue
            slug = str(r["slug"])
            win_outcomes[slug] = bool(int(r["up_won"]) == 1)
            if "spot_open" in win_cols and r["spot_open"] is not None:
                win_spot_open[slug] = float(r["spot_open"])
            if "taker_fee_rate" in win_cols and r["taker_fee_rate"] is not None:
                win_fee_rate[slug] = float(r["taker_fee_rate"])
            if "end_epoch" in win_cols and r["end_epoch"] is not None:
                win_end_epoch[slug] = float(r["end_epoch"])

        use_source: Literal["decision_tape", "market_ticks"]
        if source == "auto":
            has_dt = (
                "decision_tape" in tables
                and con.execute("SELECT COUNT(*) FROM decision_tape").fetchone()[0] > 0
            )
            use_source = "decision_tape" if has_dt else "market_ticks"
        else:
            use_source = source

        if use_source == "decision_tape":
            tape_cols = {
                row[1] for row in con.execute("PRAGMA table_info(decision_tape)").fetchall()
            }
            p_model_expr = (
                "COALESCE(p_entry, p_model) AS p_model" if "p_entry" in tape_cols else "p_model"
            )
            tbi_expr = "btc_tbi_15s" if "btc_tbi_15s" in tape_cols else "0.0 AS btc_tbi_15s"
            tape_rows = con.execute(
                f"""
                SELECT ts, slug, symbol, horizon_min, secs_to_end, spot_now, spot_open,
                       p_bs, {p_model_expr}, yes_bid, yes_ask, no_bid, no_ask,
                       yes_asks, no_asks, ret3_bps, d_slope_5s, {tbi_expr}, fee_rate
                FROM decision_tape
                ORDER BY ts ASC, id ASC
                """
            ).fetchall()
        else:
            mt_cols = {
                row[1] for row in con.execute("PRAGMA table_info(market_ticks)").fetchall()
            }
            tbi_expr = "btc_tbi_15s" if "btc_tbi_15s" in mt_cols else "0.0 AS btc_tbi_15s"
            tape_rows = con.execute(
                f"""
                SELECT ts, slug, symbol, horizon_min, secs_to_end, spot_now,
                       p_bs_rt, p_model, yes_bid, yes_ask, no_bid, no_ask,
                       eth_d_slope_5s, {tbi_expr}
                FROM market_ticks
                ORDER BY ts ASC, id ASC
                """
            ).fetchall()
    finally:
        con.close()

    engines: dict[str, AlmachWindowEngine] = {}
    pending_takers: dict[str, _PendingTaker | None] = {}
    spot_hist: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    last_nonzero_tbi: tuple[float, float] = (0.0, 0.0)
    delta_cap_blocks = 0

    for r in tape_rows:
        slug = str(r["slug"])
        if slug not in win_outcomes:
            continue
        sym = str(r["symbol"]).upper()
        hor = int(r["horizon_min"])
        ts_val = float(r["ts"])
        secs_left = float(r["secs_to_end"])
        spot_now = float(r["spot_now"])
        if slug not in win_end_epoch:
            win_end_epoch[slug] = ts_val + secs_left

        # 严格因果滚动计算 3s/5s/60s 现货收益率与 120s 实时波动率 sigma_1s (bps/sqrt(s))
        hist = spot_hist[sym]
        while hist and (ts_val - hist[0][0]) > 125.0:
            hist.popleft()
        ref3 = ref5 = ref60 = None
        sq_sum = 0.0
        sq_cnt = 0
        prev_h: tuple[float, float] | None = None
        for h_ts, h_px in hist:
            dt = ts_val - h_ts
            if dt >= 2.5:
                ref3 = h_px
            if dt >= 4.5:
                ref5 = h_px
            if dt >= 52.0:
                ref60 = h_px
            if prev_h is not None and h_px > 0.0 and prev_h[1] > 0.0:
                step_dt = h_ts - prev_h[0]
                if 0.5 <= step_dt <= 15.0:
                    r_bps = math.log(h_px / prev_h[1]) * 10_000.0
                    sq_sum += (r_bps * r_bps) / step_dt
                    sq_cnt += 1
            prev_h = (h_ts, h_px)
        spot_sigma_1s_bps = math.sqrt(sq_sum / sq_cnt) if sq_cnt >= 10 else None
        ret5_bps = (
            math.log(spot_now / ref5) * 10_000.0 if ref5 and ref5 > 0 and spot_now > 0 else 0.0
        )
        ret60_bps = (
            math.log(spot_now / ref60) * 10_000.0 if ref60 and ref60 > 0 and spot_now > 0 else 0.0
        )
        if not hist or ts_val > hist[-1][0] + 0.25:
            hist.append((ts_val, spot_now))

        raw_tbi = float(r["btc_tbi_15s"] or 0.0)
        if abs(raw_tbi) > 1e-9:
            btc_tbi_15s = raw_tbi
            last_nonzero_tbi = (ts_val, raw_tbi)
        elif ts_val - last_nonzero_tbi[0] <= 5.0:
            btc_tbi_15s = last_nonzero_tbi[1]
        else:
            btc_tbi_15s = 0.0

        if use_source == "decision_tape":
            spot_open = float(r["spot_open"])
            p_bs = float(r["p_bs"])
            p_model = float(r["p_model"])
            ret3_bps = float(r["ret3_bps"] or 0.0)
            slope_5s = float(r["d_slope_5s"] or 0.0)
            fee_rate = float(r["fee_rate"] if r["fee_rate"] is not None else 0.05)
            yes_asks = _parse_ladder(r["yes_asks"])
            no_asks = _parse_ladder(r["no_asks"])
        else:
            spot_open = win_spot_open.get(slug, spot_now)
            if spot_open <= 0 or spot_now <= 0:
                continue
            p_bs_raw = r["p_bs_rt"]
            p_mod_raw = r["p_model"]
            if p_bs_raw is None or p_mod_raw is None:
                continue
            p_bs = float(p_bs_raw)
            p_model = float(p_mod_raw)
            ret3_bps = math.log(spot_now / ref3) * 10_000.0 if ref3 and ref3 > 0 else 0.0
            slope_5s = float(r["eth_d_slope_5s"] or 0.0) if sym == "ETH" else 0.0
            fee_rate = win_fee_rate.get(slug, 0.05)
            yes_asks = ()
            no_asks = ()

        engine = engines.get(slug)
        if engine is None:
            engine = AlmachWindowEngine(slug=slug, symbol=sym, horizon_min=hor, cfg=cfg)
            engines[slug] = engine
            pending_takers[slug] = None

        tick = AlmachTick(
            ts=ts_val,
            slug=slug,
            symbol=sym,
            horizon_min=hor,
            secs_left=secs_left,
            spot_now=spot_now,
            spot_open=spot_open,
            p_bs_up=p_bs,
            p_model_up=p_model,
            yes_bid=None if r["yes_bid"] is None else float(r["yes_bid"]),
            yes_ask=None if r["yes_ask"] is None else float(r["yes_ask"]),
            no_bid=None if r["no_bid"] is None else float(r["no_bid"]),
            no_ask=None if r["no_ask"] is None else float(r["no_ask"]),
            ret3_bps=ret3_bps,
            slope_5s=slope_5s,
            fee_rate=fee_rate,
            yes_asks=yes_asks,
            no_asks=no_asks,
            ret5_bps=ret5_bps,
            ret60_bps=ret60_bps,
            btc_tbi_15s=btc_tbi_15s,
            spot_sigma_1s_bps=spot_sigma_1s_bps,
        )

        # A) 先检查延迟中的 Taker 单是否到达撮合时间点
        pt = pending_takers[slug]
        if pt is not None and tick.ts >= pt.eligible_ts:
            pending_takers[slug] = None
            if tick.ts <= pt.expire_ts:
                ladder = tick.yes_asks if pt.side == "UP" else tick.no_asks
                fallback_ask = tick.yes_ask if pt.side == "UP" else tick.no_ask
                walk = _walk_asks(
                    ladder,
                    fallback_ask,
                    pt.shares,
                    min(cfg.taker_max_px, pt.ask_t0 + taker_slip_cap),
                )
                if walk is not None:
                    fill_px, fill_sh = walk
                    engine.apply_fill(
                        ts=tick.ts,
                        elapsed_sec=tick.elapsed_sec,
                        side=pt.side,
                        role="TAKER",
                        tag=pt.tag,
                        price=fill_px,
                        shares=fill_sh,
                        fee_rate=tick.fee_rate,
                        fair_prob=pt.fair_prob,
                        ev=pt.ev,
                    )

        # B) 再检查之前挂出的被动 Maker 买单在当前 tick 是否被市场穿透成交
        for side in list(engine.active_quotes.keys()):
            q = engine.active_quotes[side]
            if _check_maker_fill(
                tick=tick,
                side=side,
                limit_px=q.limit_px,
                posted_ts=q.posted_ts,
                eligible_ts=q.eligible_ts,
                fill_mode=fill_mode,
            ):
                engine.apply_fill(
                    ts=tick.ts,
                    elapsed_sec=tick.elapsed_sec,
                    side=side,
                    role="MAKER",
                    tag=q.tag,
                    price=q.limit_px,
                    shares=q.shares,
                    fee_rate=tick.fee_rate,
                    fair_prob=q.fair_prob,
                    ev=q.edge,
                )

        # C) 最后执行策略决策（仅能看到当前及之前的行情，挂出的新单需等待未来 tick 成交）
        actions = engine.on_tick(tick)
        for act in actions:
            if act.kind == "MERGE":
                engine.apply_merge(ts=tick.ts, elapsed_sec=tick.elapsed_sec)
            elif act.kind == "POST_MAKER_BUY" and act.side is not None and act.tag == "fav_maker":
                if cfg.max_symbol_net_delta_usd is not None:
                    cur_delta = _symbol_active_net_delta(engines, win_end_epoch, sym, tick.ts)
                    signed_add = (act.price * act.shares) * (1.0 if act.side == "UP" else -1.0)
                    next_delta = cur_delta + signed_add
                    if (
                        abs(next_delta) > cfg.max_symbol_net_delta_usd
                        and abs(next_delta) > abs(cur_delta)
                    ):
                        engine.active_quotes.pop(act.side, None)
                        delta_cap_blocks += 1
            elif (
                act.kind == "TAKER_BUY"
                and act.side is not None
                and act.tag
                in (
                    "mom_taker",
                    "flip_taker",
                )
            ):
                blocked = False
                if cfg.max_symbol_net_delta_usd is not None and act.tag == "mom_taker":
                    cur_delta = _symbol_active_net_delta(engines, win_end_epoch, sym, tick.ts)
                    signed_add = (act.price * act.shares) * (1.0 if act.side == "UP" else -1.0)
                    next_delta = cur_delta + signed_add
                    if (
                        abs(next_delta) > cfg.max_symbol_net_delta_usd
                        and abs(next_delta) > abs(cur_delta)
                    ):
                        blocked = True
                        delta_cap_blocks += 1
                if not blocked and pending_takers[slug] is None:
                    pending_takers[slug] = _PendingTaker(
                        trigger_ts=tick.ts,
                        eligible_ts=tick.ts + cfg.taker_latency_sec,
                        expire_ts=tick.ts + max(2.5, cfg.taker_latency_sec + 1.5),
                        side=act.side,
                        ask_t0=act.price,
                        shares=act.shares,
                        tag=act.tag,
                        fair_prob=act.fair_prob,
                        ev=act.ev,
                    )

    # 结算所有观测到行情的窗口
    summaries: list[WindowSummary] = []
    all_fills: list[FillEvent] = []
    all_merges: list[MergeEvent] = []
    for slug in sorted(engines.keys()):
        eng = engines[slug]
        summaries.append(eng.settle(win_outcomes[slug]))
        all_fills.extend(eng.fills)
        all_merges.extend(eng.merges)

    summary = _summarize_replay(summaries, all_fills, all_merges, win_outcomes)
    summary["source"] = use_source
    summary["delta_cap_blocks"] = delta_cap_blocks
    return ReplayResult(
        db_path=str(path),
        fill_mode=fill_mode,
        config=cfg,
        windows=summaries,
        fills=all_fills,
        merges=all_merges,
        summary=summary,
    )
