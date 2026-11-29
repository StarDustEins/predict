"""框架层通用多笔/做市/Merge 策略执行运行时（纸盘 + 实盘统一托管）。

职责边界：
- **策略层**（如 ``predict/strategies/almach/engine.py``）：只实现纯因果状态机与决策逻辑，
  零网络、零 CLOB、零 SQLite、零 Telegram、零 Relayer 代码。
- **框架层（本模块）**：统一接管所有注册为 ``PortfolioStrategy`` 的多策略基础设施：
  1. 共享 SQLite 通用表（``strategy_fills`` / ``strategy_merges`` / ``strategy_settlements``
     与实盘 ``strategy_live_orders`` / ``strategy_live_fills`` / ``strategy_live_merges`` /
     ``strategy_live_settlements``），按 ``(strategy_name, strategy_kind, slug)`` 隔离；
  2. 共享纸盘撮合（严格穿透 Maker + 延迟走簿 Taker + 盘中 Merge + 官方结算）；
  3. 共享实盘执行（``post_only=True`` 限价买单、真实 ``get_order`` 成交轮询、逆向撤单、
     共享钱包风控与现金门控、Relayer 无 Gas ``merge_positions`` 与自动 ``redeem_positions``）；
  4. 共享 Telegram 推送与 30 分钟分策略汇总。

后续接入任何新策略只需实现决策状态机并 ``@register_portfolio("your-kind")``，
改 JSON 配 ``"live": true`` 即可开实盘，无需重写任何基础设施代码。
"""

from __future__ import annotations

import asyncio
import logging
import math
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Protocol

from polymarket import AcceptedOrder, RejectedOrder

from predict.strategies.preopen_alpha.live.executor import LiveOrderExecutor
from scripts.reactive_framework import (
    Push,
    format_live_redeem,
    format_strategy_fill,
    format_strategy_merge,
    format_strategy_settle,
)
from scripts.reactive_platform import StrategySpec

LOG = logging.getLogger("portfolio_runtime")

Side = Literal["UP", "DOWN"]
ActionKind = Literal["POST_MAKER_BUY", "CANCEL_MAKER", "TAKER_BUY", "MERGE"]
_TERMINAL_STATUSES = frozenset(
    {"MATCHED", "FILLED", "CANCELED", "CANCELLED", "EXPIRED", "INVALID", "FAILED"}
)
_POST_ONLY_CROSS_SUBSTRINGS = (
    "post-only",
    "post_only",
    "crosses book",
    "cross the book",
    "would cross",
    "invalid amount for a marketable",
)


def _is_post_only_cross_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(tok in low for tok in _POST_ONLY_CROSS_SUBSTRINGS)


def _sqlite_file_path(con: sqlite3.Connection) -> Path | None:
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error:
        return None
    for row in rows:
        if len(row) >= 3 and row[1] == "main" and row[2]:
            return Path(str(row[2]))
    return None


@dataclass(frozen=True)
class PortfolioTick:
    """框架层统一行情切片，供所有 PortfolioStrategy 共享消费。"""

    ts: float
    slug: str
    symbol: str
    horizon_min: int
    secs_left: float
    spot_now: float
    spot_open: float
    p_bs_up: float
    p_model_up: float
    yes_bid: float | None
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    ret3_bps: float = 0.0
    slope_5s: float = 0.0
    fee_rate: float = 0.05
    yes_asks: tuple[tuple[float, float], ...] = ()
    no_asks: tuple[tuple[float, float], ...] = ()

    @property
    def duration_sec(self) -> float:
        return float(self.horizon_min) * 60.0

    @property
    def elapsed_sec(self) -> float:
        return max(0.0, self.duration_sec - self.secs_left)

    @property
    def elapsed_ratio(self) -> float:
        dur = self.duration_sec
        return min(1.0, max(0.0, self.elapsed_sec / dur)) if dur > 0 else 0.0

    @property
    def spot_ret_open_bps(self) -> float:
        if self.spot_open <= 0 or self.spot_now <= 0:
            return 0.0
        return math.log(self.spot_now / self.spot_open) * 10_000.0

    @property
    def mid_yes(self) -> float | None:
        if self.yes_bid is not None and self.yes_ask is not None:
            return 0.5 * (self.yes_bid + self.yes_ask)
        if self.yes_bid is not None and self.no_ask is not None:
            return 0.5 * (self.yes_bid + (1.0 - self.no_ask))
        return self.yes_bid or self.yes_ask


@dataclass
class PortfolioQuote:
    """框架层通用挂单占位对象（部分成交后同步回状态机，不耦合任何具体策略类）。"""

    quote_id: str
    side: Side
    limit_px: float
    shares: float
    tag: str
    posted_ts: float
    eligible_ts: float
    fair_prob: float
    edge: float


class PortfolioEngine(Protocol):
    """框架层对接任意多笔/双边/Merge 策略状态机的最小协议。"""

    slug: str
    symbol: str
    horizon_min: int
    up_shares: float
    down_shares: float
    active_quotes: dict[Any, Any]
    fills: list[Any]
    cfg: Any

    @property
    def remaining_usdc_budget(self) -> float: ...

    def on_tick(self, tick: Any) -> list[Any]: ...

    def apply_fill(
        self,
        *,
        ts: float,
        elapsed_sec: float,
        side: Any,
        role: Literal["MAKER", "TAKER"],
        tag: Any,
        price: float,
        shares: float,
        fee_rate: float,
        fair_prob: float,
        ev: float,
        count_fill: bool = True,
    ) -> Any: ...

    def apply_merge(
        self,
        *,
        ts: float,
        elapsed_sec: float,
        max_shares: float | None = None,
    ) -> Any: ...

    def settle(self, up_won: bool) -> Any: ...


# ---------------------------------------------------------------------------
# 通用策略工厂注册表（框架层只依赖注册表，不硬编码任何具体策略名）
# ---------------------------------------------------------------------------

EngineFactory = Callable[[StrategySpec, str, bool], PortfolioEngine]
_PORTFOLIO_REGISTRY: dict[str, EngineFactory] = {}


def register_portfolio(kind: str, factory: EngineFactory) -> None:
    if not kind:
        raise ValueError("portfolio kind 不能为空")
    _PORTFOLIO_REGISTRY[kind] = factory


def portfolio_kinds() -> frozenset[str]:
    _ensure_builtin_portfolios()
    return frozenset(_PORTFOLIO_REGISTRY)


def is_portfolio_kind(kind: str) -> bool:
    return kind in portfolio_kinds()


def build_portfolio_engine(spec: StrategySpec, slug: str, *, live: bool) -> PortfolioEngine:
    _ensure_builtin_portfolios()
    factory = _PORTFOLIO_REGISTRY.get(spec.kind)
    if factory is None:
        raise ValueError(f"未注册的 portfolio 策略类型: {spec.kind}")
    return factory(spec, slug, live)


def _ensure_builtin_portfolios() -> None:
    if "almach" not in _PORTFOLIO_REGISTRY:
        from predict.strategies.almach.engine import build_almach_engine

        _PORTFOLIO_REGISTRY["almach"] = build_almach_engine


# ---------------------------------------------------------------------------
# 通用无模型 BS 概率与保守撮合工具（供所有框架内策略共享）
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def realtime_bs_prob(
    *,
    spot_now: float,
    spot_open: float,
    secs_left: float,
    sigma_1s: float,
) -> float:
    """无 LightGBM 模型市场使用的纯现货滚动波动率 BS 概率。"""
    if spot_now <= 0 or spot_open <= 0 or secs_left <= 0:
        return 0.5
    denom = max(1e-6, sigma_1s * math.sqrt(max(1.0, secs_left)))
    z = math.log(spot_now / spot_open) / denom
    return min(0.995, max(0.005, _norm_cdf(z)))


def _walk_asks(
    asks: tuple[tuple[float, float], ...],
    fallback_ask: float | None,
    shares_needed: float,
    max_price: float,
) -> tuple[float, float] | None:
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
    return (cost / filled, filled) if filled >= 1.0 else None


def _strict_maker_crossed(tick: Any, side: Side, limit_px: float, eligible_ts: float) -> bool:
    if tick.ts < eligible_ts:
        return False
    bid = tick.yes_bid if side == "UP" else tick.no_bid
    ask = tick.yes_ask if side == "UP" else tick.no_ask
    if ask is not None and ask <= limit_px + 1e-9:
        return True
    return bid is not None and bid < limit_px - 1e-9


# ---------------------------------------------------------------------------
# 1. 框架层通用纸盘运行时（PaperExecutionRuntime）
# ---------------------------------------------------------------------------


@dataclass
class _PendingPaperTaker:
    eligible_ts: float
    expire_ts: float
    side: Side
    ask_t0: float
    shares: float
    tag: str
    fair_prob: float
    ev: float


class PaperExecutionRuntime:
    """框架层共享纸盘执行器：同时托管任意数量的 PortfolioStrategy 实例。"""

    def __init__(
        self,
        *,
        con: sqlite3.Connection,
        push: Push,
        run_tag: str,
        push_fills: bool = True,
        push_merges: bool = True,
    ) -> None:
        self.con = con
        self.push = push
        self.run_tag = run_tag
        self.push_fills = push_fills
        self.push_merges = push_merges
        self._engines: dict[tuple[str, str], tuple[str, PortfolioEngine]] = {}
        self._pending_takers: dict[tuple[str, str], _PendingPaperTaker | None] = {}
        self.ensure_schema(con)

    @staticmethod
    def ensure_schema(con: sqlite3.Connection) -> None:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS strategy_fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                ts REAL NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                side TEXT NOT NULL,
                role TEXT NOT NULL,
                tag TEXT NOT NULL,
                price REAL NOT NULL,
                shares REAL NOT NULL,
                usdc_cost REAL NOT NULL,
                fee_usdc REAL NOT NULL,
                rebate_usdc REAL NOT NULL,
                fair_prob REAL NOT NULL,
                ev REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_strat_fills_name_slug
                ON strategy_fills(strategy_name, slug);

            CREATE TABLE IF NOT EXISTS strategy_merges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                ts REAL NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                matched_shares REAL NOT NULL,
                pair_cost REAL NOT NULL,
                cost_basis_usdc REAL NOT NULL,
                released_usdc REAL NOT NULL,
                realized_pnl_usdc REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_strat_merges_name_slug
                ON strategy_merges(strategy_name, slug);

            CREATE TABLE IF NOT EXISTS strategy_settlements (
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                slug TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                settled_ts REAL NOT NULL,
                up_won INTEGER NOT NULL,
                fills_count INTEGER NOT NULL,
                maker_fills INTEGER NOT NULL,
                taker_fills INTEGER NOT NULL,
                merges_count INTEGER NOT NULL,
                total_usdc_spent REAL NOT NULL,
                peak_capital_usdc REAL NOT NULL,
                recycled_usdc REAL NOT NULL,
                total_fees_usdc REAL NOT NULL,
                total_rebates_usdc REAL NOT NULL,
                merged_pnl_usdc REAL NOT NULL,
                settlement_pnl_usdc REAL NOT NULL,
                net_pnl_usdc REAL NOT NULL,
                PRIMARY KEY (strategy_name, slug)
            );
            """
        )
        con.commit()

    def _hydrate_paper_engine(self, strategy_name: str, slug: str, eng: PortfolioEngine) -> None:
        fills = self.con.execute(
            """
            SELECT ts, elapsed_sec, side, role, tag, price, shares,
                   fee_usdc, fair_prob, ev
            FROM strategy_fills
            WHERE strategy_name=? AND slug=?
            ORDER BY ts ASC, id ASC
            """,
            (strategy_name, slug),
        ).fetchall()
        merges = self.con.execute(
            """
            SELECT ts, elapsed_sec, matched_shares
            FROM strategy_merges
            WHERE strategy_name=? AND slug=?
            ORDER BY ts ASC, id ASC
            """,
            (strategy_name, slug),
        ).fetchall()
        if not fills and not merges:
            return
        events: list[tuple[float, int, str, tuple[Any, ...]]] = []
        for idx, row in enumerate(fills):
            events.append((float(row[0]), 0, "fill", (idx, *row)))
        for idx, row in enumerate(merges):
            events.append((float(row[0]), 1, "merge", (idx, *row)))
        events.sort(key=lambda x: (x[0], x[1], x[3][0]))
        for _ts, _ord, kind, payload in events:
            if kind == "fill":
                _, ts, elapsed_sec, side, role, tag, price, shares, fee_u, fair_prob, ev = payload
                eng.apply_fill(
                    ts=float(ts),
                    elapsed_sec=float(elapsed_sec),
                    side=str(side),
                    role="TAKER" if str(role).upper() == "TAKER" else "MAKER",
                    tag=str(tag),
                    price=float(price),
                    shares=float(shares),
                    fee_rate=0.0,
                    fair_prob=float(fair_prob),
                    ev=float(ev),
                )
                if float(fee_u or 0.0) > 0.0 and hasattr(eng, "total_fees_usdc"):
                    eng.total_fees_usdc += float(fee_u)
            else:
                _, ts, elapsed_sec, matched_shares = payload
                eng.apply_merge(
                    ts=float(ts),
                    elapsed_sec=float(elapsed_sec),
                    max_shares=float(matched_shares),
                )

    def _get_engine(self, spec: StrategySpec, slug: str) -> PortfolioEngine:
        key = (spec.name, slug)
        pair = self._engines.get(key)
        if pair is None:
            eng = build_portfolio_engine(spec, slug, live=False)
            self._hydrate_paper_engine(spec.name, slug, eng)
            self._engines[key] = (spec.kind, eng)
            self._pending_takers[key] = None
            return eng
        return pair[1]

    def _persist_fill(self, spec: StrategySpec, fe: Any) -> None:
        self.con.execute(
            """
            INSERT INTO strategy_fills(
                strategy_name, strategy_kind, run_tag, ts, slug, symbol, horizon_min,
                elapsed_sec, side, role, tag, price, shares, usdc_cost, fee_usdc,
                rebate_usdc, fair_prob, ev
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                spec.name,
                spec.kind,
                self.run_tag,
                fe.ts,
                fe.slug,
                fe.symbol,
                fe.horizon_min,
                fe.elapsed_sec,
                fe.side,
                fe.role,
                fe.tag,
                fe.price,
                fe.shares,
                fe.usdc_cost,
                fe.fee_usdc,
                fe.rebate_usdc,
                fe.fair_prob,
                fe.ev,
            ),
        )
        self.con.commit()

    def _persist_merge(self, spec: StrategySpec, me: Any) -> None:
        self.con.execute(
            """
            INSERT INTO strategy_merges(
                strategy_name, strategy_kind, run_tag, ts, slug, symbol, horizon_min,
                elapsed_sec, matched_shares, pair_cost, cost_basis_usdc, released_usdc,
                realized_pnl_usdc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                spec.name,
                spec.kind,
                self.run_tag,
                me.ts,
                me.slug,
                me.symbol,
                me.horizon_min,
                me.elapsed_sec,
                me.matched_shares,
                me.pair_cost,
                me.cost_basis_usdc,
                me.released_usdc,
                me.realized_pnl_usdc,
            ),
        )
        self.con.commit()

    def _stats(self, strategy_name: str) -> tuple[int, int, float]:
        row = self.con.execute(
            """
            SELECT
                SUM(CASE WHEN net_pnl_usdc > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN net_pnl_usdc <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(net_pnl_usdc), 0.0)
            FROM strategy_settlements
            WHERE strategy_name=? AND fills_count > 0
            """,
            (strategy_name,),
        ).fetchone()
        return int(row[0] or 0), int(row[1] or 0), float(row[2] or 0.0)

    def on_market_tick(
        self,
        *,
        spec: StrategySpec,
        tick: Any,
        win_lbl: str,
        notify: bool = True,
    ) -> None:
        if not spec.enabled:
            return
        key = (spec.name, tick.slug)
        eng = self._get_engine(spec, tick.slug)

        # 1) 延迟到达的 Taker 单走真实盘口深度
        pt = self._pending_takers.get(key)
        if pt is not None and tick.ts >= pt.eligible_ts:
            self._pending_takers[key] = None
            if tick.ts <= pt.expire_ts:
                ladder = tick.yes_asks if pt.side == "UP" else tick.no_asks
                fallback = tick.yes_ask if pt.side == "UP" else tick.no_ask
                walk = _walk_asks(ladder, fallback, pt.shares, min(0.99, pt.ask_t0 + 0.02))
                if walk is not None:
                    fill_px, fill_sh = walk
                    fe = eng.apply_fill(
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
                    self._persist_fill(spec, fe)
                    LOG.info(
                        "[PAPER %s TAKER] %s %s %s %.1f@%.2f ($%.1f)",
                        spec.name,
                        tick.slug,
                        fe.side,
                        fe.tag,
                        fe.shares,
                        fe.price,
                        fe.usdc_cost,
                    )
                    if notify and self.push_fills:
                        self.push.send(
                            format_strategy_fill(
                                strategy=spec.name,
                                window=win_lbl,
                                side=fe.side,
                                role="TAKER",
                                tag=fe.tag,
                                px=fe.price,
                                shares=fe.shares,
                                usdc=fe.usdc_cost,
                                ev_c=fe.ev * 100.0,
                                live=False,
                            )
                        )

        # 2) 检查被动挂单是否被盘口严格穿透成交
        for side in list(eng.active_quotes.keys()):
            q = eng.active_quotes[side]
            if _strict_maker_crossed(tick, side, q.limit_px, q.eligible_ts):
                fe = eng.apply_fill(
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
                self._persist_fill(spec, fe)
                LOG.info(
                    "[PAPER %s MAKER] %s %s %s %.1f@%.2f ($%.1f)",
                    spec.name,
                    tick.slug,
                    fe.side,
                    fe.tag,
                    fe.shares,
                    fe.price,
                    fe.usdc_cost,
                )
                if notify and self.push_fills:
                    self.push.send(
                        format_strategy_fill(
                            strategy=spec.name,
                            window=win_lbl,
                            side=fe.side,
                            role="MAKER",
                            tag=fe.tag,
                            px=fe.price,
                            shares=fe.shares,
                            usdc=fe.usdc_cost,
                            ev_c=fe.ev * 100.0,
                            live=False,
                        )
                    )

        # 3) 推进策略决策
        for act in eng.on_tick(tick):
            if act.kind == "MERGE":
                me = eng.apply_merge(ts=tick.ts, elapsed_sec=tick.elapsed_sec)
                if me is not None:
                    self._persist_merge(spec, me)
                    LOG.info(
                        "[PAPER %s MERGE] %s %.1f对 pair=%.3f 回收=$%.1f pnl=$%+.2f",
                        spec.name,
                        tick.slug,
                        me.matched_shares,
                        me.pair_cost,
                        me.released_usdc,
                        me.realized_pnl_usdc,
                    )
                    if notify and self.push_merges:
                        self.push.send(
                            format_strategy_merge(
                                strategy=spec.name,
                                window=win_lbl,
                                matched_shares=me.matched_shares,
                                pair_cost=me.pair_cost,
                                released_usdc=me.released_usdc,
                                pnl=me.realized_pnl_usdc,
                                live=False,
                            )
                        )
            elif act.kind == "TAKER_BUY" and act.side is not None and act.tag is not None:
                if self._pending_takers.get(key) is None:
                    lat = float(getattr(eng.cfg, "taker_latency_sec", 1.2))
                    self._pending_takers[key] = _PendingPaperTaker(
                        eligible_ts=tick.ts + lat,
                        expire_ts=tick.ts + max(2.5, lat + 1.5),
                        side=act.side,
                        ask_t0=act.price,
                        shares=act.shares,
                        tag=str(act.tag),
                        fair_prob=act.fair_prob,
                        ev=act.ev,
                    )

    def on_window_settled(
        self,
        *,
        slug: str,
        up_won: bool,
        win_lbl: str,
        settled_ts: float,
        suppress_strategies: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, float]:
        matching = [key for key in list(self._engines.keys()) if key[1] == slug]
        seen_names = {key[0] for key in matching}
        # 重启恢复：补结算内存中丢失但 DB 已有成交且未入结算表的纸盘窗口
        db_strats = self.con.execute(
            """
            SELECT DISTINCT f.strategy_name, f.strategy_kind, f.symbol, f.horizon_min
            FROM strategy_fills f
            LEFT JOIN strategy_settlements s
              ON s.strategy_name = f.strategy_name AND s.slug = f.slug
            WHERE f.slug=? AND s.slug IS NULL
            """,
            (slug,),
        ).fetchall()
        for strat_name, strat_kind, sym, hor in db_strats:
            sname = str(strat_name)
            if sname in seen_names:
                continue
            try:
                spec = StrategySpec(
                    name=sname,
                    symbol=str(sym),
                    horizon_min=int(hor),
                    taker=False,
                    maker=True,
                    kind=str(strat_kind),
                )
                eng = build_portfolio_engine(spec, slug, live=False)
                self._hydrate_paper_engine(sname, slug, eng)
                self._engines[(sname, slug)] = (str(strat_kind), eng)
                matching.append((sname, slug))
                seen_names.add(sname)
            except Exception as exc:
                LOG.warning("[PAPER HYDRATE SETTLE] %s %s failed: %s", sname, slug, exc)
        outcome = "UP" if up_won else "DOWN"
        settled_pnls: dict[str, float] = {}
        for key in matching:
            strat_name, _ = key
            strat_kind, eng = self._engines.pop(key)
            self._pending_takers.pop(key, None)
            if not eng.fills:
                continue
            s = eng.settle(up_won)
            settled_pnls[strat_name] = float(s.net_pnl_usdc)
            self.con.execute(
                """
                INSERT OR REPLACE INTO strategy_settlements(
                    strategy_name, strategy_kind, slug, run_tag, symbol, horizon_min,
                    settled_ts, up_won, fills_count, maker_fills, taker_fills, merges_count,
                    total_usdc_spent, peak_capital_usdc, recycled_usdc,
                    total_fees_usdc, total_rebates_usdc,
                    merged_pnl_usdc, settlement_pnl_usdc, net_pnl_usdc
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    strat_name,
                    strat_kind,
                    s.slug,
                    self.run_tag,
                    s.symbol,
                    s.horizon_min,
                    settled_ts,
                    1 if up_won else 0,
                    s.fills_count,
                    s.maker_fills,
                    s.taker_fills,
                    s.merges_count,
                    s.total_usdc_spent,
                    s.peak_capital_usdc,
                    s.recycled_usdc,
                    s.total_fees_usdc,
                    s.total_rebates_usdc,
                    s.merged_pnl_usdc,
                    s.settlement_pnl_usdc,
                    s.net_pnl_usdc,
                ),
            )
            self.con.commit()
            cum_w, cum_l, cum_pnl = self._stats(strat_name)
            LOG.info(
                "[PAPER %s SETTLE] %s -> %s | fills=%d merges=%d pnl=$%+.2f | cum=%dW/%dL $%+.2f",
                strat_name,
                slug,
                outcome,
                s.fills_count,
                s.merges_count,
                s.net_pnl_usdc,
                cum_w,
                cum_l,
                cum_pnl,
            )
            if strat_name not in suppress_strategies:
                self.push.send(
                    format_strategy_settle(
                        strategy=strat_name,
                        window=win_lbl,
                        outcome=outcome,
                        fills_n=s.fills_count,
                        maker_n=s.maker_fills,
                        taker_n=s.taker_fills,
                        merges_n=s.merges_count,
                        recycled_usdc=s.recycled_usdc,
                        round_pnl=s.net_pnl_usdc,
                        cum_w=cum_w,
                        cum_l=cum_l,
                        cum_pnl=cum_pnl,
                        live=False,
                    )
                )
        return settled_pnls

    def digest_map(self) -> dict[str, tuple[int, int, float, int, float]]:
        rows = self.con.execute(
            """
            SELECT
                strategy_name,
                SUM(CASE WHEN net_pnl_usdc > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN net_pnl_usdc <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(net_pnl_usdc), 0.0),
                COALESCE(SUM(merges_count), 0),
                COALESCE(SUM(recycled_usdc), 0.0)
            FROM strategy_settlements
            WHERE fills_count > 0
            GROUP BY strategy_name
            ORDER BY strategy_name
            """
        ).fetchall()
        return {
            str(name): (
                int(w or 0),
                int(l_cnt or 0),
                float(pnl or 0.0),
                int(m or 0),
                float(recyc or 0.0),
            )
            for name, w, l_cnt, pnl, m, recyc in rows
        }

    def digest_lines(self) -> list[str]:
        return [
            f"• [{name}] {w}胜{l_cnt}负 ${pnl:+.2f} (Merge {m}次/${recyc:.0f})"
            for name, (w, l_cnt, pnl, m, recyc) in self.digest_map().items()
        ]


# ---------------------------------------------------------------------------
# 2. 框架层通用实盘运行时（LiveExecutionRuntime）
# ---------------------------------------------------------------------------


@dataclass
class _LiveOrderState:
    strategy_name: str
    strategy_kind: str
    slug: str
    side: Side
    order_id: str
    token_id: str
    condition_id: str
    price: float
    orig_shares: float
    matched_shares: float
    tag: str
    fair_prob: float
    ev: float
    posted_ts: float
    last_poll_ts: float = 0.0
    engine_quote_id: str = ""
    fill_counted: bool = False
    reservation_key: str = ""

    @property
    def remaining_shares(self) -> float:
        return max(0.0, self.orig_shares - self.matched_shares)

    @property
    def remaining_notional(self) -> float:
        return self.remaining_shares * self.price


class LiveExecutionRuntime:
    """框架层共享实盘执行器：统一托管所有 PortfolioStrategy 的真实 CLOB 与链上操作。"""

    def __init__(
        self,
        *,
        executor: LiveOrderExecutor,
        con: sqlite3.Connection,
        push: Push,
        run_tag: str,
        poll_interval_sec: float = 1.5,
        max_consecutive_errors: int = 4,
    ) -> None:
        self.executor = executor
        self.con = con
        self.push = push
        self.run_tag = run_tag
        self.poll_interval_sec = float(poll_interval_sec)
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self._lock = asyncio.Lock()
        self._engines: dict[tuple[str, str], tuple[str, PortfolioEngine]] = {}
        self._open_orders: dict[tuple[str, str, Side], _LiveOrderState] = {}
        self._win_meta: dict[str, dict[str, Any]] = {}
        self._merge_inflight: set[tuple[str, str]] = set()
        self._merge_tasks: set[asyncio.Task[Any]] = set()
        self._consecutive_errors: int = 0
        self._halted_reason: str | None = None
        self.ensure_schema(con)
        db_file = _sqlite_file_path(con)
        risk_view = getattr(executor, "_risk_view", None)
        if (
            db_file is not None
            and risk_view is not None
            and hasattr(risk_view, "register_portfolio_db")
        ):
            risk_view.register_portfolio_db(db_file)

    @staticmethod
    def ensure_schema(con: sqlite3.Connection) -> None:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS strategy_live_orders (
                order_id TEXT PRIMARY KEY,
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                side TEXT NOT NULL,
                role TEXT NOT NULL,
                tag TEXT NOT NULL,
                price REAL NOT NULL,
                orig_shares REAL NOT NULL,
                matched_shares REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                posted_ts REAL NOT NULL,
                updated_ts REAL NOT NULL,
                reason TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_strat_live_orders_slug
                ON strategy_live_orders(strategy_name, slug);

            CREATE TABLE IF NOT EXISTS strategy_live_fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                ts REAL NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                side TEXT NOT NULL,
                role TEXT NOT NULL,
                tag TEXT NOT NULL,
                price REAL NOT NULL,
                shares REAL NOT NULL,
                usdc_cost REAL NOT NULL,
                fee_usdc REAL NOT NULL,
                fair_prob REAL NOT NULL,
                ev REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS strategy_live_merges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                ts REAL NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                matched_shares REAL NOT NULL,
                pair_cost REAL NOT NULL,
                released_usdc REAL NOT NULL,
                realized_pnl_usdc REAL NOT NULL,
                tx_hash TEXT
            );

            CREATE TABLE IF NOT EXISTS strategy_live_settlements (
                strategy_name TEXT NOT NULL,
                strategy_kind TEXT NOT NULL,
                slug TEXT NOT NULL,
                run_tag TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                end_epoch INTEGER NOT NULL,
                settled_ts REAL NOT NULL,
                up_won INTEGER NOT NULL,
                fills_count INTEGER NOT NULL,
                maker_fills INTEGER NOT NULL,
                taker_fills INTEGER NOT NULL,
                merges_count INTEGER NOT NULL,
                total_usdc_spent REAL NOT NULL,
                recycled_usdc REAL NOT NULL,
                total_fees_usdc REAL NOT NULL,
                net_pnl_usdc REAL NOT NULL,
                winning_shares REAL NOT NULL DEFAULT 0.0,
                redeem_status TEXT,
                redeem_attempts INTEGER NOT NULL DEFAULT 0,
                redeem_tx_hash TEXT,
                PRIMARY KEY (strategy_name, slug)
            );
            """
        )
        con.commit()

    def _hydrate_live_engine(
        self,
        strategy_name: str,
        strategy_kind: str,
        slug: str,
        eng: PortfolioEngine,
    ) -> None:
        fills = self.con.execute(
            """
            SELECT order_id, ts, elapsed_sec, side, role, tag, price, shares,
                   fee_usdc, fair_prob, ev
            FROM strategy_live_fills
            WHERE strategy_name=? AND slug=?
            ORDER BY ts ASC, id ASC
            """,
            (strategy_name, slug),
        ).fetchall()
        merges = self.con.execute(
            """
            SELECT ts, matched_shares
            FROM strategy_live_merges
            WHERE strategy_name=? AND slug=?
            ORDER BY ts ASC, id ASC
            """,
            (strategy_name, slug),
        ).fetchall()
        events: list[tuple[float, int, str, tuple[Any, ...]]] = []
        for idx, row in enumerate(fills):
            events.append((float(row[1]), 0, "fill", (idx, *row)))
        for idx, row in enumerate(merges):
            events.append((float(row[0]), 1, "merge", (idx, *row)))
        events.sort(key=lambda x: (x[0], x[1], x[3][0]))
        counted_orders: set[str] = set()
        for _ts, _ord, kind, payload in events:
            if kind == "fill":
                _, oid, ts, elapsed_sec, side, role, tag, price, shares, fee_u, fair_prob, ev = (
                    payload
                )
                oid_s = str(oid)
                first_for_order = oid_s not in counted_orders
                counted_orders.add(oid_s)
                eng.apply_fill(
                    ts=float(ts),
                    elapsed_sec=float(elapsed_sec),
                    side=str(side),
                    role="TAKER" if str(role).upper() == "TAKER" else "MAKER",
                    tag=str(tag),
                    price=float(price),
                    shares=float(shares),
                    fee_rate=0.0,
                    fair_prob=float(fair_prob),
                    ev=float(ev),
                    count_fill=first_for_order,
                )
                if float(fee_u or 0.0) > 0.0 and hasattr(eng, "total_fees_usdc"):
                    eng.total_fees_usdc += float(fee_u)
            else:
                _, ts, matched_shares = payload
                eng.apply_merge(
                    ts=float(ts),
                    elapsed_sec=0.0,
                    max_shares=float(matched_shares),
                )

        # 恢复重启前仍在挂的未终态订单，避免变成 CLOB 孤儿单
        meta = self._win_meta.get(slug, {})
        open_rows = self.con.execute(
            """
            SELECT order_id, side, tag, price, orig_shares, matched_shares, status, posted_ts
            FROM strategy_live_orders
            WHERE strategy_name=? AND slug=?
            ORDER BY posted_ts DESC
            """,
            (strategy_name, slug),
        ).fetchall()
        for oid, side_raw, tag, price, orig_sh, matched_sh, status_raw, posted_ts in open_rows:
            if str(status_raw or "").upper() in _TERMINAL_STATUSES:
                continue
            side_lit: Side = "UP" if str(side_raw).upper() == "UP" else "DOWN"
            key = (strategy_name, slug, side_lit)
            if key in self._open_orders:
                continue
            rem = max(0.0, float(orig_sh) - float(matched_sh))
            if rem < 0.05:
                continue
            tok = str(meta.get("yes_token_id" if side_lit == "UP" else "no_token_id") or "")
            cid = str(meta.get("condition_id") or "")
            st = _LiveOrderState(
                strategy_name=strategy_name,
                strategy_kind=strategy_kind,
                slug=slug,
                side=side_lit,
                order_id=str(oid),
                token_id=tok,
                condition_id=cid,
                price=float(price),
                orig_shares=float(orig_sh),
                matched_shares=float(matched_sh),
                tag=str(tag),
                fair_prob=float(price),
                ev=0.0,
                posted_ts=float(posted_ts),
                engine_quote_id=str(oid),
                fill_counted=float(matched_sh) >= 0.01,
            )
            self._open_orders[key] = st
            self._reserve_order(st, eng)
            eng.active_quotes[side_lit] = PortfolioQuote(
                quote_id=st.order_id,
                side=side_lit,
                limit_px=st.price,
                shares=st.remaining_shares,
                tag=st.tag,
                posted_ts=st.posted_ts,
                eligible_ts=st.posted_ts,
                fair_prob=st.fair_prob,
                edge=st.ev,
            )
            LOG.info(
                "[LIVE HYDRATE ORDER] %s %s %s %.2f@%.2f oid=%s",
                strategy_name,
                slug,
                side_lit,
                st.remaining_shares,
                st.price,
                st.order_id[:12],
            )

    def _get_engine(self, spec: StrategySpec, slug: str) -> PortfolioEngine:
        key = (spec.name, slug)
        pair = self._engines.get(key)
        if pair is None:
            eng = build_portfolio_engine(spec, slug, live=True)
            self._hydrate_live_engine(spec.name, spec.kind, slug, eng)
            self._engines[key] = (spec.kind, eng)
            return eng
        return pair[1]

    def _reserve_order(self, st: _LiveOrderState, eng: PortfolioEngine) -> None:
        reservations = getattr(self.executor, "_reservations", None)
        if reservations is None:
            return
        rkey = f"port:{st.strategy_name}:{st.slug}:{st.side}"
        ttl = float(getattr(eng.cfg, "quote_ttl_sec", 20.0)) + 45.0
        reservations.reserve(
            getattr(self.executor, "wallet_address", None),
            rkey,
            st.remaining_notional,
            ttl_secs=ttl,
        )
        st.reservation_key = rkey

    def _release_order(self, st: _LiveOrderState) -> None:
        if not st.reservation_key:
            return
        reservations = getattr(self.executor, "_reservations", None)
        if reservations is not None:
            reservations.release(st.reservation_key)
        st.reservation_key = ""

    @staticmethod
    def _pop_matching_quote(eng: PortfolioEngine, side: Side, *quote_ids: str) -> None:
        cur = eng.active_quotes.get(side)
        if cur is None:
            return
        valid_ids = {qid for qid in quote_ids if qid}
        if not valid_ids or getattr(cur, "quote_id", "") in valid_ids:
            eng.active_quotes.pop(side, None)

    def open_order_notional(self) -> float:
        return sum(st.remaining_notional for st in self._open_orders.values())

    def _available_cash(self) -> float:
        base = float(self.executor.available_cash_for_sizing())
        if getattr(self.executor, "_reservations", None) is not None:
            unreserved = sum(
                st.remaining_notional
                for st in self._open_orders.values()
                if not st.reservation_key
            )
            return max(0.0, base - unreserved)
        return max(0.0, base - self.open_order_notional())

    def _record_order(
        self,
        *,
        order_id: str,
        strategy_name: str,
        strategy_kind: str,
        slug: str,
        symbol: str,
        horizon_min: int,
        side: Side,
        role: Literal["MAKER", "TAKER"],
        tag: str,
        price: float,
        orig_shares: float,
        matched_shares: float,
        status: str,
        posted_ts: float,
        reason: str = "",
    ) -> None:
        self.con.execute(
            """
            INSERT INTO strategy_live_orders(
                order_id, strategy_name, strategy_kind, run_tag, slug, symbol, horizon_min,
                side, role, tag, price, orig_shares, matched_shares, status,
                posted_ts, updated_ts, reason
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(order_id) DO UPDATE SET
                matched_shares=excluded.matched_shares,
                status=excluded.status,
                updated_ts=excluded.updated_ts,
                reason=excluded.reason
            """,
            (
                order_id,
                strategy_name,
                strategy_kind,
                self.run_tag,
                slug,
                symbol,
                horizon_min,
                side,
                role,
                tag,
                price,
                orig_shares,
                matched_shares,
                status,
                posted_ts,
                time.time(),
                reason or None,
            ),
        )
        self.con.commit()

    def _persist_fill(self, order_id: str, strategy_name: str, strategy_kind: str, fe: Any) -> None:
        self.con.execute(
            """
            INSERT INTO strategy_live_fills(
                order_id, strategy_name, strategy_kind, run_tag, ts, slug, symbol,
                horizon_min, elapsed_sec, side, role, tag, price, shares, usdc_cost,
                fee_usdc, fair_prob, ev
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                order_id,
                strategy_name,
                strategy_kind,
                self.run_tag,
                fe.ts,
                fe.slug,
                fe.symbol,
                fe.horizon_min,
                fe.elapsed_sec,
                fe.side,
                fe.role,
                fe.tag,
                fe.price,
                fe.shares,
                fe.usdc_cost,
                fe.fee_usdc,
                fe.fair_prob,
                fe.ev,
            ),
        )
        self.con.commit()

    def _persist_merge(
        self, strategy_name: str, strategy_kind: str, me: Any, tx_hash: str | None
    ) -> None:
        self.con.execute(
            """
            INSERT INTO strategy_live_merges(
                strategy_name, strategy_kind, run_tag, ts, slug, symbol, horizon_min,
                matched_shares, pair_cost, released_usdc, realized_pnl_usdc, tx_hash
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                strategy_name,
                strategy_kind,
                self.run_tag,
                me.ts,
                me.slug,
                me.symbol,
                me.horizon_min,
                me.matched_shares,
                me.pair_cost,
                me.released_usdc,
                me.realized_pnl_usdc,
                tx_hash,
            ),
        )
        self.con.commit()

    def _live_stats(self, strategy_name: str) -> tuple[int, int, float]:
        row = self.con.execute(
            """
            SELECT
                SUM(CASE WHEN net_pnl_usdc > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN net_pnl_usdc <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(net_pnl_usdc), 0.0)
            FROM strategy_live_settlements
            WHERE strategy_name=? AND fills_count > 0
            """,
            (strategy_name,),
        ).fetchone()
        return int(row[0] or 0), int(row[1] or 0), float(row[2] or 0.0)

    async def _poll_single_order(
        self,
        *,
        st: _LiveOrderState,
        eng: PortfolioEngine,
        elapsed_sec: float,
        fee_rate: float,
        win_lbl: str,
        force: bool = False,
    ) -> None:
        now = time.time()
        if not force and (now - st.last_poll_ts) < self.poll_interval_sec:
            return
        st.last_poll_ts = now
        try:
            order = await asyncio.to_thread(self.executor.trader.get_order, st.order_id)
        except Exception as exc:
            LOG.debug("[LIVE POLL] %s %s err=%s", st.strategy_name, st.order_id[:10], exc)
            return

        status = str(getattr(order, "status", "") or "").upper()
        matched_total = float(getattr(order, "size_matched", 0) or 0.0)
        delta = matched_total - st.matched_shares
        if delta >= 0.01:
            st.matched_shares = matched_total
            count_this = not st.fill_counted
            st.fill_counted = True
            fe = eng.apply_fill(
                ts=now,
                elapsed_sec=elapsed_sec,
                side=st.side,
                role="MAKER",
                tag=st.tag,
                price=st.price,
                shares=delta,
                fee_rate=fee_rate,
                fair_prob=st.fair_prob,
                ev=st.ev,
                count_fill=count_this,
            )
            self._persist_fill(st.order_id, st.strategy_name, st.strategy_kind, fe)
            LOG.info(
                "[LIVE FILL] %s %s %s %s %.2f@%.2f ($%.2f) oid=%s",
                st.strategy_name,
                st.slug,
                fe.side,
                fe.tag,
                fe.shares,
                fe.price,
                fe.usdc_cost,
                st.order_id[:12],
            )
            self.push.send(
                format_strategy_fill(
                    strategy=st.strategy_name,
                    window=win_lbl,
                    side=fe.side,
                    role="MAKER",
                    tag=fe.tag,
                    px=fe.price,
                    shares=fe.shares,
                    usdc=fe.usdc_cost,
                    ev_c=fe.ev * 100.0,
                    live=True,
                )
            )
            try:
                await self.executor.refresh_collateral()
            except Exception:
                pass

        is_terminal = status in _TERMINAL_STATUSES or st.remaining_shares < 0.05
        final_status = (
            "MATCHED"
            if st.remaining_shares < 0.05 and st.matched_shares >= 0.01
            else (status or "LIVE")
        )
        self._record_order(
            order_id=st.order_id,
            strategy_name=st.strategy_name,
            strategy_kind=st.strategy_kind,
            slug=st.slug,
            symbol=eng.symbol,
            horizon_min=eng.horizon_min,
            side=st.side,
            role="MAKER",
            tag=st.tag,
            price=st.price,
            orig_shares=st.orig_shares,
            matched_shares=st.matched_shares,
            status=final_status,
            posted_ts=st.posted_ts,
        )
        okey = (st.strategy_name, st.slug, st.side)
        if is_terminal:
            self._release_order(st)
            if self._open_orders.get(okey) is st:
                self._open_orders.pop(okey, None)
            self._pop_matching_quote(eng, st.side, st.order_id, st.engine_quote_id)
        elif delta >= 0.01:
            self._reserve_order(st, eng)
            if st.side not in eng.active_quotes:
                eng.active_quotes[st.side] = PortfolioQuote(
                    quote_id=st.order_id,
                    side=st.side,
                    limit_px=st.price,
                    shares=st.remaining_shares,
                    tag=st.tag,
                    posted_ts=st.posted_ts,
                    eligible_ts=st.posted_ts,
                    fair_prob=st.fair_prob,
                    edge=st.ev,
                )

    async def _cancel_live_order(
        self,
        *,
        st: _LiveOrderState,
        eng: PortfolioEngine,
        elapsed_sec: float,
        fee_rate: float,
        win_lbl: str,
        reason: str,
    ) -> None:
        try:
            await asyncio.to_thread(self.executor.trader.cancel_order, st.order_id)
        except Exception as exc:
            LOG.debug("[LIVE CANCEL] %s %s err=%s", st.strategy_name, st.order_id[:10], exc)
        await self._poll_single_order(
            st=st,
            eng=eng,
            elapsed_sec=elapsed_sec,
            fee_rate=fee_rate,
            win_lbl=win_lbl,
            force=True,
        )
        self._release_order(st)
        okey = (st.strategy_name, st.slug, st.side)
        if self._open_orders.get(okey) is st:
            self._open_orders.pop(okey, None)
        # 关键修复（P0-1）：仅弹出与被撤旧单匹配的 active_quote，绝不误删同 tick 新生成的挂单
        self._pop_matching_quote(eng, st.side, st.order_id, st.engine_quote_id)
        final_status = (
            "MATCHED"
            if st.remaining_shares < 0.05 and st.matched_shares >= 0.01
            else "CANCELED"
        )
        self._record_order(
            order_id=st.order_id,
            strategy_name=st.strategy_name,
            strategy_kind=st.strategy_kind,
            slug=st.slug,
            symbol=eng.symbol,
            horizon_min=eng.horizon_min,
            side=st.side,
            role="MAKER",
            tag=st.tag,
            price=st.price,
            orig_shares=st.orig_shares,
            matched_shares=st.matched_shares,
            status=final_status,
            posted_ts=st.posted_ts,
            reason=reason,
        )

    async def _submit_live_maker_buy(
        self,
        *,
        spec: StrategySpec,
        eng: PortfolioEngine,
        side: Side,
        token_id: str,
        condition_id: str,
        price: float,
        shares: float,
        tag: str,
        fair_prob: float,
        ev: float,
        min_shares: float,
        tick_size: float,
        tick_ts: float | None = None,
        engine_quote_id: str = "",
        best_ask: float | None = None,
    ) -> None:
        # 关键防护（P0-1）：若同侧仍有活跃实盘单，禁止覆盖 _open_orders 制造 CLOB 孤儿单
        okey = (spec.name, eng.slug, side)
        existing = self._open_orders.get(okey)
        if existing is not None:
            eng.active_quotes[side] = PortfolioQuote(
                quote_id=existing.order_id,
                side=side,
                limit_px=existing.price,
                shares=existing.remaining_shares,
                tag=existing.tag,
                posted_ts=existing.posted_ts,
                eligible_ts=existing.posted_ts,
                fair_prob=existing.fair_prob,
                edge=existing.ev,
            )
            LOG.warning(
                "[LIVE GUARD-DUP] %s %s %s 已有活跃挂单 oid=%s，拒绝重复下单",
                spec.name,
                eng.slug,
                side,
                existing.order_id[:12],
            )
            return

        ok_risk, risk_reason = self.executor.risk_check()
        if not ok_risk:
            self._pop_matching_quote(eng, side, engine_quote_id)
            LOG.info("[LIVE SKIP-RISK] %s %s: %s", spec.name, eng.slug, risk_reason)
            return

        raw_px = price
        if best_ask is not None:
            raw_px = min(raw_px, best_ask - tick_size)
        px = round(math.floor((raw_px + 1e-12) / tick_size) * tick_size, 4)
        min_sh = max(5.0, float(min_shares))
        if tag == "tp_opp_maker":
            # 锁利反边单不做向上取整放大，避免小残仓超额对冲制造反向裸敞口
            if shares + 1e-6 < min_sh:
                self._pop_matching_quote(eng, side, engine_quote_id)
                return
            sh = round(shares, 2)
        else:
            sh = round(max(shares, min_sh), 2)
        notional = sh * px
        exceeds_budget = tag != "tp_opp_maker" and notional > eng.remaining_usdc_budget + 0.5
        if px < tick_size or sh + 1e-6 < min_sh or exceeds_budget:
            self._pop_matching_quote(eng, side, engine_quote_id)
            return
        avail = self._available_cash()
        if avail < notional * 1.02:
            self._pop_matching_quote(eng, side, engine_quote_id)
            LOG.info(
                "[LIVE SKIP-CASH] %s %s %s need=$%.2f avail=$%.2f",
                spec.name,
                eng.slug,
                side,
                notional,
                avail,
            )
            return

        try:
            res = await asyncio.to_thread(
                self.executor.trader.place_limit,
                asset_id=token_id,
                price=Decimal(f"{px:.2f}"),
                size=Decimal(f"{sh:.2f}"),
                side="BUY",
                post_only=True,
            )
        except Exception as exc:
            self._pop_matching_quote(eng, side, engine_quote_id)
            if _is_post_only_cross_error(exc):
                LOG.info(
                    "[LIVE REJECT-CROSS] %s %s %s %.2f@%.2f: %s",
                    spec.name,
                    eng.slug,
                    side,
                    sh,
                    px,
                    str(exc)[:100],
                )
                return
            self._consecutive_errors += 1
            LOG.warning(
                "[LIVE POST ERR] %s %s %s (%d/%d): %s",
                spec.name,
                eng.slug,
                side,
                self._consecutive_errors,
                self.max_consecutive_errors,
                exc,
            )
            if self._consecutive_errors >= self.max_consecutive_errors:
                self._halted_reason = f"实盘连续异常 {self._consecutive_errors} 次: {exc}"
            return

        if isinstance(res, RejectedOrder) or not getattr(res, "ok", False):
            self._pop_matching_quote(eng, side, engine_quote_id)
            msg = getattr(res, "message", "") or getattr(res, "code", "rejected")
            LOG.info(
                "[LIVE REJECT] %s %s %s %.2f@%.2f: %s",
                spec.name,
                eng.slug,
                side,
                sh,
                px,
                str(msg)[:100],
            )
            return

        self._consecutive_errors = 0
        assert isinstance(res, AcceptedOrder)
        oid = str(res.order_id)
        now = time.time()
        quote_ts = now if tick_ts is None else float(tick_ts)
        st = _LiveOrderState(
            strategy_name=spec.name,
            strategy_kind=spec.kind,
            slug=eng.slug,
            side=side,
            order_id=oid,
            token_id=token_id,
            condition_id=condition_id,
            price=px,
            orig_shares=sh,
            matched_shares=0.0,
            tag=tag,
            fair_prob=fair_prob,
            ev=ev,
            posted_ts=quote_ts,
            engine_quote_id=engine_quote_id or oid,
        )
        self._open_orders[okey] = st
        self._reserve_order(st, eng)
        # 显式把真实挂单同步回 eng.active_quotes，确保 TTL / 逆向撤单持续生效
        eng.active_quotes[side] = PortfolioQuote(
            quote_id=oid,
            side=side,
            limit_px=px,
            shares=sh,
            tag=tag,
            posted_ts=quote_ts,
            eligible_ts=quote_ts,
            fair_prob=fair_prob,
            edge=ev,
        )
        self._record_order(
            order_id=oid,
            strategy_name=spec.name,
            strategy_kind=spec.kind,
            slug=eng.slug,
            symbol=eng.symbol,
            horizon_min=eng.horizon_min,
            side=side,
            role="MAKER",
            tag=tag,
            price=px,
            orig_shares=sh,
            matched_shares=0.0,
            status=str(res.status or "LIVE").upper(),
            posted_ts=now,
        )
        LOG.info(
            "[LIVE POST] %s %s %s %s %.2f@%.2f ($%.2f) oid=%s",
            spec.name,
            eng.slug,
            side,
            tag,
            sh,
            px,
            notional,
            oid[:12],
        )

    async def _run_merge_task(
        self,
        *,
        spec: StrategySpec,
        eng: PortfolioEngine,
        condition_id: str,
        amount_base: int,
        merged_shares: float,
        elapsed_sec: float,
        win_lbl: str,
    ) -> None:
        mkey = (spec.name, eng.slug)
        try:

            def _do_merge() -> str | None:
                handle = self.executor.trader.client.merge_positions(
                    condition_id=condition_id,
                    amount=amount_base,
                )
                outcome = handle.wait()
                txh = getattr(outcome, "transaction_hash", None) or getattr(
                    handle, "transaction_hash", None
                )
                return str(txh) if txh else None

            tx_hash = await asyncio.to_thread(_do_merge)
            async with self._lock:
                me = eng.apply_merge(
                    ts=time.time(),
                    elapsed_sec=elapsed_sec,
                    max_shares=merged_shares,
                )
                if me is not None:
                    self._persist_merge(spec.name, spec.kind, me, tx_hash)
                    LOG.info(
                        "[LIVE MERGE] %s %s %.2f对 pair=%.3f 回收=$%.2f pnl=$%+.2f tx=%s",
                        spec.name,
                        eng.slug,
                        me.matched_shares,
                        me.pair_cost,
                        me.released_usdc,
                        me.realized_pnl_usdc,
                        (tx_hash or "")[:14],
                    )
                    self.push.send(
                        format_strategy_merge(
                            strategy=spec.name,
                            window=win_lbl,
                            matched_shares=me.matched_shares,
                            pair_cost=me.pair_cost,
                            released_usdc=me.released_usdc,
                            pnl=me.realized_pnl_usdc,
                            live=True,
                            tx_hash=tx_hash,
                        )
                    )
            try:
                await self.executor.refresh_collateral()
            except Exception:
                pass
        except Exception as exc:
            LOG.warning("[LIVE MERGE ERR] %s %s: %s", spec.name, eng.slug, exc)
        finally:
            self._merge_inflight.discard(mkey)

    async def _execute_live_merge(
        self,
        *,
        spec: StrategySpec,
        eng: PortfolioEngine,
        condition_id: str,
        elapsed_sec: float,
        win_lbl: str,
    ) -> None:
        if not self.executor.has_relayer or not condition_id:
            return
        mkey = (spec.name, eng.slug)
        if mkey in self._merge_inflight:
            return
        matched = min(eng.up_shares, eng.down_shares)
        amount_base = int(math.floor(max(0.0, matched - 1e-4) * 1_000_000))
        if amount_base <= 0:
            return
        merged_shares = amount_base / 1_000_000.0
        self._merge_inflight.add(mkey)
        task = asyncio.create_task(
            self._run_merge_task(
                spec=spec,
                eng=eng,
                condition_id=condition_id,
                amount_base=amount_base,
                merged_shares=merged_shares,
                elapsed_sec=elapsed_sec,
                win_lbl=win_lbl,
            )
        )
        self._merge_tasks.add(task)
        task.add_done_callback(self._merge_tasks.discard)

    async def wait_inflight_merges(self) -> None:
        tasks = list(self._merge_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _symbol_net_delta_usd(self, symbol: str, now_ts: float) -> float:
        """汇总同一标的下所有未到期活跃实盘窗口的净方向敞口（USDC）。"""
        sym = symbol.upper()
        total = 0.0
        for (_sname, slug), eng in self._engines.items():
            if str(getattr(eng, "symbol", "")).upper() != sym:
                continue
            meta = self._win_meta.get(slug) or {}
            end_ep = meta.get("end_epoch")
            if end_ep is not None and now_ts >= float(end_ep):
                continue
            total += float(getattr(eng, "net_delta_usd", 0.0))
        return total

    async def on_market_tick(
        self,
        *,
        spec: StrategySpec,
        tick: Any,
        yes_token_id: str,
        no_token_id: str,
        condition_id: str,
        end_epoch: int,
        min_shares: float,
        tick_size: float,
        win_lbl: str,
    ) -> None:
        if not (spec.enabled and spec.live) or self._halted_reason is not None:
            return
        async with self._lock:
            self._win_meta[tick.slug] = {
                "condition_id": condition_id,
                "end_epoch": int(end_epoch),
                "fee_rate": tick.fee_rate,
                "yes_token_id": yes_token_id,
                "no_token_id": no_token_id,
            }
            eng = self._get_engine(spec, tick.slug)
            for side in ("UP", "DOWN"):
                side_lit: Side = side
                st = self._open_orders.get((spec.name, tick.slug, side_lit))
                if st is not None:
                    await self._poll_single_order(
                        st=st,
                        eng=eng,
                        elapsed_sec=tick.elapsed_sec,
                        fee_rate=tick.fee_rate,
                        win_lbl=win_lbl,
                    )

            for act in eng.on_tick(tick):
                if act.kind == "CANCEL_MAKER" and act.side is not None:
                    st = self._open_orders.get((spec.name, tick.slug, act.side))
                    if st is not None:
                        await self._cancel_live_order(
                            st=st,
                            eng=eng,
                            elapsed_sec=tick.elapsed_sec,
                            fee_rate=tick.fee_rate,
                            win_lbl=win_lbl,
                            reason=act.reason,
                        )
                elif act.kind == "POST_MAKER_BUY" and act.side is not None and act.tag is not None:
                    delta_cap = getattr(eng.cfg, "max_symbol_net_delta_usd", None)
                    if delta_cap is not None and str(act.tag) == "fav_maker":
                        cur_delta = self._symbol_net_delta_usd(tick.symbol, tick.ts)
                        signed_add = (act.price * act.shares) * (
                            1.0 if act.side == "UP" else -1.0
                        )
                        next_delta = cur_delta + signed_add
                        if (
                            abs(next_delta) > float(delta_cap)
                            and abs(next_delta) > abs(cur_delta)
                        ):
                            eng.active_quotes.pop(act.side, None)
                            LOG.info(
                                "[LIVE SKIP-DELTA] %s %s %s: 跨周期净敞口 %.1f->%.1f 超上限 %.1f",
                                spec.name,
                                tick.slug,
                                act.side,
                                cur_delta,
                                next_delta,
                                float(delta_cap),
                            )
                            continue
                    tok = yes_token_id if act.side == "UP" else no_token_id
                    best_ask = tick.yes_ask if act.side == "UP" else tick.no_ask
                    await self._submit_live_maker_buy(
                        spec=spec,
                        eng=eng,
                        side=act.side,
                        token_id=tok,
                        condition_id=condition_id,
                        price=act.price,
                        shares=act.shares,
                        tag=str(act.tag),
                        fair_prob=act.fair_prob,
                        ev=act.ev,
                        min_shares=min_shares,
                        tick_size=tick_size,
                        tick_ts=tick.ts,
                        engine_quote_id=str(getattr(act, "quote_id", "") or ""),
                        best_ask=best_ask,
                    )
                elif act.kind == "MERGE":
                    await self._execute_live_merge(
                        spec=spec,
                        eng=eng,
                        condition_id=condition_id,
                        elapsed_sec=tick.elapsed_sec,
                        win_lbl=win_lbl,
                    )

    async def on_window_settled(
        self,
        *,
        slug: str,
        up_won: bool,
        win_lbl: str,
        settled_ts: float,
        paper_pnls: dict[str, float] | None = None,
    ) -> None:
        # 先等待该窗口在途异步 Merge 完成，确保结算份额精确无竞态
        inflight = [t for t in list(self._merge_tasks) if not t.done()]
        if inflight and any(s == slug for _n, s in self._merge_inflight):
            await asyncio.gather(*inflight, return_exceptions=True)
        async with self._lock:
            matching = [key for key in list(self._engines.keys()) if key[1] == slug]
            seen_names = {key[0] for key in matching}
            # 重启恢复：补结算内存中丢失但 DB 已有真实成交且未入结算表的实盘窗口
            db_strats = self.con.execute(
                """
                SELECT DISTINCT f.strategy_name, f.strategy_kind, f.symbol, f.horizon_min
                FROM strategy_live_fills f
                LEFT JOIN strategy_live_settlements s
                  ON s.strategy_name = f.strategy_name AND s.slug = f.slug
                WHERE f.slug=? AND s.slug IS NULL
                """,
                (slug,),
            ).fetchall()
            for strat_name, strat_kind, sym, hor in db_strats:
                sname = str(strat_name)
                if sname in seen_names:
                    continue
                try:
                    spec = StrategySpec(
                        name=sname,
                        symbol=str(sym),
                        horizon_min=int(hor),
                        taker=False,
                        maker=True,
                        kind=str(strat_kind),
                        live=True,
                    )
                    eng = build_portfolio_engine(spec, slug, live=True)
                    self._hydrate_live_engine(sname, str(strat_kind), slug, eng)
                    self._engines[(sname, slug)] = (str(strat_kind), eng)
                    matching.append((sname, slug))
                    seen_names.add(sname)
                except Exception as exc:
                    LOG.warning("[LIVE HYDRATE SETTLE] %s %s failed: %s", sname, slug, exc)
            meta = self._win_meta.pop(slug, {})
            condition_id = str(meta.get("condition_id") or "")
            end_epoch = int(meta.get("end_epoch") or int(settled_ts))
            fee_rate = float(meta.get("fee_rate") or 0.05)
            outcome = "UP" if up_won else "DOWN"

            for key in matching:
                strat_name, _ = key
                strat_kind, eng = self._engines.pop(key)
                for side in ("UP", "DOWN"):
                    side_lit: Side = side
                    st = self._open_orders.get((strat_name, slug, side_lit))
                    if st is not None:
                        await self._cancel_live_order(
                            st=st,
                            eng=eng,
                            elapsed_sec=float(eng.horizon_min * 60),
                            fee_rate=fee_rate,
                            win_lbl=win_lbl,
                            reason="窗口到期撤单",
                        )
                if not eng.fills:
                    continue
                win_sh = eng.up_shares if up_won else eng.down_shares
                s = eng.settle(up_won)
                redeem_st = "pending" if (win_sh >= 0.01 and condition_id) else "skipped"
                self.con.execute(
                    """
                    INSERT OR REPLACE INTO strategy_live_settlements(
                        strategy_name, strategy_kind, slug, run_tag, symbol, horizon_min,
                        condition_id, end_epoch, settled_ts, up_won,
                        fills_count, maker_fills, taker_fills, merges_count,
                        total_usdc_spent, recycled_usdc, total_fees_usdc,
                        net_pnl_usdc, winning_shares, redeem_status
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        strat_name,
                        strat_kind,
                        s.slug,
                        self.run_tag,
                        s.symbol,
                        s.horizon_min,
                        condition_id,
                        end_epoch,
                        settled_ts,
                        1 if up_won else 0,
                        s.fills_count,
                        s.maker_fills,
                        s.taker_fills,
                        s.merges_count,
                        s.total_usdc_spent,
                        s.recycled_usdc,
                        s.total_fees_usdc,
                        s.net_pnl_usdc,
                        win_sh,
                        redeem_st,
                    ),
                )
                self.con.commit()
                cum_w, cum_l, cum_pnl = self._live_stats(strat_name)
                LOG.info(
                    "[LIVE SETTLE] %s %s -> %s | fills=%d merges=%d "
                    "pnl=$%+.2f | cum=%dW/%dL $%+.2f",
                    strat_name,
                    slug,
                    outcome,
                    s.fills_count,
                    s.merges_count,
                    s.net_pnl_usdc,
                    cum_w,
                    cum_l,
                    cum_pnl,
                )
                self.push.send(
                    format_strategy_settle(
                        strategy=strat_name,
                        window=win_lbl,
                        outcome=outcome,
                        fills_n=s.fills_count,
                        maker_n=s.maker_fills,
                        taker_n=s.taker_fills,
                        merges_n=s.merges_count,
                        recycled_usdc=s.recycled_usdc,
                        round_pnl=s.net_pnl_usdc,
                        cum_w=cum_w,
                        cum_l=cum_l,
                        cum_pnl=cum_pnl,
                        live=True,
                        paper_pnl=(paper_pnls or {}).get(strat_name),
                    )
                )

    async def redeem_due(self) -> int:
        if not self.executor.has_relayer:
            return 0
        now_ep = int(time.time())
        rows = self.con.execute(
            """
            SELECT strategy_name, slug, symbol, condition_id
            FROM strategy_live_settlements
            WHERE redeem_status IN ('pending', 'retry')
              AND winning_shares >= 0.01
              AND condition_id != ''
              AND end_epoch <= ?
              AND redeem_attempts < 5
            """,
            (now_ep - 150,),
        ).fetchall()
        redeemed_n = 0
        for strat_name, slug, sym, cid in rows:
            try:

                def _do_redeem(c: str = str(cid)) -> str | None:
                    handle = self.executor.trader.redeem(condition_id=c)
                    outcome = handle.wait()
                    txh = getattr(outcome, "transaction_hash", None) or getattr(
                        handle, "transaction_hash", None
                    )
                    return str(txh) if txh else None

                txh = await asyncio.to_thread(_do_redeem)
                self.con.execute(
                    """
                    UPDATE strategy_live_settlements
                    SET redeem_status='redeemed', redeem_attempts=redeem_attempts+1,
                        redeem_tx_hash=?
                    WHERE strategy_name=? AND slug=?
                    """,
                    (txh, strat_name, slug),
                )
                self.con.commit()
                redeemed_n += 1
                try:
                    await self.executor.refresh_collateral()
                except Exception:
                    pass
                self.push.send(
                    format_live_redeem(
                        f"[{strat_name}] {sym}",
                        self.executor.collateral_usdc,
                    )
                )
            except Exception as exc:
                LOG.warning("[LIVE REDEEM] %s %s retry: %s", strat_name, slug, exc)
                self.con.execute(
                    """
                    UPDATE strategy_live_settlements
                    SET redeem_status='retry', redeem_attempts=redeem_attempts+1
                    WHERE strategy_name=? AND slug=?
                    """,
                    (strat_name, slug),
                )
                self.con.commit()
        return redeemed_n

    def cancel_all_open_sync(self) -> None:
        for st in list(self._open_orders.values()):
            try:
                self.executor.trader.cancel_order(st.order_id)
                LOG.info("[LIVE SHUTDOWN CANCEL] %s %s", st.strategy_name, st.order_id[:12])
            except Exception:
                pass
            self._release_order(st)
        self._open_orders.clear()

    def digest_map(self) -> dict[str, tuple[int, int, float, int]]:
        rows = self.con.execute(
            """
            SELECT
                strategy_name,
                SUM(CASE WHEN net_pnl_usdc > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN net_pnl_usdc <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(net_pnl_usdc), 0.0),
                COALESCE(SUM(merges_count), 0)
            FROM strategy_live_settlements
            WHERE fills_count > 0
            GROUP BY strategy_name
            ORDER BY strategy_name
            """
        ).fetchall()
        return {
            str(name): (
                int(w or 0),
                int(l_cnt or 0),
                float(pnl or 0.0),
                int(m or 0),
            )
            for name, w, l_cnt, pnl, m in rows
        }

    def digest_lines(self) -> list[str]:
        return [
            f"• 💰[{name}] 实盘 {w}胜{l_cnt}负 ${pnl:+.2f} (Merge {m}次)"
            for name, (w, l_cnt, pnl, m) in self.digest_map().items()
        ]
