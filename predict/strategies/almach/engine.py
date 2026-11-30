"""Almach 复现策略核心引擎（纯确定性、严格因果、100% Buy-Only 状态机）。

本模块不依赖任何网络或数据库 I/O，同时服务于：
1. ``replay.py``（基于 ``data/live_series/*.sqlite3`` 真实盘口录像的严格因果回测）
2. ``runner.py``（实时只读纸盘服务）
3. ``scripts/reactive_framework.py`` 中的 ``kind="almach"`` 适配器
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from predict.strategies.reactive_inplay import polymarket_fee

from .config import AlmachConfig

Side = Literal["UP", "DOWN"]
ActionKind = Literal["POST_MAKER_BUY", "CANCEL_MAKER", "TAKER_BUY", "MERGE"]
Tag = Literal["fav_maker", "mom_taker", "tp_opp_maker", "flip_maker", "flip_taker"]


def floor_tick(price: float, tick: float = 0.01) -> float:
    return round(math.floor((price + 1e-12) / tick) * tick, 4)


def clamp_prob(p: float) -> float:
    return min(0.995, max(0.005, float(p)))


def estimate_flb_fair_prob(
    *,
    p_base_up: float,
    market_mid_up: float | None,
    elapsed_ratio: float,
    cfg: AlmachConfig,
) -> float:
    """结合理论概率与经验 Favorite-Longshot Bias 校正，输出 Up 方向公允概率。

    实证结论（基于 @almach 21,095 笔无偏成交审计）：
    Polymarket 5m/15m 盘面在领先方价格位于 [0.75, 0.95] 且窗口进入中后段时，
    市场隐含胜率系统性低于真实结算胜率约 2~5 pp。
    我们仅在 ``p_base`` 与盘口领先方向一致时施加有上界的温和校正，防止过拟合。
    """
    p_up = clamp_prob(p_base_up)
    if market_mid_up is None or cfg.flb_strength <= 0.0:
        return p_up
    mid = clamp_prob(market_mid_up)
    # 仅当领先方超过 0.70 且时间已推进，才启用温和的 FLB 偏向修正
    time_weight = min(1.0, max(0.0, (elapsed_ratio - 0.10) / 0.70))
    if mid >= 0.70 and p_up >= 0.65:
        # 越接近 0.85~0.92，相对尾部低估越显著；临近 0.99 时自然收敛到 0
        raw_boost = cfg.flb_strength * (mid - 0.65) * (1.0 - mid) * 2.5 * time_weight
        boost = min(cfg.flb_max_boost, max(0.0, raw_boost))
        return clamp_prob(p_up + boost)
    if mid <= 0.30 and p_up <= 0.35:
        dn_mid = 1.0 - mid
        raw_boost = cfg.flb_strength * (dn_mid - 0.65) * (1.0 - dn_mid) * 2.5 * time_weight
        boost = min(cfg.flb_max_boost, max(0.0, raw_boost))
        return clamp_prob(p_up - boost)
    return p_up


@dataclass(frozen=True)
class AlmachTick:
    """单个因果决策切片。"""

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
    ret5_bps: float = 0.0
    ret60_bps: float = 0.0
    btc_tbi_15s: float = 0.0
    model_age_hours: float = 0.0
    spot_sigma_1s_bps: float | None = None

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
class RestingQuote:
    """挂在 CLOB 上的被动限价买单（100% post_only BUY）。"""

    quote_id: str
    side: Side
    limit_px: float
    shares: float
    tag: Tag
    posted_ts: float
    eligible_ts: float
    fair_prob: float
    edge: float


@dataclass(frozen=True)
class AlmachAction:
    """引擎产出的原子动作（绝不包含 SELL）。"""

    kind: ActionKind
    side: Side | None = None
    price: float = 0.0
    shares: float = 0.0
    tag: Tag | None = None
    quote_id: str = ""
    reason: str = ""
    fair_prob: float = 0.0
    ev: float = 0.0


@dataclass(frozen=True)
class FillEvent:
    ts: float
    slug: str
    symbol: str
    horizon_min: int
    elapsed_sec: float
    side: Side
    role: Literal["MAKER", "TAKER"]
    tag: Tag
    price: float
    shares: float
    usdc_cost: float
    fee_usdc: float
    rebate_usdc: float
    fair_prob: float
    ev: float


@dataclass(frozen=True)
class MergeEvent:
    ts: float
    slug: str
    symbol: str
    horizon_min: int
    elapsed_sec: float
    matched_shares: float
    pair_cost: float
    cost_basis_usdc: float
    released_usdc: float
    realized_pnl_usdc: float


@dataclass(frozen=True)
class WindowSummary:
    slug: str
    symbol: str
    horizon_min: int
    up_won: bool
    fills_count: int
    maker_fills: int
    taker_fills: int
    merges_count: int
    total_usdc_spent: float
    peak_capital_usdc: float
    recycled_usdc: float
    total_fees_usdc: float
    total_rebates_usdc: float
    merged_pnl_usdc: float
    settlement_pnl_usdc: float
    net_pnl_usdc: float
    dual_sided: bool
    had_up: bool
    had_down: bool


@dataclass
class AlmachWindowEngine:
    """单一 5m/15m 窗口的 Almach 状态机。"""

    slug: str
    symbol: str
    horizon_min: int
    cfg: AlmachConfig = field(default_factory=AlmachConfig)

    # 活跃持仓库存（Merge 后同步扣减，用于精准追踪实时净敞口与资金占用）
    up_shares: float = 0.0
    up_cost_usdc: float = 0.0
    down_shares: float = 0.0
    down_cost_usdc: float = 0.0

    # 窗口累计统计
    total_usdc_spent: float = 0.0
    total_shares_bought: float = 0.0
    peak_capital_usdc: float = 0.0
    recycled_usdc: float = 0.0
    merged_pnl_usdc: float = 0.0
    total_fees_usdc: float = 0.0
    total_rebates_usdc: float = 0.0
    maker_fill_count: int = 0
    taker_entry_count: int = 0
    flip_count: int = 0
    window_locked: bool = False
    had_up: bool = False
    had_down: bool = False

    # 挂单与冷却状态
    active_quotes: dict[Side, RestingQuote] = field(default_factory=dict)
    last_quote_ts: dict[Side, float] = field(default_factory=dict)
    last_fill_px: dict[Side, float] = field(default_factory=dict)
    _seq: int = 0

    fills: list[FillEvent] = field(default_factory=list)
    merges: list[MergeEvent] = field(default_factory=list)

    @property
    def up_avg_cost(self) -> float:
        return self.up_cost_usdc / self.up_shares if self.up_shares > 1e-9 else 0.0

    @property
    def down_avg_cost(self) -> float:
        return self.down_cost_usdc / self.down_shares if self.down_shares > 1e-9 else 0.0

    @property
    def net_up_shares(self) -> float:
        """正数=净多 Up，负数=净多 Down。"""
        return self.up_shares - self.down_shares

    @property
    def current_tied_capital(self) -> float:
        return self.up_cost_usdc + self.down_cost_usdc

    @property
    def net_delta_usd(self) -> float:
        """当前单窗口净方向敞口（USDC，正=净多 UP，负=净多 DOWN）。"""
        return self.up_cost_usdc - self.down_cost_usdc

    @property
    def remaining_usdc_budget(self) -> float:
        return max(0.0, self.cfg.max_window_usdc - self.current_tied_capital)

    @property
    def remaining_share_budget(self) -> float:
        return max(0.0, self.cfg.max_window_shares - max(self.up_shares, self.down_shares))

    def _next_quote_id(self, side: Side) -> str:
        self._seq += 1
        return f"{self.slug}:{side}:{self._seq}"

    def _side_bid(self, tick: AlmachTick, side: Side) -> float | None:
        return tick.yes_bid if side == "UP" else tick.no_bid

    def _side_ask(self, tick: AlmachTick, side: Side) -> float | None:
        return tick.yes_ask if side == "UP" else tick.no_ask

    def _aligned_open_bps(self, tick: AlmachTick, side: Side) -> float:
        return tick.spot_ret_open_bps if side == "UP" else -tick.spot_ret_open_bps

    def _aligned_ret3(self, tick: AlmachTick, side: Side) -> float:
        return tick.ret3_bps if side == "UP" else -tick.ret3_bps

    def _aligned_ret5(self, tick: AlmachTick, side: Side) -> float:
        val = float(getattr(tick, "ret5_bps", 0.0) or 0.0)
        return val if side == "UP" else -val

    def _aligned_ret60(self, tick: AlmachTick, side: Side) -> float:
        val = float(getattr(tick, "ret60_bps", 0.0) or 0.0)
        return val if side == "UP" else -val

    def _aligned_tbi(self, tick: AlmachTick, side: Side) -> float:
        val = float(getattr(tick, "btc_tbi_15s", 0.0) or 0.0)
        return val if side == "UP" else -val

    def _aligned_slope(self, tick: AlmachTick, side: Side) -> float:
        return tick.slope_5s if side == "UP" else -tick.slope_5s

    def _fair_up(self, tick: AlmachTick) -> float:
        # 始终保持模型与实时 BS 50/50 融合（v4.2 实证：高波期滞后纯 BS 误差显著大于模型）
        p_base = 0.5 * clamp_prob(tick.p_bs_up) + 0.5 * clamp_prob(tick.p_model_up)
        return estimate_flb_fair_prob(
            p_base_up=p_base,
            market_mid_up=tick.mid_yes,
            elapsed_ratio=tick.elapsed_ratio,
            cfg=self.cfg,
        )

    def _lead_z_ok(self, tick: AlmachTick, side: Side) -> bool:
        """波动率归一化领先校验：aligned_spot_ret_open_bps / (sigma_1s_bps * sqrt(secs_left))。"""
        if self.cfg.min_lead_z is None:
            return True
        sig = getattr(tick, "spot_sigma_1s_bps", None)
        if sig is None or float(sig) <= 1e-6:
            return True
        lead_bps = self._aligned_open_bps(tick, side)
        denom = float(sig) * math.sqrt(max(10.0, float(tick.secs_left)))
        return (lead_bps / denom) >= float(self.cfg.min_lead_z)

    def _clip_shares_for_budget(self, price: float, target_usdc: float) -> float:
        if price <= 0.005:
            return 0.0
        avail_usdc = min(target_usdc, self.remaining_usdc_budget)
        if avail_usdc < 1.0:
            return 0.0
        shares = min(avail_usdc / price, self.remaining_share_budget)
        return round(shares, 4) if shares >= 1.0 else 0.0

    def _check_quote_cancels(self, tick: AlmachTick, fair_up: float) -> list[AlmachAction]:
        """对现有挂单做 TTL、逆向选择急撤、价格偏离保护。"""
        actions: list[AlmachAction] = []
        for side in list(self.active_quotes.keys()):
            q = self.active_quotes[side]
            p_side = fair_up if side == "UP" else (1.0 - fair_up)
            ret3_s = self._aligned_ret3(tick, side)
            bid_s = self._side_bid(tick, side)
            reason = ""
            if tick.secs_left < self.cfg.cancel_all_secs_left:
                reason = "临近到期强制全撤"
            elif self.window_locked and q.tag != "tp_opp_maker":
                reason = "亏损 Merge 后窗口锁仓撤单"
            elif tick.secs_left < self.cfg.stop_new_entry_secs_left and q.tag == "fav_maker":
                reason = "临近到期撤单"
            elif tick.ts - q.posted_ts >= self.cfg.quote_ttl_sec:
                reason = "挂单超时撤单"
            elif q.tag != "tp_opp_maker" and ret3_s <= -self.cfg.cancel_ret3_bps:
                reason = f"3秒现货反向 {ret3_s:+.1f}bp 防逆向选择急撤"
            elif q.tag == "fav_maker" and p_side < q.limit_px + 0.001:
                reason = f"公允价 {p_side:.3f} 跌破挂单价 {q.limit_px:.3f}"
            elif q.tag == "tp_opp_maker":
                opp_net = self.down_shares if side == "UP" else self.up_shares
                if opp_net < 1.0:
                    reason = "对侧已无净敞口"
            elif bid_s is not None and self.cfg.smart_reprice and q.tag == "fav_maker":
                ask_s = self._side_ask(tick, side)
                cand_raw = min(bid_s, p_side - self.cfg.fav_min_edge)
                if ask_s is not None:
                    cand_raw = min(cand_raw, ask_s - self.cfg.tick_size)
                cand_lim = floor_tick(cand_raw, self.cfg.tick_size)
                if (
                    cand_lim >= q.limit_px + self.cfg.reprice_step - 1e-9
                    and cand_lim <= self.cfg.fav_max_px
                ):
                    reason = f"智能重报上移 {q.limit_px:.2f}->{cand_lim:.2f}"
            elif bid_s is not None and not self.cfg.smart_reprice and bid_s > q.limit_px + 0.03:
                reason = f"买一上移至 {bid_s:.2f}，重报挂单"

            if reason:
                del self.active_quotes[side]
                actions.append(
                    AlmachAction(
                        kind="CANCEL_MAKER",
                        side=side,
                        price=q.limit_px,
                        shares=q.shares,
                        tag=q.tag,
                        quote_id=q.quote_id,
                        reason=reason,
                    )
                )
        return actions

    def on_tick(self, tick: AlmachTick) -> list[AlmachAction]:
        """接收一个实时/回放行情切片，输出原子动作列表（永不产出 SELL）。"""
        actions: list[AlmachAction] = []
        fair_up = self._fair_up(tick)

        # 1) 优先处理盘中 MERGE（释放资金、降低保证金占用）
        if self.cfg.enable_mid_merge and tick.secs_left >= self.cfg.min_merge_secs_left:
            matched = min(self.up_shares, self.down_shares)
            if matched >= self.cfg.min_merge_shares:
                actions.append(
                    AlmachAction(
                        kind="MERGE",
                        shares=round(matched, 4),
                        reason=f"盘中合成平仓 Merge {matched:.2f} 对",
                    )
                )

        # 2) 检查现有挂单是否需要撤单保护
        actions.extend(self._check_quote_cancels(tick, fair_up))

        # 3) 窗口开盘防逆向选择静默期 / 尾盘封仓期 / 亏损 Merge 锁仓
        min_elapsed = self.cfg.min_elapsed_for(tick.horizon_min)
        maker_time_ok = tick.secs_left >= self.cfg.stop_new_entry_secs_left
        taker_time_ok = tick.secs_left >= self.cfg.taker_stop_for()
        if tick.elapsed_sec < min_elapsed or (not maker_time_ok and not taker_time_ok):
            return actions
        if self.window_locked:
            return actions
        utc_scale = self.cfg.utc_size_scale(tick.ts)

        # 4) 引擎 C1：赢家锁利（当已有净敞口且反边跌至 <= tp_opp_max_px，挂 Maker 接反边准备 Merge）
        if maker_time_ok and self.cfg.enable_tp_opp_maker and abs(self.net_up_shares) >= 1.0:
            held_side: Side = "UP" if self.net_up_shares > 0 else "DOWN"
            opp_side: Side = "DOWN" if held_side == "UP" else "UP"
            held_qty = abs(self.net_up_shares)
            held_avg = self.up_avg_cost if held_side == "UP" else self.down_avg_cost
            opp_bid = self._side_bid(tick, opp_side)
            if (
                opp_bid is not None
                and opp_bid <= self.cfg.tp_opp_max_px
                and (held_avg + opp_bid) <= self.cfg.tp_max_pair_cost
                and opp_side not in self.active_quotes
                and tick.ts - self.last_quote_ts.get(opp_side, 0.0) >= self.cfg.quote_cooldown_sec
            ):
                # 锁利单买反边成本极低（<=4c）且直接降风险，不应被满仓开仓预算锁死
                opp_ask = self._side_ask(tick, opp_side)
                raw_px = min(opp_bid, self.cfg.tp_opp_max_px)
                if opp_ask is not None:
                    raw_px = min(raw_px, opp_ask - self.cfg.tick_size)
                limit_px = floor_tick(raw_px, self.cfg.tick_size)
                if limit_px >= self.cfg.tick_size:
                    shares = round(held_qty, 4) if held_qty >= 1.0 else 0.0
                    if shares >= 1.0:
                        qid = self._next_quote_id(opp_side)
                        self.active_quotes[opp_side] = RestingQuote(
                            quote_id=qid,
                            side=opp_side,
                            limit_px=limit_px,
                            shares=shares,
                            tag="tp_opp_maker",
                            posted_ts=tick.ts,
                            eligible_ts=tick.ts + self.cfg.maker_latency_sec,
                            fair_prob=1.0 - (fair_up if held_side == "UP" else 1.0 - fair_up),
                            edge=1.0 - (held_avg + limit_px),
                        )
                        self.last_quote_ts[opp_side] = tick.ts
                        actions.append(
                            AlmachAction(
                                kind="POST_MAKER_BUY",
                                side=opp_side,
                                price=limit_px,
                                shares=shares,
                                tag="tp_opp_maker",
                                quote_id=qid,
                                reason=(
                                    f"锁利挂反边 {opp_side} @{limit_px:.2f} "
                                    f"(pair={held_avg + limit_px:.3f})"
                                ),
                                fair_prob=1.0 - (fair_up if held_side == "UP" else 1.0 - fair_up),
                                ev=1.0 - (held_avg + limit_px),
                            )
                        )

        # 5) 引擎 C2：反转止损 / 反手切强侧（买高概率新强侧替代割肉卖出）
        if (
            self.cfg.enable_flip_hedge
            and self.flip_count < self.cfg.max_flips_per_window
            and abs(self.net_up_shares) >= 1.0
        ):
            held_side = "UP" if self.net_up_shares > 0 else "DOWN"
            opp_side = "DOWN" if held_side == "UP" else "UP"
            held_qty = abs(self.net_up_shares)
            opp_bid = self._side_bid(tick, opp_side)
            opp_ask = self._side_ask(tick, opp_side)
            opp_fair = fair_up if opp_side == "UP" else (1.0 - fair_up)
            opp_lead = self._aligned_open_bps(tick, opp_side)
            opp_ret3 = self._aligned_ret3(tick, opp_side)
            target_shares = held_qty * (1.0 + max(0.0, self.cfg.flip_overshoot_ratio))

            # 若行情强烈反转且反边已进入高概率区
            if (
                opp_fair >= self.cfg.flip_min_prob
                and opp_lead >= self.cfg.flip_min_spot_lead_bps
                and opp_ret3 >= -self.cfg.cancel_ret3_bps
            ):
                # 5a) 优先检查是否满足极少数高确定性 Taker 反手
                if (
                    taker_time_ok
                    and self.cfg.flip_allow_taker
                    and opp_ask is not None
                    and self.cfg.flip_min_px <= opp_ask <= self.cfg.flip_max_px
                    and self.taker_entry_count < self.cfg.max_taker_entries + 1
                ):
                    fee = float(polymarket_fee(opp_ask, tick.fee_rate))
                    ev = opp_fair - opp_ask - fee
                    if ev >= self.cfg.flip_taker_min_ev:
                        shares = min(
                            target_shares,
                            self._clip_shares_for_budget(opp_ask, target_shares * opp_ask),
                        )
                        if shares >= 1.0:
                            actions.append(
                                AlmachAction(
                                    kind="TAKER_BUY",
                                    side=opp_side,
                                    price=opp_ask,
                                    shares=shares,
                                    tag="flip_taker",
                                    reason=(
                                        f"反手吃新强侧 {opp_side} @{opp_ask:.2f} "
                                        f"(ev={ev * 100:+.1f}c)"
                                    ),
                                    fair_prob=opp_fair,
                                    ev=ev,
                                )
                            )
                            return actions

                # 5b) 默认：挂被动 Maker 买反边新强侧
                if (
                    maker_time_ok
                    and opp_bid is not None
                    and self.cfg.flip_min_px <= opp_bid <= self.cfg.flip_max_px
                    and opp_side not in self.active_quotes
                    and tick.ts - self.last_quote_ts.get(opp_side, 0.0)
                    >= self.cfg.quote_cooldown_sec
                ):
                    raw_px = min(opp_bid, opp_fair - self.cfg.fav_min_edge)
                    if opp_ask is not None:
                        raw_px = min(raw_px, opp_ask - self.cfg.tick_size)
                    limit_px = floor_tick(raw_px, self.cfg.tick_size)
                    if self.cfg.flip_min_px <= limit_px <= self.cfg.flip_max_px:
                        shares = min(
                            target_shares,
                            self._clip_shares_for_budget(limit_px, target_shares * limit_px),
                        )
                        if shares >= 1.0:
                            qid = self._next_quote_id(opp_side)
                            ev = opp_fair - limit_px
                            self.active_quotes[opp_side] = RestingQuote(
                                quote_id=qid,
                                side=opp_side,
                                limit_px=limit_px,
                                shares=shares,
                                tag="flip_maker",
                                posted_ts=tick.ts,
                                eligible_ts=tick.ts + self.cfg.maker_latency_sec,
                                fair_prob=opp_fair,
                                edge=ev,
                            )
                            self.last_quote_ts[opp_side] = tick.ts
                            actions.append(
                                AlmachAction(
                                    kind="POST_MAKER_BUY",
                                    side=opp_side,
                                    price=limit_px,
                                    shares=shares,
                                    tag="flip_maker",
                                    quote_id=qid,
                                    reason=(
                                        f"反手挂新强侧 {opp_side} @{limit_px:.2f} "
                                        f"(fair={opp_fair:.3f})"
                                    ),
                                    fair_prob=opp_fair,
                                    ev=ev,
                                )
                            )

        # 6) 引擎 B：选择性高动量 Taker / 大单狙击（复现 1.5% 极高胜率 Taker + >=500sh 动量共振）
        total_entries_ok = (
            self.cfg.max_total_entries is None
            or (self.maker_fill_count + self.taker_entry_count) < self.cfg.max_total_entries
        )
        if (
            taker_time_ok
            and total_entries_ok
            and utc_scale > 0.0
            and self.cfg.enable_mom_taker
            and self.taker_entry_count < self.cfg.max_taker_entries
            and self.remaining_usdc_budget >= self.cfg.maker_clip_usd * utc_scale
        ):
            best_taker: AlmachAction | None = None
            for side in ("UP", "DOWN"):
                side_lit: Side = side
                ask = self._side_ask(tick, side_lit)
                if ask is None or not (self.cfg.taker_min_px <= ask <= self.cfg.taker_max_px):
                    continue
                p_side = fair_up if side_lit == "UP" else (1.0 - fair_up)
                if p_side < self.cfg.taker_min_prob:
                    continue
                ret3_s = self._aligned_ret3(tick, side_lit)
                slope_s = self._aligned_slope(tick, side_lit)
                lead_s = self._aligned_open_bps(tick, side_lit)
                if (
                    ret3_s < self.cfg.taker_min_ret3_bps
                    or slope_s < self.cfg.taker_min_slope_5s
                    or lead_s < self.cfg.min_spot_lead_bps
                    or not self._lead_z_ok(tick, side_lit)
                ):
                    continue
                if self.cfg.taker_min_tbi is not None:
                    if self._aligned_tbi(tick, side_lit) < self.cfg.taker_min_tbi:
                        continue
                vel60_s = self._aligned_ret60(tick, side_lit)
                if (
                    self.cfg.taker_min_vel60_bps is not None
                    and vel60_s < self.cfg.taker_min_vel60_bps
                ):
                    continue
                if (
                    self.cfg.taker_max_vel60_bps is not None
                    and vel60_s > self.cfg.taker_max_vel60_bps
                ):
                    continue
                fee = float(polymarket_fee(ask, tick.fee_rate))
                ev = p_side - ask - fee
                if not (self.cfg.taker_min_ev <= ev <= self.cfg.taker_max_ev):
                    continue
                # 若已有逆向持仓，交由上面的 flip 模块处理，不在这里重复加仓
                if (side_lit == "UP" and self.net_up_shares < -1.0) or (
                    side_lit == "DOWN" and self.net_up_shares > 1.0
                ):
                    continue
                target_usdc = self.cfg.maker_clip_usd * self.cfg.taker_size_mult * utc_scale
                shares = self._clip_shares_for_budget(ask, target_usdc)
                if shares < 1.0:
                    continue
                cand = AlmachAction(
                    kind="TAKER_BUY",
                    side=side_lit,
                    price=ask,
                    shares=shares,
                    tag="mom_taker",
                    reason=(
                        f"动量狙击 {side_lit} @{ask:.2f} "
                        f"(fair={p_side:.3f}, ev={ev * 100:+.1f}c, ret3={ret3_s:+.1f}bp)"
                    ),
                    fair_prob=p_side,
                    ev=ev,
                )
                if best_taker is None or cand.ev > best_taker.ev:
                    best_taker = cand
            if best_taker is not None:
                # 发射 Taker 前先撤掉活跃被动挂单，并立即 return 防止同 tick 落入 Step 7 双开
                for q_side in list(self.active_quotes.keys()):
                    q = self.active_quotes.pop(q_side)
                    actions.append(
                        AlmachAction(
                            kind="CANCEL_MAKER",
                            side=q_side,
                            price=q.limit_px,
                            shares=q.shares,
                            tag=q.tag,
                            quote_id=q.quote_id,
                            reason="动量 Taker 触发，先撤被动挂单防双开",
                        )
                    )
                actions.append(best_taker)
                return actions

        # 7) 引擎 A：高概率强侧被动 Maker（0% 手续费，吃 75-95c 散户彩票偏好 + 盘口价差）
        max_maker_fills = self.cfg.max_maker_fills_for(self.horizon_min)
        if (
            maker_time_ok
            and total_entries_ok
            and utc_scale > 0.0
            and self.cfg.enable_fav_maker
            and self.maker_fill_count < max_maker_fills
            and self.remaining_usdc_budget >= 2.0
        ):
            # 仅对当前领先方报价（避免双边中段同时挂单被逆向选择）
            lead_side: Side = "UP" if fair_up >= 0.5 else "DOWN"
            p_lead = fair_up if lead_side == "UP" else (1.0 - fair_up)
            bid = self._side_bid(tick, lead_side)
            lead_bps = self._aligned_open_bps(tick, lead_side)
            ret3_lead = self._aligned_ret3(tick, lead_side)
            fav_min_px = self.cfg.fav_min_px_for(self.horizon_min)
            fav_min_prob = self.cfg.fav_min_prob_for(self.horizon_min)

            can_quote = (
                bid is not None
                and lead_side not in self.active_quotes
                and tick.ts - self.last_quote_ts.get(lead_side, 0.0) >= self.cfg.quote_cooldown_sec
                and p_lead >= fav_min_prob
                and lead_bps >= self.cfg.min_spot_lead_bps
                and self._lead_z_ok(tick, lead_side)
                and ret3_lead > -self.cfg.cancel_ret3_bps
                and fav_min_px <= bid <= self.cfg.fav_max_px
            )
            eff_pb_px = self.cfg.pullback_min_px
            sig_1s = getattr(tick, "spot_sigma_1s_bps", None)
            if (
                self.cfg.high_vol_pullback_sigma_bps is not None
                and sig_1s is not None
                and float(sig_1s) >= self.cfg.high_vol_pullback_sigma_bps
            ):
                eff_pb_px = min(eff_pb_px, self.cfg.high_vol_pullback_min_px)
            if (
                can_quote
                and bid is not None
                and self.cfg.max_ret5_pullback_bps is not None
                and bid >= eff_pb_px
                and self._aligned_ret5(tick, lead_side) > self.cfg.max_ret5_pullback_bps
            ):
                can_quote = False
            if can_quote and bid is not None:
                ask = self._side_ask(tick, lead_side)
                raw_px = min(bid, p_lead - self.cfg.fav_min_edge)
                if ask is not None:
                    raw_px = min(raw_px, ask - self.cfg.tick_size)
                limit_px = floor_tick(raw_px, self.cfg.tick_size)
                # 防 1s 自撤循环：若公允封顶导致挂单价已落后买一超过 max_bid_lag_on_post，直接跳过
                lag_ok = (
                    self.cfg.max_bid_lag_on_post is None
                    or (bid - limit_px) <= self.cfg.max_bid_lag_on_post + 1e-9
                )
                # 防同侧向下接飞刀：若已持有同侧仓位且新价低于上次成交价，禁止逆势加仓
                prev_px = self.last_fill_px.get(lead_side)
                same_inv = self.up_shares if lead_side == "UP" else self.down_shares
                knife_blocked = (
                    self.cfg.forbid_same_side_knife
                    and same_inv > 1.0
                    and prev_px is not None
                    and limit_px < prev_px + self.cfg.same_side_add_min_step
                )
                if (
                    lag_ok
                    and not knife_blocked
                    and fav_min_px <= limit_px <= self.cfg.fav_max_px
                    and (p_lead - limit_px) >= self.cfg.fav_min_edge
                ):
                    shares = self._clip_shares_for_budget(
                        limit_px, self.cfg.maker_clip_usd * utc_scale
                    )
                    if shares >= 1.0:
                        qid = self._next_quote_id(lead_side)
                        ev = p_lead - limit_px
                        self.active_quotes[lead_side] = RestingQuote(
                            quote_id=qid,
                            side=lead_side,
                            limit_px=limit_px,
                            shares=shares,
                            tag="fav_maker",
                            posted_ts=tick.ts,
                            eligible_ts=tick.ts + self.cfg.maker_latency_sec,
                            fair_prob=p_lead,
                            edge=ev,
                        )
                        self.last_quote_ts[lead_side] = tick.ts
                        actions.append(
                            AlmachAction(
                                kind="POST_MAKER_BUY",
                                side=lead_side,
                                price=limit_px,
                                shares=shares,
                                tag="fav_maker",
                                quote_id=qid,
                                reason=(
                                    f"强侧Maker挂单 {lead_side} @{limit_px:.2f} "
                                    f"(fair={p_lead:.3f}, edge={ev * 100:+.1f}c)"
                                ),
                                fair_prob=p_lead,
                                ev=ev,
                            )
                        )

        return actions

    def apply_fill(
        self,
        *,
        ts: float,
        elapsed_sec: float,
        side: Side,
        role: Literal["MAKER", "TAKER"],
        tag: Tag,
        price: float,
        shares: float,
        fee_rate: float,
        fair_prob: float,
        ev: float,
        count_fill: bool = True,
    ) -> FillEvent:
        """记录一笔已成交的 BUY 订单（严格 100% BUY），更新库存与资金峰值。"""
        usdc_cost = price * shares
        fee_usdc = 0.0 if role == "MAKER" else float(polymarket_fee(price, fee_rate)) * shares
        rebate_usdc = usdc_cost * (self.cfg.maker_rebate_bps / 10_000.0) if role == "MAKER" else 0.0

        if side == "UP":
            self.up_shares += shares
            self.up_cost_usdc += usdc_cost
            self.had_up = True
        else:
            self.down_shares += shares
            self.down_cost_usdc += usdc_cost
            self.had_down = True

        self.total_usdc_spent += usdc_cost
        self.total_shares_bought += shares
        self.total_fees_usdc += fee_usdc
        self.total_rebates_usdc += rebate_usdc
        self.peak_capital_usdc = max(self.peak_capital_usdc, self.current_tied_capital)
        self.last_fill_px[side] = price

        if role == "MAKER":
            if count_fill:
                self.maker_fill_count += 1
            self.active_quotes.pop(side, None)
        else:
            if count_fill:
                self.taker_entry_count += 1
        if count_fill and tag in ("flip_maker", "flip_taker"):
            self.flip_count += 1

        event = FillEvent(
            ts=ts,
            slug=self.slug,
            symbol=self.symbol,
            horizon_min=self.horizon_min,
            elapsed_sec=elapsed_sec,
            side=side,
            role=role,
            tag=tag,
            price=price,
            shares=shares,
            usdc_cost=usdc_cost,
            fee_usdc=fee_usdc,
            rebate_usdc=rebate_usdc,
            fair_prob=fair_prob,
            ev=ev,
        )
        self.fills.append(event)
        return event

    def apply_merge(
        self,
        *,
        ts: float,
        elapsed_sec: float,
        max_shares: float | None = None,
    ) -> MergeEvent | None:
        """将当前等量的 Up + Down 份额在盘中合成 MERGE 为 1.00 USDC/对，立刻释放资金。"""
        matched = min(self.up_shares, self.down_shares)
        if max_shares is not None:
            matched = min(matched, max(0.0, float(max_shares)))
        if matched < 1e-6:
            return None
        up_avg = self.up_avg_cost
        dn_avg = self.down_avg_cost
        pair_cost = up_avg + dn_avg
        cost_basis = matched * pair_cost
        released = matched * 1.0
        pnl = released - cost_basis

        self.up_shares = max(0.0, self.up_shares - matched)
        self.up_cost_usdc = max(0.0, self.up_cost_usdc - matched * up_avg)
        self.down_shares = max(0.0, self.down_shares - matched)
        self.down_cost_usdc = max(0.0, self.down_cost_usdc - matched * dn_avg)
        if self.up_shares < 1e-7:
            self.up_shares = 0.0
            self.up_cost_usdc = 0.0
        if self.down_shares < 1e-7:
            self.down_shares = 0.0
            self.down_cost_usdc = 0.0

        self.recycled_usdc += released
        self.merged_pnl_usdc += pnl
        if self.cfg.lock_after_loss_merge and pair_cost > 1.0 + 1e-9:
            self.window_locked = True

        evt = MergeEvent(
            ts=ts,
            slug=self.slug,
            symbol=self.symbol,
            horizon_min=self.horizon_min,
            elapsed_sec=elapsed_sec,
            matched_shares=matched,
            pair_cost=pair_cost,
            cost_basis_usdc=cost_basis,
            released_usdc=released,
            realized_pnl_usdc=pnl,
        )
        self.merges.append(evt)
        return evt

    def settle(self, up_won: bool) -> WindowSummary:
        """到期结算剩余未 Merge 的单边持仓，产出精确守恒的窗口报表。"""
        self.active_quotes.clear()
        payout = self.up_shares if up_won else self.down_shares
        remaining_cost = self.up_cost_usdc + self.down_cost_usdc
        settlement_pnl = payout - remaining_cost
        net_pnl = (
            self.merged_pnl_usdc + settlement_pnl - self.total_fees_usdc + self.total_rebates_usdc
        )
        return WindowSummary(
            slug=self.slug,
            symbol=self.symbol,
            horizon_min=self.horizon_min,
            up_won=up_won,
            fills_count=len(self.fills),
            maker_fills=self.maker_fill_count,
            taker_fills=self.taker_entry_count,
            merges_count=len(self.merges),
            total_usdc_spent=self.total_usdc_spent,
            peak_capital_usdc=self.peak_capital_usdc,
            recycled_usdc=self.recycled_usdc,
            total_fees_usdc=self.total_fees_usdc,
            total_rebates_usdc=self.total_rebates_usdc,
            merged_pnl_usdc=self.merged_pnl_usdc,
            settlement_pnl_usdc=settlement_pnl,
            net_pnl_usdc=net_pnl,
            dual_sided=self.had_up and self.had_down,
            had_up=self.had_up,
            had_down=self.had_down,
        )


def config_from_spec(spec: Any, *, live: bool = False) -> AlmachConfig:
    """将框架层的 StrategySpec 映射为纯 AlmachConfig（纸盘/实盘共用映射）。"""
    extra = getattr(spec, "extra", {}) or {}
    preset_name = extra.get("preset", "enhanced")
    base = AlmachConfig.preset(str(preset_name)) if isinstance(preset_name, str) else AlmachConfig()
    overrides: dict[str, Any] = {
        "maker_clip_usd": float(spec.stake_usd),
        "enable_fav_maker": bool(spec.maker),
        "enable_mom_taker": bool(spec.taker),
        "max_maker_fills": max(1, int(spec.max_maker_fills)),
        "max_taker_entries": int(spec.max_taker_entries),
        "taker_min_ev": max(base.taker_min_ev, float(spec.taker_min_ev)),
        "fav_min_edge": float(spec.maker_min_ev),
        "max_window_usdc": float(
            extra.get("max_window_usdc", max(60.0, float(spec.stake_usd) * 6.0))
        ),
        "max_window_shares": float(
            extra.get("max_window_shares", max(90.0, float(spec.stake_usd) * 9.0))
        ),
    }
    for key in (
        "min_elapsed_5m",
        "min_elapsed_15m",
        "stop_new_entry_secs_left",
        "taker_stop_secs_left",
        "cancel_all_secs_left",
        "toxic_utc_hours",
        "toxic_hour_scale",
        "fav_min_px",
        "fav_max_px",
        "fav_min_prob",
        "fav_min_px_5m",
        "fav_min_prob_5m",
        "max_maker_fills_5m",
        "max_total_entries",
        "flb_strength",
        "flb_max_boost",
        "min_spot_lead_bps",
        "min_lead_z",
        "quote_ttl_sec",
        "quote_cooldown_sec",
        "max_bid_lag_on_post",
        "smart_reprice",
        "reprice_step",
        "cancel_ret3_bps",
        "max_ret5_pullback_bps",
        "pullback_min_px",
        "high_vol_pullback_sigma_bps",
        "high_vol_pullback_min_px",
        "forbid_same_side_knife",
        "taker_min_ret3_bps",
        "taker_min_slope_5s",
        "taker_min_tbi",
        "taker_min_vel60_bps",
        "taker_max_vel60_bps",
        "taker_size_mult",
        "enable_tp_opp_maker",
        "tp_opp_max_px",
        "tp_max_pair_cost",
        "enable_flip_hedge",
        "flip_min_px",
        "flip_max_px",
        "flip_min_prob",
        "flip_overshoot_ratio",
        "flip_allow_taker",
        "max_flips_per_window",
        "lock_after_loss_merge",
        "enable_mid_merge",
        "min_merge_shares",
        "min_merge_secs_left",
        "max_symbol_net_delta_usd",
        "max_portfolio_net_delta_usd",
        "maker_rebate_bps",
    ):
        if key in extra:
            val = extra[key]
            base_val = getattr(base, key)
            if val is None:
                overrides[key] = None
            elif isinstance(base_val, bool):
                overrides[key] = bool(val)
            elif isinstance(base_val, tuple):
                overrides[key] = tuple(int(x) for x in val)
            elif isinstance(base_val, int) or key in (
                "max_maker_fills_5m",
                "max_total_entries",
                "max_flips_per_window",
            ):
                overrides[key] = int(val)
            else:
                overrides[key] = float(val)
    cfg = replace(base, **overrides)
    if not live:
        return cfg
    live_clip = float(extra.get("live_clip_usd", cfg.maker_clip_usd))
    live_max_win = float(extra.get("live_max_window_usdc", cfg.max_window_usdc))
    live_max_sh = float(extra.get("live_max_window_shares", cfg.max_window_shares))
    live_allow_taker = bool(extra.get("live_allow_taker", False))
    live_max_fills = int(extra.get("live_max_maker_fills", cfg.max_maker_fills))
    return replace(
        cfg,
        maker_clip_usd=live_clip,
        max_window_usdc=live_max_win,
        max_window_shares=live_max_sh,
        max_maker_fills=max(1, live_max_fills),
        enable_mom_taker=live_allow_taker and cfg.enable_mom_taker,
        flip_allow_taker=live_allow_taker and cfg.flip_allow_taker,
    )


def build_almach_engine(spec: Any, slug: str, live: bool = False) -> AlmachWindowEngine:
    """供框架层 portfolio_runtime 注册调用的纯引擎工厂。"""
    return AlmachWindowEngine(
        slug=slug,
        symbol=str(spec.symbol),
        horizon_min=int(spec.horizon_min),
        cfg=config_from_spec(spec, live=live),
    )
