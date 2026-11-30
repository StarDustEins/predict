"""Almach 复现策略配置。

将 @almach 的四大核心机制（高概率强侧 Maker、选择性动量 Taker/大单、
100% 只买不卖 + 反边合成平仓 + 盘中 Merge 回收资金、严格单场封顶）
抽象为可参数化、可回测、可实盘迁移的配置对象。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AlmachConfig:
    """Almach 策略全参数配置（所有价格均为 0~1 概率坐标）。"""

    # --- 1. 开盘防逆向选择窗口与尾盘保护（避开 @almach 0-30s 亏损区与 >=300s 过期毒流） ---
    min_elapsed_5m: float = 30.0
    min_elapsed_15m: float = 60.0
    stop_new_entry_secs_left: float = 20.0
    # Taker 独立尾盘截止时间（None 沿用 stop_new_entry_secs_left；v3 放开至 4s）
    taker_stop_secs_left: float | None = None
    # 临近到期强制全撤全部被动挂单（含 tp/flip），堵住 >=300s 过期撤单延迟漏损
    cancel_all_secs_left: float = 3.0
    # 毒流 UTC 时段过滤（如 (23, 0, 1, 2) 对应美盘退场 + UTC 日线换手毒流期；空元组表示禁用）
    toxic_utc_hours: tuple[int, ...] = ()
    # 毒流时段仓位缩放：0.0 表示暂停新开仓（仍允许 MERGE/撤单），0.25 表示缩至 25%
    toxic_hour_scale: float = 0.0

    # --- 2. 引擎 A：高概率强侧被动 Maker（核心盈利压舱石） ---
    enable_fav_maker: bool = True
    fav_min_px: float = 0.74
    fav_max_px: float = 0.95
    fav_min_prob: float = 0.76
    # 5m 独立首仓门槛（None 沿用 fav_min_px / fav_min_prob；实证 5m 80-95c +6.3pp）
    fav_min_px_5m: float | None = None
    fav_min_prob_5m: float | None = None
    fav_min_edge: float = 0.005
    # 经验 Favorite-Longshot Bias 校正强度（高概率端散户系统性低估胜率）
    flb_strength: float = 0.20
    flb_max_boost: float = 0.035
    min_spot_lead_bps: float = 1.0
    # 波动率归一化领先门槛（None 禁用；v4.2=0.55，自动在高波期抬高 bp 门槛防噪声）
    min_lead_z: float | None = None
    maker_clip_usd: float = 20.0
    max_maker_fills: int = 8
    max_maker_fills_5m: int | None = None
    # 单窗口 Maker+Taker 总入场上限（None 不限；v4.2=1 严格互斥杜绝同窗双开）
    max_total_entries: int | None = None
    quote_ttl_sec: float = 20.0
    quote_cooldown_sec: float = 6.0
    # 挂单防自撤保护：限制挂单价落后买一最大价差（None 不限制；v4.1=0.03 消除 1s 自撤循环）
    max_bid_lag_on_post: float | None = None
    # 智能重报：开启后仅当新目标挂单价 >= 原挂单价 + reprice_step 时才撤单追价
    smart_reprice: bool = False
    reprice_step: float = 0.03
    # 撤单保护：现货 3s 反向急跌超过阈值时立刻撤掉挂单，防止被延迟 Taker 吃豆腐
    cancel_ret3_bps: float = 4.0
    # 高位微回踩接针过滤（None 禁用；v4 在 bid>=0.78 时要求 5s 同向位移 <= 1.0bp）
    max_ret5_pullback_bps: float | None = None
    pullback_min_px: float = 0.78
    # 高波自适应防假突破（v4.3：当 120s 实时 sigma >= 阈值时自动将回踩防线放宽至 0.66）
    high_vol_pullback_sigma_bps: float | None = None
    high_vol_pullback_min_px: float = 0.66
    # 禁止同侧逆势补仓（消除 @almach 同侧 scale-in 逆向选择漏损）
    forbid_same_side_knife: bool = True
    same_side_add_min_step: float = 0.02

    # --- 3. 引擎 B：高确信度动量 Taker / 大单狙击（~2%-6% 成交占比） ---
    enable_mom_taker: bool = True
    taker_min_px: float = 0.50
    taker_max_px: float = 0.92
    taker_min_prob: float = 0.62
    taker_min_ev: float = 0.020
    taker_max_ev: float = 0.25
    taker_min_ret3_bps: float = 3.5
    taker_min_slope_5s: float = 0.10
    # Sweet-Spot 波段订单流/60s 速度过滤（None 禁用；v4 限定 tbi>=0.20 且 vel60 ∈ [3, 20]bp）
    taker_min_tbi: float | None = None
    taker_min_vel60_bps: float | None = None
    taker_max_vel60_bps: float | None = None
    taker_size_mult: float = 2.5
    max_taker_entries: int = 1

    # --- 4. 引擎 C：100% Buy-Only 反边合成平仓 + 盘中 MERGE ---
    # 4a. 赢家锁利：反边跌到极低价（<=4c，避开 5-15c 亏损带）时挂 Maker 接反边并 Merge
    enable_tp_opp_maker: bool = True
    tp_opp_max_px: float = 0.04
    tp_max_pair_cost: float = 0.97

    # 4b. 反转止损/反手：原方向失效且反边强势确认进入 [74c, 95c] 时买反边合成止损+切强侧
    enable_flip_hedge: bool = True
    flip_min_px: float = 0.74
    flip_max_px: float = 0.95
    flip_min_prob: float = 0.78
    flip_min_spot_lead_bps: float = 2.0
    # 0.0 = 严格 1:1 对冲锁死；>0 = 反手超配吃新强侧 Alpha（例如 0.25 表示超配 25%）
    flip_overshoot_ratio: float = 0.0
    flip_allow_taker: bool = False
    flip_taker_min_ev: float = 0.015
    # 反手防连环拉锯熔断：单窗口最多允许反手次数 & 触发亏损 Merge 后是否锁死本窗口不再新开仓
    max_flips_per_window: int = 99
    lock_after_loss_merge: bool = False

    # 4c. 盘中 MERGE 资金回收
    enable_mid_merge: bool = True
    min_merge_shares: float = 5.0
    min_merge_secs_left: float = 10.0

    # --- 5. 引擎 D：严格单场封顶 + 跨周期组合 Delta 风控 ---
    max_window_usdc: float = 120.0
    max_window_shares: float = 180.0
    # 同币种跨 5m/15m/1h 同向净敞口硬上限（USD，None 表示不限制）
    max_symbol_net_delta_usd: float | None = None
    # 全组合跨币种（如 BTC+ETH）同向净敞口硬上限（USD，None 表示不限制）
    max_portfolio_net_delta_usd: float | None = None
    tick_size: float = 0.01
    # 纸面回测撮合延迟与保守假设
    maker_latency_sec: float = 0.5
    taker_latency_sec: float = 1.2
    maker_rebate_bps: float = 0.0  # 保守默认 0（不含返佣，纯验证盘面 Alpha）

    def min_elapsed_for(self, horizon_min: int) -> float:
        return self.min_elapsed_5m if horizon_min <= 5 else self.min_elapsed_15m

    def fav_min_px_for(self, horizon_min: int) -> float:
        if horizon_min <= 5 and self.fav_min_px_5m is not None:
            return self.fav_min_px_5m
        return self.fav_min_px

    def fav_min_prob_for(self, horizon_min: int) -> float:
        if horizon_min <= 5 and self.fav_min_prob_5m is not None:
            return self.fav_min_prob_5m
        return self.fav_min_prob

    def max_maker_fills_for(self, horizon_min: int) -> int:
        if horizon_min <= 5 and self.max_maker_fills_5m is not None:
            return self.max_maker_fills_5m
        return self.max_maker_fills

    def taker_stop_for(self) -> float:
        return (
            self.stop_new_entry_secs_left
            if self.taker_stop_secs_left is None
            else self.taker_stop_secs_left
        )

    def utc_size_scale(self, ts: float) -> float:
        """根据 UTC 小时返回仓位缩放系数（默认全时段 1.0）。"""
        if not self.toxic_utc_hours:
            return 1.0
        hour = int((ts // 3600) % 24)
        if hour in self.toxic_utc_hours:
            return max(0.0, min(1.0, self.toxic_hour_scale))
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def preset(cls, name: str) -> AlmachConfig:
        """内置对比预设：

        - ``enhanced``（默认）：完整四引擎 + 修复开盘 0-30s 与同侧接飞刀失血点。
        - ``replica``：更贴近 @almach 原版行为（开盘 5s 即可介入、允许更宽价格带与 0.25 反手超配）。
        - ``maker-only``：纯高概率强侧 Maker + 反边 Merge（关闭 Taker，极致低费率）。
        - ``maker-v2``：24h 全量盘口消融验证后的低回撤档（74-82c、flb=0、单窗 1 笔 $10、
          关闭负 EV 反边锁利）。
        - ``conservative``：高门槛 80-95c 强侧 Maker + 严格 1:1 对冲。
        - ``v3``（``v3-balanced``）：基于 168k 全量持仓 + 65k 逐笔复盘的升级版——放开尾盘
          6s/4s 黄金窗（3s 强制全撤）、5m/15m 分层开仓带（5m 抬至 80-95c）、屏蔽 UTC 23-02
          毒流时段、单窗反手上限 1 次 + 亏损 Merge 锁窗、关闭负 EV 反边锁利、跨周期 Delta 封顶。
        - ``v3-maker``：v3 纯 0 费 Maker 档（关闭 Taker，极致低费率低回撤）。
        - ``v4``（``v4-hybrid-knee``）：544 组多目标帕累托消融全局拐点（100% 盲测留存）——
          价格带优化为 66–92¢(15m)/70–92¢(5m)、现货位移门槛抬至 3.0bp、关闭负 EV 反手对冲、
          高位(>=78¢)要求 5s 微回踩(<=1bp)、单窗 1 笔低回撤 + 极严苛 Sweet-Spot 动量 Taker
          （60s 速度 3–20bp 且 15s 主动买流 >=0.20 且净 EV >=2.5¢）。
        - ``v4-maker-knee``：v4 纯 0 费 Maker 拐点档（关闭 Taker，极低回撤、抗 3s 延迟）。
        """
        key = name.strip().lower()
        if key == "enhanced":
            return cls()
        if key in ("v4", "v4-hybrid-knee"):
            return cls(
                min_elapsed_5m=30.0,
                min_elapsed_15m=60.0,
                stop_new_entry_secs_left=6.0,
                taker_stop_secs_left=4.0,
                cancel_all_secs_left=3.0,
                toxic_utc_hours=(23, 0, 1, 2),
                toxic_hour_scale=0.0,
                fav_min_px=0.66,
                fav_max_px=0.92,
                fav_min_prob=0.69,
                fav_min_px_5m=0.70,
                fav_min_prob_5m=0.72,
                fav_min_edge=0.005,
                flb_strength=0.20,
                flb_max_boost=0.035,
                min_spot_lead_bps=3.0,
                min_lead_z=0.55,
                quote_ttl_sec=25.0,
                max_bid_lag_on_post=0.03,
                smart_reprice=True,
                reprice_step=0.04,
                max_ret5_pullback_bps=1.0,
                pullback_min_px=0.78,
                high_vol_pullback_sigma_bps=0.75,
                high_vol_pullback_min_px=0.66,
                maker_clip_usd=10.0,
                max_maker_fills=1,
                max_maker_fills_5m=1,
                max_total_entries=1,
                forbid_same_side_knife=True,
                enable_mom_taker=True,
                taker_min_px=0.50,
                taker_max_px=0.92,
                taker_min_prob=0.62,
                taker_min_ev=0.025,
                taker_min_tbi=0.20,
                taker_min_vel60_bps=3.0,
                taker_max_vel60_bps=20.0,
                taker_size_mult=1.5,
                max_taker_entries=1,
                enable_tp_opp_maker=False,
                enable_flip_hedge=False,
                flip_allow_taker=False,
                max_flips_per_window=1,
                lock_after_loss_merge=True,
                enable_mid_merge=True,
                min_merge_secs_left=5.0,
                max_window_usdc=40.0,
                max_window_shares=65.0,
                max_symbol_net_delta_usd=60.0,
            )
        if key == "v4-maker-knee":
            return cls(
                min_elapsed_5m=30.0,
                min_elapsed_15m=60.0,
                stop_new_entry_secs_left=6.0,
                taker_stop_secs_left=6.0,
                cancel_all_secs_left=3.0,
                toxic_utc_hours=(23, 0, 1, 2),
                toxic_hour_scale=0.0,
                fav_min_px=0.66,
                fav_max_px=0.92,
                fav_min_prob=0.69,
                fav_min_px_5m=0.70,
                fav_min_prob_5m=0.72,
                fav_min_edge=0.005,
                flb_strength=0.20,
                flb_max_boost=0.035,
                min_spot_lead_bps=3.0,
                min_lead_z=0.55,
                quote_ttl_sec=25.0,
                max_bid_lag_on_post=0.03,
                smart_reprice=True,
                reprice_step=0.04,
                max_ret5_pullback_bps=1.0,
                pullback_min_px=0.78,
                high_vol_pullback_sigma_bps=0.75,
                high_vol_pullback_min_px=0.66,
                maker_clip_usd=10.0,
                max_maker_fills=1,
                max_maker_fills_5m=1,
                max_total_entries=1,
                forbid_same_side_knife=True,
                enable_mom_taker=False,
                enable_tp_opp_maker=False,
                enable_flip_hedge=False,
                flip_allow_taker=False,
                max_flips_per_window=1,
                lock_after_loss_merge=True,
                enable_mid_merge=True,
                min_merge_secs_left=5.0,
                max_window_usdc=20.0,
                max_window_shares=32.0,
                max_symbol_net_delta_usd=30.0,
            )
        if key in ("v3", "v3-balanced"):
            return cls(
                min_elapsed_5m=30.0,
                min_elapsed_15m=60.0,
                stop_new_entry_secs_left=6.0,
                taker_stop_secs_left=4.0,
                cancel_all_secs_left=3.0,
                toxic_utc_hours=(23, 0, 1, 2),
                toxic_hour_scale=0.0,
                fav_min_px=0.74,
                fav_max_px=0.95,
                fav_min_prob=0.76,
                fav_min_px_5m=0.80,
                fav_min_prob_5m=0.82,
                fav_min_edge=0.005,
                flb_strength=0.20,
                flb_max_boost=0.035,
                maker_clip_usd=15.0,
                max_maker_fills=2,
                max_maker_fills_5m=1,
                forbid_same_side_knife=True,
                enable_mom_taker=True,
                taker_min_px=0.50,
                taker_max_px=0.92,
                taker_min_prob=0.62,
                taker_min_ev=0.020,
                taker_size_mult=2.5,
                max_taker_entries=1,
                enable_tp_opp_maker=False,
                enable_flip_hedge=True,
                flip_min_px=0.74,
                flip_max_px=0.95,
                flip_min_prob=0.78,
                flip_overshoot_ratio=0.0,
                flip_allow_taker=False,
                max_flips_per_window=1,
                lock_after_loss_merge=True,
                enable_mid_merge=True,
                min_merge_secs_left=5.0,
                max_window_usdc=45.0,
                max_window_shares=75.0,
                max_symbol_net_delta_usd=100.0,
            )
        if key == "v3-maker":
            return cls(
                min_elapsed_5m=30.0,
                min_elapsed_15m=60.0,
                stop_new_entry_secs_left=6.0,
                taker_stop_secs_left=6.0,
                cancel_all_secs_left=3.0,
                toxic_utc_hours=(23, 0, 1, 2),
                toxic_hour_scale=0.0,
                fav_min_px=0.74,
                fav_max_px=0.95,
                fav_min_prob=0.76,
                fav_min_px_5m=0.80,
                fav_min_prob_5m=0.82,
                fav_min_edge=0.005,
                flb_strength=0.20,
                flb_max_boost=0.035,
                maker_clip_usd=15.0,
                max_maker_fills=2,
                max_maker_fills_5m=1,
                forbid_same_side_knife=True,
                enable_mom_taker=False,
                enable_tp_opp_maker=False,
                enable_flip_hedge=True,
                flip_min_px=0.74,
                flip_max_px=0.95,
                flip_min_prob=0.78,
                flip_overshoot_ratio=0.0,
                flip_allow_taker=False,
                max_flips_per_window=1,
                lock_after_loss_merge=True,
                enable_mid_merge=True,
                min_merge_secs_left=5.0,
                max_window_usdc=45.0,
                max_window_shares=75.0,
                max_symbol_net_delta_usd=100.0,
            )
        if key == "replica":
            return cls(
                min_elapsed_5m=5.0,
                min_elapsed_15m=15.0,
                fav_min_px=0.65,
                fav_max_px=0.96,
                fav_min_prob=0.67,
                fav_min_edge=0.002,
                forbid_same_side_knife=False,
                tp_opp_max_px=0.08,
                flip_overshoot_ratio=0.25,
                flip_allow_taker=True,
                max_window_usdc=200.0,
                max_window_shares=300.0,
            )
        if key == "maker-only":
            return cls(
                enable_mom_taker=False,
                flip_allow_taker=False,
            )
        if key == "maker-v2":
            return cls(
                fav_min_px=0.74,
                fav_max_px=0.82,
                fav_min_prob=0.76,
                fav_min_edge=0.010,
                flb_strength=0.0,
                maker_clip_usd=10.0,
                max_maker_fills=1,
                enable_mom_taker=False,
                enable_tp_opp_maker=False,
                enable_flip_hedge=False,
                flip_allow_taker=False,
                max_window_usdc=10.0,
                max_window_shares=16.0,
            )
        if key == "conservative":
            return cls(
                min_elapsed_5m=45.0,
                min_elapsed_15m=120.0,
                fav_min_px=0.80,
                fav_max_px=0.95,
                fav_min_prob=0.82,
                fav_min_edge=0.010,
                enable_mom_taker=False,
                tp_opp_max_px=0.03,
                flip_overshoot_ratio=0.0,
                max_window_usdc=80.0,
                max_window_shares=120.0,
            )
        raise ValueError(
            f"未知 almach 预设: {name}"
            "（可选: enhanced / v3 / v3-maker / v4 / v4-hybrid-knee / v4-maker-knee / "
            "replica / maker-only / maker-v2 / conservative）"
        )
