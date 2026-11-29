# Almach 复现策略操盘规范与架构说明

本文档定义 `predict/strategies/almach/` 的完整交易逻辑、状态机规则、参数预设，以及在统一多策略框架（`ReactivePaperService`）中的集成方式。

---

## 1. 策略核心哲学

1. **95%+ 被动 Maker 为骨**：绝大部分成交通过 `post_only` 限价买单完成，享受 **0% Maker 手续费** 并叠加 Maker 返佣潜力；仅在极端现货动量与定价偏差共振时才动用少量 Taker 吃单。
2. **聚焦高概率强侧 Favorite-Longshot Bias**：在窗口进入中后段后，于领先方 `[74¢, 95¢]` 价格带持续承接散户低估的强侧筹码，赚取结构性概率折价 + 盘口价差。
3. **100% Buy-Only 合成平仓 + 盘中 `MERGE`**：永不在 CLOB 主动 `SELL` 砸盘。
   - **赢家锁利**：持仓强侧胜率扩大、反边跌至 `<= 4¢` 且 `pair_cost <= 0.97` 时，挂 Maker 买反边并在盘中直接 `MERGE` 回收资金。
   - **反转止损 / 反手**：行情逆转导致反边进入 `[74¢, 95¢]` 且现货与概率共振确认时，直接买入新强侧完成合成止损（并可选按 `flip_overshoot_ratio` 超配吃新强侧 Alpha），随后盘中 `MERGE` 释放保证金。
4. **修复原版三大失血点**：
   - 开盘静默保护（`5m` 前 30s、`15m` 前 60s 不挂裸单）；
   - 现货 3s 反向急跌 `>= 4 bp` 立即撤单保护；
   - 禁止同侧逆势向下接飞刀（`forbid_same_side_knife=True`）；
   - 严格单窗口最大占用资金（`max_window_usdc`）与最大股数（`max_window_shares`）双封顶。

---

## 2. 定价与信号规则

### 2.1 公允概率估计（`estimate_flb_fair_prob`）
- 基底概率：`p_base_up = 0.5 * (p_bs_up + p_model_up)`（当市场无 LightGBM 模型如 `BTC 5m` 时，自动退化为实时滚动波动率 `p_bs_up`）。
- 受控 FLB 偏置校正：仅当盘口中价 `mid >= 0.70` 且 `p_base` 同向时，按窗口推进比例 `elapsed_ratio` 施加有上界（`flb_max_boost <= 0.035`）的温和校正。

### 2.2 四引擎状态机（`AlmachWindowEngine.on_tick`）
每个决策 tick 严格按以下因果优先级执行：
1. **盘中 `MERGE` 检查**：若 `secs_left >= min_merge_secs_left` 且 `min(up_shares, down_shares) >= min_merge_shares`，立即发出 `MERGE`，将配对份额按 `$1.00/对` 转为自由资金并结转已实现盈亏。
2. **挂单风控撤单**：TTL 超时（20s）、现货 3s 反向超 `cancel_ret3_bps`、公允价跌破挂单价、买一向上偏离超 `3¢`、或尾盘封仓期（`< 20s`）时立即撤单。
3. **开盘静默门控**：`elapsed < min_elapsed` 或 `secs_left < stop_new_entry_secs_left` 时禁止新开仓。
4. **赢家锁利反边挂单 (`tp_opp_maker`)**：持有净敞口且反边买一 `<= tp_opp_max_px`（默认 `0.04`）、`avg_cost + opp_bid <= 0.97` 时，挂等量反边 Maker 买单。
5. **反转合成止损/反手 (`flip_maker` / `flip_taker`)**：反边进入 `[74¢, 95¢]`、公允概率 `>= 0.78` 且现货领先 `>= 2 bp` 时，买反边对冲并触发后续 `MERGE`。
6. **高动量 Taker 狙击 (`mom_taker`)**：`ret3 >= 3.5 bp`、`slope_5s >= 0.10`、扣费后净 EV `>= 2.0¢`、公允概率 `>= 0.62` 时按 `taker_size_mult` 放大下单。
7. **高概率强侧 Maker (`fav_maker`)**：领先方买一落在 `[74¢, 95¢]`、`p_fair >= 0.76`、现货顺向领先 `>= 1 bp`、净边际 `>= fav_min_edge` 且未触发接飞刀禁令时，挂 `post_only BUY`。

---

## 3. 内置预设对比

| 预设 | 适用场景 | 关键差异 |
|---|---|---|
| `enhanced`（默认） | `BTC 15m` / `BTC 5m` 均衡主力 | 完整四引擎 + 开盘静默 + 禁接飞刀 + `74–95¢` 强侧 Maker + 反边 Merge |
| `maker-only` | `BTC 5m` / `ETH 15m` 极低费率纸盘 | 关闭 Taker（0% 手续费），纯高概率 Maker + 反边 Merge |
| `conservative` | 极低回撤验证 | `80–95¢` 高门槛 + 45s/120s 更长静默期 + 严格 1:1 对冲 |
| `replica` | 对照基准（贴近 `@almach` 原版） | 允许开盘 5s/15s 介入、允许同侧补仓、`65–96¢` 更宽挂单带 |

---

## 4. 多策略共享框架集成拓扑

在统一服务 `scripts/reactive_paper_service.py` 中：
- **框架基础设施层（全局唯一实例，所有策略共用）**：
  - 单进程互斥锁（`ProcessLock`）与代理客户端（`httpx.AsyncClient`）；
  - 行情订阅层：Binance Spot WS + Binance Perp WS + Chainlink RTDS WS + Coinbase WS + Polymarket CLOB WS + Gamma 市场发现与官方结算；
  - 统一存储层：单一 SQLite（`reactive_paper.sqlite3`），所有策略共用 `windows / market_ticks / decision_tape`，按 `strategy_name` 隔离 `taker_trades / maker_orders / almach_fills / almach_merges / almach_settlements`；
  - 统一推送层：单一 Telegram 通道，所有消息头部标注 `[strategy_name]`，每 30 分钟汇总分策略战绩。
- **策略插件层**：
  - 允许在同一市场（如 `BTC 15m`、`ETH 15m`）同时并行运行不同类型策略（如 `btc-15m [v38]` 实盘/纸盘 + `almach-btc-15m [almach]` 纸盘），并支持无 LightGBM 模型的市场（如 `BTC 5m`）直接用框架共享实时 `p_bs` 驱动 `almach-btc-5m`。
