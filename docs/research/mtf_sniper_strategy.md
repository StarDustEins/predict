# `mtf_sniper` 多周期趋势 + 结算倒计时双轨狙击策略研究与基准报告

> **日期**：`2026-12-06`  
> **基准代码基线**：`StarDustEins/mtf-sniper`（commit `ab26081`，未修改任何生产源码、测试或配置文件）  
> **执行引擎**：NautilusTrader `2.0.0rc10` 原生 `BacktestEngine`（`StaticLatencyModel` + `ProbabilityPriceFeeModel`）  
> **核心模块**：[`mtf_trend.py`](../../src/poly_mm/mtf_trend.py)、[`sniper_state_machine.py`](../../src/poly_mm/sniper_state_machine.py)、[`pricing.py`](../../src/poly_mm/pricing.py)、[`backtest.py`](../../src/poly_mm/backtest.py)、[`config.py`](../../src/poly_mm/config.py)  
> **评估配置**：[`btc_15m_mtf_sniper_paper.json`](../../config/btc_15m_mtf_sniper_paper.json)、[`btc_15m_mtf_sniper_compounding.json`](../../config/btc_15m_mtf_sniper_compounding.json)、[`btc_1h_mtf_sniper_paper.json`](../../config/btc_1h_mtf_sniper_paper.json)、[`btc_1h_mtf_sniper_compounding.json`](../../config/btc_1h_mtf_sniper_compounding.json)（对比基线 [`btc_15m.json`](../../config/btc_15m.json) 与 [`btc_1h.json`](../../config/btc_1h.json)）  
> **Buy-Only 不变量校验**：全部基准、消融与 CLI 回测共 40+ 次 NautilusTrader `BacktestEngine` 运行均严格断言 `sell_orders_submitted == 0`（**100% 零卖单**）

---

## 核心结论摘要

1. **BTC 15m Sniper 基准表现强劲且延迟鲁棒**：
   - 在 `32` 窗口确定性 Sniper 基准（`seed=42`）下，`btc_15m_mtf_sniper_paper.json`（固定 `10/20` 份）在 `40ms / 120ms / 600ms` 对称延迟下分别实现 **`+$99.68`（`+28.69%` 成本 ROI，`92.9%` 胜率，最大回撤 `$12.83`）**、**`+$99.68`** 与 **`+$101.10`**（`0` SELL）；在 `base=20ms` 延迟体系下全档位稳定输出 **`+$102.26`（`93.1%` 胜率）**。
   - `btc_15m_mtf_sniper_compounding.json`（初始资金 `$100.00`，`120ms` 延迟）净值增长至 **`$175.96`**（`+$75.96`，账户收益率 **`+75.96%`**，成本 ROI **`+30.87%`**，峰值 `$175.96`，最大回撤 **`$7.70` / `7.33%`**，胜率 `92.9%`，`7M / 44T`，`0` SELL）。
2. **双轨协同与执行模式消融验证设计有效性**：
   - 在 BTC 15m Sniper 基准（`n=32, 120ms`）上，**Hybrid 双轨**（`+$99.68`）显著超越单轨 **Dip-Only**（`+$74.69`，最高单笔资本效率 `+56.42%` ROI、回撤仅 `$3.60`）与 **Settle-Only**（`+$43.14`，`+15.58%` ROI）；**Maker-Only** 以零手续费录得 **`+$66.64`（`+41.54%` ROI）**，而 **Taker-Only** 以更高成交率录得 **`+$103.42`（`+26.75%` ROI，费用 `$4.78`）**。
   - **默认关闭止损（`sniper_enable_stop_loss = false`）得到强证**：开启合成止损后，15m Sniper 基准 PnL 从 **`+$99.68`（DD `$12.83`）** 骤降至 **`+$6.01`（DD `$40.82`）**，原因是 Track A 逢低吸筹天然处于回撤瞬间，合成止损会在趋势恢复前将正 EV 仓位提前砍在底部。
3. **Standard Multi-Regime 压力套件下大幅优于遗留 `favorite_mm`，但暴露出明确校准问题**：
   - 在 `generate_multi_regime_windows`（`120ms`）下，`mtf_sniper` 在 15m（`24w`）录得 `-$77.15`（`-24.86%` ROI，`58.3%` WR），显著优于 `btc_15m.json` 的 `-$3,126.30`（`-29.70%` ROI，`19.1%` WR）与同仓位 `10/20` 归一基线 `-$169.34`（`-28.25%` ROI）；在 1h（`16w`）录得 `-$19.64`（`-9.25%` ROI，`62.5%` WR），大幅优于 `btc_1h.json` 的 `-$159.34`（`-44.34%` ROI，`0.0%` WR）。
4. **重点暴露 4 项工程发现与校准建议（供协调器与下轮迭代重点审查）**：
   - **[校准问题 #1] BTC 1h 配置在低波震荡区出现波动率坍缩 + Track B 过交易**：`btc_1h_mtf_sniper_paper.json` 在 1h Sniper 基准（`24w`）中 `trend_dip`（`+$47.11`, `6W/0L`）与 `settle_lag`（`+$28.31`, `6W/0L`）全胜，但在 `chop_whipsaw` 亏损 `-$40.66`（`2W/4L`）且在 `toxic_shock` 亏损 `-$15.53`（`1W/3L`），拉低总 PnL 至 `+$19.23`（`68.2%` WR）。根因在于 `min_sigma_1m_bps=10` 过低引发实现波动率坍缩、产生虚假 EV，且 Track B 未做震荡过滤而 `sniper_settle_max_tau_sec=300s` 过宽（仅将 `min_sigma_1m_bps` 提至 `18` 即可将 1h PnL 拉升至 **`+$47.33` / `82.4%` WR**）。
   - **[校准问题 #2] BTC 1h 复利配置遭遇回撤相位错配**：`btc_1h_mtf_sniper_compounding.json` 净值 `$100.00 -> $99.67`（`-$0.33`，峰值 `$120.03`，DD `16.97%`），劣于固定仓位 `+$19.23`，因 `toxic_shock` 后的回撤刹车与波动率节流将 `clip` 压至 `5.0` 下限（恰好撞上高赔率 `trend_dip` 窗口），回血恢复 `clip=8.0` 后又撞上 `chop/toxic` 亏损。
   - **[基准/模型差异 #3] Standard Multi-Regime 的 `single_reversal` 亏损 `100%` 来自 Track B 与合成盘口定价口径差异**：`single_reversal` 合成盘口使用 `twap_window_sec=0` 与固定 `22 bps` 波动率，而 `mtf_sniper` 使用 `60s TWAP` + `0.8σ` + `10 bps` 下限，导致在确定性尾盘反转前被诱发满仓 Taker 买入并归零。
   - **[轻量 CLI 缺陷 #4] `poly-mm paper --dry-run` 仍初始化 SQLite `TradeStore`**：与 `live --dry-run` 不同，`paper --dry-run` 未跳过 `TradeStore` 初始化，会在并发干跑时触发 `sqlite3.OperationalError: database is locked` 并在 `data/paper/` 落盘数据库。

---

## 1. 策略总览与第一性原理设计

### 1.1 为什么在 BTC 15m / 1h 市场引入 `mtf_sniper`？

传统的 `favorite_mm`（`WindowStateMachine`）本质上是**连续被动做市商（Passive Favorite-Side MM）**：在窗口大部分时间内持续在优势侧贴顶挂 Maker 买单，依赖零售流动性与 `TP_LOCK + Merge` 赚取价差，并通过 `SOFT_SL / HARD_SL` 应对单边反转。这一架构在 5m 市场经过 `C7` 加固后具备良好表现，但在 **BTC 15m / 1h** 市场面临两类结构性痛点：

1. **长窗口盘口流动性稀疏与逆向选择放大**：15m/1h 窗口持续 `900s / 3,600s`，持续挂单暴露在多次宏观翻转（`flips >= 1`）与突发消息冲击下，被扫单后的反转止损成本远高于 5m。
2. **定价滞后集中出现在两类离散微结构事件中**：
   - **事件 A（趋势回调恐慌错价）**：当 15m/1h 宏观趋势明确向上/向下时，1m/5m 级别的短暂技术性回调常触发 Polymarket 散户情绪化抛盘，使优势侧二元期权价格短时大幅低于真实条件概率。
   - **事件 B（结算倒计时 + Chainlink 60s TWAP 锁定滞后）**：Polymarket BTC Up/Down 合约以收盘前 60 秒 Chainlink TWAP 结算。进入末段倒计时（特别是 $\tau < 60\text{s}$ 的 TWAP 锁定区）后，已锁定的时间加权均价令剩余有效方差以 $\tau^3$ 速率坍缩，而人工或慢速做市商的 CLOB 卖盘往往滞后于物理公允概率 `3¢–7¢`。

因此，`mtf_sniper`（`SniperWindowStateMachine`）放弃“全时段持续挂单做市”，转为**低频、高确信度、严格正 EV 门控的双轨 Buy-Only 狙击架构**，仅在数学期望覆盖动态手续费与安全边际时出击，且单个窗口最多成交 `sniper_max_entries_per_window = 2` 笔、严禁反向加仓（`sniper_no_opposite_build`）与卖空（`0 SELL`）。

### 1.2 决策优先级与严格因果架构

`SniperWindowStateMachine` 继承自 `WindowStateMachine`，保持 **零 I/O、纯确定性、严格因果（严禁任何未来 bar 或未来 tick 泄露）** 与 **$O(1)$ K 线内热路径**（闭合 K 线的 EMA9/EMA21 与斜率按 `(closed_bar_count, last_closed_close_ns)` 缓存，仅在 K 线收盘瞬间重算）。每次行情更新遵循严格优先级：

```mermaid
flowchart TD
    A["Spot Tick / L1 Book Update (Strictly Causal)"] --> B["更新 TwapTracker(60s), VolEstimator, MAEngine(1m/5m/15m/1h), SpotShockMonitor"]
    B --> C["计算 SettlementTiming + MultiTimeframeTrendSnapshot + p_model_up"]
    C --> D{"Priority 1: Extreme-Tail TP_LOCK?"}
    D -- "opp_ask <= 0.02 且名义 >= $1.02 (IOC) 或 opp_bid <= 0.02 (Maker)" --> E["锁仓 + Gasless Merge 回收 $1.00/份"]
    D -- 否 --> F{"Priority 2: Opt-in Stop-Loss? (默认关闭)"}
    F -- "开启且触发 Soft/Hard SL" --> G["合成买对手盘止损"]
    F -- 否 --> H["在途 BUILD 挂单保护 (tau截断 / EV衰减 / SpotShock撤单)"]
    H --> I{"入场总闸门 (冷却 / 在途Taker / 笔数上限 / 库存上限)"}
    I -- 阻断 --> J["IDLE / 撤单"]
    I -- 放行 --> K{"Track B: Settlement Countdown & 60s TWAP Lock-In"}
    K -- "tau ∈ [min, max], p_side >= 0.78, 1m无反向急杀, EV达标" --> L["优先 Taker IOC 吃滞后卖盘, 其次 Maker Post-Only"]
    K -- 未触发 --> M{"Track A: Trend-Aligned Dip Value Snipe"}
    M -- "非震荡, |macro|>=0.25, dip_z>=0.80, 无MA阻力墙, 无SpotShock, EV达标" --> N["深度错价 Taker IOC, 否则 Maker Post-Only 接针"]
    M -- 未触发 --> O["超时清理 stale_order / IDLE"]
```

---

## 2. 数学规范

### 2.1 多周期（`1m / 5m / 15m / 1h`）严格因果趋势与回调指标

设当前现货价为 $S_t$，1 分钟基准波动率取实现波动率、1m ATR 与 `5 bps` 地板的极大值：

$$\sigma_{1\text{m}} = \max(\hat{\sigma}_{1\text{m}}, \text{ATR}_{1\text{m}}, 5.0\text{ bps}), \qquad \sigma_{\text{tf}} = \sigma_{1\text{m}} \sqrt{M_{\text{tf}}}, \quad M_{\text{tf}} \in \{1, 5, 15, 60\}$$

对每个周期 $\text{tf} \in \{\text{1m}, \text{5m}, \text{15m}, \text{1h}\}$，仅使用已闭合 K 线（$\text{close\_ns} \le t$）计算 SMA 种子初始化的快慢指数均线 $\text{EMA}_9$、$\text{EMA}_{21}$ 及 3 根 K 线斜率 $\Delta_{\text{slope}}$，结合实时未闭合 3-bar 滚动收益率 $r_{\text{roll}}$（bps）：

$$z_{\text{spread}} = \frac{\text{bps}(\text{EMA}_9, \text{EMA}_{21})}{1.5\,\sigma_{\text{tf}}}, \qquad z_{\text{slope}} = \frac{\text{bps}(\text{EMA}_{9,k}, \text{EMA}_{9,k-3})}{\sqrt{3}\,\sigma_{\text{tf}}}, \qquad z_{\text{roll}} = \frac{r_{\text{roll}}}{\sqrt{3}\,\sigma_{\text{tf}}}$$

$$\text{trend\_score}_{\text{tf}} = \begin{cases}
\tanh\!\big(0.50\,z_{\text{spread}} + 0.30\,z_{\text{slope}} + 0.20\,z_{\text{roll}}\big), & n_{\text{closed}} \ge 21 \\[4pt]
0.85\,\tanh\!\big(\text{fallback\_raw}\big), & 5 \le n_{\text{closed}} < 21 \\[4pt]
0, & n_{\text{closed}} < 5
\end{cases}$$

其中 5–20 根预热期的 `fallback_raw` 在具备 $\text{EMA}_9$ 斜率时取 $0.45\,z_{\text{drift}} + 0.35\,z_{\text{slope}} + 0.20\,z_{\text{roll}}$，否则取 $0.70\,z_{\text{drift}} + 0.30\,z_{\text{roll}}$，保证冷启动阶段平滑过渡。

#### 宏观趋势合成、震荡判定与回调 Z-Score

- **宏观趋势得分（`macro_score`）**：对已就绪周期按固定权重 $(w_{15\text{m}}, w_{1\text{h}}, w_{5\text{m}}) = (0.50, 0.35, 0.15)$ 加权归一化至 $[-1, 1]$；当 `macro_score >= +0.20` 时 `macro_dir = +1`（多头），`<= -0.20` 时 `macro_dir = -1`（空头），否则为 `0`。
- **全周期对齐得分（`alignment_score`）**：按配置权重 `sniper_tf_weights_1m_5m_15m_1h = (0.10, 0.20, 0.35, 0.35)` 跨四周期加权归一化。
- **震荡过滤（`is_chop`）**：满足 $|\text{macro\_score}| < 0.15$，或 15m 与 1h 均就绪且方向相反、分歧度 $|\text{trend}_{15\text{m}} - \text{trend}_{1\text{h}}| > 0.70$ 时判为震荡，直接阻断 Track A。
- **回调强度（`dip_z_score`）**：仅当 `macro_dir != 0` 且 1m 或 5m 实时 K 线收益率逆宏观方向回撤时激活：

$$\text{dip\_z\_score} = \begin{cases}
\max\!\left(0,\; \dfrac{-r_{1\text{m}}^{\text{live}}}{\sigma_{1\text{m}}},\; \dfrac{-r_{5\text{m}}^{\text{live}}}{\sqrt{5}\,\sigma_{1\text{m}}}\right), & \text{macro\_dir} = +1 \;\;(\text{dip\_side} = \text{Up}) \\[8pt]
\max\!\left(0,\; \dfrac{r_{1\text{m}}^{\text{live}}}{\sigma_{1\text{m}}},\; \dfrac{r_{5\text{m}}^{\text{live}}}{\sqrt{5}\,\sigma_{1\text{m}}}\right), & \text{macro\_dir} = -1 \;\;(\text{dip\_side} = \text{Down})
\end{cases}$$

### 2.2 Chainlink 60s TWAP 物理定价与 Probit 趋势漂移修正

设窗口总时长为 $T$，剩余到期时间为 $\tau$，TWAP 结算窗口宽度 $W = 60\text{s}$。基础公允概率 $p_{\text{base}}$ 由 `twap_binary_fair_prob_up` 按真实 Chainlink 60s TWAP 物理推导给出：

- **常规区间（$\tau \ge W$）**：有效剩余方差时间 $\tau_{\text{eff}} = \max(1,\; \tau - \frac{2}{3}W)$，使用当前现货 $S_t$ 计算标准二元 Black-Scholes 概率 $\Phi(d_2)$。
- **60s TWAP 锁定区（$0 < \tau < W$）**：已锁定比例 $f_{\text{lock}} = (W - \tau) / W$，将已实现 TWAP 均值 $\bar{S}_{\text{lock}}$ 与当前现货线性融合得到期望结算价：

$$\mathbb{E}[S_{\text{TWAP}}] = \frac{\bar{S}_{\text{lock}}(W - \tau) + \tau\,S_t}{W}, \qquad \tau_{\text{eff}} = \max\!\left(0.25,\; \frac{\tau^3}{3 W^2}\right)$$

在 $p_{\text{base}} \in [0.001, 0.999]$ 基础上，`trend_adjusted_fair_prob_up` 在 Probit 空间施加受界且随 $\tau_{\text{eff}} \to 0$ 自动归零的宏观漂移项：

$$\Delta z = \text{clip}(\text{macro\_score}, -1, 1) \cdot k_z \cdot \sqrt{\frac{\tau_{\text{eff}}}{\max(T, 1)}}, \qquad k_z = 0.22$$

$$p_{\text{model}}^{\text{Up}} = \text{clip}\!\Big(\Phi\!\big(\Phi^{-1}(p_{\text{base}}) + \Delta z\big),\; \max(0.001,\, p_{\text{base}} - \delta_{\max}),\; \min(0.999,\, p_{\text{base}} + \delta_{\max})\Big), \qquad \delta_{\max} = 0.05$$

该公式保证两项关键物理性质：(1) 任何时刻趋势修正对概率的最大偏移不超过 `±5¢`，避免模型过度自信；(2) 进入末 60s TWAP 锁定区后 $\sqrt{\tau_{\text{eff}} / T} \propto \tau^{3/2}$ 迅速坍缩至 `0`，定价无条件回归纯 Chainlink TWAP 物理值。

### 2.3 Polymarket 2026 动态 $\Theta$ 手续费与精确 EV 门槛

2026 年 Polymarket Taker 手续费按价格二次凹函数计收（Maker 费率为 `0`）：

$$\text{Fee}(Q, p, \Theta) = Q \cdot \Theta \cdot p(1 - p), \qquad p_{\text{eff}}(p, \Theta) = \min\!\big(0.999,\; p + \Theta\,p(1 - p)\big)$$

- **BTC 15m**：$\Theta = 0.05$（ATM $p=0.50$ 时每份手续费 `1.25¢`；深度实值 $p=0.88$ 时降至 `0.528¢`）。
- **BTC 1h**：$\Theta = 0.01$（ATM 时每份 `0.25¢`；$p=0.88$ 时仅 `0.106¢`）。

对应双轨执行 EV 定义为：

$$\text{EV}_{\text{taker}} = p_{\text{model}}^{\text{side}} - p_{\text{eff}}(p_{\text{ask}}, \Theta), \qquad \text{EV}_{\text{maker}} = p_{\text{model}}^{\text{side}} - p_{\text{bid}}$$

若当前窗口收盘时刻对齐 15m 或 1h 整点边界且交易方向与 `macro_dir` 一致，门槛享受 `sniper_htf_boundary_ev_discount = 0.005`（`0.5¢`）折扣（最低不低于 `0.5¢`）：

| 轨道与执行模式 | 价格区间 | BTC 15m 时间窗口 | BTC 1h 时间窗口 | 最低 EV 门槛（含 HTF 对齐折让） | 关键风控门控 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Track B（Settle）Taker IOC** | `[0.55, 0.93]` | $\tau \in [8\text{s}, 180\text{s}]$ | $\tau \in [10\text{s}, 300\text{s}]$ | `3.5¢`（`3.0¢`） | $p_{\text{side}} \ge 0.78$；1m 逆向收益 $\ge -10\text{ bps}$；无 `SpotShock` |
| **Track B（Settle）Maker Post-Only** | `[0.55, 0.93]` | $\tau \in [22\text{s}, 180\text{s}]$ | $\tau \in [30\text{s}, 300\text{s}]$ | `3.0¢`（`2.5¢`） | 同上；挂单贴盘口且严格 $\le p_{\text{ask}} - 0.01$ |
| **Track A（Dip）Taker IOC** | `[0.25, 0.72]` | $t \ge 60\text{s},\;\tau \ge 180\text{s}$ | $t \ge 180\text{s},\;\tau \ge 360\text{s}$ | `6.5¢`（`6.0¢`） | `macro_ready`；非震荡；$|\text{macro}| \ge 0.25$；$\text{dip\_z} \ge 0.80$；无 MA 阻力墙；无 `SpotShock` |
| **Track A（Dip）Maker Post-Only** | `[0.25, 0.72]` | $t \ge 60\text{s},\;\tau \ge 180\text{s}$ | $t \ge 180\text{s},\;\tau \ge 360\text{s}$ | `4.5¢`（`4.0¢`） | 同上；被动挂单防接飞刀（在途受 `SpotShock` 与 `cancel_min_edge` 保护） |

### 2.4 分数二元 Kelly 仓位缩放与动态复利耦合

二元合约支付 1 USDC 的最优 Kelly 比例为赔率调整后的边际优势：

$$f_{\text{Kelly}} = \max\!\left(0,\; \frac{p_{\text{model}} - p_{\text{eff}}}{1 - p_{\text{eff}}}\right), \qquad \text{scale} = \text{clip}\!\left(\frac{f_{\text{Kelly}}}{f_{\text{ref}}},\; s_{\min},\; 1.0\right)$$

其中默认 $f_{\text{ref}} = 0.18$、$s_{\min} = 0.50$。实际下单份数为：

$$Q_{\text{order}} = \min\!\big(\text{round\_step}(\text{clip}_{\text{eff}} \cdot \text{scale}),\; \text{max\_net}_{\text{eff}} - |\text{net}|\big)$$

- **固定仓位模式（`paper.json`）**：$\text{clip}_{\text{eff}} = 10$ 份、$\text{max\_net}_{\text{eff}} = 20$ 份、最小下单 `5` 份。
- **动态复利模式（`compounding.json`）**：由 `DynamicSizingEngine` 按实时净值计算 $\text{clip}_{\text{eff}}$ 与 $\text{max\_net}_{\text{eff}}$（基础单窗风险 `8.0%`，`$250–$500` 渐降至 `7.0%`，回撤刹车 `8% / 14% / 20% -> ×0.70 / ×0.45 / ×0.25`，波动率节流 `28 / 38 bps -> ×0.60 / ×0.40`，最低可用余额储备 `25%`，`35%` 回撤熔断，上限 `75/150` 份）。

---

## 3. CLI 与配置冒烟测试结果

全部 7 项指定 CLI 冒烟测试 + 2 项 `live --dry-run` 快速启动验证均在当前工作区完整执行并通过：

| 序号 | 命令 | 状态 | 关键输出摘要 |
| :---: | :--- | :---: | :--- |
| 1 | `uv run poly-mm doctor` | **PASS** | Python `3.15.2`、NautilusTrader `2.0.0rc10`、`polymarket-client 0.21.0`；全部 22 份 JSON 配置校验 `OK`（含 4 份 `mtf_sniper` 配置） |
| 2 | `uv run poly-mm paper --config config/btc_15m_mtf_sniper_paper.json --dry-run` | **PASS** | `PaperBuyOnlyMMStrategy (POLY-PAPER-BTC15M)`，`mtf_sniper`，`base=120ms \| cancel=120ms`，`MA=Enabled`，`Dynamic=Disabled` |
| 3 | `uv run poly-mm paper --config config/btc_15m_mtf_sniper_compounding.json --dry-run` | **PASS** | `mtf_sniper`，`Dynamic=Enabled (risk=8.0%, cap=75/150, bankroll=$100.00)` |
| 4 | `uv run poly-mm paper --config config/btc_1h_mtf_sniper_paper.json --dry-run` | **PASS** | `PaperBuyOnlyMMStrategy (POLY-PAPER-BTC60M)`，`mtf_sniper`，`base=120ms \| cancel=120ms`，`Dynamic=Disabled` |
| 5 | `uv run poly-mm paper --config config/btc_1h_mtf_sniper_compounding.json --dry-run` | **PASS** | `mtf_sniper`，`Dynamic=Enabled (risk=8.0%, cap=75/150, bankroll=$100.00)` |
| 6 | `uv run poly-mm backtest --config config/btc_15m_mtf_sniper_paper.json --windows 16` | **PASS** | `cancel=50ms, base=20ms`；Total PnL `-$44.77`（`clean_trend +$7.56`, `toxic_spot_shock +$10.63`, `multi_flip -$1.71`, `single_reversal -$61.24`），WR `62.5% (10W/6L/0F)`，`5M/26T`，Merged `10.0`，Fee `$1.98`，**`0` SELL** |
| 7 | `uv run poly-mm backtest --config config/btc_1h_mtf_sniper_paper.json --windows 12` | **PASS** | `cancel=50ms, base=20ms`；Total PnL `-$7.46`（`clean_trend +$7.73`, `multi_flip +$7.79`, `toxic_spot_shock +$12.60`, `single_reversal -$35.58`），WR `66.7% (8W/4L/0F)`，`1M/23T`，Merged `0.0`，Fee `$0.43`，**`0` SELL** |
| 8 | `uv run poly-mm live --config config/btc_15m_mtf_sniper_paper.json --dry-run` | **PASS** | `LiveNode` + `BuyOnlyFavoriteMMStrategy (POLY-MM-BTC15M)` + `DryRunRelayerBackend` 回调链验证通过 |
| 9 | `uv run poly-mm live --config config/btc_1h_mtf_sniper_compounding.json --dry-run` | **PASS** | `LiveNode` + `POLY-MM-BTC60M` + `Dynamic (risk=8.0%, cap=75/150, reserve=25%, dd_stop=35%)` 验证通过 |

> [!NOTE]
> 在并发同时启动 4 个 `poly-mm paper --dry-run` 进程时，有 2 个进程在 `storage.py:146` 抛出 `sqlite3.OperationalError: database is locked`；改为串行执行后 4/4 全部通过。原因详见第 5.4 节。

---

## 4. 结构化基准与消融实验结果

### 实验口径说明

- **严格因果预热**：全部 Sniper Benchmark 运行均通过 `build_synthetic_sniper_seed_bars(cutoff_ns=windows[0].start_ns, end_spot=windows[0].spot_open, seed=42)` 在窗口 `0` 开启前注入 26 小时严格闭合的 `1m/5m/15m/1h` K 线，零未来信息泄露。
- **双延迟口径透明对照**：`poly-mm paper` 默认采用对称延迟 `base_latency_ms = cancel_latency_ms = L`，而 `poly-mm backtest` CLI 默认采用固定基础延迟 `base_latency_ms = 20ms` + 可变撤单延迟 `cancel_latency_ms = L`。下表以**对称延迟（`base=cancel=L`，更严苛）**为主表，同时标注 `base=20ms` 口径以供交叉核验。
- **仓位规模公平对照**：遗留基线 `btc_15m.json`（`clip=100, max_net=500`）与 `btc_1h.json`（`clip=100, max_net=800`）的裸仓位上限是 `mtf_sniper`（`10/20`）的 **25× 与 40×**。为避免绝对金额误导，所有对比均同时列出**成本 ROI（`PnL / Total Cost`）** 以及将遗留策略等比例缩至 **`10/20` 同仓位上限**的参照行。

### 4.1 套件 A：Sniper Benchmark Suite（`generate_sniper_benchmark_windows`）

#### A1. BTC 15m 延迟敏感性与基线对比（`n_windows=32, seed=42`）

| 策略配置 | 延迟 (`base/cancel`) | Total PnL | Deployed Cost | Cost ROI | Max DD | Win Rate (`W/L/F`) | Maker / Taker | Taker Fee | Merged | SELL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`btc_15m_mtf_sniper_paper`** (`10/20`) | `40ms / 40ms` | **`+$99.68`** | `$347.39` | **`+28.69%`** | **`$12.83`** | **`92.9%`** (`26/2/4`) | `7 / 44` (`13.7%`) | `$3.96` | `0.0` | **`0`** |
| **`btc_15m_mtf_sniper_paper`** (`10/20`) | `120ms / 120ms` | **`+$99.68`** | `$347.39` | **`+28.69%`** | **`$12.83`** | **`92.9%`** (`26/2/4`) | `7 / 44` (`13.7%`) | `$3.96` | `0.0` | **`0`** |
| **`btc_15m_mtf_sniper_paper`** (`10/20`) | `600ms / 600ms` | **`+$101.10`** | `$355.97` | **`+28.40%`** | **`$12.83`** | **`92.9%`** (`26/2/4`) | `7 / 45` (`13.5%`) | `$4.04` | `0.0` | **`0`** |
| ↳ `mtf_sniper`（CLI 口径） | `20ms / 40–600ms` | **`+$102.26`** | `$374.81` | `+27.28%` | `$12.83` | **`93.1%`** (`27/2/3`) | `7 / 47` (`13.0%`) | `$4.08` | `0.0` | **`0`** |
| `btc_15m.json`（原仓 `100/500`） | `40ms / 40ms` | `+$1,183.00` | `$4,017.00` | `+29.45%` | `$54.00` | `95.7%` (`22/1/9`) | `68 / 0` (`100%`) | `$0.00` | `4,500.0` | **`0`** |
| `btc_15m.json`（原仓 `100/500`） | `120ms / 120ms` | `+$1,183.00` | `$4,017.00` | `+29.45%` | `$54.00` | `95.7%` (`22/1/9`) | `68 / 0` (`100%`) | `$0.00` | `4,500.0` | **`0`** |
| `btc_15m.json`（原仓 `100/500`） | `600ms / 600ms` | `+$1,155.00` | `$3,945.00` | `+29.28%` | `$54.00` | `95.7%` (`22/1/9`) | `67 / 0` (`100%`) | `$0.00` | `4,400.0` | **`0`** |
| ↳ `btc_15m.json`（等仓 `10/20`） | `120ms / 120ms` | `+$77.70` | `$252.30` | `+30.80%` | `$5.40` | `95.7%` (`22/1/9`) | `49 / 0` (`100%`) | `$0.00` | `260.0` | **`0`** |

**BTC 15m Sniper Benchmark 分体制明细（`120ms/120ms`, `n=32`）**：

| 体制 (`8w` / 体制) | `mtf_sniper` PnL (`ROI`, `W/L/F`, `M/T`) | `btc_15m` 等仓 `10/20` PnL (`ROI`, `W/L/F`, `M/T`, `Mrg`) | 机制解读 |
| :--- | :---: | :---: | :--- |
| `sniper_trend_dip` | **`+$54.28`** (`+56.71%`, `8W/0L/0F`, `1/14`) | `+$27.30` (`+26.58%`, `8W/0L/0F`, `21/0`, `130.0`) | `mtf_sniper` 在等仓上限下收益为遗留策略 **2.0×**，ROI 超出一倍 |
| `sniper_settle_lag` | **`+$22.46`** (`+16.33%`, `8W/0L/0F`, `0/16`) | `+$32.20` (`+32.92%`, `7W/0L/1F`, `20/0`, `130.0`) | `mtf_sniper` 全胜捕获尾盘滞后；遗留策略因合成盘口允许 Maker 多次 `TP_LOCK` 合并多赚价差 |
| `sniper_chop_whipsaw` | `+$14.58` (`+20.11%`, `6W/2L/0F`, `6/9`) | `+$3.80` (`+23.46%`, `2W/1L/5F`, `3/0`, `0.0`) | 2 笔亏损（`w02 -$12.83`、`w10 -$9.22`）均来自低波下 Track B 误入震荡 |
| `sniper_toxic_shock` | **`+$8.36`** (`+20.08%`, `4W/0L/4F`, `0/5`) | `+$14.40` (`+40.45%`, `5W/0L/3F`, `5/0`, `0.0`) | `SpotShock` 成功拦截闪崩期间接飞刀（零亏损，`4W/0L/4F`） |

> **关键观察**：在等仓 `10/20` 口径下，`mtf_sniper` 总收益（`+$99.68`）领先遗留 `btc_15m`（`+$77.70`）**`+$21.98`（`+28.3%`）**；在延迟从 `40ms` 恶化 15 倍至 `600ms` 时，`mtf_sniper` 收益几乎零衰减（`+$99.68 -> +$101.10`），体现出低频狙击对网络抖动的强韧性。

#### A2. BTC 15m 动态复利基准（`initial_bankroll_usdc=100.0`, `n=32, 120ms`）

| 延迟口径 | 初始净值 | 期末净值 | 峰值净值 | Net PnL | 账户收益 / 成本 ROI | Max DD (`$` / `%`) | Win Rate (`W/L/F`) | Maker / Taker | Fee | SELL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`120ms / 120ms`（对称）** | `$100.00` | **`$175.96`** | **`$175.96`** | **`+$75.96`** | **`+75.96%` / `+30.87%`** | **`$7.70` / `7.33%`** | **`92.9%`** (`26/2/4`) | `7 / 44` | `$2.76` | **`0`** |
| `20ms / 120ms`（CLI） | `$100.00` | `$178.35` | `$178.35` | `+$78.35` | `+78.35%` / `+29.27%` | `$7.70` / `7.33%` | `93.1%` (`27/2/3`) | `7 / 47` | `$2.87` | **`0`** |

- 复利路径平滑：从 `w00` 初始 `clip=5.0`（`$100.00 -> $103.93`）稳步放大至 `w15` `clip=7.0`（`$120.15`），至 `w31` 已自然扩张至 `clip=10.0`（`$175.96`），全程最大相对回撤仅 `7.33%`（未触发 `8%` 第一档回撤刹车）。

#### A3. BTC 1h Sniper Benchmark 与复利对比（`n_windows=24, seed=42, 120ms`）

| 策略配置 (`120ms / 120ms`) | Total PnL | Deployed Cost | Cost ROI | Max DD | Equity (`Init -> Final / Peak`) | Win Rate (`W/L/F`) | Maker / Taker | Fee | Merged | SELL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`btc_1h_mtf_sniper_paper`** (`10/20`) | **`+$19.23`** | `$280.77` | `+6.85%` | `$22.68` | — | `68.2%` (`15/7/2`) | `0 / 41` (`0.0%`) | `$0.82` | `0.0` | **`0`** |
| ↳ `20ms / 120ms` 口径 | `+$19.32` | `$280.68` | `+6.89%` | `$22.68` | — | `68.2%` (`15/7/2`) | `0 / 41` (`0.0%`) | `$0.82` | `0.0` | **`0`** |
| **`btc_1h_mtf_sniper_compounding`** | **`-$0.33`** | `$138.33` | `-0.24%` | `$20.36` (`16.97%`) | `$100.00 -> $99.67` (`$120.03`) | `68.2%` (`15/7/2`) | `0 / 31` (`0.0%`) | `$0.40` | `0.0` | **`0`** |
| ↳ `20ms / 120ms` 口径 | `-$0.27` | `$138.27` | `-0.20%` | `$20.36` (`16.96%`) | `$100.00 -> $99.73` (`$120.09`) | `68.2%` (`15/7/2`) | `0 / 31` (`0.0%`) | `$0.40` | `0.0` | **`0`** |
| `btc_1h.json`（原仓 `100/800`） | `+$769.00` | `$2,531.00` | `+30.38%` | `$0.00` | — | `100.0%` (`12/0/12`) | `40 / 0` (`100%`) | `$0.00` | `2,000.0` | **`0`** |
| ↳ `btc_1h.json`（等仓 `10/20`） | `+$59.30` | `$170.70` | `+34.74%` | `$0.00` | — | `100.0%` (`12/0/12`) | `30 / 0` (`100%`) | `$0.00` | `140.0` | **`0`** |

**BTC 1h Sniper Benchmark 分体制明细（`120ms/120ms`, `n=24`）**：

| 体制 (`6w` / 体制) | `1h_sniper_paper` | `1h_sniper_compounding` | `1h_legacy`（原仓） | 诊断结论 |
| :--- | :---: | :---: | :---: | :--- |
| `sniper_trend_dip` | **`+$47.11`** (`+64.64%`, `6W/0L`, `0/12`) | `+$18.45` (`+66.97%`, `6W/0L`, `0/8`) | `+$332.00` (`6W/0L`) | Track A 在 1h 趋势回调上表现极佳（全胜） |
| `sniper_settle_lag` | **`+$28.31`** (`+30.88%`, `6W/0L`, `0/12`) | `+$14.54` (`+31.99%`, `6W/0L`, `0/9`) | `+$437.00` (`6W/0L`) | Track B 在真实尾盘滞后上全胜 |
| `sniper_chop_whipsaw` | **`-$40.66`** (`-50.41%`, `2W/4L`, `0/12`) | **`-$21.45`** (`-51.75%`, `2W/4L`, `0/9`) | `$0.00` (`0/0/6F`) | **主要失血源**（全部来自 Track B；详见 §5.1） |
| `sniper_toxic_shock` | **`-$15.53`** (`-43.72%`, `1W/3L/2F`, `0/5`) | **`-$11.88`** (`-49.75%`, `1W/3L/2F`, `0/5`) | `$0.00` (`0/0/6F`) | 闪崩前低波虚高 EV 触发 Track A 提前入场（详见 §5.1） |

---

### 4.2 套件 B：Standard Multi-Regime Suite（`run_backtest`, `generate_multi_regime_windows`, `120ms`）

| 周期与窗口数 | 策略配置 (`120ms / 120ms`) | Total PnL | Cost | Cost ROI | Max DD | Win Rate (`W/L/F`) | Maker / Taker | Fee | Merged | SELL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC 15m (`24w`)** | **`btc_15m_mtf_sniper_paper`** (`10/20`) | **`-$77.15`** | `$310.36` | **`-24.86%`** | **`$80.69`** | **`58.3%`** (`14/10/0`) | `6 / 39` | `$3.10` | `10.0` | **`0`** |
| BTC 15m (`24w`) | ↳ `20ms / 120ms` 口径 | `-$74.35` | `$312.56` | `-23.79%` | `$77.89` | `58.3%` (`14/10/0`) | `7 / 39` | `$3.10` | `10.0` | **`0`** |
| BTC 15m (`24w`) | ↳ 诊断：`sniper_enable_stop_loss=True` | `-$63.87` | `$466.67` | `-13.69%` | `$67.41` | `50.0%` (`12/12/0`) | `8 / 54` | `$4.72` | `202.8` | **`0`** |
| BTC 15m (`24w`) | `btc_15m.json`（原仓 `100/500`） | `-$3,126.30` | `$10,526.30` | `-29.70%` | `$3,213.30` | `19.1%` (`4/17/3`) | `95 / 26` | `$36.30` | `7,400.0` | **`0`** |
| BTC 15m (`24w`) | ↳ `btc_15m.json`（等仓 `10/20`） | `-$169.34` | `$599.34` | `-28.25%` | `$175.54` | `19.1%` (`4/17/3`) | `57 / 25` | `$1.84` | `430.0` | **`0`** |
| **BTC 1h (`16w`)** | **`btc_1h_mtf_sniper_paper`** (`10/20`) | **`-$19.64`** | `$212.31` | **`-9.25%`** | **`$26.79`** | **`62.5%`** (`10/6/0`) | `1 / 31` | `$0.58` | `0.0` | **`0`** |
| BTC 1h (`16w`) | ↳ 诊断：`sniper_enable_stop_loss=True` | `-$7.74` | `$308.96` | `-2.50%` | `$19.45` | `56.2%` (`9/7/0`) | `6 / 37` | `$0.72` | `128.6` | **`0`** |
| BTC 1h (`16w`) | `btc_1h.json`（原仓 `100/800`） | `-$159.34` | `$359.34` | `-44.34%` | `$159.34` | `0.0%` (`0/2/14`) | `3 / 1` | `$0.34` | `200.0` | **`0`** |
| BTC 1h (`16w`) | ↳ `btc_1h.json`（等仓 `10/20`） | `-$15.93` | `$35.93` | `-44.34%` | `$15.93` | `0.0%` (`0/2/14`) | `3 / 1` | `$0.03` | `20.0` | **`0`** |

**Standard Multi-Regime 分体制明细（`120ms/120ms`）**：

| 体制 | 15m `mtf_sniper` (`6w`/体制) | 15m `btc_15m` 原仓 | 1h `mtf_sniper` (`4w`/体制) | 1h `btc_1h` 原仓 |
| :--- | :---: | :---: | :---: | :---: |
| `clean_trend` | **`+$17.57`** (`6W/0L`, `+24.26%`) | `+$169.00` (`4W/0L/2F`) | **`+$14.87`** (`4W/0L`, `+25.12%`) | `$0.00` (`0/0/4F`) |
| `single_reversal` | **`-$92.00`** (`0W/6L`, `-100.0%`) | `-$1,703.53` (`0W/6L`) | **`-$48.52`** (`0W/4L`, `-100.0%`) | `-$87.34` (`0W/1L/3F`) |
| `multi_flip_whipsaw` | `-$18.90` (`2W/4L`, `-44.89%`) | `-$1,356.28` (`0W/6L`) | `-$1.76` (`2W/2L`, `-4.36%`) | `-$72.00` (`0W/1L/3F`) |
| `toxic_spot_shock` | **`+$16.18`** (`6W/0L`, `+15.58%`) | `-$235.49` (`0W/5L/1F`) | **`+$15.77`** (`4W/0L`, `+24.56%`) | `$0.00` (`0/0/4F`) |

> **关键观察**：在 `clean_trend` 与 `toxic_spot_shock` 两个体制中，`mtf_sniper` 在 15m 与 1h 上均录得 **100% 胜率（15m `12W/0L`, `+$33.75`；1h `8W/0L`, `+$30.64`）**，而 `btc_15m.json` 在 `toxic_spot_shock` 亏损 `-$235.49`（`0W/5L`）。`mtf_sniper` 在该套件中的亏损几乎全部集中于 `single_reversal` 的尾部确定性反穿陷阱（详见 §5.3）。

---

### 4.3 套件 C：双轨与执行模式消融（BTC 15m Sniper Benchmark, `n=32, 120ms/120ms`）

| 消融配置 | Total PnL | Cost | Cost ROI | Max DD | Win Rate (`W/L/F`) | Maker / Taker | Fee | `trend_dip` | `settle_lag` | `chop_whipsaw` | `toxic_shock` | SELL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid（默认双轨+混合执行）** | **`+$99.68`** | `$347.39` | `+28.69%` | `$12.83` | `92.9%` (`26/2/4`) | `7 / 44` | `$3.96` | **`+$54.28`** (`8/0`) | **`+$22.46`** (`8/0`) | `+$14.58` (`6/2`) | `+$8.36` (`4/0/4`) | **`0`** |
| **Dip-Only**（`settle=False`） | `+$74.69` | `$132.38` | **`+56.42%`** | **`$3.60`** | **`93.3%`** (`14/1/17`) | `7 / 17` | `$1.95` | **`+$54.28`** (`8/0`) | `+$9.27` (`2/0/6`) | `+$11.14` (`4/1/3`) | `$0.00` (`0/0/8`) | **`0`** |
| **Settle-Only**（`dip=False`） | `+$43.14` | `$276.86` | `+15.58%` | `$12.83` | `90.0%` (`18/2/12`) | `0 / 36` | `$2.86` | `$0.00` (`0/0/8`) | `+$15.57` (`8/0`) | `+$19.21` (`6/2`) | `+$8.36` (`4/0/4`) | **`0`** |
| **Maker-Only**（`allow_taker=False`） | `+$66.64` | `$160.43` | `+41.54%` | `$12.80` | `83.3%` (`15/3/14`) | **`29 / 0`** | **`$0.00`** | **`+$54.80`** (`8/0`) | `+$3.90` (`2/0/6`) | `+$7.94` (`5/3`) | `$0.00` (`0/0/8`) | **`0`** |
| **Taker-Only**（`allow_maker=False`） | **`+$103.42`** | `$386.58` | `+26.75%` | `$12.83` | `92.9%` (`26/2/4`) | `0 / 53` | `$4.78` | `+$51.48` (`7/0/1`) | `+$22.46` (`8/0`) | `+$19.21` (`6/2`) | `+$10.27` (`5/0/3`) | **`0`** |
| ↳ 附加诊断：`SL=True` | `+$6.01` | — | — | `$40.82` | `75.0%` | `9 / 53` | — | — | — | — | — | **`0`** |

**消融核心洞见**：
1. **双轨真正互补**：`Dip-Only` 贡献了核心高赔率收益（`+$74.69`，`+56.42%` ROI，回撤仅 `$3.60`），`Settle-Only` 单独贡献 `+$43.14` 并完整覆盖 `settle_lag` 与 `toxic_shock` 反转后的尾盘机会；组合后的 `Hybrid`（`+$99.68`）相比任一单轨均实现显著增益。
2. **Maker 与 Taker 的真实权衡**：`Maker-Only` 在 `trend_dip` 上甚至略超 Hybrid（`+$54.80` vs `+$54.28`，零手续费），但在 `settle_lag`（仅 `+$3.90` vs `+$22.46`）几乎错失全部尾盘锁定机会——因为末段 60s TWAP 滞后卖盘是一闪而过的吃单套利，被动挂单难以排队成交。`Taker-Only` 在合成盘口（无滑点冲击、深度充足 `1,500 sh`）中略高 `+$3.74`，但多付 `$0.82` 手续费且损失了实盘中 Maker 零费被动接针的优势，因此 **Hybrid 混合执行**仍是实盘最平衡的默认方案。

---

## 5. 重点工程发现与校准问题诊断（供协调器审查）

本次基准未改动任何源码或配置，但通过逐窗日志与反事实诊断定位到 **4 项明确问题**，建议在进入实盘前按优先级评估修复：

### 5.1 [P1 校准问题] BTC 1h `sniper_chop_whipsaw`（`-$40.66`）与 `sniper_toxic_shock`（`-$15.53`）失血根因

对 BTC 1h Sniper Benchmark（`n=24`）拆解单轨与波动率下限的反事实诊断结果如下：

| BTC 1h 诊断变体（`n=24, 120ms`） | Total PnL | Win Rate | `trend_dip` | `settle_lag` | `chop_whipsaw` | `toxic_shock` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 默认 `btc_1h_mtf_sniper_paper.json` | `+$19.23` | `68.2%` | `+$47.11 (6W/0L)` | `+$28.31 (6W/0L)` | **`-$40.66 (2W/4L)`** | **`-$15.53 (1W/3L)`** |
| `1h_dip_only`（关 Track B） | **`+$50.67`** | `75.0%` | `+$47.11 (6W/0L)` | `+$20.58 (3W/0L)` | **`+$0.00 (0W/0L)`** | `-$17.02 (0W/3L)` |
| `1h_settle_only`（关 Track A） | `-$19.74` | `71.4%` | `$0.00` | `+$15.57 (6W/0L)` | **`-$40.66 (2W/4L)`** | `+$5.35 (2W/0L)` |
| **`min_sigma_1m_bps: 10 -> 18`** | **`+$47.33`** | **`82.4%`** | `+$41.46 (5W/0L)` | `+$15.57 (6W/0L)` | **`-$12.86 (2W/3L)`** | **`+$3.17 (1W/0L)`** |
| `sniper_settle_max_tau_sec: 300 -> 120` | `+$22.04` | `66.7%` | `+$47.11 (6W/0L)` | `+$27.32 (6W/0L)` | `-$35.38 (2W/4L)` | `-$17.02 (0W/3L)` |

**物理根因**：
1. **波动率坍缩制造虚假 EV**：在 1h `chop_whipsaw` 与 `toxic_shock` 闪崩前的窄幅震荡阶段，`RollingSubsampledVolEstimator` 测得的局部实现波动率坍缩至 `min_sigma_1m_bps = 10 bps` 下限（远低于盘口隐含波动率 `22 bps`），导致 `p_model` 在现货仅偏离 `8 bps` 时便虚高至 `0.85+`，凭空制造 `+15¢–20¢` 的幻觉 EV，击穿 `sniper_settle_min_taker_ev = 0.035` 与 `sniper_dip_min_taker_ev = 0.065`。
2. **Track B 缺少震荡过滤且 1h 费率/倒计时组合偏宽松**：Track A 拥有 `mtf_snap.is_chop` 保护，在 1h `chop_whipsaw` 中完美做到 **0 笔交易**；而 Track B 未检查震荡状态，配合 1h 极低费率（$\Theta=0.01$）与较长结算窗口（`300s`），在震荡正弦波尚未锁定时于 `65¢–69¢` 价位盲目吃单。
3. **建议方向**：在真实市场 paper 采集后验证 1h 的 `min_sigma_1m_bps`（例如提升至 `15–18 bps` 或对 1h 启用更保守的 `vol_iv_scale`），并评估在 $\tau > 60\text{s}$（尚未进入 TWAP 锁定区）时为 Track B 增加弱势震荡门槛或提高 `sniper_settle_min_fair_prob`（如 `0.82–0.85`）。

### 5.2 [P1 复利相位问题] BTC 1h Compounding 净值 `-$0.33` 跑输固定仓位 `+$19.23`

逐窗追踪 `btc_1h_mtf_sniper_compounding.json` 揭示了经典的**回撤刹车反相位（Anti-Phase Sizing）**现象：
- `w00–w05` 连续 6 胜将净值从 `$100.00` 推高至峰值 **`$120.03`**，`clip` 扩张至 `7.0`；
- `w06`（`chop_whipsaw` 亏损 `-$9.76`）与 `w10–w11`（`chop + toxic` 连续亏损 `-$7.77`, `-$4.90`）使净值跌破峰值 `8%–14%`，叠加 `toxic_shock` 刚触发的波动率节流，令紧随其后的高赔率 **`w12 / w16 / w20`（`trend_dip`，胜率 100%）** 全部被压制在 **`clip = 5.0`（且 `max_net` 受限）**，单窗仅赚 `+$1.74 ~ +$1.94`；
- 而经过 `trend_dip + settle_lag` 小幅回血解除刹车后，`clip` 恢复至 `8.0`，恰好迎面撞上 `w15 / w18 / w22` 的 `chop/toxic` 满额亏损（`-$5.06 ~ -$5.30`）。
- **核心启示**：在解决 §5.1 的 1h 震荡假信号之前，**不建议在 1h 直接启用激进复利（`risk=8%`）**；固定仓位 + 先收紧 1h 信号纯度才是正道。

### 5.3 [P2 基准口径差异] Standard Multi-Regime `single_reversal` 亏损 `100%` 归因

在 `generate_multi_regime_windows` 的 `single_reversal` 体制中，15m（`6w`）亏损 `-$92.00`（`0W/6L`）、1h（`4w`）亏损 `-$48.52`（`0W/4L`），经单轨分解确认 **`100%` 亏损来自 Track B（`mr15m_dip_only` 在 `single_reversal` 录得 `$0.00`, `0W/0L`）**：
- `backtest.py` 中 `_build_single_reversal_window` 预设了分段线性轨迹：`frac ∈ [0.55, 0.75]` 停留在 `-36..-46 bps`，随后 `frac ∈ [0.75, 1.00]` 确定性直线反穿开盘价至 `+18 bps`；
- 同时该旧生成器用 `binary_fair_prob_up(..., twap_window_sec=0.0, sigma_1s=1.0*default)` 构造合成盘口，而 `mtf_sniper` 使用 `60s TWAP` + `vol_iv_scale=0.8` + 实时 `VolEstimator`（因线性轨迹噪声仅 `0.5 bps`，估计波动率直接跌到 `10 bps`）。这种**双边定价器失配**在 `frac=0.80`（$\tau=180\text{s}$）制造了巨大的虚假正 EV，驱使 Track B 满仓买入注定归零的一侧。
- 这说明 `generate_multi_regime_windows` 原为测试旧版 `favorite_mm` 的止损与 `max_flips` 而设计，不能直接等同于真实市场分布，但仍提醒我们：**实盘中 `VolEstimator` 在极低波时段过快下探 `10 bps` 存在过拟合风险**。

### 5.4 [P3 轻量 CLI 缺陷] `poly-mm paper --dry-run` 误初始化 SQLite `TradeStore`

- 对比 [`src/poly_mm/cli.py`](../../src/poly_mm/cli.py) 中的 `live` 命令（第 732 行明确写作 `store = None if dry_run else TradeStore(db_path)`），`paper` 命令在 `--dry-run` 时仍实例化了 `TradeStore` 并执行 `_SCHEMA_SQL` 建表，导致：
  1. 多进程并发执行 `paper --dry-run` 触发 `sqlite3.OperationalError: database is locked`；
  2. 干跑校验产生副作用，在 `data/paper/` 下写入空 SQLite 文件。
- 建议后续在 `cli.py` 的 `paper()` 中对齐 `live()` 的守卫逻辑：`store = None if dry_run else TradeStore(...)`。

---

## 6. 合成回测与实盘微观结构的诚实边界及下一步建议

> [!WARNING]
> **切勿将合成 Sniper Benchmark 的 `+28% ~ +76%` 回报率直接外推至实盘资金预期。** 任何面向真实资本的部署必须正视以下 5 项合成与实盘鸿沟：

1. **人为注入的滞后幅度 vs 真实 CLOB 竞争**：`generate_sniper_benchmark_windows` 在 `trend_dip` 中人为构造了 `-10¢` 散户恐慌折价、在 `settle_lag` 中构造了 `-6¢` 卖盘滞后，且挂单深度恒定为 `1,500` 份、无竞争扫单。真实 Polymarket 15m/1h 盘口上，具备低延迟基础设施的做市商与套利者会激烈争夺 `> 3¢` 的尾盘错价，实际可吃深度与成交率会显著低于合成模型。
2. **Binance 现货代理与 Chainlink 60s TWAP 的基差**：实盘结算依据为 Chainlink Data Streams 60s TWAP（多交易所聚合喂价），而非单一 Binance `BTCUSDT` 现货；极端行情下两者存在 `1–5 bps` 基差与毫秒级传输差，在 ATM 附近的高 Gamma 区会直接影响尾盘胜率。
3. **Maker 排队与逆向选择**：NautilusTrader L1 回测中只要卖价触及或穿过买价即全额成交，未模拟真实 L2 队列 FIFO 优先级与“只有价格砸穿时才成交”的逆向选择偏差。
4. **未包含历史真实 Binance 1s + Polymarket L1 盘口回放**：本轮基准仅覆盖 NautilusTrader 合成基准套件；尚未接入连续多日真实 15m/1h 市场快照校验实盘触发频率（真实环境中每天有效 Track A / Track B 机会数量需实测统计）。
5. **1h 波动率下限与复利参数尚未冻结**：如 §5.1 与 §5.2 所示，1h 配置在进入真金实盘前仍需针对 `min_sigma_1m_bps` 与 Track B 震荡保护做实盘纸面数据验证。

### 推荐推进路线（Stage-Gate）

1. **Step 1（代码与配置微调审查）**：修复 `cli.py` `paper --dry-run` 的 `TradeStore` 副作用；在协调器确认后评估是否微调 BTC 1h 的 `min_sigma_1m_bps`（如 `10 -> 15–18`）及 Track B 非锁定区震荡门控。
2. **Step 2（真实行情纸面交易采集 `200+` 窗口）**：优先在合规低延迟节点（如 GCP `europe-west6` 苏黎世）使用 `poly-mm paper` 接入真实 Binance Spot + Polymarket CLOB WebSocket，同时跑 `btc_15m_mtf_sniper_paper.json` 与 `btc_1h_mtf_sniper_paper.json`（至少连续运行 3–5 天，覆盖趋势、震荡与高波宏观数据发布日）。
3. **Step 3（实盘微仓上线）**：当真实纸面交易满足：(a) 实测正净收益且 realized edge 与模型 `p_model - p_eff` 偏差可控，(b) Taker 滑点/拒单率与 Maker 逆向选择在容忍范围内，(c) 15m 优先验证通过后，再以小额固定仓位（`10/20` 份）开启实盘，待 `100+` 实盘窗口核验无误后再启用 `compounding.json`。

---

## 7. CLI 快速启动指南（已实测验证）

### 7.1 环境体检与配置校验

```bash
uv run poly-mm doctor
```

### 7.2 NautilusTrader 2.0 确定性回测

```bash
# BTC 15m (固定仓位 10/20 份，可自定义窗口数与延迟)
uv run poly-mm backtest --config config/btc_15m_mtf_sniper_paper.json --windows 24 --base-latency-ms 120 --cancel-latency-ms 120

# BTC 15m (动态复利，$100 起步)
uv run poly-mm backtest --config config/btc_15m_mtf_sniper_compounding.json --windows 24 --initial-bankroll 100 --base-latency-ms 120 --cancel-latency-ms 120

# BTC 1h (固定仓位 10/20 份)
uv run poly-mm backtest --config config/btc_1h_mtf_sniper_paper.json --windows 16 --base-latency-ms 120 --cancel-latency-ms 120

# BTC 1h (动态复利，$100 起步)
uv run poly-mm backtest --config config/btc_1h_mtf_sniper_compounding.json --windows 16 --initial-bankroll 100 --base-latency-ms 120 --cancel-latency-ms 120
```

### 7.3 真实行情纸面交易（Paper Trading，强烈建议先跑）

```bash
# 干跑校验（不连接外网）
uv run poly-mm paper --config config/btc_15m_mtf_sniper_paper.json --dry-run
uv run poly-mm paper --config config/btc_15m_mtf_sniper_compounding.json --dry-run
uv run poly-mm paper --config config/btc_1h_mtf_sniper_paper.json --dry-run
uv run poly-mm paper --config config/btc_1h_mtf_sniper_compounding.json --dry-run

# 启动 BTC 15m 实时纸面交易（建议独立 data-dir 避免与 1h 共享 SQLite 锁）
uv run poly-mm paper --config config/btc_15m_mtf_sniper_paper.json --data-dir data/paper_btc15m --base-latency-ms 120 --cancel-latency-ms 120

# 启动 BTC 1h 实时纸面交易
uv run poly-mm paper --config config/btc_1h_mtf_sniper_paper.json --data-dir data/paper_btc1h --base-latency-ms 120 --cancel-latency-ms 120
```

### 7.4 实盘节点干跑校验（Live Dry-Run，零联网零下单）

```bash
# BTC 15m 实盘节点接线校验
uv run poly-mm live --config config/btc_15m_mtf_sniper_paper.json --dry-run
uv run poly-mm live --config config/btc_15m_mtf_sniper_compounding.json --dry-run

# BTC 1h 实盘节点接线校验
uv run poly-mm live --config config/btc_1h_mtf_sniper_paper.json --dry-run
uv run poly-mm live --config config/btc_1h_mtf_sniper_compounding.json --dry-run
```

---

## 8. 审查修复与 BTC 1h 校准复核（Post-Review Addendum）

基于独立代码审查（`sniper-review`：0 P0 / 4 P1 / 4 P2）与本报告第 5 节暴露的校准/CLI 缺陷，后续已完成全部加固并复测：

1. **4 项 P1 + 4 项 P2 边界加固（commit `698f5e5`）**：
   - 修复部分成交 Maker BUILD 挂单被 `max_entries_reached` / `entry_cooldown` 自撤问题；
   - 补齐空盘口、单边盘口、倒挂盘口（`bid >= ask`）及非有限值 `NaN/inf` 防护；
   - 严格执行 `TP_LOCK + Merge` 后的 `max_tp_cycles` 与 `post_tp_min_tau_sec` / `post_tp_max_price` 守卫；
   - `mtf_sniper` 动态仓位刷新改按 `window_start_ns` 解锁，`PlaceTakerBuy(BUILD)` 可用现金检查改用含动态 $\Theta$ 手续费的 `effective_taker_price`；
   - `macro_ready=False` 冷启动屏蔽 5m 单周期漂移与 HTF 折让、`SpotShock` 增加 `dt_spot_ms` 陈旧度检查、Taker `max_price` 对齐 `round_up_tick`、`PAPER_STARTED` 写入 `strategy_type`、`_is_flat_across_windows` 计入在途 Taker。
2. **BTC 1h `min_sigma_1m_bps: 10.0 -> 18.0` 校准 + `paper --dry-run` 跳过 SQLite 初始化**：
   - `4x` 并发 `poly-mm paper --dry-run` 全部通过（彻底消除并发 `database is locked`）。
   - 修复与校准后在 `120ms / 120ms` 对称延迟 Sniper Benchmark 上全部 4 份配置均稳定正收益且 **0 SELL**：

| 配置（`120ms / 120ms` 对称延迟） | 窗口数 | Total PnL | Cost ROI | Win Rate (`W/L/F`) | Max DD | Equity (`Init -> Final`) | SELL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `btc_15m_mtf_sniper_paper.json` | `32` | **`+$99.68`** | **`+28.69%`** | **`92.9%`** (`26/2/4`) | `$12.83` | — | **`0`** |
| `btc_15m_mtf_sniper_compounding.json` | `32` | **`+$75.96`** | **`+30.87%`** | **`92.9%`** (`26/2/4`) | **`7.33%`** (`$7.70`) | **`$100.00 -> $175.96`** | **`0`** |
| `btc_1h_mtf_sniper_paper.json` | `24` | **`+$47.33`** | **`+21.26%`** | **`82.4%`** (`14/3/7`) | `$13.14` | — | **`0`** |
| `btc_1h_mtf_sniper_compounding.json` | `24` | **`+$29.02`** | **`+20.59%`** | **`82.4%`** (`14/3/7`) | **`7.09%`** (`$9.20`) | **`$100.00 -> $129.02`** | **`0`** |

全仓最终验证：`uv run ruff check src tests` 零告警、`uv run pytest -q` **191 passed**、`uv run poly-mm doctor` 全部配置 `OK`。
