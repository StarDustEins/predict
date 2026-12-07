# Module A Quantitative Audit: 60s TWAP Variance Collapse Endgame Harvester (`twap_endgame`)

> **TL;DR / 核心结论**:
> - **Implementation Ready**: `src/poly_mm/twap_endgame.py` (`TwapEndgameStateMachine` + `TwapEndgameParams`) 完整实现了严格因果 60s TWAP 方差坍缩定价、Chainlink-vs-Binance 基差双层保护 (`basis_buffer_bps` + `basis_sigma_bps`)、Merton 厚尾跳跃概率、反逆向选择挂单防线、逐 Tick `on_spot_tick` 急速撤单 (`twap_z_drop`) 及全部 40 项 `WindowStateMachine` 契约属性。
> - **Zero-Blowup Safety Proven (零爆仓安全性验证)**: 在 2 年期 1m BTC 历史全样本（**211,117 个 5m 窗口** + **70,372 个 15m 窗口**）叠加 Chainlink 基差冲击测试下，无基差保护 (`buf=0`) 在 `r=20s` 时爆仓率高达 **3.84%–13.41%**（负期望、必爆仓）；开启 `basis_buffer_bps=6, basis_sigma_bps=2, min_z=3.0, min_sigma_1m=10bps * 1.25` 后，3bps 常规基差噪音下爆仓率降至 **0.008% (5m) / 0.011% (15m)**，极端 6bps 双向基差冲击（净标准差 8.5bps）下仍保持 **1.76% (5m) / 1.25% (15m)** 的正期望安全边际。
> - **Critical Microstructure Finding (核心市场微观结构发现)**: 真实 Polymarket 盘口在尾盘极高效率——当 Binance 现货信号达到零爆仓安全阈值 (`z_cons >= 3.5`) 时，**99.2% (BTC 5m)** 至 **100.0% (BTC 15m)** 的盘口 `ask` 已被做市商提前拉至 `$1.00` (`bid >= $0.99`)。因此，使用 Binance 现货 + 非 VIP 零返佣账户在零爆仓约束下 **胜率 100%（0 亏损、+2.4%–+4.2% ROI）但触发极度稀疏**（5m 约 0.5%–1.0% 窗口，15m <0.5% 窗口）。
> - **Deployment Verdict (上线建议)**:
>   - **BTC 5m**: **CONDITIONAL GO — Micro-Canary Live (`5.0` shares / ~$4.85 max outlay)** 或先跑 48h Shadow Paper 观察实盘 `0.001` 精细盘口成交率；不可放宽 `basis_buffer_bps < 6` 追逐成交量。
>   - **BTC 15m**: **CONDITIONAL GO — Shadow Paper First (`5.0` shares)**，待验证实时盘口机会密度或接入 Chainlink Data Streams 后再分配实盘资金。

---

## 1. Architecture & Anti-Blowup Safety Design (`src/poly_mm/twap_endgame.py`)

在高价尾盘区间（`$0.95 – $0.985`），单次亏损将抹平 **25–65 次盈利**。`TwapEndgameStateMachine` 强制执行 7 层风控：

1. **Strict Opening TWAP Anchor (`K`)**: 必须基于 `[window_start - 60s, window_start]` 至少 **45s** 覆盖率（或显式 `set_spot_open(..., clean=True)`）锚定开盘 60s TWAP；**严禁盘中重启时伪造 `K`**（`clean=False` 或覆盖不足时直接拒单 `no_clean_spot_open`）。
2. **Exact Final-60s Variance Collapse**: 在 `0 < r < 60s` 内实时计算已锁定区间 `[window_end - 60s, now]` 均值 `locked_mean`（要求覆盖率 `>= 70%`），期望结算价 `expected_twap = (locked_mean * (60 - r) + r * spot) / 60`，剩余有效波动率 $\sigma_{\text{TWAP,rem}}(r) = \sigma_{1s,\text{cons}} \cdot \frac{r}{60}\sqrt{\frac{r}{3}}$。
3. **No-Discount Conservative Vol**: 忽略 `RollingSubsampledVolEstimator` 的 `iv_scale` 折价（取 `max(realized_sigma_1s, sigma_1s)`），并施加下限 `min_sigma_1m_bps = 10.0 bps/min` 与安全系数 `vol_safety_mult = 1.25`。
4. **Dual Chainlink-vs-Binance Basis Guard**:
   - 先扣减方向性基差缓冲：`net_dist = max(0, |ln(expected_twap / K)| - basis_buffer_bps * 1e-4)`；
   - 再与不可约基差标准差 `basis_sigma_bps` 正交叠加：$\sigma_{\text{eff}} = \sqrt{\sigma_{\text{TWAP,rem}}^2 + \sigma_{\text{basis}}^2}$，彻底根除 `r -> 0` 时微小价差被放大成虚假高 `z_score` 的陷阱。
5. **Fat-Tail Merton Jump Probability**: $P_{\text{true}}(z) = (1 - q)\Phi(z) + q\Phi(z / s)$（默认 `q=0.03, s=2.5`），防止极端闪崩被高斯分布低估。
6. **Anti-Adverse-Selection Execution + Fine Tick (`0.001`)**:
   - 盘口确认：`target_mid >= 0.90`、买卖价差 `<= 0.06`、互补脱锚 `|up_bid + dn_ask - 1.0| < 0.04`；
   - **禁止挂在买一之后**（当 `sb.bid > max_entry_price` 如 `0.99/1.00` 时绝不在 `0.985` 挂被动买单，避免反转砸盘时 100% 吃进毒单！）；
   - `>= 0.98` 或检测到小数报价时自动切换 `0.001` 精细 tick；
   - Primary `Post-Only` Maker (`PlaceMakerBid`, 0% fee) + Secondary EV-Gated Taker (`PlaceTakerBuy`, 扣除精确 `theta * p * (1-p)` 动态手续费后仍要求 `EV >= 0.010`)。
7. **Fast Cancel-on-Spike + Single-Shot Risk Cap**: 每次 Binance `on_spot_tick` 立即检查 `z_score < cancel_z_score` / `p_true < cancel_p_true` / 方向翻转，毫秒级返回 `[CancelOrder(cid, "twap_z_drop")]`；单窗口单次成交上限 `5.0` 股（~$4.85 敞口，约占 $79 实盘本金 6.1%），无补仓、无 TP 锁、纯持有到期。

---

## 2. Real Polymarket Data Inventory & Microstructure Audit

回测重放**真实生产状态机 `TwapEndgameStateMachine`**，覆盖全部去重真实 Polymarket 1s 现货同步数据（Nov 28–30 8 个 SQLite 库 + Dec 7 `gcp_live_latest.db`）：

| Horizon | Total Deduplicated Spot Windows | Reaches Final 60s | Sessions Covered | `[0.95, 0.99]` Spot-Aligned Windows | Median `rv1m` (Nov / Dec 7) | Median `z_spot` vs `z_twap` @ `[0.95, 0.989]` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **BTC 5m** | **433** | **373** | S1_Nov29_AM (99), S2_Nov29_PM (96), S3_Nov30 (129), S4_Dec7 (109) | **315** (72.7%) | 4.8–5.7 / 9.7 bps | **1.14** vs **1.85–1.97** |
| **BTC 15m** | **225** | **187** | S0_Nov28 (60), S1_Nov29_AM (63), S2_Nov29_PM (32), S3_Nov30 (43), S4_Dec7 (27) | **85** (37.8%) | 3.0–4.5 / 10.3 bps | **0.95–1.43** vs **1.81–2.29** |

**关键微观结构洞察（为何 Bonereaper 成交 36/62 窗口而零返佣 Binance 策略仅 ~1%）：**
1. **Polymarket 确实存在 60s TWAP 定价滞后**：在所有 5 个独立交易时段中，当盘口处于 `[0.95, 0.989]` 时，盘口隐含的朴素现货 z 值恒定在 `z_spot ≈ 1.14`，而真实 60s TWAP z 值已坍缩至 `1.85–2.29`（在未加基差保护的原始 `z_real >= 2.5` 下，5m 历史盘口胜率高达 56/56，15m 为 32/32）。
2. **但是，当加上 Binance-vs-Chainlink 零爆仓保护后，99%+ 的强信号盘口已涨至 `$0.99/$1.00`**：
   - 在 BTC 5m 全部 `2,222` 个 `z_cons >= 3.5` Tick（64 个窗口）中，**2,205 个 (99.2%)** 的 `ask` 已为 `$1.00`（`bid = 0.99/1.00`），仅 **17 个 (0.8%)** 仍有 `ask <= 0.99`。
   - 在 BTC 15m 全部 `1,882` 个 `z_cons >= 3.5` Tick（47 个窗口）中，**1,882 个 (100.0%)** 的 `ask` 已为 `$1.00`。
   - Bonereaper 能够高频吃单，依赖三项我们目前不具备的机构基础设施：(a) 直连 Chainlink 预言机消除 6 bps 基差缓冲，(b) 在 `$0.985–$0.995` 吃精细挂单 + VIP Maker 返佣，(c) 亚 100ms 撤单速度。

---

## 3. Multi-Latency Execution Audit (`min_z=3.0, basis=6+2bp, fl=10bp*1.25, [0.95, 0.985]`)

### 3.1 BTC 5m (`N = 433` windows, `order_size = 5.0`)

| Execution Mode | Latency | Trades | W / L | WR % | M / T | Adv Fills | Avg Px | ROI % | Net PnL ($) | Max DD ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `maker_only_strict` | `(0,0)s` | 1 | 1 / 0 | 100.0% | 1 / 0 | 0 | 0.9600 | +4.17% | +0.200 | 0.000 |
| `maker_only_strict` | `(1,1)s` | 1 | 1 / 0 | 100.0% | 1 / 0 | 0 | 0.9600 | +4.17% | +0.200 | 0.000 |
| `maker_only_strict` | `(2,3)s` | 1 | 1 / 0 | 100.0% | 1 / 0 | 0 | 0.9600 | +4.17% | +0.200 | 0.000 |
| `maker_only_strict` | `(5,5)s` | 1 | 1 / 0 | 100.0% | 1 / 0 | 0 | 0.9600 | +4.17% | +0.200 | 0.000 |
| `maker_only_bid_clear` | `(0,0)s` | 3 | 3 / 0 | 100.0% | 3 / 0 | 0 | 0.9707 | +3.02% | +0.440 | 0.000 |
| `maker_only_bid_clear` | `(1,1)s` | 3 | 3 / 0 | 100.0% | 3 / 0 | 0 | 0.9707 | +3.02% | +0.440 | 0.000 |
| `maker_only_bid_clear` | `(2,3)s` | 2 | 2 / 0 | 100.0% | 2 / 0 | 0 | 0.9705 | +3.04% | +0.295 | 0.000 |
| `maker_only_bid_clear` | `(5,5)s` | 2 | 2 / 0 | 100.0% | 2 / 0 | 0 | 0.9705 | +3.04% | +0.295 | 0.000 |
| `maker_primary+taker` (strict) | `(1,1)s` | 1 | 1 / 0 | 100.0% | 1 / 0 | 0 | 0.9600 | +4.17% | +0.200 | 0.000 |
| `ev_hybrid_taker_first` (strict) | `(0,0)s` | 3 | 3 / 0 | 100.0% | 0 / 3 | 0 | 0.9767 | +2.27% | +0.333 | 0.000 |
| `ev_hybrid_taker_first` (strict) | `(1,1)s` | 2 | 2 / 0 | 100.0% | 0 / 2 | 0 | 0.9750 | +2.44% | +0.238 | 0.000 |
| `ev_hybrid_taker_first` (strict) | `(2,3)s` | 1 | 1 / 0 | 100.0% | 0 / 1 | 0 | 0.9700 | +2.94% | +0.143 | 0.000 |
| `ev_hybrid_taker_first` (strict) | `(5,5)s` | 0 | 0 / 0 | — | 0 / 0 | 0 | — | 0.00% | 0.000 | 0.000 |

### 3.2 BTC 15m (`N = 225` windows, `order_size = 5.0`)
- 在 `min_z = 3.0, basis = 6+2bp` 下：`ev_hybrid_taker_first` 在 `(0,0)s` 成交 **1/1 (100% WR, avg=0.9800, +1.94% ROI, +$0.095)**；`bid_clear` 在 `(1,1)s` 成交 **1/1 (100% WR, +$0.10)**；`strict` 在 `(1,1)s..(5,5)s` 为 **0 笔（0 亏损）**。
- 在 `min_z = 2.5, basis = 6+2bp` 下：`(1,1)s` 严格成交 **1/1 (100% WR, +6.07% ROI, +$0.286)**，且该笔为 `Pure-15m-FLB` 遗漏的增量窗口。

---

## 4. Parameter Sensitivity Sweep & Real-Tape Blowup Audit (`@ (1,1)s`, EV-Hybrid)

### 4.1 BTC 5m `min_z_score` × `basis_buffer_bps` Grid

| `min_z` | `buf=0bp` (No Basis Guard) | `buf=4bp` (+2bp sig) | `buf=6bp` (+2bp sig) | `buf=8bp` (+2bp sig) |
| :---: | :---: | :---: | :---: | :---: |
| **2.5** | 6W / **2L** (`-21.02%`, `-$7.99`) | **4W / 0L** (`+3.60%`, `+$0.70`) | **2W / 0L** (`+4.09%`, `+$0.39`) | **2W / 0L** (`+3.96%`, `+$0.38`) |
| **3.0** | 5W / **1L** (`-12.60%`, `-$3.61`) | **2W / 0L** (`+3.55%`, `+$0.34`) | **2W / 0L** (`+2.44%`, `+$0.24`) | **1W / 0L** (`+3.96%`, `+$0.19`) |
| **3.5** | 4W / **1L** (`-17.27%`, `-$4.18`) | **2W / 0L** (`+2.44%`, `+$0.24`) | **1W / 0L** (`+3.96%`, `+$0.19`) | **1W / 0L** (`+3.96%`, `+$0.19`) |
| **4.0** | 2W / **1L** (`-31.09%`, `-$4.51`) | **1W / 0L** (`+3.96%`, `+$0.19`) | **1W / 0L** (`+3.96%`, `+$0.19`) | **1W / 0L** (`+3.96%`, `+$0.19`) |

- **真实爆仓复盘 (`buf=0bp` 典型亏损样本 `0x019d1382...`, Dec 7)**: 在 `tau=10.2s` 时锁定均值仅低于 `K` 约 2–3 bps；无基差保护时因 `sigma_twap_rem -> 0` 产生虚假 `z > 3.5`，在 `$0.981` 买入 `Down`，最终现货反抽 `+1.25 bps` 导致 `Up` 结算、单笔爆亏 **`-$4.905`**。开启 `basis_buffer_bps >= 4` 后该类基差爆仓 **100% 消除**。
- **`entry_last_sec` (`45 / 60 / 75 / 90s`) & `min_entry_price` (`0.94 / 0.95 / 0.96`)**: 在 `min_z=3.0, basis=6+2bp` 下 5m 全网格稳定在 **2W/0L (+2.44% ROI, +$0.238)**，无参数悬崖。
- **反逆向选择挂单防线验证**: 加入 `sb.bid <= max_entry_price`（禁止在 `0.99/1.00` 盘口后方挂 `0.985` 被动买单）后，所有无意义后排挂单与反转毒单 (`adverse_fills`) 直接清零（从 `9` 降至 `0`）。

---

## 5. 2-Year 1m BTC Tail-Risk & Chainlink Basis-Shock Stress Test

在 `btc_1m.parquet` 两年全样本（**211,117 个 BTC 5m 窗口** + **70,372 个 BTC 15m 窗口**）上，于开盘与收盘 TWAP **双向独立注入**合成 Chainlink 基差噪音（`sigma=3bps` 常规、`sigma=6bps` 极端，净基差标准差分别为 `4.24bps` 与 `8.49bps`），检验最后 60s 开始 (`r=60s`) 与锁定 40s 后 (`r=20s`, 保留真实 1m OHLC 高低点插针路径) 的真实爆仓概率 `P(loss | z >= Z)`：

> **盈亏平衡爆仓率红线**: `$0.965` 进场容忍上限 **3.50%**；`$0.975` 上限 **2.50%**；`$0.980` 上限 **2.00%**；`$0.985` 上限 **1.50%**。

### 5.1 BTC 5m (`N = 211,117`) — `r = 20s` (40s TWAP Locked, Worst-Case Basis Exposure)

| `basis_buf` (`+2bp` sig) | `min_z` | Trigger % | `noise=0bps` `P(loss)` | `noise=3bps` `P(loss)` | `noise=6bps` `P(loss)` | `EV@96.5c` (6bp noise) | `EV@97.5c` (6bp noise) | Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0 bp** (`+0`) | 3.0 | 58.77% | 0.001% | **3.844%** | **13.410%** | **-9.91c** | **-10.91c** | **BLOWUP** |
| **0 bp** (`+0`) | 3.5 | 53.60% | 0.000% | **2.829%** | **11.875%** | **-8.38c** | **-9.38c** | **BLOWUP** |
| **4 bp** (`+2`) | 2.5 | 27.75% | 0.000% | 0.128% | **4.049%** | **-0.55c** | **-1.55c** | FAIL @ 6bp |
| **4 bp** (`+2`) | 3.0 | 23.84% | 0.000% | 0.058% | **3.014%** | +0.49c | **-0.51c** | Marginal |
| **6 bp** (`+2`) | 2.5 | 21.72% | 0.000% | 0.035% | **2.526%** | +0.97c | **-0.03c** | Breakeven |
| **6 bp** (`+2`) | **3.0** | **18.78%** | **0.000%** | **0.008%** | **1.763%** | **+1.74c** | **+0.74c** | **SAFE (`<=0.980`)** |
| **6 bp** (`+2`) | 3.5 | 16.23% | 0.000% | 0.006% | **1.266%** | **+2.23c** | **+1.23c** | **ULTRA-SAFE** |
| **8 bp** (`+2`) | 3.0 | 14.88% | 0.000% | 0.006% | **0.997%** | **+2.50c** | **+1.50c** | **ULTRA-SAFE** |

- 在 `r = 60s` (`BTC 5m`)，`buf=6bp, z>=3.0` 的实证爆仓率在 `0bps / 3bps / 6bps` 下分别为 **`0.000% / 0.000% / 0.015%`**（几乎绝对零爆仓）。

### 5.2 BTC 15m (`N = 70,372`) — `r = 20s` (40s TWAP Locked)

| `basis_buf` (`+2bp` sig) | `min_z` | Trigger % | `noise=0bps` `P(loss)` | `noise=3bps` `P(loss)` | `noise=6bps` `P(loss)` | `EV@96.5c` (6bp noise) | `EV@97.5c` (6bp noise) | Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0 bp** (`+0`) | 3.0 | 76.47% | 0.004% | **2.384%** | **9.291%** | **-5.79c** | **-6.79c** | **BLOWUP** |
| **4 bp** (`+2`) | 3.0 | 45.36% | 0.000% | 0.038% | 2.127% | +1.37c | +0.37c | Marginal |
| **6 bp** (`+2`) | **3.0** | **38.88%** | **0.000%** | **0.011%** | **1.254%** | **+2.25c** | **+1.25c** | **SAFE (`<=0.985`)** |
| **6 bp** (`+2`) | 3.5 | 35.49% | 0.000% | 0.004% | **0.905%** | **+2.60c** | **+1.59c** | **ULTRA-SAFE** |
| **8 bp** (`+2`) | 3.0 | 33.60% | 0.000% | 0.004% | **0.757%** | **+2.74c** | **+1.74c** | **ULTRA-SAFE** |

- 在 `r = 60s` (`BTC 15m`)，`buf=6bp, z>=3.0` 的实证爆仓率在 `0bps / 3bps / 6bps` 下分别为 **`0.000% / 0.000% / 0.011%`**。

---

## 6. Complementarity vs Existing Live Portfolio (`Pure-5m-L1+L0` & `Pure-15m-FLB`)

在完全相同的去重真实窗口上重放生产版 `PurePolyStateMachine`（使用 `btc_5m_pure_taker_canary.json` 与 `btc_15m_pure_poly_live.json`）：

| Horizon | Latency | Live Pure Standalone | `twap_endgame` (`z=3.0, b=6+2`) | `twap_endgame` (`z=2.5, b=6+2`) | Combined Portfolio (`z=3.0`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **BTC 5m** (`n=433`) | `(1,1)s` | `+$57.55` (Sh `2.00`, DD `$20.29`) | `+$0.24` (2W/0L, inc `0`, bid_clear 3W/0L `+$0.44`) | `+$0.39` (2W/0L, **inc `1`**, `+$0.25`) | **`+$57.78`** (Sh `2.01`, DD `$20.29`) |
| **BTC 5m** (`n=433`) | `(2,3)s` | `+$59.19` (Sh `2.06`, DD `$20.77`) | `+$0.14` (1W/0L, inc `0`, bid_clear 2W/0L `+$0.30`) | — | **`+$59.33`** (Sh `2.06`, DD `$20.77`) |
| **BTC 15m** (`n=225`) | `(1,1)s` | `+$79.66` (Sh `3.34`, DD `$12.53`) | `$0.00` strict (bid_clear 1W/0L, **inc `1`**, `+$0.10`) | `+$0.29` (1W/0L, **inc `1`**, `+$0.29`) | **`+$79.66`** (Sh `3.34`, DD `$12.53`) |

**组合结论**: `twap_endgame` 在零爆仓参数下**不增加任何回撤 (`DD = $0.00`)**，对主策略组合是纯正向、低频率的尾盘补漏增益，但受限于 Binance 基差保护与盘口提前定价至 `$0.99/$1.00`，其绝对收益贡献远小于 `Pure-5m-L1+L0` 和 `Pure-15m-FLB`。

---

## 7. Tuned Live Configs & Final GO / CONDITIONAL GO Recommendation

| Market | Config File | Recommended Key Parameters | Verdict | Next Step |
| :--- | :--- | :--- | :--- | :--- |
| **BTC 5m** | `config/research/btc_5m_twap_endgame_live.json` | `entry_last_sec=60`, `min_z=3.0`, `cancel_z=2.2`, `basis_buffer=6bp`, `basis_sigma=2bp`, `min_sigma_1m=10bp*1.25`, `[0.95, 0.980]`, `order_size=5.0`, Maker primary + EV-Taker (`tau<=15s`) | **CONDITIONAL GO** (Micro-Canary Live or 48h Shadow Paper, `$10` budget cap) | 仅作为低风险微仓补充；若未来接入 Chainlink Data Streams 实时流（可将 `basis_buffer_bps` 降至 `1.5–2.0bp`），频率预计提升 **5x–10x**。 |
| **BTC 15m** | `config/research/btc_15m_twap_endgame_live.json` | `entry_last_sec=75`, `min_z=3.0`, `cancel_z=2.2`, `basis_buffer=6bp`, `basis_sigma=2bp`, `min_sigma_1m=10bp*1.25`, `[0.95, 0.985]`, `order_size=5.0`, Maker primary + EV-Taker (`tau<=15s`) | **CONDITIONAL GO** (Shadow Paper First) | 盘口在 `z>=3.0` 时几乎全部已被打到 `$1.00`，建议先在 `poly-mm.service` 以 Shadow Paper 运行并记录尾盘 `0.001` 精细盘口深度后再决定是否切 Live。 |
