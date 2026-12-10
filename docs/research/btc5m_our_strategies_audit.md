# 我方 BTC 5m 策略全量代码、配置与实证深度审计（对标 Almach 架构）

- **审计范围**：`/Users/elysioneins/orca/projects/predict` 全部 4 大 BTC 5m 策略引擎源码、2 份服务清单、8 份 BTC 5m 策略配置、组合风控与动态仓位系统、链上 `MERGE`/`REDEEM` 引擎，以及全部历史实盘/纸盘/回测研究报告。
- **对标基准（Almach Ground Truth）**：[`docs/research/almach_market_btc_5m_15m.md`](almach_market_btc_5m_15m.md) 与 [`docs/research/almach_macro_evolution_cashflow.md`](almach_macro_evolution_cashflow.md)（基于 `data/almach/` 全量无损数据：BTC 5m 全周期 `43,286` 场、净利 `+$284,575`、ROI `+2.34%`；近 14 天 `3,888` 完整窗口、`58,826` 笔成交、`98.14%` Maker + `1.86%` Taker、净利 `+$27,125`、全组合峰值营运资金仅 `$9,414`、日均换手 `189.5x`、成熟期年化 Sharpe `17.56`）。
- **程序化核验脚本**：[`scripts/audit_our_btc5m_vs_almach_design.py`](../../scripts/audit_our_btc5m_vs_almach_design.py)（运行 `uv run python scripts/audit_our_btc5m_vs_almach_design.py` 即可 100% 复现本文全部配置抽取、代码行号断言、动态费率表与 `portfolio_risk` / `sizing` 压力测试数据）。

---

## 核心执行摘要（Executive Summary）

### 一、我方 4 大 BTC 5m 引擎全景现状

| 引擎编号 | 策略引擎 / 代码类 | 部署状态（[`live_service_btc_hybrid_1h_har.json`](../../config/research/live_service_btc_hybrid_1h_har.json)） | 价格带 × 时间窗 | 核心文档实证业绩（严格因果） | 对标 Almach 定位 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **E1** | **`Pure-5m-L0`**<br>`PurePolyStateMachine` (`pure_mm.py`, 625 LOC) | **LIVE 实盘**<br>`id="POLY-PURE-BTC5M-L1"`，配额 `8.0%`（Zero-Binance） | `[0.88, 0.96]`<br>`t ∈ [120, 240]s` | 460 窗 5/5 时段全延迟正收益：`WR 96.7%`、`ROI +3.53%`、`Sh +2.92`、`DD $14.71`、`P(>0)=99.6%`（但 R:R `1:13.9`、100% Taker） | 仅覆盖 Almach Mode A 的极窄终局片段，且放弃 0-fee Maker 与早期建仓 |
| **E2** | **`PreOpen-5m-MR`**<br>`PreOpenMr5mStateMachine` (`preopen_mr_5m.py`, 510 LOC) | **PAPER 纸盘观察**<br>`id="POLY-PAPER-BTC5M-PREOPEN"`（Binance 1m） | `[0.45, 0.51]`<br>`t ∈ [-70, -65]s` | 2 年严 OOS `n=9,393`（`MR_Price4`）：`WR 56.45%`、`+4.70¢/sh`、`12/12` 盈利月、`AnnSh +9.72`；409 真窗 `WR 66.0%`、`+14.25¢/sh` | **100% 正交**于 Almach（Almach 盘前成交为 `0.00%`），但 100% 吃单承受峰值 `250 bps` 费率 |
| **E3** | **`v5-Chop Favorite-MM`**<br>`WindowStateMachine` (`state_machine.py`, 1,725 LOC) | **ARCHIVED / 停用**<br>（未纳入当前混合实盘服务） | `[0.53, 0.82]`<br>`t ∈ [12, 270]s` | 实盘 20h (`132w`)：16:00 前 `v4.2` `+$65.41 (+17.8%)` → 16:00 后 `C7/C8/v5` **`-$34.91 (-3.91%)`**，`adv_inflight` 飙至 `64.2%–81.8%` | 与 Almach 同样做盘中 Maker，但 `entry_max=0.82` 切掉 Almach 104% 利润带且在 `1–3.3s` RTT 下自毁于撤单风暴 |
| **E4** | **`TWAP-Endgame-5m`**<br>`TwapEndgameStateMachine` (`twap_endgame.py`, 1,047 LOC) | **ARCHIVED / 5m 未上**<br>（仅 15m/1h/4h 在线各 `6%`） | `[0.95, 0.98]`<br>`t ∈ [240, 298]s` | 433 真窗：`WR 100%`、`DD $0.00`、`ROI +2.44%..+4.17%`，但仅成交 **`1–3` 笔（`0.23%–0.69%` 覆盖）**、总赚 `$0.14–$0.44` | 因缺 Chainlink 直连被迫加 `6+2bp` 基差盾，99.2% 信号盘口已被打到 `$1.00` |

### 二、我方 BTC 5m 相对 Almach 的 Top 6 代码与架构鸿沟

1. **执行与费率结构倒挂（100% 付 `θ=0.05` Taker 费 vs Almach `98.14%` 零费 Maker + `1.86%` 手术刀 Taker）**：Almach 靠 `98.14%` 零费 Maker 拿走 `$22,580` 净利 + `$1,474` 返佣，仅在现货 `[-5s, 0s]` 强突破 / 硬止损时发射 `1.86%` Taker 并跑出 `+3.662%` 费后 ROI；我方实盘 `Pure-5m-L0` 与纸盘 `PreOpen-5m-MR` 却是 **100% Taker**（`0.50` 处白交 `1.25¢ / 250 bps`、`0.91` 处交 `0.41¢ / 45 bps` 且零 Maker 返佣），而我方唯一 Maker 引擎 `v5-Chop` 又因 **1.0s–3.3s 真实 CLOB RTT** 下叠满 12+ 个微观撤单器导致 `adverse_inflight` 飙升至 `64.2%–81.8%`。
2. **价格带与利润峰值的结构性错位**：Almach 近 14 天在 BTC 5m `[0.80, 1.00]` 赚取 `+$28,213`（占总净利 **`104.0%`**），在 `[0.70, 0.80)` 亏损 `-$7,080`（`[0.65, 0.85]` Maker 净亏 `-$1,239`）；我方 `v5-Chop` 全部 4 份配置却设 `entry_max_price = 0.82`，**一刀切掉了 Almach 104% 利润来源**，反将全部火力锁死在最毒的 `[0.53, 0.82]` Maker 区间！与此同时，实盘 `POLY-PURE-BTC5M-L1` 虽然配置了 `early_tranche` (`[0.75, 0.85]`) 却把 `early_tranche_enabled` 设成了 **`false`**，只守 `[0.88, 0.96]` 窄带，单笔 R:R 极端劣化至 **`1:13.9`**。
3. **单活跃单 / 单批建仓 / 缺失 Mode B 双模切换**：Almach 单窗口平均 `5.35` 笔逻辑单（`500-sh` 标准块、`2,000-sh` 封顶），并具备 **Mode A（顺势动量）↔ Mode B（低价 `<0.50` 逆势 Pair-Arb）一键切模能力**（12/05 暴跌后 12/06–07 中位价直降 `0.70 -> 0.16`，`AvgPC` 降至 `0.842`，两天狂赚 `+$5,061`）；我方全部引擎强制 `ActiveOrder <= 1`、`1-clip`（`5/5` 股）、`no_add_higher=true`、`sl_enabled=false`（`Pure-5m-L0`），无任何 Mode B 对冲套利能力。
4. **盘中 `MERGE` 循环与 `REDEEM` 周转率差距超 10 倍**：Almach `99.01%` 的 `MERGE` 在到期前完成（成交后中位 `20s` 回笼 USDC），`REDEEM` 到期后中位 `31s` 回笼，实现日均 `189.5x` 资本周转；我方 `v5-Chop` 全部 3 份配置把 `tp_max_opp_price` 和 `tp_dust_opp_price` 均设为 **`0.0`**（实盘 `P4–P5` 0 笔 TP 锁仓），`PreOpen-5m-MR` 与 `TWAP-Endgame-5m` 的 `check_merge()` 直接硬编码 `return None`，且 `config.py:149` 默认 `redeem_grace_sec = 120.0s` 叠加 `redeem_poll_sec = 60.0s` 导致资金在到期后锁死长达 **`180s`**！
5. **组合风控分配器（`portfolio_risk`）与 BTC 5m 收益分布致命失配**：实测调用 `risk_allocator.py` 与 `sizing.py` 证明——在 `$79–$100` 钱包下，`8%` 预算池仅 `$6.32–$8.00`，**只要有 1 笔 `$4.55` 持仓待赎回即刻触发 `insufficient_affordable_cash` 饿死下一场**；`Pure-5m-L0`（`96.5%` WR，`0.91` 进场）在 10 笔内仅出现 **2 笔正常尾部亏损（自然概率 `4.57%`，约每 1.5 天发生一次）** 即立刻被 `rolling_deterioration` 热降级为 `DEMOTED_PAPER`，且恢复期 `9W/1L` 纸盘 ROI 仍为 `-3.11% < +3.0%` 被永久锁死纸盘；此外 `risk_allocator.py:394` 硬编码 `(win_rate - 0.80)` 严重惩罚 `PreOpen-5m-MR` / Mode B 等中低胜率高赔率策略，且 `max_consecutive_losses = 4` 对 `PreOpen-5m-MR` 在 **7 天内有 `98.49%` 误杀概率**！
6. **具体代码与配置级 Bug**：(a) [`pure_mm.py:476`](../../src/poly_mm/pure_mm.py#L476) 吃单限价 `min(0.99, ask + 0.04)` 未受 `entry_max_price=0.96` 上限约束，薄盘口 `0.96` 触发可扫到 **`0.99`（1:104 R:R！）**；(b) [`preopen_mr_5m.py:373`](../../src/poly_mm/preopen_mr_5m.py#L373) `self._entry_attempted = True` 在 `on_order_rejected` 后永不重置，1 次瞬态拒单即永久放弃窗口；(c) [`strategy.py:2572`](../../src/poly_mm/strategy.py#L2572) 的 `min_order_shares=5.0` 会拦截部分成交 FAK（如 `3.5` 股）的 `TP_LOCK` 保护单；(d) [`btc_5m_v5_compound_v2.json:26-27`](../../config/research/btc_5m_v5_compound_v2.json#L26-L27) 开启了已被自身消融实验证伪的 `keep_cheap_resting_bid=true + min_order_rest_sec=2.0`（实证拖累 `-$8.99`）。

---

## 第 1 节：我方全部 BTC 5m 策略全量盘点与历史实证业绩档案

### 1.1 服务部署清单与 8 份 BTC 5m 配置文件全景

程序化扫描 [`config/research/live_service_btc_hybrid_1h_har.json`](../../config/research/live_service_btc_hybrid_1h_har.json)（当前线上多策略服务 `poly-mm-btc-hybrid`）与旧版 [`config/research/live_service_btc_multi.json`](../../config/research/live_service_btc_multi.json)（`poly-mm-btc-pure`）确认：

- **当前线上 LIVE（1 个 BTC 5m 槽位）**：
  - `id="POLY-PURE-BTC5M-L1"`，`label="Pure-5m-L0"`，`mode="live"`，`enabled=true`，`use_binance_feed=false`，`allocated_budget_pct=0.08`（占总可部署资金 `70%` 中的 `11.4%`，另有 `30%` 永久现金储备 `cash_reserve_pct=0.30`），指向 [`config/research/btc_5m_pure_taker_canary.json`](../../config/research/btc_5m_pure_taker_canary.json)。
  - **命名与实跑配置漂移核实**：槽位 ID 虽带 `-L1` 后缀，且配置文件 L42–L49 已预设 L1 早盘突破参数（`[15, 120]s`, `[0.75, 0.85]`, `5 sh`），但 L41 **`"early_tranche_enabled": false`**——说明当前实盘实际仅启用了 `Pure-5m-L0`（`[120, 240]s`, `[0.88, 0.96]`）单段策略。
- **当前线上 PAPER（1 个 BTC 5m 槽位）**：
  - `id="POLY-PAPER-BTC5M-PREOPEN"`，`label="PreOpen-5m-MR"`，`mode="paper"`，`enabled=true`，`use_binance_feed=true`，指向 [`config/research/btc_5m_preopen_mr_paper.json`](../../config/research/btc_5m_preopen_mr_paper.json)（影子纸盘收集 `-90s/-65s` 盘口探针，无实盘资金）。
  - *注：同服务还运行 2 个山寨 5m 纸盘监控（`ETH-5m-Paper`, `SOL-5m-Paper`，均复用 `pure_poly` 引擎）与 5 个非 5m BTC 实盘策略（`Pure-15m-FLB 26%`、`HAR-MR-1h 18%`、`TWAP-Endgame-15m/1h/4h` 各 `6%`）。*
- **已归档 / 停用（2 大引擎，6 份 BTC 5m 配置文件）**：
  - **`v5-Chop / Favorite-MM` 家族**（[`btc_5m_v5_live_canary.json`](../../config/research/btc_5m_v5_live_canary.json)、[`btc_5m_v5_compound_v2.json`](../../config/research/btc_5m_v5_compound_v2.json)、[`btc_5m_v5_candidate.json`](../../config/research/btc_5m_v5_candidate.json)、[`btc_5m_compounding_ma_merge.json`](../../config/btc_5m_compounding_ma_merge.json)、[`btc_5m_paper.json`](../../config/btc_5m_paper.json)）：未接入任何当前实盘服务。
  - **`TWAP-Endgame-5m`**（[`btc_5m_twap_endgame_live.json`](../../config/research/btc_5m_twap_endgame_live.json)）：5m 独立候选配置未纳入 `live_service_btc_hybrid_1h_har.json`（该引擎仅部署于 15m/1h/4h）。

#### 表 1-A：8 份 BTC 5m 配置文件核心参数程序化抽取矩阵

| 配置文件 | 引擎类型 (`strategy_type`) | 执行模式 | 活跃时间窗 (`t_rel`, s) | 活跃价格带 | `clip / max_net` | 动态 sizing | 止损 (`SL`) | 止盈锁 (`TP_LOCK`) | 翻转上限 (`max_flips`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`btc_5m_pure_taker_canary.json`](../../config/research/btc_5m_pure_taker_canary.json) | `pure_poly` (**LIVE**) | `taker_fak` (100%) | `[120, 240]` (`early=OFF`) | `[0.88, 0.96]` | `5 / 10` (`dyn 5–15`) | `True` (`risk 35%`, `ratio 1.0`) | **OFF** (`false`) | Maker `<=0.04` (`tau>=25s`) | `0` |
| [`btc_5m_preopen_mr_paper.json`](../../config/research/btc_5m_preopen_mr_paper.json) | `btc_5m_preopen_mr` (**PAPER**) | `taker_fak` (100%) | `[-70, -65]` (盘前) | `[0.45, 0.51]` | `5 / 5` | `False` | **OFF** | **OFF** | `0` |
| [`btc_5m_twap_endgame_live.json`](../../config/research/btc_5m_twap_endgame_live.json) | `twap_endgame` (Archived) | Maker 优先 + `tau<=15s` Taker | `[240, 298]` (终局 60s) | `[0.95, 0.98]` | `5 / 5` | `False` | **OFF** | **OFF** | `0` |
| [`btc_5m_v5_live_canary.json`](../../config/research/btc_5m_v5_live_canary.json) | `favorite_mm` (Archived) | Maker Post-Only + HardSL Taker | `[12, 270]` | **`[0.53, 0.82]`** | `5 / 5` | `False` | 2-Stage (`0.76/0.78`) | **OFF** (`0.0 / 0.0`) | `1` |
| [`btc_5m_v5_compound_v2.json`](../../config/research/btc_5m_v5_compound_v2.json) | `favorite_mm` (Archived) | Maker Post-Only + HardSL Taker | `[12, 270]` | **`[0.53, 0.82]`** | `5 / 5` (`dyn 5–25`) | `True` (`risk 12.5%`) | 2-Stage (`0.76/0.78`) | **OFF** (`0.0 / 0.0`) | `1` |
| [`btc_5m_v5_candidate.json`](../../config/research/btc_5m_v5_candidate.json) | `favorite_mm` (Archived) | Maker Post-Only + HardSL Taker | `[12, 270]` | **`[0.53, 0.82]`** | `7 / 7` (`dyn 5–75`) | `True` (`risk 6%`) | 2-Stage (`0.74/0.78`) | **OFF** (`0.0 / 0.0`) | `1` |
| [`btc_5m_compounding_ma_merge.json`](../../config/btc_5m_compounding_ma_merge.json) | `favorite_mm` (C7 Legacy) | Maker Post-Only + HardSL Taker | `[12, 270]` | **`[0.53, 0.82]`** | `7 / 14` (`dyn 5–150`) | `True` (`risk 8%`) | 2-Stage (`0.74/0.78`) | Dust `<=0.02` (Mk+Tk) | `1` |
| [`btc_5m_paper.json`](../../config/btc_5m_paper.json) | `favorite_mm` (v4.2 Base) | Maker Post-Only + HardSL Taker | `[8, 240]` | `[0.53, 0.92]` | `25 / 100` | `False` | 2-Stage (`0.68/0.72`) | Maker `<=0.08` (`tau>=30s`) | `0` |

### 1.2 历史实盘 / 纸盘 / 回测实证业绩汇总（逐篇报告核验）

| 策略 / 版本 | 验证类型与样本口径 | 覆盖率 / 交易频率 | 胜率 (WR%) | 净 ROI% / PnL | 均价与 R:R | MaxDD / Sharpe | 手续费与逆向选择 (`Adv%`) | 证据来源 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Pure-5m-L0`** (`A3_pure_taker_tp04`, **现行 LIVE**) | 460 真 1s CLOB 窗（5 时段，`strict` `@(2,3)s`） | `242 / 460` (`52.6%`, ~`151` 笔/天) | **`96.7%`** | **`+3.53%`** (`+$66.4` on 400w; `5/5` 时段正) | 均价 `0.908` / **实测 R:R `1:13.9`** | `$14.71` / `Sh +2.92` (`Boot P>0: 99.6%`) | 每笔付 `0.34–0.53¢` (`~45bp`)；`Adv = 0.0%` | [`btc5m_zero_binance_breakthrough.md`](btc5m_zero_binance_breakthrough.md), [`btc5m_lowcost_timing_report.md`](btc5m_lowcost_timing_report.md#L184) |
| *`50% L0 + 50% L1` 方案* *(未开启)* | 同 460 真窗 `@(2,3)s` | `285 / 460` (`62.0%`, ~`178` 笔/天) | `90.2%` | **`+4.75%`** (`5/5` 时段全延迟正) | 均价 `0.856` / **R:R `1:5.3`** | `$17.94` / `Sh +3.10` (`Boot P>0: 99.9%`) | 每笔付 `0.50–0.85¢`；`Adv = 0.0%` | [`btc5m_lowcost_timing_report.md`](btc5m_lowcost_timing_report.md#L210) |
| **`PreOpen-5m-MR`** (`MR_Price4`, **现行 PAPER**) | 2 年严 OOS (`104,724w` -> `n=9,393`) + 409 真窗 | `9.0%` (`~26` 笔/天；真窗 `50/409`) | OOS `56.45%` / 真窗 `66.0%` | OOS **`+9.08%`** (`+4.70¢/sh`, `12/12` 月正) / 真窗 `+14.25¢/sh` | 均价 `0.505` / R:R `1:1.07` | OOS `MaxDD 12.5 sh`, `AnnSh +9.72`, `MaxLS 12` | 付峰值 Taker 费 **`1.25¢` (`250bp`)**；`Adv = 0.0%` | [`btc5m_preopen_edge_report.md`](btc5m_preopen_edge_report.md#L171) |
| **`v4.2` Pre-16:00 实盘** (`3bc7032`, `morning_live.db`) | **真实实盘** 50 窗 (`11:45–16:00 BJ`) | `41 / 50` (`82.0%`) | `80.5%` (`33W/8L`) | **`+17.82%`** (`+$65.41` / `$367.1` 本金) | `BUILD VWAP 0.660` | 良性单边行情 + `20%` `adv_inflight` | Maker `$0` 费省 `$5.23`；`TP@0.059` 拖累 `-$12.59` | [`btc5m_docs_and_pre1600_autopsy.md`](btc5m_docs_and_pre1600_autopsy.md#L92) |
| **`C7/C8/v5` Post-16:00 实盘** (`morning_live.db`) | **真实实盘** 187 窗 (`16:00–07:45 BJ`) | `89–91 / 187` (`48.7%`；P5 降至 `14.6%`) | `53.8%–55.1%`（P5 `42.9%`） | **`-3.91%`** (**`-$34.91`** / `$893.9` 本金) | `BUILD VWAP 0.672` | 20h `BUILD` 纯方向 Alpha 为 **`-$1.62`**（统计归零） | **`adv_inflight = 64.2%`**（P5 `81.8%`），`202/208` `HARD_SL` 拒单！ | [`btc5m_docs_and_pre1600_autopsy.md`](btc5m_docs_and_pre1600_autopsy.md#L96) |
| **`v5 Clean` 消融回测** (`btc_5m_v5_candidate.json`) | 201 窗 `Nov 29–30` 诚实延迟 (`shift=+2s, 1s, strict`) | `32 / 201` (`15.9%`, 极稀疏) | `65.6%` | `+11.05%` (`+$20.89`；Dyn `$100` `+7.57%`) | `0.53–0.82` 低波样本 (`σ=8.9bp/m`) | `MDD $7.49–$10.70`, `Boot P(loss) 7.4%–14.6%` | 仅单次 17h 低波日；实盘高波 `P4–P5` 仍亏 `-10.90%` | [`btc_5m_v5_step1_ablation.md`](btc_5m_v5_step1_ablation.md#L46-L49) |
| **`v4.2` 统一延迟消融** (`420w` + `74w Dec7`) | 真实同步 `Dec 7 (74w)` × `120ms..5000ms` | 随延迟 `adv` 飙升 | `120ms 75%` → `3s` 崩盘 | `120ms +1.20%` → **`3s -9.27% (-$219.2)`** / **`5s -8.44%`** | `[0.53, 0.92]` | 撤单 `8.0–16.6` 次/窗 | `Adv`: `0% (120ms) → 74.7% (1.5s) → 94.9% (5s)` | [`btc5m_whale_first_principles_blueprint.md`](btc5m_whale_first_principles_blueprint.md#L116) |
| **`TWAP-Endgame-5m`** (`btc_5m_twap_endgame_live.json`) | 433 真 1s 现货同步窗 (`(0,0)s..(5,5)s`) | **`1–3 / 433` (`0.23%–0.69%`)** | **`100.0%`** (`0` 亏) | `+2.44%..+4.17%`（总净利仅 **`+$0.14..+$0.44`**） | 均价 `0.960–0.977` / R:R `1:24..42` | `MaxDD $0.00`（零爆仓，但无吞吐） | 99.2% 达标信号盘口已 `$1.00`；`Adv = 0%` | [`twap_endgame_report.md`](twap_endgame_report.md#L55-L69) |
| **Almach BTC 5m 基准** (`data/almach/`) | **全周期 200 天 `43,286w`** / **近 14 天 `3,888w`** | **`~96.5%` 参与率**（日均 `278` 场、`4,202` 笔） | 窗胜率 `53.83%`（近 14d 单边 `69.2%`） | 全周期 **`+2.34%` (`+$284,575`)**；14d **`+1.55%` (`+$27,125`)** | 笔数中位 `0.67` / 金额中位 `0.80`（Mode B `0.16–0.23`） | 成熟期组合 `Sharpe 17.56`, 峰值资金 `$9,414`, `189.5x/d` | `98.14%` Maker `$0` 费 + `$1,474` 返佣；`1.86%` Taker 净 ROI `+3.66%` | [`almach_market_btc_5m_15m.md`](almach_market_btc_5m_15m.md), [`almach_macro_evolution_cashflow.md`](almach_macro_evolution_cashflow.md) |

---

## 第 2 节：代码级结构对标矩阵（我方 4 大引擎 vs Almach Mode A & Mode B）

### 2.1 数据源与定价锚点对比

| 维度 | `Pure-5m-L0` (`pure_mm.py`) | `PreOpen-5m-MR` (`preopen_mr_5m.py`) | `v5-Chop Favorite-MM` (`state_machine.py` + `pricing.py`) | `TWAP-Endgame-5m` (`twap_endgame.py`) | **Almach Mode A / Mode B（实证）** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **外部现货依赖** | **零依赖**（`REQUIRES_BINANCE_FEED=False`；`set_spot_open`/`on_spot_tick` 为空操作，`pure_mm.py:191-194`） | Binance 1m 收盘序列（`HarMr1hTracker._causal_bars`，要求 `>=245` 根，`preopen_mr_5m.py:225-235`） | Binance 实时 BTC + ETH 逐 Tick（`SpotTwapTracker`, `RollingSubsampledVolEstimator`, `SpotShockMonitor`, `MultiTimeframeMAEngine`, `CrossAssetConfirmMonitor`, `ChopRegimeMonitor`） | Binance 实时 BTC 60s TWAP（强制 `ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK=False`，开盘覆盖 `>=45s`，`twap_endgame.py:386-406`） | **高度依赖实时现货信号**：1s 事件研究证明 Taker 成交前 `[-10s,-2s]` 现货大涨 `+4.01bp`（反应延迟 `~1–2s`），且对 60s Chainlink TWAP 结算对齐率达 `95.0%` |
| **核心定价公式** | 信任 Polymarket L1 盘口中位 `mid_up = 0.25*(u_b+u_a+2-d_b-d_a)`（`pure_mm.py:212`），无公平价模型 | 冻结 4 因子均值回归得分 `compute_mr_price4_from_closes`（`r_0_5m/r_5_15m/r_15_60m/r_60_240m` 除以 `rv60`，`preopen_mr_5m.py:67-106`） | 60s TWAP-BS `twap_binary_fair_prob_up`（`pricing.py:27-158`）+ `max(slow_15m, fast_3m)` 波动率（`pricing.py:428-440`）+ `max_fair_overpay = -0.015..-0.035` 折价硬门槛（`state_machine.py:1406-1436`） | 60s TWAP 方差坍缩 $\tau_{\text{eff}} = \tau^3/(3\cdot 60^2)$ + `1.25×` 保守波动率 + 双向基差缓冲（`6bp` 扣除 + `2bp` 正交方差）+ Merton 跳跃混合概率（`twap_endgame.py:418-508`） | **直接挂盘口买一（`best_bid_peg`）而非 `P_bs - 3¢`**（实证 `med(P_twap_bs - P_fill) = +0.005`）；结合盘中波动率体制动态调节报价重心 |
| **结构性短板** | 无法识别盘口阶段性高估/低估，也无法在 `[0.50, 0.85]` 区分有毒 vs 良性流 | 仅评估 `[-70,-65]s` 一次；盘中 `0..300s` 完全失明 | 折价门槛叠加 MA 惩罚（最高 `-7.5¢`）使报价远低于买一或在 `1–3s` RTT 下频繁触发 `overpriced_vs_fair` 撤单风暴 | 无 Chainlink Data Streams 直连，被迫加 `6bp+2bp` 基差盾，导致 `99.2%` 达标机会盘口已至 `$1.00` | 在极端暴跌日（`12/05`）Mode A 仍有滞后毒单，但次日（`12/06`）能立刻切 Mode B 自愈 |

### 2.2 执行模式与手续费经济学（`θ = 0.05` 精确测算）

Polymarket 2026 年 11 月 21 日改革后，BTC 5m/15m 动态 Taker 手续费严格服从 $\text{Fee}_{\text{taker}} = Q \cdot 0.05 \cdot p(1-p)$（Almach 14 天实付 `$1,857.8926` vs 公式 `$1,857.8966`，误差仅 `0.4` 美分；Maker 严格 `$0.00` 且享每日 `~5.6–8.5 bps` 返佣）。下表由 `scripts/audit_our_btc5m_vs_almach_design.py` 直接调用 `pricing.py` 计算：

| 成交价格 `p` | 单股 Taker 费 (`¢`) | 费率占本金 (`bps`) | Taker 全包成本 | Maker 盈亏平衡 WR% | Taker 盈亏平衡 WR% | Taker 1 亏需几赢回本 | 对应我方 / Almach 区域 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.35` | `1.137¢` | **`325.0 bp`** | `0.3614` | `35.00%` | `36.14%` | `0.57` | Almach Mode B Underdog Maker（**+13.47% ROI**） |
| `0.50` | **`1.250¢`** | **`250.0 bp`** | `0.5125` | `50.00%` | `51.25%` | `1.05` | **`PreOpen-5m-MR`（100% Taker，承受峰值费率！）** |
| `0.65` | `1.137¢` | `175.0 bp` | `0.6614` | `65.00%` | `66.14%` | `1.95` | `v5-Chop` 主战区（Almach `[0.65,0.85]` Maker 净亏！） |
| `0.75` | `0.938¢` | `125.0 bp` | `0.7594` | `75.00%` | `75.94%` | `3.16` | L1 早盘突破带（未开启） / Almach `[0.70,0.80)` 陷阱带 |
| `0.82` | `0.738¢` | `90.0 bp` | `0.8274` | `82.00%` | `82.74%` | `4.79` | **`v5-Chop` 硬上限 `entry_max_price=0.82`** |
| `0.88` | `0.528¢` | `60.0 bp` | `0.8853` | `88.00%` | `88.53%` | `7.72` | **`Pure-5m-L0` 下界** / Almach `[0.80,0.90)` 主印钞区 |
| `0.91` | `0.409¢` | `45.0 bp` | `0.9141` | `91.00%` | `91.41%` | **`10.64`** | **`Pure-5m-L0` 实测均价**（加 `TP<=0.04` 实测需 `13.9` 赢回本） |
| `0.95` | `0.238¢` | `25.0 bp` | `0.9524` | `95.00%` | `95.24%` | `20.00` | `TWAP-Endgame-5m` 下界 / Almach `[0.90,1.00]` 终局收割 |
| `0.98` | `0.098¢` | `10.0 bp` | `0.9810` | `98.00%` | `98.10%` | `51.58` | `TWAP-Endgame-5m` 上界 |
| `0.99` | `0.050¢` | `5.0 bp` | `0.9905` | `99.00%` | `99.05%` | **`104.21`** | **`Pure-5m-L0` 代码漏洞滑点上限 (`pure_mm.py:476`)！** |

**核心执行对比结论**：
- **Almach 的费率套利飞轮**：`98.14%` 笔数（`92.90%` 金额）走零费 Maker（`+$22,580`, `+1.390%` ROI）并享受每日 `MAKER_REBATE`（`~7–8.5 bps`）；同时仅用 `1.86%` 笔数（`7.10%` 金额）在 `OPP_SL_FLATTEN`（`71.2%` 的 Taker 单，`+5.46%` 费后 ROI）和 `SAME_ADD_MOM`（`+7.23%` 费后 ROI）上发动 Taker，整体 Taker 费后净 ROI 高达 **`+3.662%`**（并享 Gold Tier `10.00%` `TAKER_REBATE`）。
- **我方的两极困境**：
  - `Pure-5m-L0`（`entry_mode="taker_fak"`）与 `PreOpen-5m-MR` **100% 放弃零费 Maker 与返佣**，纯粹用 Taker 逃避 `1–3.3s` CLOB RTT 下的 Maker 逆向选择税（实证在 5m 1–5s 延迟下，被动 Maker 有 `~3.0¢` 逆向选择税，因此在 `0.88–0.96` 付 `0.28–0.53¢` Taker 费是当前低速基础设施下的次优妥协，但长期仍让渡了 `45–60 bps` 费率 + `~6 bps` 返佣 + `~100 bps` 买卖价差给 Almach 类做市商）。
  - `v5-Chop` 虽走 Maker，但在瑞士 GCP 实测 `ACCEPTED p50=1,005ms / p90=2,858ms`、`CANCELED p50=968ms / p90=3,313ms` 的网络延迟下，试图用高频现货微观撤单（`Cancel-on-Move` + `overpriced_vs_fair`）对抗 50ms 延迟套利者，结果适得其反（`adv_inflight` 飙至 `64.2%–81.8%`）。

### 2.3 活跃价格带与时间窗切面对比

| 引擎 | 时间覆盖 (`t_rel / 300s`) | 价格带覆盖 | 对 Almach 利润区的捕获与错失 |
| :--- | :---: | :---: | :--- |
| **Almach Mode A** | `t ∈ [5s, 290s]`（`0.02–0.97 T`，中位首单 `34s`） | 全谱 `[0.01, 0.99]`，资金重心 `[0.50, 1.00]`（**`[0.80, 1.00]` 占 `50.6%` 资金、贡献 `+$28,213 = 104.0%` 净利**） | 唯一短板：开盘前 `30s`（`[0, 0.1T)`）亏损 `-$3,097`，`[0.70, 0.80)` 亏损 `-$7,080` |
| **Almach Mode B**（12/06–07 暴跌切换 & 2026-07..09 黄金期） | `t ∈ [5s, 290s]` | 左侧逆势 `<0.50`（`[0.10, 0.50)` 净赚 **`+$7,773`**，`[0.30, 0.40)` ROI **`+13.47%`**）+ 双低配对 `Both-Cheap Arb`（`AvgPC=0.5364`, ROI **`+74.1%`**） | 我方 **4 大引擎全部 0% 覆盖** `[0.10, 0.45]` 逆势配对套利区！ |
| **`Pure-5m-L0` (LIVE)** | 仅 **`[120s, 240s]`**（`0.40–0.80 T`） | 仅 **`[0.88, 0.96]`**（`early_tranche_enabled=false`） | 精准命中 Almach 终局甜点子集（且完美规避了 `[0,30s]` 与 `[0.70,0.80)` 陷阱），但切掉了 `[0.80, 0.88)`（Almach 赚 `+$16,179`, `+4.04%` ROI 的第一大盈利档位！）与 `[0.75, 0.85]` 早盘突破带 |
| **`v5-Chop` (Archived)** | `[12s, 270s]`（`0.04–0.90 T`） | **`[0.53, 0.82]`**（`entry_max_price=0.82`） | **最致命反向选择**：100% 落在 Almach 亏损/微利区（`[0.50,0.70)` 几乎打平，`[0.70,0.80)` 巨亏 `-$7,080`），同时**硬切断 `[0.82, 1.00]`（Almach 104% 利润源）**！且实盘在 `t<60s` 狂亏 `-$43.88`（占 16:00 后总亏 `126%`） |
| **`TWAP-Endgame-5m`** | 仅 **`[240s, 298s]`**（最后 `60s`） | 仅 **`[0.95, 0.98]`** | 理论上对应 Almach `[0.90, 1.00]` 尾段，但 `z>=3.0` + `6+2bp` 基差盾把触发率压到 **`0.23%–0.69%`** |
| **`PreOpen-5m-MR` (PAPER)** | 仅 **`[-70s, -65s]`**（盘前） | 仅 **`[0.45, 0.51]`** | 完全错开 Almach（Almach 盘前 0 笔），属于独立 Alpha 源，但频率仅 `~26` 笔/天 |

### 2.4 库存生命周期、分批加仓、TP-Merge 与止损状态机对比

| 机制维度 | `Pure-5m-L0` (`pure_mm.py`) | `v5-Chop` (`state_machine.py`) | `PreOpen-5m-MR` / `TWAP-Endgame` | **Almach BTC 5m（实证）** |
| :--- | :--- | :--- | :--- | :--- |
| **并发挂单与分批建仓** | `1-clip` 吃单（`dynamic_clip_ratio=1.0`, `no_add_higher=true`），最多 1 个活跃单 | `ActiveOrder` 严格最多 1 个活跃单（`state_machine.py:54,120`）；v5 全部锁死 `1-clip` (`5/5` 或 `7/7`) | 严格单次单笔（`5/5`），无加仓 | 平均 **`5.35` 笔逻辑单/窗**（`p90=10`），`500-sh` 标准块，净库存封顶 `2,000` 份；顺势 `SAME_ADD_MOM` 占 `41.7%` 资金、补仓 `SAME_ADD_DIP` 占 `10.5%` |
| **盘中 `TP_LOCK` 与 `MERGE` 循环** | `tp_lock_enabled=true`, `tp_max_opp_price=0.04`, `tau>=25s`, `post_tp_lockout=true`（仅 1 轮）；`check_merge` 硬编码 `15s` 重试（`pure_mm.py:18,263`） | **`v5` 三份配置全关 `TP_LOCK`**（`tp_max_opp_price=0.0`, `tp_dust_opp_price=0.0`），`max_tp_cycles=1`, `post_tp_min_tau_sec=240s`（300s 窗几乎不可再进） | **彻底关闭**：`check_merge()` 恒返回 `None`（`preopen_mr_5m.py:292`, `twap_endgame.py:365`），纯持有到期 | `29.5%` 窗口触发 `1,254` 次 `MERGE`（支持**单窗多次滚动 MERGE**，如 `1795491300` 前 `109s` 合并两次回笼 `$1,868`），`98%` 发生在到期前，末单后中位 `20s` 链上确认 |
| **止损与反手 (`SL` / `Flips`)** | **`sl_enabled=false`**（无任何止损，硬扛归零！）、`max_flips=0` | 两段式 SL（Soft Maker `0.74–0.76` → Hard Taker `0.78`, `taker_slip_cap=0.02` 致 `97.1%` 拒单），且 **`max_flips=1` 允许止损后反手** | **无止损**（纯持有到期） | 两段式对冲止损：`OPP_SL_FLATTEN` 占 `18.0%` 资金，其中 Maker 赚 `+$6,918 (+2.89%)`、Taker 赚 `+$4,088 (+5.46%)`；但 Almach 在 5m 反手（`1+ flips`）亏 `-$35,246`（证明 `max_flips=0` 才是 5m 铁律！） |
| **链上 `REDEEM` 回笼速度** | `redeem_poll_sec=60s` + **继承默认 `redeem_grace_sec=120s`**（`config.py:149`）= 到期后锁死 **`120–180s`** | `redeem_poll_sec=60s` + `redeem_grace_sec=120s` | 同左（`120–180s` 滞后） | 300s 定时批处理，市场到期后中位 **`31s`**（Gamma `closed_time` 后仅 **`8s`**）即回笼 USDC，并主动抛弃 `<$1.00` 尘埃节约 Relayer 配额 |

### 2.5 组合风控分配器（`portfolio_risk`）与资金周转率深层冲突

我们直接在 `scripts/audit_our_btc5m_vs_almach_design.py` 中导入线上真实代码 [`src/poly_mm/risk_allocator.py`](../../src/poly_mm/risk_allocator.py) 与 [`src/poly_mm/sizing.py`](../../src/poly_mm/sizing.py)，加载线上真实配置 [`config/research/live_service_btc_hybrid_1h_har.json`](../../config/research/live_service_btc_hybrid_1h_har.json)（`cash_reserve_pct=0.30`、`allocated_budget_pct=0.08`、`min_order_floor_usdc=5.25`、`rolling_window_trades=10`、`major_loss_rolling_roi=-0.10`、`major_loss_rolling_usdc=6.0`、`max_consecutive_losses=4`、`upgrades_only_at_daily_maintenance=true`、`recovery_min_paper_trades=10`、`recovery_min_paper_roi=0.03`）执行实测压力测试，暴露出 **4 重致命结构摩擦**：

#### 表 2-A：动态仓位与资金饿死压力测试（实测调用 `compute_dynamic_sizing`）

| 钱包总权益 | `Pure-5m-L0` `8%` 虚拟池 | 空仓下单股数 (`clip`) | 单笔占池比例（@ `$0.91`） | 存在 1 笔 `$4.55` 待赎回持仓时可用现金 | `compute_dynamic_sizing` 实测结果 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`$79`** *(历史实盘规模)* | `$6.32` | `5 sh`（触底 `min_clip`） | **`72.0%`** | `$1.77` | **`pause_build=True (insufficient_affordable_cash)` — 下一场直接饿死！** |
| **`$100`** | `$8.00` | `5 sh`（触底 `min_clip`） | **`56.9%`** | `$3.45` | **`pause_build=True (insufficient_affordable_cash)` — 下一场直接饿死！** |
| `$200` | `$16.00` | `6 sh` | `34.1%` | `$11.45` | `pause_build=False (kelly_ok)`（可承载并发） |
| `$500` | `$40.00` | `15 sh` | `34.1%` | `$35.45` | `pause_build=False (kelly_ok)`（触及 `max_clip_shares=15` 硬顶） |

- **资本周转断层**：在 `$79–$100` 钱包规模下，由于 `cash_reserve_pct=0.30` 锁死 30% 现金、且 BTC 5m 仅分得 `8%` 预算池，单笔 5 股最小单（`$4.55`）就吃掉整个池子的 `57%–72%`。一旦当前 5m 窗口 `TP_LOCK` 未成交（2–5s RTT 下占 `30%–45%` 窗口）必须持有到期 `REDEEM`，叠加 [`config.py:149`](../../src/poly_mm/config.py#L149) 默认的 `redeem_grace_sec=120s` + `redeem_poll_sec=60s`，该笔 `$4.55` 会滞留在 [`strategy.py:994-1001`](../../src/poly_mm/strategy.py#L994-L1001) 的 `locked_collateral_usdc()` 中长达 **2–3 分钟**，导致紧接着的下一个 5m 窗口在 `t_rel = 120s` 准备入场时因资金不足直接跳过！

#### 表 2-B：`portfolio_risk` 误杀、纸盘死锁与胜率歧视实测（实测调用 `evaluate_portfolio_risk`）

| 压力测试场景（真实线上 `PortfolioRiskConfig`） | 实测 `evaluate_portfolio_risk` 输出 | 精确概率与后果分析 |
| :--- | :--- | :--- |
| **`Pure-5m-L0` 正常 5 笔遇 1 亏**（`4W/1L`, `-$3.17`, `roi=-13.9%`） | **`SMALL_LOSS`**（`net_small_loss`, `alloc=6%`, `force_min_bet=True`） | `0.91` 进场 1 亏抵 `10.6–13.9` 赢；哪怕正常 `96.5%` 胜率，每 `~29` 笔必遇 1 亏，瞬间被打入最小池并因 `upgrades_only_at_daily_maintenance=true` 全天锁死无法恢复！ |
| **`Pure-5m-L0` 10 笔滚动窗遇 2 亏**（`8W/2L`, `-$6.34`, `rolling_roi=-13.9%`） | **`DEMOTED_PAPER`**（`rolling_deterioration`, **`alloc=0%`** 热降级纸盘！） | 即使真实胜率恒为 **`96.5%`**，任意 10 笔独立窗口出现 `>=2` 亏的概率高达 **`4.57%`**！按日均 `~150` 笔计，**平均不到 1.5 天就会发生一次误杀热降级**！ |
| **`Pure-5m-L0` 降级后纸盘恢复期 `9W/1L`**（10 笔纸盘） | `paper_roi = -3.11% < +3.0%` → **仍锁定 `DEMOTED_PAPER`** | 逃出纸盘要求 10 笔纸盘 `roi >= +3.0%`；对 `Pure-5m-L0` 而言 **1 亏即前功尽弃**，必须打出 **10 战全胜（概率 `70.03%`）** 且等到次日 `06:00 UTC+8` 才能恢复实盘！ |
| **`PreOpen-5m-MR` (`56.45%` WR) 遇 `max_consecutive_losses=4`** | 触碰 `loss_streak(4L >= 4L)` → **`DEMOTED_PAPER`** | 精确马尔可夫链计算：该策略（OOS `AnnSharpe +9.72`, `12/12` 月盈利！）遭遇 4 连亏的概率：**1 天 (27 笔) = `42.39%`**、**3 天 (81 笔) = `82.87%`**、**7 天 (189 笔) = `98.49%`**！上线 1 周内几乎 100% 被风控器误杀！ |
| **胜率锚点歧视（[`risk_allocator.py:394`](../../src/poly_mm/risk_allocator.py#L394)）** | `Pure-5m-L0` (`95%` WR, `+3.5%` ROI): **`perf_score = 0.9938`**<br>`PreOpen-MR` (`60%` WR, `+9.5%` ROI): **`perf_score = 0.9266`** | 公式 `raw_edge = roi*2.5 + (win_rate - 0.80)*1.0 - dd*1.5` 硬编码 `80%` 胜率基准！即便低价策略 ROI 高出 **2.7 倍**、回撤更小，仍因 `(0.60 - 0.80) = -0.20` 受到惩罚，系统性排斥 Almach Mode B 与 `PreOpen-5m-MR`！ |

---

## 第 3 节：我方代码库 Top 8 工程缺陷、配置 Bug 与过度过滤陷阱

下表列出全部经源码与配置逐行验证的具体问题（按严重度排序）：

| 优先级 | 缺陷 / 陷阱 | 精确代码与配置定位 | 量化伤害与失效机理 |
| :---: | :--- | :--- | :--- |
| **P0-1** | **`Pure-5m-L0` 吃单滑点上限失控至 `$0.99`（突破 `entry_max_price=0.96`）** | [`src/poly_mm/pure_mm.py:476`](../../src/poly_mm/pure_mm.py#L476) + [`btc_5m_pure_taker_canary.json:55,69`](../../config/research/btc_5m_pure_taker_canary.json#L55-L69) | 代码写为 `px = min(0.99, ceil(sb.ask + 0.04))`，未像 [`twap_endgame.py:753`](../../src/poly_mm/twap_endgame.py#L753) 与 [`preopen_mr_5m.py:376`](../../src/poly_mm/preopen_mr_5m.py#L376) 那样钳位到 `band_max`。当 L1 卖一为 `0.95–0.96` 且 L2 深度不足 5 股时，IOC/FAK 单会一路扫到 **`0.99`（1:104 致命赔率）**！ |
| **P0-2** | **实盘槽位命名 `POLY-PURE-BTC5M-L1` 却把 `early_tranche_enabled` 设成 `false`** | [`live_service_btc_hybrid_1h_har.json:79-85`](../../config/research/live_service_btc_hybrid_1h_har.json#L79-L85) + [`btc_5m_pure_taker_canary.json:41`](../../config/research/btc_5m_pure_taker_canary.json#L41) | [`btc5m_lowcost_timing_report.md`](btc5m_lowcost_timing_report.md#L210) 实证开启 L1 组合可将 R:R 从 **`1:13.9` 优化 2.6 倍至 `1:5.3`**、ROI `+3.53% -> +4.75%`、Bootstrap `P(>0)` 升至 `99.9%`。当前实盘误关该开关，继续承受极端负偏度尾险。 |
| **P0-3** | **`portfolio_risk` 滚窗/连亏/WR 锚点与 5m 赔率结构严重错配** | [`src/poly_mm/risk_allocator.py:331,346,394`](../../src/poly_mm/risk_allocator.py#L331-L394) + [`live_service_btc_hybrid_1h_har.json:18-44`](../../config/research/live_service_btc_hybrid_1h_har.json#L18-L44) | `Pure-5m-L0` 仅 2 亏/10 笔即误杀热降级（自然概率 `4.57%`，~1.5 天一次）且需 10/10 全胜才可解封；`PreOpen-5m-MR` 7 天内有 `98.49%` 概率撞上 `4` 连亏误杀；`8%` 小池 + `120s` 赎回宽限在 `$79–$100` 钱包下直接造成资金饿死。 |
| **P0-4** | **`v5-Chop` 的 `entry_max_price=0.82` 切掉 Almach 104% 盈利区 + 12 层微观撤单在 `1–3.3s` RTT 下自毁** | [`btc_5m_v5_live_canary.json:14,36-48,114-175`](../../config/research/btc_5m_v5_live_canary.json) + [`src/poly_mm/state_machine.py:560-619,1129-1436`](../../src/poly_mm/state_machine.py#L560-L619) | `state_machine.py`（1,725 LOC，31 种 block 原因，`StrategyParams` 达 **227 个参数**！）在 `p50=1.0s / p90=3.3s` 真实 RTT 下把 `adverse_inflight` 推高至 `64.2%–81.8%`；同时把 `entry_max_price` 压到 `0.82` 放弃唯一全时段盈利区 `[0.80, 0.92]`（实盘 `14W/1L`），并把 `tp_max_opp_price` 清零、`max_flips` 设为 `1`、`taker_slip_cap` 压到 `0.02`（致 `202/208 = 97.1%` `HARD_SL` 拒单）。 |
| **P1-5** | **`PreOpen-5m-MR` 单次拒单永久锁死窗口（`_entry_attempted` 永不重置）** | [`src/poly_mm/preopen_mr_5m.py:333,373,425-437`](../../src/poly_mm/preopen_mr_5m.py#L333-L437) | 在返回 `PlaceTakerBuy` 之前即将 `self._entry_attempted = True`，而 `on_order_canceled`/`on_order_rejected` 完全不重置该标志。配合 `taker_slip_cap = 0.0`，只要盘前 `[-70,-65]s` 瞬时拒单/未匹配，整个窗口即永久丢单。 |
| **P1-6** | **部分成交 FAK 无法挂 `TP_LOCK` 保护单（`min_order_shares=5.0` 拦截）** | [`src/poly_mm/strategy.py:2570-2575`](../../src/poly_mm/strategy.py#L2570-L2575) + [`btc_5m_pure_taker_canary.json:10`](../../config/research/btc_5m_pure_taker_canary.json#L10) | 当 `PlaceTakerBuy` 在薄盘口部分成交 `1.0–4.99` 股时，状态机发出 `PlaceMakerBid(TP_LOCK, size=qty)` 会被 `strategy.py:2572` 的 `action.size < min_order_shares (5.0)` 静默拦截（`below_min_order_size`），使部分成交仓位失去止盈锁仓与资金回笼保护。 |
| **P1-7** | **`v5_compound_v2` 保留了已被自己消融实验证伪的负优化参数** | [`btc_5m_v5_compound_v2.json:26-27`](../../config/research/btc_5m_v5_compound_v2.json#L26-L27) vs [`btc_5m_v5_step1_ablation.md:50,78`](btc_5m_v5_step1_ablation.md#L50) | `btc_5m_v5_step1_ablation.md` 明确证明 `keep_cheap_resting_bid=true + min_order_rest_sec=2.0` 导致 STRICT 利润暴跌 `-$8.99`（`P(loss)` 从 `7.4%` 飙至 `22.6%`），但 `btc_5m_v5_compound_v2.json` 仍将其设为开启状态。 |
| **P2-8** | **`pure_mm.py` 细节不一致：硬编码 `15s` Merge 重试 & `bid` vs `mid` 方向判定分离** | [`src/poly_mm/pure_mm.py:18,226,421`](../../src/poly_mm/pure_mm.py#L18) | `_MERGE_POLL_NS = 15s` 忽略了配置中的 `merge_poll_sec = 3.0s`；`_update_mid`（L226）用 `up.bid >= dn.bid` 追踪 `_hold_side`，而开仓方向（L421）用 `mid_up >= 0.50`，在非对称价差下可导致持仓计数短时重置。 |

---

## 第 4 节：缩小与 Almach 差距的可量化演进建议（只读审计结论）

基于上述代码、配置与实证对标，未来改造我方 BTC 5m 体系应严格遵循**基础设施匹配度**分级推进，绝不盲目照搬 Almach 的高频 Maker 参数到 1–3s RTT 环境：

1. **立即可落地（当前 `1–3s` RTT 基础设施，修复 P0 失血点）**：
   - **修复 `pure_mm.py:476` 滑点上限**：将 `PlaceTakerBuy` 限价严格钳位在 `min(band_max + 0.01, 0.97)`（或直接 `band_max`），彻底消除 `0.99` 扫单黑洞。
   - **激活 `L0 + L1` 双段配置（开启 `early_tranche_enabled: true`）**：使 `POLY-PURE-BTC5M-L1` 名副其实，在保持 100% Zero-Binance 零延迟衰减的前提下，将实测 R:R 从 `1:13.9` 改善至 `1:5.3`，ROI 从 `+3.53%` 提至 `+4.75%`。
   - **重构 `risk_allocator.py` 以兼容赔率多样性**：(a) 移除 `risk_allocator.py:394` 的 `0.80` 硬编码胜率锚点，改为 **EV / Sharpe / 赔率归一化期望值**评分；(b) 按策略期望赔率动态设定 `rolling_window_trades` 与 `max_consecutive_losses`（对 `Pure-5m-L0` 用 `>=25–30` 笔滚动窗，对 `PreOpen-5m-MR` 将连亏阈值放宽至 `>=10–12` 或改用资金回撤阈值）；(c) 将 `redeem_grace_sec` 从 `120s` 降至 `30–45s`（对标 Almach 的 `31s`），并在小钱包（`<$200`）下确保 BTC 5m 预算池至少覆盖 `2×` 最小下单额（`>=$10.50`）以根除 `insufficient_affordable_cash` 饿死。
   - **修复 `preopen_mr_5m.py:373`**：仅在订单成交或确认为非瞬态跳过时锁死窗口，允许 `[-70, -65]s` 内对瞬态拒单重试一次。
2. **中期架构升级（若迁移至 AWS `eu-west-1` `<50ms` RTT 并接入低延迟现货流）**：
   - **以“极简 2-Mode 状态机”替代 227 参数的 `v5-Chop`**：彻底淘汰 `ma_regime` / `chop_regime` / `cross_asset` 叠床架屋的微观过滤链，在低延迟环境下按 Almach 实证拆分为 **Mode A（`[0.80, 0.96]` 零费 Maker 收割 + `[-2s, 0s] < -2bp` 现货毒性撤单盾 + `max_flips=0` + `OPP_SL_FLATTEN` 高确认 Taker 止损）** 与 **Mode B（高波/暴跌体制下切入 `[0.15, 0.45]` 低价 Maker 双边 Pair-Arb + 盘中 20s 滚动 `MERGE`）**。
   - **明确封杀 `0.65–0.85` 区的裸露被动 Maker 买单**（Almach 自身也在该区间 Maker 亏损），该区间若介入只允许走早盘干净突破 Taker（如 `L1` 或 `M2_FAK`）。
3. **长期可选增强**：
   - 若未来接入 **Chainlink Data Streams** 实时流，可将 `TWAP-Endgame-5m` 的 `basis_buffer_bps` 从 `6.0` 压缩至 `1.5–2.0 bps`，从而将其触发率放大 `5x–10x` 并真正盘活终局无风险收割引擎。
