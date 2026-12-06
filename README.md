<div align="center">

# `poly-mm`

**基于第一性原理的 Polymarket 纯买单（Buy-Only）强势侧做市引擎**

基于 **NautilusTrader 2.0** · **Python 3.15** · **`uv`** · **零 I/O 确定性状态机** · **原生 `SandboxExecutionClient`**

[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)](.python-version)
[![NautilusTrader 2.0](https://img.shields.io/badge/NautilusTrader-2.0.0rc10-0F172A)](pyproject.toml)
[![包管理: uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)](pyproject.toml)
[![执行模式: 100% Buy-Only](https://img.shields.io/badge/execution-100%25%20Buy--Only%20(0%20SELL)-16A34A)](#核心策略架构v42)
[![测试通过](https://img.shields.io/badge/tests-68%20passed-22C55E)](#验证与测试)

[系统架构](#系统架构总览) · [核心策略 (`v4.2`)](#核心策略架构v42) · [实盘与回测验证](#实盘模拟与-1825h-回测验证) · [配置矩阵](#策略配置矩阵) · [快速开始与 CLI](#快速开始与-cli) · [研究文档库](#第一性原理研究文档库)

</div>

---

## 为什么做 `poly-mm`？

`poly-mm` 是一套面向生产环境的 Polymarket 加密涨跌二元期权（Up/Down）事件驱动做市系统。全部架构与参数均源自对 Polymarket 头部盈利集群（`mo-money` / `almach` / `bosona`，合计真实盈利 `$1.61M+`）的**第一性原理链上微结构研究**——覆盖 `50,000+` 笔实盘成交、`1,400+` 笔 Polygon CTF Exchange v2 链上回执解码与 `470,000+` 条多交易所 1 秒级行情。

- **100% 纯买单（Buy-Only）+ 无 Gas 资金回笼**：绝不提交任何 `SELL` 卖单（由单元测试与运行时不变量双重强约束）。止盈与止损均通过买入对手侧 Token 锁仓，再经异步无 Gas Relayer 批量 `MERGE` / `REDEEM` 将配对头寸直接回笼为 `$1.00` 抵押品。
- **保留结构性 Alpha，剔除鲸鱼自身的结构性失血**：完整保留链上验证的核心盈利引擎（`MID_FAV` Maker Mint-Match 赚取 `+9.34¢` 价差对抗对手 `+99.4 bps` Taker 手续费 + `HEAVY_FAV` 尾盘锁盈 `+7.46¢`），同时剔除了鲸鱼自身在 18 小时内高达 `-$14,746` 的四类结构性失血（恒定波动率 Vega 倒挂、中价位负 EV 锁仓、5m 末分钟 TWAP 钉扎区追单、高 Delta 极端被收割）。
- **深度收拢至 NautilusTrader 2.0 原生框架**：模拟盘直接运行在原生 Rust `SandboxExecutionClient`（`pUSD`/`USDC` 双币余额 + `ProbabilityPriceFeeModel` + `StaticLatencyModel`）之上，**100% 复用实盘策略下单路径**；窗口清理、官方结算结果消费与在途撤单追踪全部托管给框架原生 `clock.set_timer`、`on_instrument_close` 与 `on_order_pending_cancel`。
- **7×24 生产级内存与时钟卫生**：全系统统一单调时钟（`_now_ns`）彻底根除跨交易所时钟漂移导致的撤单风暴；关闭全局 `subscribe_new_markets` 避免 Rust 缓存膨胀，配合 `CacheConfig(64)` 与到期自动退订，实盘长期稳定维持 `~67–145 MB` 物理内存占用。

---

## 系统架构总览

```mermaid
flowchart LR
    subgraph Feeds["实盘 / 历史数据源"]
        BN["Binance 现货 WS<br/>(BTCUSDT bookTicker JSON)"]
        PM["Polymarket CLOB WS<br/>(滚动 Up/Down BinaryOption)"]
    end

    subgraph Core["NautilusTrader 2.0 Rust 核心 (LiveNode / BacktestEngine)"]
        NT["CacheConfig(64) + 单调时钟 (_now_ns)<br/>原生 5s Housekeeping Timer + InstrumentClose"]
    end

    subgraph Strat["策略层（热路径零 I/O）"]
        TWAP["SpotTwapTracker<br/>(60s 滚动开盘/收盘锚点)"]
        VOL["RollingSubsampledVol<br/>(15s / 900s × 0.80 IV)"]
        SHK["SpotShockMonitor<br/>(0.5s / 1.5s / 3s + 1s 突发)"]
        SM["WindowStateMachine<br/>(100% Buy-Only 确定性状态机)"]
    end

    subgraph Exec["执行与资金回笼层"]
        LIVE["Polymarket 实盘执行客户端<br/>(Post-Only GTC / IOC + Heartbeat)"]
        SANDBOX["原生 Rust SandboxExecutionClient<br/>(pUSD/USDC + 2026 Θ 费率 + 延迟模型)"]
        MRG["BatchMergeRedeemWorker<br/>(异步无 Gas Relayer 批量 Merge/Redeem)"]
    end

    BN --> NT
    PM --> NT
    NT --> TWAP & VOL & SHK
    TWAP & VOL & SHK --> SM
    SM -->|"实盘模式"| LIVE
    SM -.->|"模拟盘模式（零私钥，复用 100% 实盘下单路径）"| SANDBOX
    SM -->|"RequestMerge"| MRG
    MRG -->|"on_merge_confirmed"| SM
```

- **严格职责分离**：[`WindowStateMachine`](src/poly_mm/state_machine.py) 为纯计算、确定性、零 I/O 状态机；[`BuyOnlyFavoriteMMStrategy`](src/poly_mm/strategy.py) 对接 NautilusTrader 2.0 全量原生回调（`on_quote`、`on_time_event`、`on_instrument_close`、`on_order_pending_cancel`）；[`PaperBuyOnlyMMStrategy`](src/poly_mm/paper.py) 零自定义撮合代码，直接运行在原生 Rust `SandboxExecutionClient` 上仅负责 5s markout、模拟 Merge 与遥测落盘；[`BatchMergeRedeemWorker`](src/poly_mm/merge_worker.py) 将全部链上/Relayer I/O 彻底隔离出报价热路径。

---

## 核心策略架构（`v4.2`）

| 支柱模块 | 实现机制 | 第一性原理依据 |
| :--- | :--- | :--- |
| **1. 60s TWAP-BS 理论定价与自适应波动率** | 开盘价锚定策略级滚动 **60s Binance 现货 TWAP**（$\tau \ge 60\text{s}$ 时有效剩余时间 $\tau_{\text{eff}} = \tau - 40\text{s}$，末 60s 混合已锁定 TWAP 与 $\tau^3/10800$ 剩余方差），配合 **15s 降采样 15m 滚动波动率 × `0.80` IV 缩放**。 | 将定价 MAE 降低 **3.34×**（`0.1266 → 0.0379`），自动抵消 `+13–15 bp` USDT/USD 价差基差，彻底避免鲸鱼在低波时段恒定波动率 Vega 倒挂造成的 `-$4,663` 亏损。 |
| **2. 严格理论价折价挂单（Fair-Value Peg）** | 单档 Post-Only 最优买一紧贴挂单（带 `lazy_requote` 队列保护），强约束 `best_bid_peg <= P_twap_bs + max_fair_overpay`（5m 为 **`-0.02`**，15m/1h 为 **`-0.01`**），超价即撤单跳过（`overpriced_vs_fair`）。 | 直接对齐 `mo-money` 实盘严格为正的 `+1.7¢ / +3.2¢` 折价纪律，杜绝开局溢价买单。 |
| **3. 多尺度 CoM 防毒与报价突发拦截** | `on_spot_tick` 极速路径实时监控 **500ms / 1500ms 跳变**、**3000ms 持续逆向漂移**、**Binance 1s 报价突发倍率（`>= 1.8×`）** 与 **理论价击穿（含 `2¢` 滞回）**，命中即毫秒级撤单进入冷却。 | 实证表明低频安静盘口（`<0.7×`）是唯一正期望 Maker 区间（`+1.52%` ROI vs 突发区 `-5.39%`）；`3s drift + burst` 在 18h 消融中贡献 `+$222`（5m）/ `+$532`（15m）。 |
| **4. 钉扎区截止、Delta 上限与早期仓位爬坡** | **5m `entry_cutoff_sec = 60s`** 封死末分钟钉扎区；**15m/1h 解析二元 Delta 上限**（`1.00 / 0.50 ¢/bp`）；**开窗早期仓位爬坡**（5m `60s` / 15m `180s`，仅高确信 `p_fair >= 0.72` 放行）+ **30s/300s 回调加仓节流**。 | 100% 剔除鲸鱼 `tau < 60s` 末分钟 `-$3,628` 失血，精准复现 `mo-money` 回调期 `-35% ~ -83%` 的克制加仓行为。 |
| **5. 尾部锁盈、两阶段防过冲止损与 5m 零反手** | `TP_LOCK` 严格限定极值尾部（5m `<= 0.08` / 15m `<= 0.06` 且带 `tp_min_tau_sec` 时间底线）；**Stage 1 Soft SL** 逐笔限价减仓；**Stage 2 Hard SL** 触发时自动预扣同侧在途 `SOFT_SL`/`TP_LOCK` 份额防撤单延迟过冲，并按 2026 动态费率 $\text{Fee} = \text{Shares}\cdot\Theta\cdot p(1-p)$ 滑点封顶 IOC 扫平；**5m 强制 `max_flips = 0`** 止损后不再反手追杀。 | 100% 拒绝鲸鱼 `0.10–0.50` 中价位负 EV 锁仓（`-$3,600`），根除撤单延迟导致的 `flips=3` 过冲 Bug，并将 5m 最大回撤再压降 **35%**。 |
| **6. 7×24 原生框架托管与内存卫生** | 关闭全局 `subscribe_new_markets` / `auto_load_missing_instruments`，仅订阅目标 BTC 滚动周期；统一 `_now_ns` 单调时钟；原生 5s `window_housekeeping` 定时器自动撤单、结算、退订行情与 `InstrumentClose`；无 fork `proc_pid_rusage` 同时监控 `rss_mb` 与 `phys_footprint_mb`。 | 跨所时钟漂移误撤单降至 `0`，物理内存由 `2.05 GB / 660 MB` 降至 **`~67–145 MB`** 长期平稳运行。 |

---

## 实盘模拟与 18.25h 回测验证

### 1. 5 小时实盘行情模拟盘验证（`v4.1` 同期正面对决 `mo-money`）

在 `2026-12-05 18:28–23:36 UTC` 连续 5 小时真实 Binance + Polymarket 行情（低波动 `12–14 bp/m` 区间）中，我们的自适应波动率引擎在 **5m 与 15m 两个周期双双正盈利并大幅跑赢 `mo-money` 同期实盘**（现场样本外印证了鲸鱼恒定波动率 Vega 倒挂缺陷）：

| 周期 | `poly-mm` 5h 实盘模拟表现 | `mo-money` 同期链上真实表现 | 超额收益（Alpha） |
| :--- | :---: | :---: | :---: |
| **BTC 5m** | **`+$93.47`（`+2.04%` ROI，42W/18L `70.0%` WR，`92.9%` Maker，`+0.71 bps` 5s markout，0 SELL）** | `-$947.39`（`-5.04%` ROI，`52.5%` WR） | **`+708 bps`** |
| **BTC 15m** | **`+$75.48`（`+0.72%` ROI，13W/7L `65.0%` WR，`96.7%` Maker，0 SELL）** | `-$75.05`（`-1.77%` ROI，`33.3%` WR） | **`+249 bps`** |

### 2. 18.25 小时真实历史数据因果回放与严格 IS（12h）→ OOS（6.25h）验证

通过 [`scripts/whale_fit_backtest.py`](scripts/whale_fit_backtest.py) 驱动**未修改的生产 `WindowStateMachine`** 回放 18.25 小时真实 Binance 1s K 线（`68,701` 根含 `trade_count`）、Gamma 官方结算结果与三巨头全量成交（`219` 个 BTC 5m 窗口 / `73` 个 BTC 15m 窗口，严格因果无未来函数、`120ms` 撤单延迟、`0` 卖单）。完整审计报告见 [`docs/research/whale_fit_backtest_report.md`](docs/research/whale_fit_backtest_report.md)。

> **说明**：因果回放器在两次鲸鱼成交之间**不模拟任何温和散户 Mint-Match 成交**（实盘中散户 Mint-Match 占 Maker 成交量 `73%` 且带来 `+9.34¢` 边际优势），因此下表结果属于**严格逆向选择下界**。

| 版本 | BTC 5m 全量 18.25h PnL (`ROI` / `Max DD`) | BTC 5m 严格 OOS (`6.25h`) | BTC 15m 全量 18.25h PnL (`ROI` / `Max DD`) | BTC 15m 严格 OOS (`6.25h`) |
| :--- | :---: | :---: | :---: | :---: |
| **`v2`** *（第一性原理升级前）* | `-$601.09` (`-2.95%` / `$687`) | — | `-$2,114.95` (`-4.35%` / `$2,320`) | — |
| **`v3`** *（TP=0.06 + 分批 Soft SL）* | `-$495.18` (`-2.14%` / `$572`) | — | `-$2,513.03` (`-5.00%` / `$3,028`) | — |
| **`v4`** *（五项第一性原理升级）* | `-$368.23` (`-2.73%` / `$415`) | `-$245.21` (`-4.47%`) | `-$1,306.54` (`-4.52%` / `$1,697`) | `-$1,316.81` (`-11.82%`) |
| **`v4.1`** *（IS→OOS 验证配置）* | `+$236.26` (`+2.13%` / `$245`) | `-$40.72` (`-1.01%`) | `-$494.44` (`-1.68%` / `$1,530`) | `-$841.17` (**`+$476` OOS 改善**) |
| **`v4.2`** *（防过冲修复 + 5m `max_flips=0`）* | **`+$267.89`** (**`+2.88%`** / **`$133`**, **DD -35%**) | **`+$51.30`** (**OOS 翻正！**) | **`-$487.73`** (`-1.66%` / `$1,485`) | `-$957.33` |
| **`mo-money`** *（同仓位归一化实盘）* | `+$69.21` (`+0.78%` / `$127`) | `+$36.08` (`+1.12%`) | `+$1,042.44` (`+8.54%` / `$309`) | `+$396.13` (`+10.03%`) |

### 3. 鲸鱼失血过滤率与方向拟合度
- 在 `mo-money` 盈利的 BTC 5m 窗口上方向一致率达 **`83.6%`**；BUILD 中位理论价折价从 `-0.12¢`（`v2`）提升至严格为正的 **`+1.05¢`–`+2.0¢`**。
- **`100.0%` 拒绝** `<0.50` 恒定波动率逆势买单（规避 `-$4,663` 失血）、**`100.0%` 拒绝** `0.10–0.50` 中价位锁仓（规避 `-$3,600`）、**`100.0%` 拒绝** 5m `tau < 60s` 末分钟追单（规避 `-$3,628`）、**`58.9%` 拒绝** 15m `Delta Q5` 极端风险区（减少 `+$604` 损失）。

---

## 策略配置矩阵

所有配置文件均由 Pydantic v2 `StrategyParams(extra="forbid")` 严格校验：

| 配置文件 | 周期 | 单笔 / 最大净仓 | $\Theta$ 费率 | 理论折价 (`max_fair_overpay`) | 早期爬坡 / 截止 | Delta 上限 | `max_flips` | Soft SL (`opp / loss`) | Hard SL (`opp / loss`) | `TP_LOCK` (`max / min_tau`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`btc_5m_paper.json`](config/btc_5m_paper.json) | `5m` | `25 / 100 sh` | `0.05` | `-0.02` | `60s / 60s` | `关闭` | **`0`** | `0.68 / 0.28` | `0.72 / 0.36` | `0.08 / 30s` |
| [`btc_5m_small.json`](config/btc_5m_small.json) | `5m` | `25 / 100 sh` | `0.05` | `-0.02` | `60s / 60s` | `关闭` | **`0`** | `0.68 / 0.28` | `0.72 / 0.36` | `0.08 / 30s` |
| [`btc_5m_full.json`](config/btc_5m_full.json) | `5m` | `500 / 2000 sh` | `0.05` | `-0.02` | `60s / 60s` | `关闭` | **`0`** | `0.68 / 0.28` | `0.72 / 0.36` | `0.08 / 30s` |
| [`btc_15m.json`](config/btc_15m.json) | `15m` | `100 / 500 sh` | `0.05` | `-0.01` | `180s / 90s` | `1.00 ¢/bp` | `1` | `0.74 / 0.36` | `0.78 / 0.46` | `0.06 / 90s` |
| [`btc_1h.json`](config/btc_1h.json) | `1h` | `100 / 800 sh` | `0.01` | `-0.01` | `300s / 240s` | `0.50 ¢/bp` | `1` | `0.70 / 0.32` | `0.74 / 0.42` | `0.06 / 180s` |

---

## 快速开始与 CLI

### 环境安装

需要 **Python 3.15** 与 [`uv`](https://docs.astral.sh/uv/)：

```bash
uv sync --dev
```

如需运行**实盘 CLOB 下单**，复制 `.env.example` 为 `.env` 并填写凭证（`POLYMARKET_PRIVATE_KEY`、`POLYMARKET_API_KEY`、`POLYMARKET_API_SECRET`、`POLYMARKET_PASSPHRASE`、`POLYMARKET_RELAYER_API_KEY`、`POLYMARKET_RELAYER_API_KEY_ADDRESS`、`DEPLOY_REGION=eu-west-1`）。**模拟盘（`poly-mm paper`）无需任何私钥。**

### CLI 常用命令（`poly-mm`）

```bash
# 1. 检查运行环境版本，并校验全部 5 份 config/*.json 配置与原生客户端构建
uv run poly-mm version
uv run poly-mm doctor

# 2. 启动实时行情模拟盘（真实 Binance + Polymarket WS + 原生 Rust SandboxExecutionClient，零私钥）
uv run poly-mm paper \
  --config config/btc_5m_paper.json \
  --base-latency-ms 120 \
  --cancel-latency-ms 120 \
  --data-dir data/paper_5m \
  --heartbeat-sec 30 \
  --periods 6
# 可选：若本地处于受限区域，可追加 --proxy http://127.0.0.1:10819

# 3. 运行 NautilusTrader 2.0 BacktestEngine（单配置回测或 4 场景延迟/风控消融）
uv run poly-mm backtest --config config/btc_5m_small.json --windows 24 --cancel-latency-ms 50
uv run poly-mm backtest --config config/btc_5m_small.json --ablation --windows 16

# 4. 运行 18.25h 真实历史数据因果回放与 IS/OOS 鲸鱼拟合回测
uv run python scripts/whale_fit_backtest.py

# 5. 测试无 Gas 批量 Merge Worker（默认 dry-run）
uv run poly-mm test-merge --condition-id 0xabc --shares 10 --dry-run

# 6. 离线校验实盘接线或启动实盘交易
uv run poly-mm live --config config/btc_5m_small.json --dry-run
uv run poly-mm live --config config/btc_5m_small.json --backend auto
```

### 验证与测试

```bash
uv run ruff check src/ tests/ scripts/whale_fit_backtest.py
uv run pytest -v
```

---

## 第一性原理研究文档库

全部策略参数与架构决策均可在 [`docs/`](docs/) 下的可复现链上研究报告中溯源：

| 文档路径 | 核心内容 |
| :--- | :--- |
| [`docs/research/fp_00_master_synthesis.md`](docs/research/fp_00_master_synthesis.md) | **第一性原理总报告** — 汇总全部链上发现及 `poly-mm` 如何系统性超越三巨头集群 |
| [`docs/research/fp_01_topology_and_coupling.md`](docs/research/fp_01_topology_and_coupling.md) | **多钱包拓扑与资金结构** — 单引擎异步扇出证明（`82.4%` FIFO 相邻率）、`~$160K` 真实周转本金、27 格币种/周期收益矩阵与回调加仓节流 |
| [`docs/research/fp_02_microstructure_and_feeds.md`](docs/research/fp_02_microstructure_and_feeds.md) | **对手方微结构与行情因果** — 440 笔 Exchange v2 回执解码（`73%` Mint-Match、`+99.4 bps` 对手费率）、`[-15s..+30s]` 事件曲线、6 源 Lead-Lag 与镜像窗取证 |
| [`docs/research/fp_03_objective_and_greeks.md`](docs/research/fp_03_objective_and_greeks.md) | **目标函数、希腊字母与仓位律** — 恒定波动率 Vega 倒挂发现（`85%–97%` 分类准确率）、否证连续 A-S 偏斜、`(z, tau)` 希腊曲面与 `-$14,746` 失血审计 |
| [`docs/research/whale_fit_backtest_report.md`](docs/research/whale_fit_backtest_report.md) | **18.25h 真实数据回放与 IS/OOS 报告** — `v2 → v3 → v4 → v4.1` 演化基准、逐项消融、延迟敏感度（`0/120/500ms`）与 OOS 配置验证 |
| [`docs/strategy_alignment_gap_analysis.md`](docs/strategy_alignment_gap_analysis.md) | **早期镜像窗差异分析** — Chainlink 60s TWAP 结算机制发现与反事实风控对齐 |
| [`docs/mo_money_almach_bosona_research.md`](docs/mo_money_almach_bosona_research.md) | **基础链上逆向报告** — 三钱包初筛、2026 动态 $\Theta$ 手续费公式与网络延迟基准 |
| [`docs/nautilus_2_api_surface.md`](docs/nautilus_2_api_surface.md) | **NautilusTrader 2.0.0rc10 API 参考** — 实测 PyO3 类接口、`LiveNodeBuilder`、`CacheConfig` 与 Binance/Polymarket 适配器备忘 |

---

## 仓库目录结构

```text
.
├── config/
│   ├── btc_5m_paper.json               # BTC 5m 模拟盘配置（25 / 100 sh，v4.2 max_flips=0）
│   ├── btc_5m_small.json               # BTC 5m 小资金实盘配置（25 / 100 sh，v4.2）
│   ├── btc_5m_full.json                # BTC 5m 鲸鱼全尺寸配置（500 / 2000 sh，v4.2）
│   ├── btc_15m.json                    # BTC 15m 配置（100 / 500 sh，Delta Cap 1.00，max_flips=1）
│   └── btc_1h.json                     # BTC 1h 配置（100 / 800 sh，Θ=0.01，max_flips=1）
├── docs/
│   ├── research/                       # 第一性原理专著（fp_00..03）与 18.25h 回测报告
│   ├── mo_money_almach_bosona_research.md
│   ├── strategy_alignment_gap_analysis.md
│   └── nautilus_2_api_surface.md
├── scripts/
│   └── whale_fit_backtest.py           # 18.25h 真实历史数据因果回放与 IS/OOS 参数搜索脚本
├── src/poly_mm/
│   ├── config.py                       # 严格 Pydantic v2 StrategyParams 与 PyO3 BuyOnlyMMConfig
│   ├── pricing.py                      # 60s TWAP-BS 公平概率与 Delta、Θ 费率、滚动波动率与冲击突发监测
│   ├── state_machine.py                # 纯计算零 I/O 的 100% Buy-Only WindowStateMachine
│   ├── strategy.py                     # NautilusTrader 2.0 BuyOnlyFavoriteMMStrategy（原生定时器/结算/撤单）
│   ├── paper.py                        # 基于原生 SandboxExecutionClient 的轻量 PaperBuyOnlyMMStrategy 遥测层
│   ├── merge_worker.py                 # 非阻塞异步无 Gas BatchMergeRedeemWorker 与 Relayer 后端
│   ├── node.py                         # LiveNodeBuilder、SandboxExecutionClientConfig、CacheConfig(64) 与体检
│   ├── backtest.py                     # NautilusTrader 2.0 BacktestEngine 回测与 4 场景消融套件
│   └── cli.py                          # Typer + Rich `poly-mm` 命令行工具
└── tests/
    ├── test_strategy_core.py           # 定价、Delta、CoM、HARD_SL 防过冲、max_flips=0 与状态机单测
    ├── test_execution_and_merge.py     # Merge/Redeem、LiveNode/Sandbox 构建与配置 Schema 不变量测试
    ├── test_paper_mode.py              # BacktestEngine 原生撮合集成、时钟漂移、InstrumentClose 与 20万 tick 压测
    └── test_backtest_e2e.py            # BacktestEngine、消融套件、历史现货回放与 CLI 端到端测试
```

---

## 生产运维说明

- **推荐实盘部署区域**：部署至 **AWS `eu-west-1`（都柏林）**，与 Polymarket `eu-west-2`（伦敦）撮合引擎 RTT **< 5ms**，同时避开 `eu-west-2` 区域地理限制。
- **macOS 7×24 内存调优**：在 Apple Silicon / macOS + Python 3.15（`mimalloc`）环境下建议设置 `MIMALLOC_PURGE_DELAY=100` 与 `MIMALLOC_PURGE_DECOMMITS=1`，加速释放物理内存页给操作系统，并结合 `paper_status.json` 中的 `phys_footprint_mb` 与 `rss_mb` 进行监控。
- **免责声明**：本项目仅供量化研究与系统工程实践使用。预测市场具有显著本金亏损风险，实盘上线前务必通过 `poly-mm doctor`、`whale_fit_backtest.py` 与充分的 `poly-mm paper` 实时模拟验证。
