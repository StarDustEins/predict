<div align="center">

# `poly-mm`

**基于第一性原理的 Polymarket 纯买单（Buy-Only）强势侧做市与复利引擎**

基于 **NautilusTrader 2.0** · **Python 3.15** · **`uv`** · **零 I/O 确定性状态机** · **多周期 MA 体制** · **Buffett-Kelly 动态复利**

[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)](.python-version)
[![NautilusTrader 2.0](https://img.shields.io/badge/NautilusTrader-2.0.0rc10-0F172A)](pyproject.toml)
[![包管理: uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)](pyproject.toml)
[![执行模式: 100% Buy-Only](https://img.shields.io/badge/execution-100%25%20Buy--Only%20(0%20SELL)-16A34A)](#核心策略架构v42--c7)
[![测试通过](https://img.shields.io/badge/tests-143%20passed-22C55E)](#验证与测试)

[系统架构](#系统架构总览) · [核心策略 (`v4.2 → C7`)](#核心策略架构v42--c7) · [420 窗口因果验证](#实盘模拟与-420-窗口因果验证) · [配置矩阵](#策略配置矩阵) · [快速开始与 CLI](#快速开始与-cli) · [生产运维与欧洲部署](#生产运维与欧洲合规部署指南) · [研究文档库](#第一性原理研究文档库)

</div>

---

## 为什么做 `poly-mm`？

`poly-mm` 是一套面向生产环境的 Polymarket 加密涨跌二元期权（BTC/ETH Up/Down）事件驱动做市与复利交易系统。全部架构与参数均源自对 Polymarket 头部盈利集群（`mo-money` / `almach` / `bosona`，合计真实盈利 `$1.61M+`）的**第一性原理链上微结构研究**，以及数百小时真实行情与实盘执行取证：

- **100% 纯买单（Buy-Only）+ 无 Gas 资金回笼**：绝不提交任何 `SELL` 卖单（由单元测试与运行时不变量双重强约束）。止盈（`TP_LOCK`）与止损（`SOFT_SL` / `HARD_SL`）均通过买入对手侧 Token 锁仓，再经异步无 Gas Relayer 批量 `MERGE` / `REDEEM` 回笼 `$1.00` 抵押品。
- **物理对齐 Chainlink 60s TWAP 官方结算预言机**：实盘核验 Polymarket BTC 5m 结算源为 `data.chain.link/streams/btc-usd-twap-60s-streams`（精确 60s TWAP），策略采用 60s 滚动 TWAP-BS 定价与自适应波动率，完整保留 Maker Mint-Match 结构性 Alpha，并剔除鲸鱼自身 4 类结构性失血。
- **`C7` 盘中择时 + 多周期 MA 体制 + Buffett-Kelly 动态复利**：在 `v4.2` 基础上新增严格因果多周期均线墙/支撑过滤（`MultiTimeframeMAEngine`）、分段回撤刹车与权益梯度复利（`EQBAND_12_to_10`）、盘中反接飞刀（Anti-Falling-Knife）挂撤滞回防线，以及按名义金额自动切换的 `<= 0.02` 极尾 `TP_LOCK`（小资金 Maker 零费、大资金自动升级 `< 0.1¢` 手续费 IOC 扫尾）。
- **深度收拢至 NautilusTrader 2.0 原生框架 + 生产级记账加固**：模拟盘直接运行在原生 Rust `SandboxExecutionClient` 上，**100% 复用实盘策略下单路径**；实盘通过原生 `query_account(account_id)` 主动同步 Relayer 链上回款余额，消除跨所时钟漂移、残余粉尘卡仓、合并防抖与 HWM 虚高回撤误报。

---

## 系统架构总览

```mermaid
flowchart LR
    subgraph Feeds["实盘 / 历史数据源"]
        BN["Binance 现货 WS<br/>(BTC/ETH bookTicker + K线预热)"]
        PM["Polymarket CLOB WS<br/>(滚动 Up/Down BinaryOption)"]
    end

    subgraph Core["NautilusTrader 2.0 Rust 核心 (LiveNode / BacktestEngine)"]
        NT["CacheConfig(64) + 单调时钟 (_now_ns)<br/>5s Housekeeping + InstrumentClose + QueryAccount"]
    end

    subgraph Strat["策略层（热路径零 I/O）"]
        TWAP["SpotTwapTracker + Vol + Shock<br/>(60s TWAP / 15m Vol / CoM)"]
        MA["MultiTimeframeMAEngine<br/>(5m/15m/1h 严格因果均线墙与支撑)"]
        SZ["BankrollTracker (sizing.py)<br/>(Buffett-Kelly EQBAND + DD刹车 + HWM守卫)"]
        SM["WindowStateMachine<br/>(100% Buy-Only 确定性状态机)"]
    end

    subgraph Exec["执行、回笼与可观测层"]
        LIVE["Polymarket 实盘执行客户端<br/>(Post-Only GTC / IOC + Heartbeat)"]
        SANDBOX["原生 Rust SandboxExecutionClient<br/>(pUSD/USDC + Θ 费率 + 延迟模型)"]
        MRG["BatchMergeRedeemWorker<br/>(按 cid 2.5s 防抖 Merge / 120s 宽限 Redeem)"]
        OBS["TradeStore (SQLite WAL) + TelegramNotifier"]
    end

    BN --> NT
    PM --> NT
    NT --> TWAP & MA
    TWAP & MA & SZ --> SM
    SM -->|"实盘模式"| LIVE
    SM -.->|"模拟盘模式（零私钥，100% 复用实盘路径）"| SANDBOX
    SM -->|"RequestMerge / Redeem"| MRG
    MRG -->|"confirm / drop + QueryAccount"| SZ
    LIVE --> OBS
```

- **严格职责分离**：
  - [`WindowStateMachine`](src/poly_mm/state_machine.py)：纯计算、确定性、零 I/O 状态机；
  - [`MultiTimeframeMAEngine`](src/poly_mm/ma_regime.py) & [`ma_warmup.py`](src/poly_mm/ma_warmup.py)：启动时通过 Binance REST 预热 1m/5m/15m/1h 均线，盘中严格按已收盘 K 线因果更新阻力墙/支撑位/过度拉伸；
  - [`BankrollTracker`](src/poly_mm/sizing.py)：持续跟踪真实结算净值、HWM、三档回撤刹车（`8%/14%/20%`）、波动率节流与 `EQBAND_12_to_10` 权益阶梯复利；
  - [`BuyOnlyFavoriteMMStrategy`](src/poly_mm/strategy.py)：对接 NautilusTrader 2.0 原生回调（`on_quote`、`on_time_event`、`on_instrument_close`、`on_order_pending_cancel`、`query_account`）；
  - [`PaperBuyOnlyMMStrategy`](src/poly_mm/paper.py)：零自定义撮合代码，直接运行在原生 Rust `SandboxExecutionClient` 上仅负责 5s markout、模拟 Merge 与遥测落盘；
  - [`BatchMergeRedeemWorker`](src/poly_mm/merge_worker.py)：隔离全部链上/Relayer I/O，实现按 `condition_id` 防抖合并、尾单防滞留与到期自动结算清理；
  - [`TradeStore`](src/poly_mm/storage.py) & [`TelegramNotifier`](src/poly_mm/telegram.py)：非阻塞 SQLite WAL 成交/窗口/资金事件持久化与 Telegram 告警推送。

---

## 核心策略架构（`v4.2 → C7`）

| 支柱模块 | 实现机制 | 第一性原理 / 实盘验证依据 |
| :--- | :--- | :--- |
| **1. 60s TWAP-BS 定价与分层折价 (`C6-Tiered`)** | 锚定 60s Binance 现货 TWAP（对齐 Chainlink 60s TWAP 结算源）+ 15s 降采样 15m 滚动波动率 × `0.80` IV；中低确信区折价 `-0.035`，高确信区（`p_fair >= 0.81`）放宽至 `-0.005`。 | 定价 MAE 降低 **3.34×**，自动抵消 USDT/USD 基差，在 `p_fair >= 0.81` 高胜率区保留充足成交率的同时严控中盘逆向选择。 |
| **2. 多周期 MA 体制（`MA Regime`）** | 监控 `5m_ema50`、`15m_ema20`、`5m/15m/1h` `sma99/200/220/250` 阻力墙与支撑位：靠近阻力墙（`<= 0.6 ATR`）叠加折价惩罚 `-0.04` 并收紧止损；顺风支撑给予 `+0.01` 报价奖励；过度拉伸（`> 3.0 ATR`）阻断追高。 | 严格因果（仅消费已收盘 Bar），过滤逆大级别均线阻力硬顶的单边死扛。 |
| **3. `C7` 盘中择时与反接飞刀防线** | `min_open_sec = 12s` 避开开盘噪点；前 30s 要求高确信地板 `early_min_fair_prob = 0.65`；`entry_cutoff_sec = 30s`（`entry_cutoff_pct = 0.90`）在低 Gamma 尾盘捕捉确定性收益；**反接飞刀**（`entry_min_signed_30s_bps = 0.0` + `0.5bp` 挂撤滞回死区）、**提交前 Spot Shock 预检**（`spot_shock_pre_submit_guard = true`）与 `add_cooldown_sec = 10s`。 | 彻底消除开局 `0.8ms` 发单即撤自激风暴，避免在高延迟下逆 30s 动量接飞刀，420 窗口双延迟（`120ms/600ms`）收益与 Calmar 同步大幅抬升。 |
| **4. 极尾 `<= 0.02` 锁盈（Notional-Gated IOC）** | 关闭普通 `0.05–0.08` 价位 `TP_LOCK`（`tp_max_opp_price = 0.0`），仅在对手盘 `<= 0.02` 触发极尾锁盈：小资金（`< $300`，名义金额 `< $1.02`）用零费 Maker 被动挂单；资金成长至 `$300+`（`>= 51 sh`）自动升级为 `< 0.1¢` 手续费 IOC Taker 瞬时扫尾回笼。 | 实盘与 420w 消融证明 `0.05–0.08` 锁盈为仅 `2.5%` 的反转风险支付了 **2.5×–3.2× 溢价保险费**；极尾 `<= 0.02` 兼顾近 91% 合并周转率与复利中位净值最大化。 |
| **5. Buffett-Kelly 动态复利（`EQBAND_8_to_7`）** | 按真实净值动态计算每窗口 `clip / max_net`：风险预算在 `$250 → $500` 间由 `8%` 平滑收敛至 `7%`（配合 `entry_max_price = 0.82` 切掉 600ms 最毒高价负偏态尾），以及 `25%` 现金保留、三档回撤刹车（`8%/14%/20% → 0.70x/0.45x/0.25x`）、高波节流与 `40%` 熔断止损。 | 在真实 600ms CLOB 延迟与 Harsh 毒流压测下，将 40% 熔断爆仓率从 `7.6%` 降至 `0.0%`，14 天 Harsh 复利中位净值反升 `+26%`，且仅以真实已结算资金更新 HWM。 |
| **6. 实盘执行与资金记账加固（`FIX-1..4` + `M3-BUG-1..4` + `QueryAccount`）** | `HARD_SL` 5s 在途锁 + `taker_slip_cap = 0.02` 防 4× 过冲；`_unsettled_fill_spend` 消除止损合并虚增信用；尾单自动并入在途合并防粉尘滞留；按 `condition_id` `2.5s` 合并防抖 + 到期 `120s` 赎回宽限 + `on_redeem_dropped` 自动结算清理；**原生 `query_account(account_id)`** 在合并/赎回/空仓心跳主动刷新 CLOB 余额，并由 `_allow_hwm_update()` 统一拦截临时在途桥接虚高 HWM。 | 根除实盘 Relayer 链上回款后 Nautilus `AccountState` 停滞 8 分钟引发的“盈利反被误判回撤缩仓”故障，以及 v2 自动结算与 `pending_redeem` 的临时双算风险。 |

---

## 实盘模拟与 420 窗口因果验证

### 1. 420 窗口（35 小时）生产代码严格因果基准（`C5 → C6 → C7`）

在 420 个真实 BTC 5m 历史窗口（219 主样本 + 201 副样本，严格因果无未来函数、完整驱动未修改的生产 `WindowStateMachine`，固定每窗口预算对比）中，覆盖 `120ms`（常规）、`600ms`（高延迟压力）与 `Harsh`（恶劣微结构逆向选择）全矩阵：

| 策略代际 | `120ms` 420w PnL (`Max DD` / `Calmar`) | `600ms` 420w PnL (`Max DD`) | `Harsh 120ms` | 关键演进说明 |
| :--- | :---: | :---: | :---: | :--- |
| **`C5` 基准** *（`v4.2` + MA + 复利基线）* | `+$92.12` | `+$73.73` | — | 100% 向后兼容零回归 |
| **`C6-Live-Hardened`** *（分层折价 + 反接飞刀）* | `+$123.12` (`$12.47`) | `+$117.50` | `+$76.54` | 消除实盘 `0.8ms` 撤单风暴与高延迟接飞刀 |
| **`C7` Passive** *（当前 `$100` 实盘档）* | **`+$159.00`** (**`$9.33`** / **`11.16`**) | **`+$148.42`** | **`+$94.20`** | 早盘确信地板 + 30s 截止 + `<= 0.02` 被动锁尾 |
| **`C7` Taker** *（`$300+` 自动激活档）* | **`+$158.02`** | **`+$157.90`** (`$13.66`) | **`+$101.26`** | 名义金额 `>= $1.02` 自动升级 IOC `<= 0.02` 扫尾 |

> **防过拟合纪律**：策略参数自 `C7` 起已严格冻结，不再对同一批 420 窗口继续做参数微调；下一轮评估须等待欧洲低延迟实盘收集 `200+` 个全新真实窗口样本后再进行。完整研究、实盘取证与已否证假设清单见 [`docs/research/c7_live_hardening_and_deployment.md`](docs/research/c7_live_hardening_and_deployment.md)。

### 2. 早期 `v4.1` 5 小时实盘行情模拟盘对决 `mo-money`

在 `2026-12-05 18:28–23:36 UTC` 连续 5 小时真实 Binance + Polymarket 行情（低波 `12–14 bp/m`）中，`poly-mm` 在 5m 与 15m 两个周期双双正盈利并大幅跑赢 `mo-money` 同期链上实盘（验证了自适应波动率对恒定波动率 Vega 倒挂的代差优势）：

| 周期 | `poly-mm` 5h 实盘模拟表现 | `mo-money` 同期链上真实表现 | 超额收益（Alpha） |
| :--- | :---: | :---: | :---: |
| **BTC 5m** | **`+$93.47`** (`+2.04%` ROI，42W/18L `70.0%` WR，`92.9%` Maker，0 SELL) | `-$947.39` (`-5.04%` ROI，`52.5%` WR) | **`+708 bps`** |
| **BTC 15m** | **`+$75.48`** (`+0.72%` ROI，13W/7L `65.0%` WR，`96.7%` Maker，0 SELL) | `-$75.05` (`-1.77%` ROI，`33.3%` WR) | **`+249 bps`** |

---

## 策略配置矩阵

全部 **17 份**配置文件均由 Pydantic v2 `StrategyParams(extra="forbid")` 严格校验（`poly-mm doctor` 一键体检）：

### 生产主力与复利配置

| 配置文件 | 标的 / 周期 | 动态复利 (`risk / cap`) | 择时 (`open / cutoff / early_p`) | 分层折价 (`base / hi>=p`) | `TP_LOCK` 模式 | MA 体制 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`btc_5m_compounding_ma_merge.json`](config/btc_5m_compounding_ma_merge.json)** *(主力实盘 C7)* | `BTC 5m` | `8%→7%` (`$250→$500`), 上限 `75/150 sh` | `12s / 30s (90%) / 0.65` (`<=0.82`) | `-0.035 / -0.005 (>=0.81)` | 仅 `<= 0.02`（`>= $1.02` IOC） | 开启 |
| [`eth_5m_compounding_ma_merge.json`](config/eth_5m_compounding_ma_merge.json) | `ETH 5m` | `6.5%`, 上限 `15/30 sh` | `8s / 60s (80%) / —` | `-0.030` | `<= 0.08`（dust `0.04`） | 开启 |
| [`eth_5m_paper_ma.json`](config/eth_5m_paper_ma.json) | `ETH 5m` | 静态 `10/15 sh`（Paper） | `8s / 60s (80%) / —` | `-0.030` | `<= 0.08` | 开启 |
| [`btc_5m_paper_ma.json`](config/btc_5m_paper_ma.json) | `BTC 5m` | 静态 `10/15 sh`（Paper） | `8s / 60s (80%) / —` | `-0.030` | `<= 0.08` | 开启 |

### 静态分级与传统基准配置（向后兼容保留）

- **BTC 5m 小资金 MA 分级**：[`btc_5m_micro.json`](config/btc_5m_micro.json)、[`btc_5m_36u.json`](config/btc_5m_36u.json)、[`btc_5m_36u_ma_merge.json`](config/btc_5m_36u_ma_merge.json)、[`btc_5m_36u_ma_tier1.json`](config/btc_5m_36u_ma_tier1.json)、[`btc_5m_36u_ma_tier2.json`](config/btc_5m_36u_ma_tier2.json)、[`btc_5m_36u_ma_tier3.json`](config/btc_5m_36u_ma_tier3.json)、[`btc_5m_75u_ma_merge.json`](config/btc_5m_75u_ma_merge.json)、[`eth_5m_36u_ma_merge.json`](config/eth_5m_36u_ma_merge.json)
- **`v4.2` 静态基线**：[`btc_5m_paper.json`](config/btc_5m_paper.json)、[`btc_5m_small.json`](config/btc_5m_small.json)、[`btc_5m_full.json`](config/btc_5m_full.json)、[`btc_15m.json`](config/btc_15m.json)、[`btc_1h.json`](config/btc_1h.json)

---

## 快速开始与 CLI

### 环境安装

需要 **Python 3.15** 与 [`uv`](https://docs.astral.sh/uv/)（Linux 生产机需预装 `build-essential` 供 `ckzg` 编译）：

```bash
uv sync --dev
```

如需运行**实盘 CLOB 下单**，参考 `.env.example` 配置环境变量（`POLYMARKET_PRIVATE_KEY`、`POLYMARKET_API_KEY`、`POLYMARKET_API_SECRET`、`POLYMARKET_PASSPHRASE`、`POLYMARKET_FUNDER`、`POLYMARKET_SIGNATURE_TYPE`、`POLYMARKET_RELAYER_API_KEY`、`POLYMARKET_RELAYER_API_KEY_ADDRESS`、`DEPLOY_REGION`，可选 `TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID`）。**模拟盘（`poly-mm paper`）无需任何私钥。**

### CLI 常用命令（`poly-mm`）

```bash
# 1. 检查运行环境版本，并校验全部 17 份 config/*.json 配置与原生客户端构建
uv run poly-mm version
uv run poly-mm doctor

# 2. 启动实时行情模拟盘（真实 Binance + Polymarket WS + 原生 Rust SandboxExecutionClient，零私钥）
uv run poly-mm paper \
  --config config/eth_5m_paper_ma.json \
  --base-latency-ms 40 \
  --cancel-latency-ms 40 \
  --data-dir data/paper_eth_5m \
  --heartbeat-sec 60 \
  --periods 3

# 3. 运行 NautilusTrader 2.0 BacktestEngine（支持 --initial-bankroll 动态复利与 --ablation 消融）
uv run poly-mm backtest --config config/btc_5m_compounding_ma_merge.json --windows 24 --initial-bankroll 100
uv run poly-mm backtest --config config/btc_5m_small.json --ablation --windows 16

# 4. 运行 18.25h 真实历史数据因果回放与 IS/OOS 鲸鱼拟合回测
uv run python scripts/whale_fit_backtest.py

# 5. 测试无 Gas 批量 Merge Worker（默认 dry-run）
uv run poly-mm test-merge --condition-id 0xabc --shares 10 --dry-run

# 6. 离线校验实盘接线或启动实盘交易（含 SQLite WAL 落盘与 TG 推送）
uv run poly-mm live --config config/btc_5m_compounding_ma_merge.json --dry-run
uv run poly-mm live \
  --config config/btc_5m_compounding_ma_merge.json \
  --backend auto \
  --db-path /var/lib/poly-mm/trades.db \
  --log-level INFO
```

### 验证与测试

```bash
uv run ruff check src tests
uv run pytest -q
```

当前测试套件覆盖 **143 项确定性测试**（策略状态机、多周期 MA 体制、动态复利与 HWM 守卫、C6/C7 盘中择时与 `query_account` 同步、Merge/Redeem 防抖与宽限、原生 Sandbox 模拟盘及端到端回测）。

---

## 生产运维与欧洲合规部署指南

### 1. 2026 Polymarket 欧洲机房实测与 Geoblock 避坑

实盘部署前**务必先校验 `https://polymarket.com/api/geoblock` 返回 `{"blocked":false}`** 以及 `https://api.binance.com/api/v3/ping` 返回 `HTTP 200`：

| 区域 | Polymarket Geoblock | CLOB `/time` 热 RTT | Relayer v2 RTT | Binance Spot RTT | 部署结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GCP `europe-west6`（瑞士苏黎世 `CH`）** | **`blocked: false`** | **~29 ms** | **~29 ms** | ~238 ms (`HTTP 200`) | **强烈推荐（低延迟 + 全合规直连）** |
| **GCP `europe-north2`（瑞典斯德哥尔摩 `SE`）** | **`blocked: false`** | ~41 ms | ~41 ms | ~255 ms (`HTTP 200`) | 推荐备选（全合规直连） |
| GCP `europe-west4`（荷兰 `NL`） | **`blocked: true`** | ~27 ms | ~32 ms | ~225 ms | **不推荐**（KSA 监管压力，随时可能收紧 API） |
| 英国 / 德国 / 法国 / 比利时 / 意大利 / 波兰 | **`blocked: true` (Web+API)** | — | — | — | **严禁部署**（Close-Only 拒开新仓） |

### 2. Linux systemd 安全隔离最佳实践

- **托管 Python 路径避开 `/home`**：在启用 `ProtectHome=yes` 的最小权限 systemd 单元（独立 `polymm` 用户）下，务必通过 `UV_PYTHON_INSTALL_DIR=/opt/poly-mm/python UV_PYTHON_PREFERENCE=only-managed uv sync --frozen --no-dev` 将 Python 解释器安装到 `/opt/poly-mm/python`，避免 `.venv/bin/python` 符号链接指向运维用户主目录导致 `Permission denied`。
- **严禁同私钥双开 & 严禁持仓重启**：迁机或发版必须等某个 5m 窗口 `TP_LOCK`+merge 完成或处于整点 `:00/:05` 前 `12s`（`pre_open` 零成交静默期）时执行；切机时必须**先停旧机服务并确认退出**，再同步完整 SQLite WAL（执行 `PRAGMA wal_checkpoint(TRUNCATE)`）并拉起新机。
- **内存与 Swap 守卫**：建议至少 `2 GiB RAM + 2 GiB Swap`（实盘单进程常驻 `~110–150 MiB`），在 macOS Apple Silicon 跑 7×24 模拟盘时可配合 `MIMALLOC_PURGE_DELAY=100`、`MIMALLOC_PURGE_DECOMMITS=1`。

---

## 第一性原理研究文档库

| 文档路径 | 核心内容 |
| :--- | :--- |
| [`docs/research/c7_live_hardening_and_deployment.md`](docs/research/c7_live_hardening_and_deployment.md) | **`C7` 实盘加固与部署总报告** — `v4.2 → C5 → C6 → C7` 420w 因果基准、盘中择时与 Merge 取证、`FIX-1..4` / `M3-BUG-1..4` / `QueryAccount` 漏洞复盘、已否证假设清单与 2026 欧洲合规部署指南 |
| [`docs/research/fp_00_master_synthesis.md`](docs/research/fp_00_master_synthesis.md) | **第一性原理总报告** — 汇总全部链上发现及 `poly-mm` 如何系统性超越三巨头集群 |
| [`docs/research/fp_01_topology_and_coupling.md`](docs/research/fp_01_topology_and_coupling.md) | **多钱包拓扑与资金结构** — 单引擎异步扇出证明（`82.4%` FIFO 相邻率）、`~$160K` 真实周转本金与回调加仓节流 |
| [`docs/research/fp_02_microstructure_and_feeds.md`](docs/research/fp_02_microstructure_and_feeds.md) | **对手方微结构与行情因果** — 440 笔 Exchange v2 回执解码（`73%` Mint-Match、`+99.4 bps` 对手费率）与 Lead-Lag 取证 |
| [`docs/research/fp_03_objective_and_greeks.md`](docs/research/fp_03_objective_and_greeks.md) | **目标函数、希腊字母与仓位律** — 恒定波动率 Vega 倒挂发现、`(z, tau)` 希腊曲面与 `-$14,746` 失血审计 |
| [`docs/research/whale_fit_backtest_report.md`](docs/research/whale_fit_backtest_report.md) | **18.25h 真实数据回放与 IS/OOS 报告** — `v2 → v3 → v4 → v4.1` 演化基准、逐项消融与延迟敏感度 |
| [`docs/strategy_alignment_gap_analysis.md`](docs/strategy_alignment_gap_analysis.md) | **早期镜像窗差异分析** — Chainlink 60s TWAP 结算机制发现与反事实风控对齐 |
| [`docs/mo_money_almach_bosona_research.md`](docs/mo_money_almach_bosona_research.md) | **基础链上逆向报告** — 三钱包初筛、2026 动态 $\Theta$ 手续费公式与网络延迟基准 |
| [`docs/nautilus_2_api_surface.md`](docs/nautilus_2_api_surface.md) | **NautilusTrader 2.0.0rc10 API 参考** — PyO3 类接口、`LiveNodeBuilder`、`CacheConfig` 与实盘 `query_account` / Relayer 备忘 |

---

## 仓库目录结构

```text
.
├── config/                                 # 17 份 Pydantic 强校验策略配置（含 BTC/ETH 复利、MA 分级与 v4.2 基准）
├── docs/
│   ├── research/                           # 第一性原理专著（fp_00..03）、18.25h 回测报告与 C7 实盘加固总报告
│   ├── mo_money_almach_bosona_research.md
│   ├── strategy_alignment_gap_analysis.md
│   └── nautilus_2_api_surface.md
├── scripts/
│   └── whale_fit_backtest.py               # 真实历史数据因果回放与 IS/OOS 回测脚本
├── src/poly_mm/
│   ├── config.py                           # Pydantic v2 StrategyParams(extra="forbid") 与 BuyOnlyMMConfig
│   ├── pricing.py                          # 60s TWAP-BS 公平概率与 Delta、Θ 费率、滚动波动率与冲击突发监测
│   ├── ma_regime.py                        # 严格因果多周期（1m/5m/15m/1h）均线阻力墙/支撑/拉伸体制引擎
│   ├── ma_warmup.py                        # 启动期 Binance REST K 线预热器（同步/异步）
│   ├── sizing.py                           # Buffett-Kelly 动态复利（EQBAND 梯度、回撤刹车、波动率节流与 HWM 守卫）
│   ├── state_machine.py                    # 纯计算零 I/O 的 100% Buy-Only WindowStateMachine
│   ├── strategy.py                         # NautilusTrader 2.0 BuyOnlyFavoriteMMStrategy（含原生 QueryAccount 余额同步）
│   ├── paper.py                            # 基于原生 SandboxExecutionClient 的轻量 PaperBuyOnlyMMStrategy 遥测层
│   ├── merge_worker.py                     # 异步无 Gas BatchMergeRedeemWorker（按 cid 防抖合并 + 宽限赎回）
│   ├── storage.py                          # 非阻塞 SQLite WAL 持久化（fills / window_results / capital_events）
│   ├── telegram.py                         # 非阻塞 Telegram 窗口结算与定时摘要告警器
│   ├── node.py                             # LiveNodeBuilder、SandboxExecutionClientConfig、CacheConfig(64) 与体检
│   ├── backtest.py                         # NautilusTrader 2.0 BacktestEngine 回测与 4 场景消融套件
│   └── cli.py                              # Typer + Rich `poly-mm` 命令行工具
└── tests/
    ├── test_strategy_core.py               # 定价、Delta、CoM、HARD_SL 防过冲与状态机单测
    ├── test_execution_and_merge.py         # Merge/Redeem、LiveNode/Sandbox 构建与配置 Schema 不变量测试
    ├── test_paper_mode.py                  # BacktestEngine 原生撮合集成、时钟漂移、InstrumentClose 与压测
    ├── test_backtest_e2e.py                # BacktestEngine、消融套件、历史现货回放与 CLI 端到端测试
    ├── test_ma_regime.py                   # 多周期 MA 体制因果性、预热与阻力/支撑交互测试
    ├── test_dynamic_sizing.py              # Buffett-Kelly 复利、回撤刹车、提现变基与 HWM 测试
    ├── test_eth_readiness.py               # ETH 5m 配置与多标的就绪校验
    ├── test_live_hardening_c6.py           # FIX-1..4、C6 实盘加固、QueryAccount 余额同步与全路径 HWM 守卫测试
    └── test_timing_and_merge_c7.py         # C7 盘中择时、Notional-Gated IOC 极尾 TP_LOCK 与 M3-BUG-1..4 测试
```

---

> **免责声明**：本项目仅供量化研究与系统工程实践使用。预测市场具有显著本金亏损风险，实盘上线前务必完成 `poly-mm doctor`、因果回放与充分的实时模拟验证。
