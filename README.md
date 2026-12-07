<div align="center">

# `poly-mm`

**基于第一性原理的 100% Polymarket 原生（Zero-Binance）纯买单多周期做市与复利引擎**

基于 **NautilusTrader 2.0** · **Python 3.15** · **`uv`** · **零 Binance / 零外部喂价** · **`0s → 5s` 延迟免疫状态机** · **多周期统一实盘服务**

[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)](.python-version)
[![NautilusTrader 2.0](https://img.shields.io/badge/NautilusTrader-2.0.0rc10-0F172A)](pyproject.toml)
[![包管理: uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)](pyproject.toml)
[![执行模式: 100% Buy-Only](https://img.shields.io/badge/execution-100%25%20Buy--Only%20(0%20SELL)-16A34A)](#零-binance-pure-poly-三周期核心策略)
[![喂价模式: 100% Polymarket-Native](https://img.shields.io/badge/feed-Zero--Binance%20Polymarket--Native-0EA5E9)](#系统架构总览)
[![测试通过](https://img.shields.io/badge/tests-288%20passed-22C55E)](#验证与测试)

[系统架构](#系统架构总览) · [Pure-Poly 三周期策略](#零-binance-pure-poly-三周期核心策略) · [`0s → 5s` 延迟免疫验证](#多日-oos-与-0s--5s-延迟免疫验证) · [配置矩阵](#策略配置矩阵) · [快速开始与 CLI](#快速开始与-cli) · [生产运维与欧洲部署](#生产运维与欧洲合规部署指南) · [研究文档库](#第一性原理研究文档库)

</div>

---

## 为什么重构为 Zero-Binance `Pure-Poly`？

`poly-mm` 源于对 Polymarket 头部盈利集群（`mo-money` / `almach` / `bosona`，合计真实盈利 `$1.61M+`）的第一性原理链上微结构研究。经历 `v4.2 → C7` 实盘与 2026-12-07 欧洲低延迟机房（`gcp-eu6` 苏黎世）真实 CLOB 延迟取证后，我们发现了一个决定性的物理瓶颈：

- **真实 CLOB 撤单/下单 RTT 为 `p50 ≈ 1.0s / p90 ≈ 2.9–3.3s`**：在如此量级的交易所排队延迟下，任何依赖 Binance 现货毫秒级喂价进行高频微撤单（如 `overpriced_vs_fair`）的策略，都会在挂单队列中反复摧毁 FIFO 优先权，将 `adverse_inflight`（撤单在途被砸）从 `17%–20%` 放大至 `62%–64%`，并把 `HARD_SL` 推入高滑点拒单陷阱。
- **回归第一性原理：100% Polymarket-Native（零 Binance、零指标堆叠）**：
  - **彻底移除默认 Binance 依赖**：默认 `include_binance_client=False`、`use_binance_feed=False`，不连 Binance WS/REST、不做 K 线预热、不跑 `ETH-Paper` 旁路监控；结算完全依赖 Polymarket 原生 `InstrumentClose` 与盘口报价。
  - **按周期微结构分治（`15m/1h` 粘性 Maker vs `5m` Capped-FAK Taker）**：
    - **`BTC 15m` / `BTC 1h`（Pure-Poly Maker）**：`OrderAccepted` 实测仅 `~49ms`，采用 **FIFO 粘性挂单**（`sticky=true` + `lazy=4t` + `min_order_rest=10s`）叠加三条款防毒流与双档止损，稳吃零手续费 Maker 盘口折价与 Mint-Match Alpha。
    - **`BTC 5m`（Pure-Poly Capped-FAK Taker）**：5m 被动挂单面临 `-0.63¢ ~ -1.94¢` Glosten-Milgrom 逆向成交税，而 `[0.88, 0.96]` 强势尾部蕴含跨 494 窗口普适的 `+2.1¢ ~ +4.4¢` 强势长尾偏差（FLB）+ 提前离场砸盘溢价，且 Polymarket 动态手续费在 `0.90+` 坍缩至 `0.19¢ ~ 0.53¢`。改用 **Capped-FAK Taker 进场 + Maker `<=0.04` 锁尾**彻底消除撤单竞态（`Adv = 0.0%`），一举通过 **4/4 独立时段 × `0s → 5s` 全延迟压测**。
  - **100% 纯买单（Buy-Only）+ 无 Gas 资金回笼**：绝不提交任何 `SELL` 卖单。全部止盈（`TP_LOCK`）与止损（`SOFT_SL` / `HARD_SL`）均通过买入对手侧 Token 锁仓，再经异步无 Gas Relayer 批量 `MERGE` / `REDEEM` 回笼 `$1.00` 抵押品。

> 完整重构架构与运维手册见 [`docs/pure_poly_production_architecture.md`](docs/pure_poly_production_architecture.md)。

---

## 系统架构总览

```mermaid
flowchart LR
    subgraph Feeds["100% Polymarket 原生数据源 (Zero-Binance)"]
        PM["Polymarket CLOB WS + Gamma 滚动发现<br/>(BTC 5m / 15m / 1h Up/Down BinaryOption)"]
    end

    subgraph Core["NautilusTrader 2.0 Rust 核心 (MultiStrategyLiveService)"]
        NT["单进程 LiveNode + CacheConfig(64)<br/>单调时钟 (_now_ns) · InstrumentClose · QueryAccount"]
    end

    subgraph Strat["策略层（热路径零 I/O，按 StrategyId 完全隔离）"]
        P15["POLY-PURE-BTC15M<br/>PurePolyStateMachine (Sticky Maker · 14% 复利)"]
        P5["POLY-PURE-BTC5M<br/>PurePolyStateMachine (Capped-FAK Taker · 5sh 微仓)"]
        P60["POLY-PURE-BTC60M<br/>PurePolyStateMachine (Dimensionless Maker · 5sh)"]
        SZ["BankrollTracker (sizing.py)<br/>子账户独立本金 · HWM 守卫 · 回撤刹车"]
    end

    subgraph Exec["执行、回笼与可观测层"]
        LIVE["Polymarket 实盘执行客户端<br/>(Post-Only GTC / Capped FAK + Heartbeat)"]
        MRG["BatchMergeRedeemWorker<br/>(按 condition_id 路由至对应策略 · 2.5s 防抖 Merge / 120s 宽限 Redeem)"]
        OBS["TradeStore (SQLite WAL, strategy_id 隔离) + TelegramNotifier"]
    end

    PM --> NT
    NT --> P15 & P5 & P60
    SZ <--> P15 & P5 & P60
    P15 & P5 & P60 --> LIVE
    P15 & P5 & P60 -->|"RequestMerge / Redeem"| MRG
    MRG -->|"cid 路由 confirm/drop + QueryAccount"| P15 & P5 & P60
    LIVE --> OBS
```

- **核心模块职责**：
  - [`PurePolyStateMachine`](src/poly_mm/pure_mm.py)：零 Binance、纯 Polymarket L1 盘口驱动的确定性 100% Buy-Only 状态机，同时支持 `entry_mode="maker"`（FIFO 粘性挂单、最小驻留、低价守队列、滚动盘口震荡/冲击拦截、双档 `SOFT_SL`/`HARD_SL`）与 `entry_mode="taker_fak"`（Capped-FAK 强势尾狙击、互补盘口失同步拒单、窗内换边次数门槛、Maker `TP_LOCK` 锁尾）。
  - [`MultiStrategyLiveService`](src/poly_mm/service.py)：单进程多策略编排服务，统一管理多个 `BuyOnlyFavoriteMMStrategy` 实例，通过 `condition_id` 精确路由 `BatchMergeRedeemWorker` 回调，并隔离各策略的虚拟本金池、SQLite WAL 账本与 Telegram 生命周期/成交/结算/30 分钟定时汇报。
  - [`BuyOnlyFavoriteMMStrategy`](src/poly_mm/strategy.py)：通过 `_create_state_machine()` 工厂无缝支持 `strategy_type="pure_poly"`（默认主力）以及历史 `legacy` / `mtf_sniper` 回溯引擎；原生 `query_account(account_id)` 主动同步 Relayer 链上回款余额。
  - [`BankrollTracker`](src/poly_mm/sizing.py)：持续跟踪真实结算净值、HWM、三档回撤刹车（`8%/14%/20%`）与风险预算复利。
  - [`BatchMergeRedeemWorker`](src/poly_mm/merge_worker.py)：隔离全部链上/Relayer I/O，按 `condition_id` 防抖合并与到期宽限赎回。
  - [`TradeStore`](src/poly_mm/storage.py) & [`TelegramNotifier`](src/poly_mm/telegram.py)：非阻塞 SQLite WAL 持久化与 Telegram 监控推送（兼容 `spot_mid=None` 零现货模式）。

---

## 零 Binance `Pure-Poly` 三周期核心策略

当前生产清单 [`config/research/live_service_btc_multi.json`](config/research/live_service_btc_multi.json)（总分配 `$72.00`，`use_binance_feed: false`，`paper_monitors: []`）按各周期微结构运行三套极简正交策略：

| 策略 ID / 别名 | 配置文件 | 资金分配 / 仓位 | 进场机制 | 核心参数（全部 `<= 12` 维，零 Binance） | 第一性原理定位 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`POLY-PURE-BTC15M`** (`Pure-15m`) | [`btc_15m_pure_poly_live.json`](config/research/btc_15m_pure_poly_live.json) | `$45.0` · 动态 `14%`（上限 `30 sh`） | **Sticky Maker** (`Post-Only GTC`) | `start=360s, cut=120s`, `[0.70, 0.92]`, `offset=1t, lazy=4t, rest=10s, hold=15s, sticky=true`, `spread<=0.04`, `TP<=0.04@90s`, `2SL=0.28/0.36` (`slip=0.04`), `1 clip / 0 flip` | **绝对收益主力**：15m 订单受理仅 `~49ms`，粘性排队稳吃零费 Maker 盘口溢价，双档止损斩断反转长尾 |
| **`POLY-PURE-BTC5M`** (`Pure-5m-FAK`) | [`btc_5m_pure_taker_canary.json`](config/research/btc_5m_pure_taker_canary.json) | `$15.0` · 固定 `5 sh`（微仓灰度） | **Capped-FAK Taker** + **Maker `TP_LOCK`** | `start=120s, cut=60s`, `[0.88, 0.96]`, `spread<=0.03`, `max_window_lead_flips=1`, `reject_complement_desync=true`, `TP<=0.04@25s`, `sl_enabled=false`, `slip=0.04`, `1 clip` | **5m 破局金丝雀**：绕过 5m 被动挂单逆向成交税与撤单延迟，以 `0.19¢–0.53¢` 极低 Taker 费率捕获 `[0.88, 0.96]` 强势尾 FLB 溢价 |
| **`POLY-PURE-BTC60M`** (`Pure-1h`) | [`btc_1h_pure_poly_canary.json`](config/research/btc_1h_pure_poly_canary.json) | `$12.0` · 固定 `5 sh`（金丝雀） | **Sticky Maker** (`Post-Only GTC`) | 15m 冠军无量纲缩放：`start=1440s, cut=480s`, `[0.70, 0.92]`, `offset=1t, lazy=4t, rest=30s, hold=45s`, `TP<=0.04@360s`, `2SL=0.28/0.36`, `theta=0.01` | **长周期分散器**：与 5m/15m 低相关，验证无量纲时间比例律（`tau/T`）在 1h 盘口的稳健性 |

---

## 多日 OOS 与 `0s → 5s` 延迟免疫验证

全部实盘上线策略均强制通过严格因果、无未来函数的 **`(0,0)s → (5,5)s` 下单/撤单延迟全扫**（覆盖真实 `gcp-eu6` CLOB `p50=1.0s / p90=3.3s` 队列抖动）：

### 1. `BTC 15m` Pure-Poly Maker（`15m_E_shade1_3clause_2sl`）

| 独立测试时段 | 窗口数 | `0s → 5s` ROI 区间 | 逆向在途成交 (`Adv`) | 参数高原通过率（`0s→5s` 全正） | 审计脚本与报告 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Nov 29–30 (OOS)** | `155w` | **`+2.39% .. +3.35%`** | `0 – 1` | **`45.7%`** strict / **`50.9%`** bid_clear (`263/576`) | [`zero_binance_backtest.py`](scripts/zero_binance_backtest.py) |
| **Dec 7 实盘日 (OOS)** | `15w` | **`+7.53% .. +9.45%`** | `0` | 3/3 独立时段全正 | [`zero_binance_first_principles_audit.md`](docs/research/zero_binance_first_principles_audit.md) |

### 2. `BTC 5m` Pure-Poly Capped-FAK（`A3_pure_taker_tp04`，生产 `PurePolyStateMachine` 直接驱动）

在全部 **400 个去重真实 BTC 5m 结算窗口**（4 个独立时段：`Nov29_AM 99w`、`Nov29_PM 96w`、`Nov30 129w`、`Dec7 76w`）× **6 组延迟 `(0,0)s → (5,5)s`** 上实测：

| 延迟 `(place, cancel)` | 成交数 `n` | 胜率 `WR` | 净 `ROI` | 最大回撤 `Max DD` | 4/4 时段全正 | `Adv` | Bootstrap `P(ROI > 0)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(0, 0)s`** | `209` | `96.7%` | **`+3.67%`** | `$14.4` | **4 / 4** | `0` | — |
| **`(1, 1)s`** | `207` | `96.6%` | **`+3.61%`** | `$14.4` | **4 / 4** | `0` | — |
| **`(2, 3)s`** *(真实 CLOB 基准)* | `205` | `96.6%` | **`+3.47%`** | `$14.4` | **4 / 4** | `0` | **`99.3%`** (`95% CI [+0.60%, +5.78%]`) |
| **`(5, 5)s`** *(极端拥堵压测)* | `203` | `96.1%` | **`+2.92%`** | `$23.0` | **4 / 4** | `0` | **`98.6%`** |

> 完整 5,472 组配置横评、494w 鲸鱼统一延迟消融与 `16:00 BJ` 前后实盘尸检，见 [`btc5m_zero_binance_breakthrough.md`](docs/research/btc5m_zero_binance_breakthrough.md)、[`btc5m_whale_first_principles_blueprint.md`](docs/research/btc5m_whale_first_principles_blueprint.md) 与 [`btc5m_docs_and_pre1600_autopsy.md`](docs/research/btc5m_docs_and_pre1600_autopsy.md)。

---

## 策略配置矩阵

### 1. 生产主力清单与 Pure-Poly 配置（`config/research/`）

| 配置文件 | 用途 | 喂价模式 |
| :--- | :--- | :---: |
| **[`config/research/live_service_btc_multi.json`](config/research/live_service_btc_multi.json)** | **多周期生产服务主清单**（`Pure-15m $45` + `Pure-5m-FAK $15` + `Pure-1h $12`，`paper_monitors: []`） | Zero-Binance |
| [`config/research/btc_15m_pure_poly_live.json`](config/research/btc_15m_pure_poly_live.json) | `BTC 15m` 粘性 Maker 冠军配置（动态 `14%`，上限 `30 sh`） | Zero-Binance |
| [`config/research/btc_5m_pure_taker_canary.json`](config/research/btc_5m_pure_taker_canary.json) | `BTC 5m` Capped-FAK Taker + Maker `TP_LOCK` 微仓灰度配置（固定 `5 sh`） | Zero-Binance |
| [`config/research/btc_1h_pure_poly_canary.json`](config/research/btc_1h_pure_poly_canary.json) | `BTC 1h` 无量纲 Maker 金丝雀配置（固定 `5 sh`） | Zero-Binance |

### 2. 冻结归档配置（`config/`，17 份向后兼容保留）

全部 **17 份**顶层 `config/*.json` 历史 `v4.2` / `C7` / `MA` / `ETH` 基准配置保持严格冻结与向后兼容（`StrategyParams(extra="forbid")` 强校验，通过 `poly-mm doctor` 一次性体检）。

---

## 快速开始与 CLI

### 环境安装

需要 **Python 3.15** 与 [`uv`](https://docs.astral.sh/uv/)（Linux 生产机需预装 `build-essential` 供 `ckzg` 编译）：

```bash
uv sync --dev
```

如需运行**实盘 CLOB 下单**，参考 `.env.example` 配置环境变量（`POLYMARKET_PRIVATE_KEY`、`POLYMARKET_API_KEY`、`POLYMARKET_API_SECRET`、`POLYMARKET_PASSPHRASE`、`POLYMARKET_FUNDER`、`POLYMARKET_SIGNATURE_TYPE`、`POLYMARKET_RELAYER_API_KEY`、`POLYMARKET_RELAYER_API_KEY_ADDRESS`、`DEPLOY_REGION`，可选 `TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID`）。**不再需要任何 Binance 凭据或代理。**

### CLI 常用命令（`poly-mm`）

```bash
# 1. 环境版本与全部 17 份冻结配置 + 原生客户端体检
uv run poly-mm version
uv run poly-mm doctor

# 2. 离线校验多周期零 Binance 实盘清单（--dry-run 零下单）
uv run poly-mm service \
  --manifest config/research/live_service_btc_multi.json \
  --dry-run

# 3. 启动生产多周期零 Binance 实盘服务（SQLite WAL + TG 监控）
uv run poly-mm service \
  --manifest config/research/live_service_btc_multi.json \
  --log-level INFO

# 4. 单策略实盘 / 零私钥模拟盘（默认 100% Polymarket-Native；历史 Binance 策略可显式传 --binance-feed）
uv run poly-mm live --config config/research/btc_15m_pure_poly_live.json --dry-run
uv run poly-mm paper --config config/research/btc_15m_pure_poly_live.json --periods 3

# 5. 运行零 Binance 0s→5s 延迟免疫因果回测实验室
uv run python scripts/zero_binance_backtest.py
uv run python scripts/btc5m_zero_binance_lab.py
uv run python scripts/btc5m_whale_ablation.py

# 6. 测试无 Gas 批量 Merge Worker（默认 dry-run）
uv run poly-mm test-merge --condition-id 0xabc --shares 10 --dry-run
```

### 验证与测试

```bash
uv run ruff check src tests
uv run pytest -q
```

当前测试套件覆盖 **288 项确定性测试**（`PurePolyStateMachine` Maker/FAK/脱敏防线、零 Binance 运行时与无现货结算、多策略 `condition_id` 路由与本金隔离、Buffett-Kelly 动态复利与 HWM 守卫、Merge/Redeem 防抖宽限、历史 `v4.2/C6/C7/v5/MTF` 回归及端到端回测）。

---

## 生产运维与欧洲合规部署指南

### 1. 2026 Polymarket 欧洲机房实测与 Geoblock 避坑

实盘部署前**务必先校验 `https://polymarket.com/api/geoblock` 返回 `{"blocked":false}`**（零 Binance 架构下不再依赖任何 Binance API 连通性）：

| 区域 | Polymarket Geoblock | CLOB `/time` 热 RTT | Relayer v2 RTT | 部署结论 |
| :--- | :---: | :---: | :---: | :--- |
| **GCP `europe-west6`（瑞士苏黎世 `CH`）** | **`blocked: false`** | **~29 ms** | **~29 ms** | **当前生产主力（低延迟 + 全合规直连）** |
| **GCP `europe-north2`（瑞典斯德哥尔摩 `SE`）** | **`blocked: false`** | ~41 ms | ~41 ms | 推荐备选（全合规直连） |
| GCP `europe-west4`（荷兰 `NL`） | **`blocked: true`** | ~27 ms | ~32 ms | **不推荐**（KSA 监管限制） |
| 英国 / 德国 / 法国 / 比利时 / 意大利 / 波兰 | **`blocked: true` (Web+API)** | — | — | **严禁部署**（Close-Only 拒开新仓） |

### 2. Linux systemd 安全发版守则

- **托管 Python 路径避开 `/home`**：在启用 `ProtectHome=yes` 的最小权限 systemd 单元（独立 `polymm:polymm` 用户）下，使用 `UV_PYTHON_INSTALL_DIR=/opt/poly-mm/python UV_PYTHON_PREFERENCE=only-managed uv sync --frozen --no-dev` 安装托管解释器。
- **严禁同私钥双开 & 严禁持仓重启**：发版重启 `poly-mm.service` 前，必须通过 `journalctl` 确认 `AccountState` 中 `locked=0.000000 pUSD`（全策略空仓、无在途挂单与 Merge）；先执行 `poly-mm service --manifest ... --dry-run` 确认接线零报错后再 `systemctl restart`。
- **旁路模拟盘已退役**：`poly-mm-eth-paper.service` 已停机并 `disable`，释放全机 CPU 与内存专注 BTC 三周期零 Binance 实盘。

---

## 第一性原理研究文档库

| 文档路径 | 核心内容 |
| :--- | :--- |
| [`docs/pure_poly_production_architecture.md`](docs/pure_poly_production_architecture.md) | **Pure-Poly 零 Binance 生产架构与运维总览** — 三周期配置、延迟免疫门控、发版/巡检手册与退役项清单 |
| [`docs/research/zero_binance_first_principles_audit.md`](docs/research/zero_binance_first_principles_audit.md) | **零 Binance 第一性原理审计总报告** — `16:00 BJ` 实盘延迟取证、`0s→5s` 正交 OOS 压测与 `BTC 15m` 冠军高原证明 |
| [`docs/research/btc5m_zero_binance_breakthrough.md`](docs/research/btc5m_zero_binance_breakthrough.md) | **BTC 5m 零 Binance 破局实验报告** — 400 窗口 × 5,472 配置 × 6 延迟全扫，`A3` Capped-FAK 与 `A4` 15m 对齐 4/4 时段全胜证明 |
| [`docs/research/btc5m_whale_first_principles_blueprint.md`](docs/research/btc5m_whale_first_principles_blueprint.md) | **三巨头链上拆解与 494w 统一延迟消融蓝图** — 揭露旧回测合成盘口高估，量化 `[0.85, 0.96]` 普适强势尾 Alpha 与 L2 队列效应 |
| [`docs/research/btc5m_docs_and_pre1600_autopsy.md`](docs/research/btc5m_docs_and_pre1600_autopsy.md) | **BTC 5m 历史考古与 `16:00 BJ` 前后实盘尸检** — 20 份历史研究综合与 237 实盘窗口分项盈亏逐笔对账 |
| [`docs/research/c7_live_hardening_and_deployment.md`](docs/research/c7_live_hardening_and_deployment.md) | **`C7` 实盘加固与部署总报告** *(历史里程碑)* — `v4.2 → C7` 420w 因果基准、`FIX-1..4` / `M3-BUG-1..4` / `QueryAccount` 复盘 |
| [`docs/research/fp_00_master_synthesis.md`](docs/research/fp_00_master_synthesis.md) | **第一性原理总报告** — 汇总三巨头集群链上发现（`fp_01` 多钱包拓扑、`fp_02` 440 笔 Mint-Match 微结构、`fp_03` Vega 倒挂与希腊曲面） |
| [`docs/research/whale_fit_backtest_report.md`](docs/research/whale_fit_backtest_report.md) | **18.25h 真实数据回放与 IS/OOS 报告** *(历史基准)* — `v2 → v4.1` 演化与消融 |
| [`docs/research/mtf_sniper_strategy.md`](docs/research/mtf_sniper_strategy.md) / [`btc_5m_v5_step1_ablation.md`](docs/research/btc_5m_v5_step1_ablation.md) | **MTF 狙击与 v5 消融归档** — 多周期趋势狙击与盘口微结构消融实验记录 |
| [`docs/mo_money_almach_bosona_research.md`](docs/mo_money_almach_bosona_research.md) / [`strategy_alignment_gap_analysis.md`](docs/strategy_alignment_gap_analysis.md) / [`nautilus_2_api_surface.md`](docs/nautilus_2_api_surface.md) | **基础逆向与框架参考** — 三钱包初筛、Chainlink 60s TWAP 结算对齐与 NautilusTrader 2.0 PyO3 API 备忘 |

---

## 仓库目录结构

```text
.
├── config/                                 # 17 份冻结历史基准配置（v4.2 / C7 / MA / ETH，向后兼容）
│   └── research/                           # 生产多周期清单与 Pure-Poly 零 Binance 策略配置
│       ├── live_service_btc_multi.json     #   三周期主力清单（Pure-15m + Pure-5m-FAK + Pure-1h）
│       ├── btc_15m_pure_poly_live.json     #   BTC 15m 粘性 Maker 冠军配置
│       ├── btc_5m_pure_taker_canary.json   #   BTC 5m Capped-FAK Taker 微仓灰度配置
│       └── btc_1h_pure_poly_canary.json    #   BTC 1h 无量纲 Maker 金丝雀配置
├── docs/
│   ├── pure_poly_production_architecture.md # 零 Binance Pure-Poly 生产架构与运维手册
│   ├── research/                           # 第一性原理专著（fp_00..03）、零 Binance 审计与 BTC 5m 破局研究报告
│   ├── mo_money_almach_bosona_research.md
│   ├── strategy_alignment_gap_analysis.md
│   └── nautilus_2_api_surface.md
├── scripts/
│   ├── zero_binance_backtest.py            # 100% 零 Binance 多日 OOS + 0s→5s 延迟全扫引擎
│   ├── btc5m_zero_binance_lab.py           # BTC 5m 400w × 5,472 配置延迟免疫实验室
│   ├── btc5m_whale_ablation.py             # 494w 真实 L2 盘口统一延迟消融与鲸鱼拆解脚本
│   ├── patrol_report.py / latency_probe.py # 实盘巡检报表与 CLOB 延迟探针
│   └── whale_fit_backtest.py               # 历史 18.25h 因果回放脚本
├── src/poly_mm/
│   ├── pure_mm.py                          # 核心：100% 零 Binance PurePolyStateMachine（Maker + Capped-FAK）
│   ├── service.py                          # 核心：MultiStrategyLiveService（单进程多策略 cid 路由编排）
│   ├── strategy.py                         # NautilusTrader 2.0 BuyOnlyFavoriteMMStrategy（默认零 Binance + QueryAccount）
│   ├── node.py                             # LiveNodeBuilder（默认 include_binance_client=False）、Sandbox 与体检
│   ├── config.py                           # Pydantic v2 StrategyParams(extra="forbid") 与 PurePolyParams
│   ├── sizing.py                           # Buffett-Kelly 动态复利（回撤刹车、权益阶梯与 HWM 守卫）
│   ├── merge_worker.py                     # 异步无 Gas BatchMergeRedeemWorker（cid 防抖合并 + 宽限赎回）
│   ├── storage.py                          # 非阻塞 SQLite WAL 持久化（支持 strategy_id 隔离与无现货字段）
│   ├── telegram.py                         # 非阻塞 Telegram 生命周期/成交/结算/30m 汇总告警器
│   ├── paper.py / backtest.py / cli.py     # 原生 Sandbox 模拟盘、BacktestEngine 与 Typer CLI
│   └── state_machine.py / pricing.py / ... # 历史 v4.2/C7/v5/MTF 状态机与模块（向后兼容保留）
└── tests/                                  # 288 项确定性单测与集成测试
    ├── test_pure_mm.py                     # PurePolyStateMachine Maker/FAK/脱敏/止损完整单测
    ├── test_zero_binance_runtime.py        # 零 Binance 默认接线、无现货结算与存储/TG 空值鲁棒性测试
    ├── test_service_orchestration.py       # 多周期服务清单、cid 路由与隔离验证
    └── ...                                 # 复利、Merge、QueryAccount、C6/C7/v5/MTF 与端到端回归测试
```

---

> **免责声明**：本项目仅供量化研究与系统工程实践使用。预测市场具有显著本金亏损风险，实盘上线前务必完成 `poly-mm doctor`、`--dry-run`、多日 OOS `0s → 5s` 延迟免疫压测与充分的微仓验证。
