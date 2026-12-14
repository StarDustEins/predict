> **归档说明 · 2026-12-14**
> EU6 上的本项目服务已下线。下文保留历史运行说明，实盘配置仅供复盘。研究数据、模型权重、本地依赖、密钥和生产账本未随归档提交。
> 关停前运行 `python -m pytest -q tests`，755 项通过，88 项跳过，17 项失败。失败覆盖状态机接口、策略清单、节点初始化、推送和 Web 等测试。

<div align="center">

# `poly-mm`

**基于 NautilusTrader 2.0 的 Polymarket 多周期纯买单做市、尾盘 TWAP 收割与量化研究框架**

基于 **NautilusTrader 2.0** · **Python 3.15** · **`uv`** · **`StrategyRegistry` 模块化策略体系** · **`ParquetDataCatalog` & DB 持久化** · **`PortfolioAnalyzer` + `nautilus_trader[visualization]` 默认可视化**

[![Version: v1.0.0](https://img.shields.io/badge/version-v1.0.0-06B6D4)](pyproject.toml)
[![Python 3.15](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)](.python-version)
[![Next.js + shadcn/ui](https://img.shields.io/badge/console-Next.js%20%2B%20shadcn%2Fui-0F172A?logo=nextdotjs&logoColor=white)](web/)
[![NautilusTrader 2.0](https://img.shields.io/badge/NautilusTrader-2.0.0rc10-0F172A)](pyproject.toml)
[![Visualization: Plotly+Kaleido](https://img.shields.io/badge/visualization-nautilus__trader%5Bvisualization%5D-6366F1)](pyproject.toml)
[![包管理: uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)](pyproject.toml)
[![执行模式: 100% Buy-Only](https://img.shields.io/badge/execution-100%25%20Buy--Only%20(0%20SELL)-16A34A)](#统一单服务生产策略矩阵)
[![测试通过](https://img.shields.io/badge/tests-414%20passed-22C55E)](#验证与测试)

[系统架构](#系统架构总览) · [NautilusTrader 2.0 框架能力](#nautilustrader-20-核心框架能力) · [生产 9 策略矩阵](#统一单服务生产策略矩阵) · [快速开始与 CLI](#快速开始与-cli) · [生产运维与欧洲部署](#生产运维与欧洲合规部署指南) · [研究文档库](#第一性原理研究文档库) · [目录结构](#仓库目录结构)

</div>

---

## 核心定位与设计原则

`poly-mm` 是围绕 **[NautilusTrader 2.0](https://nautilustrader.io)** 构建的 Polymarket Crypto Up/Down（`5m / 15m / 1h / 4h`）量化交易与研究框架，融合第一性原理链上微结构研究与生产级系统工程：

- **深度拥抱 NautilusTrader 2.0 框架**：
  - **独立策略类与注册中心（`StrategyRegistry`）**：全部 6 套策略均拆分为独立的 `nautilus_trader.trading.Strategy` 子类，统一通过 `default_registry()` 管理，支持原生 `ImportableStrategyConfig`、单进程多策略实盘、同进程 Shadow Paper 模拟盘与回测无缝复用。
  - **原生数据目录与数据库支持**：内置 `PolymarketParquetCatalog`（将实盘 SQLite `market_tape` 一键转为原生 `BinaryOption`/`CurrencyPair`/`QuoteTick` 写入 `ParquetDataCatalog`），并支持通过 `ServiceManifest` 或环境变量配置原生 `CacheConfig`、`PostgresCacheConfig`、`RedisCacheConfig`、`RedisMessageBusConfig` 与 `StreamingConfig`（Feather → Parquet 自动晋升）。
  - **框架级回测、指标与默认可视化**：回测统一跑在原生 `BacktestEngine`，指标由 `nautilus_trader.analysis.PortfolioAnalyzer` 计算（Sharpe、Sortino、Calmar、MaxDrawdown、WinRate、ProfitFactor、Expectancy 等），默认安装并使用 **`nautilus_trader[visualization]`**（Plotly 交互式 HTML + Kaleido PNG Tearsheet）输出可视化报告。
- **按周期微结构分治 + 100% 纯买单（Buy-Only）**：
  - 绝不提交任何 `SELL` 卖单；所有止盈锁仓均通过买入对手侧 Token，再由无 Gas `BatchMergeRedeemWorker` 批量 `MERGE / REDEEM` 回笼 `$1.00` 抵押品。
  - **短/中周期主力零外部喂价**（`Pure-15m-FLB`、`Pure-5m-L1+L0` 100% Zero-Binance 延迟免疫）；**长周期与尾盘结构性策略**（`HAR-MR-1h`、`TWAP-Endgame 15m/1h/4h`）按需共享单路 Binance BTC 现货流，锚定 Chainlink 60s TWAP 结算数学结构。

> 完整模块化架构文档见 [`docs/architecture.md`](docs/architecture.md)；零 Binance 生产演进与运维细则见 [`docs/pure_poly_production_architecture.md`](docs/pure_poly_production_architecture.md)。

---

## 系统架构总览

```mermaid
flowchart LR
    subgraph Feeds["市场数据源（按策略按需隔离）"]
        PM["Polymarket CLOB WS + Gamma Series<br/>BTC 5m(10684) / 15m(10192) / 1h(10114) / 4h(10331)<br/>ETH 5m(10683) / SOL 5m(10686)"]
        BN["Binance Spot Feed (按槽位开启)<br/>仅供给 HAR-MR-1h / TWAP-Endgame / PreOpen-MR"]
    end

    subgraph NT["NautilusTrader 2.0 核心引擎 (LiveNode / BacktestEngine)"]
        REG["StrategyRegistry (src/poly_mm/strategies/)<br/>6 个独立 Strategy 子类 + Shadow Paper 包装"]
        DB["NautilusPersistenceBundle (src/poly_mm/data/)<br/>CacheConfig · Postgres/Redis · StreamingConfig · ParquetDataCatalog"]
    end

    subgraph Exec["实盘执行、资金回笼与交互运维 (src/poly_mm/live/)"]
        LIVE["Polymarket Exec Client (Post-Only GTC / Capped IOC)"]
        MRG["BatchMergeRedeemWorker (cid 路由防抖 Merge / 宽限 Redeem)"]
        TG["TradeStore (SQLite WAL) + TelegramNotifier + CommandPoller<br/>(/summary · /paper · /status · /help)"]
    end

    subgraph Ana["回测分析与默认可视化 (src/poly_mm/analytics/)"]
        MET["PortfolioAnalyzer 原生统计指标<br/>(Sharpe · Sortino · Calmar · MaxDD · WinRate · PF · Expectancy)"]
        VIZ["nautilus_trader[visualization]<br/>交互式 Plotly HTML / Kaleido PNG Tearsheet"]
    end

    PM & BN --> REG
    REG <--> DB
    REG --> LIVE & MRG
    LIVE & MRG --> TG
    DB --> MET --> VIZ
```

---

## NautilusTrader 2.0 核心框架能力

### 1. 策略体系与 `StrategyRegistry`（[`src/poly_mm/strategies/`](src/poly_mm/strategies/)）

每个策略都是继承自 [`BasePolymarketStrategy`](src/poly_mm/strategies/base.py)（`nautilus_trader.trading.Strategy`）的独立子类，通过 [`StrategyRegistry`](src/poly_mm/strategies/registry.py) 统一注册与实例化：

| `strategy_type` | Strategy 子类 | 外部现货流 | 核心机制 |
| :--- | :--- | :---: | :--- |
| `pure_poly` | `PurePolyStrategy` | **Zero-Binance** | 15m/1h 粘性 Maker / 5m 两段式 `L1+L0` Capped-FAK + 尾端 `TP_LOCK @ 0.04` |
| `twap_endgame` | `TwapEndgameStrategy` | Binance BTC | 15m/1h/4h 大周期尾盘 60s TWAP 方差坍缩收割 + 6bp 基差双防线 + 毫秒撤单 |
| `convex_ask495` | `ConvexAsk495Strategy` | Binance BTC | BTC 15m 反转纸盘，触发卖价最高 0.495，10 秒反弹至少 3.5 bp，最低扣费预期优势 0.06。[配置](config/research/btc_15m_convex_ask495_paper.json) · [纸盘清单](config/research/paper_service_convex495.json) |
| `btc_1h_har_mr` | `HarMr1hStrategy` | Binance BTC | 1h HAR-Parkinson 波动率 + Merton 厚尾 + 盘前均值回归（无锁利纯持有） |
| `btc_5m_preopen_mr` | `PreOpenMr5mStrategy` | Binance BTC | 场前 `-70s..-65s` 4 因子均值回归影盘 + 模块 B `-45s..0s` TWAP 半锁定探针 |
| `mtf_sniper` | `MtfSniperStrategy` | Binance | 多周期趋势 + 结算倒计时双轨狙击（归档对照） |
| `favorite_mm` | `FavoriteMMStrategy` | Binance | 历史 v4.2/C7 优势侧做市基准（向后兼容） |

新增策略只需在 `src/poly_mm/strategies/<new_name>/strategy.py` 继承 `BasePolymarketStrategy` 并覆写 `_build_window_state_machine()`，再调用 `register_strategy()`，即可零侵入获得实盘、同进程 Shadow Paper、回测与可视化全套能力。

### 2. 数据记录、`ParquetDataCatalog` 与数据库支持（[`src/poly_mm/data/`](src/poly_mm/data/)）

- **原生 `ParquetDataCatalog`（[`catalog.py`](src/poly_mm/data/catalog.py)）**：`PolymarketParquetCatalog` 支持将实盘 SQLite `market_tape`（或回测窗口）直接转换为 NautilusTrader 原生 `BinaryOption`、`CurrencyPair` 与 `QuoteTick` 写入 Parquet 数据目录，并供 `BacktestEngine` 直接回放。
- **数据库与流式配置（[`database.py`](src/poly_mm/data/database.py)）**：
  - 默认零依赖内存缓存 + SQLite WAL `TradeStore`（适合单机轻量部署）。
  - 支持在 `ServiceManifest`（`database` / `streaming` 字段）或通过环境变量一键启用 **PostgreSQL / Redis** 缓存与 **Feather → Parquet** 流式记录：
    - `NAUTILUS_CACHE_BACKEND=memory|postgres|redis`
    - `NAUTILUS_DB_HOST` / `NAUTILUS_DB_PORT` / `NAUTILUS_DB_USER` / `NAUTILUS_DB_PASSWORD` / `NAUTILUS_DB_NAME` / `NAUTILUS_DB_SSL`
    - `NAUTILUS_STREAM_ENABLED=true` / `NAUTILUS_STREAM_WRITER_PATH` / `NAUTILUS_CATALOG_PATH`

### 3. 框架回测、指标与默认可视化（[`src/poly_mm/analytics/`](src/poly_mm/analytics/)）

- 已将 **`nautilus-trader[visualization]>=2.0.0rc10`**（`plotly`、`pandas`、`kaleido`、`simplejson`）纳入 [`pyproject.toml`](pyproject.toml) 默认依赖。
- [`metrics.py`](src/poly_mm/analytics/metrics.py) 使用 `nautilus_trader.analysis.PortfolioAnalyzer` 计算完整标准统计（`SharpeRatio`、`SortinoRatio`、`CalmarRatio`、`MaxDrawdown`、`WinRate`、`ProfitFactor`、`Expectancy`、`AvgWinner`、`AvgLoser`、`ReturnsVolatility`、`RiskReturnRatio`），并原生兼容 Polymarket 二元期权到期结算收益序列。
- [`visualization.py`](src/poly_mm/analytics/visualization.py) 默认调用 `nautilus_trader.analysis.tearsheet` 输出交互式 Plotly HTML（或 `.png` 静态图）Tearsheet。

---

## 统一单服务生产策略矩阵

当前线上生产主清单 [`config/research/live_service_btc_hybrid_1h_har.json`](config/research/live_service_btc_hybrid_1h_har.json) 在**单个 `poly-mm.service` 进程**内协同托管 **6 路实盘 + 3 路同进程模拟纸盘**（纸盘硬隔离零实盘下单、零实时 TG 噪音，仅纳入周期汇总与 `/paper` 查询）：

### 1. 实盘策略（6 路，总分配 `$86.00`）

| 策略 ID / 显示名 | 市场 | 配置文件 | 预算 / 仓位 | 喂价 | 核心策略逻辑 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`POLY-PURE-BTC15M`** (`Pure-15m-FLB`) | BTC 15m | [`btc_15m_pure_poly_live.json`](config/research/btc_15m_pure_poly_live.json) | `$36` · 动态 `30%` | Zero-Binance | 15m 主力 FLB，盘口原生延迟免疫 |
| **`POLY-PURE-BTC5M-L1`** (`Pure-5m-L1+L0`) | BTC 5m | [`btc_5m_pure_taker_canary.json`](config/research/btc_5m_pure_taker_canary.json) | `$14` · `5+5 sh` | Zero-Binance | 两段式突破：`L1 [0.75,0.85]` 早段降本 + `L0 [0.88,0.96]` 确认，`TP<=0.04`（460w `5/5` 全正，R:R `1:16 → 1:6.1`） |
| **`POLY-HAR-BTC60M`** (`HAR-MR-1h`) | BTC 1h | [`btc_1h_har_mr_taker.json`](config/research/btc_1h_har_mr_taker.json) | `$18` · 动态 `40%` | Binance BTC | HAR-Parkinson + 盘前均值回归，`tp_lock=false` 纯持有 |
| **`POLY-TWAP-END-15M`** (`TWAP-Endgame-15m`) | BTC 15m | [`btc_15m_twap_endgame_live.json`](config/research/btc_15m_twap_endgame_live.json) | `$6` · `5 sh` | Binance BTC | 尾盘最后 **3 分钟**（`180s`）60s TWAP 收割，`z>=3.0`，`6+2bp` 基差防线 |
| **`POLY-TWAP-END-1H`** (`TWAP-Endgame-1h`) | BTC 1h | [`btc_1h_twap_endgame_live.json`](config/research/btc_1h_twap_endgame_live.json) | `$6` · `5 sh` | Binance BTC | 尾盘最后 **10 分钟**（`600s`）60s TWAP 收割（2 年 17,592 场 `0.000%` 爆仓） |
| **`POLY-TWAP-END-4H`** (`TWAP-Endgame-4h`) | BTC 4h | [`btc_4h_twap_endgame_live.json`](config/research/btc_4h_twap_endgame_live.json) | `$6` · `5 sh` | Binance BTC | 尾盘最后 **30 分钟**（`1800s`）60s TWAP 收割（`series=10331`，2 年 4,397 场 `0.000%` 爆仓） |

### 2. 同进程模拟纸盘（3 路，仅周期汇报）

| 策略 ID / 显示名 | 市场 | 配置文件 | 说明 |
| :--- | :---: | :--- | :--- |
| **`POLY-PAPER-BTC5M-PREOPEN`** (`PreOpen-5m-MR`) | BTC 5m | [`btc_5m_preopen_mr_paper.json`](config/research/btc_5m_preopen_mr_paper.json) | 场前 `-70s..-65s` 4 因子均值回归 Pure Hold + 自动采集 `-90s / -70s / -45s / -30s / -15s / -5s / 0s` 盘口与 TWAP 半锁定实测探针 |
| **`POLY-PAPER-ETH5M`** (`ETH-5m-Paper`) | ETH 5m | [`eth_5m_pure_taker_paper.json`](config/research/eth_5m_pure_taker_paper.json) | Zero-Binance ETH 5m 影盘对照（`series=10683`） |
| **`POLY-PAPER-SOL5M`** (`SOL-5m-Paper`) | SOL 5m | [`sol_5m_pure_taker_paper.json`](config/research/sol_5m_pure_taker_paper.json) | Zero-Binance SOL 5m 影盘对照（`series=10686`） |

> 另保留纯 Zero-Binance 精简清单 [`config/research/live_service_btc_multi.json`](config/research/live_service_btc_multi.json) 以及 **17 份冻结顶层归档配置**（`config/*.json`）保持 100% 向后兼容。

---

## 快速开始与 CLI

### 环境安装

需要 **Python 3.15** 与 [`uv`](https://docs.astral.sh/uv/)（Linux 生产机需预装 `build-essential` 供 `ckzg` 编译）：

```bash
uv sync --dev
```

实盘环境变量参考 `.env.example`（`POLYMARKET_PRIVATE_KEY`、`POLYMARKET_API_KEY`、`POLYMARKET_API_SECRET`、`POLYMARKET_PASSPHRASE`、`POLYMARKET_FUNDER`、`POLYMARKET_SIGNATURE_TYPE`、`POLYMARKET_RELAYER_API_KEY`、`POLYMARKET_RELAYER_API_KEY_ADDRESS`、`DEPLOY_REGION`，可选 `TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID` 及 `NAUTILUS_CACHE_BACKEND` / `NAUTILUS_DB_*`）。

### CLI 常用命令（`poly-mm`）

```bash
# 0. 一键启动全部策略（默认加载 9 策略统一清单：6 实盘 + 3 同进程纸盘）
uv run poly-mm start                         # 一键实盘启动全部策略
uv run poly-mm start --dry-run               # 离线全量预检（零下单）
uv run poly-mm start --paper                 # 全部策略切入模拟纸盘模式（零私钥）
./scripts/start_all.sh                       # 带预检的一键启动脚本（支持 --dry-run / --paper / --systemd）

# 1. 运行时体检与策略注册表查看
uv run poly-mm version
uv run poly-mm doctor
uv run poly-mm strategies

# 2. 原生数据目录：将实盘 SQLite market_tape 导入 NautilusTrader ParquetDataCatalog
uv run poly-mm catalog-ingest \
  --db /var/lib/poly-mm/trades.db \
  --catalog data/catalog \
  --symbol BTC --interval-mins 5

# 3. 框架级回测 + PortfolioAnalyzer 指标 + 默认 nautilus_trader[visualization] Tearsheet
uv run poly-mm visualize \
  --config config/research/btc_5m_pure_taker_canary.json \
  --windows 16 \
  --output data/reports/pure5m_tearsheet.html

uv run poly-mm backtest \
  --config config/research/btc_15m_twap_endgame_live.json \
  --catalog data/catalog \
  --tearsheet data/reports/twap15m_tearsheet.html

# 4. 统一单服务校验与启动（6 实盘 + 3 同进程纸盘 + TG 交互指令 /summary /paper /status /help）
uv run poly-mm service --manifest config/research/live_service_btc_hybrid_1h_har.json --dry-run
uv run poly-mm service --manifest config/research/live_service_btc_hybrid_1h_har.json --log-level INFO

# 5. 预览或手动推送美化版周期汇总卡片
uv run poly-mm tg-summary --manifest config/research/live_service_btc_hybrid_1h_har.json --no-send

# 6. 单策略实盘 / 模拟盘 / Merge Worker 演练
uv run poly-mm live --config config/research/btc_15m_pure_poly_live.json --dry-run
uv run poly-mm paper --config config/research/btc_15m_pure_poly_live.json --periods 3
uv run poly-mm test-merge --condition-id 0xabc --shares 10 --dry-run

# 7. v1.0 Next.js + shadcn/ui 量化控制台（FastAPI 后端 + Next.js 前端）
uv run poly-mm web --host 127.0.0.1 --port 8000     # 启动 FastAPI API（/api/* + /docs）
cd web && pnpm install && pnpm dev                  # 开发模式：http://127.0.0.1:3000
# 生产模式：POLY_MM_API_URL=http://127.0.0.1:8000 pnpm build && pnpm start
```

### Web 量化控制台（v1.0 · [`web/`](web/) + [`src/poly_mm/api/`](src/poly_mm/api/)）

基于 **Next.js 15 App Router · TypeScript · Tailwind CSS v4 · shadcn/ui · Recharts** 构建的极简科技感量化监控与风控终端，内置动态运行时 API 代理（`/api/[...path]`）、暗/亮主题切换、自动轮询与真实 SQLite WAL / Demo 账本数据源标识：

- **Overview (`/`)**：累计净盈亏与胜率/盈亏比/Maker 占比 KPI 卡片、交互式累计收益曲线（`ALL / LIVE / PAPER`）、9 策略实盘与影盘矩阵、近期结算窗口与实时在途检查点。
- **Strategies (`/strategies`)**：全策略检索与 `Zero-Binance / Binance BTC` 喂价筛选、侧滑策略诊断抽屉（单策略收益曲线、最近成交/结算与完整配置参数）。
- **Risk Engine (`/risk`)**：动态资金池分配对比图（`Base % vs Dynamic %`）、三级风控档位矩阵（`PROFIT / WARMUP / SMALL_LOSS / DEMOTED_PAPER`）、交互式降级纸盘 / 恢复观察期操作与风控审计日志。
- **Ledger (`/trades`)**：可筛选分页的结算窗口账本、逐笔成交明细（`MAKER / TAKER`、`100% Buy-Only`）与在途检查点。
- **Operations (`/ops`)**：主机 CPU/RAM/磁盘与 SQLite WAL 健康面板、一键触发多节点实时延迟测速、每日 `06:00` 自动化运维记录与 Tearsheet 报告入口。

### 验证与测试

```bash
uv run ruff check src tests
uv run pytest -q
cd web && npx tsc --noEmit && pnpm lint && pnpm build
```

当前测试套件覆盖 **414 项确定性测试**（含 `tests/test_web_api.py` 全量 FastAPI 控制台端到端测试），包括：
- `tests/test_nt_strategy_registry.py`（25 项）：6 套独立 NautilusTrader `Strategy` 子类、`StrategyRegistry`、自定义第三方注册、`ImportableStrategyConfig` 与 `BacktestEngine` 端到端测试；
- `tests/test_nt_data_catalog_db.py`（12 项）：`ParquetDataCatalog` 读写与 SQLite `market_tape` 导入、`PostgresCacheConfig` / `RedisCacheConfig` / `StreamingConfig` 组装测试；
- `tests/test_nt_analytics_viz.py`（6 项）：`PortfolioAnalyzer` 指标计算、Plotly HTML 与 Kaleido PNG Tearsheet 端到端生成；
- 其余 337 项覆盖 `PurePolyStateMachine`（含 `L1+L0`）、`TwapEndgameStateMachine`、`PreOpenMr5mStateMachine`、`PreOpenTwapSemiLockAnalyzer`、`Btc1hHarMrStateMachine`、多策略路由、TG 指令线程安全与历史回归。

---

## 生产运维与欧洲合规部署指南

### 1. Polymarket 欧洲机房实测与 Geoblock 避坑

部署前务必校验 `https://polymarket.com/api/geoblock` 返回 `{"blocked":false}`：

| 区域 | Polymarket Geoblock | CLOB `/time` 热 RTT | Relayer v2 RTT | 部署结论 |
| :--- | :---: | :---: | :---: | :--- |
| **GCP `europe-west6`（瑞士苏黎世 `CH`）** | **`blocked: false`** | **~29 ms** | **~29 ms** | **当前生产主力（低延迟 + 全合规直连）** |
| **GCP `europe-north2`（瑞典斯德哥尔摩 `SE`）** | **`blocked: false`** | ~41 ms | ~41 ms | 推荐备选（全合规直连） |
| GCP `europe-west4`（荷兰 `NL`） | **`blocked: true`** | ~27 ms | ~32 ms | **不推荐**（KSA 监管限制） |
| 英国 / 德国 / 法国 / 比利时 / 意大利 / 波兰 | **`blocked: true` (Web+API)** | — | — | **严禁部署**（Close-Only 拒开新仓） |

### 2. Linux systemd 安全发版守则

- **托管 Python 路径避开 `/home`**：在启用 `ProtectHome=yes` 的最小权限 systemd 单元（`polymm:polymm`）下，使用 `UV_PYTHON_INSTALL_DIR=/opt/poly-mm/python UV_PYTHON_PREFERENCE=only-managed uv sync --frozen --no-dev` 安装解释器与依赖。
- **严禁同私钥双开 & 严禁持仓重启**：重启 `poly-mm.service` 前必须确认 `journalctl` 最新 `AccountState` 中 `locked=0.000000 pUSD` 且无未结算在途仓位；先跑 `poly-mm service --manifest ... --dry-run` 验证通过后再 `systemctl restart`。
- **TG 交互指令**：线上服务内置 `TelegramCommandPoller`，直接给 Bot 发送 `/summary`（汇总）、`/paper`（纸盘）、`/status`（运行状态）或 `/help` 即可实时查询（严格保证 PyO3 策略读取在主事件循环线程执行）。

---

## 第一性原理研究文档库

| 文档路径 | 核心内容 |
| :--- | :--- |
| [`docs/architecture.md`](docs/architecture.md) | **NautilusTrader 2.0 模块化框架架构文档** — 目录分层、`StrategyRegistry`、`ParquetDataCatalog`/DB 配置与默认 Tearsheet 用法 |
| [`docs/pure_poly_production_architecture.md`](docs/pure_poly_production_architecture.md) | **Pure-Poly 生产架构与运维总览** — 延迟免疫门控、多周期服务运维与发版手册 |
| [`docs/research/twap_endgame_report.md`](docs/research/twap_endgame_report.md) | **模块 A：尾盘 60s TWAP 方差坍缩审计** — 433w 5m + 225w 15m + 2 年期基差冲击压测与零爆仓双防线证明 |
| [`docs/research/twap_preopen_upgrade_report.md`](docs/research/twap_preopen_upgrade_report.md) | **模块 B：盘前 `-45s..-5s` TWAP 半锁定与策略升级审计** — 破解 Bonereaper 盘前 `+4.12%` 悖论，给出 3 项升级的严格 KEEP/REJECT 裁定 |
| [`docs/research/btc5m_lowcost_timing_report.md`](docs/research/btc5m_lowcost_timing_report.md) | **BTC 5m 低成本进场时机实验（460w）** — 推导出 `Pure-5m-L1+L0` 两段式突破方案（R:R `1:16 → 1:6.1`，5/5 全正） |
| [`docs/research/btc5m_preopen_edge_report.md`](docs/research/btc5m_preopen_edge_report.md) | **BTC 5m 场前 Alpha 审计（211k 窗口）** — 证明 `t_rel <= -65s` 盘前 4 因子均值回归（OOS Sharpe `+9.98`） |
| [`docs/research/btc5m_spot_timing_report.md`](docs/research/btc5m_spot_timing_report.md) | **BTC 5m 现货公允定价实验室** — HAR-Parkinson + 60s TWAP + Merton 跳跃定价与盘口效率对比 |
| [`docs/research/zero_binance_first_principles_audit.md`](docs/research/zero_binance_first_principles_audit.md) | **零 Binance 第一性原理审计总报告** — `0s→5s` 正交 OOS 压测与 `BTC 15m` 冠军高原证明 |
| [`docs/research/btc5m_zero_binance_breakthrough.md`](docs/research/btc5m_zero_binance_breakthrough.md) / [`btc5m_whale_first_principles_blueprint.md`](docs/research/btc5m_whale_first_principles_blueprint.md) | **BTC 5m 零 Binance 破局与三巨头链上拆解** — 5,472 配置全扫与 494w L2 队列消融 |
| [`docs/research/fp_00_master_synthesis.md`](docs/research/fp_00_master_synthesis.md) / [`c7_live_hardening_and_deployment.md`](docs/research/c7_live_hardening_and_deployment.md) | **历史里程碑与第一性原理总报告** — 三巨头集群链上取证（`fp_00..03`）与 `C7` 实盘加固复盘 |

---

## 仓库目录结构

```text
.
├── config/                                      # 17 份冻结历史基准配置（向后兼容）
│   └── research/                                # 生产清单与当前各策略配置
│       ├── live_service_btc_hybrid_1h_har.json  #   生产 9 策略统一清单（6 实盘 + 3 同进程纸盘）
│       ├── live_service_btc_multi.json          #   精简 3 策略 Zero-Binance 清单
│       ├── btc_15m_pure_poly_live.json          #   BTC 15m Pure-Poly 主力配置
│       ├── btc_5m_pure_taker_canary.json        #   BTC 5m 两段式 L1+L0 实盘配置
│       ├── btc_1h_har_mr_taker.json             #   BTC 1h HAR-MR 实盘配置（tp_lock=false）
│       ├── btc_15m_twap_endgame_live.json       #   BTC 15m 尾盘 3m TWAP 收割实盘配置
│       ├── btc_1h_twap_endgame_live.json        #   BTC 1h 尾盘 10m TWAP 收割实盘配置
│       ├── btc_4h_twap_endgame_live.json        #   BTC 4h 尾盘 30m TWAP 收割实盘配置
│       ├── btc_5m_preopen_mr_paper.json         #   BTC 5m 场前 MR + 模块 B 探针纸盘配置
│       └── eth_5m_pure_taker_paper.json / sol_5m_pure_taker_paper.json
├── docs/                                        # 架构手册（architecture.md）与全部量化研究报告
├── scripts/                                     # 因果回测实验室与巡检脚本
├── src/poly_mm/
│   ├── api/                                     # FastAPI v1.0 Web 控制台后端（schemas / queries / server）
│   ├── core/                                    # 领域配置、TWAP 定价、动态仓位与 regimes/
│   ├── ops/                                     # 服务器体检、网络测速、无损升级与每日 06:00 自动化运维
│   ├── strategies/                              # 6 套独立 NautilusTrader Strategy 子类 + Registry + Shadow
│   │   ├── base.py / registry.py / shadow.py
│   │   ├── pure_poly/                           #   PurePolyStrategy
│   │   ├── twap_endgame/                        #   TwapEndgameStrategy
│   │   ├── har_mr_1h/                           #   HarMr1hStrategy
│   │   ├── preopen_mr_5m/                       #   PreOpenMr5mStrategy
│   │   ├── mtf_sniper/                          #   MtfSniperStrategy
│   │   └── favorite_mm/                         #   FavoriteMMStrategy
│   ├── data/                                    # PolymarketParquetCatalog + Postgres/Redis/Streaming 配置
│   ├── analytics/                               # PortfolioAnalyzer 指标 + Plotly/Kaleido Tearsheet + Catalog 回测
│   ├── live/                                    # LiveNode、MultiStrategyLiveService、MergeWorker 与 Telegram 门面
│   ├── cli.py                                   # Typer CLI（start / web / risk / ops / strategies / visualize / backtest）
│   └── *.py                                     # 底层状态机实现与顶层向后兼容模块
├── web/                                         # Next.js 15 + TypeScript + Tailwind v4 + shadcn/ui v1.0 量化前端控制台
└── tests/                                       # 414 项确定性单测、Web API 测试与端到端回归测试
```

---

> **免责声明**：本项目仅供量化研究与系统工程实践使用。预测市场具有显著本金亏损风险，实盘上线前务必完成 `poly-mm doctor`、`--dry-run`、多日 OOS 延迟免疫压测与充分的微仓验证。
