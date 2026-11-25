# Predict

Polymarket 5 分钟（ETH / BTC Up/Down）实时交易与研究系统，基于 `polymarket-client` SDK 与 Typer + Rich CLI 构建。

核心模块：

- **`preopen-alpha-5m`（v7.1-Clean）**：在 5m 窗口开盘前 `[T-45s, T-1s]` 扫描，融合 5 路实时 WebSocket（Binance Spot `kline_1m+bookTicker`、Binance USD-M Perp `/market/stream` + `/public/stream`、Polymarket RTDS Chainlink+TWAP60、Polymarket CLOB），支持只读模拟盘、受控 FAK 实盘、SQLite 持久化账本、UTC 日损熔断与 Relayer 自动赎回。
- **盘中最后 60 秒 Shadow（`--inplay-shadow`）**：纯本地只读模拟，使用 Brownian Bridge TWAP + LightGBM 残差模型评估尾盘对冲/反手（Module A）与空窗尾盘狙击（Module B），不接实盘。
- **Telegram 异步推送**：独立后台守护线程非阻塞推送 `时间 / 标的 / 决策 / 结果`，不阻塞主循环或下单。
- **Rust 执行引擎归档**：早期 Rust 版本已完整归档至 `archive/twap-exec/`（仅保留源码，不含 `target/` 构建产物）。

## 目录结构

```text
predict/
  cli/                      Typer + Rich 命令行入口（preopen / deploy / notify / market）
  core/                     Polymarket 客户端、钱包、交易、行情流、Session Key、Telegram 推送
  ops/                      Mac mini 远端部署、探针校验与平滑滚动切换
  strategies/
    preopen_alpha/          v7.1-Clean 策略、模型、执行器、模拟盘、实盘、盘中 Shadow、回测
archive/
  twap-exec/                已归档的 Rust 版本源码（Cargo workspace）
data/                       模型权重、1m 历史行情与运行时本地账本（不提交密钥）
tests/                      CLI、盘中 Shadow 与 Telegram 推送单元测试
```

## 安装与配置

需要 Python 3.11+ 和 `uv`：

```bash
uv sync
cp .env.example .env
```

- **只读模式（模拟盘 / 探针 / 回测 / 行情查询）**：无需 Polymarket 私钥。
- **Telegram 推送**：在 `.env` 填入 `TELEGRAM_BOT_TOKEN` 与 `TELEGRAM_CHAT_ID`（可用 `uv run predict notify check` 和 `test` 验证）。
- **实盘交易**：需在 `.env` 配置 `POLYMARKET_PRIVATE_KEY` 与 `POLYMARKET_DEPOSIT_WALLET`；自动赎回（Relayer）按 `.env.example` 配置对应 Relayer/Builder 凭证。切勿提交 `.env` 或泄露私钥、Bot Token。

## CLI 命令速查

入口统一为 `uv run predict <group> <command>`（`--help` 可查看全部参数）：

### 1. 策略运行（`predict preopen`）

```bash
# 只读五路 WebSocket 行情探针（验证 Binance Spot/Perp + Chainlink + CLOB 延迟）
uv run predict preopen probe --seconds 20

# 本地纯只读模拟盘（含盘中最后 60s Shadow 与 Telegram 推送，不碰钱包）
uv run predict preopen paper \
  --duration-hours 6 \
  --data-dir data/inplay_shadow_local \
  --inplay-shadow --telegram --telegram-include-skips

# 查看模拟盘（含盘中 Shadow）或实盘 SQLite 账本报告
uv run predict preopen report --data-dir data/inplay_shadow_local
uv run predict preopen report --mode live --data-dir data/preopen_live

# 历史样本外回测
uv run predict preopen backtest

# 核验实盘钱包余额、授权与 CLOB 连接
uv run predict preopen check --env-file .env

# 受控实盘（强制要求 --execute --yes 双确认，默认 FAK 限价保护）
uv run predict preopen live --execute --yes --env-file .env --telegram --telegram-include-skips
```

### 2. Mac mini 实盘运维（`predict deploy`）

```bash
# 查看 Mac mini 实盘实时状态（精简表格；可选 --logs / --raw）
uv run predict deploy status
uv run predict deploy status --logs

# 查看 Mac mini 实盘 SQLite 账本报告
uv run predict deploy report

# 仅同步代码、依赖与探针校验（不重启实盘）
uv run predict deploy check

# 仅同步本地 Telegram 凭证到远端 .env
uv run predict deploy sync-tg

# 全量校验（22s 五路探针强制 perp_age_ms < 5000）+ 同步 TG + 平滑滚动重启实盘
uv run predict deploy cutover

# 停止 Mac mini 实盘服务
uv run predict deploy stop
```

### 3. Telegram 推送（`predict notify`）

```bash
uv run predict notify check              # 脱敏核验本地或指定 --env-file 的凭证
uv run predict notify test               # 发送一条测试消息验证通路
```

### 4. 市场与账户工具（`predict market`）

```bash
uv run predict market events --query "bitcoin" --limit 10
uv run predict market snapshot <slug-or-token-id>
uv run predict market account
uv run predict market stream
uv run predict market session-key-generate
uv run predict market session-key-authorize
uv run predict market session-key-browser
```

## 安全与风控约定

- 所有命令行默认只读；实盘必须显式传入 `--execute --yes`，并受 `--max-order-usdc`、`--daily-loss-limit`、`--min-cash-reserve`、价格上限保护（FAK）约束。
- 特征与决策严格遵守无未来函数原则，仅使用决策时刻已收到的数据。
- 本地只读测试与 Mac mini 实盘物理隔离，切勿将测试脚本指向实盘凭证或数据目录。

## 开发验证

```bash
uv run ruff check predict/ tests/
uv run python -m unittest discover -s tests -v
```
