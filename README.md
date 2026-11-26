# Predict

Polymarket 5 分钟（ETH / BTC Up/Down）实时交易与研究系统，基于 `polymarket-client` SDK 与 Typer + Rich CLI 构建。

核心模块：

- **`tail-sweep`（尾盘确定性扫盘，主攻“稳”，资金占比 60%）**：每 10 分钟双扫 Gamma API（默认 `v1` + 必补 `version=v2`）并批量核验实时 CLOB 订单簿，吃 `6h < 剩余时间 < 72h`、买一/卖一落在 `95¢ ~ 98.5¢` 的临近结算时间折价；严格过滤手续费率（默认 `≤ 2%`，剔除 BTC 5m 等 `5%` 高费盘口），迁移 Rust v3 版本的精准费率公式、五档深度走簿（50% 深度上限、`min_net ≥ 1.0¢`）、`0.001` tick 下 CLOB 2 位小数精度保护、原子 SQLite 幂等账本与官方结算口径；仅放行官方经济数据、明确体育赛果、加密到期价等客观数据源并防范 UMA 扯皮，推送终端 / Telegram 后经人工确认规则无歧义再一键买入。
- **`price-action-next5`（纯价格行为研究策略）**：只使用 Binance OHLC，计算 5m / 15m / 30m / 1h 的原生 MA30 / MA99 / MA220；小实体长下影在均线上方完成回踩时预测下一根 5m 上涨，小实体长上影在均线下方顶撞时预测下跌，无共振则观望。高周期严格只取已收盘 K 线；不训练、不看盘口、不接实盘。
- **`preopen-alpha-5m`（v7.3-Unified 多策略合并服务）**：通过可扩展的策略注册表（`STRATEGY_REGISTRY`，当前内置 `eth-5min` 与 `btc-5min`，支持后续平滑扩展更多策略）在同一个共享服务进程（`com.elysioneins.preopen-live`）中并行评估与下单，各自读取独立训练的资产模型（`preopen_alpha_eth_model.json` / `preopen_alpha_btc_model.json`）与独立 EV 阈值；统一切换为**定额 `10u` 下注**（`sizing_mode="fixed"`, `stake=10.0`, `max_order_usdc=10.0`，盘口深度不足 10u 时直接跳过、不降额）；收敛扫描窗口至开盘前 `[T-15s, T-1s]`，线性特征与双融合树加权均值双中心化消除方向偏置，以 `tick_buffer=0.01` 严控 FAK 逆向选择；内置共享钱包 UTC 日损/峰值回撤/滚动 24h 亏损、全局及同向连续亏损冷却（`max_same_side_losses=3`）与 Relayer 自动赎回。
- **影子信号采集与历史回补（`SHADOW`）**：即使余额不足、暂停开仓（`accepting_new=false`）、单策略/单标的禁用、同向连亏冷却或 FAK 未成交，策略仍按名义 `10u` 仓位完成真实盘口与净 EV 评估，将有效信号持久化为 `action="SHADOW"` 并自动模拟结算；`predict deploy backup` / `export` 合并 `live` / `legacy` / `eth` / `btc` 账本并导出 `live_shadow_signals.parquet`（`p_model`/`p_side_model` 统一为已选方向胜率，`p_up_model` 为 Up 概率，低余额回补严格限定于历史 `legacy` 跳过）。
- **候选全生命周期与前向对照**：候选的 WATCH/FINAL 扫描写入 `candidate_scans.jsonl`，记录统一 Up/方向概率、双边盘口、五档深度、费用后 EV、模型/校准/配置版本；最终候选在 +1s/+5s 记录公共盘口 markout。本地导出生成 `live_candidate_scans.parquet`、`live_markouts.parquet` 和 `forward_shadow_summary.json`，分别比较 EV `.02/.03/.04/.05/.06` 与 FAK `.01/.02/+1s重报` 的名义 Shadow 结果；余额不足不混入执行对照。
- **盘中最后 60 秒 Shadow（`--inplay-shadow`）**：纯本地只读模拟，使用 Brownian Bridge TWAP + LightGBM 残差模型评估尾盘对冲/反手（Module A）与空窗尾盘狙击（Module B），不接实盘。
- **Telegram 异步推送与底部状态看板**：非阻塞推送 `时间 / 标的 / 决策 / 结果`（区分 `TRADE` / `SHADOW` / `SKIP`），单一合并服务统一维护底部粘性状态看板（展示组合策略、余额、分标的实盘与影子统计及行情延迟）。
- **全链路 CLI 闭环（数据 / 训练 / 评估 / 归档）**：提供 `predict train`（`sync-data` 增量同步 Binance 现货/永续 1m K 线、`preopen` 按标的 `--symbols ETH` / `--symbols BTC` 分别独立训练 OOS 验证与版本归档、`evaluate` 逐 fold 重新训练的滚动 OOS + 实盘 + 影子信号闭环评估、`calibrate` 分标的滚动 OOF 概率校准）与 `predict deploy backup`（WAL 在线安全备份 Mac mini 账本并导出 Parquet 迭代数据集）。
- **零停机动态参数热更新（`predict config`）**：通过共享 `data/live/runtime_config.json` 提供 29 项带硬边界与跨字段校验的动态运行参数（含 `stake_usdc`、`max_order_usdc`、`max_equity_pct`、`min_ev`、`tick_buffer`、`tilt_weight`、`max_same_side_losses`、`accepting_new`、`enabled_symbols` 等），支持在线热调、自动审计与 TG 通知。
- **Rust 执行引擎归档**：早期 Rust 版本已完整归档至 `archive/twap-exec/`（仅保留源码，不含 `target/` 构建产物）。

## 目录结构

```text
predict/
  cli/                      Typer + Rich 命令行入口（preopen / tail-sweep / train / config / deploy / notify / market）
  core/                     Polymarket 客户端、钱包、交易、行情流、Telegram 推送、动态配置热更新
  ops/                      Mac mini 多策略合并服务远端部署、探针校验、WAL 在线归档与影子信号回补导出
  training/                 Binance 1m 增量同步、PreOpen/InPlay 分标的独立训练流水线、模型评估与版本归档
  strategies/
    tail_sweep/             尾盘确定性扫盘（Gamma v1+v2 双扫、低费过滤、客观白名单、60% 池、人工一键买入）
    price_action/             纯 OHLC、多周期 MA、插针反向信号与方向回测
    preopen_alpha/          v7.3-Unified 可扩展策略注册表(profiles)、中心化模型、定额10u执行器、模拟盘、实盘、盘中 Shadow
archive/
  twap-exec/                已归档的 Rust 版本源码（Cargo workspace）
data/                       分资产模型权重、1m 历史行情、模型历史归档与实盘备份快照（不提交密钥）
tests/                      CLI、多策略合并、尾盘扫盘、定额10u、影子采集/回补、盘中 Shadow、TG 卡片、训练归档与热更新单测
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

### 0. 尾盘确定性扫盘（`predict tail-sweep`，资金占比 60%）

```bash
# 立即执行一次 Gamma v1 + v2 双扫 + CLOB 实时盘口核验（仅低手续费 ≤ 2%、6h~72h、95¢~98.5¢、客观白名单）
uv run predict tail-sweep scan
uv run predict tail-sweep scan --telegram --interactive

# 每 10 分钟定时扫盘并推送至终端 / Telegram（默认只读推送；加 --telegram-approve --execute --yes 开启 TG 二次确认一键买入）
uv run predict tail-sweep watch --interval 600 --telegram
uv run predict tail-sweep watch --interval 600 --telegram --telegram-approve --execute --yes

# 查看候选完整结算规则原文、官方源与 UMA 状态，确认无歧义后一键买入（默认干跑，实盘需 --execute --yes）
uv run predict tail-sweep inspect TS-4F8A2C
uv run predict tail-sweep buy TS-4F8A2C
uv run predict tail-sweep buy TS-4F8A2C --execute --yes
uv run predict tail-sweep buy TS-4F8A2C --order-mode limit_maker --execute --yes  # 0% 费 Maker 挂买一

# 维护人工白名单 / 永久拉黑争议盘口、查看 60% 资金池占用与核验官方结算
uv run predict tail-sweep whitelist --add-domain bls.gov --block-slug some-uma-trap
uv run predict tail-sweep status
uv run predict tail-sweep settle
```

### 1. 纯 K 线价格行为（`predict price-action`）

```bash
# 查看当前 5m 的实体/影线比例、四周期 MA30/99/220 和下一根 5m 判断
uv run predict price-action signal --symbol ETH

# 最近 30 天方向回测：比较正式信号与全部插针基线，可保存逐信号明细
uv run predict price-action backtest --symbol ETH --days 30
uv run predict price-action backtest --symbol BTC --days 30 --save-csv data/btc_price_action.csv

# 更保守地要求至少两个周期同时发生均线顶撞/回踩
uv run predict price-action backtest --symbol ETH --days 30 --min-timeframes 2
```

默认插针定义：实体不超过振幅 30%，主导影线至少占振幅 50% 且为实体 2 倍，反向影线不超过 25%，收盘位置确认。支撑/压力容差为当根振幅的 10%。回测标签是下一根完整 5m 的收盘价相对开盘价，平盘剔除；命中率不含盘口费用，不等于交易收益。

### 1. 策略运行（`predict preopen`）

```bash
# 只读五路 WebSocket 行情探针（验证 Binance Spot/Perp + Chainlink + CLOB 延迟）
uv run predict preopen probe --seconds 20

# 本地纯只读模拟盘（默认同时加载已注册策略 eth-5min,btc-5min，定额 10u；可用 --strategies 指定组合）
uv run predict preopen paper --strategies eth-5min,btc-5min --duration-hours 6 --telegram

# 查看模拟盘（含影子信号与盘中 Shadow）或合并实盘 SQLite 账本报告
uv run predict preopen report --data-dir data/preopen_paper
uv run predict preopen report --mode live --data-dir data/live

# 历史样本外回测
uv run predict preopen backtest

# 核验实盘钱包余额、授权与 CLOB 连接
uv run predict preopen check --env-file .env

# 多策略合并受控实盘（强制 --execute --yes 双确认；默认定额 10u FAK + 影子采集）
uv run predict preopen live --strategies eth-5min,btc-5min --execute --yes --env-file .env --telegram
```

### 2. 数据同步、独立训练与闭环评估（`predict train`）

```bash
# 盘点本地 Parquet 覆盖度、已训练模型、历史归档与实盘备份快照
uv run predict train inspect

# 增量拉取 Binance 现货 + USD-M 永续 1m K 线至 data/*.parquet
uv run predict train sync-data --symbols ETH,BTC

# 分别独立训练 ETH 与 BTC PreOpen Alpha 5m (v7 F5 中心化线性骨干 + 双融合树) 模型
uv run predict train preopen --symbols ETH --val-days 30
uv run predict train preopen --symbols BTC --val-days 30
uv run predict train preopen --symbols ETH --val-days 30 --dry-run   # 仅验证，不覆盖线上模型

# 训练盘中最后 60s InPlay LightGBM 残差模型（自动归档旧模型 + 产出训练清单）
uv run predict train inplay --val-days 30

# 滚动样本外评估：每个 fold 仅用评估起点之前的数据重新训练，含交易指标与置信区间
uv run predict train evaluate --days 14 --folds 3
uv run predict train evaluate --days 14 --folds 3 --train-days 120 --half-life-days 30
uv run predict train evaluate --skip-offline          # 仅评估最新实盘与影子归档

# 分别进行滚动 OOF 概率校准：只写对应标的 sidecar，训练截止时间不匹配时拒绝加载
uv run predict train calibrate --symbols ETH --days 60 --folds 3
uv run predict train calibrate --symbols BTC --days 60 --folds 3
```

### 3. 零停机动态参数热更新（`predict config`）

```bash
# 查看 29 项支持热更新的参数清单与硬安全边界（含定额/止损/回撤/全局及同向连败冷却）
uv run predict config schema

# 查看 Mac mini 合并服务当前生效参数与覆写项（默认 --target live）
uv run predict config show --target live

# 热更新线上参数（不停服、不断 WS，自动审计并推送 TG）
uv run predict config set min_ev=0.035 --target live --reason "提高开仓 EV 门槛"
uv run predict config set enabled_symbols=ETH --target live --reason "仅保留 eth-5min 实盘，btc-5min 转影子"

# 恢复指定参数或全部参数为启动默认值
uv run predict config reset min_ev --target live
uv run predict config reset --all --target live --reason "恢复默认预设"

# 查看热更新审计历史（runtime_config_history.jsonl）
uv run predict config history --target live --limit 10
```

### 4. Mac mini 实盘运维与数据归档（`predict deploy`）

```bash
# 查看 Mac mini 多策略合并实盘实时状态（含分策略战绩、影子统计与延迟；可选 --logs / --raw）
uv run predict deploy status
uv run predict deploy status --logs

# 按目标在线 WAL 安全取回账本、日志、候选/markout、决策与配置，用于本地复盘
# 同时保存 deployment_manifest.json（模型/校准版本、训练截止时间和 SHA-256）
uv run predict deploy sync --target all
uv run predict deploy sync --target live --no-export  # 仅取回合并服务当前快照
uv run predict deploy sync --target live,eth,btc      # 支持逗号分隔组合

# 兼容入口：默认备份全部账本（live + 历史 eth/btc），并导出合并 Parquet 与影子回补表
uv run predict deploy backup
uv run predict deploy export                          # 对已有最新快照重新导出数据集与影子回补

# 导出口径：live_windows.p_model 统一为 Up 概率，p_side_model 保留已选交易方向概率
# 前向研究：live_candidate_scans.parquet / live_markouts.parquet / forward_shadow_summary.json
# 注意：Shadow 的 FAK/EV 对照是可见盘口名义模拟，不代表真实成交，也不会自动修改线上参数

# 查看 Mac mini 实盘 SQLite 账本报告
uv run predict deploy report

# 仅同步代码、最新独立 ETH/BTC 模型与探针校验（不重启实盘）
uv run predict deploy check --target all

# 仅同步本地 Telegram 凭证到远端 .env
uv run predict deploy sync-tg

# 全量校验 + 平滑重启多策略合并实盘服务（保留历史 data/live/ 与旧子目录数据）
uv run predict deploy cutover --target all

# 停止 Mac mini 实盘服务
uv run predict deploy stop --target all
```

### 5. Telegram 推送（`predict notify`）

```bash
uv run predict notify check              # 脱敏核验本地或指定 --env-file 的凭证
uv run predict notify test               # 发送一条测试消息验证通路
```

### 6. 市场与账户工具（`predict market`）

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

- 所有命令行默认只读；实盘必须显式传入 `--execute --yes`，并受 `--max-order-usdc`、共享钱包日净亏损、UTC 日峰值回撤、滚动 24h 亏损、全局及同向连续亏损冷却（`--max-same-side-losses`）、`--min-cash-reserve`、价格上限保护（FAK）约束。
- 状态文件分别暴露 `risk_allowed` / `cooldown_sides` / `cash_allowed` / `trade_allowed` / `accepting_new`；风控只阻止新开仓（或单侧同向开仓），不停止 Shadow、结算和赎回。
- 特征与决策严格遵守无未来函数原则，仅使用决策时刻已收到的数据。
- 本地只读测试与 Mac mini 实盘物理隔离，切勿将测试脚本指向实盘凭证或数据目录。

## 开发验证

```bash
uv run ruff check predict/ tests/
uv run python -m unittest discover -s tests -v
```
