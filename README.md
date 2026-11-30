# Predict

Polymarket 5 分钟 Up/Down 实时交易与研究系统，基于 `polymarket-client` SDK 与 Typer + Rich CLI 构建；PreOpen 实盘限定 ETH/BTC，InPlay 影子覆盖 ETH/BTC/SOL/XRP/BNB/HYPE/DOGE。

核心模块：

- **`tail-sweep`（尾盘确定性扫盘，主攻“稳”，资金占比 60%）**：每 10 分钟双扫 Gamma API（默认 `v1` + 必补 `version=v2`）并批量核验实时 CLOB 订单簿，吃 `6h < 剩余时间 < 72h`、买一/卖一落在 `95¢ ~ 98.5¢` 的临近结算时间折价；严格过滤手续费率（默认 `≤ 2%`，剔除 BTC 5m 等 `5%` 高费盘口），迁移 Rust v3 版本的精准费率公式、五档深度走簿（50% 深度上限、`min_net ≥ 1.0¢`）、`0.001` tick 下 CLOB 2 位小数精度保护、原子 SQLite 幂等账本与官方结算口径；仅放行官方经济数据、明确体育赛果、加密到期价等客观数据源并防范 UMA 扯皮，推送终端 / Telegram 后经人工确认规则无歧义再一键买入。
- **`price-action-next5`（纯价格行为研究策略）**：只使用 Binance OHLC，计算 5m / 15m / 30m / 1h 的原生 MA30 / MA99 / MA220；小实体长下影在均线上方完成回踩时预测下一根 5m 上涨，小实体长上影在均线下方顶撞时预测下跌，无共振则观望。高周期严格只取已收盘 K 线；不训练、不看盘口、不接实盘。
- **`preopen-alpha-5m`（v7.3-Unified 多策略合并服务）**：通过可扩展的策略注册表（`STRATEGY_REGISTRY`，当前内置 `eth-5min` 与 `btc-5min`，支持后续平滑扩展更多策略）在同一个共享服务进程（`com.elysioneins.preopen-live`）中并行评估与下单，各自读取独立训练的资产模型（`preopen_alpha_eth_model.json` / `preopen_alpha_btc_model.json`）与独立 EV 阈值；统一切换为**定额 `10u` 下注**（`sizing_mode="fixed"`, `stake=10.0`, `max_order_usdc=10.0`，盘口深度不足 10u 时直接跳过、不降额）；收敛扫描窗口至开盘前 `[T-15s, T-1s]`，线性特征与双融合树加权均值双中心化消除方向偏置，以 `tick_buffer=0.01` 严控 FAK 逆向选择；内置共享钱包 UTC 日损/峰值回撤/滚动 24h 亏损、全局及同向连续亏损冷却（`max_same_side_losses=3`）与 Relayer 自动赎回。
- **影子信号采集与历史回补（`SHADOW`）**：即使余额不足、暂停开仓（`accepting_new=false`）、单策略/单标的禁用、同向连亏冷却或 FAK 未成交，策略仍按名义 `10u` 仓位完成真实盘口与净 EV 评估，将有效信号持久化为 `action="SHADOW"` 并自动模拟结算；`predict deploy backup` / `export` 合并 `live` / `legacy` / `eth` / `btc` 账本并导出 `live_shadow_signals.parquet`（`p_model`/`p_side_model` 统一为已选方向胜率，`p_up_model` 为 Up 概率，低余额回补严格限定于历史 `legacy` 跳过）。
- **候选全生命周期与前向对照**：候选的 WATCH/FINAL 扫描写入 `candidate_scans.jsonl`，记录统一 Up/方向概率、双边盘口、五档深度、费用后 EV、模型/校准/配置版本；最终候选在 +1s/+5s 记录公共盘口 markout。本地导出生成 `live_candidate_scans.parquet`、`live_markouts.parquet` 和 `forward_shadow_summary.json`，分别比较 EV `.02/.03/.04/.05/.06` 与 FAK `.01/.02/+1s重报` 的名义 Shadow 结果；余额不足不混入执行对照。
- **盘中最后 60 秒 Shadow（`--inplay-shadow`）**：与 PreOpen 共用同一个 runner、行情连接、账本和 LaunchAgent，七币种执行纯本地只读模拟；使用 Brownian Bridge TWAP + LightGBM 残差模型评估空窗尾盘狙击（Module B）及被动 Maker 挂单，不接实盘。ETH/BTC 可同时运行 PreOpen 与 InPlay，其余五币只运行 InPlay，不存在影子模块的真实下单路径。
- **Telegram 异步推送与指令助手**：非阻塞推送成交、结算、风控和配置变更，影子盘按事件聚合简报，避免逐笔刷屏；`/s`、`/pnl`、`/sh`、`/pos`、`/risk`、`/health`、`/cfg` 提供按需查询，`/pause` / `/resume` 只控制实盘开仓。多进程通过文件锁保证仅一个指令消费者；底部精简常驻卡默认关闭，可通过实盘 `--telegram-card` 显式开启，避免陈旧卡片与多服务抢写。
- **全链路 CLI 闭环（数据 / 训练 / 评估 / 归档）**：提供 `predict train`（`sync-data` 增量同步 Binance 现货/永续 1m K 线、`preopen` 按标的 `--symbols ETH` / `--symbols BTC` 分别独立训练 OOS 验证与版本归档、`evaluate` 逐 fold 重新训练的滚动 OOS + 实盘 + 影子信号闭环评估、`calibrate` 分标的滚动 OOF 概率校准）与 `predict deploy backup`（WAL 在线安全备份 Mac mini 账本并导出 Parquet 迭代数据集）。
- **零停机动态参数热更新（`predict config`）**：通过共享 `data/live/runtime_config.json` 提供 29 项带硬边界与跨字段校验的动态运行参数（含 `stake_usdc`、`max_order_usdc`、`max_equity_pct`、`min_ev`、`tick_buffer`、`tilt_weight`、`max_same_side_losses`、`accepting_new`、`enabled_symbols` 等），支持在线热调、自动审计与 TG 通知；也可通过 **FastAPI 控制面（`predict serve`）** 按策略独立开关、设置独立下注额并热调参数（HTTP API，Bearer token 鉴权）。
- **Rust 执行引擎归档**：早期 Rust 版本已完整归档至 `archive/twap-exec/`（仅保留源码，不含 `target/` 构建产物）。

## 目录结构

```text
predict/
  api/                      FastAPI 控制面（状态/参数/单策略开关与注额/账本，Bearer token 鉴权）
  cli/                      Typer + Rich 命令行入口（preopen / tail-sweep / train / config / deploy / serve / notify / market / price-action）
  core/                     Polymarket 客户端、钱包、交易、行情流、Telegram 推送、动态配置热更新
                            （util.py 共享 JSON/时间工具，logging.py 统一服务日志）
  ops/                      Mac mini 多策略合并服务远端部署、探针校验、WAL 在线归档与影子信号回补导出
  training/                 Binance 1m 增量同步、PreOpen/InPlay 分标的独立训练流水线、模型评估与版本归档
  strategies/
    tail_sweep/             尾盘确定性扫盘（Gamma v1+v2 双扫、低费过滤、客观白名单、60% 池、人工一键买入）
    price_action/           纯 OHLC、多周期 MA、插针反向信号与方向回测
    preopen_alpha/
      profiles.py           可扩展策略注册表（STRATEGY_REGISTRY）
      paper/                模拟盘包：runner 核心 + decision/inplay_loop/settlement/status 四个 Mixin + market/store
      live/                 实盘包：store（账本）/ risk（共享钱包风控）/ executor（下单执行）/ runner / report
      model/                模型包：constants / mathops / features / fit（训练）/ predict（推理）
      inplay/               盘中包：dataset / model / features / engine（尾盘决策）/ cli
      （各包 __init__ 再导出，原有 import 路径与 python -m 入口不变）
archive/
  twap-exec/                已归档的 Rust 版本源码（Cargo workspace）
data/                       分资产模型权重、1m 历史行情、模型历史归档与实盘备份快照（不提交密钥）
tests/                      CLI、多策略合并、尾盘扫盘、定额10u、影子采集/回补、盘中 Shadow、TG 卡片、训练归档、热更新与 FastAPI 控制面单测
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

### 2. 策略运行（`predict preopen`）

```bash
# 只读五路 WebSocket 行情探针（验证 Binance Spot/Perp + Chainlink + CLOB 延迟）
uv run predict preopen probe --probe-secs 20

# 本地纯只读模拟盘（默认同时加载已注册策略 eth-5min,btc-5min，定额 10u；可用 --strategies 指定组合）
uv run predict preopen paper --strategies eth-5min,btc-5min --duration-hours 6 --telegram

# 查看模拟盘（含影子信号与盘中 Shadow）或合并实盘 SQLite 账本报告
uv run predict preopen report --data-dir data/preopen_paper
uv run predict preopen report --mode live --data-dir data/live

# 历史样本外回测
uv run predict preopen backtest

# 核验实盘钱包余额、授权与 CLOB 连接
uv run predict preopen check --env-file .env

# 单服务实盘：ETH/BTC PreOpen + 七币种 InPlay/Maker Shadow（同一 runner）
uv run predict preopen live --strategies eth-5min,btc-5min --execute --yes --env-file .env --telegram \
  --inplay-shadow --inplay-symbols ETH,BTC,SOL,XRP,BNB,HYPE,DOGE \
  --inplay-profile universal --no-inplay-module-a --inplay-maker-shadow
```

### 3. 数据同步、独立训练与闭环评估（`predict train`）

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

### 4. 零停机动态参数热更新（`predict config`）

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

### 5. Mac mini 实盘运维与数据归档（`predict deploy`）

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

# 全量校验 + 切换到唯一 LaunchAgent；停止并永久禁用旧独立影子服务
# 两个 SQLite 均先在线备份，再幂等合并旧 InPlay/Maker 历史，保留 runtime_config 与实盘暂停状态
uv run predict deploy cutover --target all

# 停止 Mac mini 实盘服务
uv run predict deploy stop --target all
```

### 6. Telegram 推送（`predict notify`）

```bash
uv run predict notify check              # 脱敏核验本地或指定 --env-file 的凭证
uv run predict notify test               # 发送一条测试消息验证通路
```

实盘或影子服务启用 Telegram 后，可直接在聊天中使用 `/s`（总览）、`/pnl`（盈亏）、`/sh`（盘中影子）、`/pos`（持仓）、`/risk`（风控）、`/health`（行情延迟）和 `/cfg`（核心参数）。`/pause` 仅暂停实盘新开仓，结算、赎回与影子采集继续；`/resume` 仅解除该人工开关，其他风控限制仍然有效。常驻底部卡片默认关闭，需要时在实盘启动或 `deploy cutover` 中显式添加 `--telegram-card`。

### 7. 市场与账户工具（`predict market`）

```bash
uv run predict market events --query "bitcoin" --limit 10
uv run predict market snapshot <slug-or-token-id>
uv run predict market account
uv run predict market stream
uv run predict market session-key-generate
uv run predict market session-key-authorize
uv run predict market session-key-browser
```

### 8. Reactive Web 策略控制台

用于维护 `scripts/reactive_paper_service.py --strategies` 使用的 JSON 规则，并查看 Reactive 模拟盘/实盘结算统计。控制台与交易服务是两个独立进程，不需要钱包凭证：

```bash
# 终端 1：启动或继续使用现有 Reactive 交易服务
uv run python scripts/reactive_paper_service.py \
  --strategies config/macmini_multi_strategies.json

# 终端 2：启动 FastAPI，提供 JSON API 和静态前端，仅监听本机
./scripts/start_reactive_console.sh
# 打开 http://127.0.0.1:8501
```

- 前端使用 React、shadcn/ui 和 lightweight-charts，FastAPI 直接托管 `predict/reactive_console/static/` 中的构建产物；策略切换、表单和 K 线都在浏览器本地交互，不再整页 rerun。吸顶头部集中账本切换、统计周期、刷新和 Telegram 推送设置弹层，连续统计带展示净 PnL、胜率、ROI、投入及最大回撤；左侧策略表使用 emoji 展示状态与净 PnL，桌面端随页面吸顶，点击一行切换策略，右侧显示该策略的战绩和精简控制项。
- 所选策略只展示启用、实盘、Taker/Maker 开关与纸面/实盘额度，高级入场价、EV 和模型参数仍原样保留在 JSON 中但不在主界面展开。头部铃铛弹层可配置 Telegram 总开关、未下单通知和 15/30/60 分钟摘要频率；凭证仍只由服务端环境文件管理。保存复用交易服务校验，采用原子写入和并发覆盖检查，成功后在下一轮热加载。
- 变更原因及规则前后值记录到配置文件旁的 `*_history.jsonl`。若配置被其他进程改动，控制台会拒绝覆盖并要求重新加载。
- 决策交易日志按策略汇总最近的 Taker 信号、Maker 挂单/成交、组合成交、未入场原因与实盘订单（`GET /api/strategy-log`，最新在前），点击任意行自动切换并滚动到对应市场窗口；市场复盘按窗口将 `decision_tape`（缺省时使用 `market_ticks`）重建为可缩放现货 K 线并在图上标记当前窗口决策，全部时间使用 UTC，避免浏览器本地时区造成误读。
- 统计分别读取 `data/reactive_paper/reactive_paper.sqlite3` 与 `data/live/reactive/live.sqlite3`，不会合并真实和模拟 PnL。K 线始终读取模拟盘行情磁带；实盘模式只切换决策事件与收益统计。
- 可通过 `PREDICT_REACTIVE_CONFIG`、`PREDICT_REACTIVE_DB`、`PREDICT_REACTIVE_LIVE_DB` 环境变量设置配置和账本路径。修改前端后，在 `predict/reactive_console/web` 执行 `npm ci && npm run build`，将生成的 `static/` 与 Python 后端一起部署；运行环境不需要 Node。
- 控制台没有登录功能且能修改实盘开关，因此脚本默认监听 `127.0.0.1`。不要直接暴露到公网；远程使用建议通过 SSH 端口转发。确需局域网访问时，可将 `PREDICT_REACTIVE_HOST` 设置为 Mac mini 的具体内网地址，并注意同网段访问者也能修改策略配置。

### 9. FastAPI 控制面服务（`predict serve`）

将统一多策略实盘服务与 HTTP 控制面跑在同一进程/事件循环，支持不停机动态管理：

#### 一键启动控制台与 API（推荐）

```bash
# 自动安装锁定前端依赖、构建 web/dist，并由 FastAPI 同时提供 API 和 /console/
# 以下为只读模式：不加载钱包、不创建交易执行器
./scripts/start_console.sh --probe --port 8000 --data-dir data/live

# 已构建过前端时快速重启
./scripts/start_console.sh --skip-build --probe --port 8000 --data-dir data/live
```

启动后访问 `http://127.0.0.1:8000/console/`。脚本会检查 `uv`、`npm` 和构建产物，使用 `exec` 将信号直接交给 FastAPI；`Ctrl+C` 即可停止。除 `--skip-build` 外，其余参数原样透传给 `predict serve live`，例如 `--host`、`--port`、`--inplay-shadow`。脚本不会默认开启实盘，真实下单仍需显式传入 `--execute --yes`；查看完整说明运行 `./scripts/start_console.sh --help`。

#### 手动分步启动

```bash
# 启动（实盘需 --execute --yes；建议设置 --api-token）
# 与生产部署相同，可在同一进程启用七币种 InPlay/Maker Shadow
uv run predict serve live --execute --yes --telegram --api-token <TOKEN> --port 8000 \
  --inplay-shadow --inplay-symbols ETH,BTC,SOL,XRP,BNB,HYPE,DOGE --inplay-maker-shadow

# 只读部署：FastAPI + 行情探针；不加载钱包、不创建交易执行器
# 若 data/live 已有 live.sqlite3，报告会以 SQLite mode=ro 读取历史实盘订单
uv run predict serve live --probe --host 127.0.0.1 --port 8000 --data-dir data/live
```

| 端点 | 说明 |
| --- | --- |
| `GET /health` | 存活探针（免鉴权） |
| `GET /status` | 完整状态快照（同 status.json） |
| `GET /strategies` / `GET /strategies/{id}` | 每个策略的开关状态、生效参数、实盘/影子战绩 |
| `PATCH /strategies/{id}` | 单策略热调整：`enabled` 开关、独立 `stake_usdc` 下注额、`min_ev`/`max_ask`/`tick_buffer` 等 |
| `DELETE /strategies/{id}/overrides` | 清除该策略全部覆盖，恢复 profile 默认 |
| `GET /params` / `PATCH /params` / `DELETE /params/{name}` | 全局动态参数（含风控阈值）查看/合并/移除 |
| `GET /orders?limit=&symbol=` | 最近实盘成交账本（实盘模式） |
| `GET /console` | shadcn/ui 控制台：收益可视化、策略配置、订单明细与汇总统计（一键脚本自动构建并挂载） |
| `GET /report` | 交互式成交复盘：版本对比、实盘/影子 Taker、Maker 限价与结果图；页面本身不含账本数据 |
| `GET /report/data?days=30` | 报告脱敏数据（1–90 天），沿用 Bearer 鉴权且 `Cache-Control: no-store` |

- 新控制台开发：另开终端执行 `cd web && npm install && npm run dev`，访问 `http://127.0.0.1:5173/console/`；Vite 自动代理 FastAPI。生产推荐执行 `./scripts/start_console.sh`，或手动执行 `cd web && npm ci && npm run build` 后启动服务并访问 `/console/`，详见 `web/README.md`。
- 所有修改经 `runtime_config.json` 校验（边界+跨字段约束）后原子落盘、立即热加载，并写入审计历史 `runtime_config_history.jsonl`；Telegram 推送变更摘要。
- 策略级覆盖优先级：策略覆盖 > 全局覆盖 > profile 默认。七个币种均可独立设置 `enabled`、`stake_usdc`、`min_ev`、买卖价区间等；ETH/BTC 的同一组覆盖同时作用于其 PreOpen/InPlay，纯影子币种只作用于 InPlay/Maker。`enabled=false` 会停止该币新的 PreOpen 真实订单和 InPlay/Maker 信号，PreOpen 只读影子采集、已有仓位管理、结算与赎回继续；清除覆盖后恢复原始默认值。
- 在浏览器打开 `/report` 即可查看报告；若配置了 token，页面会要求输入一次，并通过 `Authorization: Bearer` 请求 `/report/data`，不会把 token 写入 URL 或本地存储。价格与版本来自 `paper_windows`，Maker 使用严格成交 PnL，真实与影子盈亏不合并。
- API token 解析顺序：`--api-token` > `PREDICT_API_TOKEN` 环境变量 > `.env`（避免明文出现在进程列表/launchd plist）；设置后除 `/health` 外均需 `Authorization: Bearer <token>`。**绑定非本机地址（如 `0.0.0.0`）且无 token 时拒绝启动**；不设置 token 时仅限本机使用。

## Telegram 消息标识与实盘反馈

- **💰 实盘**：真实成交、未成交/拒单原因、真实结算、赎回、余额与持仓；PnL 只读取实盘账本。
- **🧪 纸盘**：模拟开仓、未下单、退出、结算与周期统计；纸盘 PnL 不与实盘合并。
- **👻 影子**：PreOpen / InPlay Shadow 与 Maker 影子信号，保持独立标识。
- Reactive 使用 `--execute --yes` 且策略开启 `live` 时，启动消息会明确显示“🧪 纸盘持续运行 + 💰 实盘跟踪”。纸盘不会因启用实盘而停止；启动时会另行推送实盘通道、余额、可用额度与定额。
- Reactive 启动与事件消息只保留策略汇总、方向、金额、结果和未下单原因，完整模型明细在 Web 控制台决策流查看。每 30 分钟简报展示近 30 分钟动态，以及与控制台默认视图完全同口径的近 30 天净 PnL、结算、胜率、投入、ROI 和最大回撤；纸盘与实盘分行展示，另附实盘持仓和余额，不合并两类 PnL。真实订单从成交/拒单到结算、赎回均有独立的 💰 消息；`/help` 可查看指令，`/s`、`/pnl` 可主动查询。

## 安全与风控约定

- 所有命令行默认只读；实盘必须显式传入 `--execute --yes`，并受 `--max-order-usdc`、共享钱包日净亏损、UTC 日峰值回撤、滚动 24h 亏损、全局及同向连续亏损冷却（`--max-same-side-losses`）、`--min-cash-reserve`、价格上限保护（FAK）约束。
- 状态文件分别暴露 `risk_allowed` / `cooldown_sides` / `cash_allowed` / `trade_allowed` / `accepting_new`；风控只阻止新开仓（或单侧同向开仓），不停止 Shadow、结算和赎回。
- 特征与决策严格遵守无未来函数原则，仅使用决策时刻已收到的数据。
- 本地只读测试与 Mac mini 实盘物理隔离，切勿将测试脚本指向实盘凭证或数据目录。

## CI / CD

- **CI（`.github/workflows/ci.yml`）**：push/PR 触发，`uv sync --frozen` → ruff lint → 全量 unittest → CLI smoke（`predict --help` / `serve live --help` / `preopen live --help`）。并发自动取消旧运行；依赖本地 parquet 数据的用例在数据缺失时自动 skip。
- **CD（`.github/workflows/deploy.yml`）**：手动 `workflow_dispatch`（默认 **dry-run**：只验证 SSH、模型取回与部署包，不重启实盘）或 push 到 `main` 自动部署。步骤：lint+test → 配置 SSH → **从 Mac mini 取回线上模型资产**（模型不入 git，保证代码升级不夹带旧模型）→ 部署包安全校验（无 `.env`、无 `__pycache__`/`.pyc`）→ `predict deploy cutover`（探针 + 平滑重启 + 核验）。`concurrency: deploy-macmini` 防止并发部署；`environment: production` 可在 GitHub 端配置人工审批。
- **CD 所需 Secrets**：`MACMINI_SSH_HOST`（SSH 主机/IP）、`MACMINI_SSH_KEY`（私钥全文）、`TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`（可选，缺省保留远端已有 TG 配置）。
- **本机一键部署**：`scripts/deploy.sh [--target all] [--dry-run]`，与 CD 相同的检查与部署步骤。
- **依赖更新**：`.github/dependabot.yml` 每周检查 GitHub Actions 与 uv 依赖。

## 开发验证

```bash
uv run ruff check predict/ tests/
uv run python -m unittest discover -s tests -v
```

- 可选 pre-commit 钩子：`uvx pre-commit install`（提交时自动 `ruff check --fix`）。
