# Phase-1 完成报告：SQLite → PostgreSQL/TimescaleDB 存储核心迁移

## 1. 改动文件清单（本阶段）

**新增**
- `src/poly_mm/db.py` — DSN 解析（explicit > `POLY_MM_PG_DSN` > `postgresql://postgres:poly_mm@localhost:5433/poly_mm`）、连接工厂、`ensure_schema()`（12 张表 + 全部索引的幂等 PG DDL，REAL→DOUBLE PRECISION，amount/qty/timestamp→BIGINT，AUTOINCREMENT→GENERATED ALWAYS AS IDENTITY，历史 SQLite 迁移转为 `ALTER TABLE ... IF NOT EXISTS`；`market_tape` 含派生 `ts TIMESTAMPTZ` 列 + `create_hypertable` 优雅降级为普通表）
- `scripts/migrate_sqlite_to_pg.py` — typer CLI（`--sqlite/--dsn/--force`），依赖序批量 executemany 拷贝，`OVERRIDING SYSTEM VALUE` 保留 id，非空表默认跳过，`--force` 先 `TRUNCATE ... RESTART IDENTITY CASCADE`，逐表 src/dst 行数校验，不一致 exit 1
- `tests/conftest.py` — session 级临时库 `poly_mm_test_<rand>`（DROP DATABASE teardown）+ per-test schema 隔离（`?options=-csearch_path%3D...`）+ autouse `POLY_MM_PG_DSN` sink 重定向（独立 sink 库 + per-test schema，防污染开发账本）
- `tests/test_pg_storage.py` — 17 个测试：逐表 round-trip、窗口 upsert 冲突、bulk tape（500 行 ts/ts_bj/舍入校验）、order events/intel、risk state upsert、risk tier events、checkpoint 生命周期、prune+archive（50 旧 + 10 新 → archived=50、cold=50、hot=10）、reconcile + metrics + window history、不可达 DSN 默认值、写线程降级（端口 59999：不抛异常、write_errors 增长）、确定性 tape 丢弃（monkeypatched `_write_batch` + max_queue=16）、flush 可见性

**重写**
- `src/poly_mm/storage.py` — `TradeStore` 完整 PG 重写（公开契约不变）：构造函数 `TradeStore(dsn: str | None = None, *, max_queue: int = 4096)`；有界队列 + 单后台 writer 线程（长连接、连缀同 SQL 分组 executemany、每批一个事务、≤64 行/批）；PG 失败 → 重连重试一次 → 丢弃并计 `write_errors`；tape 行在队列 ≥75% 时可丢弃（计 `tape_dropped`）；**任何情况下不向调用线程抛异常**；计数器 `writes_committed/write_errors/tape_dropped`；`dsn` 属性取代 `db_path`；`reconcile_live_window_settlement` 包在 `conn.transaction()` 内重算 payout/net_pnl/cumulative 链；`prune_old_telemetry` 按 ts_ms DELETE（size 字段返回 0.0，无文件语义）；`archive_cold_telemetry` 落 PG 冷表 `market_tape_cold`/`order_events_cold`（`ON CONFLICT (source_id) DO NOTHING`，ANY(%s) 分块校验后才删热表）

**删除**
- `src/poly_mm/timescale.py` — 过时 sidecar 全面移除，storage.py 中所有 sidecar 残留清除

**机械适配（storage.py 契约变更所强制）**
- `src/poly_mm/paper.py` — `TradeStore()` 默认 DSN；3 处 `db_path`→`dsn`
- `src/poly_mm/strategy.py`、`src/poly_mm/strategies/base.py` — `self._store.db_path`→`self._store.dsn`；risk state 查询去掉 `.exists()` 文件判断（PG 连接失败返回空字典）

**测试转换（TradeStore/db_path → pg_dsn，sqlite3 读回 → psycopg）**
- test_strategy_isolation_storage、test_almach_multi_interval、test_backtest_live_parity、test_eth_readiness、test_exec_latency_opt、test_v5_core、test_p0_dec8_fixes、test_market_intel_and_4h、test_portfolio_risk_allocator、test_strategy_base_protocols、test_nt_data_catalog_db、test_zero_binance_runtime、test_paper_mode、test_telegram_templates、test_ops_and_checkpoint_restart、test_daily_maintenance、test_service_orchestration、test_web_api、test_patrol_report、test_framework_invariants（另修复一处与迁移无关的预存失败：registry 新增 `convex_ask495` 需要 BTC 15m，测试的 interval 映射同步更新）

## 2. 移植的查询方法及 SQL 语义差异

| 方法 | 语义差异处理 |
|---|---|
| `query_target_stats` / `query_target_volume` / `query_all_strategy_stats` | `?`→`%s`；symbol 过滤仍只对参数侧 strip USDT（record_fill 原样存大写 symbol，行为与 SQLite 版一致）；`fallback_legacy_unlabeled` 语义保留；PRAGMA 分支删除 |
| `query_summary` | dict_row；连接失败返回 `{"exists": False}`（替代 `db_path.exists()` 文件判断） |
| `ensure_risk_tables` / `query_strategy_risk_states` / `upsert_strategy_risk_state` | upsert 改 `ON CONFLICT (strategy_id) DO UPDATE`，`paused` 保留、`control_only` 复位 0、quota 的 CASE 表达式保留 |
| `record_risk_tier_event` / `query_recent_risk_events` | 直译；`?`→`%s` |
| `query_strategy_window_history` / `build_strategy_performance_metrics` | 直译；时间戳比较统一 ms |
| `upsert/delete/query_open_position_checkpoint(s)` | upsert 用 `ON CONFLICT (strategy_id, condition_id)`；注意 PG 无 rowid，`ORDER BY` 改用显式列 |
| `prune_old_telemetry` | 按 ts_ms DELETE；文件 size 字段返回 0.0；WAL truncate/vacuum 变为 no-op（PG 无文件语义） |
| `archive_cold_telemetry` | 冷存储从 sqlite 文件改为 PG 冷表（source_id 幂等，`ANY(%s)` 分块校验，计数一致才删热行）；返回的 `cold_files` 现为冷表名 |
| `record_maintenance_run` / `query_recent_maintenance_runs` | 直译 |
| `reconcile_live_window_settlement` | 包事务，重算 payout/net_pnl/cumulative 链（与原 SQLite 逻辑逐行等价） |

公共契约保持不变的要点：所有 record_* 方法签名与舍入行为不变；flush/close 语义不变；静态查询的返回值形状（tuple/dict/list）不变。

## 3. pytest / ruff 结论

- **全量测试：546 passed, 29 skipped, 0 failed**（29 skipped 全部为显式 `# PHASE2(...)` 标记的第二阶段债务）
- `uv run ruff check` 本阶段 5 个核心文件（db.py、storage.py、migrate_sqlite_to_pg.py、test_pg_storage.py、conftest.py）+ 全部触及的测试文件：**All checks passed**；仓库内剩余告警仅为未触及的 `scripts/research_*` 预存项

## 4. 迁移脚本 round-trip 行数对照（scratch 库 `poly_mm_mig_check`，验证后已删除）

| 表 | src | dst | 结果 |
|---|---|---|---|
| fills | 360 | 360 | OK |
| window_results | 40 | 40 | OK |
| capital_events | 45 | 45 | OK |
| market_tape | 6000 | 6000 | OK（ts≈ts_ms 校验通过，hypertable 已确认） |
| order_events | 180 | 180 | OK |
| strategy_risk_state | 1 | 1 | OK |
| risk_tier_events | 1 | 1 | OK |
| open_positions_checkpoint | 1 | 1 | OK |
| maintenance_runs | 1 | 1 | OK |
| intel_snapshots | 75 | 75 | OK |
| strategy_config_deployments | 0 | 0 | OK |

第二轮运行正确跳过非空目标表；exit code 0。

## 5. 遗留给第二阶段的事项

读侧/脚本/配置迁移（约 29 个 PHASE2 skip 标记的测试所覆盖）：
- `src/poly_mm/api/*`（queries.py ConsoleBackend 直连 sqlite；7 个 web_api 测试）
- `src/poly_mm/analytics/*`（parity.py 等）
- `src/poly_mm/ops/*`（diagnostics.py、maintenance.py 的 backup_sqlite_ledger/sweep/run_daily_maintenance、lifecycle.py upgrade 路径）
- `src/poly_mm/service.py`（paper monitor 读路径、`_effective_db_path`）
- `src/poly_mm/paper.py`、`src/poly_mm/intel.py`、`src/poly_mm/operator_control.py`、`src/poly_mm/promotion.py`（record_live_deployments 等 ~6 处直接 sqlite3）
- `src/poly_mm/strategy.py`、`src/poly_mm/strategies/*`（剩余 db_path 引用）
- `src/poly_mm/data/catalog.py`
- `src/poly_mm/cli.py`（tg-summary、guardrails 等子命令）
- `scripts/*`（patrol_report.py、research_* 等 ~20 处 sqlite3 读取点）
- 相关测试文件中的 PHASE2 栅栏需随模块迁移逐个解除
