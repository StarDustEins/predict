# Phase-2 完成报告：读侧 / 脚本 / 配置全面迁入 PostgreSQL

日期：2026-12-10。承接 `docs/pg_migration_phase1_report.md`（存储核心已迁入 PG，546 passed / 29 skipped）。
本阶段解除全部 29 个 `# PHASE2(...)` 测试栅栏，迁移所有读侧代码、scripts/ 下全部 sqlite3 读取点、
config/ 中全部 `db_path`/`backup_sqlite` 键，最终 **583 passed, 0 failed, 0 skipped（无条件跳过除外，本仓库已无）**。

## 1. 质量门槛结论

| 门槛 | 结果 |
|---|---|
| 全量 pytest | **583 passed, 0 failed, 0 PHASE2 skip**（栅栏 29→0） |
| `uv run ruff check src/ scripts/` | **27 errors**，与迁移前基线完全一致（全部为 `scripts/research_*` 预存 E501/E731，零增长） |
| 导入冒烟 | src 15 个核心模块全部 import OK；23 个迁移脚本全部 ast.parse OK |
| 功能冒烟 | `patrol_report.py`（含不可达 DSN 优雅降级）、`audit_v5_live_canary.py`、`research_15m_entry_remote_snapshot.py` 对本地 dev PG（127.0.0.1:5433）实跑通过 |

## 2. 改动文件清单（本阶段）

**src/（读侧模块，全部保持公开签名稳定）**
- `src/poly_mm/cli.py` — 全部子命令读路径迁 PG：`--db-path`/`--db` 选项名不变（语义变为 DSN，默认经 `resolve_dsn`）；`_evaluate_manifest_risk(*, dsn)`/`_render_risk_plan_table(plan, dsn)`；`_run_web_console(*, pg_dsn, ...)`（PG 可达性探测 + `POLY_MM_WEB_PG_DSN`）；ops-health / evaluate-environment / daily-maintenance / fingerprints / promotion-guard / tape-replay 全部 `dsn=` 传递；`.exists()` 文件守卫改为 `if eff_dsn else {}`
- `src/poly_mm/service.py` — paper monitor 读路径、`build_multi_strategy_runtime(..., pg_dsn=...)`（`db_path` 形参删除为编译期错误，调用点全部更新）
- `src/poly_mm/promotion.py` — connect 后补 `ensure_schema`（Phase-1 缺陷 #3，见 §6）
- `src/poly_mm/ops/diagnostics.py` — `collect_server_health(*, dsn=...)`；审计检查项 5「SQLite WAL & Integrity」更名「PG Ledger Connectivity & Integrity」，判定改为 `db_integrity_ok`（不再要求 WAL）；open-checkpoint 计数对未物化 schema 优雅降级（Phase-1 缺陷 #6）
- `src/poly_mm/ops/maintenance.py` — `backup_pg_ledger` 使用 `shutil.which("pg_dump")` 解析出的绝对路径调子进程（Phase-1 缺陷 #5）；`DailyMaintenanceConfig` 新增 `backup_ledger` 字段 + `backup_sqlite` 废弃字段回兼容 validator（告警 + 映射 + 置空）
- `src/poly_mm/ops/replay.py` — `HAVING n >= 10` → `HAVING COUNT(*) >= 10`（PG 不支持 HAVING 引用 SELECT 别名，Phase-1 缺陷 #4）
- `src/poly_mm/storage.py` — `_try_connect` 连接成功后 `ensure_schema`（Phase-1 缺陷 #2，单点修复所有静态读）；`query_strategy_risk_states` 捕获 `psycopg.Error` 返回 `{}`（Phase-1 缺陷 #1，fresh schema 不再 UndefinedTable）
- `src/poly_mm/config.py`、`src/poly_mm/analytics/*`、`src/poly_mm/api/*`、`src/poly_mm/data/catalog.py`、`src/poly_mm/paper.py`、`src/poly_mm/intel.py`、`src/poly_mm/operator_control.py`、`src/poly_mm/strategy.py`、`src/poly_mm/strategies/*` — 上一阶段已迁移，本阶段仅收尾（注释/docstring 中 "SQLite WAL" 字样更新为 PG ledger）

**scripts/（23 个全部迁完；`migrate_sqlite_to_pg.py` 保留 sqlite3——其职责就是读 SQLite 源）**
- 账本审计类：`patrol_report.py`、`audit_v5_live_canary.py`（上阶段已迁）、`audit_15m_1h_live_forensics.py`、`overnight_compounding_audit.py`、`latency_probe.py`
- 研究实验类：`btc1h_alpha_lab.py`、`btc15m_spot_alpha_lab.py`、`btc15m_book_alpha_lab.py`、`btc5m_lowcost_timing_lab.py`、`btc5m_spot_timing_lab.py`、`btc5m_preopen_alpha_lab.py`、`btc5m_whale_ablation.py`、`btc5m_zero_binance_lab.py`、`btc_5m_v5_backtest.py`、`zero_binance_backtest.py`、`twap_endgame_backtest.py`、`twap_preopen_upgrade_lab.py`
- 快照取证类：`research_horizon_pure.py`、`research_horizon_settlement.py`、`research_1h_entry_verified.py`、`research_convex495_replay.py`、`research_15m_convex_band.py`、`research_4h_entry_actual.py`、`research_15m_entry_remote_snapshot.py`

**config/**
- `config/research/live_service_btc_multi.json`、`live_service_btc_hybrid_1h_har.json`、`paper_service_convex495.json`、`paper_service_preopen_v2_core4.json` — `"db_path": "...trades.db"` → `"pg_dsn": null`（运行时经 `POLY_MM_PG_DSN` 解析）；`live_service_btc_hybrid_1h_har.json` 的 `"backup_sqlite": true` → `"backup_ledger": true`

**tests/（29 个栅栏全部解除）**
- `test_web_api.py`（14）、`test_daily_maintenance.py`（7）、`test_service_orchestration.py`（18）、`test_portfolio_risk_allocator.py`（18）、`test_telegram_templates.py`（13）、`test_framework_invariants.py`（16）、`test_strategy_base_protocols.py`（19）、`test_patrol_report.py`（9）、`test_nt_data_catalog_db.py`（12）、`test_v5_core.py`（10）、`test_backtest_live_parity.py`（12）、`test_p0_dec8_fixes.py`（9）、`test_ops_and_checkpoint_restart.py`（8）、`test_zero_binance_runtime.py` 等
- `tests/conftest.py` — 新增 `pg_dsn_factory` fixture（额外隔离 schema，teardown 全删）
- 新增回归覆盖：`test_ingest_pg_market_tape_roundtrip`（PG tape→Parquet catalog round-trip）、`test_backup_pg_ledger_creates_valid_copy_and_rotates_old`（fake pg_dump）、`test_causal_warmup_filters_market_tape_by_symbol`（PG 版因果 warmup）、`test_server_health_and_environment_audit_scoring`（PG 版诊断评分）、`test_compute_backtest_live_parity_end_to_end_and_json_report`（PG 版 parity e2e）

## 3. 分类别移植方法

| 类别 | 方法 |
|---|---|
| pandas 型（`pd.read_sql_query`） | 连接换 `poly_mm.db.connect(resolve_dsn(...))`，SQL 仅换占位符；pandas ≥2.1 原生支持 psycopg3 连接（会打一条 "not tested" UserWarning，不影响结果） |
| 游标遍历型 | `conn.row_factory = psycopg.rows.dict_row` 保持 `row["col"]` 访问不变；`r[0]` 位置访问改为具名（dict_row 下 `r[0]` 抛 KeyError）或保留默认 tuple row |
| 实验室数据集（live_series/dec7 快照） | 硬编码 `Path/*.sqlite3` 常量改为环境变量驱动：`POLY_MM_LIVE_SERIES_DSNS`（`label=dsn,label=dsn`，缺省跳过该数据集）与 `POLY_MM_DEC7_DSN`；`--db`/`--live-db`/`--dec7-db` 选项名不变、语义变 DSN |
| 远程取证快照（research_*） | 默认 DSN = `PREDICT_SNAPSHOT_DSN` → `POLY_MM_PG_DSN` → 本地 dev PG；用法从「下载 sqlite3 快照文件」改为「把快照 restore 进临时 PG schema 后给 DSN」（restore 用 `scripts/migrate_sqlite_to_pg.py`） |
| 配置 | `db_path`→`pg_dsn`（生产填 null，靠 `POLY_MM_PG_DSN`）；旧键由 ServiceManifest/PaperMonitorSpec 的废弃 validator 继续解析（extra=forbid 下旧配置不炸） |

## 4. SQL / 日期语义差异汇总（本阶段新发现并处理）

- `sum(bool)`：PG 无布尔求和 → `sum((total_cost>0)::int)`（research_horizon_settlement、research_15m_entry_remote_snapshot）
- `HAVING` 别名：PG 不允许 → `HAVING COUNT(*) >= n`（ops/replay.py）
- 空集聚合：PG `sum()`/`min()`/`max()` 返回 NULL（SQLite 返回 0）——脚本侧按 `or 0` / `if len else nan` 处理，打印语义不变
- 派生列：`market_tape.ts TIMESTAMPTZ NOT NULL` 为派生列，裸 INSERT 必须给 `to_timestamp(ts_ms/1000.0)`
- `fetchone()[0]`：dict_row 下必须具名（`["count"]` / 给列加别名）
- 表清单：`sqlite_master` → `pg_catalog.pg_tables WHERE schemaname = current_schema()`；列清单：`PRAGMA table_info` → `information_schema.columns`
- 日期比较均为 ms/int 或 ISO 字符串，两方言一致，无 strftime/julianday 使用点（全库 grep 确认）

## 5. pg_dump 备份设计

- `ops/maintenance.py backup_pg_ledger`：custom-format `pg_dump --dbname <resolved DSN> --format=custom --compress=9 --file <rotated 路径>`；`shutil.which("pg_dump")` 解析绝对路径后调用（修复 Phase-1 按名字调子进程找不到 fake bin 的缺陷）
- 优雅降级：`BackupResult(ok=False, error=...)` —— pg_dump 缺失 / 非零退出 / DSN 不可达均不抛异常，daily maintenance 继续其余项目
- 轮换：保留最近 N 份（文件名 `<dbname>-YYYYMMDD.dump`），超限删最旧
- 生产建议：systemd `OnCalendar=*-*-* 06:30:00` 跑 `poly-mm daily-maintenance`（备份开关 `backup_ledger`，默认开）；备份目录与数据目录不同盘；定期 `pg_restore --list` 抽检验证

## 6. Phase-1 缺陷修复记录（不改公共契约，按任务要求在此记录 + 测试覆盖）

1. `storage.query_strategy_risk_states` 在 schema 未物化时抛 `UndefinedTable` → 捕获 `psycopg.Error` 返回 `{}`（web pause 测试覆盖）
2. `storage._try_connect` 连接后未 `ensure_schema`，fresh schema 上所有静态读报缺表 → 连接成功后建 schema（dry-run / shadow-paper 测试覆盖）
3. `promotion.evaluate_live_promotion_gate` / `summarize_manifest_fingerprints` connect 后未建 schema → 补 `ensure_schema`（promotion gate 测试覆盖）
4. `ops/replay.py` `HAVING n >= 10` 在 PG 下报 `column "n" does not exist` → `HAVING COUNT(*) >= 10`（replay 相关测试覆盖）
5. `ops/maintenance.py` 子进程按字面 `"pg_dump"` 调用 → 使用 `shutil.which` 解析路径（fake pg_dump 测试覆盖）
6. `ops/diagnostics.collect_server_health` 在 fresh schema 上 `SELECT COUNT(*) FROM open_positions_checkpoint` 失败导致 `db_exists=False` → 计数单独 try/except；审计检查项由「SQLite WAL」改为「PG Ledger Connectivity & Integrity」（server health 评分测试覆盖）

## 7. 生产部署注意事项（macmini）

1. **安装 PostgreSQL（建议 TimescaleDB）**：macOS 推荐 `brew install timescale/tap/timescaledb` 或 `postgresql@16`；初始化 `initdb /usr/local/var/postgres`；`brew services start postgresql`。`ensure_schema` 对 hypertable 创建优雅降级（无 Timescale 扩展时为普通表），普通 PG 14+ 即可运行。
2. **账号与库**：创建专用低权账号（如 `CREATE USER poly_mm WITH PASSWORD '...'; CREATE DATABASE poly_mm OWNER poly_mm;`），不要直接用 superuser 跑服务。
3. **`POLY_MM_PG_DSN`**：写入 systemd unit 的 `Environment=`（或 `/etc/poly-mm/env` + `EnvironmentFile=`），例如 `postgresql://poly_mm:***@127.0.0.1:5432/poly_mm`。所有 manifest `pg_dsn: null` 的部署都依赖它——**漏配会静默落到 dev 默认值 `localhost:5433`，生产机器上无此端口会报连接拒绝（fail-fast，可接受），但若同名 dev 库存在会写错库**；上线前用 `poly-mm ops-health` 核对输出的 DSN。
4. **systemd unit 变更**：去掉旧的 `ReadWritePaths=/var/lib/poly-mm/trades.db*` 之类的文件授权；PG 数据目录由 PG 服务自己管理。`safe_deploy.sh` / 巡检脚本中的 `.db` 文件存在性检查应改为 `ops-health` 的 `db_exists`。
5. **远程读服务器库**：`collect_server_health(dsn=...)` 与所有脚本支持远程 DSN。注意点：(a) PG 默认只监听 localhost，远程读需改 `listen_addresses` + `pg_hba.conf`（建议 `hostssl poly_mm readonly 10.0.0.0/8 scram-sha-256`，仅读账号）；(b) 研究脚本的 `POLY_MM_LIVE_SERIES_DSNS`/`PREDICT_SNAPSHOT_DSN` 指向远程库时，大表扫描（market_tape 百万行级）走网络，建议加 `--limit` 参数或先 `migrate_sqlite_to_pg.py` 拷到本地 scratch schema；(c) 防火墙仅放行内网段。
6. **备份策略**：每日 maintenance 的 pg_dump 轮转 + 每周一次 `pg_basebackup` 物理备份（WAL 归档若启用 Timescale/流复制）；备份文件权限 0600。
7. **回滚**：本迁移为工作树变更、未提交 git；回滚 = `git checkout -- .` + 删 dev PG 测试 schema。生产切流前建议先 `pg_dump` 旧 SQLite 无法回滚——Phase-1 的 `migrate_sqlite_to_pg.py` 是单向导入，SQLite 旧文件保留作冷备份。

## 8. 遗留问题清单

1. **实验室数据集未实机验证**：`POLY_MM_LIVE_SERIES_DSNS` / `POLY_MM_DEC7_DSN` 驱动的 12 个 lab/backtest 脚本只做了解析+lint+连接路径审查，未接真实数据集跑通（数据集本身尚需用 migrate_sqlite_to_pg.py 导入 PG）。功能冒烟覆盖了审计/巡逻/快照三类代表性脚本。
2. **pandas UserWarning**：`pd.read_sql_query` + psycopg3 连接每次运行打一条 "Other DBAPI2 objects are not tested" 警告；如需消除可后续引入 SQLAlchemy+psycopg 引擎（本阶段为控制范围未引入）。
3. **`scripts/research_*` 预存 27 条 ruff 告警**（E501 长打印行/E731 lambda）：按任务要求未扩大也未清零。
4. **`research_4h_entry_proxy.py` 等 3 个未跟踪研究脚本**未在本阶段清单内（不是 sqlite3 读取点），保持原样。
5. **CLI 形参名 `db_path` 承载 DSN 值**：选项名 `--db-path`/`--db` 为兼容性保留，帮助文案已注明 DSN 语义；下一大版本可改名并保留旧名 alias。
6. **ServiceManifest 等模型的 `db_path` 废弃字段**仍会被旧配置解析（带告警）；彻底删除需等待所有部署配置更新后的大版本清理。
