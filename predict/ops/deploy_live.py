"""Mac mini 多策略合并实盘服务（eth-5min / btc-5min · preopen-alpha-5m v7.3-Unified）运维模块。"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

from ..core.notify import resolve_telegram_credentials
from ..strategies.preopen_alpha.profiles import (
    ALL_INPLAY_SYMBOLS,
    SERVICE_DATA_SUBPATH,
    SERVICE_LABEL,
    SERVICE_LOG_REL,
    SERVICE_VARIANT,
    StrategyProfile,
    default_service_profiles,
    resolve_strategies,
)

ROOT = Path(__file__).resolve().parents[2]
HOST = "macmini"
REMOTE = "/Users/elysioneins/preopen-live"
LABEL = SERVICE_LABEL
LEGACY_LABELS = (
    "com.elysioneins.preopen-eth",
    "com.elysioneins.preopen-btc",
)
OLD_TWAP_ROOT = "/Users/elysioneins/twap-exec"
OLD_TWAP_LABEL = "com.elysioneins.twap-exec"
OLD_PAPER_LABEL = "com.elysioneins.preopen-paper"
OLD_SHADOW_LABEL = "com.elysioneins.eth-inplay-shadow"
OLD_SHADOW_ROOT = "/Users/elysioneins/eth-inplay-shadow"
ENV_FILE = "/Users/elysioneins/twap-exec/.env"


def ssh_python(
    code: str, *, host: str = HOST, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            "/opt/homebrew/bin/python3 -",
        ],
        input=code,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode:
        details = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part)
        raise RuntimeError(f"远端命令失败 (exit={result.returncode}):\n{details or '(无输出)'}")
    return result


def build_bundle() -> bytes:
    """打包部署所需的代码与已注册策略模型/校准文件（绝不包含本地 .env 或历史大文件）。"""
    registered_syms = list(
        dict.fromkeys(prof.symbol.lower() for prof in default_service_profiles())
    )
    required_files = [
        "pyproject.toml",
        "uv.lock",
        "data/inplay_tail_eth_model.json",
        *(f"data/preopen_alpha_{sym}_model.json" for sym in registered_syms),
    ]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in required_files:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"缺少必要部署文件: {src}")
            tar.add(src, arcname=rel)

        for sym in registered_syms:
            cal = ROOT / "data" / f"preopen_alpha_{sym}_model_calibration.json"
            if cal.exists():
                tar.add(cal, arcname=str(cal.relative_to(ROOT)))
        btc_inplay = ROOT / "data" / "inplay_tail_btc_model.json"
        if btc_inplay.exists():
            tar.add(btc_inplay, arcname=str(btc_inplay.relative_to(ROOT)))

        predict_dir = ROOT / "predict"
        for path in sorted(predict_dir.rglob("*")):
            # Files only: adding a directory would recursively re-include
            # __pycache__ / .pyc entries filtered out below.
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            tar.add(path, arcname=str(path.relative_to(ROOT)))
    return buf.getvalue()


def _service_profiles(target: str = "all") -> tuple[list[StrategyProfile], list[str]]:
    """解析服务策略列表，任一策略运维命令均作用于共享多策略进程。"""
    key = target.strip().lower()
    if key in {"", "all", "default", "live", "combined", "legacy"}:
        profiles = default_service_profiles()
    else:
        profiles = resolve_strategies(target)
    symbols = list(dict.fromkeys(profile.symbol for profile in profiles))
    return profiles, symbols


def _service_profile(target: str = "all") -> tuple[StrategyProfile, list[str]]:
    """兼容封装：返回主配置与去重后的监控标的列表。"""
    profiles, symbols = _service_profiles(target)
    return profiles[0], symbols


def sync_bundle(*, host: str = HOST) -> None:
    """同步最新代码与模型（清理远端旧 predict/ 目录避免遗留模块遮蔽新包结构）。"""
    payload = build_bundle()
    print(f"[1/6] 上传代码与模型包 ({len(payload) / 1024:.1f} KB) -> {host}:{REMOTE}", flush=True)
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            f"mkdir -p {REMOTE} && rm -rf {REMOTE}/predict && tar -xzf - -C {REMOTE}",
        ],
        input=payload,
        capture_output=True,
        check=True,
    )
    if proc.stderr:
        print(proc.stderr.decode(errors="ignore"), flush=True)


def sync_telegram_env(*, host: str = HOST, local_env_file: Path | None = None) -> bool:
    """仅同步本地 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 到远端 .env（不触碰钱包私钥）。"""
    tok, cid = resolve_telegram_credentials(env_path=local_env_file)
    if not tok or not cid:
        print("[TG] 本地未配置 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，跳过同步", flush=True)
        return False
    res = ssh_python(
        f"""
from pathlib import Path

p = Path({ENV_FILE!r})
lines = p.read_text(encoding='utf-8').splitlines() if p.exists() else []
updates = {{
    'TELEGRAM_BOT_TOKEN': {tok!r},
    'TELEGRAM_CHAT_ID': {cid!r},
}}
seen = set()
out = []
for line in lines:
    matched = False
    for k, v in updates.items():
        if line.startswith(k + '='):
            out.append(f'{{k}}={{v}}')
            seen.add(k)
            matched = True
            break
    if not matched:
        out.append(line)
for k, v in updates.items():
    if k not in seen:
        out.append(f'{{k}}={{v}}')
p.write_text('\\n'.join(out) + '\\n', encoding='utf-8')
print('已同步 Telegram 凭证至远端 .env (共', len(out), '行)')
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)
    return True


def install_env(*, host: str = HOST) -> None:
    print("[2/6] 同步 Mac mini uv 虚拟环境 ...", flush=True)
    res = ssh_python(
        f"""
import subprocess
proc = subprocess.run(
    ['/opt/homebrew/bin/uv', 'sync', '--frozen', '--no-dev'],
    cwd={REMOTE!r},
    capture_output=True,
    text=True,
)
print(proc.stdout.strip())
if proc.returncode != 0:
    print(proc.stderr)
    raise SystemExit(proc.returncode)
""",
        host=host,
    )
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)


def check_account(*, host: str = HOST) -> None:
    print("[3/6] 核验 Polymarket 钱包余额、授权与 CLOB 连接 ...", flush=True)
    res = ssh_python(
        f"""
import json, subprocess
proc = subprocess.run(
    [
        {REMOTE!r} + '/.venv/bin/python',
        '-m',
        'predict.strategies.preopen_alpha.live',
        '--check',
        '--env-file', {ENV_FILE!r},
    ],
    cwd={REMOTE!r},
    capture_output=True,
    text=True,
)
print(proc.stdout.strip())
if proc.returncode != 0:
    print(proc.stderr)
    raise SystemExit(proc.returncode)
info = json.loads(proc.stdout)
assert info.get('ok') is True, '账户核验未通过'
bal = float(info.get('collateral_usdc', 0.0))
if bal < 12.0:
    print(
        f'[WARN] 当前余额 {{bal:.2f}}u < 12.0u（定额10u + 2u保留），将采集影子信号，充值后恢复'
    )
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def run_readonly_probe(
    *, host: str = HOST, probe_secs: int = 22, target: str = "all"
) -> None:
    profiles, syms = _service_profiles(target)
    strat_csv = ",".join(p.strategy_id for p in profiles)
    sym_csv = ",".join(syms)
    print(
        f"[4/6] 运行 {probe_secs}s 只读探针 ({strat_csv} / {sym_csv})，验证五路 WS 与 K 线 ...",
        flush=True,
    )
    res = ssh_python(
        f"""
import json, pathlib, shutil, subprocess

root = pathlib.Path({REMOTE!r})
probe_dir = root / 'data' / 'probe'
if probe_dir.exists():
    shutil.rmtree(probe_dir)
probe_dir.mkdir(parents=True, exist_ok=True)
log_path = root / 'logs' / 'probe.log'
log_path.parent.mkdir(parents=True, exist_ok=True)

proc = subprocess.run(
    [
        str(root / '.venv/bin/python'),
        '-m',
        'predict.strategies.preopen_alpha.live',
        '--probe',
        '--probe-secs', str({probe_secs!r}),
        '--strategies', {strat_csv!r},
        '--data-dir', str(probe_dir),
        '--log-file', str(log_path),
    ],
    cwd=str(root),
    capture_output=True,
    text=True,
)
if proc.returncode != 0:
    print(proc.stdout[-2000:])
    print(proc.stderr[-2000:])
    raise SystemExit(f'探针异常退出: {{proc.returncode}}')

st_path = probe_dir / 'status.json'
assert st_path.exists(), '探针未生成 status.json'
st = json.loads(st_path.read_text())
assert st.get('mode') == 'live_probe_readonly'
assert st.get('strategy_variant') == {SERVICE_VARIANT!r}, (
    f"版本不匹配: {{st.get('strategy_variant')}}"
)
feeds = st['feeds']
clob_age = feeds['clob_age_ms']
assert clob_age is not None and clob_age < 15000, f"CLOB异常: {{clob_age}}"
assert feeds['books_cached'] >= 2 * len({syms!r}), f"订单簿数量不足: {{feeds['books_cached']}}"
keys = (
    'bars_1m', 'perp_bars_1m', 'binance_age_ms', 'perp_age_ms',
    'perp_book_age_ms', 'chainlink_age_ms', 'twap60_age_ms',
)
out_feeds = {{}}
for sym in {syms!r}:
    f = feeds[sym]
    assert f['bars_1m'] >= 1700, f"{{sym}} 1m K线不足: {{f['bars_1m']}}"
    assert f['perp_bars_1m'] >= 100, f"{{sym}} 永续 K线不足: {{f['perp_bars_1m']}}"
    assert f['binance_age_ms'] is not None and f['binance_age_ms'] < 8000, f"{{sym}} Spot 过期"
    pk_age = f['perp_age_ms']
    assert pk_age is not None and pk_age < 5000, f"{{sym}} Perp Kline WS 过期: {{pk_age}}"
    pb_age = f['perp_book_age_ms']
    assert pb_age is not None and pb_age < 5000, f"{{sym}} Perp Book WS 过期: {{pb_age}}"
    cl_age = f['chainlink_age_ms']
    tw_age = f['twap60_age_ms']
    assert cl_age is not None and cl_age < 15000, f"{{sym}} Chainlink 过期"
    assert tw_age is not None and tw_age < 15000, f"{{sym}} TWAP60 过期"
    out_feeds[sym] = {{k: f[k] for k in keys}}
print('只读探针全链路通过:', json.dumps({{
    'variant': st.get('strategy_variant'),
    'strategies': st.get('strategies'),
    'clob_age_ms': clob_age,
    'books_cached': feeds['books_cached'],
    **out_feeds,
}}, ensure_ascii=False))
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def _program_args_for_service(
    profiles: list[StrategyProfile],
    *,
    telegram: bool,
    telegram_include_skips: bool,
    telegram_card: bool = False,
) -> list[str]:
    """Build LaunchAgent args for one unified service running multiple strategy profiles."""
    if not profiles:
        profiles = default_service_profiles()
    lead = profiles[0]
    strat_csv = ",".join(p.strategy_id for p in profiles)
    args = [
        "/usr/bin/caffeinate",
        "-is",
        f"{REMOTE}/.venv/bin/predict",
        "preopen",
        "live",
        "--execute",
        "--yes",
        "--env-file",
        ENV_FILE,
        "--strategies",
        strat_csv,
        "--duration-hours",
        "0",
        "--sizing-mode",
        "fixed",
        "--stake",
        f"{lead.stake_usdc:g}",
        "--min-stake-mult",
        "1.00",
        "--max-stake-mult",
        "1.00",
        "--max-order-usdc",
        f"{lead.max_order_usdc:g}",
        "--max-equity-pct",
        "1.00",
        "--daily-loss-limit",
        f"{min(p.daily_loss_limit_usdc for p in profiles):g}",
        "--min-cash-reserve",
        f"{lead.min_cash_reserve_usdc:g}",
        "--order-type",
        lead.order_type,
        "--inplay-shadow",
        "--inplay-symbols",
        ",".join(ALL_INPLAY_SYMBOLS),
        "--inplay-profile",
        "universal",
        "--no-inplay-module-a",
        "--inplay-stake",
        "10",
        "--inplay-maker-shadow",
        "--data-dir",
        f"{REMOTE}/{SERVICE_DATA_SUBPATH}",
        "--log-file",
        f"{REMOTE}/{SERVICE_LOG_REL}",
    ]
    if telegram:
        args.append("--telegram")
        if not telegram_card:
            args.append("--no-telegram-card")
        if telegram_include_skips:
            args.append("--telegram-include-skips")
    return args


def _program_args_for_profile(
    profile: StrategyProfile,
    *,
    telegram: bool,
    telegram_include_skips: bool,
    telegram_card: bool = False,
) -> list[str]:
    """Compatibility wrapper forwarding to ``_program_args_for_service``."""
    return _program_args_for_service(
        [profile],
        telegram=telegram,
        telegram_include_skips=telegram_include_skips,
        telegram_card=telegram_card,
    )


def safe_stop_legacy_and_start_live(
    *,
    host: str = HOST,
    target: str = "all",
    telegram: bool = True,
    telegram_include_skips: bool = False,
    telegram_card: bool = False,
) -> None:
    profiles, symbols = _service_profiles(target)
    strat_ids = [p.strategy_id for p in profiles]
    specs = [{
        "name": "live",
        "symbol": ",".join(symbols),
        "strategies": strat_ids,
        "label": LABEL,
        "data_subpath": SERVICE_DATA_SUBPATH,
        "log_rel": SERVICE_LOG_REL,
        "prog_args": _program_args_for_service(
            profiles,
            telegram=telegram,
            telegram_include_skips=telegram_include_skips,
            telegram_card=telegram_card,
        ),
    }]
    labels_txt = f"{LABEL} [{','.join(strat_ids)}]"
    print(
        f"[5/6] 核验在途订单清零 -> 切换至多策略合并服务 ({labels_txt}) ...",
        flush=True,
    )
    res = ssh_python(
        f"""
import datetime, json, os, pathlib, plistlib, sqlite3, subprocess, sys, time

live_root = pathlib.Path({REMOTE!r})
uid = os.getuid()
domain = f'gui/{{uid}}'
all_domains = (f'gui/{{uid}}', f'user/{{uid}}')
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
specs = {specs!r}

# 1) 核验统一账本与旧版分拆目录 live.sqlite3 无 submitting / unknown_after_error 在途订单
db_candidates = (
    [live_root / 'data' / 'live' / 'live.sqlite3']
    + list((live_root / 'data' / 'live').glob('*/live.sqlite3'))
    + [live_root / s['data_subpath'] / 'live.sqlite3' for s in specs]
)
seen_dbs = set()
for live_db in db_candidates:
    if live_db in seen_dbs or not live_db.exists():
        continue
    seen_dbs.add(live_db)
    for _ in range(15):
        conn = sqlite3.connect(f'file:{{live_db}}?mode=ro', uri=True)
        try:
            n_sub = conn.execute(
                "select count(*) from live_orders where status='submitting'"
            ).fetchone()[0]
            n_unk = conn.execute(
                "select count(*) from live_orders where status='unknown_after_error'"
            ).fetchone()[0]
        finally:
            conn.close()
        if n_unk > 0:
            raise SystemExit(f'中止升级: {{live_db}} 存在 {{n_unk}} 笔 unknown_after_error 订单')
        if n_sub == 0:
            break
        print(f'等待 {{live_db.name}} submitting 订单完成 ({{n_sub}}) ...')
        time.sleep(1.5)
    else:
        raise SystemExit(f'中止升级: 等待 {{live_db}} submitting 订单超时')

# 2) 永久停用独立影子 LaunchAgent，避免下次登录重新出现第二服务
for dom in all_domains:
    subprocess.run(['launchctl', 'disable', dom + '/' + {OLD_SHADOW_LABEL!r}], capture_output=True)
    subprocess.run(['launchctl', 'bootout', dom + '/' + {OLD_SHADOW_LABEL!r}], capture_output=True)
for _ in range(40):
    ps = subprocess.run(
        ['pgrep', '-fl', {OLD_SHADOW_ROOT!r}],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    shadow_still = [line for line in ps if 'predict' in line]
    if not shadow_still:
        break
    time.sleep(0.5)
assert not shadow_still, f'旧影子进程未退出: {{shadow_still}}'

# 3) 确保旧 twap-exec / preopen-paper / 旧分拆服务已停止（保留历史文件）
for old_lbl in ({OLD_TWAP_LABEL!r}, {OLD_PAPER_LABEL!r}, *{LEGACY_LABELS!r}):
    subprocess.run(['launchctl', 'bootout', domain + '/' + old_lbl], capture_output=True)

# 4) 停止合并服务旧实例
subprocess.run(['launchctl', 'bootout', domain + '/' + {LABEL!r}], capture_output=True)
for s in specs:
    subprocess.run(['launchctl', 'bootout', domain + '/' + s['label']], capture_output=True)

# 等待被停止的目标进程退出
patterns = [f"{{live_root}}/data/live "] + [str(live_root / s['data_subpath']) for s in specs]
for _ in range(40):
    ps = subprocess.run(
        ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    still = []
    for line in ps:
        if any(pat in (line + ' ') for pat in patterns):
            still.append(line)
    if not still:
        break
    time.sleep(0.5)
assert not still, f'目标旧进程未退出: {{still}}'

# 5) 两个进程均停止后备份并迁移旧影子账本，保留全部历史统计
# 迁移模块只依赖标准库；直接加载文件，避免系统 Python 导入完整 predict 包的交易依赖。
import importlib.util
migration_spec = importlib.util.spec_from_file_location(
    'predict_consolidate', live_root / 'predict/ops/consolidate.py'
)
migration = importlib.util.module_from_spec(migration_spec)
migration_spec.loader.exec_module(migration)
source_db = pathlib.Path({OLD_SHADOW_ROOT!r}) / 'data/shadow/paper.sqlite3'
target_db = live_root / 'data/live/paper.sqlite3'
if source_db.exists() and target_db.exists():
    merged = migration.merge_inplay_ledgers(
        target_db,
        source_db,
        backup_dir=live_root / 'data/consolidation_backups',
    )
    print('旧影子账本应备份并合并:', json.dumps(merged, ensure_ascii=False))
print('旧进程已安全退出，准备启动唯一多策略 LaunchAgent')

# 6) 写入并启动唯一的合并策略 LaunchAgent
log_dir = live_root / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)
for s in specs:
    data_dir = live_root / s['data_subpath']
    data_dir.mkdir(parents=True, exist_ok=True)
    settings = {{
        'Label': s['label'],
        'ProgramArguments': s['prog_args'],
        'WorkingDirectory': str(live_root),
        'RunAtLoad': True,
        'KeepAlive': {{'SuccessfulExit': False}},
        'StandardOutPath': str(log_dir / 'stdout_live.log'),
        'StandardErrorPath': str(log_dir / 'stderr_live.log'),
        'EnvironmentVariables': {{
            'PYTHONUNBUFFERED': '1',
            'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin',
        }},
    }}
    plist = pathlib.Path.home() / 'Library/LaunchAgents' / (s['label'] + '.plist')
    plist.parent.mkdir(parents=True, exist_ok=True)
    tmp = plist.with_suffix('.plist.tmp')
    tmp.write_bytes(plistlib.dumps(settings))
    tmp.replace(plist)
    subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
    print(f"已启动合并实盘 LaunchAgent: {{s['label']}} ({{s['strategies']}}) stamp={{stamp}}")
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def verify_live_running(
    *, host: str = HOST, target: str = "all", expect_telegram: bool = True
) -> None:
    profiles, symbols = _service_profiles(target)
    strat_ids = [p.strategy_id for p in profiles]
    print("[6/6] 核验多策略合并单进程、数据流、定额10u配置与 Telegram ...", flush=True)
    time.sleep(10)
    res = ssh_python(
        f"""
import json, os, pathlib, subprocess, time

root = pathlib.Path({REMOTE!r})
symbols = {list(ALL_INPLAY_SYMBOLS)!r}
preopen_symbols = {[p.symbol for p in profiles]!r}
strat_ids = {strat_ids!r}

procs = subprocess.run(
    ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
    capture_output=True,
    text=True,
).stdout.strip()
print('=== 实盘进程 ===')
print(procs or '(未发现进程)')
if not procs:
    err_p = root / 'logs' / 'stderr_live.log'
    if err_p.exists():
        print(err_p.read_text()[-1500:])
    raise SystemExit('实盘进程未运行')

proc_lines = procs.splitlines() if procs else []
runner_lines = [
    line for line in proc_lines
    if str(root) in line and 'caffeinate' not in line
    and ('preopen live' in line or 'predict.strategies.preopen_alpha.live' in line)
]
assert len(runner_lines) == 1, f'统一 runner 进程数异常: {{runner_lines}}'
live_pids = {{int(runner_lines[0].split()[0])}}
st_path = root / 'data/live/status.json'
for _ in range(25):
    st = json.loads(st_path.read_text()) if st_path.exists() else None
    feeds = (st or {{}}).get('feeds') or {{}}
    fresh = all(
        (feeds.get(sym) or {{}}).get('perp_age_ms') is not None
        and (feeds.get(sym) or {{}}).get('perp_age_ms') < 5000
        and (feeds.get(sym) or {{}}).get('chainlink_age_ms') is not None
        and (feeds.get(sym) or {{}}).get('chainlink_age_ms') < 20000
        and (feeds.get(sym) or {{}}).get('twap60_age_ms') is not None
        and (feeds.get(sym) or {{}}).get('twap60_age_ms') < 20000
        for sym in symbols
    ) and feeds.get('books_cached', 0) >= 2 * len(symbols)
    if st and st.get('pid') in live_pids and time.time() - st.get('ts', 0) < 20 and fresh:
        break
    time.sleep(1.0)
assert st and st.get('pid') in live_pids, '合并服务 status.json/PID 未就绪'
assert st.get('mode') == 'real_live', f"运行模式异常: {{st.get('mode')}}"
assert st.get('strategy_variant') == {SERVICE_VARIANT!r}, (
    f"策略版本异常: {{st.get('strategy_variant')}}"
)
assert set(st.get('symbols') or []) >= set(symbols), f"symbols 不完整: {{st.get('symbols')}}"
assert set(st.get('strategies') or []) >= set(strat_ids), (
    f"strategies 不完整: {{st.get('strategies')}}"
)
assert st.get('preopen_symbols') == preopen_symbols, (
    f"实盘标的隔离异常: {{st.get('preopen_symbols')}}"
)
ip = st.get('inplay_shadow') or {{}}
assert ip.get('enabled') is True and ip.get('symbols') == symbols, f"InPlay 配置异常: {{ip}}"
assert ip.get('maker_shadow_enabled') is True, 'Maker 影子未启用'
assert len(st.get('inplay_stake_usdc_by_symbol') or {{}}) == len(symbols)
shadow_procs = subprocess.run(
    ['pgrep', '-fl', {OLD_SHADOW_ROOT!r}], capture_output=True, text=True
).stdout.strip()
assert not any('predict' in line for line in shadow_procs.splitlines()), (
    f'独立影子进程仍在运行: {{shadow_procs}}'
)
for dom in (f'gui/{{os.getuid()}}', f'user/{{os.getuid()}}'):
    disabled = subprocess.run(
        ['launchctl', 'print-disabled', dom], capture_output=True, text=True
    ).stdout.splitlines()
    assert any(
        {OLD_SHADOW_LABEL!r} in line and '=> disabled' in line.lower()
        for line in disabled
    ), f'旧影子 LaunchAgent 未在 {{dom}} 永久禁用'
assert st.get('sizing_mode') == 'fixed' and float(st.get('base_stake_usdc') or 0) == 10.0
assert float(st.get('max_order_usdc') or 0) == 10.0
assert st.get('collateral_usdc') is not None, '余额未刷新'
tg = st.get('telegram') or {{}}
if {expect_telegram!r}:
    assert tg.get('enabled') is True, f"Telegram 未启用: {{tg}}"
print('=== 合并服务 status.json 摘要 ===')
summary_out = {{
    'label': {LABEL!r},
    'pid': st.get('pid'),
    'strategies': st.get('strategies'),
    'symbols': st.get('symbols'),
    'preopen_symbols': st.get('preopen_symbols'),
    'inplay_shadow': ip,
    'inplay_stake_usdc_by_symbol': st.get('inplay_stake_usdc_by_symbol'),
    'collateral_usdc': st.get('collateral_usdc'),
    'sizing_mode': st.get('sizing_mode'),
    'base_stake_usdc': st.get('base_stake_usdc'),
    'max_order_usdc': st.get('max_order_usdc'),
    'feeds': {{sym: feeds.get(sym) for sym in symbols}},
    'telegram': tg,
}}
print(json.dumps(summary_out, ensure_ascii=False, indent=2))
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def fetch_status(*, host: str = HOST, target: str = "all") -> dict[str, Any]:
    profiles, symbols = _service_profiles(target)
    strat_ids = [p.strategy_id for p in profiles]
    res = ssh_python(
        f"""
import json, pathlib, subprocess

root = pathlib.Path({REMOTE!r})
procs = subprocess.run(
    ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
    capture_output=True,
    text=True,
).stdout.strip()
live_pids = {{int(line.split()[0]) for line in procs.splitlines() if line.split()[0].isdigit()}}

st_path = root / 'data/live/status.json'
st = json.loads(st_path.read_text()) if st_path.exists() else None
log_path = root / 'logs/live.log'
log_tail = log_path.read_text().splitlines()[-20:] if log_path.exists() else []
alive = bool(st and st.get('pid') in live_pids)
print(json.dumps({{
    'procs': procs,
    'services': {{'live': {{'name': 'live', 'strategies': {strat_ids!r}, 'symbols': {symbols!r},
        'label': {LABEL!r}, 'alive': alive, 'status': st, 'log_tail': log_tail}}}},
}}, ensure_ascii=False))
""",
        host=host,
    )
    return json.loads(res.stdout)


def show_status(*, host: str = HOST, target: str = "all") -> None:
    data = fetch_status(host=host, target=target)
    print("进程:", data.get("procs") or "(未运行)")
    for name, svc in (data.get("services") or {}).items():
        print(f"=== [{name.upper()}] alive={svc.get('alive')} ({svc.get('label')}) ===")
        if svc.get("status"):
            print(json.dumps(svc["status"], ensure_ascii=False, indent=2))
        tail = svc.get("log_tail") or []
        if tail:
            print(f"--- {name} log (tail 15) ---")
            print("\n".join(str(x) for x in tail[-15:]))


def show_report(*, host: str = HOST, target: str = "all") -> None:
    _service_profiles(target)
    res = ssh_python(
        f"""
import subprocess
proc = subprocess.run(
        [
            {REMOTE!r} + '/.venv/bin/python',
            '-m',
            'predict.strategies.preopen_alpha.live',
            '--report-only',
            '--data-dir', {REMOTE!r} + '/data/live',
        ],
        cwd={REMOTE!r},
        capture_output=True,
        text=True,
    )
print(proc.stdout.strip())
if proc.stderr:
    print(proc.stderr.strip())
""",
        host=host,
    )
    print(res.stdout.strip())


def stop_service(
    *, host: str = HOST, target: str = "all", include_legacy: bool = True
) -> None:
    _service_profiles(target)
    labels = [LABEL]
    if include_legacy:
        labels.extend(LEGACY_LABELS)
    res = ssh_python(
        f"""
import os, subprocess
domain = f'gui/{{os.getuid()}}'
for lbl in {labels!r}:
    subprocess.run(['launchctl', 'bootout', domain + '/' + lbl], capture_output=True)
    print('已停止实盘服务:', lbl)
""",
        host=host,
    )
    print(res.stdout.strip())
