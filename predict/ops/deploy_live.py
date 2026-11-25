"""Mac mini 实盘服务（preopen-alpha-5m v7.1-Clean）部署、探针、安全切换与运维模块。"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

from ..core.notify import resolve_telegram_credentials

ROOT = Path(__file__).resolve().parents[2]
HOST = "macmini"
REMOTE = "/Users/elysioneins/preopen-live"
LABEL = "com.elysioneins.preopen-live"
OLD_TWAP_ROOT = "/Users/elysioneins/twap-exec"
OLD_TWAP_LABEL = "com.elysioneins.twap-exec"
OLD_PAPER_LABEL = "com.elysioneins.preopen-paper"
ENV_FILE = "/Users/elysioneins/twap-exec/.env"


def ssh_python(
    code: str, *, host: str = HOST, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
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
        check=check,
    )


def build_bundle() -> bytes:
    """打包部署所需的代码与 v7 模型文件（绝不包含本地 .env 或历史大文件）。"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in (
            "pyproject.toml",
            "uv.lock",
            "data/preopen_alpha_eth_model.json",
            "data/preopen_alpha_btc_model.json",
        ):
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"缺少必要部署文件: {src}")
            tar.add(src, arcname=rel)

        predict_dir = ROOT / "predict"
        for path in sorted(predict_dir.rglob("*")):
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            tar.add(path, arcname=str(path.relative_to(ROOT)))
    return buf.getvalue()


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
assert float(info.get('collateral_usdc', 0.0)) >= 25.0, f"余额不足: {{info.get('collateral_usdc')}}"
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def run_readonly_probe(*, host: str = HOST, probe_secs: int = 22) -> None:
    print(
        f"[4/6] 运行 {probe_secs}s 只读行情探针，验证五路 WS（含永续双流）与 1750 根 K 线 ...",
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
        '--symbols', 'ETH,BTC',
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
assert st.get('strategy_variant') == 'v7.1-Clean'
feeds = st['feeds']
clob_age = feeds['clob_age_ms']
assert clob_age is not None and clob_age < 15000, f"CLOB异常: {{clob_age}}"
assert feeds['books_cached'] >= 4, f"订单簿数量不足: {{feeds['books_cached']}}"
keys = (
    'bars_1m', 'perp_bars_1m', 'binance_age_ms', 'perp_age_ms',
    'perp_book_age_ms', 'chainlink_age_ms', 'twap60_age_ms',
)
for sym in ('ETH', 'BTC'):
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
print('只读探针全链路通过:', json.dumps({{
    'variant': st.get('strategy_variant'),
    'clob_age_ms': clob_age,
    'books_cached': feeds['books_cached'],
    'ETH': {{k: feeds['ETH'][k] for k in keys}},
    'BTC': {{k: feeds['BTC'][k] for k in keys}},
}}, ensure_ascii=False))
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def safe_stop_legacy_and_start_live(
    *,
    host: str = HOST,
    telegram: bool = True,
    telegram_include_skips: bool = True,
) -> None:
    print(
        "[5/6] 核验在途订单清零 -> 平滑滚动重启 preopen-live LaunchAgent ...",
        flush=True,
    )
    extra_args: list[str] = []
    if telegram:
        extra_args.append("--telegram")
        if telegram_include_skips:
            extra_args.append("--telegram-include-skips")
    res = ssh_python(
        f"""
import datetime, os, pathlib, plistlib, sqlite3, subprocess, time

old_root = pathlib.Path({OLD_TWAP_ROOT!r})
live_root = pathlib.Path({REMOTE!r})
domain = f'gui/{{os.getuid()}}'
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')

# 1) 核验当前 live.sqlite3 无 submitting / unknown_after_error 在途订单
live_db = live_root / 'data' / 'live' / 'live.sqlite3'
if live_db.exists():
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
            raise SystemExit(f'中止升级: 实盘账本存在 {{n_unk}} 笔 unknown_after_error 订单')
        if n_sub == 0:
            break
        print(f'等待当前实盘 submitting 订单完成 ({{n_sub}}) ...')
        time.sleep(1.5)
    else:
        raise SystemExit('中止升级: 等待实盘 submitting 订单超时')

# 2) 确保旧 twap-exec 与旧 preopen-paper 已停止
subprocess.run(['launchctl', 'bootout', domain + '/' + {OLD_TWAP_LABEL!r}], capture_output=True)
subprocess.run(['launchctl', 'bootout', domain + '/' + {OLD_PAPER_LABEL!r}], capture_output=True)

# 3) 安全停止当前 preopen-live 并等待进程完全退出（最长 20s）
subprocess.run(['launchctl', 'bootout', domain + '/' + {LABEL!r}], capture_output=True)
for _ in range(40):
    l_run = subprocess.run(
        ['pgrep', '-f', 'predict.strategies.preopen_alpha.live|preopen live'],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not l_run:
        break
    time.sleep(0.5)
assert not l_run, f'旧 preopen-live 进程未退出: {{l_run}}'
print('旧 preopen-live 已安全退出，准备启动新版本')

# 4) 写入并启动 com.elysioneins.preopen-live LaunchAgent（使用 Typer CLI）
data_dir = live_root / 'data' / 'live'
log_dir = live_root / 'logs'
data_dir.mkdir(parents=True, exist_ok=True)
log_dir.mkdir(parents=True, exist_ok=True)

prog_args = [
    '/usr/bin/caffeinate',
    '-is',
    str(live_root / '.venv/bin/predict'),
    'preopen',
    'live',
    '--execute',
    '--yes',
    '--env-file', {ENV_FILE!r},
    '--symbols', 'ETH,BTC',
    '--duration-hours', '0',
    '--sizing-mode', 'dynamic',
    '--stake', '10',
    '--min-stake-mult', '0.40',
    '--max-stake-mult', '2.20',
    '--max-order-usdc', '22',
    '--daily-loss-limit', '50',
    '--min-cash-reserve', '2',
    '--order-type', 'FAK',
    '--min-ev', '0.02',
    '--min-ask', '0.25',
    '--max-ask', '0.66',
    '--max-vol-shock', '0.80',
    '--trigger-secs', '45.0',
    '--early-cutoff-secs', '20.0',
    '--min-secs', '1.0',
    '--scan-interval', '1.5',
    '--confirm-scans', '2',
    '--instant-ev', '0.045',
    '--data-dir', str(data_dir),
    '--log-file', str(log_dir / 'live.log'),
] + {extra_args!r}

settings = {{
    'Label': {LABEL!r},
    'ProgramArguments': prog_args,
    'WorkingDirectory': str(live_root),
    'RunAtLoad': True,
    'KeepAlive': {{'SuccessfulExit': False}},
    'StandardOutPath': str(log_dir / 'stdout.log'),
    'StandardErrorPath': str(log_dir / 'stderr.log'),
    'EnvironmentVariables': {{
        'PYTHONUNBUFFERED': '1',
        'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin',
    }},
}}
plist = pathlib.Path.home() / 'Library/LaunchAgents' / ({LABEL!r} + '.plist')
plist.parent.mkdir(parents=True, exist_ok=True)
tmp = plist.with_suffix('.plist.tmp')
tmp.write_bytes(plistlib.dumps(settings))
tmp.replace(plist)

subprocess.run(['launchctl', 'bootstrap', domain, str(plist)], check=True)
print('已启动实盘 LaunchAgent:', {LABEL!r}, 'stamp=', stamp)
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def verify_live_running(*, host: str = HOST, expect_telegram: bool = True) -> None:
    print("[6/6] 等待新进程预热并核验心跳、余额、永续双流 WS 与 Telegram 推送 ...", flush=True)
    time.sleep(10)
    res = ssh_python(
        f"""
import json, pathlib, subprocess, time

root = pathlib.Path({REMOTE!r})
st_path = root / 'data/live/status.json'
log_path = root / 'logs/live.log'
err_path = root / 'logs/stderr.log'

procs = subprocess.run(
    ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
    capture_output=True,
    text=True,
).stdout.strip()
print('=== 实盘进程 ===')
print(procs or '(未发现进程)')

if not procs:
    if err_path.exists():
        print('=== stderr.log ===')
        print(err_path.read_text()[-2500:])
    raise SystemExit('实盘进程未运行')

live_pids = {{int(line.split()[0]) for line in procs.splitlines() if line.split()[0].isdigit()}}
st = None
for _ in range(25):
    if st_path.exists():
        cand = json.loads(st_path.read_text())
        feeds = cand.get('feeds') or {{}}
        eth_pk = (feeds.get('ETH') or {{}}).get('perp_age_ms')
        btc_pk = (feeds.get('BTC') or {{}}).get('perp_age_ms')
        if (
            cand.get('pid') in live_pids
            and (time.time() - cand.get('ts', 0)) < 20
            and eth_pk is not None
            and btc_pk is not None
            and eth_pk < 5000
            and btc_pk < 5000
        ):
            st = cand
            break
    time.sleep(1.0)

assert st is not None, '等待新进程 status.json 与永续双流就绪超时'
age = time.time() - st['ts']
assert age < 20, f'心跳超时: {{age:.1f}}s'
assert st.get('mode') == 'real_live', f"模式异常: {{st.get('mode')}}"
assert st.get('risk_allowed') is True, f"风控阻断: {{st.get('risk_block_reason')}}"
assert st.get('collateral_usdc') is not None, '余额未刷新'

feeds = st.get('feeds') or {{}}
for sym in ('ETH', 'BTC'):
    pk = (feeds.get(sym) or {{}}).get('perp_age_ms')
    assert pk is not None and pk < 5000, f'{{sym}} perp_age_ms 异常: {{pk}}'

tg = st.get('telegram') or {{}}
if {expect_telegram!r}:
    assert tg.get('enabled') is True, f'Telegram 未启用: {{tg}}'

print('=== status.json 摘要 ===')
print(json.dumps({{
    'mode': st['mode'],
    'pid': st.get('pid'),
    'strategy_variant': st.get('strategy_variant'),
    'wallet': st.get('wallet'),
    'collateral_usdc': st.get('collateral_usdc'),
    'risk_allowed': st.get('risk_allowed'),
    'telegram': tg,
    'clob_age_ms': feeds.get('clob_age_ms'),
    'ETH_perp_age_ms': (feeds.get('ETH') or {{}}).get('perp_age_ms'),
    'BTC_perp_age_ms': (feeds.get('BTC') or {{}}).get('perp_age_ms'),
    'live_summary': st.get('live_summary'),
}}, ensure_ascii=False, indent=2))

if log_path.exists():
    print('=== live.log (尾部 15 行) ===')
    print('\\n'.join(log_path.read_text().splitlines()[-15:]))
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def fetch_status(*, host: str = HOST) -> dict[str, object]:
    res = ssh_python(
        f"""
import json, pathlib, subprocess
root = pathlib.Path({REMOTE!r})
procs = subprocess.run(
    ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
    capture_output=True,
    text=True,
).stdout.strip()
st_path = root / 'data/live/status.json'
st = json.loads(st_path.read_text()) if st_path.exists() else None
log_path = root / 'logs/live.log'
log_tail = log_path.read_text().splitlines()[-20:] if log_path.exists() else []
print(json.dumps({{'procs': procs, 'status': st, 'log_tail': log_tail}}, ensure_ascii=False))
""",
        host=host,
    )
    return json.loads(res.stdout)


def show_status(*, host: str = HOST) -> None:
    data = fetch_status(host=host)
    print("进程:", data.get("procs") or "(未运行)")
    if data.get("status"):
        print(json.dumps(data["status"], ensure_ascii=False, indent=2))
    tail = data.get("log_tail") or []
    if tail:
        print("=== live.log (尾部 20 行) ===")
        print("\n".join(str(x) for x in tail))


def show_report(*, host: str = HOST) -> None:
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


def stop_service(*, host: str = HOST) -> None:
    res = ssh_python(
        f"""
import os, subprocess
domain = f'gui/{{os.getuid()}}'
subprocess.run(['launchctl', 'bootout', domain + '/' + {LABEL!r}], capture_output=True)
print('已停止实盘服务:', {LABEL!r})
""",
        host=host,
    )
    print(res.stdout.strip())
