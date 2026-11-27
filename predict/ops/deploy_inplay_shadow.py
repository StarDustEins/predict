"""Mac mini 独立隔离的 ETH 盘中捡漏影子服务（com.elysioneins.eth-inplay-shadow）运维模块。

安全硬约束：
1. 物理隔离在 /Users/elysioneins/eth-inplay-shadow，绝不触碰 /Users/elysioneins/preopen-live。
2. 绝不停止、重启或修改 com.elysioneins.preopen-live 实盘服务。
3. 影子 .env 仅含 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，严禁写入任何私钥或交易凭证。
4. 仅运行 `predict preopen paper --inplay-only`（只读影子，绝无 --execute）。
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

from ..core.notify import resolve_telegram_credentials
from ..strategies.preopen_alpha.paper.constants import ALL_INPLAY_SYMBOLS
from .deploy_live import ENV_FILE as LIVE_SOURCE_ENV_FILE
from .deploy_live import HOST, ROOT, ssh_python

REMOTE = "/Users/elysioneins/eth-inplay-shadow"
LABEL = "com.elysioneins.eth-inplay-shadow"
DEFAULT_INPLAY_SYMBOLS = ",".join(ALL_INPLAY_SYMBOLS)
SHADOW_ENV_FILE = f"{REMOTE}/.env"
SHADOW_DATA_DIR = f"{REMOTE}/data/shadow"
SHADOW_LOG_FILE = f"{REMOTE}/logs/shadow.log"
FORBIDDEN_ENV_KEYS = (
    "PRIVATE_KEY",
    "POLYMARKET_PRIVATE_KEY",
    "CLOB_API_KEY",
    "CLOB_SECRET",
    "CLOB_PASSPHRASE",
    "FUNDER",
    "MNEMONIC",
    "SEED",
)


def parse_inplay_symbols(symbols: str = DEFAULT_INPLAY_SYMBOLS) -> list[str]:
    out: list[str] = []
    for tok in str(symbols).split(","):
        sym = tok.strip().upper()
        if sym and sym not in out:
            out.append(sym)
    if not out:
        raise ValueError("symbols 不能为空")
    return out


def build_inplay_bundle() -> bytes:
    """打包全币种盘中影子运行所需的代码与模型文件（不含任何 .env 或历史大文件）。"""
    required_files = [
        "pyproject.toml",
        "uv.lock",
        "data/inplay_tail_eth_model.json",
    ]
    optional_files = [
        "data/inplay_tail_btc_model.json",
        "data/preopen_alpha_eth_model.json",
        "data/preopen_alpha_btc_model.json",
        "data/preopen_alpha_eth_model_calibration.json",
        "data/preopen_alpha_btc_model_calibration.json",
    ]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in required_files:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"缺少必要部署文件: {src}")
            tar.add(src, arcname=rel)

        for rel in optional_files:
            src = ROOT / rel
            if src.exists():
                tar.add(src, arcname=rel)

        predict_dir = ROOT / "predict"
        for path in sorted(predict_dir.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            tar.add(path, arcname=str(path.relative_to(ROOT)))
    return buf.getvalue()


def sync_bundle(*, host: str = HOST) -> None:
    """上传代码与模型到独立影子目录（不触碰 preopen-live）。"""
    payload = build_inplay_bundle()
    print(
        f"[1/5] 上传全币种盘中影子代码包 ({len(payload) / 1024:.1f} KB) -> {host}:{REMOTE}",
        flush=True,
    )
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


def sync_telegram_only_env(
    *, host: str = HOST, local_env_file: Path | None = None
) -> bool:
    """生成仅含 TELEGRAM_BOT_TOKEN/CHAT_ID 的隔离 .env（严禁复制任何私钥）。"""
    tok, cid = resolve_telegram_credentials(env_path=local_env_file)
    res = ssh_python(
        f"""
import os, pathlib

dst = pathlib.Path({SHADOW_ENV_FILE!r})
dst.parent.mkdir(parents=True, exist_ok=True)
tok = {tok!r}
cid = {cid!r}

if not tok or not cid:
    src = pathlib.Path({LIVE_SOURCE_ENV_FILE!r})
    if src.exists():
        for raw in src.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == 'TELEGRAM_BOT_TOKEN' and not tok:
                tok = v
            elif k == 'TELEGRAM_CHAT_ID' and not cid:
                cid = v

if not tok or not cid:
    if dst.exists():
        dst.unlink()
    print('NO_TG')
else:
    content = f'TELEGRAM_BOT_TOKEN={{tok}}\\nTELEGRAM_CHAT_ID={{cid}}\\n'
    dst.write_text(content, encoding='utf-8')
    os.chmod(dst, 0o600)
    # 安全复核：确认绝对不含任何私钥字段
    text_u = dst.read_text(encoding='utf-8').upper()
    for bad in {FORBIDDEN_ENV_KEYS!r}:
        assert bad not in text_u, f'安全拦截: 影子 .env 不允许包含 {{bad}}'
    print('OK_TG')
""",
        host=host,
    )
    out = res.stdout.strip()
    if out == "OK_TG":
        print(f"[2/5] 已写入 Telegram 专用隔离 .env ({SHADOW_ENV_FILE}，零私钥)", flush=True)
        return True
    print("[2/5] 未检测到 Telegram 凭证，影子服务将以无推送模式运行", flush=True)
    return False


def install_env(*, host: str = HOST) -> None:
    print("[3/5] 同步独立 uv 虚拟环境 ...", flush=True)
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


def _shadow_program_args(
    *,
    symbols: str = DEFAULT_INPLAY_SYMBOLS,
    profile: str = "universal",
    stake: float = 10.0,
    maker_shadow: bool = True,
    telegram: bool = True,
) -> list[str]:
    inplay_list = parse_inplay_symbols(symbols)
    feed_list = list(inplay_list)
    if "BTC" not in feed_list:
        feed_list.append("BTC")
    args = [
        "/usr/bin/caffeinate",
        "-is",
        f"{REMOTE}/.venv/bin/predict",
        "preopen",
        "paper",
        "--symbols",
        ",".join(feed_list),
        "--inplay-shadow",
        "--inplay-only",
        "--inplay-symbols",
        ",".join(inplay_list),
        "--inplay-profile",
        profile,
        "--no-inplay-module-a",
        "--inplay-stake",
        f"{stake:g}",
        "--duration-hours",
        "0",
        "--env-file",
        SHADOW_ENV_FILE,
        "--data-dir",
        SHADOW_DATA_DIR,
        "--log-file",
        SHADOW_LOG_FILE,
    ]
    if maker_shadow:
        args.append("--inplay-maker-shadow")
    if telegram:
        args.append("--telegram")
    return args


def start_shadow_service(
    *,
    host: str = HOST,
    symbols: str = DEFAULT_INPLAY_SYMBOLS,
    profile: str = "universal",
    stake: float = 10.0,
    maker_shadow: bool = True,
    telegram: bool = True,
) -> None:
    inplay_list = parse_inplay_symbols(symbols)
    prog_args = _shadow_program_args(
        symbols=",".join(inplay_list),
        profile=profile,
        stake=stake,
        maker_shadow=maker_shadow,
        telegram=telegram,
    )
    print(
        f"[4/5] 启动隔离影子 LaunchAgent ({LABEL}, profile={profile}, "
        f"symbols={','.join(inplay_list)}) ...",
        flush=True,
    )
    res = ssh_python(
        f"""
import os, pathlib, plistlib, subprocess, time

root = pathlib.Path({REMOTE!r})
data_dir = pathlib.Path({SHADOW_DATA_DIR!r})
log_dir = root / 'logs'
data_dir.mkdir(parents=True, exist_ok=True)
log_dir.mkdir(parents=True, exist_ok=True)
uid = os.getuid()
domains = [f'user/{{uid}}', f'gui/{{uid}}']

# 仅停止本影子服务自身，绝不触碰 preopen-live
for dom in domains:
    subprocess.run(['launchctl', 'bootout', dom + '/' + {LABEL!r}], capture_output=True)
for _ in range(30):
    ps = subprocess.run(
        ['pgrep', '-fl', 'eth-inplay-shadow'],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if not [line for line in ps if 'predict' in line]:
        break
    time.sleep(0.3)

settings = {{
    'Label': {LABEL!r},
    'ProgramArguments': {prog_args!r},
    'WorkingDirectory': str(root),
    'RunAtLoad': True,
    'LimitLoadToSessionType': 'Background',
    'ThrottleInterval': 30,
    'KeepAlive': {{'SuccessfulExit': False}},
    'StandardOutPath': str(log_dir / 'stdout_shadow.log'),
    'StandardErrorPath': str(log_dir / 'stderr_shadow.log'),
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
boot_ok = False
last_err = ''
for dom in domains:
    r = subprocess.run(['launchctl', 'bootstrap', dom, str(plist)], capture_output=True, text=True)
    if r.returncode == 0:
        print(f'已启动影子服务 ({{dom}}):', {LABEL!r})
        boot_ok = True
        break
    last_err = f'{{dom}}: rc={{r.returncode}} {{(r.stderr or r.stdout).strip()}}'
if not boot_ok:
    raise RuntimeError(f'launchctl bootstrap failed: {{last_err}}')
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)


def verify_shadow_running(
    *,
    host: str = HOST,
    expected_symbols: list[str] | None = None,
    expected_profile: str = "universal",
    expect_maker: bool = True,
    expect_telegram: bool = True,
) -> dict[str, Any]:
    exp_syms = expected_symbols or list(ALL_INPLAY_SYMBOLS)
    print(
        f"[5/5] 核验影子进程、全币种行情 ({','.join(exp_syms)})、"
        "CLOB盘口与 preopen-live 无干扰 ...",
        flush=True,
    )
    time.sleep(10)
    res = ssh_python(
        f"""
import json, pathlib, subprocess, time

root = pathlib.Path({REMOTE!r})
st_path = pathlib.Path({SHADOW_DATA_DIR!r}) / 'status.json'
env_path = pathlib.Path({SHADOW_ENV_FILE!r})
exp_syms = {exp_syms!r}

# 1) 核验影子 .env 无私钥
if env_path.exists():
    txt_u = env_path.read_text(encoding='utf-8').upper()
    for bad in {FORBIDDEN_ENV_KEYS!r}:
        assert bad not in txt_u, f'安全异常: 影子 .env 包含 {{bad}}'

# 2) 核验影子进程存活
procs = subprocess.run(
    ['pgrep', '-fl', 'eth-inplay-shadow'],
    capture_output=True,
    text=True,
).stdout.strip()
shadow_lines = [ln for ln in procs.splitlines() if 'predict' in ln]
if not shadow_lines:
    err_p = root / 'logs' / 'stderr_shadow.log'
    if err_p.exists():
        print(err_p.read_text()[-1500:])
    raise SystemExit('影子进程未运行')
shadow_pids = {{int(ln.split()[0]) for ln in shadow_lines if ln.split()[0].isdigit()}}

st = None
for _ in range(35):
    st = json.loads(st_path.read_text()) if st_path.exists() else None
    feeds = (st or {{}}).get('feeds') or {{}}
    all_fresh = True
    for s in exp_syms:
        sf = feeds.get(s) or {{}}
        if not (
            sf.get('binance_age_ms') is not None
            and sf.get('binance_age_ms') < 10000
            and sf.get('chainlink_age_ms') is not None
            and sf.get('chainlink_age_ms') < 20000
            and sf.get('twap60_age_ms') is not None
            and sf.get('twap60_age_ms') < 20000
        ):
            all_fresh = False
            break
    fresh = all_fresh and feeds.get('books_cached', 0) >= max(2, 2 * len(exp_syms))
    if st and st.get('pid') in shadow_pids and time.time() - st.get('ts', 0) < 20 and fresh:
        break
    time.sleep(1.0)

assert st and st.get('pid') in shadow_pids, '影子 status.json/PID 未就绪'
assert st.get('mode') == 'paper_readonly', f"模式异常: {{st.get('mode')}}"
ip = st.get('inplay_shadow') or {{}}
assert ip.get('enabled') is True, 'inplay_shadow 未启用'
assert ip.get('inplay_only') is True, 'inplay_only 未启用'
assert ip.get('profile') == {expected_profile!r}, f"profile 不匹配: {{ip.get('profile')}}"
assert ip.get('symbols') == exp_syms, f"inplay symbols 异常: {{ip.get('symbols')}} != {{exp_syms}}"
if {expect_maker!r}:
    assert ip.get('maker_shadow_enabled') is True, 'maker_shadow 未启用'
tg = st.get('telegram') or {{}}
if {expect_telegram!r}:
    assert tg.get('enabled') is True, f"Telegram 未启用: {{tg}}"

# 3) 只读检查线上 preopen-live 仍安然无恙
live_procs = subprocess.run(
    ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
    capture_output=True,
    text=True,
).stdout.strip()

feeds_out = {{
    'clob_age_ms': feeds.get('clob_age_ms'),
    'books_cached': feeds.get('books_cached'),
}}
for s in exp_syms:
    sf = feeds.get(s) or {{}}
    feeds_out[s] = {{
        k: sf.get(k)
        for k in (
            'bars_1m', 'perp_bars_1m', 'binance_age_ms', 'perp_age_ms',
            'chainlink_age_ms', 'twap60_age_ms', 'open_ref', 'open_ref_reliable',
        )
    }}

out = {{
    'label': {LABEL!r},
    'pid': st.get('pid'),
    'mode': st.get('mode'),
    'inplay_shadow': {{
        'profile': ip.get('profile'),
        'symbols': ip.get('symbols'),
        'module_a': ip.get('module_a_enabled'),
        'module_b': ip.get('module_b_enabled'),
        'maker_shadow': ip.get('maker_shadow_enabled'),
        'stake_usdc': ip.get('snipe_stake_usdc'),
    }},
    'feeds': feeds_out,
    'telegram': tg,
    'preopen_live_untouched': bool(live_procs),
    'preopen_live_procs': live_procs,
}}
print(json.dumps(out, ensure_ascii=False, indent=2))
""",
        host=host,
    )
    print(res.stdout.strip(), flush=True)
    return json.loads(res.stdout)


def fetch_shadow_status(*, host: str = HOST) -> dict[str, Any]:
    res = ssh_python(
        f"""
import json, pathlib, subprocess

st_path = pathlib.Path({SHADOW_DATA_DIR!r}) / 'status.json'
log_path = pathlib.Path({SHADOW_LOG_FILE!r})
mk_path = pathlib.Path({SHADOW_DATA_DIR!r}) / 'inplay_markouts.jsonl'

procs = subprocess.run(
    ['pgrep', '-fl', 'eth-inplay-shadow'],
    capture_output=True,
    text=True,
).stdout.strip()
shadow_lines = [ln for ln in procs.splitlines() if 'predict' in ln]
shadow_pids = {{int(ln.split()[0]) for ln in shadow_lines if ln.split()[0].isdigit()}}

st = json.loads(st_path.read_text()) if st_path.exists() else None
alive = bool(st and st.get('pid') in shadow_pids)
log_tail = log_path.read_text().splitlines()[-25:] if log_path.exists() else []
markout_rows = (
    sum(1 for _ in mk_path.open('r', encoding='utf-8')) if mk_path.exists() else 0
)

live_procs = subprocess.run(
    ['pgrep', '-fl', 'preopen live|predict.strategies.preopen_alpha.live'],
    capture_output=True,
    text=True,
).stdout.strip()

print(json.dumps({{
    'label': {LABEL!r},
    'alive': alive,
    'procs': shadow_lines,
    'status': st,
    'markout_rows': markout_rows,
    'log_tail': log_tail,
    'preopen_live_alive': bool(live_procs),
}}, ensure_ascii=False))
""",
        host=host,
    )
    return json.loads(res.stdout)


def show_shadow_report(*, host: str = HOST) -> None:
    res = ssh_python(
        f"""
import json, pathlib, subprocess

proc = subprocess.run(
    [
        {REMOTE!r} + '/.venv/bin/python',
        '-m',
        'predict.strategies.preopen_alpha.paper',
        '--report-only',
        '--data-dir', {SHADOW_DATA_DIR!r},
    ],
    cwd={REMOTE!r},
    capture_output=True,
    text=True,
)
print(proc.stdout.strip())
if proc.stderr:
    print(proc.stderr.strip())

mk_path = pathlib.Path({SHADOW_DATA_DIR!r}) / 'inplay_markouts.jsonl'
if mk_path.exists():
    rows = [
        json.loads(ln)
        for ln in mk_path.read_text(encoding='utf-8').splitlines()
        if ln.strip()
    ]
    if rows:
        print('\\n[盘中 Taker 到达滑点 Markouts]')
        for h in (0.25, 1.0, 5.0):
            sub = [
                r for r in rows
                if abs(float(r.get('horizon_secs', -1)) - h) < 1e-6
                and r.get('status') == 'ok'
            ]
            if not sub:
                continue
            fills = [r for r in sub if r.get('would_fill_fak')]
            slips = [
                float(r['arrival_slip_px'])
                for r in fills
                if r.get('arrival_slip_px') is not None
            ]
            avg_slip = sum(slips) / len(slips) if slips else 0.0
            print(
                f'  +{{h:.2f}}s: 样本={{len(sub)}} | FAK可成交={{len(fills)}} '
                f'({{len(fills) / len(sub) * 100:.1f}}%) | 均到达滑点={{avg_slip * 100:+.2f}}c'
            )
""",
        host=host,
    )
    print(res.stdout.strip())


def stop_shadow_service(*, host: str = HOST) -> None:
    res = ssh_python(
        f"""
import os, subprocess
uid = os.getuid()
for dom in (f'user/{{uid}}', f'gui/{{uid}}'):
    subprocess.run(['launchctl', 'bootout', dom + '/' + {LABEL!r}], capture_output=True)
print('已停止盘中影子服务:', {LABEL!r})
""",
        host=host,
    )
    print(res.stdout.strip())
