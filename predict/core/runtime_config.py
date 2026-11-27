"""Safe hot-reloadable runtime parameter registry, validator, and local/remote I/O."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..ops.deploy_live import HOST, REMOTE
from ..strategies.preopen_alpha.profiles import (
    ALL_INPLAY_SYMBOLS,
    SERVICE_DATA_SUBPATH,
    STRATEGY_REGISTRY,
)
from .util import atomic_write_json, utc_iso

ParamKind = Literal["float", "int", "bool", "symbols"]
ALLOWED_SYMBOLS = ALL_INPLAY_SYMBOLS


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: ParamKind
    min_val: float | None
    max_val: float | None
    description: str


PARAM_SPECS: dict[str, ParamSpec] = {
    # Signal & orderbook thresholds
    "min_ev": ParamSpec("min_ev", "float", 0.005, 0.20, "最低净期望 EV 门槛"),
    "min_ask": ParamSpec("min_ask", "float", 0.01, 0.95, "最低允许买入 Ask 价格"),
    "max_ask": ParamSpec("max_ask", "float", 0.02, 0.99, "最高允许买入 Ask 价格"),
    "max_spread": ParamSpec("max_spread", "float", 0.01, 0.15, "盘口最大允许价差"),
    "tick_buffer": ParamSpec("tick_buffer", "float", 0.0, 0.05, "FAK 限价保护向上滑点缓冲"),
    "max_vol_shock": ParamSpec("max_vol_shock", "float", 0.25, 2.00, "1h/7d 波动冲击硬熔断上限"),
    "tilt_weight": ParamSpec(
        "tilt_weight", "float", 0.10, 1.50, "残差 alpha_tilt 融合权重(防先验重复计入)"
    ),
    "allow_contrarian": ParamSpec(
        "allow_contrarian",
        "bool",
        None,
        None,
        "是否允许中低价区间(min_ask<=ask<0.47)逆先验均值回归开仓",
    ),
    "btc_opp_mult": ParamSpec(
        "btc_opp_mult", "float", 0.0, 1.50, "ETH 遇 BTC 逆势时的仓位衰减系数"
    ),
    # Scan timing & confirmation
    "trigger_secs": ParamSpec("trigger_secs", "float", 10.0, 58.0, "开盘前开始扫描秒数"),
    "early_confirm_cutoff_secs": ParamSpec(
        "early_confirm_cutoff_secs", "float", 5.0, 50.0, "早段禁免等与置信衰减分界秒数"
    ),
    "scan_interval_secs": ParamSpec("scan_interval_secs", "float", 0.5, 5.0, "扫描间隔(秒)"),
    "confirm_scans": ParamSpec("confirm_scans", "int", 1, 6, "连续确认次数"),
    "instant_ev": ParamSpec("instant_ev", "float", 0.02, 0.25, "晚段免等待强信号 EV 阈值"),
    # Sizing & bounded risk guardrails
    "stake_usdc": ParamSpec("stake_usdc", "float", 2.0, 25.0, "基准单笔金额(USDC)"),
    "min_stake_mult": ParamSpec("min_stake_mult", "float", 0.20, 1.50, "动态仓位最低倍数"),
    "max_stake_mult": ParamSpec("max_stake_mult", "float", 0.50, 3.00, "动态仓位最高倍数"),
    "max_order_usdc": ParamSpec("max_order_usdc", "float", 5.0, 30.0, "单笔硬上限(USDC)"),
    "max_equity_pct": ParamSpec(
        "max_equity_pct", "float", 0.03, 1.00, "单笔占可用余额上限比例(定额10u时可设1.0)"
    ),
    "daily_loss_limit_usdc": ParamSpec(
        "daily_loss_limit_usdc", "float", 10.0, 100.0, "共享钱包 UTC 当日最大净亏损熔断(USDC)"
    ),
    "session_drawdown_limit_usdc": ParamSpec(
        "session_drawdown_limit_usdc", "float", 0.0, 100.0, "共享钱包 UTC 日峰值回撤熔断；0=关闭"
    ),
    "rolling_24h_loss_limit_usdc": ParamSpec(
        "rolling_24h_loss_limit_usdc", "float", 0.0, 200.0, "共享钱包滚动24h净亏损熔断；0=关闭"
    ),
    "max_consecutive_losses": ParamSpec(
        "max_consecutive_losses", "int", 0, 20, "共享钱包连续亏损冷却触发笔数；0=关闭"
    ),
    "max_same_side_losses": ParamSpec(
        "max_same_side_losses", "int", 0, 20, "共享钱包同向(YES/NO)连续亏损冷却笔数；0=关闭"
    ),
    "consecutive_loss_cooldown_secs": ParamSpec(
        "consecutive_loss_cooldown_secs", "float", 60.0, 14400.0, "连续亏损后的新开仓冷却秒数"
    ),
    "min_cash_reserve_usdc": ParamSpec(
        "min_cash_reserve_usdc", "float", 0.0, 20.0, "钱包保留最低缓冲(USDC)"
    ),
    # Operational switches & notifications
    "accepting_new": ParamSpec(
        "accepting_new",
        "bool",
        None,
        None,
        "是否允许实盘新开仓(仅限实盘，关闭时不影响影子盘、结算与赎回)",
    ),
    "enabled_symbols": ParamSpec(
        "enabled_symbols", "symbols", None, None, "允许开仓的标的列表(如 ETH,BTC 或 ETH)"
    ),
    "telegram_include_skips": ParamSpec(
        "telegram_include_skips", "bool", None, None, "是否推送 SKIP 跳过决策"
    ),
    "telegram_card_refresh_secs": ParamSpec(
        "telegram_card_refresh_secs", "float", 10.0, 120.0, "底部状态卡片原地刷新间隔(秒)"
    ),
}


# Per-strategy hot-overridable params (subset of PARAM_SPECS) plus the "enabled" toggle.
STRATEGY_OVERRIDABLE_PARAMS: tuple[str, ...] = (
    "min_ev",
    "min_ask",
    "max_ask",
    "max_spread",
    "tick_buffer",
    "tilt_weight",
    "max_vol_shock",
    "allow_contrarian",
    "stake_usdc",
    "max_order_usdc",
)


def _coerce_bool(name: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"参数 {name} 需要布尔值 (true/false)，收到: {raw!r}")


def normalize_strategy_symbol(key: str) -> str:
    """Resolve a strategy id (``eth-5min``), alias (``eth``), or symbol (``ETH``) to symbol."""
    k = str(key).strip().lower()
    if k in STRATEGY_REGISTRY:
        return STRATEGY_REGISTRY[k].symbol
    for prof in STRATEGY_REGISTRY.values():
        if k in (prof.name, prof.symbol.lower(), prof.strategy_id):
            return prof.symbol
    for sym in ALLOWED_SYMBOLS:
        if k in (sym.lower(), f"{sym.lower()}-5min"):
            return sym
    opts = ", ".join(ALLOWED_SYMBOLS)
    raise ValueError(f"未知策略: {key!r}（可选: {opts} 或对应标的符号）")


def validate_strategy_overrides(raw: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Validate per-strategy override map ``{strategy: {param: value, enabled: bool}}``."""
    out: dict[str, dict[str, Any]] = {}
    if not raw:
        return out
    if not isinstance(raw, dict):
        raise ValueError("strategy_overrides 必须为对象 {策略: {参数: 值}}")
    for key, params in raw.items():
        sym = normalize_strategy_symbol(str(key))
        if not isinstance(params, dict):
            raise ValueError(f"策略 {key} 的覆盖项必须为对象，收到: {params!r}")
        clean: dict[str, Any] = {}
        for k, v in params.items():
            if k == "enabled":
                clean["enabled"] = _coerce_bool("enabled", v)
            elif k in STRATEGY_OVERRIDABLE_PARAMS:
                clean[k] = coerce_param_value(k, v)
            else:
                opts = ", ".join(("enabled", *STRATEGY_OVERRIDABLE_PARAMS))
                raise ValueError(f"策略 {key} 不支持覆盖参数 {k!r}（可选: {opts}）")
        lo, hi = clean.get("min_ask"), clean.get("max_ask")
        if lo is not None and hi is not None and float(lo) >= float(hi):
            raise ValueError(f"策略 {key} 无效组合: min_ask ({lo}) 必须小于 max_ask ({hi})")
        if clean:
            out[sym] = clean
    return out


def utc_now_iso() -> str:
    return utc_iso()


def coerce_param_value(name: str, raw: Any) -> Any:
    """Coerce and validate a single dynamic parameter against ``PARAM_SPECS``."""
    spec = PARAM_SPECS.get(name)
    if spec is None:
        raise ValueError(f"不支持的动态参数: {name}（可选: {', '.join(sorted(PARAM_SPECS))}）")

    if spec.kind == "bool":
        return _coerce_bool(name, raw)

    if spec.kind == "symbols":
        if isinstance(raw, str):
            items = [s.strip().upper() for s in raw.split(",") if s.strip()]
        elif isinstance(raw, (list, tuple, set)):
            items = [str(s).strip().upper() for s in raw if str(s).strip()]
        else:
            raise ValueError(f"参数 {name} 需要标的列表或逗号分隔字符串，收到: {raw!r}")
        dedup: list[str] = []
        for s in items:
            if s not in ALLOWED_SYMBOLS:
                raise ValueError(f"参数 {name} 包含不支持标的: {s}（可选 {ALLOWED_SYMBOLS}）")
            if s not in dedup:
                dedup.append(s)
        return dedup

    if spec.kind == "int":
        if isinstance(raw, bool):
            raise ValueError(f"参数 {name} 需要整数，收到布尔值: {raw!r}")
        try:
            val_i = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"参数 {name} 需要整数，收到: {raw!r}") from exc
        if spec.min_val is not None and val_i < int(spec.min_val):
            raise ValueError(f"参数 {name}={val_i} 低于安全下限 {int(spec.min_val)}")
        if spec.max_val is not None and val_i > int(spec.max_val):
            raise ValueError(f"参数 {name}={val_i} 超过安全上限 {int(spec.max_val)}")
        return val_i

    if isinstance(raw, bool):
        raise ValueError(f"参数 {name} 需要浮点数，收到布尔值: {raw!r}")
    try:
        val_f = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 {name} 需要浮点数，收到: {raw!r}") from exc
    if spec.min_val is not None and val_f < spec.min_val:
        raise ValueError(f"参数 {name}={val_f} 低于安全下限 {spec.min_val}")
    if spec.max_val is not None and val_f > spec.max_val:
        raise ValueError(f"参数 {name}={val_f} 超过安全上限 {spec.max_val}")
    return round(val_f, 6)


def validate_overrides(
    raw_overrides: dict[str, Any],
    *,
    base_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate an overrides dict (including cross-field invariants)."""
    cleaned: dict[str, Any] = {}
    for k, v in raw_overrides.items():
        cleaned[k] = coerce_param_value(k, v)

    merged = dict(base_values or {})
    merged.update(cleaned)

    min_ask = merged.get("min_ask")
    max_ask = merged.get("max_ask")
    if min_ask is not None and max_ask is not None and float(min_ask) >= float(max_ask):
        raise ValueError(f"无效组合: min_ask ({min_ask}) 必须小于 max_ask ({max_ask})")

    min_m = merged.get("min_stake_mult")
    max_m = merged.get("max_stake_mult")
    if min_m is not None and max_m is not None and float(min_m) > float(max_m):
        raise ValueError(f"无效组合: min_stake_mult ({min_m}) 不能大于 max_stake_mult ({max_m})")

    trig = merged.get("trigger_secs")
    early = merged.get("early_confirm_cutoff_secs")
    if trig is not None and early is not None and float(early) >= float(trig):
        raise ValueError(
            f"无效组合: early_confirm_cutoff_secs ({early}) 必须小于 trigger_secs ({trig})"
        )

    return cleaned


def load_runtime_config_file(path: Path) -> dict[str, Any]:
    """Read local ``runtime_config.json``; returns empty envelope when absent."""
    if not path.exists():
        return {"overrides": {}, "updated_at": None, "updated_by": None, "reason": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"runtime_config.json 必须为 JSON 对象: {path}")
    raw_ov = data.get("overrides")
    if raw_ov is None:
        raw_ov = {k: v for k, v in data.items() if k in PARAM_SPECS}
    if not isinstance(raw_ov, dict):
        raise ValueError("runtime_config.json overrides 必须为对象")
    raw_sov = data.get("strategy_overrides")
    return {
        "overrides": validate_overrides(raw_ov),
        "strategy_overrides": validate_strategy_overrides(raw_sov),
        "updated_at": data.get("updated_at"),
        "updated_by": data.get("updated_by"),
        "reason": data.get("reason"),
    }


def save_runtime_config_file(
    path: Path,
    overrides: dict[str, Any],
    *,
    strategy_overrides: dict[str, dict[str, Any]] | None = None,
    reason: str = "",
    updated_by: str = "cli",
) -> dict[str, Any]:
    """Validate and atomically write ``runtime_config.json``.

    ``strategy_overrides=None`` preserves whatever the file already holds.
    """
    clean = validate_overrides(overrides)
    if strategy_overrides is None:
        try:
            strategy_overrides = load_runtime_config_file(path).get("strategy_overrides") or {}
        except Exception:
            strategy_overrides = {}
    clean_sov = validate_strategy_overrides(strategy_overrides)
    payload = {
        "overrides": clean,
        "strategy_overrides": clean_sov,
        "updated_at": utc_now_iso(),
        "updated_by": updated_by,
        "reason": reason or None,
    }
    atomic_write_json(path, payload)
    return payload


def append_config_history(
    history_path: Path,
    *,
    changes: dict[str, dict[str, Any]],
    reason: str | None,
    updated_by: str | None,
    source: str,
) -> None:
    """Append an audit line to ``runtime_config_history.jsonl``."""
    entry = {
        "ts": utc_now_iso(),
        "source": source,
        "updated_by": updated_by,
        "reason": reason,
        "changes": changes,
    }
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _ssh_json(code: str, *, host: str = HOST) -> dict[str, Any]:
    proc = subprocess.run(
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
        check=True,
    )
    return json.loads(proc.stdout)


def remote_live_dir_for(target: str = "live") -> str:
    """Resolve remote Mac mini data directory (unified ``data/live`` or legacy archive)."""
    key = target.strip().lower()
    if key in ("legacy-eth", "legacy-btc"):
        return f"{REMOTE}/data/live/{key.removeprefix('legacy-')}"
    valid_strategy_keys = {
        *(sid.lower() for sid in STRATEGY_REGISTRY),
        *(p.name.lower() for p in STRATEGY_REGISTRY.values()),
        *(p.symbol.lower() for p in STRATEGY_REGISTRY.values()),
    }
    if key in ("live", "all", "combined", "default", "legacy") or key in valid_strategy_keys:
        return f"{REMOTE}/{SERVICE_DATA_SUBPATH}"
    opts = ", ".join(["live", "all", *STRATEGY_REGISTRY.keys()])
    raise ValueError(f"不支持的远端目标: {target}（可选: {opts}）")


def fetch_remote_runtime_config(*, host: str = HOST, target: str = "eth") -> dict[str, Any]:
    """Fetch remote ``runtime_config.json``, active status snapshot, and recent history."""
    live_dir_s = remote_live_dir_for(target)
    return _ssh_json(
        f"""
import json, pathlib
live_dir = pathlib.Path({live_dir_s!r})
cfg_p = live_dir / 'runtime_config.json'
st_p = live_dir / 'status.json'
hist_p = live_dir / 'runtime_config_history.jsonl'
cfg = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.exists() else {{'overrides': {{}}}}
st = json.loads(st_p.read_text(encoding='utf-8')) if st_p.exists() else None
hist = []
if hist_p.exists():
    for line in hist_p.read_text(encoding='utf-8').splitlines()[-30:]:
        if line.strip():
            try:
                hist.append(json.loads(line))
            except Exception:
                pass
print(json.dumps({{
    'target': {target!r},
    'live_dir': str(live_dir),
    'config': cfg,
    'runtime_status': (st or {{}}).get('runtime_config'),
    'status_ts': (st or {{}}).get('ts'),
    'pid': (st or {{}}).get('pid'),
    'history': hist,
}}, ensure_ascii=False))
""",
        host=host,
    )


def write_remote_runtime_config(
    overrides: dict[str, Any],
    *,
    host: str = HOST,
    target: str = "eth",
    reason: str = "",
    updated_by: str = "agent",
) -> dict[str, Any]:
    """Validate locally and atomically write ``runtime_config.json`` on Mac mini."""
    live_dir_s = remote_live_dir_for(target)
    clean = validate_overrides(overrides)
    payload = {
        "overrides": clean,
        "updated_at": utc_now_iso(),
        "updated_by": updated_by,
        "reason": reason or None,
    }
    raw_json = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return _ssh_json(
        f"""
import json, pathlib
live_dir = pathlib.Path({live_dir_s!r})
live_dir.mkdir(parents=True, exist_ok=True)
cfg_p = live_dir / 'runtime_config.json'
tmp = cfg_p.with_suffix('.json.tmp')
tmp.write_text({raw_json!r}, encoding='utf-8')
tmp.replace(cfg_p)
res = {{'ok': True, 'target': {target!r}, 'path': str(cfg_p), 'payload': json.loads({raw_json!r})}}
print(json.dumps(res, ensure_ascii=False))
""",
        host=host,
    )
