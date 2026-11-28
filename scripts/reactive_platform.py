"""One reactive process, many strategies.

The process holds a single exclusive lock so a second start does not open
another copy of the Binance and Polymarket feeds. Strategies share that
process and keep their own stake, thresholds, and on/off switches.
"""

from __future__ import annotations

import fcntl
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SYMBOLS = {"BTC", "ETH"}
_HORIZONS = {5, 15}
_POLICIES = {"baseline", "first-dyn", "first-hold"}
_MODELS = {"rolling", "closed", "closed-mid"}
_KNOWN_FIELDS = {
    "name",
    "symbol",
    "horizon_min",
    "enabled",
    "taker",
    "maker",
    "stake_usd",
    "taker_min_ev",
    "maker_min_ev",
    "max_taker_entries",
    "max_maker_fills",
    "p_model_min",
    "max_ev",
    "entry_policy",
    "entry_model",
    "kind",
}


class ProcessAlreadyRunning(RuntimeError):
    """Another process already holds the service lock."""


class ProcessLock:
    """Exclusive lock released when this process exits, including on SIGKILL."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: Any = None
        self._held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.seek(0)
            holder = fh.read().strip() or "unknown"
            fh.close()
            raise ProcessAlreadyRunning(f"已有实例在跑（{holder}），锁文件 {self.path}") from None
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()}\n")
        fh.flush()
        self._fh = fh
        self._held = True

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        if self._held:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        self._held = False
        fh.close()


@dataclass(frozen=True)
class StrategySpec:
    name: str
    symbol: str
    horizon_min: int
    enabled: bool = True
    taker: bool = True
    maker: bool = False
    stake_usd: float = 10.0
    taker_min_ev: float = 0.012
    maker_min_ev: float = 0.035
    max_taker_entries: int = 2
    max_maker_fills: int = 1
    p_model_min: float = 0.62
    max_ev: float = 0.04
    entry_policy: str = "baseline"
    entry_model: str = "rolling"
    kind: str = "v37"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def market(self) -> tuple[str, int]:
        return (self.symbol, self.horizon_min)


def default_strategies(
    *,
    stake_usd: float = 10.0,
    taker_min_ev: float = 0.012,
    maker_min_ev: float = 0.035,
    maker_5m_min_ev: float = 0.055,
    max_taker_entries: int = 2,
    max_maker_fills: int = 1,
    eth_entry_policy: str = "baseline",
    entry_model: str = "rolling",
) -> list[StrategySpec]:
    """The three markets the paper service already runs, with the current switches."""
    common = dict(
        stake_usd=stake_usd,
        taker_min_ev=taker_min_ev,
        max_taker_entries=max_taker_entries,
        max_maker_fills=max_maker_fills,
        entry_model=entry_model,
    )
    return [
        StrategySpec("btc-15m", "BTC", 15, maker_min_ev=maker_min_ev, **common),
        StrategySpec(
            "eth-15m",
            "ETH",
            15,
            maker_min_ev=maker_min_ev,
            entry_policy=eth_entry_policy,
            **common,
        ),
        StrategySpec(
            "eth-5m",
            "ETH",
            5,
            taker=False,
            maker_min_ev=maker_5m_min_ev,
            **common,
        ),
    ]


def _req_str(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"策略缺少 {key}")
    return value.strip()


def _bounded(raw: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    if key not in raw:
        return default
    try:
        value = float(raw[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"策略 {key} 需要数字") from exc
    if not lo <= value <= hi:
        raise ValueError(f"策略 {key}={value} 超出 [{lo}, {hi}]")
    return value


def _bounded_int(raw: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    if key not in raw:
        return default
    try:
        value = int(raw[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"策略 {key} 需要整数") from exc
    if not lo <= value <= hi:
        raise ValueError(f"策略 {key}={value} 超出 [{lo}, {hi}]")
    return value


def _flag(raw: dict[str, Any], key: str, default: bool) -> bool:
    if key not in raw:
        return default
    value = raw[key]
    if isinstance(value, bool):
        return value
    raise ValueError(f"策略 {key} 需要 true/false")


def strategy_from_obj(raw: dict[str, Any]) -> StrategySpec:
    if not isinstance(raw, dict):
        raise ValueError("每个策略必须是对象")
    name = _req_str(raw, "name")
    symbol = _req_str(raw, "symbol").upper()
    if symbol not in _SYMBOLS:
        raise ValueError(f"策略 {name} 的 symbol 只能是 BTC 或 ETH")
    horizon = _bounded_int(raw, "horizon_min", 0, 5, 15)
    if horizon not in _HORIZONS:
        raise ValueError(f"策略 {name} 的 horizon_min 只能是 5 或 15")
    policy = str(raw.get("entry_policy", "baseline"))
    model = str(raw.get("entry_model", "rolling"))
    if policy not in _POLICIES:
        raise ValueError(f"策略 {name} 的 entry_policy 未知: {policy}")
    if model not in _MODELS:
        raise ValueError(f"策略 {name} 的 entry_model 未知: {model}")
    kind = raw.get("kind", "v37")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"策略 {name} 的 kind 需要字符串")
    kind = kind.strip()
    from scripts.reactive_framework import strategy_kinds

    if kind not in strategy_kinds():
        raise ValueError(f"策略 {name} 的 kind 未知: {kind}")
    extra: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _KNOWN_FIELDS:
            continue
        try:
            json.dumps(value)
        except TypeError as exc:
            raise ValueError(f"策略 {name} 的额外字段 {key} 不能入库") from exc
        extra[key] = value
    return StrategySpec(
        name=name,
        symbol=symbol,
        horizon_min=horizon,
        enabled=_flag(raw, "enabled", True),
        taker=_flag(raw, "taker", True),
        maker=_flag(raw, "maker", False),
        stake_usd=_bounded(raw, "stake_usd", 10.0, 1.0, 100.0),
        taker_min_ev=_bounded(raw, "taker_min_ev", 0.012, 0.0, 0.2),
        maker_min_ev=_bounded(raw, "maker_min_ev", 0.035, 0.0, 0.2),
        max_taker_entries=_bounded_int(raw, "max_taker_entries", 2, 1, 5),
        max_maker_fills=_bounded_int(raw, "max_maker_fills", 1, 1, 5),
        p_model_min=_bounded(raw, "p_model_min", 0.62, 0.50, 0.95),
        max_ev=_bounded(raw, "max_ev", 0.04, 0.0, 0.20),
        entry_policy=policy,
        entry_model=model,
        kind=kind,
        extra=extra,
    )


def load_strategies(path: Path) -> list[StrategySpec]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"策略文件不是合法 JSON: {path}") from exc
    rows = payload.get("strategies") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("策略文件需要非空的 strategies 数组")
    specs = [strategy_from_obj(row) for row in rows]
    names: set[str] = set()
    markets: set[tuple[str, int]] = set()
    for spec in specs:
        if spec.name in names:
            raise ValueError(f"策略名重复: {spec.name}")
        if spec.market in markets:
            raise ValueError(f"同一市场只能有一个策略: {spec.symbol} {spec.horizon_min}m")
        names.add(spec.name)
        markets.add(spec.market)
    return specs


def describe(specs: list[StrategySpec]) -> str:
    parts = []
    for spec in specs:
        if not spec.enabled:
            state = "关"
        elif spec.taker and spec.maker:
            state = "吃+挂"
        elif spec.taker:
            state = "吃"
        elif spec.maker:
            state = "挂"
        else:
            state = "只看"
        parts.append(f"{spec.name}:{state}/${spec.stake_usd:.0f}")
    return " ".join(parts)


class StrategyCatalog:
    """Strategy list. A configured file is reread when its mtime changes."""

    def __init__(self, specs: list[StrategySpec], path: Path | None = None) -> None:
        markets = [spec.market for spec in specs]
        if len(markets) != len(set(markets)):
            raise ValueError("同一市场只能有一个策略")
        self.specs = list(specs)
        self.path = path
        self._mtime = path.stat().st_mtime if path is not None and path.exists() else None
        self._last_error = ""

    def get(self, symbol: str, horizon_min: int) -> StrategySpec | None:
        for spec in self.specs:
            if spec.symbol == symbol and spec.horizon_min == horizon_min:
                return spec
        return None

    def maybe_reload(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        mtime = self.path.stat().st_mtime
        if self._mtime is not None and mtime <= self._mtime:
            return False
        try:
            specs = load_strategies(self.path)
        except ValueError as exc:
            message = str(exc)
            if message != self._last_error:
                self._last_error = message
            self._mtime = mtime
            return False
        self.specs = specs
        self._mtime = mtime
        self._last_error = ""
        return True

    @property
    def last_error(self) -> str:
        return self._last_error
