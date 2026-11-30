"""One reactive process, many strategies.

The process holds a single exclusive lock so a second start does not open
another copy of the Binance and Polymarket feeds. Strategies share that
process and keep their own stake, thresholds, and on/off switches.
"""

from __future__ import annotations

import fcntl
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

_SYMBOLS = {"BTC", "ETH", "SOL"}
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
    "p_mm_min",
    "v15_min_bps",
    "max_ev",
    "alpha_tilt_min",
    "alpha_gain",
    "max_drawdown_30s",
    "cross_rel_min",
    "min_entry_price",
    "max_entry_price",
    "entry_policy",
    "entry_model",
    "kind",
    "live",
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
    p_model_min: float = 0.58
    p_mm_min: float = 0.56
    v15_min_bps: float = 0.0
    max_ev: float = 0.20
    alpha_tilt_min: float = 0.003
    alpha_gain: float = 1.5
    max_drawdown_30s: float = 0.05
    cross_rel_min: float = -0.07
    min_entry_price: float = 0.25
    max_entry_price: float = 0.75
    entry_policy: str = "first-hold"
    entry_model: str = "rolling"
    kind: str = "v38"
    live: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def market(self) -> tuple[str, int]:
        return (self.symbol, self.horizon_min)


@dataclass(frozen=True)
class NotificationSpec:
    enabled: bool = True
    digest_minutes: int = 30
    no_order: bool = True


def notifications_from_payload(payload: Any) -> NotificationSpec:
    raw = payload.get("notifications", {}) if isinstance(payload, dict) else {}
    if not isinstance(raw, dict):
        raise ValueError("notifications 必须是对象")
    enabled = _flag(raw, "enabled", True)
    no_order = _flag(raw, "no_order", True)
    minutes = raw.get("digest_minutes", 30)
    if isinstance(minutes, bool) or not isinstance(minutes, int) or not 5 <= minutes <= 180:
        raise ValueError("notifications.digest_minutes 必须是 5-180 的整数")
    return NotificationSpec(enabled=enabled, digest_minutes=minutes, no_order=no_order)


def default_strategies(
    *,
    stake_usd: float = 10.0,
    taker_min_ev: float = 0.012,
    maker_min_ev: float = 0.035,
    maker_5m_min_ev: float = 0.055,
    max_taker_entries: int = 2,
    max_maker_fills: int = 1,
    eth_entry_policy: str = "first-hold",
    entry_model: str = "rolling",
    arm_live: bool = False,
) -> list[StrategySpec]:
    """The three markets this process runs. ``arm_live`` turns on the 15m takers only."""
    common = dict(
        stake_usd=stake_usd,
        taker_min_ev=taker_min_ev,
        max_taker_entries=max_taker_entries,
        max_maker_fills=max_maker_fills,
        entry_model=entry_model,
    )
    return [
        StrategySpec(
            "btc-15m",
            "BTC",
            15,
            maker_min_ev=maker_min_ev,
            p_model_min=0.60,
            p_mm_min=0.56,
            v15_min_bps=2.5,
            alpha_gain=1.0,
            live=arm_live,
            **common,
        ),
        StrategySpec(
            "eth-15m",
            "ETH",
            15,
            maker_min_ev=maker_min_ev,
            p_mm_min=0.56,
            v15_min_bps=2.0,
            alpha_gain=1.5,
            entry_policy=eth_entry_policy,
            live=arm_live,
            **common,
        ),
        StrategySpec(
            "eth-5m",
            "ETH",
            5,
            taker=True,
            stake_usd=stake_usd,
            taker_min_ev=0.015,
            maker_min_ev=maker_5m_min_ev,
            max_taker_entries=max_taker_entries,
            max_maker_fills=max_maker_fills,
            p_mm_min=0.0,
            v15_min_bps=0.0,
            alpha_gain=1.0,
            min_entry_price=0.45,
            max_entry_price=0.85,
            entry_model=entry_model,
            kind="bs-htf-5m",
            live=False,
        ),
        StrategySpec(
            "sol-15m",
            "SOL",
            15,
            taker=True,
            maker_min_ev=maker_min_ev,
            p_mm_min=0.56,
            v15_min_bps=2.0,
            alpha_gain=1.5,
            live=False,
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
        raise ValueError(f"策略 {name} 的 symbol 只能是 BTC、ETH 或 SOL")
    horizon = _bounded_int(raw, "horizon_min", 0, 5, 15)
    if horizon not in _HORIZONS:
        raise ValueError(f"策略 {name} 的 horizon_min 只能是 5 或 15")
    policy = str(raw.get("entry_policy", "first-hold"))
    model = str(raw.get("entry_model", "rolling"))
    if policy not in _POLICIES:
        raise ValueError(f"策略 {name} 的 entry_policy 未知: {policy}")
    if model not in _MODELS:
        raise ValueError(f"策略 {name} 的 entry_model 未知: {model}")
    kind = raw.get("kind", "v38")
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
        p_model_min=_bounded(raw, "p_model_min", 0.58, 0.50, 0.95),
        p_mm_min=_bounded(raw, "p_mm_min", 0.56, 0.0, 0.90),
        v15_min_bps=_bounded(
            raw,
            "v15_min_bps",
            2.5 if (symbol == "BTC" and horizon == 15) else (2.0 if horizon == 15 else 0.0),
            0.0,
            20.0,
        ),
        max_ev=_bounded(raw, "max_ev", 0.20, 0.0, 0.50),
        alpha_tilt_min=_bounded(raw, "alpha_tilt_min", 0.003, -0.50, 0.20),
        alpha_gain=_bounded(
            raw,
            "alpha_gain",
            1.0 if symbol == "BTC" else (1.5 if horizon == 15 else 1.0),
            0.5,
            4.0,
        ),
        max_drawdown_30s=_bounded(raw, "max_drawdown_30s", 0.05, 0.0, 1.0),
        cross_rel_min=_bounded(raw, "cross_rel_min", -0.07, -1.0, 0.5),
        min_entry_price=_bounded(raw, "min_entry_price", 0.25, 0.0, 1.0),
        max_entry_price=_bounded(raw, "max_entry_price", 0.75, 0.0, 1.0),
        entry_policy=policy,
        entry_model=model,
        kind=kind,
        live=_flag(raw, "live", False),
        extra=extra,
    )


def _is_portfolio_kind(kind: str) -> bool:
    from scripts.reactive_portfolio_runtime import is_portfolio_kind

    return is_portfolio_kind(kind)


def _validate_strategy_set(specs: list[StrategySpec]) -> None:
    names: set[str] = set()
    primary_markets: set[tuple[str, int]] = set()
    for spec in specs:
        if spec.name in names:
            raise ValueError(f"策略名重复: {spec.name}")
        names.add(spec.name)
        # 主单槽策略（v37/v38/bs-htf-5m 等）在同一市场限制 1 个，防止主仓位槽冲突；
        # 通用多笔/做市 PortfolioStrategy 可与主策略在同一市场并行共用同一路行情与账本。
        if not _is_portfolio_kind(spec.kind):
            if spec.market in primary_markets:
                raise ValueError(f"同一市场只能有一个策略: {spec.symbol} {spec.horizon_min}m")
            primary_markets.add(spec.market)


def strategies_from_payload(payload: Any) -> list[StrategySpec]:
    """Validate an already-parsed strategy file without performing file I/O."""
    rows = payload.get("strategies") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("策略文件需要非空的 strategies 数组")
    specs = [strategy_from_obj(row) for row in rows]
    _validate_strategy_set(specs)
    notifications_from_payload(payload)
    return specs


def _read_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"策略文件不是合法 JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("策略文件必须是 JSON 对象")
    return payload


def load_strategies(path: Path) -> list[StrategySpec]:
    return strategies_from_payload(_read_payload(path))


def with_live_arm(specs: list[StrategySpec], *, armed: bool) -> list[StrategySpec]:
    """The process master switch. A strategy ``live`` flag does nothing until armed."""
    if armed:
        return list(specs)
    return [replace(spec, live=False) for spec in specs]


def star_tier(spec: StrategySpec) -> int:
    """Return focus tier: 2 = 🌟🌟 (next-round priority), 1 = ⭐ (watchlist), 0 = normal."""
    ex = getattr(spec, "extra", None) or {}
    raw_tier = ex.get("star_tier")
    if isinstance(raw_tier, (int, float)) and not isinstance(raw_tier, bool):
        return max(0, min(2, int(raw_tier)))
    if ex.get("starred"):
        return 1
    return 0


def star_badge(spec: StrategySpec) -> str:
    tier = star_tier(spec)
    if tier >= 2:
        return "🌟🌟"
    if tier == 1:
        return "⭐"
    return ""


def is_starred(spec: StrategySpec) -> bool:
    """Return True when a strategy is flagged as a focus (⭐ or 🌟🌟) profitable channel."""
    return star_tier(spec) > 0


def strategy_label(spec: StrategySpec) -> str:
    """Display label for logs/Telegram while keeping DB ``spec.name`` clean ASCII."""
    badge = star_badge(spec)
    return f"{badge}{spec.name}" if badge else spec.name


def describe(specs: list[StrategySpec]) -> str:
    parts = []
    for spec in specs:
        if not spec.enabled:
            state = "关"
        elif spec.live and (spec.taker or (_is_portfolio_kind(spec.kind) and spec.maker)):
            state = "实盘"
        elif spec.taker and spec.maker:
            state = "吃+挂"
        elif spec.taker:
            state = "吃"
        elif spec.maker:
            state = "挂"
        else:
            state = "只看"
        parts.append(f"{strategy_label(spec)}:{state}/${spec.stake_usd:.0f}")
    return " ".join(parts)


class StrategyCatalog:
    """Strategy list. A configured file is reread when its mtime changes."""

    def __init__(
        self,
        specs: list[StrategySpec],
        path: Path | None = None,
        *,
        armed: bool = False,
    ) -> None:
        """``armed`` is the process master switch. A file ``live`` flag stays off until then."""
        self.armed = bool(armed)
        specs = with_live_arm(specs, armed=self.armed)
        _validate_strategy_set(specs)
        self.specs = list(specs)
        self.path = path
        self.notifications = (
            notifications_from_payload(_read_payload(path)) if path is not None else NotificationSpec()
        )
        self._mtime = path.stat().st_mtime if path is not None and path.exists() else None
        self._last_error = ""

    def primary_specs(self) -> list[StrategySpec]:
        return [spec for spec in self.specs if not _is_portfolio_kind(spec.kind)]

    def portfolio_specs(self) -> list[StrategySpec]:
        return [spec for spec in self.specs if _is_portfolio_kind(spec.kind)]

    def all_markets(self, *, enabled_only: bool = True) -> list[tuple[str, int]]:
        seen: set[tuple[str, int]] = set()
        out: list[tuple[str, int]] = []
        for spec in self.specs:
            if enabled_only and not spec.enabled:
                continue
            if spec.market not in seen:
                seen.add(spec.market)
                out.append(spec.market)
        return out

    def get_by_name(self, name: str) -> StrategySpec | None:
        for spec in self.specs:
            if spec.name == name:
                return spec
        return None

    def for_market(self, symbol: str, horizon_min: int) -> list[StrategySpec]:
        return [
            spec
            for spec in self.specs
            if spec.symbol == symbol and spec.horizon_min == horizon_min
        ]

    def get(self, symbol: str, horizon_min: int) -> StrategySpec | None:
        for spec in self.primary_specs():
            if spec.symbol == symbol and spec.horizon_min == horizon_min:
                return spec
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
            payload = _read_payload(self.path)
            specs = strategies_from_payload(payload)
            notifications = notifications_from_payload(payload)
        except ValueError as exc:
            message = str(exc)
            if message != self._last_error:
                self._last_error = message
            self._mtime = mtime
            return False
        self.specs = with_live_arm(specs, armed=self.armed)
        self.notifications = notifications
        self._mtime = mtime
        self._last_error = ""
        return True

    @property
    def last_error(self) -> str:
        return self._last_error
