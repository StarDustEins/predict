"""Standard runtime-checkable protocols and value objects for Polymarket strategies.

Defines the 6 architectural contracts that every NautilusTrader 2.0 strategy in
``poly_mm`` implements via :class:`~poly_mm.strategies.base.BasePolymarketStrategy`
(aliased as ``PolyStrategyBase``):

1. :class:`StorageProtocol` — SQLite trade store health & crash-safe checkpointing.
2. :class:`TelegramPushProtocol` — Telegram summary snapshots, alerts, and flags.
3. :class:`BacktestableProtocol` — Backtest profile metadata & lazy framework runner.
4. :class:`VersionedStrategyProtocol` — Semantic version & deterministic SHA-256 config fingerprint.
5. :class:`RiskManagedProtocol` — Live risk telemetry snapshot, gating, and subclass veto hook.
6. :class:`LifecycleTransitionProtocol` — Live/Paper promotion, hot-demotion, drain, and gate audit.

All 6 combine into :class:`PolyStrategyProtocol` for single-call runtime conformance checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from poly_mm.config import StrategyParams


# ---------------------------------------------------------------------------
# Frozen Value Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StrategyVersionInfo:
    """Immutable version & configuration fingerprint descriptor for a strategy."""

    strategy_id: str
    strategy_type: str
    strategy_version: str
    config_fingerprint: str
    class_name: str
    requires_binance_feed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StrategyRiskSnapshot:
    """Point-in-time risk, allocation, collateral, and PnL state for a strategy."""

    strategy_id: str
    tier: str | None
    allocated_budget_pct: float | None
    risk_scale: float
    force_min_bet: bool
    demoted_to_paper: bool
    draining: bool
    live_wins: int
    live_losses: int
    live_cumulative_pnl: float
    live_epoch_pnl: float
    locked_collateral_usdc: float
    free_collateral_usdc: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LifecycleTransitionResult:
    """Structured outcome of a live/paper promotion or demotion lifecycle transition."""

    strategy_id: str
    action: Literal["promote", "demote"]
    previous_tier: str | None
    new_tier: str
    previous_demoted: bool
    new_demoted: bool
    allocated_budget_pct: float
    reason: str
    changed: bool
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# 6 Standard Runtime-Checkable Strategy Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class StorageProtocol(Protocol):
    """Data storage & crash-safe checkpoint persistence contract (数据存储协议)."""

    def storage_stats(self) -> dict[str, Any]: ...

    def persist_checkpoint(self) -> int: ...

    def restore_checkpoints(self) -> int: ...

    def has_store(self) -> bool: ...


@runtime_checkable
class TelegramPushProtocol(Protocol):
    """Telegram summary snapshot, alert dispatch, and notification-flag contract (TG 推送协议)."""

    def build_tg_summary_snapshot(self) -> dict[str, Any]: ...

    def push_tg_alert(
        self,
        key: str,
        text: str,
        *,
        min_interval_sec: float = 0.0,
    ) -> bool: ...

    def tg_notification_flags(self) -> dict[str, bool]: ...


@runtime_checkable
class BacktestableProtocol(Protocol):
    """Declarative backtest metadata & NautilusTrader backtest runner contract (回测协议)."""

    def backtest_profile(self) -> dict[str, Any]: ...

    @classmethod
    def run_backtest(
        cls,
        params: StrategyParams,
        *,
        windows: Any = None,
        catalog_path: Any = None,
        **kwargs: Any,
    ) -> Any: ...


@runtime_checkable
class VersionedStrategyProtocol(Protocol):
    """Semantic versioning & deterministic config-fingerprint contract (版本管理协议)."""

    STRATEGY_VERSION: ClassVar[str]

    def config_fingerprint(self) -> str: ...

    def version_info(self) -> StrategyVersionInfo: ...


@runtime_checkable
class RiskManagedProtocol(Protocol):
    """Portfolio risk-telemetry, pre-trade gating, and extensible veto contract (风控协议)."""

    def risk_snapshot(self) -> StrategyRiskSnapshot: ...

    def can_open_new_risk(self, required_usdc: float = 0.0) -> tuple[bool, str]: ...

    def custom_risk_veto(self, required_usdc: float = 0.0) -> str | None: ...


@runtime_checkable
class LifecycleTransitionProtocol(Protocol):
    """Promotion, hot-demotion, graceful drain, and promotion-gate contract (升级/降级协议)."""

    def promote_to_live(
        self,
        *,
        reason: str,
        allocated_budget_pct: float | None = None,
        probation: bool = True,
    ) -> LifecycleTransitionResult: ...

    def demote_to_paper(self, *, reason: str) -> LifecycleTransitionResult: ...

    def enter_drain_mode(self, *, reason: str = "upgrade_drain") -> None: ...

    def evaluate_promotion_gate(
        self,
        dsn: str | None = None,
        *,
        config_path: Path | str | None = None,
    ) -> Any: ...

    def on_promoted(self, result: LifecycleTransitionResult) -> None: ...

    def on_demoted(self, result: LifecycleTransitionResult) -> None: ...


@runtime_checkable
class PolyStrategyProtocol(
    StorageProtocol,
    TelegramPushProtocol,
    BacktestableProtocol,
    VersionedStrategyProtocol,
    RiskManagedProtocol,
    LifecycleTransitionProtocol,
    Protocol,
):
    """Composite contract combining all 6 Polymarket strategy protocols."""


STRATEGY_PROTOCOLS: tuple[tuple[str, type[Any]], ...] = (
    ("storage", StorageProtocol),
    ("telegram_push", TelegramPushProtocol),
    ("backtestable", BacktestableProtocol),
    ("versioned", VersionedStrategyProtocol),
    ("risk_managed", RiskManagedProtocol),
    ("lifecycle_transition", LifecycleTransitionProtocol),
)


__all__ = [
    "BacktestableProtocol",
    "LifecycleTransitionProtocol",
    "LifecycleTransitionResult",
    "PolyStrategyProtocol",
    "RiskManagedProtocol",
    "STRATEGY_PROTOCOLS",
    "StorageProtocol",
    "StrategyRiskSnapshot",
    "StrategyVersionInfo",
    "TelegramPushProtocol",
    "VersionedStrategyProtocol",
]
