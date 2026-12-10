"""Base NautilusTrader 2.0 Strategy class implementing all 6 standard Polymarket protocols."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from nautilus_trader.model import InstrumentId

from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.promotion import compute_strategy_fingerprint, evaluate_live_promotion_gate
from poly_mm.risk_allocator import RiskTier
from poly_mm.strategies.protocols import (
    STRATEGY_PROTOCOLS,
    LifecycleTransitionResult,
    StrategyRiskSnapshot,
    StrategyVersionInfo,
)
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext
from poly_mm.telegram import resolve_strategy_label


class BasePolymarketStrategy(BuyOnlyFavoriteMMStrategy):
    """Unified NautilusTrader 2.0 ``Strategy`` base class for Polymarket strategies.

    Inherits the full Polymarket order-lifecycle, cancel-on-move, fill accounting,
    merge/redeem, circuit-breaker, and telemetry machinery from
    :class:`BuyOnlyFavoriteMMStrategy` (which subclasses
    ``nautilus_trader.trading.Strategy``) and implements all 6 standard protocols
    defined in :mod:`poly_mm.strategies.protocols`:

    - :class:`~poly_mm.strategies.protocols.StorageProtocol`
    - :class:`~poly_mm.strategies.protocols.TelegramPushProtocol`
    - :class:`~poly_mm.strategies.protocols.BacktestableProtocol`
    - :class:`~poly_mm.strategies.protocols.VersionedStrategyProtocol`
    - :class:`~poly_mm.strategies.protocols.RiskManagedProtocol`
    - :class:`~poly_mm.strategies.protocols.LifecycleTransitionProtocol`
    """

    _is_registered_live_strategy: bool = True
    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "base"
    DEFAULT_LABEL: ClassVar[str] = "Polymarket"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = False
    PREOPEN_QUOTE_LEAD_SEC: ClassVar[float] = 0.0
    ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK: ClassVar[bool] = True
    # Declarative per-window state-machine params resolution (见
    # :meth:`_resolve_state_machine_params` 的合并顺序说明)。
    PARAM_BLOCK_ATTR: ClassVar[str] = ""
    PARAM_OVERRIDES: ClassVar[dict[str, Any]] = {}
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = False

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        effective_use_binance: bool | None = use_binance_feed
        if not self.REQUIRES_BINANCE_FEED and effective_use_binance is None:
            effective_use_binance = False
        super().__init__(
            config,
            use_binance_feed=effective_use_binance,
            state_machine_factory=state_machine_factory,
        )
        self._drain_reason: str = ""
        if self.REQUIRE_HAR_MR_TRACKER:
            self._ensure_har_mr_tracker()

    # ------------------------------------------------------------------
    # Template Method & Window Registration Hooks
    # ------------------------------------------------------------------

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> Any:
        """Template hook overridden by every concrete Polymarket strategy subclass."""
        msg = (
            f"{type(self).__name__} must implement _build_window_state_machine("
            "condition_id=..., window_start_ns=..., window_end_ns=...)"
        )
        raise NotImplementedError(msg)

    def _create_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> Any:
        """Construct per-window state machine, honoring injected test factories first."""
        if self._state_machine_factory is not None:
            return self._state_machine_factory(
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=self.params,
            )
        return self._build_window_state_machine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
        )

    def _register_window(
        self,
        condition_id: str,
        up_instrument_id: InstrumentId,
        down_instrument_id: InstrumentId,
        window_start_ns: int,
        window_end_ns: int,
    ) -> _WindowContext:
        """Register window while honoring ``ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK``."""
        if self.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK:
            return super()._register_window(
                condition_id=condition_id,
                up_instrument_id=up_instrument_id,
                down_instrument_id=down_instrument_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )
        saved_spot_mid = self._last_spot_mid
        self._last_spot_mid = None
        try:
            return super()._register_window(
                condition_id=condition_id,
                up_instrument_id=up_instrument_id,
                down_instrument_id=down_instrument_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )
        finally:
            self._last_spot_mid = saved_spot_mid

    # ------------------------------------------------------------------
    # Shared State-Machine Params Resolution (子类样板收敛)
    # ------------------------------------------------------------------

    def _ensure_har_mr_tracker(self) -> None:
        """Idempotently bind ``self._har_mr_tracker`` (config tracker or fresh instance)."""
        if self._har_mr_tracker is not None:
            return
        from poly_mm.har_mr_1h import HarMr1hTracker

        cfg_tracker = getattr(self.config, "har_mr_tracker", None)
        self._har_mr_tracker = cfg_tracker if cfg_tracker is not None else HarMr1hTracker()

    @staticmethod
    def _window_duration_sec(interval_mins: Any) -> float:
        """Window duration in seconds, clamped to a 60s floor (shared entry-timing default)."""
        return max(60.0, float(interval_mins) * 60.0)

    def _resolve_state_machine_params(
        self,
        base_overrides: dict[str, Any],
        *,
        params_cls: Any,
        block_attr: str | None = None,
        explicit: Any = None,
        use_model_validate: bool = False,
        factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> Any:
        """Merge state-machine param sources and construct the params model.

        Merge order (later wins):

        1. ``base_overrides`` — fields mapped from :attr:`params` by the caller;
        2. ``StrategyParams`` config block — ``block_attr`` (defaulting to the
           class-level :attr:`PARAM_BLOCK_ATTR`), accepting either a mapping or a
           pydantic params model (``model_dump``);
        3. class-level :attr:`PARAM_OVERRIDES` — declarative subclass pinning
           (e.g. Ask495 pinning ``entry_max_price``) that config blocks cannot
           loosen;
        4. per-instance ``explicit`` override — an already-built params model
           short-circuits and is returned as-is; a mapping merges with the
           highest precedence.

        Construction uses ``factory(overrides)`` when given, then
        ``params_cls.model_validate(overrides)`` when ``use_model_validate``, else
        ``params_cls(**overrides)``.
        """
        if explicit is not None and isinstance(explicit, params_cls):
            return explicit
        overrides = dict(base_overrides)
        attr = block_attr if block_attr is not None else self.PARAM_BLOCK_ATTR
        if attr:
            raw_block = getattr(self.params, attr, None)
            if isinstance(raw_block, dict):
                if raw_block:
                    overrides.update(raw_block)
            elif raw_block is not None and hasattr(raw_block, "model_dump"):
                overrides.update(raw_block.model_dump())
        if self.PARAM_OVERRIDES:
            overrides.update(self.PARAM_OVERRIDES)
        if isinstance(explicit, dict):
            overrides.update(explicit)
        if factory is not None:
            return factory(overrides)
        if use_model_validate:
            return params_cls.model_validate(overrides)
        return params_cls(**overrides)

    def resolved_label(self) -> str:
        """Return the effective display label for this strategy instance."""
        custom = (self.config.strategy_label or "").strip() or (
            self.params.strategy_label or ""
        ).strip()
        return custom or self.DEFAULT_LABEL

    def _tg_strategy_label(self) -> str | None:
        custom = (self.config.strategy_label or "").strip() or (
            self.params.strategy_label or ""
        ).strip()
        return resolve_strategy_label(
            strategy_type=self.STRATEGY_TYPE,
            custom_label=custom or self.DEFAULT_LABEL,
        )

    # ------------------------------------------------------------------
    # Protocol 1: StorageProtocol (数据存储协议)
    # ------------------------------------------------------------------

    def has_store(self) -> bool:
        """Return ``True`` when a PG ``TradeStore`` is attached to this strategy."""
        return self._store is not None

    def storage_stats(self) -> dict[str, Any]:
        """Return storage health counters and persisted strategy-scoped W/L/PnL stats."""
        is_paper = bool(getattr(self, "_is_paper_strategy", False))
        mode = "PAPER" if (is_paper or self._demoted_to_paper) else "LIVE"
        if self._store is None:
            return {
                "enabled": False,
                "pg_dsn": None,
                "mode": mode,
                "writes_committed": 0,
                "write_errors": 0,
                "tape_dropped": 0,
                "wins": int(self._live_wins),
                "losses": int(self._live_losses),
                "cumulative_pnl": round(float(self._live_cumulative_pnl), 6),
                "pending_checkpoints": len(self._hydrated_checkpoints),
            }

        dsn = getattr(self._store, "dsn", None)
        query_mode = "PAPER" if is_paper else "LIVE"
        wins = int(self._live_wins)
        losses = int(self._live_losses)
        cum_pnl = float(self._live_cumulative_pnl)
        if dsn is not None and hasattr(self._store, "query_target_stats"):
            wins, losses, cum_pnl = self._store.query_target_stats(
                dsn,
                mode=query_mode,
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                strategy_id=str(self.strategy_id),
            )
        return {
            "enabled": True,
            "pg_dsn": dsn,
            "mode": query_mode,
            "writes_committed": int(getattr(self._store, "writes_committed", 0)),
            "write_errors": int(getattr(self._store, "write_errors", 0)),
            "tape_dropped": int(getattr(self._store, "tape_dropped", 0)),
            "wins": int(wins),
            "losses": int(losses),
            "cumulative_pnl": round(float(cum_pnl), 6),
            "pending_checkpoints": len(self._hydrated_checkpoints),
        }

    def persist_checkpoint(self) -> int:
        """Persist crash-safe open-position checkpoints for active live windows."""
        return int(self.checkpoint_open_positions())

    def restore_checkpoints(self) -> int:
        """Load persisted checkpoints, hydrate matching active windows, and recover expired ones."""
        if not self._is_live_strategy() or self._store is None:
            return 0
        if hasattr(self._store, "query_open_position_checkpoints"):
            rows = self._store.query_open_position_checkpoints(
                self._store.dsn,
                strategy_id=str(self.strategy_id),
            )
            for ckpt in rows:
                cid = str(ckpt["condition_id"])
                self._hydrated_checkpoints[cid] = ckpt

        hydrated = 0
        for cid, ctx in self._windows.items():
            if cid in self._hydrated_checkpoints and self._hydrate_window_from_checkpoint(ctx):
                hydrated += 1
        recovered = int(self.recover_expired_checkpoints())
        return hydrated + recovered + len(self._hydrated_checkpoints)

    # ------------------------------------------------------------------
    # Protocol 2: TelegramPushProtocol (TG 推送协议)
    # ------------------------------------------------------------------

    def tg_notification_flags(self) -> dict[str, bool]:
        """Return effective Telegram notification enablement flags."""
        return {
            "notifier_enabled": bool(
                self._notifier is not None and getattr(self._notifier, "enabled", True)
            ),
            "fills": bool(self._tg_fills_enabled()),
            "settlements": bool(self._tg_settlements_enabled()),
            "circuit_breakers": bool(self._tg_circuit_breakers_enabled()),
        }

    def build_tg_summary_snapshot(self) -> dict[str, Any]:
        """Build a structured strategy summary row suitable for Telegram cards & ``/summary``."""
        is_paper = bool(getattr(self, "_is_paper_strategy", False))
        is_demoted = bool(self._demoted_to_paper)
        eff_mode = "PAPER" if (is_paper or is_demoted) else "LIVE"
        budget_pct = self.effective_allocated_budget_pct() if eff_mode == "LIVE" else None
        budget_usdc = self.effective_allocated_budget_usdc() if eff_mode == "LIVE" else None

        snapshot: dict[str, Any] = {
            "id": str(self.strategy_id),
            "strategy_id": str(self.strategy_id),
            "label": self._tg_strategy_label() or self.resolved_label(),
            "strategy_type": self.STRATEGY_TYPE,
            "strategy_version": self.STRATEGY_VERSION,
            "config_fingerprint": self.config_fingerprint(),
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "mode": eff_mode,
            "wins": int(self._live_wins),
            "losses": int(self._live_losses),
            "pnl": round(float(self._live_cumulative_pnl), 6),
            "epoch_pnl": round(float(self._live_epoch_pnl), 6),
            "draining": bool(self._draining),
            "demoted_to_paper": is_demoted,
            "active_windows": len(self._windows),
        }
        if is_demoted:
            snapshot["risk_tier"] = RiskTier.DEMOTED_PAPER.value
        elif self._risk_tier is not None:
            snapshot["risk_tier"] = self._risk_tier
        shadow_vol = float(getattr(self, "_shadow_volume_usdc", 0.0) or 0.0)
        if is_paper and shadow_vol > 0.0:
            snapshot["volume_usdc"] = round(shadow_vol, 4)
        if is_paper:
            prov_w = int(getattr(self, "_provisional_wins", 0) or 0)
            prov_l = int(getattr(self, "_provisional_losses", 0) or 0)
            prov_pnl = float(getattr(self, "_provisional_pnl", 0.0) or 0.0)
            prov_vol = float(getattr(self, "_provisional_volume_usdc", 0.0) or 0.0)
            if prov_w or prov_l or abs(prov_pnl) >= 0.005 or prov_vol > 0.0:
                snapshot["provisional_wins"] = prov_w
                snapshot["provisional_losses"] = prov_l
                snapshot["provisional_pnl"] = round(prov_pnl, 6)
                if prov_vol > 0.0:
                    snapshot["provisional_volume_usdc"] = round(prov_vol, 4)
        if budget_pct is not None:
            snapshot["budget_pct"] = round(float(budget_pct), 6)
        if budget_usdc is not None:
            snapshot["budget_usdc"] = round(float(budget_usdc), 4)
        return snapshot

    def push_tg_alert(
        self,
        key: str,
        text: str,
        *,
        min_interval_sec: float = 0.0,
    ) -> bool:
        """Push a real-time Telegram alert (strictly silenced on Shadow Paper strategies)."""
        if getattr(self, "_is_paper_strategy", False):
            return False
        if self._notifier is None or not text or not text.strip():
            return False
        if min_interval_sec > 0.0 and hasattr(self._notifier, "send_throttled"):
            return bool(
                self._notifier.send_throttled(
                    key,
                    text,
                    min_interval_sec=min_interval_sec,
                )
            )
        if hasattr(self._notifier, "send"):
            return bool(self._notifier.send(text))
        return False

    # ------------------------------------------------------------------
    # Protocol 3: BacktestableProtocol (回测协议)
    # ------------------------------------------------------------------

    def backtest_profile(self) -> dict[str, Any]:
        """Return declarative metadata describing how this strategy runs in BacktestEngine."""
        return {
            "strategy_id": str(self.strategy_id),
            "strategy_type": self.STRATEGY_TYPE,
            "strategy_version": self.STRATEGY_VERSION,
            "class_name": type(self).__name__,
            "config_fingerprint": self.config_fingerprint(),
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "requires_binance_feed": self.REQUIRES_BINANCE_FEED,
            "use_binance_feed": self.use_binance_feed,
            "preopen_quote_lead_sec": self.PREOPEN_QUOTE_LEAD_SEC,
            "allow_mid_window_spot_anchor_fallback": self.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK,
            "taker_fee_theta": self.params.taker_fee_theta,
            "twap_window_sec": self.params.twap_window_sec,
        }

    @classmethod
    def run_backtest(
        cls,
        params: StrategyParams,
        *,
        windows: Any = None,
        catalog_path: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Execute a NautilusTrader 2.0 backtest via lazy import (zero eager pandas load)."""
        from poly_mm.analytics.catalog_backtest import run_framework_backtest

        target_cls = kwargs.pop("strategy_cls", None)
        if target_cls is None:
            if cls is BasePolymarketStrategy:
                from poly_mm.strategies.registry import default_registry

                reg = default_registry()
                target_cls = (
                    reg.get(params.strategy_type).strategy_cls
                    if reg.has(params.strategy_type)
                    else BuyOnlyFavoriteMMStrategy
                )
            elif getattr(cls, "_is_paper_strategy", False):
                target_cls = next(
                    (
                        base
                        for base in cls.__mro__
                        if base is not cls
                        and issubclass(base, BasePolymarketStrategy)
                        and base is not BasePolymarketStrategy
                        and not getattr(base, "_is_paper_strategy", False)
                    ),
                    BuyOnlyFavoriteMMStrategy,
                )
            else:
                target_cls = cls

        return run_framework_backtest(
            params,
            windows=windows,
            catalog_path=catalog_path,
            strategy_cls=target_cls,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Protocol 4: VersionedStrategyProtocol (版本管理协议)
    # ------------------------------------------------------------------

    def config_fingerprint(self) -> str:
        """Return deterministic 12-char SHA-256 fingerprint of trading-relevant params."""
        fp = compute_strategy_fingerprint(self.params)
        self._config_fingerprint = fp
        return fp

    def version_info(self) -> StrategyVersionInfo:
        """Return frozen version & config-fingerprint descriptor for this strategy."""
        return StrategyVersionInfo(
            strategy_id=str(self.strategy_id),
            strategy_type=self.STRATEGY_TYPE,
            strategy_version=self.STRATEGY_VERSION,
            config_fingerprint=self.config_fingerprint(),
            class_name=type(self).__name__,
            requires_binance_feed=bool(self.REQUIRES_BINANCE_FEED),
        )

    # ------------------------------------------------------------------
    # Protocol 5: RiskManagedProtocol (风控协议)
    # ------------------------------------------------------------------

    def risk_snapshot(self) -> StrategyRiskSnapshot:
        """Return a frozen point-in-time snapshot of risk allocation, collateral, and PnL."""
        is_paper = bool(getattr(self, "_is_paper_strategy", False))
        locked = (
            float(self._shadow_locked_usdc())  # type: ignore[attr-defined]
            if (is_paper and hasattr(self, "_shadow_locked_usdc"))
            else float(self.locked_collateral_usdc())
        )
        free = self._free_collateral()
        return StrategyRiskSnapshot(
            strategy_id=str(self.strategy_id),
            tier=self._risk_tier,
            allocated_budget_pct=self.effective_allocated_budget_pct(),
            risk_scale=float(self._risk_scale_override),
            force_min_bet=bool(self._force_min_bet_override),
            demoted_to_paper=bool(self._demoted_to_paper),
            draining=bool(self._draining),
            live_wins=int(self._live_wins),
            live_losses=int(self._live_losses),
            live_cumulative_pnl=round(float(self._live_cumulative_pnl), 6),
            live_epoch_pnl=round(float(self._live_epoch_pnl), 6),
            locked_collateral_usdc=round(locked, 6),
            free_collateral_usdc=round(float(free), 6) if free is not None else None,
        )

    def custom_risk_veto(self, required_usdc: float = 0.0) -> str | None:
        """Extensible subclass hook to veto opening new risk (return reason or ``None``)."""
        _ = required_usdc
        return None

    def can_open_new_risk(self, required_usdc: float = 0.0) -> tuple[bool, str]:
        """Evaluate standard risk gates and :meth:`custom_risk_veto` before opening new exposure."""
        if self._stopping:
            return (False, "stopping")
        if self._draining:
            return (False, f"draining({self._drain_reason})" if self._drain_reason else "draining")
        if str(self._risk_tier or "").upper() == RiskTier.ELIMINATED.value:
            return (False, "eliminated")
        if self._demoted_to_paper:
            return (False, "demoted_to_paper")
        if self._risk_scale_override <= 0.0:
            return (False, "risk_scale_zero")
        max_loss = float(self.params.max_session_loss_usdc or 0.0)
        if max_loss > 0.0 and self._live_epoch_pnl <= -abs(max_loss):
            return (False, "session_loss_limit")
        if required_usdc > 0.0:
            free = self._free_collateral()
            if free is not None and free + 1e-9 < required_usdc:
                return (
                    False,
                    f"insufficient_collateral(free={free:.2f},req={required_usdc:.2f})",
                )
        veto = self.custom_risk_veto(required_usdc=required_usdc)
        if veto:
            return (False, str(veto))
        return (True, "ok")

    # ------------------------------------------------------------------
    # Protocol 6: LifecycleTransitionProtocol (升级/降级协议)
    # ------------------------------------------------------------------

    def on_promoted(self, result: LifecycleTransitionResult) -> None:
        """Lifecycle hook invoked after :meth:`promote_to_live` changes strategy state."""
        _ = result

    def on_demoted(self, result: LifecycleTransitionResult) -> None:
        """Lifecycle hook invoked after :meth:`demote_to_paper` changes strategy state."""
        _ = result

    def promote_to_live(
        self,
        *,
        reason: str,
        allocated_budget_pct: float | None = None,
        probation: bool = True,
    ) -> LifecycleTransitionResult:
        """Promote this strategy to LIVE execution (optionally under probation sizing)."""
        now_utc = datetime.now(UTC).isoformat()
        prev_tier = self._risk_tier
        prev_demoted = bool(self._demoted_to_paper)

        if getattr(self, "_is_paper_strategy", False):
            return LifecycleTransitionResult(
                strategy_id=str(self.strategy_id),
                action="promote",
                previous_tier=prev_tier,
                new_tier="PAPER_ONLY",
                previous_demoted=True,
                new_demoted=True,
                allocated_budget_pct=0.0,
                reason=f"shadow_paper_isolated:{reason}",
                changed=False,
                timestamp_utc=now_utc,
            )

        old_pct = self.effective_allocated_budget_pct()
        default_pct = 0.06 if probation else 0.10
        if allocated_budget_pct is not None:
            target_pct = max(0.0, min(1.0, float(allocated_budget_pct)))
        elif old_pct is not None and old_pct > 0.0:
            target_pct = max(0.0, min(1.0, float(old_pct)))
        else:
            target_pct = default_pct

        new_tier = RiskTier.SMALL_LOSS.value if probation else RiskTier.WARMUP.value
        risk_scale = 0.5 if probation else 1.0
        force_min_bet = bool(probation)

        self.apply_risk_directive(
            tier=new_tier,
            allocated_budget_pct=target_pct,
            risk_scale=risk_scale,
            force_min_bet=force_min_bet,
            demoted_to_paper=False,
            reason=reason,
        )
        if self._draining:
            self.set_draining(False)
            self._drain_reason = ""
        if prev_demoted:
            self._live_epoch_pnl = 0.0

        changed = (
            prev_tier != new_tier
            or prev_demoted
            or old_pct is None
            or abs(old_pct - target_pct) > 1e-9
        )
        result = LifecycleTransitionResult(
            strategy_id=str(self.strategy_id),
            action="promote",
            previous_tier=prev_tier,
            new_tier=new_tier,
            previous_demoted=prev_demoted,
            new_demoted=False,
            allocated_budget_pct=target_pct,
            reason=reason,
            changed=changed,
            timestamp_utc=now_utc,
        )
        if changed:
            self.on_promoted(result)
        return result

    def demote_to_paper(self, *, reason: str) -> LifecycleTransitionResult:
        """Hot-demote this strategy to Shadow Paper (cancels live BUILD, preserves exits)."""
        now_utc = datetime.now(UTC).isoformat()
        prev_tier = self._risk_tier
        prev_demoted = bool(self._demoted_to_paper)

        if getattr(self, "_is_paper_strategy", False):
            return LifecycleTransitionResult(
                strategy_id=str(self.strategy_id),
                action="demote",
                previous_tier=prev_tier,
                new_tier=RiskTier.DEMOTED_PAPER.value,
                previous_demoted=True,
                new_demoted=True,
                allocated_budget_pct=0.0,
                reason=reason,
                changed=False,
                timestamp_utc=now_utc,
            )

        self.apply_risk_directive(
            tier=RiskTier.DEMOTED_PAPER.value,
            allocated_budget_pct=0.0,
            risk_scale=0.0,
            force_min_bet=False,
            demoted_to_paper=True,
            reason=reason,
        )
        changed = (not prev_demoted) or (prev_tier != RiskTier.DEMOTED_PAPER.value)
        result = LifecycleTransitionResult(
            strategy_id=str(self.strategy_id),
            action="demote",
            previous_tier=prev_tier,
            new_tier=RiskTier.DEMOTED_PAPER.value,
            previous_demoted=prev_demoted,
            new_demoted=True,
            allocated_budget_pct=0.0,
            reason=reason,
            changed=changed,
            timestamp_utc=now_utc,
        )
        if changed:
            self.on_demoted(result)
        return result

    def enter_drain_mode(self, *, reason: str = "upgrade_drain") -> None:
        """Enter graceful drain mode: block new BUILD entries while letting exits settle."""
        self._drain_reason = str(reason)
        self.set_draining(True)

    def evaluate_promotion_gate(
        self,
        dsn: str | None = None,
        *,
        config_path: Path | str | None = None,
        policy: Any = None,
        allow_risk_tightening: bool = True,
        force_unverified_live: bool = False,
    ) -> Any:
        """Evaluate Layer-1 Shadow-Paper promotion gate via ``poly_mm.promotion``."""
        eval_params = load_params(config_path) if config_path is not None else self.params
        return evaluate_live_promotion_gate(
            live_slots=[(str(self.strategy_id), eval_params)],
            dsn=dsn,
            policy=policy,
            allow_risk_tightening=allow_risk_tightening,
            force_unverified_live=force_unverified_live,
        )

    # ------------------------------------------------------------------
    # Structured Inspection
    # ------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        """Return structured metadata describing this NautilusTrader strategy instance."""
        return {
            "strategy_id": str(self.strategy_id),
            "strategy_type": self.STRATEGY_TYPE,
            "strategy_version": self.STRATEGY_VERSION,
            "config_fingerprint": self.config_fingerprint(),
            "class_name": type(self).__name__,
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "use_binance_feed": self.use_binance_feed,
            "label": self.resolved_label(),
            "requires_binance_feed": self.REQUIRES_BINANCE_FEED,
            "preopen_quote_lead_sec": self.PREOPEN_QUOTE_LEAD_SEC,
            "allow_mid_window_spot_anchor_fallback": self.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK,
            "risk_tier": self._risk_tier,
            "protocols": [name for name, proto in STRATEGY_PROTOCOLS if isinstance(self, proto)],
        }


PolyStrategyBase = BasePolymarketStrategy

__all__ = [
    "BasePolymarketStrategy",
    "PolyStrategyBase",
]
