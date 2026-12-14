"""Encapsulated Multi-Strategy Parallel Service orchestration for poly-mm.

Centralizes all shared multi-strategy runtime plumbing:
- Declarative ``ServiceManifest`` / ``StrategySlotSpec`` loading and path resolution.
- ``MergeRedeemRouter`` for isolated condition-ID routing across N strategies.
- ``SharedWarmupCoordinator`` for deduplicated Binance REST kline warmup per symbol.
- ``MultiStrategyRuntime`` and ``build_multi_strategy_runtime`` for unified
  ``LiveNode`` construction, budget/label wiring, and Rich dry-run reporting.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import psycopg
from nautilus_trader.common import Environment
from nautilus_trader.model import InstrumentId, StrategyId
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from rich.markup import escape as rich_escape
from rich.table import Table

from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.config import BuyOnlyMMConfig, ShadowTakerPolicy, StrategyParams, load_params
from poly_mm.db import record_service_boot, resolve_dsn
from poly_mm.intel import MarketIntelConfig, MarketIntelHub
from poly_mm.ledger_book import LedgerStrategySpec, read_summary_row
from poly_mm.ma_regime import ALL_TIMEFRAMES, MultiTimeframeMAEngine
from poly_mm.ma_warmup import (
    WarmupReport,
    _emit_warning,
    _normalize_binance_symbol,
    fetch_binance_klines_async,
    fetch_binance_klines_sync,
    warmup_ma_engine_async,
    warmup_ma_engine_sync,
)
from poly_mm.merge_worker import (
    BatchMergeRedeemWorker,
    DryRunRelayerBackend,
    NautilusPositionBackend,
    PolymarketClientBackend,
    RelayerBackend,
)
from poly_mm.node import (
    LiveCredentials,
    build_live_node,
    build_polymarket_multi_interval_instrument_config,
    build_sandbox_exec_config,
)
from poly_mm.operator_control import apply_persisted_pause_state, run_strategy_control
from poly_mm.ops.maintenance import (
    DailyMaintenanceConfig,
    DailyMaintenanceReport,
    resolve_wallet_address,
    run_daily_maintenance,
    seconds_until_next_run,
)
from poly_mm.paper import PaperBuyOnlyMMStrategy, ShadowPaperBuyOnlyMMStrategy
from poly_mm.risk_allocator import (
    PersistedRiskState,
    PortfolioAllocationPlan,
    PortfolioRiskConfig,
    RiskTier,
    evaluate_portfolio_risk,
)
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy
from poly_mm.telegram import (
    TelegramCommandPoller,
    TelegramNotifier,
    format_daily_maintenance_card,
    format_paper_monitors_card,
    format_risk_allocation_card,
    format_risk_tier_change_alert,
    format_service_lifecycle_alert,
    format_service_status_card,
    format_tg_help_card,
)

if TYPE_CHECKING:
    from nautilus_trader.live import LiveNode

_VALID_BACKENDS: frozenset[str] = frozenset({"auto", "nautilus", "polymarket", "dry-run"})
_CLOB_MARKET_URL = "https://clob.polymarket.com/markets/{condition_id}"


def fetch_clob_market_winner(
    condition_id: str,
    *,
    timeout_sec: float = 6.0,
    proxy_url: str | None = None,
) -> Literal["Up", "Down"] | None:
    """Query Polymarket CLOB for official on-chain resolution of a binary Up/Down market."""
    cid = str(condition_id or "").strip()
    if not cid:
        return None
    url = _CLOB_MARKET_URL.format(condition_id=cid)
    req = urllib.request.Request(url, headers={"User-Agent": "poly-mm-reconcile/1.0"})
    try:
        if proxy_url:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
            )
            resp_ctx = opener.open(req, timeout=timeout_sec)
        else:
            resp_ctx = urllib.request.urlopen(req, timeout=timeout_sec)
        with resp_ctx as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or not payload.get("closed"):
        return None
    for tok in payload.get("tokens") or []:
        if isinstance(tok, dict) and tok.get("winner") is True:
            outcome = str(tok.get("outcome") or "").strip().lower()
            if outcome == "up":
                return "Up"
            if outcome == "down":
                return "Down"
    return None


def _dedupe_market_tape_recorders(
    params_list: Sequence[StrategyParams],
    slot_binance_flags: Sequence[bool],
) -> list[StrategyParams]:
    """Ensure at most ONE strategy records ``market_tape`` per ``(symbol, interval_mins)``.

    Prefers a slot with ``use_binance_feed=True`` so recorded rows always include live
    ``btc_mid`` alongside Polymarket L1 bid/ask + depth, then prefers an already-enabled
    recorder with the finest sampling interval. Preserves config fingerprints because
    ``record_market_tape`` is non-structural telemetry excluded from strategy fingerprints.
    """
    by_market: dict[tuple[str, int], list[int]] = {}
    for idx, p in enumerate(params_list):
        key = (p.symbol.strip().upper().removesuffix("USDT"), int(p.interval_mins))
        by_market.setdefault(key, []).append(idx)

    out = list(params_list)
    for indices in by_market.values():
        enabled = [i for i in indices if params_list[i].record_market_tape]
        if not enabled:
            continue
        finest_ms = min(params_list[i].record_market_tape_interval_ms for i in enabled)
        winner = min(
            indices,
            key=lambda i: (
                0 if slot_binance_flags[i] else 1,
                0 if params_list[i].record_market_tape else 1,
                params_list[i].record_market_tape_interval_ms,
                i,
            ),
        )
        for i in indices:
            if i == winner:
                if (
                    not out[i].record_market_tape
                    or out[i].record_market_tape_interval_ms != finest_ms
                ):
                    out[i] = out[i].model_copy(
                        update={
                            "record_market_tape": True,
                            "record_market_tape_interval_ms": finest_ms,
                        }
                    )
            elif out[i].record_market_tape:
                out[i] = out[i].model_copy(update={"record_market_tape": False})
    return out


def spot_instrument_id(symbol: str) -> InstrumentId:
    """Resolve a short symbol (e.g. ``BTC``) to its Binance Spot ``InstrumentId``."""
    clean = symbol.strip().upper()
    pair = clean if clean.endswith("USDT") else f"{clean}USDT"
    return InstrumentId.from_str(f"{pair}.BINANCE")


def _slot_min_operable_floor_usdc(params: StrategyParams) -> float:
    """Return the minimum free USDC needed for 1 operable minimum clip (incl. SL hedge).

    Mirrors ``poly_mm.sizing.compute_dynamic_sizing`` so SL-enabled strategies in
    ``SMALL_LOSS`` or ``WARMUP`` do not get starved into ``PAUSE=insufficient_affordable_cash``.
    Returns ``0.0`` when no SL hedge headroom above the default order floor is required.
    """
    if params.execution_family in (
        "twap_endgame",
        "btc_5m_preopen_mr",
        "convex_reversal",
        "regime_mm",
        "apex_alpha",
        "multi_horizon_15m",
    ):
        return 0.0
    if params.strategy_type in ("pure_poly", "btc_1h_har_mr", "almach_btc5m"):
        sub_cfg: dict[str, Any] = (
            (params.pure_poly or {})
            if params.strategy_type == "pure_poly"
            else (
                (params.almach_btc5m or {})
                if params.strategy_type == "almach_btc5m"
                else (params.har_mr_1h or {})
            )
        )
        default_sl = params.strategy_type in ("pure_poly", "almach_btc5m")
        if not bool(sub_cfg.get("sl_enabled", default_sl)):
            return 0.0
        soft_opp = float(sub_cfg.get("soft_sl_opp_price", params.soft_sl_opp_price))
        hard_opp = float(sub_cfg.get("hard_sl_opp_price", params.hard_sl_opp_price))
        slip_cap = float(sub_cfg.get("taker_slip_cap", params.taker_slip_cap))
        worst_hedge_px = min(0.99, max(soft_opp, hard_opp) + slip_cap)
    else:
        sl_opp_px = max(params.soft_sl_opp_price, params.hard_sl_opp_price)
        worst_hedge_px = min(0.99, sl_opp_px + params.taker_slip_cap)

    min_clip = max(float(params.min_order_shares), float(params.dynamic_min_clip_shares))
    ref_entry = float(params.dynamic_ref_entry_price)
    return round(min_clip * (ref_entry + worst_hedge_px) + 0.35, 2)


def select_relayer_backend(
    choice: str,
    creds: LiveCredentials,
    *,
    dry_run: bool,
) -> tuple[RelayerBackend, str]:
    """Instantiate the requested (or auto-detected) gasless Relayer backend."""
    normalized = choice.strip().lower()
    if normalized not in _VALID_BACKENDS:
        msg = f"Unsupported relayer backend {choice!r}; expected one of {sorted(_VALID_BACKENDS)}"
        raise ValueError(msg)

    if dry_run or normalized == "dry-run":
        return DryRunRelayerBackend(), "DryRunRelayerBackend"

    if normalized == "nautilus":
        return (
            NautilusPositionBackend(
                private_key=creds.private_key,
                funder=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
                proxy_url=creds.polymarket_proxy_url,
            ),
            "NautilusPositionBackend",
        )

    if normalized == "polymarket":
        return (
            PolymarketClientBackend(
                private_key=creds.private_key,
                wallet=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
            ),
            "PolymarketClientBackend",
        )

    # Auto selection: prefer PolymarketClientBackend (multi-market single-tx batch merge)
    if creds.private_key and creds.has_relayer_credentials():
        return (
            PolymarketClientBackend(
                private_key=creds.private_key,
                wallet=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
            ),
            "PolymarketClientBackend (auto)",
        )
    if creds.private_key:
        return (
            NautilusPositionBackend(
                private_key=creds.private_key,
                funder=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
                proxy_url=creds.polymarket_proxy_url,
            ),
            "NautilusPositionBackend (auto)",
        )
    return DryRunRelayerBackend(), "DryRunRelayerBackend (auto fallback)"


class StrategySlotSpec(BaseModel):
    """Declarative slot specification for a single strategy inside a ServiceManifest."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    label: str | None = None
    risk_group: Literal["low_risk", "medium_risk", "high_risk"] = "low_risk"
    config: str
    shadow_taker: ShadowTakerPolicy | None = None
    mode: Literal["live", "paper"] | None = None
    enabled: bool = True
    allocated_budget_usdc: float | None = Field(default=None, gt=0.0)
    allocated_budget_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    use_binance_feed: bool | None = None
    tg_notify_fills: bool | None = None
    tg_notify_settlements: bool | None = None
    tg_notify_circuit_breakers: bool | None = None


class PaperMonitorSpec(BaseModel):
    """Read-only spec for an external paper strategy shown inside service TG summaries."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    label: str
    symbol: str
    interval_mins: int = Field(ge=1)
    pg_dsn: str | None = None
    status_path: str | None = None
    strategy_id: str | None = None
    enabled: bool = True
    # Deprecated SQLite-era field: accepted for backwards compatibility, logged,
    # and ignored (the SQLite ledger file is never opened anymore).
    db_path: str | None = None

    @model_validator(mode="after")
    def _deprecate_db_path_monitor(self) -> PaperMonitorSpec:
        if self.db_path:
            logging.getLogger(__name__).warning(
                "PaperMonitorSpec.db_path (%s) is deprecated (SQLite ledger removed); "
                "use pg_dsn instead. The SQLite file will NOT be opened.",
                self.db_path,
            )
            self.db_path = None
        return self

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().upper().removesuffix("USDT")
            if not cleaned:
                msg = "PaperMonitorSpec.symbol must be a non-empty string"
                raise ValueError(msg)
            return cleaned
        return v


def seconds_until_next_summary_slot(
    now_utc: datetime | None = None,
    *,
    interval_mins: int = 60,
    align_clock: bool = True,
    tz_offset_hours: float = 8.0,
    grace_sec: float = 5.0,
) -> tuple[float, str]:
    """Compute ``(wait_sec, slot_label_local)`` until the next Telegram summary slot.

    When ``align_clock=True``, aligns pushes to exact local wall-clock boundaries
    measured from local midnight (e.g., ``interval_mins=60`` -> ``:00`` every hour;
    ``interval_mins=30`` -> ``:00`` and ``:30``), plus ``grace_sec`` so top-of-hour
    market settlements finish writing to SQLite before the summary card is built.
    Always guarantees ``wait_sec >= 5.0`` to prevent tight-loop double-fires.
    """
    cur_utc = (
        datetime.now(UTC)
        if now_utc is None
        else (
            now_utc.replace(tzinfo=UTC)
            if now_utc.tzinfo is None
            else now_utc.astimezone(UTC)
        )
    )
    tz = timezone(timedelta(hours=float(tz_offset_hours)))
    cur_local = cur_utc.astimezone(tz)
    step_mins = max(1, int(interval_mins))
    grace = max(0.0, float(grace_sec))
    min_sleep_sec = 5.0

    if not align_clock:
        wait_sec = max(60.0, float(step_mins) * 60.0)
        target_local = cur_local + timedelta(seconds=wait_sec)
        return (wait_sec, target_local.strftime("%H:%M"))

    midnight_local = cur_local.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed_sec = (cur_local - midnight_local).total_seconds()
    step_sec = float(step_mins) * 60.0

    slot_idx = int(elapsed_sec // step_sec)
    while True:
        slot_offset_sec = slot_idx * step_sec
        if slot_offset_sec >= 86400.0:
            slot_local = midnight_local + timedelta(days=1)
        else:
            slot_local = midnight_local + timedelta(seconds=slot_offset_sec)
        fire_local = slot_local + timedelta(seconds=grace)
        delta_sec = (fire_local.astimezone(UTC) - cur_utc).total_seconds()
        if delta_sec > 0.0:
            return (max(min_sleep_sec, delta_sec), slot_local.strftime("%H:%M"))
        if slot_offset_sec >= 86400.0:
            next_slot = midnight_local + timedelta(days=1, seconds=step_sec)
            next_fire = next_slot + timedelta(seconds=grace)
            return (
                max(min_sleep_sec, (next_fire.astimezone(UTC) - cur_utc).total_seconds()),
                next_slot.strftime("%H:%M"),
            )
        slot_idx += 1


class ServiceManifest(BaseModel):
    """Declarative multi-strategy service manifest (JSON-loadable)."""

    model_config = ConfigDict(extra="forbid")

    service_name: str = "poly-mm-service"
    mode: Literal["live", "paper"] = "live"
    use_binance_feed: bool = False
    pg_dsn: str | None = None
    backend: str = "auto"
    log_level: str = "INFO"
    base_latency_ms: int = Field(default=120, ge=0)
    cancel_latency_ms: int = Field(default=120, ge=0)
    tg_summary_mins: int = Field(default=30, ge=5)
    tg_summary_align_hourly: bool = True
    tg_summary_timezone_offset_hours: float = Field(default=8.0, ge=-12.0, le=14.0)
    tg_summary_clock_grace_sec: float = Field(default=5.0, ge=0.0, le=60.0)
    tg_notify_fills: bool | None = None
    tg_notify_settlements: bool | None = None
    tg_notify_circuit_breakers: bool | None = None
    tg_notify_lifecycle: bool = True
    tg_notify_summary: bool = True
    tg_include_paper_monitors: bool = True
    paper_monitors: list[PaperMonitorSpec] = Field(default_factory=list)
    # Books that share the ledger and Telegram summary but are not window strategies.
    ledger_strategies: list[LedgerStrategySpec] = Field(default_factory=list)
    # Deprecated SQLite-era field: accepted for backwards compatibility, logged,
    # and ignored (the SQLite ledger file is never opened anymore).
    db_path: str | None = None
    database: dict[str, Any] | None = None
    streaming: dict[str, Any] | None = None
    portfolio_risk: PortfolioRiskConfig = Field(
        default_factory=lambda: PortfolioRiskConfig(enabled=False)
    )
    daily_maintenance: DailyMaintenanceConfig = Field(default_factory=DailyMaintenanceConfig)
    market_intel: MarketIntelConfig = Field(
        default_factory=lambda: MarketIntelConfig(enabled=False)
    )
    strategies: list[StrategySlotSpec]

    @field_validator("backend", mode="before")
    @classmethod
    def _validate_backend(cls, v: Any) -> str:
        if not isinstance(v, str):
            msg = "backend must be a string"
            raise ValueError(msg)
        cleaned = v.strip().lower()
        if cleaned not in _VALID_BACKENDS:
            msg = f"Invalid backend {v!r}; expected one of {sorted(_VALID_BACKENDS)}"
            raise ValueError(msg)
        return cleaned

    @model_validator(mode="after")
    def _deprecate_db_path(self) -> ServiceManifest:
        if self.db_path:
            logging.getLogger(__name__).warning(
                "ServiceManifest.db_path (%s) is deprecated (SQLite ledger removed); "
                "use pg_dsn instead. Falling back to POLY_MM_PG_DSN / local default.",
                self.db_path,
            )
            self.db_path = None
        return self

    @model_validator(mode="after")
    def _validate_non_empty(self) -> ServiceManifest:
        if not self.strategies:
            msg = "ServiceManifest.strategies must contain at least one StrategySlotSpec"
            raise ValueError(msg)
        for slot in self.strategies:
            if slot.shadow_taker is not None and (slot.mode or self.mode) != "paper":
                raise ValueError("shadow_taker requires a paper slot")
        ledger_ids = [book.id for book in self.ledger_strategies]
        if len(ledger_ids) != len(set(ledger_ids)):
            raise ValueError("ServiceManifest.ledger_strategies contains a duplicate id")
        slot_ids = {slot.id for slot in self.strategies if slot.id}
        overlap = slot_ids.intersection(ledger_ids)
        if overlap:
            raise ValueError(
                f"ledger strategy id collides with a window slot: {sorted(overlap)}"
            )
        live_pct_sum = sum(
            s.allocated_budget_pct
            for s in self.strategies
            if s.enabled
            and (s.mode or self.mode) == "live"
            and s.allocated_budget_pct is not None
        )
        if live_pct_sum > 1.0 + 1e-6:
            msg = f"Enabled live allocated_budget_pct sum ({live_pct_sum:.2%}) exceeds 100%"
            raise ValueError(msg)
        return self

    @property
    def enabled_strategies(self) -> list[StrategySlotSpec]:
        """Return all enabled strategy slots in declaration order."""
        return [slot for slot in self.strategies if slot.enabled]

    @property
    def enabled_paper_monitors(self) -> list[PaperMonitorSpec]:
        """Return all enabled paper monitor entries in declaration order."""
        return [mon for mon in self.paper_monitors if mon.enabled]

    @property
    def enabled_ledger_strategies(self) -> list[LedgerStrategySpec]:
        """Return ledger books that should appear in the strategy center."""
        return [book for book in self.ledger_strategies if book.enabled]


def _resolve_manifest_config_path(raw_path: str, manifest_dir: Path) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return str(candidate)
    rel_manifest = manifest_dir / candidate
    if rel_manifest.exists():
        return str(rel_manifest.resolve())
    rel_cwd = Path.cwd() / candidate
    if rel_cwd.exists():
        return str(rel_cwd.resolve())
    repo_root = Path(__file__).resolve().parent.parent.parent
    rel_repo = repo_root / candidate
    if rel_repo.exists():
        return str(rel_repo.resolve())
    return str(rel_manifest)


def load_service_manifest(path: str | Path) -> ServiceManifest:
    """Load and validate a :class:`ServiceManifest` JSON file, resolving relative config paths."""
    manifest_path = Path(path).resolve()
    manifest = ServiceManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    resolved_slots = [
        slot.model_copy(
            update={"config": _resolve_manifest_config_path(slot.config, manifest_dir)}
        )
        for slot in manifest.strategies
    ]
    resolved_monitors = [
        mon.model_copy(
            update={
                "status_path": (
                    _resolve_manifest_config_path(mon.status_path, manifest_dir)
                    if mon.status_path
                    else None
                ),
            }
        )
        for mon in manifest.paper_monitors
    ]
    resolved_ledgers = [
        book.model_copy(
            update={
                "config": (
                    _resolve_manifest_config_path(book.config, manifest_dir)
                    if book.config
                    else None
                ),
            }
        )
        for book in manifest.ledger_strategies
    ]
    return manifest.model_copy(
        update={
            "strategies": resolved_slots,
            "paper_monitors": resolved_monitors,
            "ledger_strategies": resolved_ledgers,
        }
    )


def _read_paper_monitor_stats(mon: PaperMonitorSpec) -> tuple[int, int, float]:
    """Read cumulative ``(wins, losses, pnl)`` for a paper monitor fail-open and read-only."""
    if mon.pg_dsn:
        conn: Any | None = None
        try:
            from poly_mm.db import connect as pg_connect

            conn = pg_connect(mon.pg_dsn)
            where = ["UPPER(mode) = 'PAPER'", "UPPER(symbol) = %s", "interval_mins = %s"]
            params: list[Any] = [mon.symbol.upper(), int(mon.interval_mins)]
            if mon.strategy_id:
                where.append("strategy_id = %s")
                params.append(mon.strategy_id)
            row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(CASE WHEN net_pnl > 1e-6 THEN 1 ELSE 0 END), 0) AS wins,
                    COALESCE(SUM(CASE WHEN net_pnl < -1e-6 THEN 1 ELSE 0 END), 0) AS losses,
                    COALESCE(SUM(net_pnl), 0.0) AS pnl
                FROM window_results
                WHERE {' AND '.join(where)}
                """,
                params,
            ).fetchone()
            if row is not None:
                return int(row[0] or 0), int(row[1] or 0), float(row[2] or 0.0)
        except psycopg.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    if mon.status_path:
        status_file = Path(mon.status_path)
        if status_file.is_file():
            try:
                payload = json.loads(status_file.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    return (
                        int(payload.get("winning_windows") or 0),
                        int(payload.get("losing_windows") or 0),
                        float(payload.get("realized_pnl") or 0.0),
                    )
            except (OSError, ValueError, TypeError):
                pass

    return 0, 0, 0.0


def _read_paper_monitor_row(mon: PaperMonitorSpec) -> dict[str, Any]:
    """Build a summary row dict for an external paper monitor."""
    wins, losses, pnl = _read_paper_monitor_stats(mon)
    return {
        "id": mon.id or f"POLY-PAPER-{mon.symbol.upper()}{mon.interval_mins}M",
        "label": mon.label,
        "symbol": mon.symbol.upper(),
        "interval_mins": mon.interval_mins,
        "mode": "PAPER",
        "wins": wins,
        "losses": losses,
        "pnl": pnl,
    }


class MergeRedeemRouter:
    """Routes merge/redeem enqueue calls and relayer confirmations across N strategies."""

    def __init__(
        self,
        worker: BatchMergeRedeemWorker,
        strategies: Sequence[BuyOnlyFavoriteMMStrategy] | None = None,
    ) -> None:
        self.worker = worker
        self._strategies: Sequence[BuyOnlyFavoriteMMStrategy] = (
            strategies if strategies is not None else []
        )
        self.cid_owner: dict[str, BuyOnlyFavoriteMMStrategy] = {}

    def bind_strategies(self, strategies: Sequence[BuyOnlyFavoriteMMStrategy]) -> None:
        """Bind (or re-bind) the ordered strategy sequence used by indexed callbacks."""
        self._strategies = strategies

    def wire_worker(self) -> None:
        """Attach confirmation/drop callbacks directly onto the shared worker."""
        self.worker.on_merge_confirmed = self.route_merge_confirmed
        self.worker.on_redeem_confirmed = self.route_redeem_confirmed
        self.worker.on_redeem_dropped = self.route_redeem_dropped

    def make_merge_callback(self, idx: int) -> Callable[[str, float], None]:
        """Build an enqueue_merge callback that records ownership for strategy ``idx``."""

        def _cb(cid: str, shares: float) -> None:
            self.cid_owner[cid] = self._strategies[idx]
            self.worker.enqueue_merge(cid, shares)

        return _cb

    def make_redeem_callback(self, idx: int) -> Callable[[str, float], None]:
        """Build an enqueue_redeem callback that records ownership for strategy ``idx``."""

        def _cb(cid: str, est_usdc: float) -> None:
            self.cid_owner[cid] = self._strategies[idx]
            self.worker.enqueue_redeem(cid, est_usdc)

        return _cb

    def route_merge_confirmed(self, cid: str, shares: float) -> None:
        """Deliver a relayer merge confirmation to the owning strategy."""
        owner = self.cid_owner.get(cid)
        if owner is not None:
            owner.confirm_merge(cid, shares)
            return
        for strat in self._strategies:
            if cid in strat._windows or cid in strat._merge_enqueue_acct_free:
                strat.confirm_merge(cid, shares)
                return

    def route_redeem_confirmed(self, cid: str, usdc: float) -> None:
        """Deliver a relayer redemption confirmation to the owning strategy."""
        owner = self.cid_owner.pop(cid, None)
        if owner is not None:
            owner.confirm_redeem(cid, usdc)
            return
        for strat in self._strategies:
            if cid in strat._pending_redeem_usdc or cid in strat._redeem_enqueue_acct_free:
                strat.confirm_redeem(cid, usdc)
                return

    def route_redeem_dropped(self, cid: str) -> None:
        """Deliver a relayer redemption drop notification to the owning strategy."""
        owner = self.cid_owner.pop(cid, None)
        if owner is not None:
            owner.clear_pending_redeem(cid)
            return
        for strat in self._strategies:
            if cid in strat._pending_redeem_usdc:
                strat.clear_pending_redeem(cid)
                return


class SharedWarmupCoordinator:
    """Deduplicates Binance REST kline warmup per unique symbol across all strategies."""

    def __init__(
        self,
        ma_engines: Sequence[tuple[StrategyParams, MultiTimeframeMAEngine]] = (),
        chop_monitors: Sequence[tuple[StrategyParams, ChopRegimeMonitor]] = (),
        har_mr_trackers: Sequence[tuple[StrategyParams, Any]] = (),
        vol_estimators: Sequence[tuple[StrategyParams, Any]] = (),
    ) -> None:
        self._ma_entries: list[tuple[StrategyParams, MultiTimeframeMAEngine]] = list(ma_engines)
        self._chop_entries: list[tuple[StrategyParams, ChopRegimeMonitor]] = list(chop_monitors)
        self._har_entries: list[tuple[StrategyParams, Any]] = list(har_mr_trackers)
        self._vol_entries: list[tuple[StrategyParams, Any]] = list(vol_estimators)

    def register(
        self,
        params: StrategyParams,
        *,
        ma_engine: MultiTimeframeMAEngine | None = None,
        chop_monitor: ChopRegimeMonitor | None = None,
        har_mr_tracker: Any | None = None,
        vol_estimator: Any | None = None,
    ) -> None:
        """Register optional MA engine, ChopRegime monitor, HAR-MR tracker, and/or vol estimator."""
        if ma_engine is not None:
            self._ma_entries.append((params, ma_engine))
        if chop_monitor is not None:
            self._chop_entries.append((params, chop_monitor))
        if har_mr_tracker is not None:
            self._har_entries.append((params, har_mr_tracker))
        if vol_estimator is not None:
            self._vol_entries.append((params, vol_estimator))

    def _seed_vol_estimators(self, sym: str, bars: Sequence[Any]) -> int:
        """Seed registered RollingSubsampledVolEstimator instances for ``sym`` from 1m bars."""
        if not bars or not self._vol_entries:
            return 0
        norm_sym = sym.strip().upper().removesuffix("USDT")
        targets = [
            est
            for p_vol, est in self._vol_entries
            if p_vol.symbol.strip().upper().removesuffix("USDT") == norm_sym
        ]
        if not targets:
            return 0
        ordered = sorted(
            bars,
            key=lambda b: int(
                getattr(b, "close_time_ms", 0) or (getattr(b, "open_ms", 0) + 60_000)
            ),
        )
        seeded = 0
        for b in ordered:
            close_px = float(getattr(b, "close", 0.0) or 0.0)
            ts_ms = int(getattr(b, "close_time_ms", 0) or (getattr(b, "open_ms", 0) + 60_000))
            if close_px <= 0.0 or ts_ms <= 0:
                continue
            for est in targets:
                est.update(close_px, ts_ms)
            seeded += 1
        return seeded

    @property
    def ma_count(self) -> int:
        return len(self._ma_entries)

    @property
    def chop_count(self) -> int:
        return len(self._chop_entries)

    @property
    def har_mr_count(self) -> int:
        return len(self._har_entries)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Ordered unique normalized base symbols registered for warmup."""
        seen: list[str] = []
        for params, _ in self._ma_entries:
            sym = params.symbol.strip().upper().removesuffix("USDT")
            if sym not in seen:
                seen.append(sym)
        for params, _ in self._chop_entries:
            sym = params.symbol.strip().upper().removesuffix("USDT")
            if sym not in seen:
                seen.append(sym)
        for params, _ in self._har_entries:
            sym = params.symbol.strip().upper().removesuffix("USDT")
            if sym not in seen:
                seen.append(sym)
        return tuple(seen)

    def _grouped(
        self,
    ) -> dict[
        str,
        tuple[
            list[tuple[StrategyParams, MultiTimeframeMAEngine]],
            list[tuple[StrategyParams, ChopRegimeMonitor]],
        ],
    ]:
        groups: dict[
            str,
            tuple[
                list[tuple[StrategyParams, MultiTimeframeMAEngine]],
                list[tuple[StrategyParams, ChopRegimeMonitor]],
            ],
        ] = {}
        for params, eng in self._ma_entries:
            sym = params.symbol.strip().upper().removesuffix("USDT")
            groups.setdefault(sym, ([], []))[0].append((params, eng))
        for params, mon in self._chop_entries:
            sym = params.symbol.strip().upper().removesuffix("USDT")
            groups.setdefault(sym, ([], []))[1].append((params, mon))
        return groups

    @staticmethod
    def _fan_out_from_primary(
        primary_eng: MultiTimeframeMAEngine,
        extra_engines: Sequence[MultiTimeframeMAEngine],
        extra_chops: Sequence[ChopRegimeMonitor],
        *,
        now_ns: int,
    ) -> None:
        bars_by_tf = primary_eng.closed_bars_by_tf()
        for eng in extra_engines:
            for tf in ALL_TIMEFRAMES:
                tf_bars = bars_by_tf.get(tf)
                if tf_bars:
                    eng.seed_klines(tf, tf_bars, now_ns=now_ns)
            eng.seed_partial_htf_from_1m(now_ns)
        bars_1m = bars_by_tf.get("1m")
        if bars_1m:
            for cm in extra_chops:
                cm.seed_bars(bars_1m)

    def warmup_sync(
        self,
        *,
        proxy_url: str | None = None,
        logger: Any | None = None,
        now_ns: int | None = None,
    ) -> dict[str, WarmupReport]:
        """Synchronously fetch Binance klines once per symbol and fan out to all strategies."""
        reports: dict[str, WarmupReport] = {}
        eff_now_ns = now_ns if now_ns is not None else time.time_ns()
        eff_now_ms = eff_now_ns // 1_000_000

        for sym, (ma_list, chop_list) in self._grouped().items():
            if ma_list:
                _, first_eng = ma_list[0]
                first_chop = chop_list[0][1] if chop_list else None
                max_limit = max(p.ma_warmup_limit for p, _ in ma_list)
                max_timeout = max(p.ma_warmup_timeout_sec for p, _ in ma_list)
                reports[sym] = warmup_ma_engine_sync(
                    first_eng,
                    symbol=sym,
                    limit=max_limit,
                    proxy_url=proxy_url,
                    timeout_sec=max_timeout,
                    now_ns=eff_now_ns,
                    logger=logger,
                    chop_monitor=first_chop,
                )
                self._fan_out_from_primary(
                    first_eng,
                    [eng for _, eng in ma_list[1:]],
                    [cm for _, cm in chop_list[1:]],
                    now_ns=eff_now_ns,
                )
            elif chop_list:
                t0 = time.monotonic()
                max_limit = max(60, max(p.chop_lookback_bars + 10 for p, _ in chop_list))
                max_timeout = max(p.ma_warmup_timeout_sec for p, _ in chop_list)
                rest_symbol = _normalize_binance_symbol(sym)
                fetched, errors = fetch_binance_klines_sync(
                    rest_symbol,
                    ("1m",),
                    limit=max_limit,
                    proxy_url=proxy_url,
                    timeout_sec=max_timeout,
                    now_ms=eff_now_ms,
                )
                bars_1m = fetched.get("1m", [])
                seeded = 0
                for _, cm in chop_list:
                    seeded = cm.seed_bars(bars_1m)
                warm = all(cm.warm for _, cm in chop_list)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                if errors:
                    failed_str = ", ".join(f"{tf}({err})" for tf, err in errors.items())
                    _emit_warning(
                        logger,
                        f"Chop 1m REST warmup degraded for {rest_symbol} "
                        f"(warm={warm}): {failed_str}",
                    )
                reports[sym] = WarmupReport(
                    symbol=rest_symbol,
                    seeded_counts={"1m": seeded},
                    errors=dict(errors),
                    elapsed_ms=round(elapsed_ms, 2),
                    warm=warm,
                )

        if self._har_entries:
            from poly_mm.har_mr_1h import fetch_binance_1m_klines

            har_by_sym: dict[str, list[tuple[StrategyParams, Any]]] = {}
            for p_har, trk in self._har_entries:
                sym = p_har.symbol.strip().upper().removesuffix("USDT")
                har_by_sym.setdefault(sym, []).append((p_har, trk))
            for sym, har_list in har_by_sym.items():
                t0 = time.monotonic()
                rest_symbol = _normalize_binance_symbol(sym)
                max_timeout = max(p.ma_warmup_timeout_sec for p, _ in har_list)
                bars = fetch_binance_1m_klines(
                    symbol=rest_symbol,
                    limit=1500,
                    timeout_sec=max_timeout,
                    proxy_url=proxy_url,
                    now_ms=eff_now_ms,
                )
                seeded = 0
                for _, trk in har_list:
                    seeded = trk.seed_closed_1m_bars(bars)
                self._seed_vol_estimators(sym, bars)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                if sym not in reports:
                    reports[sym] = WarmupReport(
                        symbol=rest_symbol,
                        seeded_counts={"1m_har": seeded},
                        errors={} if seeded > 0 else {"1m_har": "empty"},
                        elapsed_ms=round(elapsed_ms, 2),
                        warm=seeded >= 60,
                    )

        return reports

    async def warmup_async(
        self,
        *,
        proxy_url: str | None = None,
        logger: Any | None = None,
        now_ns: int | None = None,
    ) -> dict[str, WarmupReport]:
        """Asynchronously fetch Binance klines once per symbol and fan out to all strategies."""
        reports: dict[str, WarmupReport] = {}
        eff_now_ns = now_ns if now_ns is not None else time.time_ns()
        eff_now_ms = eff_now_ns // 1_000_000

        for sym, (ma_list, chop_list) in self._grouped().items():
            if ma_list:
                _, first_eng = ma_list[0]
                first_chop = chop_list[0][1] if chop_list else None
                max_limit = max(p.ma_warmup_limit for p, _ in ma_list)
                max_timeout = max(p.ma_warmup_timeout_sec for p, _ in ma_list)
                reports[sym] = await warmup_ma_engine_async(
                    first_eng,
                    symbol=sym,
                    limit=max_limit,
                    proxy_url=proxy_url,
                    timeout_sec=max_timeout,
                    now_ns=eff_now_ns,
                    logger=logger,
                    chop_monitor=first_chop,
                )
                self._fan_out_from_primary(
                    first_eng,
                    [eng for _, eng in ma_list[1:]],
                    [cm for _, cm in chop_list[1:]],
                    now_ns=eff_now_ns,
                )
            elif chop_list:
                t0 = time.monotonic()
                max_limit = max(60, max(p.chop_lookback_bars + 10 for p, _ in chop_list))
                max_timeout = max(p.ma_warmup_timeout_sec for p, _ in chop_list)
                rest_symbol = _normalize_binance_symbol(sym)
                fetched, errors = await fetch_binance_klines_async(
                    rest_symbol,
                    ("1m",),
                    limit=max_limit,
                    proxy_url=proxy_url,
                    timeout_sec=max_timeout,
                    now_ms=eff_now_ms,
                )
                bars_1m = fetched.get("1m", [])
                seeded = 0
                for _, cm in chop_list:
                    seeded = cm.seed_bars(bars_1m)
                warm = all(cm.warm for _, cm in chop_list)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                if errors:
                    failed_str = ", ".join(f"{tf}({err})" for tf, err in errors.items())
                    _emit_warning(
                        logger,
                        f"Chop 1m REST warmup degraded for {rest_symbol} "
                        f"(warm={warm}): {failed_str}",
                    )
                reports[sym] = WarmupReport(
                    symbol=rest_symbol,
                    seeded_counts={"1m": seeded},
                    errors=dict(errors),
                    elapsed_ms=round(elapsed_ms, 2),
                    warm=warm,
                )

        if self._har_entries:
            from poly_mm.har_mr_1h import fetch_binance_1m_klines_async

            har_by_sym_async: dict[str, list[tuple[StrategyParams, Any]]] = {}
            for p_har, trk in self._har_entries:
                sym = p_har.symbol.strip().upper().removesuffix("USDT")
                har_by_sym_async.setdefault(sym, []).append((p_har, trk))
            for sym, har_list in har_by_sym_async.items():
                t0 = time.monotonic()
                rest_symbol = _normalize_binance_symbol(sym)
                max_timeout = max(p.ma_warmup_timeout_sec for p, _ in har_list)
                bars = await fetch_binance_1m_klines_async(
                    symbol=rest_symbol,
                    limit=1500,
                    timeout_sec=max_timeout,
                    proxy_url=proxy_url,
                    now_ms=eff_now_ms,
                )
                seeded = 0
                for _, trk in har_list:
                    seeded = trk.seed_closed_1m_bars(bars)
                self._seed_vol_estimators(sym, bars)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                if sym not in reports:
                    reports[sym] = WarmupReport(
                        symbol=rest_symbol,
                        seeded_counts={"1m_har": seeded},
                        errors={} if seeded > 0 else {"1m_har": "empty"},
                        elapsed_ms=round(elapsed_ms, 2),
                        warm=seeded >= 60,
                    )

        return reports


@dataclass(frozen=True, slots=True)
class ResolvedStrategySlot:
    """Resolved runtime metadata for a single strategy inside :class:`MultiStrategyRuntime`."""

    spec: StrategySlotSpec
    config_path: Path
    params: StrategyParams
    strategy_id: StrategyId
    label: str | None
    allocated_budget_usdc: float | None
    strategy: BuyOnlyFavoriteMMStrategy
    mode: Literal["live", "paper"] = "live"
    allocated_budget_pct: float | None = None
    demoted_from_live: bool = False


@dataclass
class MultiStrategyRuntime:
    """Assembled multi-strategy LiveNode runtime with isolated strategies & shared plumbing."""

    service_name: str
    mode: Literal["live", "paper"]
    slots: list[ResolvedStrategySlot]
    strategies: list[BuyOnlyFavoriteMMStrategy]
    node: LiveNode | None
    worker: BatchMergeRedeemWorker | None
    router: MergeRedeemRouter | None
    warmup: SharedWarmupCoordinator
    notifier: TelegramNotifier
    store: TradeStore | None
    backend_label: str
    extra_spot_symbols: tuple[str, ...]
    missing_credentials: list[str]
    include_exec_client: bool
    dry_run: bool
    credentials: LiveCredentials
    use_binance_feed: bool = False
    data_dir: Path | None = None
    base_latency_ms: int = 120
    cancel_latency_ms: int = 120
    tg_summary_mins: int = 30
    tg_summary_align_hourly: bool = True
    tg_summary_timezone_offset_hours: float = 8.0
    tg_summary_clock_grace_sec: float = 5.0
    tg_notify_lifecycle: bool = True
    tg_notify_summary: bool = True
    tg_include_paper_monitors: bool = True
    paper_monitors: list[PaperMonitorSpec] = field(default_factory=list)
    ledger_strategies: list[LedgerStrategySpec] = field(default_factory=list)
    pg_dsn: str | None = None
    manifest_path: Path | None = None
    portfolio_risk: PortfolioRiskConfig = field(
        default_factory=lambda: PortfolioRiskConfig(enabled=False)
    )
    daily_maintenance: DailyMaintenanceConfig = field(default_factory=DailyMaintenanceConfig)
    intel_hub: MarketIntelHub | None = None
    last_risk_plan: PortfolioAllocationPlan | None = None
    last_maintenance_report: DailyMaintenanceReport | None = None
    started_monotonic: float = field(default_factory=time.monotonic)
    _last_sent_summary_slot_key: str | None = field(default=None, init=False, repr=False)
    _summary_delta_baseline: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _operator_paused: dict[str, bool] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._summary_delta_baseline = self._snapshot_summary_totals()

    @property
    def multi_strategy(self) -> bool:
        return len(self.strategies) > 1

    def render_dry_run_table(self, title: str | None = None) -> Table:
        """Render a shared Rich dry-run table for ``live``, ``paper``, and ``service``."""
        if title is None:
            title = (
                "Paper Trading Dry-Run Validation (Native SandboxExecutionClient)"
                if self.mode == "paper"
                else "LiveNode Dry-Run Validation (No Network / No Orders)"
            )
        table = Table(title=title, show_header=True, header_style="bold green")
        table.add_column("Component", style="bold")
        table.add_column("Status / Configuration")

        params_list = [slot.params for slot in self.slots]
        primary_params = params_list[0]

        table.add_row("Service", f"{self.service_name} (mode={self.mode})")
        table.add_row(
            "Config(s)",
            ", ".join(
                f"{slot.config_path} ({slot.params.symbol} "
                f"{slot.params.interval_mins}m/{slot.params.strategy_type})"
                for slot in self.slots
            ),
        )
        if self.node is not None:
            table.add_row("LiveNode TraderId", str(self.node.trader_id))
        table.add_row(
            "Strategy" if not self.multi_strategy else "Strategies",
            (
                f"{self.strategies[0].__class__.__name__} ({self.strategies[0].strategy_id})"
                + (
                    f" {rich_escape(f'[{self.slots[0].label}]')}"
                    if self.slots[0].label
                    else ""
                )
                if not self.multi_strategy
                else " | ".join(
                    f"{slot.strategy_id}"
                    + (f" {rich_escape(f'[{slot.label}]')}" if slot.label else "")
                    + f" ({slot.params.strategy_type})"
                    for slot in self.slots
                )
            ),
        )
        table.add_row("Strategy Type", ", ".join(p.strategy_type for p in params_list))
        risk_groups = [
            f"{slot.strategy_id}:{slot.spec.risk_group}"
            for slot in self.slots
        ]
        if risk_groups:
            table.add_row("Risk Groups", " | ".join(risk_groups))

        has_budgets = any(
            slot.allocated_budget_usdc is not None or slot.allocated_budget_pct is not None
            for slot in self.slots
        )
        if has_budgets:
            total_budget = sum(
                slot.allocated_budget_usdc
                for slot in self.slots
                if slot.allocated_budget_usdc is not None
            )
            total_pct = sum(
                slot.allocated_budget_pct
                for slot in self.slots
                if slot.allocated_budget_pct is not None
            )
            budget_parts = []
            for slot in self.slots:
                lbl = f" {rich_escape(f'[{slot.label}]')}" if slot.label else ""
                if slot.allocated_budget_pct is not None:
                    tag = f": {slot.allocated_budget_pct * 100:.0f}% (dynamic)"
                elif slot.allocated_budget_usdc is not None:
                    tag = f": ${slot.allocated_budget_usdc:.2f}"
                else:
                    tag = ": shared"
                budget_parts.append(f"{slot.strategy_id}{lbl}{tag}")
            if total_pct > 0.0 and total_budget > 0.0:
                total_label = f"total=dynamic {total_pct * 100:.0f}% + ${total_budget:.2f}"
            elif total_pct > 0.0:
                total_label = f"total=dynamic {total_pct * 100:.0f}%"
            else:
                total_label = f"total=${total_budget:.2f}"
            table.add_row(
                "Allocated Budgets",
                f"{' | '.join(budget_parts)} ({total_label})",
            )
        else:
            table.add_row("Allocated Budgets", "Shared wallet (no per-strategy cap)")

        if self.mode == "paper":
            table.add_row(
                "Execution Engine",
                "NautilusTrader 2.0 SandboxExecutionClient (pUSD + USDC)",
            )
        table.add_row(
            "Spot Feed",
            f"{spot_instrument_id(primary_params.symbol)} (Binance Spot JSON public mode)"
            if self.use_binance_feed
            else "Disabled (100% Polymarket-Native)",
        )
        table.add_row(
            "Cross-Asset Feed",
            ", ".join(f"{spot_instrument_id(s)}" for s in self.extra_spot_symbols)
            if (self.use_binance_feed and self.extra_spot_symbols)
            else "Disabled",
        )

        sess_enabled = [p for p in params_list if p.session_regime_enabled]
        if sess_enabled:
            sp = sess_enabled[0]
            table.add_row(
                "Session Regime",
                f"Enabled (night_utc={list(sp.session_night_utc_hours)}, "
                f"risk={sp.session_night_risk_mult:.2f}x, "
                f"min_sig={sp.session_night_min_sigma_1m_bps:.0f}bp)",
            )
        else:
            table.add_row("Session Regime", "Disabled")

        chop_enabled = (
            [p for p in params_list if p.chop_regime_enabled]
            if self.use_binance_feed
            else []
        )
        if chop_enabled:
            cp = chop_enabled[0]
            table.add_row(
                "Chop Regime",
                f"Enabled ({len(chop_enabled)}/{len(params_list)}; "
                f"wick>={cp.chop_wick_ratio_thresh:.2f}, "
                f"dead_rv<{cp.chop_dead_rv_max_bps:.1f}bp "
                f"pause={cp.chop_dead_pause_build}, "
                f"wide_risk={cp.chop_wide_risk_mult:.2f}x)",
            )
        else:
            table.add_row("Chop Regime", "Disabled")

        tape_enabled = [p for p in params_list if p.record_market_tape]
        table.add_row(
            "Market Tape",
            f"Enabled ({tape_enabled[0].record_market_tape_interval_ms}ms PG ledger)"
            if tape_enabled
            else "Disabled",
        )
        if self.intel_hub is not None and self.intel_hub.config.enabled:
            ic = self.intel_hub.config
            table.add_row(
                "Market Intel Hub",
                f"Enabled ({ic.symbol} | binance={ic.binance_poll_sec:.0f}s "
                f"| dvol={ic.dvol_poll_sec:.0f}s | coinbase={ic.coinbase_poll_sec:.0f}s)",
            )
        else:
            table.add_row("Market Intel Hub", "Disabled")

        if self.mode == "live" and self.worker is not None:
            table.add_row(
                "Polymarket Exec Client",
                "Wired (heartbeat_enabled=True)"
                if self.include_exec_client
                else f"Skipped in dry-run (missing env: {', '.join(self.missing_credentials)})",
            )
            table.add_row(
                "Merge/Redeem Worker",
                f"{self.backend_label} | min_merge={self.worker.min_merge_shares} | "
                f"merge_poll={self.worker.merge_poll_sec}s "
                f"(debounce={self.worker.merge_settle_debounce_sec}s) | "
                f"redeem_poll={self.worker.redeem_poll_sec}s "
                f"(grace={self.worker.redeem_grace_sec}s)",
            )
            table.add_row(
                "Callback Wiring",
                (
                    f"cid-routed ({len(self.strategies)} isolated strategies) "
                    "<-> BatchMergeRedeemWorker"
                    if self.multi_strategy
                    else "strategy.merge_callback -> worker.enqueue_merge; "
                    "worker.on_merge_confirmed -> strategy.confirm_merge"
                ),
            )
        elif self.mode == "paper":
            table.add_row("Proxy URL", self.credentials.polymarket_proxy_url or "(direct)")
            table.add_row(
                "Sim Latency",
                f"base={self.base_latency_ms}ms | cancel={self.cancel_latency_ms}ms",
            )
            if self.data_dir is not None:
                table.add_row("Data Dir", str(self.data_dir))

        table.add_row(
            "MA Regime",
            (
                "Enabled (warmup skipped in dry-run)"
                if not self.multi_strategy
                else f"Enabled on {self.warmup.ma_count}/{len(self.strategies)} strategy(ies) "
                f"(shared symbols={','.join(self.warmup.symbols)}; warmup skipped in dry-run)"
            )
            if self.warmup.ma_count > 0
            else "Disabled",
        )
        table.add_row(
            "Dynamic Sizing",
            " | ".join(
                (
                    f"{p.interval_mins}m: dyn({p.dynamic_max_risk_pct:.1%}, "
                    f"cap={p.dynamic_max_clip_shares:.0f}/{p.dynamic_max_net_shares_cap:.0f})"
                    if p.dynamic_sizing_enabled
                    else f"{p.interval_mins}m: static({p.clip_shares:.0f}/{p.max_net_shares:.0f})"
                )
                for p in params_list
            ),
        )
        in_proc_paper = [
            slot for slot in self.slots if slot.mode == "paper" and self.mode == "live"
        ]
        if in_proc_paper or self.paper_monitors:
            parts: list[str] = [
                f"{slot.label or slot.strategy_id.value} ({slot.params.symbol} "
                f"{slot.params.interval_mins}m, in-process shadow)"
                for slot in in_proc_paper
            ]
            parts.extend(
                f"{mon.label} ({mon.symbol} {mon.interval_mins}m, external)"
                for mon in self.paper_monitors
            )
            table.add_row(
                "Paper Monitors",
                " | ".join(parts)
                + ("" if self.tg_include_paper_monitors else " [hidden in TG]"),
            )
        else:
            table.add_row("Paper Monitors", "Disabled")
        fills_on = sum(1 for s in self.strategies if s._tg_fills_enabled())
        settle_on = sum(1 for s in self.strategies if s._tg_settlements_enabled())
        cb_on = sum(1 for s in self.strategies if s._tg_circuit_breakers_enabled())
        n_strats = len(self.strategies)
        has_paper_tg = bool(
            in_proc_paper or (self.tg_include_paper_monitors and self.paper_monitors)
        )
        table.add_row(
            "Portfolio Risk",
            (
                f"Enabled (rebalance={self.portfolio_risk.rebalance_interval_sec:.0f}s | "
                f"small_loss={self.portfolio_risk.small_loss_min_pct:.0%}-"
                f"{self.portfolio_risk.small_loss_max_pct:.0%} min-bet | "
                f"major_loss>={self.portfolio_risk.major_loss_pool_pct:.0%}/"
                f"${self.portfolio_risk.major_loss_min_usdc:.0f} -> PAPER)"
            )
            if self.portfolio_risk.enabled
            else "Disabled (static manifest pct)",
        )
        dm = self.daily_maintenance
        tz_sign = "+" if dm.timezone_offset_hours >= 0 else ""
        bk_tag = "keep_all" if dm.backup_retention_days == 0 else f"{dm.backup_retention_days}d"
        stor_tag = (
            f"cold_archive={dm.market_tape_retention_days}d"
            if dm.archive_cold_telemetry
            else ("prune" if dm.prune_telemetry else "keep_hot")
        )
        table.add_row(
            "Daily Maintenance",
            (
                f"Enabled (daily {dm.run_hour_local:02d}:{dm.run_minute_local:02d} "
                f"UTC{tz_sign}{dm.timezone_offset_hours:g} | "
                f"redeem_sweep={'on' if dm.sweep_unclaimed_redeems else 'off'} | "
                f"rebalance={'on' if dm.rebalance_portfolio else 'off'} | "
                f"{stor_tag} | "
                f"backup={bk_tag} | "
                f"env_audit={'on' if dm.run_env_audit else 'off'})"
            )
            if dm.enabled
            else "Disabled",
        )
        table.add_row(
            "TG Alerts",
            f"summary={'on' if self.tg_notify_summary else 'off'} ({self.tg_summary_mins}m) | "
            f"lifecycle={'on' if self.tg_notify_lifecycle else 'off'} | "
            f"fills={fills_on}/{n_strats} | "
            f"settlements={settle_on}/{n_strats} | "
            f"cb={cb_on}/{n_strats} | "
            f"paper={'on (summary-only)' if has_paper_tg else 'off'} | "
            f"commands=on (/summary /risk /daily /paper /status /help)",
        )
        return table

    def _current_free_usdc(self) -> float | None:
        target_slots = (
            [slot for slot in self.slots if slot.mode == "live"]
            if self.mode == "live"
            else self.slots
        )
        for slot in target_slots:
            strat = slot.strategy
            free_val = strat._wallet_free_collateral()
            if free_val is None:
                free_val = strat._free_collateral()
            if free_val is not None:
                return free_val
        return None

    def _current_wallet_equity_usdc(self) -> float | None:
        for slot in self.slots:
            if slot.mode == "live" and not slot.demoted_from_live:
                eq = slot.strategy._total_wallet_equity_usdc()
                if eq is not None and eq > 0.0:
                    return eq
        return self._current_free_usdc()

    def _effective_dsn(self) -> str | None:
        if self.store is not None:
            return self.store.dsn
        return self.pg_dsn

    def rebalance_portfolio_risk(
        self,
        *,
        persist: bool = True,
        notify: bool = True,
        allow_upgrades: bool = False,
    ) -> PortfolioAllocationPlan | None:
        """Evaluate live performance, update dynamic % pools, min-bet floors & paper demotions."""
        if not self.portfolio_risk.enabled or self.mode != "live":
            return None

        governed_slots = [
            slot for slot in self.slots if slot.mode == "live" or slot.demoted_from_live
        ]
        if not governed_slots:
            self.apply_persisted_operator_controls()
            return None

        dsn = self._effective_dsn()
        prev_states = TradeStore.query_strategy_risk_states(dsn) if dsn is not None else {}

        # Normalize base weights if manifest omits allocated_budget_pct on any live slot
        raw_bases = [
            (
                float(slot.allocated_budget_pct)
                if slot.allocated_budget_pct is not None and slot.allocated_budget_pct > 0.0
                else 1.0 / len(governed_slots)
            )
            for slot in governed_slots
        ]
        base_sum = sum(raw_bases) or 1.0
        norm_bases = [b / base_sum if base_sum > 1.0 else b for b in raw_bases]

        metrics_list = []
        for slot, base_w in zip(governed_slots, norm_bases, strict=True):
            sid = str(slot.strategy_id)
            prev = prev_states.get(sid)
            min_floor_usdc = _slot_min_operable_floor_usdc(slot.params)
            if dsn is not None:
                m = TradeStore.build_strategy_performance_metrics(
                    dsn,
                    strategy_id=sid,
                    label=slot.label or sid,
                    base_weight_pct=base_w,
                    rolling_window=self.portfolio_risk.rolling_window_trades,
                    since_utc=prev.evaluation_epoch_utc if prev is not None else None,
                    demoted_at_utc=prev.demoted_at_utc if prev is not None else None,
                    dust_streak_min_cost_usdc=self.portfolio_risk.dust_streak_min_cost_usdc,
                )
                if min_floor_usdc > 0.0:
                    m = replace(m, min_operable_floor_usdc=min_floor_usdc)
            else:
                from poly_mm.risk_allocator import StrategyPerformanceMetrics

                m = StrategyPerformanceMetrics(
                    strategy_id=sid,
                    label=slot.label or sid,
                    base_weight_pct=base_w,
                    min_operable_floor_usdc=min_floor_usdc,
                )
            metrics_list.append(m)

        wallet_eq = self._current_wallet_equity_usdc()
        plan = evaluate_portfolio_risk(
            metrics_list,
            previous_states=prev_states,
            wallet_equity_usdc=wallet_eq,
            config=self.portfolio_risk,
            allow_upgrades=allow_upgrades,
        )
        self.last_risk_plan = plan

        bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
        for slot in governed_slots:
            sid = str(slot.strategy_id)
            dec = plan.decisions.get(sid)
            if dec is None:
                continue
            if not isinstance(slot.strategy, ShadowPaperBuyOnlyMMStrategy):
                slot.strategy.apply_risk_directive(
                    tier=dec.tier.value,
                    allocated_budget_pct=dec.allocated_budget_pct,
                    risk_scale=dec.risk_scale,
                    force_min_bet=dec.force_min_bet,
                    demoted_to_paper=dec.demoted_to_paper,
                    reason=dec.reason,
                )
            if persist and dsn is not None:
                TradeStore.upsert_strategy_risk_state(
                    dsn,
                    PersistedRiskState(
                        strategy_id=sid,
                        tier=dec.tier,
                        allocated_budget_pct=dec.allocated_budget_pct,
                        bet_size_mode=dec.bet_size_mode,
                        risk_scale=dec.risk_scale,
                        reason=dec.reason,
                        updated_at_utc=plan.evaluated_at_utc,
                        demoted_at_utc=dec.demoted_at_utc,
                        evaluation_epoch_utc=dec.evaluation_epoch_utc,
                        manual_override=dec.manual_override,
                        operator_quota_pct=dec.operator_quota_pct,
                    ),
                )
                if dec.changed:
                    TradeStore.record_risk_tier_event(
                        dsn,
                        strategy_id=sid,
                        prev_tier=dec.previous_tier.value if dec.previous_tier else None,
                        new_tier=dec.tier.value,
                        allocated_budget_pct=dec.allocated_budget_pct,
                        bet_size_mode=dec.bet_size_mode.value,
                        reason=dec.reason,
                        wallet_equity_usdc=wallet_eq,
                        net_pnl=dec.metrics.net_pnl,
                        trades=dec.metrics.trades,
                    )
            if (
                notify
                and dec.changed
                and self.portfolio_risk.notify_tier_changes
                and self.notifier.enabled
            ):
                self.notifier.send(
                    format_risk_tier_change_alert(
                        time_bj=bj_now,
                        decision=dec,
                        wallet_equity_usdc=wallet_eq,
                    )
                )
        self.apply_persisted_operator_controls()
        return plan

    def _on_strategy_circuit_breaker_demoted(self, strategy_id: str, reason: str) -> None:
        """Immediately rebalance remaining live strategies after a circuit-breaker demotion."""
        if getattr(self, "_rebalancing_from_cb", False):
            return
        self._rebalancing_from_cb = True
        try:
            import logging

            logging.getLogger(__name__).warning(
                "[SERVICE-RISK] %s hot-demoted via circuit breaker (%s); "
                "rebalancing live portfolio weights immediately.",
                strategy_id,
                reason,
            )
            self.rebalance_portfolio_risk(persist=not self.dry_run, notify=False)
        finally:
            self._rebalancing_from_cb = False

    def build_risk_card(self) -> str:
        """Render the ``/risk`` Telegram card showing live dynamic risk tiers & shares."""
        bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
        plan = self.last_risk_plan
        if plan is None and self.portfolio_risk.enabled:
            plan = self.rebalance_portfolio_risk(persist=False, notify=False)
        if plan is None:
            return format_risk_allocation_card(
                time_bj=bj_now,
                wallet_equity_usdc=self._current_wallet_equity_usdc(),
                decisions=[],
                total_allocated_pct=0.0,
                idle_cash_pct=1.0,
            )
        return format_risk_allocation_card(
            time_bj=bj_now,
            wallet_equity_usdc=plan.wallet_equity_usdc,
            decisions=list(plan.decisions.values()),
            total_allocated_pct=plan.total_allocated_pct,
            idle_cash_pct=plan.idle_cash_pct,
        )

    def _lifecycle_strategy_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for slot in self.slots:
            strat = slot.strategy
            is_demoted = slot.demoted_from_live or strat.is_demoted_to_paper
            is_hot_demoted = bool(strat.is_demoted_to_paper) and not isinstance(
                strat, ShadowPaperBuyOnlyMMStrategy
            )
            eff_mode = "PAPER" if (slot.mode == "paper" or is_demoted) else "LIVE"
            budget_pct = (
                strat.effective_allocated_budget_pct() if eff_mode == "LIVE" else None
            )
            budget = (
                strat.effective_allocated_budget_usdc() if eff_mode == "LIVE" else None
            )
            if is_hot_demoted:
                wins_val = int(strat._demoted_paper_wins)
                losses_val = int(strat._demoted_paper_losses)
                pnl_val = float(strat._demoted_paper_pnl)
            else:
                wins_val = int(strat._live_wins)
                losses_val = int(strat._live_losses)
                pnl_val = float(strat._live_cumulative_pnl)
            row: dict[str, Any] = {
                "id": str(strat.strategy_id),
                "label": strat._tg_strategy_label(),
                "strategy_type": strat.params.strategy_type,
                "symbol": strat.params.symbol,
                "interval_mins": strat.params.interval_mins,
                "mode": eff_mode,
                "wins": wins_val,
                "losses": losses_val,
                "pnl": pnl_val,
            }
            if is_demoted:
                row["risk_tier"] = RiskTier.DEMOTED_PAPER.value
            elif strat.risk_tier is not None:
                row["risk_tier"] = strat.risk_tier
            if isinstance(strat, ShadowPaperBuyOnlyMMStrategy):
                if strat._shadow_volume_usdc > 0.0:
                    row["volume_usdc"] = strat._shadow_volume_usdc
                prov_w = int(strat._provisional_wins)
                prov_l = int(strat._provisional_losses)
                prov_pnl = float(strat._provisional_pnl)
                prov_vol = float(strat._provisional_volume_usdc)
                if prov_w or prov_l or abs(prov_pnl) >= 0.005 or prov_vol > 0.0:
                    row["provisional_wins"] = prov_w
                    row["provisional_losses"] = prov_l
                    row["provisional_pnl"] = round(prov_pnl, 6)
                    if prov_vol > 0.0:
                        row["provisional_volume_usdc"] = round(prov_vol, 4)
            elif is_hot_demoted:
                if strat._demoted_paper_volume_usdc > 0.0:
                    row["volume_usdc"] = strat._demoted_paper_volume_usdc
                prov_w = int(strat._demoted_provisional_wins)
                prov_l = int(strat._demoted_provisional_losses)
                prov_pnl = float(strat._demoted_provisional_pnl)
                prov_vol = float(strat._demoted_provisional_volume_usdc)
                if prov_w or prov_l or abs(prov_pnl) >= 0.005 or prov_vol > 0.0:
                    row["provisional_wins"] = prov_w
                    row["provisional_losses"] = prov_l
                    row["provisional_pnl"] = round(prov_pnl, 6)
                    if prov_vol > 0.0:
                        row["provisional_volume_usdc"] = round(prov_vol, 4)
            if budget_pct is not None:
                row["budget_pct"] = budget_pct
            if budget is not None:
                row["budget_usdc"] = budget
            rows.append(row)
        if self.tg_include_paper_monitors and self.paper_monitors:
            for mon in self.paper_monitors:
                if mon.enabled:
                    rows.append(_read_paper_monitor_row(mon))
        for book in self.ledger_strategies:
            if book.enabled:
                rows.append(read_summary_row(self.pg_dsn, book))
        return rows

    def _h1_tp_lock_enabled(self) -> bool | None:
        search_slots = (
            [s for s in self.slots if s.mode == "live" and not s.demoted_from_live]
            if self.mode == "live"
            else list(self.slots)
        )
        if not search_slots:
            search_slots = list(self.slots)
        for slot in search_slots:
            if slot.params.interval_mins == 60:
                if slot.params.strategy_type == "btc_1h_har_mr":
                    return bool(slot.params.har_mr_1h.get("tp_lock_enabled", False))
                if slot.params.strategy_type == "pure_poly":
                    return bool(slot.params.pure_poly.get("tp_lock_enabled", False))
                if slot.params.strategy_type == "almach_btc5m":
                    return bool(slot.params.almach_btc5m.get("mode_a_tp_lock_enabled", False))
                return slot.params.tp_max_opp_price > 0.0
        return None

    def _snapshot_summary_totals(
        self,
        rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Capture current aggregate live/paper PnL and trade counters for Δ1h tracking."""
        items = self._lifecycle_strategy_rows() if rows is None else rows
        live_rows = [r for r in items if str(r.get("mode") or self.mode).upper() == "LIVE"]
        paper_rows = [r for r in items if str(r.get("mode") or self.mode).upper() != "LIVE"]
        primary_rows = live_rows if (live_rows and paper_rows) else list(items)
        prim_w = sum(int(r.get("wins") or 0) for r in primary_rows)
        prim_l = sum(int(r.get("losses") or 0) for r in primary_rows)
        prim_pnl = sum(float(r.get("pnl") or 0.0) for r in primary_rows)
        pap_w = sum(int(r.get("wins") or 0) for r in paper_rows)
        pap_l = sum(int(r.get("losses") or 0) for r in paper_rows)
        pap_pnl = sum(float(r.get("pnl") or 0.0) for r in paper_rows)
        primary_by_id: dict[str, tuple[float, int, int]] = {}
        for idx, r in enumerate(primary_rows):
            key = str(r.get("id") or r.get("label") or f"prim:{idx}")
            primary_by_id[key] = (
                float(r.get("pnl") or 0.0),
                int(r.get("wins") or 0),
                int(r.get("losses") or 0),
            )
        paper_by_id: dict[str, tuple[float, int, int]] = {}
        for idx, r in enumerate(paper_rows):
            key = str(r.get("id") or r.get("label") or f"paper:{idx}")
            paper_by_id[key] = (
                float(r.get("pnl") or 0.0),
                int(r.get("wins") or 0),
                int(r.get("losses") or 0),
            )
        return {
            "pnl": prim_pnl,
            "wins": prim_w,
            "losses": prim_l,
            "trades": prim_w + prim_l,
            "paper_pnl": pap_pnl,
            "paper_wins": pap_w,
            "paper_losses": pap_l,
            "paper_trades": pap_w + pap_l,
            "primary_by_id": primary_by_id,
            "paper_by_id": paper_by_id,
        }

    def _compute_hourly_delta(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        commit: bool = False,
    ) -> dict[str, Any]:
        """Compute PnL & trade deltas since the previous committed summary baseline.

        Per-strategy diffing prevents hot-demotion (LIVE -> PAPER) or promotion
        (PAPER -> LIVE) from injecting historical cumulative PnL into the hourly delta.
        """
        current = self._snapshot_summary_totals(rows)
        base = self._summary_delta_baseline
        if base is None:
            d_pnl = float(current["pnl"])
            d_w = max(0, int(current["wins"]))
            d_l = max(0, int(current["losses"]))
            p_dpnl = float(current["paper_pnl"])
            p_dw = max(0, int(current["paper_wins"]))
            p_dl = max(0, int(current["paper_losses"]))
        elif "primary_by_id" in base and "paper_by_id" in base:
            base_prim: Mapping[str, tuple[float, int, int]] = base["primary_by_id"]
            base_paper: Mapping[str, tuple[float, int, int]] = base["paper_by_id"]
            d_pnl, d_w, d_l = 0.0, 0, 0
            for key, (cur_pnl, cur_w, cur_l) in current["primary_by_id"].items():
                if key in base_prim:
                    b_pnl, b_w, b_l = base_prim[key]
                    d_pnl += cur_pnl - b_pnl
                    d_w += max(0, cur_w - b_w)
                    d_l += max(0, cur_l - b_l)
            p_dpnl, p_dw, p_dl = 0.0, 0, 0
            for key, (cur_pnl, cur_w, cur_l) in current["paper_by_id"].items():
                if key in base_paper:
                    b_pnl, b_w, b_l = base_paper[key]
                    p_dpnl += cur_pnl - b_pnl
                    p_dw += max(0, cur_w - b_w)
                    p_dl += max(0, cur_l - b_l)
        else:
            d_w = max(0, int(current["wins"]) - int(base["wins"]))
            d_l = max(0, int(current["losses"]) - int(base["losses"]))
            d_pnl = float(current["pnl"]) - float(base["pnl"])
            p_dw = max(0, int(current["paper_wins"]) - int(base["paper_wins"]))
            p_dl = max(0, int(current["paper_losses"]) - int(base["paper_losses"]))
            p_dpnl = float(current["paper_pnl"]) - float(base["paper_pnl"])
        window_label = "本小时" if self.tg_summary_mins == 60 else f"近{self.tg_summary_mins}m"
        delta: dict[str, Any] = {
            "pnl": d_pnl,
            "wins": d_w,
            "losses": d_l,
            "trades": d_w + d_l,
            "paper_pnl": p_dpnl,
            "paper_wins": p_dw,
            "paper_losses": p_dl,
            "paper_trades": p_dw + p_dl,
            "window_label": window_label,
        }
        if commit:
            self._summary_delta_baseline = current
        return delta

    def _next_summary_slot_label(
        self,
        *,
        now_utc: datetime | None = None,
        exclude_slot: str | None = None,
    ) -> str | None:
        if not self.tg_notify_summary or self.tg_summary_mins <= 0:
            return None
        cur = datetime.now(UTC) if now_utc is None else now_utc
        _, slot_label = seconds_until_next_summary_slot(
            cur,
            interval_mins=self.tg_summary_mins,
            align_clock=self.tg_summary_align_hourly,
            tz_offset_hours=self.tg_summary_timezone_offset_hours,
            grace_sec=self.tg_summary_clock_grace_sec,
        )
        if exclude_slot is not None and slot_label == exclude_slot:
            shift_sec = max(10.0, float(self.tg_summary_clock_grace_sec) + 10.0)
            shifted = cur + timedelta(seconds=shift_sec)
            _, slot_label = seconds_until_next_summary_slot(
                shifted,
                interval_mins=self.tg_summary_mins,
                align_clock=self.tg_summary_align_hourly,
                tz_offset_hours=self.tg_summary_timezone_offset_hours,
                grace_sec=self.tg_summary_clock_grace_sec,
            )
        return slot_label

    def build_summary_card(
        self,
        event: Literal["STARTED", "STOPPED", "SUMMARY"] = "SUMMARY",
        *,
        slot_label: str | None = None,
        commit_delta: bool = False,
    ) -> str:
        """Render the beautified hourly/periodic/lifecycle Telegram card from live runtime state."""
        tz = timezone(timedelta(hours=float(self.tg_summary_timezone_offset_hours)))
        now_utc = datetime.now(UTC)
        bj_now = now_utc.astimezone(tz).strftime("%m-%d %H:%M:%S")
        rows = self._lifecycle_strategy_rows()
        live_rows = [r for r in rows if str(r.get("mode") or self.mode).upper() == "LIVE"]
        primary_rows = live_rows if (self.mode == "live" and live_rows) else rows
        total_pnl = sum(float(r.get("pnl") or 0.0) for r in primary_rows)
        free_usdc = None if event == "STARTED" else self._current_free_usdc()
        hourly_delta = (
            self._compute_hourly_delta(rows, commit=commit_delta)
            if event == "SUMMARY"
            else None
        )
        cash_reserve_pct: float | None = None
        allocated_pct: float | None = None
        if self.last_risk_plan is not None:
            allocated_pct = self.last_risk_plan.total_allocated_pct
            cash_reserve_pct = self.last_risk_plan.idle_cash_pct
        elif self.portfolio_risk.enabled:
            cash_reserve_pct = self.portfolio_risk.cash_reserve_pct
            live_pct_sum = sum(
                float(r["budget_pct"])
                for r in rows
                if str(r.get("mode") or "").upper() == "LIVE"
                and r.get("budget_pct") is not None
            )
            if live_pct_sum > 0.0:
                allocated_pct = min(1.0, live_pct_sum)
        next_label = (
            self._next_summary_slot_label(now_utc=now_utc, exclude_slot=slot_label)
            if event == "SUMMARY"
            else None
        )
        return format_service_lifecycle_alert(
            mode=self.mode.upper(),
            event=event,
            time_bj=bj_now,
            service_name=self.service_name,
            strategies=rows,
            free_usdc=free_usdc,
            total_pnl=total_pnl if event != "STARTED" else None,
            slot_label=slot_label,
            hourly_delta=hourly_delta,
            cash_reserve_pct=cash_reserve_pct,
            allocated_pct=allocated_pct,
            next_summary_label=next_label,
        )

    def build_paper_card(self) -> str:
        """Render the ``/paper`` Telegram card for all shadow and external paper strategies."""
        bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
        rows = [
            row
            for row in self._lifecycle_strategy_rows()
            if str(row.get("mode") or "").upper() == "PAPER"
        ]
        return format_paper_monitors_card(time_bj=bj_now, paper_strategies=rows)

    def build_status_card(self) -> str:
        """Render the ``/status`` Telegram card for runtime health and configuration switches."""
        tz = timezone(timedelta(hours=float(self.tg_summary_timezone_offset_hours)))
        now_utc = datetime.now(UTC)
        bj_now = now_utc.astimezone(tz).strftime("%m-%d %H:%M:%S")
        live_cnt = sum(
            1
            for slot in self.slots
            if slot.mode == "live"
            and not (slot.demoted_from_live or slot.strategy.is_demoted_to_paper)
        )
        paper_cnt = sum(
            1
            for slot in self.slots
            if slot.mode == "paper" or slot.demoted_from_live or slot.strategy.is_demoted_to_paper
        ) + (len(self.paper_monitors) if self.tg_include_paper_monitors else 0)
        next_slot = self._next_summary_slot_label(now_utc=now_utc)
        reserve_pct: float | None = None
        if self.last_risk_plan is not None:
            reserve_pct = self.last_risk_plan.idle_cash_pct
        elif self.portfolio_risk.enabled:
            reserve_pct = self.portfolio_risk.cash_reserve_pct
        return format_service_status_card(
            time_bj=bj_now,
            service_name=self.service_name,
            uptime_sec=max(0.0, time.monotonic() - self.started_monotonic),
            free_usdc=self._current_free_usdc(),
            live_count=live_cnt,
            paper_count=paper_cnt,
            summary_mins=self.tg_summary_mins,
            h1_tp_lock_enabled=self._h1_tp_lock_enabled(),
            align_hourly=self.tg_summary_align_hourly,
            next_summary_slot=next_slot,
            cash_reserve_pct=reserve_pct,
        )

    def build_command_poller(self, *, poll_timeout_sec: int = 15) -> TelegramCommandPoller:
        """Create a :class:`TelegramCommandPoller` wired to this runtime's read-only cards."""
        return TelegramCommandPoller(
            self.notifier,
            {
                "summary": lambda: self.build_summary_card("SUMMARY"),
                "risk": self.build_risk_card,
                "daily": self.build_daily_card,
                "paper": self.build_paper_card,
                "status": self.build_status_card,
                "pause": lambda argument: self._run_operator_command("pause", argument),
                "resume": lambda argument: self._run_operator_command("resume", argument),
                "demote": lambda argument: self._run_operator_command("demote", argument),
                "promote": lambda argument: self._run_operator_command("promote", argument),
                "quota": lambda argument: self._run_operator_command("quota", argument),
                "help": format_tg_help_card,
            },
            poll_timeout_sec=poll_timeout_sec,
        )

    def build_daily_card(self) -> str:
        """Render the ``/daily`` Telegram card showing last 06:00 ops run & next schedule."""
        bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
        if self.last_maintenance_report is not None:
            return format_daily_maintenance_card(
                time_bj=bj_now,
                report=self.last_maintenance_report,
            )
        dm = self.daily_maintenance
        _, next_local = seconds_until_next_run(
            hour_local=dm.run_hour_local,
            minute_local=dm.run_minute_local,
            timezone_offset_hours=dm.timezone_offset_hours,
        )
        dsn = self._effective_dsn()
        runs = TradeStore.query_recent_maintenance_runs(dsn, limit=1) if dsn is not None else []
        lines = [
            f"🕐 {bj_now}",
            f"⏰ 下次自动执行：{next_local.strftime('%m-%d %H:%M')} (每日例行)",
            "📋 例行任务：全量兑换未领盈利 → 净值重算配额 → "
            "冷热库归档(零删除) → PG 备份(pg_dump) → 环境巡检",
        ]
        if runs:
            r = runs[0]
            lines.append("")
            lines.append(
                f"🗂️ 上次记录：{r['ts_bj']} ({'成功' if r['ok'] else '异常'}) | "
                f"兑换 {r['redeemed_count']}笔(${r['redeemed_usdc']:.2f}) | "
                f"评级 {r['env_grade'] or 'n/a'}({r['env_score'] or '-'})"
            )
        else:
            lines.append(
                "• 尚未执行过每日例行运维（默认 06:00 自动执行，"
                "或运行 poly-mm ops daily-maintenance）"
            )
        return "\n".join(["🌅 每日例行运维状态", "", *lines])

    async def run_daily_maintenance_now(
        self,
        *,
        trigger: str = "scheduled_06:00",
        dry_run: bool = False,
    ) -> DailyMaintenanceReport:
        """Run full 24h unclaimed redeem sweep, post-sweep quota rebalance & ops routine."""

        async def _refresh_wallet() -> None:
            for slot in self.slots:
                if slot.mode == "live" and not slot.demoted_from_live:
                    slot.strategy._request_live_account_refresh(force=True)
            await asyncio.sleep(3.0)

        report = await run_daily_maintenance(
            config=self.daily_maintenance,
            dsn=self._effective_dsn(),
            manifest_path=self.manifest_path,
            wallet_address=resolve_wallet_address(self.credentials),
            relayer_backend=self.worker.backend if self.worker is not None else None,
            proxy_url=self.credentials.polymarket_proxy_url,
            trigger=trigger,
            dry_run=dry_run,
            get_wallet_equity_fn=self._current_wallet_equity_usdc,
            refresh_wallet_fn=_refresh_wallet,
            rebalance_fn=(
                (
                    lambda: self.rebalance_portfolio_risk(
                        persist=not dry_run,
                        notify=not dry_run,
                        allow_upgrades=True,
                    )
                )
                if self.portfolio_risk.enabled
                else None
            ),
        )
        self.last_maintenance_report = report
        if (
            not dry_run
            and self.daily_maintenance.notify_telegram
            and self.notifier.enabled
        ):
            bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
            self.notifier.send(
                format_daily_maintenance_card(time_bj=bj_now, report=report)
            )
        return report

    async def _daily_maintenance_loop(self) -> None:
        """Run full daily treasury sweep, quota rebalance & ops routine at configured 06:00."""
        dm = self.daily_maintenance
        while True:
            wait_sec, next_local = seconds_until_next_run(
                hour_local=dm.run_hour_local,
                minute_local=dm.run_minute_local,
                timezone_offset_hours=dm.timezone_offset_hours,
            )
            print(
                f"[OPS] Next daily maintenance scheduled at {next_local.isoformat()} "
                f"(in {wait_sec / 3600.0:.2f}h)",
                file=sys.stderr,
                flush=True,
            )
            await asyncio.sleep(wait_sec)
            try:
                trig = f"scheduled_{dm.run_hour_local:02d}:{dm.run_minute_local:02d}"
                rep = await self.run_daily_maintenance_now(trigger=trig, dry_run=self.dry_run)
                print(
                    f"[OPS] Daily maintenance finished ok={rep.ok} dur={rep.duration_sec:.1f}s "
                    f"redeemed={rep.redeem_sweep.redeemed_count if rep.redeem_sweep else 0}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[OPS] Daily maintenance loop error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            # Avoid double-triggering within the same wall-clock minute
            await asyncio.sleep(65.0)

    def _emit_lifecycle_alert(
        self,
        event: Literal["STARTED", "STOPPED", "SUMMARY"],
        *,
        slot_label: str | None = None,
        commit_delta: bool = False,
    ) -> bool:
        if not self.notifier.enabled:
            return False
        if event in ("STARTED", "STOPPED") and not self.tg_notify_lifecycle:
            return False
        if event == "SUMMARY" and not self.tg_notify_summary:
            return False
        msg = self.build_summary_card(
            event,
            slot_label=slot_label,
            commit_delta=commit_delta,
        )
        if event == "STOPPED":
            return self.notifier.send_sync(msg)
        return self.notifier.send(msg)

    async def reconcile_provisional_settlements_once(
        self,
        *,
        min_age_sec: float = 90.0,
        limit: int = 20,
        fetch_winner_fn: Callable[[str], Literal["Up", "Down"] | None] | None = None,
    ) -> int:
        """Promote provisional ``twap_close`` rows to official Polymarket CLOB resolutions."""
        dsn = self._effective_dsn()
        if dsn is None:
            return 0
        cids = await asyncio.to_thread(
            TradeStore.query_provisional_condition_ids,
            dsn,
            min_age_sec=min_age_sec,
            limit=limit,
        )
        if not cids:
            return 0
        proxy_url = getattr(self.credentials, "polymarket_proxy_url", None)

        def _resolve_all() -> dict[str, Literal["Up", "Down"]]:
            found: dict[str, Literal["Up", "Down"]] = {}
            for idx, cid in enumerate(cids):
                win = (
                    fetch_winner_fn(cid)
                    if fetch_winner_fn is not None
                    else fetch_clob_market_winner(cid, proxy_url=proxy_url)
                )
                if win in ("Up", "Down"):
                    found[cid] = win
                if fetch_winner_fn is None and idx + 1 < len(cids):
                    time.sleep(0.08)
            return found

        resolved = await asyncio.to_thread(_resolve_all)
        if not resolved:
            return 0

        promoted = 0
        for cid, winner in resolved.items():
            # Apply on main asyncio thread so in-memory PyO3 strategy counters promote immediately.
            for slot in self.slots:
                slot.strategy._reconcile_onchain_winner(
                    cid,
                    winner,
                    source="onchain_clob_resolved",
                )
            # Also reconcile any remaining inactive/historical strategy rows in PG.
            leftover = await asyncio.to_thread(
                TradeStore.query_provisional_rows_for_condition,
                dsn,
                cid,
            )
            for mode, sid in leftover:
                res = await asyncio.to_thread(
                    TradeStore.reconcile_live_window_settlement,
                    dsn,
                    strategy_id=sid,
                    condition_id=cid,
                    winner=winner,
                    resolution_source="onchain_clob_resolved",
                    mode=mode,
                )
                if res:
                    promoted += 1
            promoted += 1
        return promoted

    async def _reconcile_provisional_loop(self) -> None:
        """Periodically reconcile provisional TWAP grades against Polymarket CLOB every 3m."""
        await asyncio.sleep(20.0)
        while True:
            try:
                await self.reconcile_provisional_settlements_once(min_age_sec=90.0, limit=20)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[OPS] provisional reconcile error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            await asyncio.sleep(180.0)

    async def _summary_loop(self) -> None:
        """Clock-aligned (on-the-hour) TG summary emitter on the main asyncio loop."""
        tz = timezone(timedelta(hours=float(self.tg_summary_timezone_offset_hours)))
        while True:
            now_utc = datetime.now(UTC)
            wait_sec, slot_label = seconds_until_next_summary_slot(
                now_utc,
                interval_mins=self.tg_summary_mins,
                align_clock=self.tg_summary_align_hourly,
                tz_offset_hours=self.tg_summary_timezone_offset_hours,
                grace_sec=self.tg_summary_clock_grace_sec,
            )
            target_local = (now_utc + timedelta(seconds=wait_sec)).astimezone(tz)
            slot_key = f"{target_local.strftime('%Y-%m-%d')} {slot_label}"
            if self.tg_summary_align_hourly and slot_key == self._last_sent_summary_slot_key:
                await asyncio.sleep(max(5.0, float(self.tg_summary_clock_grace_sec) + 1.0))
                continue
            print(
                f"[TG] Next summary scheduled for {slot_label} "
                f"(in {wait_sec / 60.0:.1f}m, align_hourly={self.tg_summary_align_hourly})",
                file=sys.stderr,
                flush=True,
            )
            await asyncio.sleep(wait_sec)
            if self.tg_summary_align_hourly and slot_key == self._last_sent_summary_slot_key:
                continue
            try:
                with contextlib.suppress(Exception):
                    await self.reconcile_provisional_settlements_once(
                        min_age_sec=60.0,
                        limit=25,
                    )
                emitted_slot = slot_label if self.tg_summary_align_hourly else None
                sent = self._emit_lifecycle_alert(
                    "SUMMARY",
                    slot_label=emitted_slot,
                    commit_delta=True,
                )
                if sent or not self.notifier.enabled:
                    self._last_sent_summary_slot_key = slot_key
            except Exception as exc:
                print(
                    f"[TG] summary loop error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    async def _command_loop(self) -> None:
        """Interactive TG command loop (HTTP poll in worker thread; handlers on main loop)."""
        poller = self.build_command_poller(poll_timeout_sec=15)
        if not poller.enabled:
            return
        await asyncio.to_thread(poller.register_menu)
        await asyncio.to_thread(poller.drain_backlog)
        while True:
            try:
                updates = await asyncio.to_thread(poller.fetch_updates)
                if updates:
                    # Execute strategy-reading handlers strictly on the main asyncio thread
                    # because PyO3 NautilusTrader Strategy/Cache handles are !Send.
                    poller.handle_updates(updates)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[TG] command poll error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                await asyncio.sleep(3.0)

    def drain_sentinel_path(self) -> Path | None:
        if self.manifest_path is not None:
            return Path(self.manifest_path).parent / "drain.flag"
        if self._effective_dsn() is not None:
            return Path.cwd() / "drain.flag"
        return None

    def checkpoint_all_live_strategies(self) -> int:
        """Flush open-position checkpoints across all live strategies immediately."""
        saved = 0
        for slot in self.slots:
            if slot.mode == "live" and not slot.demoted_from_live:
                saved += slot.strategy.checkpoint_open_positions()
        return saved

    def apply_persisted_operator_controls(self) -> None:
        """Apply PG pause/resume flags onto in-memory strategies."""
        dsn = self._effective_dsn()
        if dsn is None:
            return
        sentinel = self.drain_sentinel_path()
        apply_persisted_pause_state(
            self.slots,
            TradeStore.query_strategy_risk_states(dsn),
            global_drain=bool(sentinel is not None and sentinel.exists()),
            paused_memory=self._operator_paused,
        )

    def _run_operator_command(self, action: str, argument: str) -> str:
        """Persist one Telegram control and apply it in this process immediately."""
        sentinel = self.drain_sentinel_path()
        return run_strategy_control(
            action=action,
            argument=argument,
            slots=self.slots,
            dsn=self._effective_dsn(),
            global_drain=bool(sentinel is not None and sentinel.exists()),
            paused_memory=self._operator_paused,
            small_loss_min_pct=float(self.portfolio_risk.small_loss_min_pct),
            wallet_equity_usdc=self._current_wallet_equity_usdc(),
            max_strategy_pct=float(self.portfolio_risk.max_strategy_pct),
            cash_reserve_pct=float(self.portfolio_risk.cash_reserve_pct),
        )

    def _sync_drain_flag(self) -> bool:
        sentinel = self.drain_sentinel_path()
        global_drain = bool(sentinel is not None and sentinel.exists())
        for slot in self.slots:
            paused = bool(self._operator_paused.get(str(slot.strategy_id), False))
            strategy = slot.strategy
            live_open = slot.mode == "live" and not slot.demoted_from_live
            if live_open:
                strategy.set_draining(global_drain or paused)
                if hasattr(strategy, "_drain_reason"):
                    reason = str(getattr(strategy, "_drain_reason", "") or "")
                    if paused and not global_drain:
                        strategy._drain_reason = "operator_pause"
                    elif global_drain and reason == "operator_pause":
                        strategy._drain_reason = "upgrade_drain"
                    elif not global_drain and not paused and reason == "operator_pause":
                        strategy._drain_reason = ""
                continue
            if paused:
                enter = getattr(strategy, "enter_drain_mode", None)
                if enter is not None:
                    enter(reason="operator_pause")
                else:
                    strategy.set_draining(True)
        return global_drain

    async def _drain_watch_loop(self) -> None:
        """Poll drain sentinel file every 2s so upgrades can enter zero-new-entry drain live."""
        while True:
            await asyncio.sleep(2.0)
            try:
                self._sync_drain_flag()
            except Exception as exc:
                print(f"[OPS] drain watch error: {exc}", file=sys.stderr, flush=True)

    async def _telemetry_prune_loop(self) -> None:
        """Periodically prune old market_tape/order_events rows (every 12h)."""
        while True:
            await asyncio.sleep(12 * 3600.0)
            dsn = self._effective_dsn()
            if dsn is None:
                continue
            try:
                res = await asyncio.to_thread(
                    TradeStore.prune_old_telemetry,
                    dsn,
                    market_tape_days=7,
                    order_events_days=14,
                    wal_truncate=True,
                )
                if res["tape_deleted"] > 0 or res["order_events_deleted"] > 0:
                    print(
                        f"[OPS] pruned telemetry: tape={res['tape_deleted']} "
                        f"oe={res['order_events_deleted']} "
                        f"({res['size_before_mb']}MB -> {res['size_after_mb']}MB)",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as exc:
                print(f"[OPS] telemetry prune error: {exc}", file=sys.stderr, flush=True)

    async def _risk_rebalance_loop(self) -> None:
        """Periodic permanent portfolio risk-tiering & dynamic pool rebalance loop."""
        interval_sec = max(5.0, float(self.portfolio_risk.rebalance_interval_sec))
        while True:
            await asyncio.sleep(interval_sec)
            try:
                self.rebalance_portfolio_risk(persist=not self.dry_run, notify=True)
            except Exception as exc:
                print(
                    f"[RISK] portfolio rebalance error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    async def run_async(self, *, logger: Any | None = None) -> None:
        """Warm up optional Binance feeds, start worker, and run the LiveNode."""
        if self.node is None:
            msg = "MultiStrategyRuntime.node has already been closed"
            raise RuntimeError(msg)
        self.started_monotonic = time.monotonic()
        # Persist boot time so the web console can scope "current session" stats
        # to the same window the Telegram summary card covers (in-memory counters
        # since boot). Best-effort: a failed marker write never blocks startup.
        if not self.dry_run:
            with contextlib.suppress(Exception):
                record_service_boot(self._effective_dsn(), self.service_name)
        if self.use_binance_feed:
            await self.warmup.warmup_async(
                proxy_url=self.credentials.binance_proxy_url,
                logger=logger,
            )
        if self.intel_hub is not None and self.intel_hub.config.enabled and not self.dry_run:
            await self.intel_hub.warmup_async(logger_out=logger)
        if self.worker is not None:
            await self.worker.start()
        if self.portfolio_risk.enabled and self.mode == "live":
            self.rebalance_portfolio_risk(persist=not self.dry_run, notify=False)
        self._emit_lifecycle_alert("STARTED")
        summary_task: asyncio.Task[None] | None = None
        command_task: asyncio.Task[None] | None = None
        risk_task: asyncio.Task[None] | None = None
        drain_task: asyncio.Task[None] | None = None
        daily_task: asyncio.Task[None] | None = None
        intel_task: asyncio.Task[None] | None = None
        reconcile_task: asyncio.Task[None] | None = None
        if not self.dry_run and self._effective_dsn() is not None:
            reconcile_task = asyncio.create_task(
                self._reconcile_provisional_loop(),
                name="poly-mm-provisional-reconcile",
            )
        if self.intel_hub is not None and self.intel_hub.config.enabled and not self.dry_run:
            intel_task = asyncio.create_task(
                self.intel_hub.run_loop(),
                name="poly-mm-market-intel",
            )
        if self.notifier.enabled and self.tg_notify_summary and self.tg_summary_mins > 0:
            summary_task = asyncio.create_task(
                self._summary_loop(),
                name="poly-mm-tg-summary",
            )
        if self.notifier.enabled:
            command_task = asyncio.create_task(
                self._command_loop(),
                name="poly-mm-tg-commands",
            )
        if self.portfolio_risk.enabled and self.mode == "live":
            risk_task = asyncio.create_task(
                self._risk_rebalance_loop(),
                name="poly-mm-risk-rebalance",
            )
        if self.mode == "live":
            self._sync_drain_flag()
            drain_task = asyncio.create_task(
                self._drain_watch_loop(),
                name="poly-mm-drain-watch",
            )
            if not self.dry_run and self.daily_maintenance.enabled:
                daily_task = asyncio.create_task(
                    self._daily_maintenance_loop(),
                    name="poly-mm-daily-maintenance",
                )
        try:
            await self.node.run_async()
        finally:
            if self.mode == "live":
                self.checkpoint_all_live_strategies()
            for bg_task in (
                reconcile_task,
                intel_task,
                daily_task,
                drain_task,
                risk_task,
                command_task,
                summary_task,
            ):
                if bg_task is not None:
                    bg_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await bg_task
            self._emit_lifecycle_alert("STOPPED")
            self.notifier.stop(wait_sec=2.0)
            if self.worker is not None:
                await self.worker.stop(flush=True)

    def run_paper(self, *, logger: Any | None = None) -> None:
        """Warm up optional Binance feeds synchronously and run the paper Sandbox node."""
        if self.node is None:
            msg = "MultiStrategyRuntime.node has already been closed"
            raise RuntimeError(msg)
        if self.use_binance_feed:
            self.warmup.warmup_sync(
                proxy_url=self.credentials.binance_proxy_url,
                logger=logger,
            )
        self.node.run()

    def close(self) -> None:
        """Release PyO3 LiveNode handle cleanly (single-LiveNode-per-process hygiene)."""
        self.node = None
        if self.mode == "paper" and self.store is not None:
            self.store.close(wait_sec=2.0)
            self.store = None
        gc.collect()


def _resolve_unique_strategy_ids(
    slots: Sequence[StrategySlotSpec],
    params_list: Sequence[StrategyParams],
    *,
    mode: Literal["live", "paper"],
) -> list[StrategyId]:
    """Resolve and validate unique StrategyIds, auto-disambiguating implicit duplicates."""
    used: set[str] = set()
    resolved: list[StrategyId] = []
    for slot, p in zip(slots, params_list, strict=True):
        sym = p.symbol.strip().upper().removesuffix("USDT")
        if slot.id is not None and slot.id.strip():
            candidate = slot.id.strip()
            if candidate in used:
                msg = f"Duplicate explicit StrategyId {candidate!r} in ServiceManifest"
                raise ValueError(msg)
            used.add(candidate)
            resolved.append(StrategyId(candidate))
            continue

        eff_slot_mode = slot.mode or mode
        if eff_slot_mode == "paper":
            base = f"POLY-PAPER-{sym}{p.interval_mins}M"
        else:
            prefix = "POLY-SNIPER" if p.strategy_type == "mtf_sniper" else "POLY-MM"
            base = f"{prefix}-{sym}{p.interval_mins}M"

        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}-{suffix}"
            suffix += 1
        used.add(candidate)
        resolved.append(StrategyId(candidate))
    return resolved


def build_multi_strategy_runtime(
    manifest: ServiceManifest,
    *,
    credentials: LiveCredentials | None = None,
    dry_run: bool = False,
    use_binance_feed: bool | None = None,
    backend: str | None = None,
    pg_dsn: str | None = None,
    log_level: str | None = None,
    tg_enabled: bool = True,
    tg_summary_mins: int | None = None,
    tg_notify_fills: bool | None = None,
    tg_notify_settlements: bool | None = None,
    tg_notify_circuit_breakers: bool | None = None,
    tg_notify_lifecycle: bool | None = None,
    tg_notify_summary: bool | None = None,
    tg_include_paper_monitors: bool | None = None,
    proxy: str | None = None,
    env_file: str | Path | None = None,
    periods: int = 3,
    data_dir: str | Path = "data/paper",
    base_latency_ms: int | None = None,
    cancel_latency_ms: int | None = None,
    heartbeat_sec: int = 60,
    initial_bankroll_usdc: float | None = None,
) -> MultiStrategyRuntime:
    """Build an encapsulated :class:`MultiStrategyRuntime` from a :class:`ServiceManifest`."""
    enabled_slots = manifest.enabled_strategies
    if not enabled_slots:
        msg = "ServiceManifest must have at least one enabled strategy"
        raise ValueError(msg)

    eff_base_latency_ms = (
        manifest.base_latency_ms if base_latency_ms is None else max(0, int(base_latency_ms))
    )
    eff_cancel_latency_ms = (
        manifest.cancel_latency_ms
        if cancel_latency_ms is None
        else max(0, int(cancel_latency_ms))
    )

    config_paths = [Path(slot.config) for slot in enabled_slots]
    params_list = [load_params(p) for p in config_paths]
    strategy_ids = _resolve_unique_strategy_ids(
        enabled_slots, params_list, mode=manifest.mode
    )

    slot_modes: list[Literal["live", "paper"]] = [
        slot.mode or manifest.mode for slot in enabled_slots
    ]
    slot_binance_flags: list[bool] = [
        (
            False
            if (
                p.strategy_type == "pure_poly"
                or (
                    manifest.mode == "live"
                    and smode == "paper"
                    and p.execution_family
                    not in (
                        "btc_5m_preopen_mr",
                        "twap_endgame",
                        "almach_btc5m",
                        "favorite_mm",
                        "btc_1h_har_mr",
                        "convex_reversal",
                        "regime_mm",
                        "apex_alpha",
                        "multi_horizon_15m",
                    )
                )
            )
            else (
                bool(use_binance_feed)
                if use_binance_feed is not None
                else (
                    bool(slot.use_binance_feed)
                    if slot.use_binance_feed is not None
                    else bool(manifest.use_binance_feed)
                )
            )
        )
        for slot, p, smode in zip(enabled_slots, params_list, slot_modes, strict=True)
    ]
    eff_use_binance_feed = any(slot_binance_flags)
    params_list = _dedupe_market_tape_recorders(params_list, slot_binance_flags)

    primary_params = params_list[0]
    primary_sym = primary_params.symbol.strip().upper().removesuffix("USDT")
    creds = credentials if credentials is not None else LiveCredentials.from_env(env_file=env_file)
    if proxy:
        creds = replace(
            creds,
            binance_proxy_url=proxy if eff_use_binance_feed else None,
            polymarket_proxy_url=proxy,
        )
    elif not eff_use_binance_feed and creds.binance_proxy_url is not None:
        creds = replace(creds, binance_proxy_url=None)
    missing = creds.missing_live_fields()
    if manifest.mode == "live" and not dry_run and missing:
        msg = f"Missing required live credentials in environment: {', '.join(missing)}"
        raise ValueError(msg)

    eff_tg_summary_mins = (
        tg_summary_mins if tg_summary_mins is not None else manifest.tg_summary_mins
    )
    eff_tg_lifecycle = (
        tg_notify_lifecycle if tg_notify_lifecycle is not None else manifest.tg_notify_lifecycle
    )
    eff_tg_summary = (
        tg_notify_summary if tg_notify_summary is not None else manifest.tg_notify_summary
    )
    eff_tg_include_paper = (
        tg_include_paper_monitors
        if tg_include_paper_monitors is not None
        else manifest.tg_include_paper_monitors
    )
    eff_log_level = log_level if log_level is not None else manifest.log_level
    eff_dsn = pg_dsn if pg_dsn is not None else manifest.pg_dsn

    notifier = TelegramNotifier.from_env(
        proxy_url=creds.polymarket_proxy_url,
        enabled=(tg_enabled and not dry_run),
    )
    store = None if (dry_run or manifest.mode == "paper") else TradeStore(eff_dsn)

    # Load persisted risk states so previously DEMOTED_PAPER live slots boot directly
    # into isolated ShadowPaper mode on restart (zero chance of accidental live orders).
    persisted_risk_states: dict[str, PersistedRiskState] = (
        TradeStore.query_strategy_risk_states(eff_dsn)
        if (
            manifest.mode == "live"
            and manifest.portfolio_risk.enabled
            and eff_dsn is not None
        )
        else {}
    )
    eliminated_slot_flags = [
        (
            manifest.mode == "live"
            and smode == "live"
            and sid.value in persisted_risk_states
            and persisted_risk_states[sid.value].tier == RiskTier.ELIMINATED
        )
        for sid, smode in zip(strategy_ids, slot_modes, strict=True)
    ]
    if any(eliminated_slot_flags):
        keep = [i for i, elim in enumerate(eliminated_slot_flags) if not elim]
        if keep:
            enabled_slots = [enabled_slots[i] for i in keep]
            config_paths = [config_paths[i] for i in keep]
            params_list = [params_list[i] for i in keep]
            strategy_ids = [strategy_ids[i] for i in keep]
            slot_modes = [slot_modes[i] for i in keep]
            slot_binance_flags = [slot_binance_flags[i] for i in keep]
            eff_use_binance_feed = any(slot_binance_flags)
    demoted_slot_flags = [
        (
            manifest.mode == "live"
            and smode == "live"
            and sid.value in persisted_risk_states
            and persisted_risk_states[sid.value].tier == RiskTier.DEMOTED_PAPER
        )
        for sid, smode in zip(strategy_ids, slot_modes, strict=True)
    ]

    multi_strategy = len(enabled_slots) > 1
    worker: BatchMergeRedeemWorker | None = None
    router: MergeRedeemRouter | None = None
    backend_label = "SandboxExecutionClient"

    if manifest.mode == "live":
        eff_backend = backend if backend is not None else manifest.backend
        relayer_backend, backend_label = select_relayer_backend(
            eff_backend, creds, dry_run=dry_run
        )
        live_worker_params = [
            p
            for p, sm, dem in zip(params_list, slot_modes, demoted_slot_flags, strict=True)
            if sm == "live" and not dem
        ] or params_list
        worker = BatchMergeRedeemWorker(
            backend=relayer_backend,
            min_merge_shares=min(p.min_merge_shares for p in live_worker_params),
            merge_poll_sec=min(p.merge_poll_sec for p in live_worker_params),
            redeem_poll_sec=min(p.redeem_poll_sec for p in live_worker_params),
            min_redeem_usdc=min(p.min_redeem_usdc for p in live_worker_params),
            merge_settle_debounce_sec=min(
                p.merge_settle_debounce_sec for p in live_worker_params
            ),
            redeem_grace_sec=min(p.redeem_grace_sec for p in live_worker_params),
        )

    strategies: list[BuyOnlyFavoriteMMStrategy] = []
    resolved_slots: list[ResolvedStrategySlot] = []
    extra_spot_syms: list[str] = []
    warmup = SharedWarmupCoordinator()
    intel_hub: MarketIntelHub | None = (
        MarketIntelHub(
            manifest.market_intel,
            binance_proxy_url=creds.binance_proxy_url,
            store=store,
        )
        if manifest.market_intel.enabled
        else None
    )

    live_strategy_indices = [
        i
        for i, (sm, dem) in enumerate(zip(slot_modes, demoted_slot_flags, strict=True))
        if sm == "live" and not dem
    ]
    multi_live = len(live_strategy_indices) > 1
    if worker is not None and multi_live:
        router = MergeRedeemRouter(worker, strategies)

    def _make_sibling_locked(owner_idx: int) -> Callable[[], float]:
        def _fn() -> float:
            return sum(
                s.locked_collateral_usdc()
                for j, s in enumerate(strategies)
                if j != owner_idx and slot_modes[j] == "live" and not demoted_slot_flags[j]
            )

        return _fn

    def _make_sibling_pnl(owner_idx: int) -> Callable[[], float]:
        def _fn() -> float:
            return sum(
                s._live_cumulative_pnl
                for j, s in enumerate(strategies)
                if j != owner_idx and slot_modes[j] == "live" and not demoted_slot_flags[j]
            )

        return _fn

    for idx, (slot, cfg_path, p, sid, slot_use_binance, slot_mode) in enumerate(
        zip(
            enabled_slots,
            config_paths,
            params_list,
            strategy_ids,
            slot_binance_flags,
            slot_modes,
            strict=True,
        )
    ):
        sym = p.symbol.strip().upper().removesuffix("USDT")
        spot_id: InstrumentId | None = None
        cross_id: InstrumentId | None = None
        ma_eng: MultiTimeframeMAEngine | None = None
        chop_mon: ChopRegimeMonitor | None = None
        har_tracker: Any | None = None
        if slot_use_binance:
            if sym != primary_sym and sym not in extra_spot_syms:
                extra_spot_syms.append(sym)
            spot_id = spot_instrument_id(sym)
            cross_id = (
                spot_instrument_id(p.cross_asset_symbol)
                if p.cross_asset_enabled
                else None
            )
            if cross_id == spot_id:
                cross_id = None
            if cross_id is not None:
                cross_sym = p.cross_asset_symbol.strip().upper().removesuffix("USDT")
                if cross_sym != primary_sym and cross_sym not in extra_spot_syms:
                    extra_spot_syms.append(cross_sym)

            ma_eng = MultiTimeframeMAEngine.from_params(p) if p.needs_ma_engine else None
            chop_mon = (
                ChopRegimeMonitor(
                    lookback_bars=p.chop_lookback_bars,
                    min_bars=p.chop_min_bars,
                )
                if p.chop_regime_enabled
                else None
            )
            alm_use_har = p.strategy_type == "almach_btc5m" and (
                p.interval_mins >= 60 or bool((p.almach_btc5m or {}).get("use_har_vol", False))
            )
            if (
                p.execution_family
                in (
                    "btc_1h_har_mr",
                    "btc_5m_preopen_mr",
                    "convex_reversal",
                    "regime_mm",
                    "apex_alpha",
                    "multi_horizon_15m",
                )
                or alm_use_har
            ):
                from poly_mm.har_mr_1h import HarMr1hTracker

                har_tracker = HarMr1hTracker()
                if intel_hub is not None:
                    intel_hub.register_har_tracker(har_tracker, symbol=sym)
                    po_cfg = p.preopen_mr_5m or {}
                    if (
                        p.strategy_type == "btc_5m_preopen_mr"
                        and str(po_cfg.get("signal_version", "v1_mr4")).startswith("v2")
                    ):
                        for peer_sym in po_cfg.get("peer_symbols", ("BTC", "ETH", "SOL")):
                            intel_hub.ensure_symbol(str(peer_sym))
            warmup.register(
                p,
                ma_engine=ma_eng,
                chop_monitor=chop_mon,
                har_mr_tracker=har_tracker,
            )

        eff_label = (
            (slot.label or "").strip()
            or (p.strategy_label or "").strip()
            or ("Convex-15m-Ask495" if p.strategy_type == "convex_ask495" else None)
            or (
                "Sniper"
                if p.strategy_type == "mtf_sniper"
                else (
                    (
                        f"HAR-MR-{p.interval_mins // 60}h"
                        if p.interval_mins >= 60 and p.interval_mins % 60 == 0
                        else f"HAR-MR-{p.interval_mins}m"
                    )
                    if p.strategy_type == "btc_1h_har_mr"
                    else (
                        (
                            f"TWAP-Endgame-{p.interval_mins // 60}h"
                            if p.interval_mins >= 60 and p.interval_mins % 60 == 0
                            else f"TWAP-Endgame-{p.interval_mins}m"
                        )
                        if p.strategy_type == "twap_endgame"
                        else (
                            (
                                f"Almach-{p.interval_mins // 1440}d"
                                if p.interval_mins >= 1440 and p.interval_mins % 1440 == 0
                                else (
                                    f"Almach-{p.interval_mins // 60}h"
                                    if p.interval_mins >= 60 and p.interval_mins % 60 == 0
                                    else f"Almach-{p.interval_mins}m"
                                )
                            )
                            if p.strategy_type == "almach_btc5m"
                            else (
                                f"ConvexRev-{p.interval_mins}m"
                                if p.strategy_type == "convex_reversal"
                                else (
                                    f"Regime-MM-{p.interval_mins}m"
                                    if p.strategy_type == "regime_mm"
                                    else (
                                        (
                                            f"ApexAlpha-{p.interval_mins // 60}h"
                                            if p.interval_mins >= 60 and p.interval_mins % 60 == 0
                                            else f"ApexAlpha-{p.interval_mins}m"
                                        )
                                        if p.strategy_type == "apex_alpha"
                                        else (
                                            f"MultiHorizon-{p.interval_mins}m"
                                            if p.strategy_type == "multi_horizon_15m"
                                            else None
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        is_demoted_startup = demoted_slot_flags[idx]
        # A slot-specific simulator must also be used when start --paper forces
        # the whole service into a sandbox with a single shared execution latency.
        is_shadow_paper = (
            manifest.mode == "live" and (slot_mode == "paper" or is_demoted_startup)
        ) or (slot_mode == "paper" and slot.shadow_taker is not None)
        if is_shadow_paper and manifest.mode == "paper" and not dry_run and store is None:
            store = TradeStore(eff_dsn)
        eff_budget_pct = (
            None
            if is_shadow_paper
            else (
                slot.allocated_budget_pct
                if slot.allocated_budget_pct is not None
                else p.allocated_budget_pct
            )
        )
        eff_budget = (
            None
            if (is_shadow_paper or eff_budget_pct is not None)
            else (
                slot.allocated_budget_usdc
                if slot.allocated_budget_usdc is not None
                else p.allocated_budget_usdc
            )
        )
        eff_slot_fills = (
            False
            if is_shadow_paper
            else (
                tg_notify_fills
                if tg_notify_fills is not None
                else (
                    slot.tg_notify_fills
                    if slot.tg_notify_fills is not None
                    else manifest.tg_notify_fills
                )
            )
        )
        eff_slot_settlements = (
            False
            if is_shadow_paper
            else (
                tg_notify_settlements
                if tg_notify_settlements is not None
                else (
                    slot.tg_notify_settlements
                    if slot.tg_notify_settlements is not None
                    else manifest.tg_notify_settlements
                )
            )
        )
        eff_slot_cb = (
            False
            if is_shadow_paper
            else (
                tg_notify_circuit_breakers
                if tg_notify_circuit_breakers is not None
                else (
                    slot.tg_notify_circuit_breakers
                    if slot.tg_notify_circuit_breakers is not None
                    else manifest.tg_notify_circuit_breakers
                )
            )
        )

        merge_cb: Callable[[str, float], None] | None = None
        redeem_cb: Callable[[str, float], None] | None = None
        sib_locked_fn: Callable[[], float] | None = None
        sib_pnl_fn: Callable[[], float] | None = None
        if worker is not None and not is_shadow_paper:
            if router is not None:
                merge_cb = router.make_merge_callback(idx)
                redeem_cb = router.make_redeem_callback(idx)
                sib_locked_fn = _make_sibling_locked(idx)
                sib_pnl_fn = _make_sibling_pnl(idx)
            else:
                merge_cb = worker.enqueue_merge
                redeem_cb = worker.enqueue_redeem

        strategy_cfg = BuyOnlyMMConfig(
            spot_instrument_id=spot_id,  # type: ignore[arg-type]
            cross_asset_instrument_id=cross_id,
            params=p,
            merge_callback=merge_cb,
            redeem_callback=redeem_cb,
            notifier=None if is_shadow_paper else (notifier if notifier.enabled else None),
            tg_summary_mins=eff_tg_summary_mins,
            store=store if manifest.mode == "live" or is_shadow_paper else None,
            ma_engine=ma_eng,
            chop_monitor=chop_mon,
            har_mr_tracker=har_tracker,
            intel_hub=intel_hub,
            sibling_locked_collateral_fn=sib_locked_fn,
            sibling_cumulative_pnl_fn=sib_pnl_fn,
            strategy_label=slot.label if slot.label else p.strategy_label,
            allocated_budget_usdc=eff_budget,
            allocated_budget_pct=eff_budget_pct,
            tg_notify_fills=eff_slot_fills,
            tg_notify_settlements=eff_slot_settlements,
            tg_notify_circuit_breakers=eff_slot_cb,
            live_realtime_mode=not dry_run,
            strategy_id=sid,
        )

        from poly_mm.strategies.registry import default_registry

        registry = default_registry()
        strat: BuyOnlyFavoriteMMStrategy
        if is_shadow_paper:
            strat = registry.create_strategy(
                strategy_cfg,
                mode="paper",
                use_binance_feed=slot_use_binance,
                maker_latency_ms=eff_base_latency_ms,
                taker_latency_ms=max(eff_base_latency_ms, 400),
                shadow_taker=slot.shadow_taker,
                cancel_latency_ms=eff_cancel_latency_ms,
                merge_delay_sec=p.merge_poll_sec,
                virtual_bankroll_usdc=p.paper_initial_bankroll_usdc,
                require_fresh_poly_quote_for_taker=True,
            )  # type: ignore[assignment]
        elif manifest.mode == "paper":
            slot_data_dir = Path(data_dir) / sid.value.lower() if multi_strategy else Path(data_dir)
            paper_strategy_cls: type[PaperBuyOnlyMMStrategy] = PaperBuyOnlyMMStrategy
            if p.strategy_type == "convex_ask495":
                from poly_mm.strategies.convex_reversal.ask495 import PaperConvexAsk495Strategy

                paper_strategy_cls = PaperConvexAsk495Strategy
            elif p.strategy_type == "apex_alpha":
                from poly_mm.strategies.apex_alpha.strategy import PaperApexAlphaStrategy

                paper_strategy_cls = PaperApexAlphaStrategy
            elif p.strategy_type == "multi_horizon_15m":
                from poly_mm.strategies.multi_horizon_15m.strategy import (
                    PaperMultiHorizon15mStrategy,
                )

                paper_strategy_cls = PaperMultiHorizon15mStrategy
            strat = paper_strategy_cls(
                strategy_cfg,
                base_latency_ms=eff_base_latency_ms,
                cancel_latency_ms=eff_cancel_latency_ms,
                merge_delay_sec=p.merge_poll_sec,
                data_dir=slot_data_dir,
                heartbeat_sec=heartbeat_sec,
                initial_bankroll_usdc=initial_bankroll_usdc,
                enable_store=not dry_run,
                use_binance_feed=slot_use_binance,
            )
        else:
            strat = registry.create_strategy(
                strategy_cfg,
                mode="live",
                use_binance_feed=slot_use_binance,
            )  # type: ignore[assignment]

        if slot_use_binance and getattr(strat, "_vol_estimator", None) is not None:
            warmup.register(p, vol_estimator=strat._vol_estimator)

        strategies.append(strat)
        resolved_slots.append(
            ResolvedStrategySlot(
                spec=slot,
                config_path=cfg_path,
                params=p,
                strategy_id=sid,
                label=eff_label,
                allocated_budget_usdc=eff_budget,
                strategy=strat,
                mode="paper" if is_demoted_startup else slot_mode,
                allocated_budget_pct=(
                    slot.allocated_budget_pct
                    if slot.allocated_budget_pct is not None
                    else p.allocated_budget_pct
                ),
                demoted_from_live=is_demoted_startup,
            )
        )

    if worker is not None:
        if router is not None:
            router.wire_worker()
        elif live_strategy_indices:
            primary_strat = strategies[live_strategy_indices[0]]
            worker.on_merge_confirmed = primary_strat.confirm_merge
            worker.on_redeem_confirmed = primary_strat.confirm_redeem
            worker.on_redeem_dropped = primary_strat.clear_pending_redeem

    inst_cfg = build_polymarket_multi_interval_instrument_config(
        [(p.symbol, p.interval_mins) for p in params_list],
        periods=periods,
    )
    min_interval = min(p.interval_mins for p in params_list)

    from poly_mm.data.database import (
        DatabaseBackendConfig,
        StreamingRecordConfig,
        build_persistence_bundle,
    )

    db_backend_cfg = (
        DatabaseBackendConfig.model_validate(manifest.database)
        if manifest.database
        else DatabaseBackendConfig.from_env()
    )
    stream_rec_cfg = (
        StreamingRecordConfig.model_validate(manifest.streaming)
        if manifest.streaming
        else StreamingRecordConfig(enabled=False)
    )
    persistence_bundle = build_persistence_bundle(db_backend_cfg, stream_rec_cfg)

    if manifest.mode == "paper":
        include_exec = False
        sandbox_exec_cfg = build_sandbox_exec_config(
            taker_fee_theta=primary_params.taker_fee_theta,
            base_latency_ms=eff_base_latency_ms,
            cancel_latency_ms=eff_cancel_latency_ms,
        )
        node_name = (
            manifest.service_name
            if multi_strategy
            else f"poly-mm-paper-{primary_sym.lower()}-{primary_params.interval_mins}m"
        )
        trader_id = (
            f"POLY-PAPER-{primary_sym}-{primary_params.interval_mins}M"
            if not multi_strategy
            else f"POLY-PAPER-{manifest.service_name.upper()[:24]}"
        )
        node = build_live_node(
            symbol=primary_sym,
            extra_spot_symbols=tuple(extra_spot_syms),
            interval_mins=min_interval,
            periods=periods,
            credentials=creds,
            strategies=strategies,
            instrument_config=inst_cfg,
            node_name=node_name,
            trader_id=trader_id,
            reconciliation=False,
            log_level=eff_log_level,
            bypass_logging=dry_run,
            include_exec_client=False,
            include_binance_client=eff_use_binance_feed,
            cache_config=persistence_bundle.cache,
            environment=Environment.SANDBOX,
            sandbox_exec_config=sandbox_exec_cfg,
        )
    else:
        include_exec = (not dry_run) or (len(missing) == 0)
        node = build_live_node(
            symbol=primary_sym,
            extra_spot_symbols=tuple(extra_spot_syms),
            interval_mins=min_interval,
            periods=periods,
            credentials=creds,
            strategies=strategies,
            instrument_config=inst_cfg,
            node_name=manifest.service_name,
            log_level=eff_log_level,
            bypass_logging=dry_run,
            include_exec_client=include_exec,
            include_binance_client=eff_use_binance_feed,
            cache_config=persistence_bundle.cache,
        )

    runtime = MultiStrategyRuntime(
        service_name=manifest.service_name,
        mode=manifest.mode,
        slots=resolved_slots,
        strategies=strategies,
        node=node,
        worker=worker,
        router=router,
        warmup=warmup,
        notifier=notifier,
        store=store,
        backend_label=backend_label,
        extra_spot_symbols=tuple(extra_spot_syms),
        missing_credentials=missing,
        include_exec_client=include_exec,
        dry_run=dry_run,
        credentials=creds,
        use_binance_feed=eff_use_binance_feed,
        data_dir=Path(data_dir) if manifest.mode == "paper" else None,
        base_latency_ms=eff_base_latency_ms,
        cancel_latency_ms=eff_cancel_latency_ms,
        tg_summary_mins=eff_tg_summary_mins,
        tg_summary_align_hourly=manifest.tg_summary_align_hourly,
        tg_summary_timezone_offset_hours=manifest.tg_summary_timezone_offset_hours,
        tg_summary_clock_grace_sec=manifest.tg_summary_clock_grace_sec,
        tg_notify_lifecycle=eff_tg_lifecycle,
        tg_notify_summary=eff_tg_summary,
        tg_include_paper_monitors=eff_tg_include_paper,
        paper_monitors=list(manifest.enabled_paper_monitors),
        ledger_strategies=list(manifest.enabled_ledger_strategies),
        pg_dsn=resolve_dsn(eff_dsn),
        portfolio_risk=manifest.portfolio_risk,
        daily_maintenance=manifest.daily_maintenance,
        intel_hub=intel_hub,
    )
    if manifest.mode == "live" and manifest.portfolio_risk.enabled:
        import weakref

        rt_ref = weakref.ref(runtime)

        def _on_cb_demoted(sid: str, reason: str) -> None:
            rt = rt_ref()
            if rt is not None:
                rt._on_strategy_circuit_breaker_demoted(sid, reason)

        for slot in resolved_slots:
            if not isinstance(slot.strategy, ShadowPaperBuyOnlyMMStrategy):
                slot.strategy.set_on_circuit_breaker_demote_callback(_on_cb_demoted)
        runtime.rebalance_portfolio_risk(persist=False, notify=False)
    return runtime


__all__ = [
    "MergeRedeemRouter",
    "MultiStrategyRuntime",
    "LedgerStrategySpec",
    "PaperMonitorSpec",
    "ResolvedStrategySlot",
    "ServiceManifest",
    "SharedWarmupCoordinator",
    "StrategySlotSpec",
    "build_multi_strategy_runtime",
    "load_service_manifest",
    "seconds_until_next_summary_slot",
    "select_relayer_backend",
    "spot_instrument_id",
]
