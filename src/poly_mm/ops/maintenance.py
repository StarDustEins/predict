"""Scheduled 24h Daily Treasury Sweep & Operations Maintenance Engine.

Runs automatically once every 24 hours (default **06:00 UTC+8 / Beijing Time**) inside
``MultiStrategyRuntime`` and on-demand via ``poly-mm ops daily-maintenance``:

1. **Unclaimed Winnings Sweep**: Queries Polymarket Data API (``redeemable=true``) plus
   any expired PG checkpoints and executes gasless batch redemptions via the active
   :class:`RelayerBackend` so all settled profits return to free USDC collateral.
2. **Post-Sweep Equity Refresh & Dynamic Risk Rebalance**: Refreshes live wallet equity
   and runs ``rebalance_portfolio_risk`` so every strategy's percentage pool and bet tier
   immediately adapts to the latest bankroll and 24h performance.
3. **PG Telemetry Retention**: Prunes old ``market_tape`` (7d) and ``order_events`` (14d)
   rows by timestamp (hot/cold archive lives in PG cold tables; no file semantics).
4. **pg_dump Ledger Backup**: Creates a consistent daily snapshot in
   ``<backup_dir>/<dbname>-YYYYMMDD.dump`` via ``pg_dump --format=custom`` (subprocess;
   degrades gracefully to a logged failure when ``pg_dump`` is unavailable) and rotates
   backups older than ``backup_retention_days``.
5. **Server Health, Latency & Environment Audit**: Runs ``evaluate_environment`` and
   summarizes any disk/RAM/FD/latency/clock warnings.
6. **Daily Morning Telegram Briefing**: Sends one concise mobile-friendly 06:00 summary.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm.db import resolve_dsn
from poly_mm.ops.diagnostics import EnvironmentAuditReport, evaluate_environment
from poly_mm.storage import TradeStore

logger = logging.getLogger(__name__)

DATA_API_POSITIONS_URL = "https://data-api.polymarket.com/v2/positions"


class DailyMaintenanceConfig(BaseModel):
    """Declarative schedule and task flags for 24h automated daily operations."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    run_hour_local: int = Field(default=6, ge=0, le=23)
    run_minute_local: int = Field(default=0, ge=0, le=59)
    timezone_offset_hours: float = Field(default=8.0, ge=-12.0, le=14.0)

    # 1. Treasury sweep (redeem all unclaimed winnings)
    sweep_unclaimed_redeems: bool = True
    min_redeem_usdc: float = Field(default=0.10, ge=0.0, le=100.0)
    redeem_batch_size: int = Field(default=8, ge=1, le=50)
    post_redeem_wait_sec: float = Field(default=8.0, ge=0.0, le=120.0)

    # 2. Portfolio quota & risk rebalance after redemption
    rebalance_portfolio: bool = True

    # 3. Zero-loss hot/cold telemetry archiving (NEVER deletes data by default)
    archive_cold_telemetry: bool = True
    prune_telemetry: bool = False
    market_tape_retention_days: int = Field(default=7, ge=1, le=365)
    order_events_retention_days: int = Field(default=14, ge=1, le=365)

    # 4. pg_dump ledger backup (retention_days=0 keeps all backups forever)
    backup_ledger: bool = True
    #: Deprecated Phase-1 name for ``backup_ledger``; accepted with a warning
    #: and mapped onto ``backup_ledger`` so old manifests keep parsing.
    backup_sqlite: bool | None = None
    backup_retention_days: int = Field(default=0, ge=0, le=3650)

    @model_validator(mode="after")
    def _deprecate_backup_sqlite(self) -> DailyMaintenanceConfig:
        if self.backup_sqlite is not None:
            logger.warning(
                "DailyMaintenanceConfig.backup_sqlite is deprecated; "
                "use backup_ledger (SQLite backups are gone, backups are "
                "pg_dump snapshots now). Mapping value onto backup_ledger."
            )
            self.backup_ledger = self.backup_sqlite
            self.backup_sqlite = None
        return self

    # 5. Server health, latency & environment audit
    run_env_audit: bool = True
    audit_latency_samples: int = Field(default=3, ge=1, le=10)

    # 6. Daily Telegram ops briefing
    notify_telegram: bool = True


@dataclass(frozen=True, slots=True)
class RedeemablePosition:
    """One unclaimed winning Polymarket position discovered for treasury sweep."""

    condition_id: str
    size: float
    estimated_usdc: float
    source: str
    title: str = ""
    outcome: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RedeemSweepResult:
    """Outcome of sweeping all unclaimed Polymarket winning positions."""

    wallet_address: str | None
    discovered_count: int
    discovered_usdc: float
    redeemed_count: int
    redeemed_usdc: float
    tx_hashes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BackupResult:
    """Outcome of the daily pg_dump ledger backup & rotation step."""

    ok: bool
    backup_path: str | None
    size_mb: float
    rotated_count: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DailyMaintenanceReport:
    """Complete structured result of one daily maintenance & treasury sweep run."""

    started_at_utc: str
    finished_at_utc: str
    duration_sec: float
    trigger: str  # "scheduled_06:00" | "manual_cli" | "manual_tg"
    dry_run: bool
    wallet_equity_before_usdc: float | None
    wallet_equity_after_usdc: float | None
    redeem_sweep: RedeemSweepResult | None = None
    rebalance_summary: dict[str, Any] | None = None
    archive_result: dict[str, Any] | None = None
    prune_result: dict[str, Any] | None = None
    backup_result: BackupResult | None = None
    env_audit: EnvironmentAuditReport | None = None
    stale_checkpoints_cleaned: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        if self.errors:
            return False
        if self.env_audit is not None and self.env_audit.failures > 0:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "duration_sec": self.duration_sec,
            "trigger": self.trigger,
            "dry_run": self.dry_run,
            "wallet_equity_before_usdc": self.wallet_equity_before_usdc,
            "wallet_equity_after_usdc": self.wallet_equity_after_usdc,
            "redeem_sweep": self.redeem_sweep.to_dict() if self.redeem_sweep else None,
            "rebalance_summary": self.rebalance_summary,
            "archive_result": self.archive_result,
            "prune_result": self.prune_result,
            "backup_result": self.backup_result.to_dict() if self.backup_result else None,
            "env_audit": self.env_audit.to_dict() if self.env_audit else None,
            "stale_checkpoints_cleaned": self.stale_checkpoints_cleaned,
            "errors": list(self.errors),
        }


def seconds_until_next_run(
    *,
    now_utc: datetime | None = None,
    hour_local: int = 6,
    minute_local: int = 0,
    timezone_offset_hours: float = 8.0,
) -> tuple[float, datetime]:
    """Compute seconds until the next ``HH:MM`` wall-clock run in ``UTC+offset``."""
    tz = timezone(timedelta(hours=float(timezone_offset_hours)))
    cur_utc = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    cur_local = cur_utc.astimezone(tz)
    target_local = cur_local.replace(
        hour=int(hour_local),
        minute=int(minute_local),
        second=0,
        microsecond=0,
    )
    if target_local <= cur_local:
        target_local = target_local + timedelta(days=1)
    delta_sec = max(1.0, (target_local.astimezone(UTC) - cur_utc).total_seconds())
    return (delta_sec, target_local)


def resolve_wallet_address(credentials: Any | None) -> str | None:
    """Resolve the Polymarket funder/proxy or EOA wallet address for Data API queries."""
    if credentials is None:
        return None
    for attr in ("funder", "relayer_api_key_address"):
        val = getattr(credentials, attr, None)
        if isinstance(val, str) and val.strip().startswith("0x"):
            return val.strip()
    pk = getattr(credentials, "private_key", None)
    if isinstance(pk, str) and pk.strip():
        try:
            from eth_account import Account

            return str(Account.from_key(pk.strip()).address)
        except Exception:
            return None
    return None


def _parse_positions_payload(
    payload: Any,
    *,
    min_redeem_usdc: float = 0.10,
) -> tuple[list[RedeemablePosition], str | None]:
    """Parse Polymarket Data API v2 (dict envelope) or v1 (list) redeemable winners."""
    next_cursor: str | None = None
    if isinstance(payload, dict):
        items = payload.get("data") or payload.get("positions") or []
        pag = payload.get("pagination")
        if isinstance(pag, dict) and pag.get("has_more") and pag.get("next_cursor"):
            next_cursor = str(pag["next_cursor"])
    elif isinstance(payload, list):
        items = payload
    else:
        return ([], None)

    out: list[RedeemablePosition] = []
    for row in items:
        if not isinstance(row, dict):
            continue
        if not bool(row.get("redeemable", False)):
            continue
        cid = str(row.get("condition_id") or row.get("conditionId") or "").strip()
        if not cid:
            continue
        raw_sz = row.get("current_size") if "current_size" in row else row.get("size")
        try:
            size = float(raw_sz or 0.0)
        except (TypeError, ValueError):
            size = 0.0
        cur_val_raw = (
            row.get("current_value") if "current_value" in row else row.get("currentValue")
        )
        cur_px_raw = row.get("current_price") if "current_price" in row else row.get("curPrice")
        try:
            cur_val = float(cur_val_raw) if cur_val_raw is not None else None
        except (TypeError, ValueError):
            cur_val = None
        try:
            cur_px = float(cur_px_raw) if cur_px_raw is not None else None
        except (TypeError, ValueError):
            cur_px = None

        # Only sweep settled winning positions with real USDC payout (skip 0-value losers)
        if cur_val is not None:
            est_usdc = cur_val
        elif cur_px is not None:
            est_usdc = size * cur_px
        else:
            est_usdc = size

        if est_usdc < min_redeem_usdc - 1e-9 or size <= 1e-6:
            continue

        out.append(
            RedeemablePosition(
                condition_id=cid,
                size=round(size, 6),
                estimated_usdc=round(est_usdc, 4),
                source="polymarket_data_api_v2",
                title=str(row.get("title") or row.get("slug") or "")[:80],
                outcome=str(row.get("outcome") or ""),
            )
        )
    return (out, next_cursor)


def fetch_redeemable_positions(
    wallet_address: str,
    *,
    min_redeem_usdc: float = 0.10,
    proxy_url: str | None = None,
    timeout_sec: float = 10.0,
) -> list[RedeemablePosition]:
    """Query Polymarket Data API v2 for all unclaimed winning redeemable positions."""
    addr = wallet_address.strip()
    if not addr:
        return []
    opener = (
        urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
        if proxy_url
        else urllib.request.build_opener()
    )

    by_cid: dict[str, RedeemablePosition] = {}
    cursor: str | None = None
    for _ in range(20):
        params: dict[str, str] = {
            "user": addr,
            "redeemable": "true",
            "limit": "200",
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{DATA_API_POSITIONS_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "poly-mm-daily-ops/1.0", "Accept": "application/json"},
        )
        with opener.open(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))

        page_items, next_cursor = _parse_positions_payload(
            payload, min_redeem_usdc=min_redeem_usdc
        )
        for pos in page_items:
            existing = by_cid.get(pos.condition_id)
            if existing is None:
                by_cid[pos.condition_id] = pos
            else:
                by_cid[pos.condition_id] = RedeemablePosition(
                    condition_id=pos.condition_id,
                    size=round(existing.size + pos.size, 6),
                    estimated_usdc=round(existing.estimated_usdc + pos.estimated_usdc, 4),
                    source=existing.source,
                    title=existing.title,
                    outcome=existing.outcome,
                )
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return list(by_cid.values())


def discover_unclaimed_positions(
    *,
    wallet_address: str | None,
    dsn: str | None = None,
    min_redeem_usdc: float = 0.10,
    proxy_url: str | None = None,
    fetcher: Callable[..., list[RedeemablePosition]] | None = None,
) -> tuple[list[RedeemablePosition], list[str]]:
    """Combine Polymarket Data API redeemable positions + expired PG checkpoints."""
    errors: list[str] = []
    merged: dict[str, RedeemablePosition] = {}

    if wallet_address:
        try:
            fn = fetcher or fetch_redeemable_positions
            for pos in fn(
                wallet_address,
                min_redeem_usdc=min_redeem_usdc,
                proxy_url=proxy_url,
            ):
                merged[pos.condition_id] = pos
        except Exception as exc:
            errors.append(f"data_api_positions_query_failed: {exc}")

    # Also include expired PG checkpoints with pending_redeem_usdc (safety net)
    if dsn is not None:
        now_ns = int(time.time() * 1_000_000_000)
        grace_ns = 180_000_000_000
        for ckpt in TradeStore.query_open_position_checkpoints(dsn):
            win_end = int(ckpt.get("window_end_ns") or 0)
            if win_end <= 0 or (now_ns - win_end) < grace_ns:
                continue
            cid = str(ckpt.get("condition_id") or "").strip()
            if not cid or cid in merged:
                continue
            est = max(
                float(ckpt.get("pending_redeem_usdc") or 0.0),
                max(float(ckpt.get("up_shares") or 0.0), float(ckpt.get("dn_shares") or 0.0)),
            )
            if est >= min_redeem_usdc - 1e-9:
                merged[cid] = RedeemablePosition(
                    condition_id=cid,
                    size=round(est, 6),
                    estimated_usdc=round(est, 4),
                    source="pg_expired_checkpoint",
                    title=f"{ckpt.get('symbol', '')} {ckpt.get('interval_mins', '')}m",
                )

    return (list(merged.values()), errors)


async def sweep_unclaimed_redeems(
    *,
    wallet_address: str | None,
    backend: Any | None,
    dsn: str | None = None,
    min_redeem_usdc: float = 0.10,
    batch_size: int = 8,
    proxy_url: str | None = None,
    dry_run: bool = False,
    fetcher: Callable[..., list[RedeemablePosition]] | None = None,
) -> RedeemSweepResult:
    """Discover and batch-redeem ALL unclaimed winning Polymarket positions."""
    positions, errors = await asyncio.to_thread(
        discover_unclaimed_positions,
        wallet_address=wallet_address,
        dsn=dsn,
        min_redeem_usdc=min_redeem_usdc,
        proxy_url=proxy_url,
        fetcher=fetcher,
    )
    disc_usdc = round(sum(p.estimated_usdc for p in positions), 4)
    if not positions or dry_run:
        return RedeemSweepResult(
            wallet_address=wallet_address,
            discovered_count=len(positions),
            discovered_usdc=disc_usdc,
            redeemed_count=0,
            redeemed_usdc=0.0,
            tx_hashes=[],
            errors=errors,
            dry_run=dry_run,
        )

    if backend is None:
        errors.append("no_relayer_backend_available")
        return RedeemSweepResult(
            wallet_address=wallet_address,
            discovered_count=len(positions),
            discovered_usdc=disc_usdc,
            redeemed_count=0,
            redeemed_usdc=0.0,
            tx_hashes=[],
            errors=errors,
            dry_run=dry_run,
        )

    redeemed_count = 0
    redeemed_usdc = 0.0
    tx_hashes: list[str] = []
    step = max(1, int(batch_size))
    for i in range(0, len(positions), step):
        chunk = positions[i : i + step]
        cids = [p.condition_id for p in chunk]
        try:
            tx = await backend.redeem_batch(cids)
            if tx:
                tx_hashes.append(str(tx))
            redeemed_count += len(chunk)
            redeemed_usdc += sum(p.estimated_usdc for p in chunk)
            # Clean any expired PG checkpoints matching these redeemed condition IDs
            if dsn is not None:
                for ckpt in TradeStore.query_open_position_checkpoints(dsn):
                    if str(ckpt.get("condition_id")) in cids:
                        TradeStore.delete_open_position_checkpoint(
                            dsn,
                            strategy_id=str(ckpt["strategy_id"]),
                            condition_id=str(ckpt["condition_id"]),
                        )
        except Exception as exc:
            errors.append(f"redeem_batch({len(cids)} cids) failed: {exc}")

    return RedeemSweepResult(
        wallet_address=wallet_address,
        discovered_count=len(positions),
        discovered_usdc=disc_usdc,
        redeemed_count=redeemed_count,
        redeemed_usdc=round(redeemed_usdc, 4),
        tx_hashes=tx_hashes,
        errors=errors,
        dry_run=False,
    )


def backup_pg_ledger(
    dsn: str | None = None,
    *,
    backup_dir: str | Path | None = None,
    retention_days: int = 7,
    now_utc: datetime | None = None,
) -> BackupResult:
    """Create a consistent ``pg_dump --format=custom`` snapshot and rotate old ones.

    Degrades gracefully: a missing ``pg_dump`` binary, an unreachable server, or a
    nonzero dump exit all produce ``BackupResult(ok=False, error=...)`` instead of
    raising, so the daily maintenance report records the failure and continues.
    """
    import psycopg

    resolved = resolve_dsn(dsn)
    parts = psycopg.conninfo.conninfo_to_dict(resolved)
    stem = parts.get("dbname") or "poly_mm"
    ts = now_utc or datetime.now(UTC)
    dst_dir = Path(backup_dir) if backup_dir is not None else Path("backups")
    dst_dir.mkdir(parents=True, exist_ok=True)
    stamp = ts.strftime("%Y%m%d")
    dst = dst_dir / f"{stem}-{stamp}.dump"
    tmp_dst = dst_dir / f".{stem}-{stamp}.dump.tmp"

    pg_dump_bin = shutil.which("pg_dump")
    if pg_dump_bin is None:
        logger.error("pg_dump binary not found; ledger backup skipped")
        return BackupResult(
            ok=False,
            backup_path=None,
            size_mb=0.0,
            rotated_count=0,
            error="pg_dump binary not found on PATH",
        )

    try:
        if tmp_dst.exists():
            tmp_dst.unlink()
        proc = subprocess.run(
            [pg_dump_bin, "--dbname", resolved, "--format", "custom", "--file", str(tmp_dst)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            tmp_dst.unlink(missing_ok=True)
            err = (proc.stderr or proc.stdout or "pg_dump failed").strip()[-400:]
            logger.error("pg_dump failed: %s", err)
            return BackupResult(
                ok=False,
                backup_path=None,
                size_mb=0.0,
                rotated_count=0,
                error=f"pg_dump exit {proc.returncode}: {err}",
            )
        tmp_dst.replace(dst)
        size_mb = round(dst.stat().st_size / (1024.0 * 1024.0), 2)

        # Rotate old backup files only when retention_days > 0 (0 = keep forever)
        rotated = 0
        if retention_days > 0:
            cutoff_ts = ts.timestamp() - int(retention_days) * 86_400.0
            for old in dst_dir.glob(f"{stem}-*.dump"):
                if old == dst:
                    continue
                try:
                    if old.stat().st_mtime < cutoff_ts:
                        old.unlink()
                        rotated += 1
                except OSError:
                    pass

        return BackupResult(
            ok=True,
            backup_path=str(dst),
            size_mb=size_mb,
            rotated_count=rotated,
        )
    except Exception as exc:
        tmp_dst.unlink(missing_ok=True)
        logger.error("ledger backup failed: %s", exc)
        return BackupResult(
            ok=False,
            backup_path=None,
            size_mb=0.0,
            rotated_count=0,
            error=str(exc),
        )


def cleanup_stale_checkpoints(dsn: str | None, *, max_age_hours: float = 24.0) -> int:
    """Delete orphaned open_positions_checkpoint rows whose windows expired > max_age_hours ago."""
    cutoff_ns = int((time.time() - max(1.0, max_age_hours) * 3600.0) * 1_000_000_000)
    removed = 0
    for ckpt in TradeStore.query_open_position_checkpoints(dsn):
        win_end = int(ckpt.get("window_end_ns") or 0)
        if 0 < win_end < cutoff_ns:
            TradeStore.delete_open_position_checkpoint(
                dsn,
                strategy_id=str(ckpt["strategy_id"]),
                condition_id=str(ckpt["condition_id"]),
            )
            removed += 1
    return removed


async def run_daily_maintenance(
    *,
    config: DailyMaintenanceConfig,
    dsn: str | None,
    manifest_path: Path | None = None,
    service_name: str = "poly-mm.service",
    wallet_address: str | None = None,
    relayer_backend: Any | None = None,
    proxy_url: str | None = None,
    trigger: str = "scheduled_06:00",
    dry_run: bool = False,
    get_wallet_equity_fn: Callable[[], float | None] | None = None,
    refresh_wallet_fn: Callable[[], Awaitable[None]] | None = None,
    rebalance_fn: Callable[[], Any] | None = None,
    fetcher: Callable[..., list[RedeemablePosition]] | None = None,
) -> DailyMaintenanceReport:
    """Execute the complete 24h daily treasury sweep, quota rebalance & ops routine."""
    t0 = time.monotonic()
    started_utc = datetime.now(UTC).isoformat()
    errors: list[str] = []

    eq_before = get_wallet_equity_fn() if get_wallet_equity_fn is not None else None

    # Step 1: Sweep all unclaimed winning Polymarket positions
    sweep_res: RedeemSweepResult | None = None
    if config.sweep_unclaimed_redeems:
        sweep_res = await sweep_unclaimed_redeems(
            wallet_address=wallet_address,
            backend=relayer_backend,
            dsn=dsn,
            min_redeem_usdc=config.min_redeem_usdc,
            batch_size=config.redeem_batch_size,
            proxy_url=proxy_url,
            dry_run=dry_run,
            fetcher=fetcher,
        )
        errors.extend(sweep_res.errors)
        if not dry_run and sweep_res.redeemed_count > 0:
            if config.post_redeem_wait_sec > 0:
                await asyncio.sleep(config.post_redeem_wait_sec)
            if refresh_wallet_fn is not None:
                try:
                    await refresh_wallet_fn()
                except Exception as exc:
                    errors.append(f"wallet_refresh_failed: {exc}")

    # Step 2: Rebalance portfolio allocations & bet sizes against refreshed equity
    rebalance_summary: dict[str, Any] | None = None
    if config.rebalance_portfolio and rebalance_fn is not None:
        try:
            plan = rebalance_fn()
            if plan is not None:
                rebalance_summary = {
                    "wallet_equity_usdc": plan.wallet_equity_usdc,
                    "total_allocated_pct": plan.total_allocated_pct,
                    "idle_cash_pct": plan.idle_cash_pct,
                    "strategies": [d.to_dict() for d in plan.decisions.values()],
                }
        except Exception as exc:
            errors.append(f"portfolio_rebalance_failed: {exc}")

    eq_after = get_wallet_equity_fn() if get_wallet_equity_fn is not None else eq_before
    if eq_after is None and rebalance_summary is not None:
        eq_after = rebalance_summary.get("wallet_equity_usdc")

    # Step 3: Clean stale >24h expired checkpoints + zero-loss hot/cold telemetry archiving
    stale_cleaned = 0
    archive_res: dict[str, Any] | None = None
    prune_res: dict[str, Any] | None = None
    if dsn is not None:
        if not dry_run:
            stale_cleaned = await asyncio.to_thread(cleanup_stale_checkpoints, dsn)
        if config.archive_cold_telemetry and not dry_run:
            try:
                archive_res = await asyncio.to_thread(
                    TradeStore.archive_cold_telemetry,
                    dsn,
                    market_tape_hot_days=config.market_tape_retention_days,
                    order_events_hot_days=config.order_events_retention_days,
                    wal_truncate=True,
                )
            except Exception as exc:
                errors.append(f"cold_archive_failed: {exc}")
        elif config.prune_telemetry and not dry_run:
            try:
                prune_res = await asyncio.to_thread(
                    TradeStore.prune_old_telemetry,
                    dsn,
                    market_tape_days=config.market_tape_retention_days,
                    order_events_days=config.order_events_retention_days,
                    wal_truncate=True,
                )
            except Exception as exc:
                errors.append(f"telemetry_prune_failed: {exc}")

    # Step 4: pg_dump ledger backup & rotation
    backup_res: BackupResult | None = None
    if config.backup_ledger and dsn is not None and not dry_run:
        backup_res = await asyncio.to_thread(
            backup_pg_ledger,
            dsn,
            retention_days=config.backup_retention_days,
        )
        if not backup_res.ok and backup_res.error:
            errors.append(f"pg_backup_failed: {backup_res.error}")

    # Step 5: Environment health & latency audit
    env_audit: EnvironmentAuditReport | None = None
    if config.run_env_audit:
        try:
            env_audit = await asyncio.to_thread(
                evaluate_environment,
                manifest_path=manifest_path,
                dsn=dsn,
                service_name=service_name,
                include_latency=True,
                latency_samples=config.audit_latency_samples,
                proxy_url=proxy_url,
            )
        except Exception as exc:
            errors.append(f"env_audit_failed: {exc}")

    finished_utc = datetime.now(UTC).isoformat()
    duration_sec = round(time.monotonic() - t0, 2)
    report = DailyMaintenanceReport(
        started_at_utc=started_utc,
        finished_at_utc=finished_utc,
        duration_sec=duration_sec,
        trigger=trigger,
        dry_run=dry_run,
        wallet_equity_before_usdc=eq_before,
        wallet_equity_after_usdc=eq_after,
        redeem_sweep=sweep_res,
        rebalance_summary=rebalance_summary,
        archive_result=archive_res,
        prune_result=prune_res,
        backup_result=backup_res,
        env_audit=env_audit,
        stale_checkpoints_cleaned=stale_cleaned,
        errors=errors,
    )

    if dsn is not None and not dry_run:
        try:
            await asyncio.to_thread(
                TradeStore.record_maintenance_run,
                dsn,
                report.to_dict(),
            )
        except Exception:
            pass

    return report


__all__ = [
    "BackupResult",
    "DailyMaintenanceConfig",
    "DailyMaintenanceReport",
    "RedeemSweepResult",
    "RedeemablePosition",
    "backup_pg_ledger",
    "cleanup_stale_checkpoints",
    "discover_unclaimed_positions",
    "fetch_redeemable_positions",
    "resolve_wallet_address",
    "run_daily_maintenance",
    "seconds_until_next_run",
    "sweep_unclaimed_redeems",
]
