"""Zero-loss safe upgrade & restart orchestrator for 24/7 multi-strategy trading nodes.

Supports two safe production restart modes:
1. ``checkpoint`` (default, fast <10s zero-loss upgrade):
   - Pre-flight validates the new manifest & code via ``dry_run`` (aborts before touching
     the live service if any config or import fails).
   - Relies on live ``SIGTERM`` -> ``on_stop()`` + ``checkpoint_all_live_strategies()``
     which flushes every open position and pending redeem to SQLite
     ``open_positions_checkpoint`` before cancelling resting BUILD orders and exiting.
   - Restarts the systemd unit immediately; on boot, live strategies hydrate every open
     window from SQLite (preventing double-entry and preserving cost basis/PnL/auto-redeem)
     and enqueue any window that expired during the restart window.
   - Post-flight verifies ``ActiveState == active``, ``NRestarts == 0``, and ``ERR_COUNT == 0``.

2. ``drain`` (optional zero-open-positions wait mode):
   - Creates ``<db_dir>/drain.flag`` so all live strategies immediately cancel resting
     BUILD orders and stop opening new windows while finishing existing exits/redeems.
   - Polls ``open_positions_checkpoint`` until flat or ``drain_timeout_sec`` elapses, then
     performs the checkpoint-protected restart and removes ``drain.flag``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from poly_mm.ops.diagnostics import _probe_systemd
from poly_mm.storage import TradeStore


@dataclass(frozen=True, slots=True)
class UpgradeResult:
    """Outcome of a safe zero-loss upgrade/restart operation."""

    ok: bool
    mode: Literal["checkpoint", "drain"]
    service_name: str
    dry_run_ok: bool
    drained_flat: bool
    pre_checkpoints: int
    post_checkpoints: int
    new_pid: int
    active_state: str
    n_restarts: int
    recent_errors: int
    duration_sec: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def drain_sentinel_for_db(db_path: str | Path) -> Path:
    return Path(db_path).parent / "drain.flag"


def set_drain_sentinel(db_path: str | Path, reason: str = "safe_upgrade") -> Path:
    """Create the drain sentinel file so the running service stops opening new windows."""
    sentinel = drain_sentinel_for_db(db_path)
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text(
        f"draining_since={datetime.now(UTC).isoformat()}\nreason={reason}\n",
        encoding="utf-8",
    )
    return sentinel


def clear_drain_sentinel(db_path: str | Path) -> bool:
    """Remove the drain sentinel file if present."""
    sentinel = drain_sentinel_for_db(db_path)
    if sentinel.exists():
        sentinel.unlink(missing_ok=True)
        return True
    return False


def _run_systemctl_restart(service_name: str) -> tuple[bool, str]:
    if shutil.which("systemctl") is None:
        return (False, "systemctl not found on this host")
    cmd = ["systemctl", "restart", service_name]
    if os.geteuid() != 0 and shutil.which("sudo") is not None:
        cmd = ["sudo", "-n", *cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return (False, f"systemctl restart failed (rc={proc.returncode}): {err}")
    return (True, "restarted")


def safe_upgrade_restart(
    *,
    manifest_path: str | Path,
    service_name: str = "poly-mm.service",
    mode: Literal["checkpoint", "drain"] = "checkpoint",
    drain_timeout_sec: float = 180.0,
    verify_sec: float = 12.0,
    skip_dry_run: bool = False,
    execute_restart: bool = True,
) -> UpgradeResult:
    """Run pre-flight validation, optional drain, zero-loss restart, and post-flight check."""
    from poly_mm.service import build_multi_strategy_runtime, load_service_manifest

    t0 = time.monotonic()
    loaded = load_service_manifest(manifest_path)
    db_path = Path(loaded.db_path)

    # 1. Pre-flight dry-run validation (zero impact on running service if invalid!)
    dry_ok = True
    if not skip_dry_run:
        try:
            rt = build_multi_strategy_runtime(loaded, dry_run=True)
            rt.close()
        except Exception as exc:
            return UpgradeResult(
                ok=False,
                mode=mode,
                service_name=service_name,
                dry_run_ok=False,
                drained_flat=False,
                pre_checkpoints=0,
                post_checkpoints=0,
                new_pid=0,
                active_state="unchanged",
                n_restarts=0,
                recent_errors=0,
                duration_sec=round(time.monotonic() - t0, 2),
                message=f"Pre-flight dry-run FAILED (service untouched): {exc}",
            )

    pre_ckpts = len(TradeStore.query_open_position_checkpoints(db_path)) if db_path.exists() else 0
    drained_flat = pre_ckpts == 0

    try:
        # 2. Optional drain wait
        if mode == "drain" and execute_restart:
            set_drain_sentinel(db_path, reason="ops_upgrade_drain")
            deadline = time.monotonic() + max(0.0, drain_timeout_sec)
            while time.monotonic() < deadline:
                cur_ckpts = (
                    len(TradeStore.query_open_position_checkpoints(db_path))
                    if db_path.exists()
                    else 0
                )
                if cur_ckpts == 0:
                    drained_flat = True
                    break
                time.sleep(2.0)

        if not execute_restart:
            return UpgradeResult(
                ok=True,
                mode=mode,
                service_name=service_name,
                dry_run_ok=dry_ok,
                drained_flat=drained_flat,
                pre_checkpoints=pre_ckpts,
                post_checkpoints=pre_ckpts,
                new_pid=0,
                active_state="dry-run-only",
                n_restarts=0,
                recent_errors=0,
                duration_sec=round(time.monotonic() - t0, 2),
                message="Pre-flight passed (restart skipped by execute_restart=False)",
            )

        # 3. Clear drain sentinel right before restart so the new process starts trading cleanly
        clear_drain_sentinel(db_path)
        ok_rs, rs_msg = _run_systemctl_restart(service_name)
        if not ok_rs:
            return UpgradeResult(
                ok=False,
                mode=mode,
                service_name=service_name,
                dry_run_ok=dry_ok,
                drained_flat=drained_flat,
                pre_checkpoints=pre_ckpts,
                post_checkpoints=pre_ckpts,
                new_pid=0,
                active_state="restart_failed",
                n_restarts=0,
                recent_errors=0,
                duration_sec=round(time.monotonic() - t0, 2),
                message=rs_msg,
            )

        # 4. Post-flight verification window
        time.sleep(max(1.0, verify_sec))
        sd = _probe_systemd(service_name)
        post_ckpts = (
            len(TradeStore.query_open_position_checkpoints(db_path)) if db_path.exists() else 0
        )
        healthy = sd.active_state == "active" and sd.n_restarts == 0 and sd.recent_error_count == 0
        return UpgradeResult(
            ok=healthy,
            mode=mode,
            service_name=service_name,
            dry_run_ok=dry_ok,
            drained_flat=drained_flat,
            pre_checkpoints=pre_ckpts,
            post_checkpoints=post_ckpts,
            new_pid=sd.main_pid,
            active_state=sd.active_state,
            n_restarts=sd.n_restarts,
            recent_errors=sd.recent_error_count,
            duration_sec=round(time.monotonic() - t0, 2),
            message=(
                f"Zero-loss upgrade OK (PID={sd.main_pid}, ERR=0, checkpoints={post_ckpts})"
                if healthy
                else (
                    f"Post-flight WARNING/FAIL: state={sd.active_state} "
                    f"restarts={sd.n_restarts} err_1h={sd.recent_error_count}"
                )
            ),
        )
    finally:
        if mode == "drain":
            clear_drain_sentinel(db_path)
