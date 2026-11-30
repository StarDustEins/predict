"""Validated, auditable file operations for the Streamlit reactive console."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import tempfile
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from predict.core.util import utc_iso
from scripts.reactive_platform import strategies_from_payload


class ConfigConflict(RuntimeError):
    """The file changed after the console loaded it."""


@dataclass(frozen=True)
class ConfigDocument:
    payload: dict[str, Any]
    fingerprint: str

    @property
    def strategies(self) -> list[dict[str, Any]]:
        return self.payload["strategies"]


@dataclass(frozen=True)
class SaveResult:
    document: ConfigDocument
    changes: dict[str, dict[str, Any]]
    history_error: str = ""


def _fingerprint(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _parse_document(raw: bytes, path: Path) -> ConfigDocument:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"策略文件不是合法 UTF-8 JSON: {path}") from exc
    strategies_from_payload(payload)
    return ConfigDocument(payload=payload, fingerprint=_fingerprint(raw))


def load_config_document(path: Path) -> ConfigDocument:
    """Load and validate a strategy file using the trading service's own rules."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"无法读取策略文件 {path}: {exc}") from exc
    return _parse_document(raw, path)


def history_path_for(config_path: Path) -> Path:
    return config_path.with_name(f"{config_path.stem}_history.jsonl")


def diff_configs(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Return whole-rule before/after records, keyed by strategy name."""
    old_rows = {str(row.get("name")): row for row in before.get("strategies", [])}
    new_rows = {str(row.get("name")): row for row in after.get("strategies", [])}
    changes: dict[str, dict[str, Any]] = {}
    for name in sorted(old_rows.keys() | new_rows.keys()):
        old = old_rows.get(name)
        new = new_rows.get(name)
        if old != new:
            changes[name] = {"before": old, "after": new}
    old_notifications = before.get("notifications")
    new_notifications = after.get("notifications")
    if old_notifications != new_notifications:
        changes["notifications"] = {"before": old_notifications, "after": new_notifications}
    return changes


@contextmanager
def _console_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_name(f"{path.name}.console.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _append_history(
    path: Path,
    *,
    changes: dict[str, dict[str, Any]],
    reason: str,
    updated_by: str,
) -> None:
    entry = {
        "ts": utc_iso(),
        "source": "streamlit",
        "updated_by": updated_by,
        "reason": reason.strip(),
        "changes": changes,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")


def save_config_document(
    path: Path,
    payload: dict[str, Any],
    *,
    expected_fingerprint: str | None,
    reason: str = "",
    updated_by: str = "streamlit",
) -> SaveResult:
    """Validate and atomically save, refusing to overwrite a concurrent edit."""
    strategies_from_payload(payload)
    history_error = ""
    with _console_lock(path):
        try:
            current_raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"无法读取当前策略文件 {path}: {exc}") from exc
        current = _parse_document(current_raw, path)
        if expected_fingerprint is not None and current.fingerprint != expected_fingerprint:
            raise ConfigConflict("配置文件已被其他进程修改，请重新加载后再保存")
        changes = diff_configs(current.payload, payload)
        if not changes:
            return SaveResult(document=current, changes={})
        _atomic_write_json(path, payload)
        try:
            _append_history(
                history_path_for(path),
                changes=changes,
                reason=reason,
                updated_by=updated_by,
            )
        except OSError as exc:
            history_error = str(exc)
        saved = load_config_document(path)
    return SaveResult(document=saved, changes=changes, history_error=history_error)


def read_config_history(path: Path, *, limit: int = 50) -> list[dict[str, Any]]:
    """Read newest valid audit entries first; a damaged line does not hide the rest."""
    history_path = history_path_for(path)
    if not history_path.exists():
        return []
    try:
        with history_path.open("r", encoding="utf-8") as fh:
            lines = deque(fh, maxlen=max(1, limit))
    except OSError:
        return []
    entries: list[dict[str, Any]] = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    entries.reverse()
    return entries
