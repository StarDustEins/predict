"""Shared small utilities: JSON IO, dotenv parsing, and Beijing-time helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BJT = timezone(timedelta(hours=8))
REPO_ROOT = Path(__file__).resolve().parents[2]


def utc_iso(ts: float | None = None, *, microseconds: bool = False) -> str:
    """UTC ISO-8601 timestamp (``...Z``); second precision unless ``microseconds``."""
    dt = datetime.fromtimestamp(ts, tz=UTC) if ts is not None else datetime.now(tz=UTC)
    if microseconds:
        return dt.isoformat().replace("+00:00", "Z")
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a sibling tmp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append one JSON line, creating the parent directory on first use."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_dotenv_values(env_path: Path | None = None) -> dict[str, str]:
    """Parse a ``.env`` file into a dict; missing/unreadable files yield ``{}``."""
    path = env_path or (REPO_ROOT / ".env")
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        return {}
    return out


def fmt_bjt(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz=BJT) if ts is not None else datetime.now(tz=BJT)
    return dt.strftime("%H:%M:%S")


def fmt_window_bjt(start_epoch: int, end_epoch: int | None = None) -> str:
    end_ep = end_epoch if end_epoch is not None else start_epoch + 300
    s = datetime.fromtimestamp(start_epoch, tz=BJT).strftime("%H:%M")
    e = datetime.fromtimestamp(end_ep, tz=BJT).strftime("%H:%M")
    return f"{s}-{e}"


def fmt_side_cn(side: str | None) -> str:
    if side == "YES":
        return "UP"
    if side == "NO":
        return "DOWN"
    return "NONE"
