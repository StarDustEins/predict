"""Read-only, sanitized trade-report datasets built from the runner's SQLite stores."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any


def report_html() -> str:
    """Load the self-contained report shell; data is fetched separately with API auth."""
    return resources.files("predict.api").joinpath("report.html").read_text(encoding="utf-8")


def _millis(value: str | None) -> int | None:
    if not value:
        return None
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)


def _payload(row: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(row.get("payload_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _mid(book: dict[str, Any]) -> float | None:
    bid, ask = book.get("bid"), book.get("ask")
    if bid is None or ask is None:
        return None
    return (float(bid) + float(ask)) / 2


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def _rows(conn: Any, sql: str, cutoff: int) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute(sql, (cutoff,)).fetchall()]


def build_report_payload(runner: Any, *, days: int = 30) -> dict[str, Any]:
    """Build the report from current ledgers without exposing execution credentials.

    PreOpen ``paper_windows`` is the source for both price snapshots and semantic
    versions. InPlay ledgers carry a profile (not a semantic version), so the UI
    presents that distinction rather than assigning a fabricated version number.
    """
    cutoff = int(time.time()) - int(days) * 86400
    paper = _rows(
        runner.store.conn,
        """
        SELECT slug, symbol, start_epoch, end_epoch, evaluated_at, fee_rate,
               up_bid, up_ask, down_bid, down_ask, p_prior, p_model, action, side,
               ask_price, avg_fill_price, stake_usdc, expected_ev, skip_reason,
               won, pnl_usdc, settled_at, cl_live, payload_json
        FROM paper_windows WHERE start_epoch >= ? ORDER BY evaluated_at
        """,
        cutoff,
    )
    decisions: list[dict[str, Any]] = []
    shadows: list[dict[str, Any]] = []
    by_slug: dict[str, dict[str, Any]] = {}
    for row in paper:
        payload = _payload(row)
        micro = payload.get("microstructure") or {}
        decision = {
            "id": row["slug"],
            "sym": row["symbol"],
            "ts": _millis(row["evaluated_at"]),
            "start": int(row["start_epoch"]) * 1000,
            "end": int(row["end_epoch"]) * 1000,
            "spot": _mid(micro.get("spot") or {}),
            "perp": _mid(micro.get("perp") or {}),
            "cl": row.get("cl_live"),
            "pUp": row.get("p_model"),
            "pPrior": row.get("p_prior"),
            "action": row.get("action"),
            "side": row.get("side"),
            "ask": row.get("ask_price"),
            "ev": row.get("expected_ev"),
            "skip": row.get("skip_reason"),
            "upBid": row.get("up_bid"),
            "upAsk": row.get("up_ask"),
            "downBid": row.get("down_bid"),
            "downAsk": row.get("down_ask"),
            "version": payload.get("strategy_variant") or "unknown",
            "model": payload.get("model_version"),
        }
        decisions.append(decision)
        by_slug[row["slug"]] = {"decision": decision, "payload": payload}
        if row.get("action") == "SHADOW":
            shadows.append(
                {
                    **row,
                    "version": decision["version"],
                    "model": decision["model"],
                    "trainEnd": payload.get("model_train_end"),
                    "spot": decision["spot"],
                    "perp": decision["perp"],
                }
            )

    orders: list[dict[str, Any]] = []
    executor = getattr(runner, "executor", None)
    ledger = getattr(executor, "ledger", None) if executor else None
    live_conn = ledger.conn if ledger is not None else None
    readonly_conn: sqlite3.Connection | None = None
    if live_conn is None:
        # A probe/paper runner has no trader or executor, but may share a data
        # directory with an existing historical live ledger. Never initialize or
        # migrate that database from a report request.
        data_dir = getattr(runner, "data_dir", None)
        live_path = Path(data_dir) / "live.sqlite3" if data_dir is not None else None
        if live_path is not None and live_path.is_file():
            readonly_conn = sqlite3.connect(
                f"{live_path.resolve().as_uri()}?mode=ro", uri=True
            )
            readonly_conn.row_factory = sqlite3.Row
            live_conn = readonly_conn
    if live_conn is not None:
        live_rows = _rows(
            live_conn,
            """
            SELECT slug, symbol, side, start_epoch, end_epoch, created_at, status,
                   requested_usdc, max_price, fee_rate, filled_usdc, filled_shares,
                   avg_fill_price, won, realized_pnl_usdc, settled_at, redeem_status
            FROM live_orders WHERE start_epoch >= ? ORDER BY created_at
            """,
            cutoff,
        )
        for row in live_rows:
            source = by_slug.get(row["slug"], {})
            decision = source.get("decision") or {}
            payload = source.get("payload") or {}
            p_up = decision.get("pUp")
            p_side = None
            if p_up is not None:
                if row["side"] == "YES":
                    p_side = p_up
                elif row["side"] == "NO":
                    p_side = 1 - p_up
            orders.append(
                {
                    "id": row["slug"],
                    "sym": row["symbol"],
                    "side": row["side"],
                    "start": int(row["start_epoch"]) * 1000,
                    "end": int(row["end_epoch"]) * 1000,
                    "created": _millis(row["created_at"]),
                    "decisionTs": decision.get("ts") or _millis(row["created_at"]),
                    "status": row["status"],
                    "req": row["requested_usdc"],
                    "max": row["max_price"],
                    "feeRate": row["fee_rate"],
                    "fill": row["filled_usdc"],
                    "shares": row["filled_shares"],
                    "price": row["avg_fill_price"],
                    "won": row["won"],
                    "pnl": row["realized_pnl_usdc"],
                    "settled": _millis(row["settled_at"]),
                    "redeem": row["redeem_status"],
                    "pUp": p_up,
                    "pSide": p_side,
                    "ev": decision.get("ev"),
                    "action": decision.get("action"),
                    "skip": decision.get("skip"),
                    "version": payload.get("strategy_variant") or "unknown",
                    "model": payload.get("model_version"),
                    "trainEnd": payload.get("model_train_end"),
                }
            )

    if readonly_conn is not None:
        readonly_conn.close()

    profile = str(getattr(runner, "inplay_profile", "universal"))
    inplay_takers = []
    for row in _rows(
        runner.store.conn,
        """
        SELECT slug, symbol, start_epoch, end_epoch, triggered_at, module, lead_side,
               p_final, expected_ev, snipe_side, snipe_shares, snipe_stake_usdc,
               snipe_avg_price, fee_rate, snipe_won, snipe_pnl, settled_at, payload_json
        FROM inplay_shadow_trades WHERE start_epoch >= ? ORDER BY triggered_at
        """,
        cutoff,
    ):
        extra = _payload(row)
        inplay_takers.append(
            {
                **row,
                "profile": extra.get("profile") or profile,
                "openRef": extra.get("open_ref"),
                "effectivePx": extra.get("live_eff_px"),
                "referencePx": extra.get("reference_px"),
            }
        )

    makers = []
    for row in _rows(
        runner.store.conn,
        """
        SELECT slug, tier, symbol, start_epoch, end_epoch, placed_at, secs_left, side,
               p_fair, best_bid, best_ask, limit_price, shares, stake_usdc, fee_rate,
               touched, strict_filled, filled_at, min_seen_ask, won, pnl_strict_usdc,
               pnl_touch_usdc, settled_at, cancelled, cancel_reason, salvaged,
               pnl_rescued_usdc, payload_json
        FROM inplay_maker_shadow WHERE start_epoch >= ? ORDER BY placed_at, tier
        """,
        cutoff,
    ):
        extra = _payload(row)
        makers.append(
            {
                **row,
                "profile": extra.get("profile") or profile,
                "openRef": extra.get("open_ref"),
                "effectivePx": extra.get("live_eff_px"),
                "pMin": extra.get("p_min"),
                "discount": extra.get("discount"),
            }
        )

    now = datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")
    return _finite(
        {
            "meta": {
                "source": "当前 FastAPI 服务 · live.sqlite3 + paper.sqlite3",
                "exportedAt": now,
                "days": int(days),
                "decisionCount": len(decisions),
                "note": "价格线为每个5分钟窗口的最终决策快照；非逐秒行情回放。",
                "versionNote": (
                    "PreOpen 使用 strategy_variant + model_version；"
                    "InPlay 使用 Profile，不虚构语义版本号。"
                ),
            },
            "orders": orders,
            "decisions": decisions,
            "shadows": shadows,
            "inplayTakers": inplay_takers,
            "makers": makers,
        }
    )
