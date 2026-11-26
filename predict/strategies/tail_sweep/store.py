"""Crash-safe SQLite WAL ledger for Tail Certainty Sweep candidates, orders, and risk checks.

Directly follows Rust ``archive/twap-exec/runner/src/store.rs`` and ``preopen_alpha/live/``:
- WAL mode + ``synchronous=FULL``
- On startup/open, any stale ``submitting`` rows are marked ``unknown_after_error`` so
  crashed in-flight orders block new buys until reconciled
- Atomic ``BEGIN IMMEDIATE`` pre-insert BEFORE any HTTP ``post_order`` call
- Strict budget reservation (verified non-fills do not lock budget)
- Daily loss limit & consecutive loss cooldown
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ...core.util import BJT, utc_iso
from .config import TailSweepConfig
from .execution import status_reserves_budget
from .scanner import ScanResult, SweepCandidate


def _utc_iso(ts: float | None = None) -> str:
    return utc_iso(time.time() if ts is None else ts, microseconds=True)


def _bjt_day_start_epoch(now_ts: float) -> float:
    # Use UTC+8 midnight (matching Rust store.rs MYT/BJT midnight reset)
    bjt = datetime.fromtimestamp(now_ts, tz=BJT)
    return bjt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def make_ticket_id(slug: str, side: str) -> str:
    """Short deterministic human-friendly ticket ID (e.g. ``TS-4F8A2C``)."""
    digest = hashlib.sha256(f"{slug}:{side}".encode()).hexdigest()[:6].upper()
    return f"TS-{digest}"


class TailSweepStore:
    """Durable SQLite store for candidates, human confirmations, orders, and settlements."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self.conn = sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                ticket_id TEXT PRIMARY KEY,
                candidate_key TEXT UNIQUE NOT NULL,
                slug TEXT NOT NULL,
                event_slug TEXT NOT NULL,
                event_title TEXT NOT NULL,
                question TEXT NOT NULL,
                description TEXT NOT NULL,
                protocol_version TEXT NOT NULL,
                condition_id TEXT NOT NULL,
                side TEXT NOT NULL,
                outcome_label TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                end_date_iso TEXT NOT NULL,
                hours_to_expiry REAL NOT NULL,
                best_bid REAL NOT NULL,
                best_ask REAL NOT NULL,
                spread REAL NOT NULL,
                tick_size REAL NOT NULL,
                min_order_size REAL NOT NULL,
                neg_risk INTEGER NOT NULL,
                fee_rate REAL NOT NULL,
                fee_exponent INTEGER NOT NULL,
                fee_type TEXT,
                liquidity_usdc REAL NOT NULL,
                eligible_depth_usdc REAL NOT NULL,
                net_profit_per_share REAL NOT NULL,
                expected_net_roi REAL NOT NULL,
                annualized_apr REAL NOT NULL,
                suggested_limit_price TEXT NOT NULL,
                suggested_shares REAL NOT NULL,
                suggested_usdc REAL NOT NULL,
                category TEXT NOT NULL,
                category_label TEXT NOT NULL,
                resolution_source TEXT,
                matched_domain TEXT,
                uma_status TEXT,
                whitelist_reason TEXT NOT NULL,
                warnings_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                last_notified_ts REAL,
                last_notified_ask REAL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                candidate_key TEXT PRIMARY KEY,
                ticket_id TEXT NOT NULL,
                slug TEXT NOT NULL,
                event_slug TEXT NOT NULL,
                question TEXT NOT NULL,
                condition_id TEXT NOT NULL,
                side TEXT NOT NULL,
                outcome_label TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                protocol_version TEXT NOT NULL,
                order_mode TEXT NOT NULL,
                created_ts REAL NOT NULL,
                updated_ts REAL NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 1,
                requested_usdc REAL NOT NULL,
                requested_shares REAL NOT NULL,
                limit_price TEXT NOT NULL,
                fee_rate REAL NOT NULL,
                order_id TEXT,
                filled_usdc REAL,
                filled_shares REAL,
                avg_fill_price REAL,
                pnl_usdc REAL,
                won INTEGER,
                settled INTEGER NOT NULL DEFAULT 0,
                resolved_ts REAL,
                response_json TEXT
            );

            CREATE TABLE IF NOT EXISTS scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                duration_secs REAL NOT NULL,
                v1_events INTEGER NOT NULL,
                v2_events INTEGER NOT NULL,
                unique_markets INTEGER NOT NULL,
                clob_books_checked INTEGER NOT NULL,
                candidates_found INTEGER NOT NULL,
                funnel_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status, last_seen_at);
            CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status, settled);

            UPDATE orders SET status = 'unknown_after_error' WHERE status = 'submitting';
            """
        )

    # ------------------------------------------------------------------
    # Candidates & scan history
    # ------------------------------------------------------------------
    def record_scan(self, result: ScanResult) -> list[dict[str, Any]]:
        """Persist scan run metrics and upsert all verified candidates; returns stored rows."""
        self.conn.execute(
            """
            INSERT INTO scan_runs (
                scanned_at, duration_secs, v1_events, v2_events,
                unique_markets, clob_books_checked, candidates_found, funnel_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.scanned_at,
                result.duration_secs,
                result.v1_events,
                result.v2_events,
                result.unique_markets,
                result.clob_books_checked,
                len(result.candidates),
                json.dumps(result.funnel, ensure_ascii=False),
            ),
        )
        rows: list[dict[str, Any]] = []
        for cand in result.candidates:
            rows.append(self.upsert_candidate(cand))
        return rows

    def upsert_candidate(self, cand: SweepCandidate) -> dict[str, Any]:
        tid = make_ticket_id(cand.slug, cand.side)
        key = cand.candidate_key
        existing = self.conn.execute(
            "SELECT status, first_seen_at, last_notified_ts, last_notified_ask "
            "FROM candidates WHERE candidate_key = ?",
            (key,),
        ).fetchone()

        status = existing["status"] if existing else "pending"
        first_seen = existing["first_seen_at"] if existing else cand.scanned_at
        last_notified_ts = existing["last_notified_ts"] if existing else None
        last_notified_ask = existing["last_notified_ask"] if existing else None

        payload_json = json.dumps(cand.to_summary_dict(), ensure_ascii=False)
        warnings_json = json.dumps(list(cand.warnings), ensure_ascii=False)

        self.conn.execute(
            """
            INSERT INTO candidates (
                ticket_id, candidate_key, slug, event_slug, event_title, question, description,
                protocol_version, condition_id, side, outcome_label, asset_id, end_date_iso,
                hours_to_expiry, best_bid, best_ask, spread, tick_size, min_order_size, neg_risk,
                fee_rate, fee_exponent, fee_type, liquidity_usdc, eligible_depth_usdc,
                net_profit_per_share, expected_net_roi, annualized_apr, suggested_limit_price,
                suggested_shares, suggested_usdc, category, category_label, resolution_source,
                matched_domain, uma_status, whitelist_reason, warnings_json, status,
                first_seen_at, last_seen_at, last_notified_ts, last_notified_ask, payload_json
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?
            )
            ON CONFLICT(candidate_key) DO UPDATE SET
                event_title=excluded.event_title,
                question=excluded.question,
                description=excluded.description,
                protocol_version=excluded.protocol_version,
                hours_to_expiry=excluded.hours_to_expiry,
                best_bid=excluded.best_bid,
                best_ask=excluded.best_ask,
                spread=excluded.spread,
                tick_size=excluded.tick_size,
                min_order_size=excluded.min_order_size,
                fee_rate=excluded.fee_rate,
                fee_exponent=excluded.fee_exponent,
                liquidity_usdc=excluded.liquidity_usdc,
                eligible_depth_usdc=excluded.eligible_depth_usdc,
                net_profit_per_share=excluded.net_profit_per_share,
                expected_net_roi=excluded.expected_net_roi,
                annualized_apr=excluded.annualized_apr,
                suggested_limit_price=excluded.suggested_limit_price,
                suggested_shares=excluded.suggested_shares,
                suggested_usdc=excluded.suggested_usdc,
                uma_status=excluded.uma_status,
                warnings_json=excluded.warnings_json,
                last_seen_at=excluded.last_seen_at,
                payload_json=excluded.payload_json
            """,
            (
                tid,
                key,
                cand.slug,
                cand.event_slug,
                cand.event_title,
                cand.question,
                cand.description,
                cand.protocol_version,
                cand.condition_id,
                cand.side,
                cand.outcome_label,
                cand.asset_id,
                cand.end_date_iso,
                cand.hours_to_expiry,
                cand.best_bid,
                cand.best_ask,
                cand.spread,
                cand.tick_size,
                cand.min_order_size,
                int(cand.neg_risk),
                cand.fee_rate,
                cand.fee_exponent,
                cand.fee_type,
                cand.liquidity_usdc,
                cand.eligible_depth_usdc,
                cand.fill_plan.net_profit_per_share,
                cand.fill_plan.expected_net_roi,
                cand.fill_plan.annualized_apr,
                str(cand.fill_plan.limit_price),
                cand.fill_plan.shares,
                cand.fill_plan.amount_usdc,
                cand.category,
                cand.category_label,
                cand.resolution_source,
                cand.matched_domain,
                cand.uma_status,
                cand.whitelist_reason,
                warnings_json,
                status,
                first_seen,
                cand.scanned_at,
                last_notified_ts,
                last_notified_ask,
                payload_json,
            ),
        )
        row = self.get_candidate(tid)
        assert row is not None
        return row

    def get_candidate(self, ticket_or_slug: str) -> dict[str, Any] | None:
        key = ticket_or_slug.strip()
        row = self.conn.execute(
            """
            SELECT * FROM candidates
            WHERE upper(ticket_id) = upper(?)
               OR lower(slug) = lower(?)
               OR lower(candidate_key) = lower(?)
            ORDER BY last_seen_at DESC
            LIMIT 1
            """,
            (key, key, key),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_candidates(
        self,
        *,
        status: str | None = "pending",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if status:
            rows = self.conn.execute(
                """
                SELECT * FROM candidates
                WHERE status = ?
                ORDER BY annualized_apr DESC, net_profit_per_share DESC
                LIMIT ?
                """,
                (status, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM candidates
                ORDER BY last_seen_at DESC, annualized_apr DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_candidate_status(self, ticket_or_slug: str, status: str) -> bool:
        row = self.get_candidate(ticket_or_slug)
        if row is None:
            return False
        self.conn.execute(
            "UPDATE candidates SET status = ? WHERE ticket_id = ?",
            (status, row["ticket_id"]),
        )
        return True

    def should_notify(
        self,
        row: dict[str, Any],
        *,
        config: TailSweepConfig,
        now_ts: float | None = None,
    ) -> bool:
        """Throttle repeat alerts unless cooldown elapsed or best_ask shifted materially."""
        if row.get("status") != "pending":
            return False
        if self.has_active_order(row["candidate_key"]):
            return False
        now = time.time() if now_ts is None else now_ts
        last_ts = row.get("last_notified_ts")
        if last_ts is None:
            return True
        if now - float(last_ts) >= config.alert_cooldown_secs:
            return True
        last_ask = row.get("last_notified_ask")
        if last_ask is not None and abs(float(row["best_ask"]) - float(last_ask)) >= (
            config.alert_price_change_threshold - 1e-12
        ):
            return True
        return False

    def mark_notified(
        self, ticket_id: str, best_ask: float, *, now_ts: float | None = None
    ) -> None:
        now = time.time() if now_ts is None else now_ts
        self.conn.execute(
            "UPDATE candidates SET last_notified_ts = ?, last_notified_ask = ? WHERE ticket_id = ?",
            (now, best_ask, ticket_id),
        )

    # ------------------------------------------------------------------
    # Orders & crash-safe idempotency
    # ------------------------------------------------------------------
    def has_active_order(self, candidate_key: str) -> bool:
        row = self.conn.execute(
            "SELECT status FROM orders WHERE candidate_key = ?", (candidate_key,)
        ).fetchone()
        if row is None:
            return False
        return status_reserves_budget(str(row["status"]))

    def open_event_order_count(self, event_slug: str) -> int:
        """Count unsettled active/filled/uncertain orders in the same event (correlation cap)."""
        if not event_slug:
            return 0
        rows = self.conn.execute(
            "SELECT status FROM orders WHERE event_slug = ? AND settled = 0",
            (event_slug,),
        ).fetchall()
        return sum(1 for r in rows if status_reserves_budget(str(r["status"])))

    def begin_order(
        self,
        *,
        candidate_key: str,
        ticket_id: str,
        slug: str,
        event_slug: str,
        question: str,
        condition_id: str,
        side: str,
        outcome_label: str,
        asset_id: str,
        protocol_version: str,
        order_mode: str,
        requested_usdc: float,
        requested_shares: float,
        limit_price: str,
        fee_rate: float,
        now_ts: float | None = None,
    ) -> None:
        """Atomically persist ``submitting`` BEFORE any network order submission."""
        now = time.time() if now_ts is None else now_ts
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            uncertain = self.conn.execute(
                "SELECT count(*) FROM orders WHERE status IN ('submitting', 'unknown_after_error')"
            ).fetchone()[0]
            if uncertain > 0:
                raise RuntimeError(f"存在 {uncertain} 笔未决/异常订单，禁止继续下单")

            existing = self.conn.execute(
                "SELECT status, attempts FROM orders WHERE candidate_key = ?",
                (candidate_key,),
            ).fetchone()
            if existing is not None:
                st = str(existing["status"])
                attempts = int(existing["attempts"])
                if status_reserves_budget(st):
                    raise RuntimeError(f"盘口 {candidate_key} 已有订单记录({st})，触发幂等保护")
                if attempts >= 4:
                    raise RuntimeError(f"盘口 {candidate_key} 重试次数已达上限({attempts})")
                self.conn.execute(
                    """
                    UPDATE orders
                    SET status='submitting', attempts=attempts+1, updated_ts=?,
                        order_mode=?, requested_usdc=?, requested_shares=?,
                        limit_price=?, fee_rate=?, order_id=NULL,
                        filled_usdc=NULL, filled_shares=NULL, avg_fill_price=NULL,
                        response_json=NULL
                    WHERE candidate_key = ?
                    """,
                    (
                        now,
                        order_mode,
                        requested_usdc,
                        requested_shares,
                        limit_price,
                        fee_rate,
                        candidate_key,
                    ),
                )
            else:
                self.conn.execute(
                    """
                    INSERT INTO orders (
                        candidate_key, ticket_id, slug, event_slug, question, condition_id,
                        side, outcome_label, asset_id, protocol_version, order_mode,
                        created_ts, updated_ts, status, attempts,
                        requested_usdc, requested_shares, limit_price, fee_rate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'submitting', 1, ?, ?, ?, ?)
                    """,
                    (
                        candidate_key,
                        ticket_id,
                        slug,
                        event_slug,
                        question,
                        condition_id,
                        side,
                        outcome_label,
                        asset_id,
                        protocol_version,
                        order_mode,
                        now,
                        now,
                        requested_usdc,
                        requested_shares,
                        limit_price,
                        fee_rate,
                    ),
                )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def finish_order(
        self,
        *,
        candidate_key: str,
        status: str,
        order_id: str | None = None,
        filled_usdc: float | None = None,
        filled_shares: float | None = None,
        avg_fill_price: float | None = None,
        response: dict[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> None:
        now = time.time() if now_ts is None else now_ts
        self.conn.execute(
            """
            UPDATE orders
            SET status = ?,
                updated_ts = ?,
                order_id = COALESCE(?, order_id),
                filled_usdc = COALESCE(?, filled_usdc),
                filled_shares = COALESCE(?, filled_shares),
                avg_fill_price = COALESCE(?, avg_fill_price),
                response_json = ?
            WHERE candidate_key = ?
            """,
            (
                status,
                now,
                order_id,
                filled_usdc,
                filled_shares,
                avg_fill_price,
                json.dumps(response or {}, ensure_ascii=False),
                candidate_key,
            ),
        )
        if status in ("filled", "open_limit"):
            self.conn.execute(
                "UPDATE candidates SET status = 'executed' WHERE candidate_key = ?",
                (candidate_key,),
            )

    def open_exposure_usdc(self) -> float:
        """Total capital currently deployed or reserved in unsettled tail-sweep orders."""
        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(COALESCE(filled_usdc, requested_usdc)), 0.0) AS exp
            FROM orders
            WHERE settled = 0
              AND status IN ('filled', 'open_limit', 'submitting', 'unknown_after_error')
            """
        ).fetchone()
        return float(row["exp"]) if row is not None else 0.0

    def unsettled_orders(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM orders
            WHERE settled = 0 AND status IN ('filled', 'open_limit')
            ORDER BY created_ts ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_order(
        self,
        *,
        candidate_key: str,
        yes_won: bool,
        now_ts: float | None = None,
    ) -> float | None:
        """Record official settlement outcome and realized cash PnL."""
        row = self.conn.execute(
            "SELECT side, filled_usdc, requested_usdc, filled_shares, requested_shares, settled "
            "FROM orders WHERE candidate_key = ?",
            (candidate_key,),
        ).fetchone()
        if row is None or int(row["settled"]) == 1:
            return None
        cost = float(
            row["filled_usdc"] if row["filled_usdc"] is not None else row["requested_usdc"]
        )
        shares = float(
            row["filled_shares"] if row["filled_shares"] is not None else row["requested_shares"]
        )
        side_is_yes = str(row["side"]).upper() == "YES"
        won = side_is_yes == yes_won
        pnl = (shares - cost) if won else -cost
        now = time.time() if now_ts is None else now_ts
        self.conn.execute(
            """
            UPDATE orders
            SET settled = 1, won = ?, pnl_usdc = ?, resolved_ts = ?, updated_ts = ?
            WHERE candidate_key = ?
            """,
            (int(won), round(pnl, 4), now, now, candidate_key),
        )
        return round(pnl, 4)

    def risk_status(
        self,
        config: TailSweepConfig,
        *,
        now_ts: float | None = None,
    ) -> tuple[bool, str]:
        """Return ``(paused, reason)`` matching Rust ``store.rs::risk`` semantics."""
        now = time.time() if now_ts is None else now_ts
        uncertain = self.conn.execute(
            "SELECT count(*) FROM orders WHERE status IN ('submitting', 'unknown_after_error')"
        ).fetchone()[0]
        if uncertain > 0:
            return (True, f"存在 {uncertain} 笔在途/待核对订单，人工核查前暂停新单")

        midnight = _bjt_day_start_epoch(now)
        daily_loss = float(
            self.conn.execute(
                """
                SELECT COALESCE(SUM(-pnl_usdc), 0.0)
                FROM orders
                WHERE settled = 1 AND pnl_usdc < 0 AND resolved_ts >= ?
                """,
                (midnight,),
            ).fetchone()[0]
        )
        if config.daily_loss_limit_usdc > 0 and daily_loss >= config.daily_loss_limit_usdc:
            return (
                True,
                f"今日已确认亏损 {daily_loss:.2f}/{config.daily_loss_limit_usdc:.2f}u，"
                "次日 00:00 BJT 恢复",
            )

        if config.max_consecutive_losses > 0:
            recent = self.conn.execute(
                """
                SELECT pnl_usdc, resolved_ts FROM orders
                WHERE settled = 1
                ORDER BY resolved_ts DESC
                LIMIT ?
                """,
                (config.max_consecutive_losses,),
            ).fetchall()
            if (
                len(recent) == config.max_consecutive_losses
                and all(float(r["pnl_usdc"]) < 0.0 for r in recent)
                and (now - float(recent[0]["resolved_ts"])) < config.cooldown_secs
            ):
                return (
                    True,
                    f"连续 {config.max_consecutive_losses} 笔尾盘亏损，"
                    f"冷却 {config.cooldown_secs // 60} 分钟",
                )
        return (False, "")

    def summary(self) -> dict[str, Any]:
        ord_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_orders,
                COALESCE(SUM(CASE WHEN status IN ('filled', 'open_limit')
                    THEN 1 ELSE 0 END), 0) AS active_or_filled,
                COALESCE(SUM(CASE WHEN settled = 1 THEN 1 ELSE 0 END), 0) AS settled_count,
                COALESCE(SUM(CASE WHEN settled = 1 AND won = 1 THEN 1 ELSE 0 END), 0) AS wins,
                COALESCE(SUM(CASE WHEN settled = 1 AND won = 0 THEN 1 ELSE 0 END), 0) AS losses,
                COALESCE(SUM(CASE WHEN settled = 1 THEN pnl_usdc ELSE 0.0 END), 0.0)
                    AS realized_pnl_usdc,
                COALESCE(SUM(CASE WHEN settled = 0
                    AND status IN ('filled', 'open_limit', 'submitting', 'unknown_after_error')
                    THEN COALESCE(filled_usdc, requested_usdc) ELSE 0.0 END), 0.0)
                    AS open_exposure_usdc,
                COALESCE(SUM(CASE WHEN status IN ('submitting', 'unknown_after_error')
                    THEN 1 ELSE 0 END), 0) AS uncertain_count
            FROM orders
            """
        ).fetchone()
        pending_cands = self.conn.execute(
            "SELECT COUNT(*) FROM candidates WHERE status = 'pending'"
        ).fetchone()[0]
        last_scan = self.conn.execute("SELECT * FROM scan_runs ORDER BY id DESC LIMIT 1").fetchone()
        return {
            "pending_candidates": int(pending_cands),
            "total_orders": int(ord_row["total_orders"]),
            "active_or_filled": int(ord_row["active_or_filled"]),
            "settled_count": int(ord_row["settled_count"]),
            "wins": int(ord_row["wins"]),
            "losses": int(ord_row["losses"]),
            "realized_pnl_usdc": round(float(ord_row["realized_pnl_usdc"]), 4),
            "open_exposure_usdc": round(float(ord_row["open_exposure_usdc"]), 2),
            "uncertain_count": int(ord_row["uncertain_count"]),
            "last_scan": dict(last_scan) if last_scan is not None else None,
        }

    def list_orders(self, *, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM orders ORDER BY created_ts DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
