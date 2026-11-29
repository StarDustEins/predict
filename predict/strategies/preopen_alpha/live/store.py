"""Durable SQLite live order ledger with crash-safe idempotency."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ....core.util import utc_iso


def _utc_iso(ts: float | None = None) -> str:
    """Ledger timestamp with microsecond precision (ordering-sensitive)."""
    return utc_iso(ts, microseconds=True)

DEFAULT_LIVE_DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "preopen_live"


def _utc_day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=UTC).strftime("%Y-%m-%d")


def _mask_address(addr: str | None) -> str:
    if not addr:
        return "(none)"
    if len(addr) <= 12:
        return addr
    return f"{addr[:6]}...{addr[-4:]}"


class LiveOrderStore:
    """Durable SQLite ledger for real Polymarket CLOB orders, fills, PnL, and redemptions."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self.conn = sqlite3.connect(
            str(db_path), timeout=15.0, isolation_level=None, check_same_thread=False
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=FULL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS live_orders (
                slug TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                condition_id TEXT NOT NULL,
                token_id TEXT NOT NULL,
                side TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                end_epoch INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                requested_usdc REAL NOT NULL,
                max_price REAL NOT NULL,
                fee_rate REAL NOT NULL,
                order_id TEXT,
                filled_usdc REAL,
                filled_shares REAL,
                avg_fill_price REAL,
                trade_count INTEGER DEFAULT 0,
                trade_ids_json TEXT,
                tx_hashes_json TEXT,
                response_json TEXT,
                up_won INTEGER,
                won INTEGER,
                realized_pnl_usdc REAL,
                settled_at TEXT,
                settled_utc_day TEXT,
                redeem_status TEXT,
                redeem_attempts INTEGER DEFAULT 0,
                redeem_tx_hash TEXT,
                redeemed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_live_orders_status
                ON live_orders(status);
            CREATE INDEX IF NOT EXISTS idx_live_orders_settled_day
                ON live_orders(settled_utc_day, status);
            CREATE INDEX IF NOT EXISTS idx_live_orders_redeem
                ON live_orders(won, redeem_status, end_epoch);
            """
        )

    def has_order(self, slug: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM live_orders WHERE slug = ?", (slug,)).fetchone()
        return row is not None

    def get_order(self, slug: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM live_orders WHERE slug = ?", (slug,)).fetchone()
        return dict(row) if row is not None else None

    def uncertain_orders(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT slug, symbol, status, order_id, created_at, requested_usdc
            FROM live_orders
            WHERE status IN ('submitting', 'unknown_after_error')
            ORDER BY created_at ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def begin_order(
        self,
        *,
        slug: str,
        symbol: str,
        condition_id: str,
        token_id: str,
        side: str,
        start_epoch: int,
        end_epoch: int,
        requested_usdc: float,
        max_price: float,
        fee_rate: float,
        replace_no_fill: bool = False,
    ) -> None:
        """Atomically reserve ``slug`` as ``submitting`` BEFORE sending any HTTP order.

        ``replace_no_fill`` archives a confirmed miss so a 15-minute strategy can
        try again. A fill, a partial, or an uncertain row stays put.
        """
        now = _utc_iso()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            uncertain = self.conn.execute(
                "SELECT count(*) FROM live_orders "
                "WHERE status IN ('submitting', 'unknown_after_error')"
            ).fetchone()[0]
            if uncertain > 0:
                raise RuntimeError(f"存在 {uncertain} 笔未决/异常订单，禁止继续下单")
            existing = self.conn.execute(
                "SELECT status FROM live_orders WHERE slug = ?", (slug,)
            ).fetchone()
            if existing is not None:
                if not replace_no_fill or existing[0] not in ("rejected", "accepted_no_fill"):
                    raise RuntimeError(f"市场 {slug} 已有实盘订单记录（幂等保护）")
                literal = slug.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                taken = self.conn.execute(
                    "SELECT COUNT(*) FROM live_orders WHERE slug LIKE ? ESCAPE '\\'",
                    (f"{literal}#miss-%",),
                ).fetchone()[0]
                self.conn.execute(
                    "UPDATE live_orders SET slug = ? WHERE slug = ?",
                    (f"{slug}#miss-{int(taken) + 1}", slug),
                )
            self.conn.execute(
                """
                INSERT INTO live_orders (
                    slug, symbol, condition_id, token_id, side,
                    start_epoch, end_epoch, created_at, updated_at,
                    status, requested_usdc, max_price, fee_rate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'submitting', ?, ?, ?)
                """,
                (
                    slug,
                    symbol,
                    condition_id,
                    token_id,
                    side,
                    start_epoch,
                    end_epoch,
                    now,
                    now,
                    requested_usdc,
                    max_price,
                    fee_rate,
                ),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def finish_order(
        self,
        slug: str,
        *,
        status: str,
        order_id: str | None = None,
        filled_usdc: float | None = None,
        filled_shares: float | None = None,
        avg_fill_price: float | None = None,
        trade_ids: list[str] | None = None,
        tx_hashes: list[str] | None = None,
        response: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_iso()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                """
                UPDATE live_orders
                SET updated_at = ?,
                    status = ?,
                    order_id = ?,
                    filled_usdc = ?,
                    filled_shares = ?,
                    avg_fill_price = ?,
                    trade_count = ?,
                    trade_ids_json = ?,
                    tx_hashes_json = ?,
                    response_json = ?
                WHERE slug = ?
                """,
                (
                    now,
                    status,
                    order_id,
                    filled_usdc,
                    filled_shares,
                    avg_fill_price,
                    len(trade_ids or ()),
                    json.dumps(trade_ids or [], ensure_ascii=False),
                    json.dumps(tx_hashes or [], ensure_ascii=False),
                    json.dumps(response or {}, ensure_ascii=False),
                    slug,
                ),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def settle_order(
        self,
        slug: str,
        *,
        up_won: bool,
        is_win: bool,
        realized_pnl_usdc: float,
    ) -> None:
        now_ts = time.time()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                """
                UPDATE live_orders
                SET updated_at = ?,
                    up_won = ?,
                    won = ?,
                    realized_pnl_usdc = ?,
                    settled_at = ?,
                    settled_utc_day = ?
                WHERE slug = ? AND settled_at IS NULL
                """,
                (
                    _utc_iso(now_ts),
                    int(up_won),
                    int(is_win),
                    round(realized_pnl_usdc, 4),
                    _utc_iso(now_ts),
                    _utc_day(now_ts),
                    slug,
                ),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def daily_realized_pnl(self, utc_day: str | None = None) -> float:
        day = utc_day or _utc_day()
        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(realized_pnl_usdc), 0.0)
            FROM live_orders
            WHERE settled_utc_day = ?
              AND status IN ('filled', 'partial')
              AND realized_pnl_usdc IS NOT NULL
            """,
            (day,),
        ).fetchone()
        return float(row[0] or 0.0)

    def pending_redemptions(
        self, now_epoch: int, *, min_delay_secs: int = 90
    ) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT slug, symbol, condition_id, side, filled_shares, end_epoch, redeem_attempts
            FROM live_orders
            WHERE status IN ('filled', 'partial')
              AND won = 1
              AND (redeem_status IS NULL OR redeem_status = 'retry')
              AND redeem_attempts < 5
              AND end_epoch + ? <= ?
            ORDER BY end_epoch ASC
            """,
            (min_delay_secs, now_epoch),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_redemption(
        self,
        slug: str,
        *,
        status: str,
        tx_hash: str | None = None,
    ) -> None:
        now = _utc_iso()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            self.conn.execute(
                """
                UPDATE live_orders
                SET updated_at = ?,
                    redeem_status = ?,
                    redeem_attempts = redeem_attempts + 1,
                    redeem_tx_hash = COALESCE(?, redeem_tx_hash),
                    redeemed_at = CASE WHEN ? = 'redeemed' THEN ? ELSE redeemed_at END
                WHERE slug = ?
                """,
                (now, status, tx_hash, status, now, slug),
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def recent_orders(
        self, *, limit: int = 50, symbol: str | None = None
    ) -> list[dict[str, Any]]:
        """Most recent ledger rows (newest first) for API/status inspection."""
        sql = (
            "SELECT slug, symbol, side, status, requested_usdc, filled_usdc, filled_shares, "
            "avg_fill_price, fee_rate, won, realized_pnl_usdc, created_at, settled_at "
            "FROM live_orders"
        )
        params: list[Any] = []
        if symbol:
            sql += " WHERE symbol = ?"
            params.append(symbol.upper())
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        cols = (
            "slug", "symbol", "side", "status", "requested_usdc", "filled_usdc",
            "filled_shares", "avg_fill_price", "fee_rate", "won", "realized_pnl_usdc",
            "created_at", "settled_at",
        )
        return [dict(zip(cols, r, strict=True)) for r in rows]

    def summary(self) -> dict[str, Any]:
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM live_orders ORDER BY start_epoch ASC, symbol ASC"
            ).fetchall()
        ]
        counts: dict[str, int] = {}
        for r in rows:
            st = str(r["status"])
            counts[st] = counts.get(st, 0) + 1

        filled = [r for r in rows if r["status"] in ("filled", "partial")]
        settled = [r for r in filled if r["settled_at"] is not None]
        wins = sum(int(r["won"] or 0) for r in settled)
        total_spent = sum(float(r["filled_usdc"] or 0.0) for r in settled)
        total_pnl = sum(float(r["realized_pnl_usdc"] or 0.0) for r in settled)
        open_exposure = sum(
            float(r["filled_usdc"] or 0.0) for r in filled if r["settled_at"] is None
        )
        today = _utc_day()
        today_pnl = self.daily_realized_pnl(today)
        redeemed_cnt = sum(1 for r in filled if r["redeem_status"] == "redeemed")
        redeem_pending_cnt = sum(
            1 for r in filled if r["won"] == 1 and r["redeem_status"] not in ("redeemed", "skipped")
        )
        by_symbol_rows: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            sym_u = str(r.get("symbol") or "").upper()
            if sym_u:
                by_symbol_rows.setdefault(sym_u, []).append(r)

        by_symbol: dict[str, dict[str, Any]] = {}
        for sym_u, srows in by_symbol_rows.items():
            sfilled = [r for r in srows if r["status"] in ("filled", "partial")]
            ssettled = [r for r in sfilled if r["settled_at"] is not None]
            swins = sum(int(r["won"] or 0) for r in ssettled)
            sspent = sum(float(r["filled_usdc"] or 0.0) for r in ssettled)
            spnl = sum(float(r["realized_pnl_usdc"] or 0.0) for r in ssettled)
            sopen_exp = sum(
                float(r["filled_usdc"] or 0.0) for r in sfilled if r["settled_at"] is None
            )
            by_symbol[sym_u] = {
                "total_orders": len(srows),
                "filled_total": len(sfilled),
                "filled_settled": len(ssettled),
                "filled_open": len(sfilled) - len(ssettled),
                "open_exposure_usdc": round(sopen_exp, 4),
                "wins": swins,
                "losses": len(ssettled) - swins,
                "win_rate": round(swins / len(ssettled), 4) if ssettled else 0.0,
                "settled_spent_usdc": round(sspent, 4),
                "realized_pnl_usdc": round(spnl, 4),
                "roi": round(spnl / sspent, 4) if sspent > 0 else 0.0,
            }

        return {
            "total_orders": len(rows),
            "status_counts": counts,
            "filled_total": len(filled),
            "filled_settled": len(settled),
            "filled_open": len(filled) - len(settled),
            "open_exposure_usdc": round(open_exposure, 4),
            "wins": wins,
            "losses": len(settled) - wins,
            "win_rate": round(wins / len(settled), 4) if settled else 0.0,
            "settled_spent_usdc": round(total_spent, 4),
            "realized_pnl_usdc": round(total_pnl, 4),
            "roi": round(total_pnl / total_spent, 4) if total_spent > 0 else 0.0,
            "utc_day": today,
            "utc_daily_pnl_usdc": round(today_pnl, 4),
            "redeemed_count": redeemed_cnt,
            "redeem_pending_count": redeem_pending_cnt,
            "by_symbol": by_symbol,
        }

    def close(self) -> None:
        self.conn.close()


