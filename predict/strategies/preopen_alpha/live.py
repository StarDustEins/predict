"""Controlled real-money live trader for ``preopen-alpha-5m`` (v7.1-Clean).

Reuses the exact v7.1-Clean live feeds, auto gap-healing, dust-filtered microprice prior,
dual L1 opposition guard, ETH cross-BTC damping, and early-window confirmation curve from
``PreOpenPaperRunner``, while layering institutional real-money execution safeguards:

1. Explicit safety flags: requires ``--execute --yes`` for live order submission.
   Provides ``--check`` (account/balance/approvals) and ``--probe`` (read-only feed test).
2. Durable SQLite live order ledger (``live.sqlite3``) with ``PRIMARY KEY (slug)`` and atomic
   ``BEGIN IMMEDIATE`` pre-insert (``status='submitting'``) BEFORE any HTTP call to guarantee
   strict idempotency across crashes or restarts.
3. Hard risk guardrails:
   - Dynamic stake anchored at 10u, clamped to ``[4u, 22u]`` and hard ``--max-order-usdc`` cap
   - FAK limit-protected market buys (``max_price = decision.fill.limit_price``)
   - UTC daily realized loss circuit breaker (default ``50.0u``)
   - Live pre-order USDC collateral balance verification + cash reserve
   - Immediate halt on ``unknown_after_error`` or 3 consecutive execution errors
4. Thread-safe serialized ``Trader`` access via ``asyncio.Lock`` + ``asyncio.to_thread`` so
   WebSocket loops never block, plus optional gasless auto-redemption via Polymarket Relayer.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import math
import sqlite3
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from ...core.account import trading_approvals_state
from ...core.clients import create_secure_client
from ...core.config import load_settings
from ...core.notify import fmt_bjt, format_live_halt_msg, format_live_redeem_msg
from ...core.trading import Trader
from .execution import polymarket_fee
from .paper import (
    LOG,
    MarketMeta,
    PreOpenPaperRunner,
    _append_jsonl,
    _utc_iso,
)
from .strategy import PreOpenDecision

DEFAULT_LIVE_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "preopen_live"

_SAFE_REJECT_SUBSTRINGS = (
    "no orders found to match",
    "order couldn't be fully filled",
    "fak_not_filled",
    "fok_not_filled",
    "market is not yet ready",
    "not enough balance",
    "min size",
)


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
        self.conn = sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None)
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
    ) -> None:
        """Atomically reserve ``slug`` as ``submitting`` BEFORE sending any HTTP order."""
        now = _utc_iso()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            uncertain = self.conn.execute(
                "SELECT count(*) FROM live_orders "
                "WHERE status IN ('submitting', 'unknown_after_error')"
            ).fetchone()[0]
            if uncertain > 0:
                raise RuntimeError(f"存在 {uncertain} 笔未决/异常订单，禁止继续下单")
            exists = self.conn.execute(
                "SELECT 1 FROM live_orders WHERE slug = ?", (slug,)
            ).fetchone()
            if exists is not None:
                raise RuntimeError(f"市场 {slug} 已有实盘订单记录（幂等保护）")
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
        }

    def close(self) -> None:
        self.conn.close()


class LiveOrderExecutor:
    """Controlled real-money Polymarket FAK order executor with hard risk guardrails."""

    def __init__(
        self,
        *,
        trader: Trader,
        ledger: LiveOrderStore,
        wallet_address: str | None = None,
        has_relayer: bool = False,
        max_order_usdc: float = 22.0,
        daily_loss_limit_usdc: float = 50.0,
        min_cash_reserve_usdc: float = 2.0,
        max_consecutive_errors: int = 3,
        order_type: str = "FAK",
    ) -> None:
        if max_order_usdc <= 0.0:
            raise ValueError("max_order_usdc 必须 > 0")
        if daily_loss_limit_usdc < 0.0:
            raise ValueError("daily_loss_limit_usdc 不能为负数")
        if order_type not in ("FAK", "FOK"):
            raise ValueError(f"不支持的 order_type: {order_type}")
        self.trader = trader
        self.ledger = ledger
        self.wallet_address = wallet_address
        self.has_relayer = has_relayer
        self.max_order_usdc = float(max_order_usdc)
        self.daily_loss_limit_usdc = float(daily_loss_limit_usdc)
        self.min_cash_reserve_usdc = float(min_cash_reserve_usdc)
        self.max_consecutive_errors = max(int(max_consecutive_errors), 1)
        self.order_type = order_type

        self._lock = asyncio.Lock()
        self.collateral_usdc: float | None = None
        self.collateral_updated_ms: int = 0
        self.consecutive_errors: int = 0
        self.hard_halted: bool = False
        self.hard_halt_reason: str | None = None
        self.last_order_status: str = "初始化"

        uncertain = self.ledger.uncertain_orders()
        if uncertain:
            self.hard_halted = True
            self.hard_halt_reason = (
                f"启动核验发现 {len(uncertain)} 笔未决/异常订单({uncertain[0]['slug']})，需人工核对"
            )

    def _read_collateral_sync(self) -> float:
        ba = self.trader.client.get_balance_allowance(asset_type="COLLATERAL")
        return float(Decimal(ba.balance) / Decimal(1_000_000))

    async def refresh_collateral(self) -> float:
        async with self._lock:
            bal = await asyncio.to_thread(self._read_collateral_sync)
        self.collateral_usdc = round(bal, 4)
        self.collateral_updated_ms = int(time.time() * 1000)
        return self.collateral_usdc

    def risk_check(self) -> tuple[bool, str | None]:
        """Return ``(allowed, block_reason)`` enforcing hard halt & UTC daily loss limit."""
        if self.hard_halted:
            return False, self.hard_halt_reason or "风控硬停机"
        if self.daily_loss_limit_usdc > 0.0:
            day_pnl = self.ledger.daily_realized_pnl()
            if day_pnl <= -self.daily_loss_limit_usdc:
                return (
                    False,
                    f"日内亏损熔断(UTC今日PnL={day_pnl:+.2f}u <= "
                    f"-{self.daily_loss_limit_usdc:.2f}u)",
                )
        return True, None

    def available_cash_for_sizing(self) -> float:
        if self.collateral_usdc is None:
            return 0.0
        return max(0.0, self.collateral_usdc - self.min_cash_reserve_usdc)

    async def submit_decision(
        self,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
    ) -> dict[str, Any]:
        """Submit a real limit-protected FAK buy order for a confirmed ``PreOpenDecision``."""
        ok, block_reason = self.risk_check()
        if not ok:
            return {"executed": False, "status": "blocked", "reason": block_reason}

        if self.ledger.has_order(meta.slug):
            return {"executed": False, "status": "duplicate", "reason": "该市场已下单(幂等保护)"}

        stake_f = min(float(decision.fill.amount_usdc), self.max_order_usdc)
        stake_f = math.floor((stake_f + 1e-12) * 100.0) / 100.0
        if stake_f < 1.0:
            return {
                "executed": False,
                "status": "blocked",
                "reason": f"下单金额过小({stake_f:.2f}u)",
            }

        max_px_f = min(max(round(float(decision.fill.limit_price), 2), 0.01), 0.99)
        token_id = meta.up_token if decision.side == "YES" else meta.down_token
        stake_dec = Decimal(f"{stake_f:.2f}")
        max_px_dec = Decimal(f"{max_px_f:.2f}")

        async with self._lock:
            # Re-verify risk + fresh USDC collateral inside serialized lock
            ok, block_reason = self.risk_check()
            if not ok:
                return {"executed": False, "status": "blocked", "reason": block_reason}

            try:
                bal = await asyncio.to_thread(self._read_collateral_sync)
                self.collateral_usdc = round(bal, 4)
                self.collateral_updated_ms = int(time.time() * 1000)
            except Exception as exc:
                self.consecutive_errors += 1
                if self.consecutive_errors >= self.max_consecutive_errors:
                    self.hard_halted = True
                    self.hard_halt_reason = f"连续{self.consecutive_errors}次余额查询失败: {exc}"
                return {
                    "executed": False,
                    "status": "balance_error",
                    "reason": f"余额读取失败:{type(exc).__name__}",
                }

            usable = bal - self.min_cash_reserve_usdc
            if usable < stake_f:
                if usable >= max(meta.min_shares * decision.ask, 4.0):
                    stake_f = math.floor((usable + 1e-12) * 100.0) / 100.0
                    stake_dec = Decimal(f"{stake_f:.2f}")
                else:
                    return {
                        "executed": False,
                        "status": "insufficient_balance",
                        "reason": (
                            f"可用USDC不足(余额={bal:.2f}u,"
                            f"需={stake_f:.2f}u+保留{self.min_cash_reserve_usdc:.1f}u)"
                        ),
                    }

            # Durable pre-insert BEFORE HTTP placement
            try:
                self.ledger.begin_order(
                    slug=meta.slug,
                    symbol=meta.symbol,
                    condition_id=meta.condition_id,
                    token_id=token_id,
                    side=decision.side,
                    start_epoch=meta.start_epoch,
                    end_epoch=meta.end_epoch,
                    requested_usdc=stake_f,
                    max_price=max_px_f,
                    fee_rate=meta.fee_rate,
                )
            except Exception as exc:
                return {"executed": False, "status": "ledger_blocked", "reason": str(exc)}

            # Execute real FAK market buy
            try:
                result = await asyncio.to_thread(
                    self.trader.place_market,
                    asset_id=token_id,
                    side="BUY",
                    amount=stake_dec,
                    order_type=self.order_type,  # type: ignore[arg-type]
                    max_price=max_px_dec,
                )
            except Exception as exc:
                err_s = str(exc)
                err_low = err_s.lower()
                is_safe_reject = any(k in err_low for k in _SAFE_REJECT_SUBSTRINGS)
                status = "rejected" if is_safe_reject else "unknown_after_error"
                self.ledger.finish_order(
                    meta.slug,
                    status=status,
                    response={"error": err_s, "type": type(exc).__name__},
                )
                if not is_safe_reject:
                    self.consecutive_errors += 1
                    self.hard_halted = True
                    self.hard_halt_reason = (
                        f"下单异常状态未知({meta.slug}): {type(exc).__name__}: {err_s[:160]}"
                    )
                self.last_order_status = f"{meta.slug} {status}: {type(exc).__name__}"
                return {
                    "executed": False,
                    "status": status,
                    "reason": f"实盘下单{status}:{type(exc).__name__}",
                    "error": err_s[:200],
                }

            accepted = bool(getattr(result, "ok", False))
            making = float(getattr(result, "making_amount", Decimal("0")) or 0)
            taking = float(getattr(result, "taking_amount", Decimal("0")) or 0)
            order_id = str(getattr(result, "order_id", "") or "") or None
            order_st = str(getattr(result, "status", "") or "")
            trade_ids = [str(x) for x in getattr(result, "trade_ids", ())]
            tx_hashes = [str(x) for x in getattr(result, "transactions_hashes", ())]
            code = str(getattr(result, "code", "") or "")
            message = str(getattr(result, "message", "") or "")

            filled = accepted and order_st == "matched" and making > 0.0 and taking > 0.0
            if filled:
                status = "filled" if making >= stake_f * 0.90 else "partial"
                avg_px = round(making / taking, 5)
            elif accepted:
                status = "accepted_no_fill"
                avg_px = None
            else:
                status = "rejected"
                avg_px = None

            resp_dict = {
                "ok": accepted,
                "status": order_st,
                "code": code,
                "message": message,
                "making_amount": making,
                "taking_amount": taking,
                "trade_ids": trade_ids,
                "transactions_hashes": tx_hashes,
            }
            self.ledger.finish_order(
                meta.slug,
                status=status,
                order_id=order_id,
                filled_usdc=round(making, 6) if filled else None,
                filled_shares=round(taking, 6) if filled else None,
                avg_fill_price=avg_px,
                trade_ids=trade_ids,
                tx_hashes=tx_hashes,
                response=resp_dict,
            )

            # Refresh collateral best-effort right after order
            try:
                bal_after = await asyncio.to_thread(self._read_collateral_sync)
                self.collateral_usdc = round(bal_after, 4)
                self.collateral_updated_ms = int(time.time() * 1000)
            except Exception:
                pass

            self.consecutive_errors = 0
            self.last_order_status = (
                f"{meta.slug} {status} {making:.2f}u/{taking:.2f}sh@{avg_px:.3f}"
                if filled and avg_px is not None
                else f"{meta.slug} {status} ({message or code or order_st})"
            )
            return {
                "executed": filled,
                "status": status,
                "order_id": order_id,
                "requested_usdc": stake_f,
                "max_price": max_px_f,
                "filled_usdc": round(making, 6) if filled else 0.0,
                "filled_shares": round(taking, 6) if filled else 0.0,
                "avg_fill_price": avg_px,
                "trade_ids": trade_ids,
                "tx_hashes": tx_hashes,
                "reason": message or code or status,
            }

    async def redeem_winning_position(self, *, slug: str, condition_id: str) -> bool:
        if not self.has_relayer:
            self.ledger.update_redemption(slug, status="skipped")
            return False
        async with self._lock:
            try:

                def _do_redeem() -> str | None:
                    handle = self.trader.redeem(condition_id=condition_id)
                    outcome = handle.wait()
                    txh = getattr(outcome, "transaction_hash", None) or getattr(
                        handle, "transaction_hash", None
                    )
                    return str(txh) if txh else None

                tx_hash = await asyncio.to_thread(_do_redeem)
                self.ledger.update_redemption(slug, status="redeemed", tx_hash=tx_hash)
                try:
                    bal = await asyncio.to_thread(self._read_collateral_sync)
                    self.collateral_usdc = round(bal, 4)
                    self.collateral_updated_ms = int(time.time() * 1000)
                except Exception:
                    pass
                LOG.info(
                    "[LIVE REDEEM] %s 赎回成功 tx=%s 余额=%.2fu",
                    slug,
                    tx_hash,
                    self.collateral_usdc or 0.0,
                )
                return True
            except Exception as exc:
                LOG.warning("[LIVE REDEEM] %s 赎回失败(稍后重试): %s", slug, exc)
                self.ledger.update_redemption(slug, status="retry")
                return False


class PreOpenLiveRunner(PreOpenPaperRunner):
    """Real-money live runner inheriting all v7.1-Clean feeds, gap-healing, and signals."""

    def __init__(
        self,
        *,
        executor: LiveOrderExecutor | None,
        live_mode: bool,
        auto_redeem: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.executor = executor
        self.live_mode = bool(live_mode and executor is not None)
        self.auto_redeem = bool(auto_redeem)
        self.orders_jsonl = self.data_dir / "live_orders.jsonl"

    def _log_tag(self) -> str:
        return "LIVE" if self.live_mode else "PROBE"

    def _notify_collateral_usdc(self) -> float | None:
        if self.live_mode and self.executor is not None:
            return self.executor.collateral_usdc
        return None

    def _startup_telegram_text(self) -> str:
        if not self.live_mode or self.executor is None:
            return super()._startup_telegram_text()
        bal = (
            f"{self.executor.collateral_usdc:.2f}u"
            if self.executor.collateral_usdc is not None
            else "刷新中"
        )
        return (
            f"🚀 [PreOpen LIVE 实盘启动]\n"
            f"时间：{fmt_bjt()} (+08:00)\n"
            f"标的：{','.join(self.symbols)} | 钱包 {_mask_address(self.executor.wallet_address)}\n"
            f"决策：v7.1-Clean {self.executor.order_type} "
            f"(单笔上限 {self.executor.max_order_usdc:.0f}u / "
            f"日亏熔断 {self.executor.daily_loss_limit_usdc:.0f}u / "
            f"跳过推送={self.telegram_include_skips})\n"
            f"结果：实盘运行中 | 可用余额 {bal} | 自动赎回={self.auto_redeem}"
        )

    def _available_cash(self) -> float:
        if self.live_mode and self.executor is not None:
            return self.executor.available_cash_for_sizing()
        return super()._available_cash()

    def _can_submit_new_order(self) -> tuple[bool, str | None]:
        if not self.live_mode or self.executor is None:
            return False, "只读探针模式(未开启--execute)"
        return self.executor.risk_check()

    async def _on_confirmed_decision(
        self,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
        row: dict[str, Any],
        payload: dict[str, Any],
        scans: int,
    ) -> None:
        if not self.live_mode or self.executor is None:
            row["action"] = "SKIP"
            row["skip_reason"] = "只读探针模式(未开启--execute)"
            payload["live_execution"] = {"executed": False, "status": "probe_only"}
            return

        was_halted = self.executor.hard_halted
        exec_res = await self.executor.submit_decision(meta=meta, decision=decision)
        payload["live_execution"] = exec_res
        _append_jsonl(
            self.orders_jsonl,
            {
                "ts": _utc_iso(),
                "slug": meta.slug,
                "symbol": meta.symbol,
                "side": decision.side,
                "scans": scans,
                "secs_before_open": row["secs_before_open"],
                "expected_ev": decision.fill.expected_ev,
                "stake_mult": decision.stake_mult,
                **exec_res,
            },
        )

        if exec_res.get("executed"):
            row["action"] = "TRADE"
            row["avg_fill_price"] = exec_res.get("avg_fill_price") or row["avg_fill_price"]
            row["shares"] = exec_res.get("filled_shares") or row["shares"]
            row["stake_usdc"] = exec_res.get("filled_usdc") or row["stake_usdc"]
            LOG.info(
                "[LIVE FILL  ] %s | side=%s spent=%.2fu shares=%.2f "
                "avg=%.4f lim=%.2f order=%s bal=%.2fu",
                meta.slug,
                decision.side,
                float(exec_res.get("filled_usdc") or 0.0),
                float(exec_res.get("filled_shares") or 0.0),
                float(exec_res.get("avg_fill_price") or 0.0),
                float(exec_res.get("max_price") or 0.0),
                str(exec_res.get("order_id") or "")[:16],
                float(self.executor.collateral_usdc or 0.0),
            )
        else:
            row["action"] = "SKIP"
            row["skip_reason"] = f"实盘未成交:{exec_res.get('status')}({exec_res.get('reason')})"
            LOG.warning(
                "[LIVE NOFILL] %s | side=%s req=%.2fu lim=%.2f -> %s",
                meta.slug,
                decision.side,
                float(decision.fill.amount_usdc),
                float(decision.fill.limit_price),
                row["skip_reason"],
            )
        if not was_halted and self.executor.hard_halted and self.notifier.enabled:
            self.notifier.enqueue(
                format_live_halt_msg(
                    reason=str(self.executor.hard_halt_reason or "unknown"),
                    collateral_usdc=self.executor.collateral_usdc,
                )
            )

    async def _on_settled_trade(
        self,
        *,
        item: dict[str, Any],
        up_won: bool,
        is_win: bool,
        pnl_usdc: float,
    ) -> float | None:
        if not self.live_mode or self.executor is None:
            return None
        slug = str(item["slug"])
        ord_row = self.executor.ledger.get_order(slug)
        if ord_row is None or ord_row["status"] not in ("filled", "partial"):
            return None

        filled_usdc = float(ord_row["filled_usdc"] or 0.0)
        filled_shares = float(ord_row["filled_shares"] or 0.0)
        avg_px = float(ord_row["avg_fill_price"] or (filled_usdc / max(filled_shares, 1e-9)))
        fee_rate = float(ord_row["fee_rate"])
        if is_win:
            est_fee = filled_shares * polymarket_fee(avg_px, fee_rate)
            real_pnl = round((filled_shares - est_fee) - filled_usdc, 4)
        else:
            real_pnl = round(-filled_usdc, 4)

        self.executor.ledger.settle_order(
            slug,
            up_won=up_won,
            is_win=is_win,
            realized_pnl_usdc=real_pnl,
        )
        day_pnl = self.executor.ledger.daily_realized_pnl()
        LOG.info(
            "[LIVE SETTLE] %s | %s | spent=%.2fu sh=%.2f -> real_pnl=%+.3fu | UTC今日=%+.3fu",
            slug,
            "WIN" if is_win else "LOSS",
            filled_usdc,
            filled_shares,
            real_pnl,
            day_pnl,
        )
        return real_pnl

    async def account_refresh_loop(self) -> None:
        if self.executor is None:
            return
        while not self._stop_event.is_set():
            try:
                await self.executor.refresh_collateral()
            except Exception as exc:
                LOG.warning("刷新钱包 USDC 余额失败: %s", exc)
            await asyncio.sleep(15.0)

    async def redeem_loop(self) -> None:
        if self.executor is None or not self.auto_redeem:
            return
        while not self._stop_event.is_set():
            try:
                pending = self.executor.ledger.pending_redemptions(int(time.time()))
                for item in pending:
                    if self._stop_event.is_set():
                        break
                    slug = str(item["slug"])
                    ok = await self.executor.redeem_winning_position(
                        slug=slug,
                        condition_id=str(item["condition_id"]),
                    )
                    if ok and self.notifier.enabled:
                        ord_row = self.executor.ledger.get_order(slug) or {}
                        self.notifier.enqueue(
                            format_live_redeem_msg(
                                slug=slug,
                                symbol=str(item.get("symbol") or ord_row.get("symbol") or ""),
                                tx_hash=ord_row.get("redeem_tx_hash"),
                                collateral_usdc=self.executor.collateral_usdc,
                            )
                        )
                    await asyncio.sleep(2.0)
            except Exception:
                LOG.exception("自动赎回循环发生异常，45秒后重试")
            await asyncio.sleep(45.0)

    def _extra_background_tasks(self, http: httpx.AsyncClient) -> list[asyncio.Task[Any]]:
        _ = http
        tasks: list[asyncio.Task[Any]] = []
        if self.live_mode and self.executor is not None:
            tasks.append(asyncio.create_task(self.account_refresh_loop(), name="account_refresh"))
            if self.auto_redeem:
                tasks.append(asyncio.create_task(self.redeem_loop(), name="auto_redeem"))
        return tasks

    def _extra_status_fields(self) -> dict[str, Any]:
        if not self.live_mode or self.executor is None:
            return {"mode": "live_probe_readonly"}
        now_ms = int(time.time() * 1000)
        ok, block_reason = self.executor.risk_check()
        led_sum = self.executor.ledger.summary()
        return {
            "mode": "real_live",
            "wallet": _mask_address(self.executor.wallet_address),
            "order_type": self.executor.order_type,
            "has_relayer": self.executor.has_relayer,
            "auto_redeem": self.auto_redeem,
            "collateral_usdc": self.executor.collateral_usdc,
            "collateral_age_ms": (
                (now_ms - self.executor.collateral_updated_ms)
                if self.executor.collateral_updated_ms
                else None
            ),
            "daily_loss_limit_usdc": self.executor.daily_loss_limit_usdc,
            "min_cash_reserve_usdc": self.executor.min_cash_reserve_usdc,
            "risk_allowed": ok,
            "risk_block_reason": block_reason,
            "hard_halted": self.executor.hard_halted,
            "hard_halt_reason": self.executor.hard_halt_reason,
            "consecutive_errors": self.executor.consecutive_errors,
            "last_order_status": self.executor.last_order_status,
            "live_summary": led_sum,
        }


def run_account_check(env_file: Path | None) -> int:
    """Verify wallet credentials, USDC collateral balance, approvals, and open orders."""
    settings = load_settings(env_file)
    if not settings.can_trade:
        print(
            "账户核验失败: 缺少 POLYMARKET_PRIVATE_KEY 或 POLYMARKET_DEPOSIT_WALLET",
            file=sys.stderr,
        )
        return 1
    with create_secure_client(settings) as client:
        ba = client.get_balance_allowance(asset_type="COLLATERAL")
        usdc = Decimal(ba.balance) / Decimal(1_000_000)
        approvals = trading_approvals_state(client)
        open_orders = list(client.list_open_orders().iter_items())
        out = {
            "ok": True,
            "wallet": _mask_address(settings.deposit_wallet),
            "collateral_usdc": round(float(usdc), 4),
            "approvals": str(approvals),
            "has_relayer": settings.has_relayer,
            "open_orders": len(open_orders),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def print_live_report(data_dir: Path) -> None:
    db_path = data_dir / "live.sqlite3"
    if not db_path.exists():
        print(f"未找到实盘订单账本: {db_path}")
        return
    store = LiveOrderStore(db_path)
    summary = store.summary()
    uncertain = store.uncertain_orders()
    store.close()
    print(f"=== preopen-alpha-5m (v7.1-Clean) 实盘账本报告 ({db_path}) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if uncertain:
        print(f"警告: 存在 {len(uncertain)} 笔未决/异常订单: {uncertain}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="ETH,BTC", help="逗号分隔标的，默认 ETH,BTC")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_LIVE_DATA_DIR, help="数据与账本目录"
    )
    parser.add_argument("--env-file", type=Path, default=None, help="Polymarket 凭证 .env 路径")
    parser.add_argument("--check", action="store_true", help="仅核验账户余额、授权与连接后退出")
    parser.add_argument(
        "--probe", action="store_true", help="只读行情探针模式（不连接签名钱包、不下单）"
    )
    parser.add_argument("--probe-secs", type=float, default=25.0, help="探针运行时长（秒）")
    parser.add_argument(
        "--execute", action="store_true", help="开启真实资金实盘下单（须配合 --yes）"
    )
    parser.add_argument("--yes", action="store_true", help="显式确认启动实盘下单")
    parser.add_argument(
        "--duration-hours", type=float, default=0.0, help="运行时长(小时)，0为24/7持续运行"
    )
    parser.add_argument("--stake", type=float, default=10.0, help="基准单笔金额(USDC，默认 10)")
    parser.add_argument(
        "--sizing-mode",
        choices=("dynamic", "fixed", "kelly"),
        default="dynamic",
        help="仓位模式: dynamic(10u基准动态)/fixed/kelly",
    )
    parser.add_argument(
        "--min-stake-mult", type=float, default=0.40, help="动态仓位最低倍数(默认0.40=4u)"
    )
    parser.add_argument(
        "--max-stake-mult", type=float, default=2.20, help="动态仓位最高倍数(默认2.20=22u)"
    )
    parser.add_argument(
        "--max-order-usdc", type=float, default=22.0, help="单笔硬上限(USDC，默认22)"
    )
    parser.add_argument(
        "--daily-loss-limit", type=float, default=50.0, help="UTC当日最大亏损熔断(USDC，默认50)"
    )
    parser.add_argument(
        "--min-cash-reserve", type=float, default=2.0, help="钱包保留最低USDC缓冲(默认2)"
    )
    parser.add_argument(
        "--order-type", choices=("FAK", "FOK"), default="FAK", help="市价限价保护类型(默认FAK)"
    )
    parser.add_argument("--min-ev", type=float, default=0.02, help="最低净期望 EV 门槛")
    parser.add_argument("--min-ask", type=float, default=0.25, help="最低允许买入 Ask 价格")
    parser.add_argument("--max-ask", type=float, default=0.66, help="最高允许买入 Ask 价格")
    parser.add_argument("--max-vol-shock", type=float, default=0.80, help="1h/7d波动冲击硬熔断上限")
    parser.add_argument(
        "--trigger-secs", type=float, default=45.0, help="开盘前开始扫描秒数(默认45)"
    )
    parser.add_argument(
        "--early-cutoff-secs", type=float, default=20.0, help="早段禁免等与置信衰减分界秒数(默认20)"
    )
    parser.add_argument("--min-secs", type=float, default=1.0, help="开盘前最小缓冲秒数(>=1.0)")
    parser.add_argument("--scan-interval", type=float, default=1.5, help="扫描间隔(秒)")
    parser.add_argument("--confirm-scans", type=int, default=2, help="连续确认次数")
    parser.add_argument("--instant-ev", type=float, default=0.045, help="晚段免等待强信号EV阈值")
    parser.add_argument("--no-auto-redeem", action="store_true", help="禁用盈利头寸自动赎回")
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="开启 Telegram 异步推送（从 --env-file / 环境变量 / .env 读取凭证）",
    )
    parser.add_argument(
        "--telegram-include-skips",
        action="store_true",
        help="Telegram 同时推送每个 SKIP 跳过决策（默认只推成交/拒单/结算/赎回/熔断）",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="可选日志文件路径")
    parser.add_argument("--report-only", action="store_true", help="只输出当前实盘账本报告")
    args = parser.parse_args(argv)

    if args.report_only:
        print_live_report(args.data_dir)
        return

    if args.check:
        sys.exit(run_account_check(args.env_file))

    if args.execute and not args.yes:
        print("安全拒绝: 实盘模式必须同时传入 --execute 与 --yes", file=sys.stderr)
        sys.exit(2)

    if not args.execute and not args.probe:
        print("请明确指定 --check、--probe 或 --execute --yes", file=sys.stderr)
        sys.exit(2)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.data_dir / "live.lock"
    lock_fh = lock_path.open("a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"实盘进程已在运行中（锁文件: {lock_path}）", file=sys.stderr)
        sys.exit(1)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
    )
    logging.Formatter.converter = time.gmtime
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    duration_hours = 0.0 if args.probe else args.duration_hours

    ledger: LiveOrderStore | None = None
    trader: Trader | None = None
    executor: LiveOrderExecutor | None = None
    try:
        if args.execute:
            settings = load_settings(args.env_file)
            if not settings.can_trade:
                raise RuntimeError("缺少 POLYMARKET_PRIVATE_KEY / POLYMARKET_DEPOSIT_WALLET")
            ledger = LiveOrderStore(args.data_dir / "live.sqlite3")
            trader = Trader(settings=settings)
            trader.__enter__()
            executor = LiveOrderExecutor(
                trader=trader,
                ledger=ledger,
                wallet_address=settings.deposit_wallet,
                has_relayer=settings.has_relayer,
                max_order_usdc=args.max_order_usdc,
                daily_loss_limit_usdc=args.daily_loss_limit,
                min_cash_reserve_usdc=args.min_cash_reserve,
                order_type=args.order_type,
            )
            init_bal = executor._read_collateral_sync()
            executor.collateral_usdc = round(init_bal, 4)
            executor.collateral_updated_ms = int(time.time() * 1000)
            LOG.info(
                "实盘钱包连接成功 | wallet=%s | collateral=%.2fu | relayer=%s | daily_stop=%.1fu",
                _mask_address(settings.deposit_wallet),
                init_bal,
                settings.has_relayer,
                args.daily_loss_limit,
            )
            if executor.hard_halted:
                LOG.error("实盘启动被风控阻断: %s", executor.hard_halt_reason)
                sys.exit(1)

        runner = PreOpenLiveRunner(
            executor=executor,
            live_mode=bool(args.execute),
            auto_redeem=not args.no_auto_redeem,
            symbols=symbols,
            data_dir=args.data_dir,
            duration_hours=duration_hours,
            stake_usdc=args.stake,
            sizing_mode=args.sizing_mode,
            min_stake_mult=args.min_stake_mult,
            max_stake_mult=args.max_stake_mult,
            max_order_usdc=args.max_order_usdc,
            min_ev=args.min_ev,
            min_ask=args.min_ask,
            max_ask=args.max_ask,
            max_vol_shock=args.max_vol_shock,
            trigger_secs=args.trigger_secs,
            early_confirm_cutoff_secs=args.early_cutoff_secs,
            min_secs_before_open=args.min_secs,
            scan_interval_secs=args.scan_interval,
            confirm_scans=args.confirm_scans,
            instant_ev=args.instant_ev,
            allow_contrarian=False,
            enable_telegram=bool(args.telegram and not args.probe),
            telegram_include_skips=bool(args.telegram_include_skips),
            telegram_env_file=args.env_file,
        )
        LOG.info(
            "启动 preopen-alpha-5m (v7.1-Clean) %s | symbols=%s | "
            "sizing=%s(base=%.1fu,[%.2fx,%.2fx],cap=%.1fu) | "
            "window=T-%.1fs~T-%.1fs (early=%.0fs) | vol_shock<=%.2f | "
            "order=%s | daily_stop=%.1fu | telegram=%s(skips=%s)",
            "实盘交易" if args.execute else "只读探针",
            ",".join(symbols),
            runner.sizing_mode,
            args.stake,
            args.min_stake_mult,
            args.max_stake_mult,
            args.max_order_usdc,
            args.trigger_secs,
            args.min_secs,
            args.early_cutoff_secs,
            args.max_vol_shock,
            args.order_type,
            args.daily_loss_limit,
            runner.notifier.enabled,
            args.telegram_include_skips,
        )

        async def _run_with_probe_timer() -> None:
            if args.probe:

                async def _stop_after() -> None:
                    await asyncio.sleep(args.probe_secs)
                    runner._stop_event.set()

                stopper = asyncio.create_task(_stop_after())
                try:
                    await runner.run()
                finally:
                    stopper.cancel()
            else:
                await runner.run()

        asyncio.run(_run_with_probe_timer())
    finally:
        if trader is not None:
            trader.__exit__(None, None, None)
        if ledger is not None:
            ledger.close()
        lock_fh.close()


if __name__ == "__main__":
    main()
