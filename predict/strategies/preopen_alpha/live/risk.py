"""Shared-wallet risk views, order reservations, and reject classification."""

from __future__ import annotations

import fcntl
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ..execution import polymarket_fee
from .store import _utc_day

_SAFE_REJECT_SUBSTRINGS = (
    "no orders found to match",
    "order couldn't be fully filled",
    "fak_not_filled",
    "fok_not_filled",
    "market is not yet ready",
    "not enough balance",
    "min size",
)


class _SharedWalletRiskView:
    """Read settled orders from colocated live and portfolio ledgers (read-only)."""

    def __init__(self, ledger_path: Path, *, portfolio_db_paths: tuple[Path, ...] = ()) -> None:
        parent = ledger_path.parent
        self.root = parent.parent if parent.name in {"eth", "btc"} else parent
        self._portfolio_dbs: list[Path] = [Path(p) for p in portfolio_db_paths]

    def register_portfolio_db(self, db_path: Path) -> None:
        p = Path(db_path)
        if p not in self._portfolio_dbs:
            self._portfolio_dbs.append(p)

    def _portfolio_db_candidates(self) -> set[Path]:
        cands: set[Path] = set(self._portfolio_dbs)
        # data/live/reactive/live.sqlite3 -> sibling data/reactive_paper/reactive_paper.sqlite3
        sibling = self.root.parent.parent / "reactive_paper" / "reactive_paper.sqlite3"
        if sibling.exists():
            cands.add(sibling)
        return cands

    def _settled_orders(self) -> list[dict[str, Any]]:
        paths = {self.root / "live.sqlite3", *self.root.glob("*/live.sqlite3")}
        # A nested book such as data/live/reactive/live.sqlite3 must see the
        # colocated wallet ledger one directory up. The parent scan stays off
        # unless that parent file exists, so the flat data/live book is unchanged.
        parent_book = self.root.parent / "live.sqlite3"
        if parent_book.exists():
            paths.add(parent_book)
            paths.update(self.root.parent.glob("*/live.sqlite3"))
        by_key: dict[str, dict[str, Any]] = {}
        for path in sorted(paths):
            if not path.exists():
                continue
            try:
                conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1.0)
                try:
                    rows = conn.execute(
                        """
                        SELECT slug, symbol, side, won, realized_pnl_usdc,
                               settled_at, settled_utc_day
                        FROM live_orders
                        WHERE status IN ('filled', 'partial')
                          AND realized_pnl_usdc IS NOT NULL
                          AND settled_at IS NOT NULL
                        """
                    ).fetchall()
                finally:
                    conn.close()
            except sqlite3.Error:
                continue
            for slug, symbol, side, won, pnl, settled_at, settled_day in rows:
                try:
                    ts = datetime.fromisoformat(
                        str(settled_at).replace("Z", "+00:00")
                    ).timestamp()
                except (TypeError, ValueError):
                    continue
                by_key[str(slug)] = {
                    "slug": str(slug),
                    "symbol": str(symbol),
                    "side": str(side),
                    "won": int(won),
                    "pnl": float(pnl),
                    "settled_ts": float(ts),
                    "settled_utc_day": str(settled_day or _utc_day(ts)),
                }

        for pdb in sorted(self._portfolio_db_candidates()):
            if not pdb.exists():
                continue
            try:
                conn = sqlite3.connect(f"file:{pdb}?mode=ro", uri=True, timeout=1.0)
                try:
                    has_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='strategy_live_settlements'"
                    ).fetchone()
                    if not has_tbl:
                        continue
                    prows = conn.execute(
                        """
                        SELECT strategy_name, slug, symbol, net_pnl_usdc, settled_ts
                        FROM strategy_live_settlements
                        WHERE fills_count > 0
                          AND net_pnl_usdc IS NOT NULL
                          AND settled_ts IS NOT NULL
                        """
                    ).fetchall()
                finally:
                    conn.close()
            except sqlite3.Error:
                continue
            for strat_name, slug, symbol, pnl, settled_ts in prows:
                try:
                    ts = float(settled_ts)
                    pnl_f = float(pnl)
                except (TypeError, ValueError):
                    continue
                key = f"portfolio:{strat_name}:{slug}"
                by_key[key] = {
                    "slug": str(slug),
                    "symbol": str(symbol),
                    "side": "PORTFOLIO",
                    "won": 1 if pnl_f > 0.0 else 0,
                    "pnl": pnl_f,
                    "settled_ts": ts,
                    "settled_utc_day": _utc_day(ts),
                }
        return sorted(by_key.values(), key=lambda row: (row["settled_ts"], row["slug"]))

    @staticmethod
    def _drawdown(rows: list[dict[str, Any]], *, trail_secs: float, now_ts: float) -> float:
        """How far the trailing window sits below its own peak, in USDC.

        A day-long *max* drawdown only ever grows, so one losing cluster latches the
        breaker until UTC midnight: at $10 tickets a 25u peak-to-trough fall is about three
        net losses, which this book throws in its sleep, and a blocked trade can never heal
        the number that blocked it. A trailing window that forgets lets the brake heal.
        """
        cumulative = 0.0
        peak = 0.0
        deepest = 0.0
        for row in rows:
            if row["settled_ts"] < now_ts - trail_secs:
                cumulative = 0.0
                peak = 0.0
                continue
            cumulative += row["pnl"]
            peak = max(peak, cumulative)
            deepest = max(deepest, peak - cumulative)
        return deepest

    def metrics(self, now_ts: float | None = None) -> dict[str, Any]:
        now = time.time() if now_ts is None else float(now_ts)
        today = _utc_day(now)
        orders = self._settled_orders()
        daily = [row for row in orders if row["settled_utc_day"] == today]
        rolling = [row for row in orders if now - 86400.0 <= row["settled_ts"] <= now]
        consecutive = 0
        for row in reversed(rolling):
            if row["won"]:
                break
            consecutive += 1
        side_consecutive: dict[str, int] = {"YES": 0, "NO": 0}
        side_last_ts: dict[str, float | None] = {"YES": None, "NO": None}
        for s in ("YES", "NO"):
            side_rows = [row for row in rolling if row["side"] == s]
            if side_rows:
                side_last_ts[s] = side_rows[-1]["settled_ts"]
                cnt = 0
                for row in reversed(side_rows):
                    if row["won"]:
                        break
                    cnt += 1
                side_consecutive[s] = cnt
        return {
            "source": "shared_wallet_ledgers",
            "orders_total": len(orders),
            "daily_pnl_usdc": round(sum(row["pnl"] for row in daily), 4),
            "session_drawdown_usdc": round(self._drawdown(daily, now_ts=now, trail_secs=1800.0), 4),
            "rolling_24h_pnl_usdc": round(sum(row["pnl"] for row in rolling), 4),
            "rolling_24h_drawdown_usdc": round(
                self._drawdown(rolling, now_ts=now, trail_secs=86400.0), 4
            ),
            "consecutive_losses": consecutive,
            "last_settled_ts": rolling[-1]["settled_ts"] if rolling else None,
            "side_consecutive_losses": side_consecutive,
            "side_last_settled_ts": side_last_ts,
        }


class _SharedWalletReservations:
    """Cross-process in-flight USDC reservation table to prevent dual-process over-commit."""

    def __init__(self, path: Path, *, default_ttl_secs: float = 45.0) -> None:
        self.path = path
        self.default_ttl_secs = float(default_ttl_secs)

    def _with_lock(self, fn: Any) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_p = self.path.with_suffix(".lock")
        with open(lock_p, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                now = time.time()
                data: dict[str, dict[str, Any]] = {}
                if self.path.exists():
                    try:
                        raw = json.loads(self.path.read_text(encoding="utf-8"))
                        if isinstance(raw, dict):
                            for k, v in raw.items():
                                if isinstance(v, dict) and float(v.get("expires_at") or 0.0) > now:
                                    data[str(k)] = v
                    except Exception:
                        data = {}
                res, dirty = fn(data, now)
                if dirty:
                    tmp = self.path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(self.path)
                return res
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def active_reserved(self, wallet: str | None) -> float:
        w = (wallet or "default").lower()

        def _op(data: dict[str, dict[str, Any]], _now: float) -> tuple[float, bool]:
            tot = sum(
                float(v.get("amount_usdc") or 0.0)
                for v in data.values()
                if str(v.get("wallet") or "default").lower() == w
            )
            return round(tot, 4), False

        try:
            return float(self._with_lock(_op))
        except Exception:
            return 0.0

    def reserve(
        self,
        wallet: str | None,
        slug: str,
        amount_usdc: float,
        *,
        ttl_secs: float | None = None,
    ) -> None:
        w = (wallet or "default").lower()
        ttl = self.default_ttl_secs if ttl_secs is None else float(ttl_secs)

        def _op(data: dict[str, dict[str, Any]], now: float) -> tuple[None, bool]:
            data[str(slug)] = {
                "wallet": w,
                "amount_usdc": round(max(float(amount_usdc), 0.0), 4),
                "expires_at": now + ttl,
            }
            return None, True

        try:
            self._with_lock(_op)
        except Exception:
            pass

    def release(self, slug: str) -> None:
        def _op(data: dict[str, dict[str, Any]], _now: float) -> tuple[None, bool]:
            removed = data.pop(str(slug), None) is not None
            return None, removed

        try:
            self._with_lock(_op)
        except Exception:
            pass


def _classify_reject_reason(err_text: str) -> tuple[str, str]:
    """Map CLOB error/rejection messages to structured (status, concise Chinese reason)."""
    low = err_text.lower()
    if "not enough balance" in low or "allowance" in low:
        return "insufficient_balance", "额度/余额不足(CLOB可用余额不足含在途占资)"
    if any(
        k in low
        for k in (
            "no orders found to match",
            "order couldn't be fully filled",
            "fak_not_filled",
            "fok_not_filled",
        )
    ):
        return "fak_no_fill", "FAK盘口流动性/滑点未成交"
    if "min size" in low:
        return "min_size", "低于交易所最小下单量"
    if "market is not yet ready" in low:
        return "market_not_ready", "交易所市场尚未就绪"
    return "rejected", err_text[:120] or "交易所拒单"


def _fee_headroom_ratio(ask_price: float, fee_rate: float) -> float:
    """Upper-bound taker fee + rounding ratio added on top of notional by Polymarket CLOB."""
    px = max(float(ask_price), 0.05)
    return (polymarket_fee(px, float(fee_rate)) / px) + 0.015


