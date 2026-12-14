"""External ledger books that share the strategy center without a window engine.

Copy-follow keeps its own poll loop. A fill is written into the same ``fills``
and ``window_results`` tables the console and the Telegram summary already read,
under a stable ``strategy_id``. The book is not a Nautilus strategy and is not
built by ``MultiStrategyRuntime``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

STRATEGY_ID = "copy-follow"
SYMBOL = "COPY"
_BJ_TZ = timezone(timedelta(hours=8))

_INSERT_FILL_SQL = """
INSERT INTO fills (
    ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id, order_id,
    outcome, side, intent, liquidity, qty, price, notional, fee,
    adverse_inflight, spot_mid, config_fingerprint, sub_mode,
    signal_ask, limit_price, slippage_cents, submit_to_fill_ms,
    book_age_ms, spot_lag_ms, entry_regime, exec_channel
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
"""

_UPSERT_WINDOW_SQL = """
INSERT INTO window_results (
    settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins, condition_id,
    winner, resolution_source, side_traded, spot_open, spot_close,
    up_shares, dn_shares, merged_shares, total_cost, total_fees,
    payout, net_pnl, cumulative_pnl, maker_fills, taker_fills, flips,
    config_fingerprint, sub_mode
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
ON CONFLICT (mode, strategy_id, condition_id) DO UPDATE SET
    settled_at_utc = EXCLUDED.settled_at_utc,
    settled_at_bj = EXCLUDED.settled_at_bj,
    symbol = EXCLUDED.symbol,
    interval_mins = EXCLUDED.interval_mins,
    winner = EXCLUDED.winner,
    resolution_source = EXCLUDED.resolution_source,
    side_traded = EXCLUDED.side_traded,
    up_shares = EXCLUDED.up_shares,
    dn_shares = EXCLUDED.dn_shares,
    total_cost = EXCLUDED.total_cost,
    payout = EXCLUDED.payout,
    net_pnl = EXCLUDED.net_pnl,
    cumulative_pnl = EXCLUDED.cumulative_pnl,
    maker_fills = EXCLUDED.maker_fills,
    sub_mode = EXCLUDED.sub_mode
"""


class LedgerStrategySpec(BaseModel):
    """A book that reports into the shared ledger and is not constructed as a window strategy."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    mode: str = "live"
    symbol: str = SYMBOL
    interval_mins: int = Field(default=0, ge=0)
    enabled: bool = True
    config: str | None = None

    @field_validator("mode", mode="before")
    @classmethod
    def _mode(cls, value: Any) -> str:
        cleaned = str(value or "").strip().lower()
        if cleaned not in {"live", "paper"}:
            raise ValueError("ledger strategy mode must be live or paper")
        return cleaned

    @field_validator("symbol", mode="before")
    @classmethod
    def _symbol(cls, value: Any) -> str:
        cleaned = str(value or "").strip().upper().removesuffix("USDT")
        if not cleaned:
            raise ValueError("ledger strategy symbol must be non-empty")
        return cleaned

    @field_validator("id", "label", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return str(value or "").strip()


def default_books() -> tuple[LedgerStrategySpec, ...]:
    """Books shown when an older manifest has no ``ledger_strategies`` field."""
    return (
        LedgerStrategySpec(
            id=STRATEGY_ID,
            label="跟单",
            mode="live",
            symbol=SYMBOL,
            interval_mins=0,
            enabled=True,
            config="config/research/copy_follow_live.json",
        ),
    )


def books_from_manifest(manifest: Any) -> list[LedgerStrategySpec]:
    """Enabled ledger books. A missing attribute means the process predates the field."""
    raw = getattr(manifest, "ledger_strategies", None)
    if raw is None:
        return [book for book in default_books() if book.enabled]
    return [book for book in raw if book.enabled]


@dataclass(frozen=True, slots=True)
class BookUpdate:
    """Position after one fill. ``realized_delta`` is the pnl of this sell only."""

    shares: float
    cost_usdc: float
    realized_pnl: float
    bought_usdc: float
    realized_delta: float
    filled_delta: float


def apply_book(
    *,
    shares: float,
    cost_usdc: float,
    realized_pnl: float,
    bought_usdc: float,
    side: str,
    delta: float,
    price: float,
) -> BookUpdate:
    """Apply one fill to average-cost inventory. A sell realizes pnl and frees cost."""
    filled = max(0.0, float(delta))
    if filled <= 1e-12:
        return BookUpdate(
            shares=float(shares),
            cost_usdc=float(cost_usdc),
            realized_pnl=float(realized_pnl),
            bought_usdc=float(bought_usdc),
            realized_delta=0.0,
            filled_delta=0.0,
        )
    if str(side).upper() == "SELL":
        held = max(0.0, float(shares))
        sold = min(filled, held)
        avg = (float(cost_usdc) / held) if held > 1e-12 else float(price)
        new_shares = max(0.0, held - sold)
        new_cost = 0.0 if new_shares <= 1e-12 else avg * new_shares
        realized_delta = sold * (float(price) - avg)
        return BookUpdate(
            shares=new_shares,
            cost_usdc=new_cost,
            realized_pnl=float(realized_pnl) + realized_delta,
            bought_usdc=float(bought_usdc),
            realized_delta=realized_delta,
            filled_delta=sold,
        )
    spend = filled * float(price)
    return BookUpdate(
        shares=float(shares) + filled,
        cost_usdc=float(cost_usdc) + spend,
        realized_pnl=float(realized_pnl),
        bought_usdc=float(bought_usdc) + spend,
        realized_delta=0.0,
        filled_delta=filled,
    )


@dataclass(frozen=True, slots=True)
class CopyFill:
    """One new match on a resting copy-follow order."""

    alias: str
    side: str
    delta: float
    price: float
    matched: float
    shares: float
    order_id: str
    condition_id: str
    token_id: str
    outcome: str = ""
    title: str = ""
    mode: str = "LIVE"
    realized_pnl: float = 0.0
    realized_delta: float = 0.0
    bought_usdc: float = 0.0
    position_shares: float = 0.0


def book_key(alias: str, token_id: str) -> str:
    """Window identity for one alias shadow book. Aliases do not share a row."""
    return f"{alias}:{token_id}"


def format_copy_fill(fill: CopyFill, *, time_bj: str | None = None) -> str:
    """Render a copy-follow fill with the shared strategy-center card."""
    from poly_mm.telegram import format_fill_alert

    when = time_bj or datetime.now(_BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
    side = fill.side.upper()
    outcome = fill.outcome.strip() or "仓位"
    market = fill.title.strip() or fill.alias
    return format_fill_alert(
        mode=fill.mode,
        time_bj=when,
        symbol=SYMBOL,
        interval_mins=0,
        outcome=outcome,
        amount_usdc=fill.delta * fill.price,
        price=fill.price,
        qty=fill.delta,
        intent="EXIT" if side == "SELL" else "BUILD",
        strategy_label=f"跟单 · {fill.alias}",
        strategy_id=STRATEGY_ID,
        side=side,
        market=market,
        note=f"累计 {fill.matched:.2f}/{fill.shares:.2f} · {fill.order_id}",
    )


def _timestamps() -> tuple[str, str]:
    now_utc = datetime.now(UTC)
    now_bj = now_utc.astimezone(_BJ_TZ)
    return now_utc.isoformat(), now_bj.strftime("%Y-%m-%d %H:%M:%S")


def _redact(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


class CenterWriter:
    """Synchronous ledger writer for the copy-follow process. One connection per fill."""

    def __init__(self, dsn: str, *, connect: Any | None = None) -> None:
        self._dsn = dsn
        self._connect = connect

    def __call__(self, fill: CopyFill) -> None:
        self.write(fill)

    def write(self, fill: CopyFill) -> None:
        import psycopg

        ts_utc, ts_bj = _timestamps()
        side = fill.side.upper()
        qty = round(float(fill.delta), 6)
        price = round(float(fill.price), 6)
        notional = round(qty * price, 6)
        outcome = f"{fill.alias} {fill.outcome}".strip()
        title = fill.title.strip()[:120]
        mode = fill.mode.upper()
        fill_params = (
            ts_utc,
            ts_bj,
            mode,
            STRATEGY_ID,
            SYMBOL,
            0,
            fill.condition_id,
            fill.order_id,
            outcome,
            side,
            "EXIT" if side == "SELL" else "BUILD",
            "MAKER",
            qty,
            price,
            notional,
            0.0,
            0,
            None,
            "",
            fill.alias,
            None,
            price,
            None,
            None,
            None,
            None,
            title,
            "COPY",
        )
        opener = self._connect or psycopg.connect
        try:
            with opener(self._dsn, autocommit=True, connect_timeout=5) as conn:
                conn.execute(_INSERT_FILL_SQL, fill_params)
                if side == "SELL":
                    conn.execute(
                        _UPSERT_WINDOW_SQL,
                        _window_params(fill, ts_utc=ts_utc, ts_bj=ts_bj, mode=mode),
                    )
        except Exception as exc:
            raise RuntimeError(_redact(str(exc), self._dsn)) from None


def _window_params(
    fill: CopyFill,
    *,
    ts_utc: str,
    ts_bj: str,
    mode: str,
) -> tuple[Any, ...]:
    cost = round(max(0.0, fill.bought_usdc), 6)
    pnl = round(fill.realized_pnl, 6)
    outcome = fill.outcome.strip() or fill.alias
    return (
        ts_utc,
        ts_bj,
        mode,
        STRATEGY_ID,
        SYMBOL,
        0,
        book_key(fill.alias, fill.token_id),
        outcome,
        "copy_follow",
        fill.side.upper(),
        None,
        None,
        round(max(0.0, fill.position_shares), 4),
        0.0,
        0.0,
        cost,
        0.0,
        round(cost + pnl, 6),
        pnl,
        pnl,
        1,
        0,
        0,
        "",
        fill.alias,
    )


def read_summary_row(dsn: str | None, book: LedgerStrategySpec) -> dict[str, Any]:
    """Telegram summary row. A database miss leaves the book at zero instead of raising."""
    wins, losses, pnl, volume = 0, 0, 0.0, 0.0
    if dsn:
        try:
            from poly_mm.db import connect as pg_connect

            conn = pg_connect(dsn)
            try:
                stats = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN net_pnl > 1e-6 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN net_pnl < -1e-6 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(net_pnl), 0)
                    FROM window_results
                    WHERE strategy_id = %s AND UPPER(mode) = %s
                    """,
                    (book.id, book.mode.upper()),
                ).fetchone()
                notion = conn.execute(
                    """
                    SELECT COALESCE(SUM(notional), 0)
                    FROM fills
                    WHERE strategy_id = %s AND UPPER(mode) = %s
                    """,
                    (book.id, book.mode.upper()),
                ).fetchone()
                if stats is not None:
                    wins, losses, pnl = int(stats[0] or 0), int(stats[1] or 0), float(stats[2] or 0)
                if notion is not None:
                    volume = float(notion[0] or 0)
            finally:
                conn.close()
        except Exception:
            wins, losses, pnl, volume = 0, 0, 0.0, 0.0
    row: dict[str, Any] = {
        "id": book.id,
        "label": book.label,
        "strategy_type": "copy_follow",
        "symbol": book.symbol,
        "interval_mins": book.interval_mins,
        "mode": book.mode.upper(),
        "wins": wins,
        "losses": losses,
        "pnl": pnl,
    }
    if volume > 0:
        row["volume_usdc"] = round(volume, 4)
    return row


def writer_from_env() -> CenterWriter | None:
    """Build a writer from ``POLY_MM_PG_DSN``. Missing DSN returns None."""
    dsn = os.environ.get("POLY_MM_PG_DSN", "").strip()
    if not dsn:
        return None
    return CenterWriter(dsn)
