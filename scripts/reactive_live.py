"""Framework order path for a reactive strategy whose own ``live`` switch is on.

Default is off. The process master switch is ``--execute`` and ``--yes`` together.
A strategy flag does nothing until that switch is armed. The built-in arm turns
on the 15-minute takers only. Buys go through :class:`LiveOrderExecutor` after
the shared 1.2s depth, slip, and realized-EV gates. first-hold is required
because this path buys and holds. It does not sell.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

from predict.strategies.preopen_alpha.execution import ceil_tick, polymarket_fee
from predict.strategies.preopen_alpha.live.executor import LiveOrderExecutor
from predict.strategies.preopen_alpha.live.store import LiveOrderStore
from predict.strategies.preopen_alpha.paper.market import MarketMeta
from scripts.reactive_platform import StrategySpec

LOG = logging.getLogger("reactive_live")

SLIP_CAP = 0.0105
MAX_ASK = 0.78
TICK = 0.01
MIN_LIVE_STAKE = 2.0
MAX_ORDER_USDC = 10.0
MIN_CASH_RESERVE = 2.0
MAX_DAILY_LOSS = 100.0
LIVE_RETRY_SEC = 20.0
LIVE_RETRY_MIN_LEFT = 60.0


def live_max_price(vwap: float, ask_t0: float) -> float:
    """Cap a FAK buy at vwap + 1 tick headroom and at ask_t0 + 1.05 cents, on a 1-cent tick.

    v3.13.0: Adding 1-tick headroom above the 1.2s paper walk avoids zero-headroom FAK
    rejects on winning +1c ticks while staying strictly inside ask_t0 + SLIP_CAP.
    """
    cap = min(float(ask_t0) + SLIP_CAP, MAX_ASK)
    raw = min(max(round(float(vwap) + TICK, 6), TICK), cap)
    px = ceil_tick(raw, TICK)
    if px > cap + 1e-9:
        px = math.floor((cap + 1e-12) / TICK) * TICK
    return round(min(max(px, TICK), MAX_ASK), 4)


def live_retryable(status: str) -> bool:
    """A confirmed miss can be sent again. A fill or an unknown order cannot."""
    return status in {"fak_no_fill", "accepted_no_fill", "market_not_ready"}


def live_entry_allowed(spec: StrategySpec) -> bool:
    """A strategy sends real orders only when its own live switch is on.

    first-hold is required because this backend buys and holds. It does not sell.
    """
    return bool(spec.live and spec.taker and spec.entry_policy == "first-hold")


def assert_live_config(
    specs: list[StrategySpec],
    *,
    live_stake: float,
    paper_stake: float,
    max_order: float,
    min_reserve: float,
    daily_loss: float,
) -> None:
    """Refuse a live start that would outgrow the paper depth check or the cash gate."""
    if live_stake + 1e-9 < MIN_LIVE_STAKE:
        raise SystemExit(f"实盘定额不能低于 {MIN_LIVE_STAKE:.0f} USDC")
    if live_stake > paper_stake + 1e-9:
        raise SystemExit("实盘定额不能大于纸面深度检查所用的 stake")
    if max_order + 1e-9 < live_stake or max_order > MAX_ORDER_USDC + 1e-9:
        raise SystemExit(f"单笔上限必须落在定额和 {MAX_ORDER_USDC:.0f} USDC 之间")
    if min_reserve + 1e-9 < MIN_CASH_RESERVE:
        raise SystemExit(f"现金保留不能低于 {MIN_CASH_RESERVE:.0f} USDC")
    if not 0.0 < daily_loss <= MAX_DAILY_LOSS + 1e-9:
        raise SystemExit(f"日内亏损上限必须在 (0, {MAX_DAILY_LOSS:.0f}] USDC")
    armed = [spec for spec in specs if spec.live]
    if not armed:
        raise SystemExit("没有策略打开 live，拒绝带着 --execute 启动")
    from scripts.reactive_portfolio_runtime import is_portfolio_kind

    for spec in armed:
        if is_portfolio_kind(spec.kind):
            if not spec.maker:
                raise SystemExit(f"{spec.name} 打开了 live 但没有开启 Maker 挂单，拒绝启动")
            live_clip = float(spec.extra.get("live_clip_usd", float(spec.stake_usd)))
            if live_clip + 1e-9 < MIN_LIVE_STAKE:
                raise SystemExit(
                    f"{spec.name} 的实盘单笔 live_clip_usd 不能低于 {MIN_LIVE_STAKE:.0f} USDC"
                )
            continue
        if not spec.taker:
            raise SystemExit(f"{spec.name} 打开了 live 但没有吃单，拒绝启动")
        if spec.entry_policy != "first-hold":
            raise SystemExit(f"{spec.name} 不是 first-hold，实盘没有卖出路径，拒绝启动")
        if float(spec.stake_usd) + 1e-9 < live_stake:
            raise SystemExit(
                f"{spec.name} 的纸面 stake {spec.stake_usd:.2f} 小于实盘定额 {live_stake:.2f}"
            )


def default_live_paths(db_path: Path) -> tuple[Path, Path]:
    """Ledger under the shared live directory, reservations beside the PreOpen book.

    ``.../data/reactive_paper/reactive_paper.sqlite3`` maps to
    ``.../data/live/reactive/live.sqlite3`` and ``.../data/.wallet_reservations.json``.
    """
    data_root = db_path.resolve().parent.parent
    ledger = data_root / "live" / "reactive" / "live.sqlite3"
    reservation = data_root / ".wallet_reservations.json"
    return ledger, reservation


def mask_address(addr: str | None) -> str:
    if not addr:
        return "(none)"
    if len(addr) <= 12:
        return addr
    return f"{addr[:6]}...{addr[-4:]}"


def public_live_result(result: dict) -> dict:
    """Fields safe to store on the paper row. No exception text, no wallet."""
    out: dict = {}
    for key in (
        "executed",
        "status",
        "order_id",
        "requested_usdc",
        "max_price",
        "filled_usdc",
        "filled_shares",
        "avg_fill_price",
    ):
        if result.get(key) is not None:
            out[key] = result[key]
    reason = result.get("reason")
    if reason:
        out["reason"] = str(reason)[:160]
    return out


class ReactiveLiveBroker:
    """One executor for every armed strategy. Wallet reservations stay shared."""

    def __init__(self, executor: LiveOrderExecutor, *, stake_usdc: float) -> None:
        self.executor = executor
        self.stake_usdc = float(stake_usdc)
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        trader = self.executor.trader
        try:
            trader.__exit__(None, None, None)
        finally:
            self.executor.ledger.close()

    async def submit_entry(
        self,
        *,
        slug: str,
        symbol: str,
        side: str,
        start_epoch: int,
        end_epoch: int,
        yes_token_id: str,
        no_token_id: str,
        condition_id: str,
        fee_rate: float,
        min_shares: float,
        tick_size: float,
        vwap: float,
        ask_t0: float,
    ) -> dict:
        if not condition_id:
            return {"executed": False, "status": "skipped", "reason": "缺少 condition_id"}
        if side == "UP":
            book_side = "YES"
        elif side == "DOWN":
            book_side = "NO"
        else:
            return {"executed": False, "status": "skipped", "reason": "未知方向"}
        max_px = live_max_price(vwap, ask_t0)
        meta = MarketMeta(
            symbol=symbol,
            slug=slug,
            start_epoch=int(start_epoch),
            end_epoch=int(end_epoch),
            condition_id=condition_id,
            up_token=yes_token_id,
            down_token=no_token_id,
            fee_rate=float(fee_rate),
            min_shares=float(min_shares),
            tick_size=float(tick_size),
        )
        return await self.executor.submit_buy(
            meta=meta,
            side=book_side,
            amount_usdc=self.stake_usdc,
            limit_price=max_px,
            ask=float(vwap),
            replace_no_fill=True,
        )

    def settle(self, slug: str, up_won: int) -> float | None:
        """Book a filled reactive order with the same win/loss formula as PreOpen."""
        row = self.executor.ledger.get_order(slug)
        if row is None or row["status"] not in ("filled", "partial"):
            return None
        if row["settled_at"] is not None:
            return None
        book_side = str(row["side"])
        is_win = (book_side == "YES" and int(up_won) == 1) or (
            book_side == "NO" and int(up_won) == 0
        )
        filled_usdc = float(row["filled_usdc"] or 0.0)
        filled_shares = float(row["filled_shares"] or 0.0)
        avg_px = float(row["avg_fill_price"] or (filled_usdc / max(filled_shares, 1e-9)))
        fee_rate = float(row["fee_rate"] or 0.0)
        est_fee = filled_shares * polymarket_fee(avg_px, fee_rate)
        if is_win:
            real_pnl = round((filled_shares - est_fee) - filled_usdc, 4)
        else:
            # Polymarket taker fee is charged in USDC at fill time on both wins and losses.
            real_pnl = round(-filled_usdc - est_fee, 4)
        self.executor.ledger.settle_order(
            slug,
            up_won=bool(int(up_won)),
            is_win=is_win,
            realized_pnl_usdc=real_pnl,
        )
        return real_pnl

    async def redeem_due(self) -> list[dict[str, Any]]:
        """Redeem due winners and return public outcomes for Telegram feedback."""
        outcomes: list[dict[str, Any]] = []
        pending = self.executor.ledger.pending_redemptions(int(time.time()))
        for item in pending:
            redeemed = await self.executor.redeem_winning_position(
                slug=str(item["slug"]),
                condition_id=str(item["condition_id"]),
            )
            outcomes.append(
                {
                    "slug": str(item["slug"]),
                    "symbol": str(item.get("symbol") or ""),
                    "redeemed": bool(redeemed),
                }
            )
        return outcomes


def open_live_broker(
    *,
    ledger_path: Path,
    reservation_path: Path,
    trade_env: Path,
    stake_usdc: float,
    max_order_usdc: float,
    daily_loss_limit_usdc: float,
    min_cash_reserve_usdc: float,
) -> ReactiveLiveBroker:
    """Load trading credentials and open the executor. Does not print the key."""
    from predict.core.config import require_settings
    from predict.core.trading import Trader

    settings = require_settings(trade_env)
    ledger = LiveOrderStore(ledger_path)
    trader = Trader(settings=settings)
    try:
        trader.__enter__()
        executor = LiveOrderExecutor(
            trader=trader,
            ledger=ledger,
            wallet_address=settings.deposit_wallet,
            has_relayer=settings.has_relayer,
            max_order_usdc=float(max_order_usdc),
            sizing_mode="fixed",
            fixed_stake_usdc=float(stake_usdc),
            max_equity_pct=1.0,
            daily_loss_limit_usdc=float(daily_loss_limit_usdc),
            session_drawdown_limit_usdc=max(25.0, float(daily_loss_limit_usdc) * 0.6),
            rolling_24h_loss_limit_usdc=max(50.0, float(daily_loss_limit_usdc)),
            min_cash_reserve_usdc=float(min_cash_reserve_usdc),
            max_consecutive_errors=3,
            order_type="FAK",
            reservation_path=reservation_path,
        )
    except Exception:
        try:
            trader.__exit__(None, None, None)
        finally:
            ledger.close()
        raise
    return ReactiveLiveBroker(executor, stake_usdc=stake_usdc)


def log_live_cash(broker: ReactiveLiveBroker) -> None:
    """Read collateral once. Logs a masked wallet and the cash gate, never the key."""
    ex = broker.executor
    try:
        bal = ex._read_collateral_sync()
    except Exception as exc:
        LOG.warning(
            "实盘余额暂不可读(%s)。纸面继续跑，下单前会再查一次。",
            type(exc).__name__,
        )
        return
    ex.collateral_usdc = round(float(bal), 4)
    ex.collateral_updated_ms = int(time.time() * 1000)
    usable = ex.available_cash_for_sizing()
    LOG.info(
        "实盘已接通 | wallet=%s | collateral=%.2f | usable=%.2f "
        "| stake=%.2f | reserve=%.2f | relayer=%s",
        mask_address(ex.wallet_address),
        float(bal),
        usable,
        broker.stake_usdc,
        ex.min_cash_reserve_usdc,
        ex.has_relayer,
    )
    if usable + 1e-9 < broker.stake_usdc:
        LOG.warning(
            "可用现金 %.2f 不够定额 %.2f（保留 %.2f）。开关开着，订单会被余额门挡住，直到入金。",
            usable,
            broker.stake_usdc,
            ex.min_cash_reserve_usdc,
        )
