"""Serialized real-money order executor with risk guardrails and auto-redeem."""

from __future__ import annotations

import asyncio
import math
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from ....core.trading import Trader
from ..paper import LOG, MarketMeta
from ..strategy import PreOpenDecision
from .risk import (
    _SAFE_REJECT_SUBSTRINGS,
    _classify_reject_reason,
    _fee_headroom_ratio,
    _SharedWalletReservations,
    _SharedWalletRiskView,
)
from .store import LiveOrderStore


class LiveOrderExecutor:
    """Controlled real-money Polymarket FAK order executor with hard risk guardrails."""

    def __init__(
        self,
        *,
        trader: Trader,
        ledger: LiveOrderStore,
        wallet_address: str | None = None,
        has_relayer: bool = False,
        max_order_usdc: float = 10.0,
        sizing_mode: str = "fixed",
        fixed_stake_usdc: float = 10.0,
        max_equity_pct: float = 1.0,
        daily_loss_limit_usdc: float = 20.0,
        session_drawdown_limit_usdc: float = 25.0,
        rolling_24h_loss_limit_usdc: float = 50.0,
        max_consecutive_losses: int = 4,
        max_same_side_losses: int = 3,
        consecutive_loss_cooldown_secs: float = 1800.0,
        min_cash_reserve_usdc: float = 2.0,
        max_consecutive_errors: int = 3,
        order_type: str = "FAK",
        reservation_path: Path | None = None,
        collateral_cache_ttl_secs: float = 35.0,
    ) -> None:
        if max_order_usdc <= 0.0:
            raise ValueError("max_order_usdc 必须 > 0")
        if not (0.0 < max_equity_pct <= 1.0):
            raise ValueError("max_equity_pct 必须在 (0, 1] 区间内")
        if daily_loss_limit_usdc < 0.0:
            raise ValueError("daily_loss_limit_usdc 不能为负数")
        if session_drawdown_limit_usdc < 0.0 or rolling_24h_loss_limit_usdc < 0.0:
            raise ValueError("回撤与滚动亏损限制不能为负数")
        if max_consecutive_losses < 0:
            raise ValueError("max_consecutive_losses 不能为负数")
        if max_same_side_losses < 0:
            raise ValueError("max_same_side_losses 不能为负数")
        if consecutive_loss_cooldown_secs <= 0.0:
            raise ValueError("consecutive_loss_cooldown_secs 必须 > 0")
        if order_type not in ("FAK", "FOK"):
            raise ValueError(f"不支持的 order_type: {order_type}")
        self.trader = trader
        self.ledger = ledger
        self.wallet_address = wallet_address
        self.has_relayer = has_relayer
        self.max_order_usdc = float(max_order_usdc)
        self.sizing_mode = sizing_mode
        self.fixed_stake_usdc = float(fixed_stake_usdc)
        self.max_equity_pct = float(max_equity_pct)
        self.daily_loss_limit_usdc = float(daily_loss_limit_usdc)
        self.session_drawdown_limit_usdc = float(session_drawdown_limit_usdc)
        self.rolling_24h_loss_limit_usdc = float(rolling_24h_loss_limit_usdc)
        self.max_consecutive_losses = int(max_consecutive_losses)
        self.max_same_side_losses = int(max_same_side_losses)
        self.consecutive_loss_cooldown_secs = float(consecutive_loss_cooldown_secs)
        self.min_cash_reserve_usdc = float(min_cash_reserve_usdc)
        self.max_consecutive_errors = max(int(max_consecutive_errors), 1)
        self.order_type = order_type
        self.collateral_cache_ttl_secs = max(float(collateral_cache_ttl_secs), 0.0)
        res_p = reservation_path or (ledger.path.parent.parent / ".wallet_reservations.json")
        self._reservations = _SharedWalletReservations(res_p)
        self._risk_view = _SharedWalletRiskView(ledger.path)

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

    def _active_reserved_usdc(self) -> float:
        return self._reservations.active_reserved(self.wallet_address)

    async def refresh_collateral(self) -> float:
        async with self._lock:
            bal = await asyncio.to_thread(self._read_collateral_sync)
        self.collateral_usdc = round(bal, 4)
        self.collateral_updated_ms = int(time.time() * 1000)
        return self.collateral_usdc

    def risk_metrics(self) -> dict[str, Any]:
        return self._risk_view.metrics()

    def risk_check(
        self,
        *,
        metrics: dict[str, Any] | None = None,
        side: str | None = None,
    ) -> tuple[bool, str | None]:
        """Enforce shared-wallet loss, drawdown, and consecutive-loss circuit breakers."""
        if self.hard_halted:
            return False, self.hard_halt_reason or "风控硬停机"
        m = metrics or self.risk_metrics()
        day_pnl = float(m["daily_pnl_usdc"])
        if self.daily_loss_limit_usdc > 0.0 and day_pnl <= -self.daily_loss_limit_usdc:
            return (
                False,
                f"日内亏损熔断(共享钱包UTC今日PnL={day_pnl:+.2f}u <= "
                f"-{self.daily_loss_limit_usdc:.2f}u)",
            )
        rolling_pnl = float(m["rolling_24h_pnl_usdc"])
        if (
            self.rolling_24h_loss_limit_usdc > 0.0
            and rolling_pnl <= -self.rolling_24h_loss_limit_usdc
        ):
            return (
                False,
                f"滚动24h亏损熔断(PnL={rolling_pnl:+.2f}u <= "
                f"-{self.rolling_24h_loss_limit_usdc:.2f}u)",
            )
        drawdown = float(m["session_drawdown_usdc"])
        if (
            self.session_drawdown_limit_usdc > 0.0
            and drawdown >= self.session_drawdown_limit_usdc
        ):
            return (
                False,
                f"30分钟峰值回撤熔断(回撤={drawdown:.2f}u >= "
                f"{self.session_drawdown_limit_usdc:.2f}u)",
            )
        losses = int(m["consecutive_losses"])
        last_settled = m.get("last_settled_ts")
        if (
            self.max_consecutive_losses > 0
            and losses >= self.max_consecutive_losses
            and last_settled is not None
            and time.time() - float(last_settled) < self.consecutive_loss_cooldown_secs
        ):
            return (
                False,
                f"连续{losses}笔亏损冷却(最近结算后暂停"
                f"{self.consecutive_loss_cooldown_secs / 60.0:.0f}分钟)",
            )
        if side in ("YES", "NO") and self.max_same_side_losses > 0:
            side_losses_map = m.get("side_consecutive_losses") or {}
            side_ts_map = m.get("side_last_settled_ts") or {}
            side_losses = int(side_losses_map.get(side) or 0)
            side_last = side_ts_map.get(side)
            if (
                side_losses >= self.max_same_side_losses
                and side_last is not None
                and time.time() - float(side_last) < self.consecutive_loss_cooldown_secs
            ):
                return (
                    False,
                    f"同向{side}连续{side_losses}笔亏损冷却(暂停{side}开仓"
                    f"{self.consecutive_loss_cooldown_secs / 60.0:.0f}分钟)",
                )
        return True, None

    def available_cash_for_sizing(self) -> float:
        if self.collateral_usdc is None:
            return 0.0
        reserved = self._active_reserved_usdc()
        return max(0.0, self.collateral_usdc - reserved - self.min_cash_reserve_usdc)

    def compute_effective_stake(
        self,
        *,
        requested_usdc: float,
        ask_price: float,
        min_shares: float,
        fee_rate: float = 0.01,
        balance_usdc: float | None = None,
        reserved_usdc: float | None = None,
    ) -> tuple[float | None, str | None]:
        """Check a fixed stake or size dynamically while respecting cash and risk caps."""
        bal = self.collateral_usdc if balance_usdc is None else float(balance_usdc)
        if bal is None:
            return None, "余额尚未刷新"
        reserved = self._active_reserved_usdc() if reserved_usdc is None else float(reserved_usdc)
        effective_bal = max(0.0, bal - reserved)
        usable = max(0.0, effective_bal - self.min_cash_reserve_usdc)
        min_notional = max(float(min_shares) * float(ask_price) * 1.02, 2.0)
        res_note = f",在途={reserved:.2f}u" if reserved > 0.0 else ""
        if self.sizing_mode == "fixed":
            target = self.fixed_stake_usdc
            if abs(float(requested_usdc) - target) > 0.005 or target > self.max_order_usdc:
                return None, f"定额下单要求{target:.2f}u，策略请求或订单上限不匹配"
            fee_ratio = _fee_headroom_ratio(ask_price, fee_rate)
            required = target * (1.0 + fee_ratio)
            eq_cap = usable * self.max_equity_pct
            if usable + 1e-9 < required or eq_cap + 1e-9 < required:
                return (
                    None,
                    f"定额下单要求{target:.2f}u，可用额度不足(余额={bal:.2f}u,"
                    f"在途={reserved:.2f}u,保留={self.min_cash_reserve_usdc:.2f}u,"
                    f"含费需={required:.2f}u,可用={usable:.2f}u)",
                )
            if target + 1e-9 < min_notional:
                return None, f"定额下单要求{target:.2f}u，低于市场最小金额{min_notional:.2f}u"
            return target, None
        if usable < min_notional:
            return (
                None,
                f"余额不足(余额={bal:.2f}u{res_note},可用={usable:.2f}u,"
                f"最小需={min_notional:.2f}u+保留{self.min_cash_reserve_usdc:.1f}u)",
            )
        fee_ratio = _fee_headroom_ratio(ask_price, fee_rate)
        max_stake_after_fee = usable / (1.0 + fee_ratio)
        if max_stake_after_fee < min_notional:
            return (
                None,
                f"额度含费不足(可用={usable:.2f}u{res_note},扣费上限={max_stake_after_fee:.2f}u"
                f"<最小{min_notional:.2f}u)",
            )
        eq_cap = usable * self.max_equity_pct
        if eq_cap < min_notional:
            return (
                None,
                f"净值比例上限不足最小下单额(可用={usable:.2f}u×{self.max_equity_pct * 100:.0f}%"
                f"={eq_cap:.2f}u<{min_notional:.2f}u)",
            )
        capped = min(float(requested_usdc), self.max_order_usdc, max_stake_after_fee, eq_cap)
        stake_f = math.floor((capped + 1e-12) * 100.0) / 100.0
        if stake_f < min_notional:
            return (
                None,
                f"风控截断后金额不足({stake_f:.2f}u<{min_notional:.2f}u)",
            )
        return stake_f, None

    async def submit_decision(
        self,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
    ) -> dict[str, Any]:
        """Submit a real limit-protected FAK buy order for a confirmed ``PreOpenDecision``."""
        return await self.submit_buy(
            meta=meta,
            side=str(decision.side),
            amount_usdc=float(decision.fill.amount_usdc),
            limit_price=float(decision.fill.limit_price),
            ask=float(decision.ask),
        )

    async def submit_buy(
        self,
        *,
        meta: MarketMeta,
        side: str,
        amount_usdc: float,
        limit_price: float,
        ask: float,
        replace_no_fill: bool = False,
    ) -> dict[str, Any]:
        """Submit one limit-protected FAK buy. ``side`` is ``YES`` or ``NO``.

        PreOpen calls this through :meth:`submit_decision`. Other strategies must
        pass the same side vocabulary so the shared-wallet breakers stay aligned.
        """
        ok, block_reason = self.risk_check(side=side)
        if not ok:
            return {"executed": False, "status": "blocked", "reason": block_reason}

        if self.ledger.has_order(meta.slug) and not replace_no_fill:
            return {"executed": False, "status": "duplicate", "reason": "该市场已下单(幂等保护)"}

        req_stake_f = float(amount_usdc)
        req_stake_f = math.floor((req_stake_f + 1e-12) * 100.0) / 100.0
        if req_stake_f < 1.0:
            return {
                "executed": False,
                "status": "blocked",
                "reason": f"下单金额过小({req_stake_f:.2f}u)",
            }

        max_px_f = min(max(round(float(limit_price), 2), 0.01), 0.99)
        token_id = meta.up_token if side == "YES" else meta.down_token
        max_px_dec = Decimal(f"{max_px_f:.2f}")

        async with self._lock:
            # Re-verify risk + fresh USDC collateral inside serialized lock
            ok, block_reason = self.risk_check(side=side)
            if not ok:
                return {"executed": False, "status": "blocked", "reason": block_reason}

            # Use recently refreshed collateral on the hot path to avoid a 1.5-2.5s
            # blocking RPC round-trip before FAK submission (which caused winning fills
            # to miss and falling knives to fill). Fall back to a live read when stale
            # or when cached balance looks too low.
            now_ms = int(time.time() * 1000)
            cache_fresh = (
                self.collateral_usdc is not None
                and self.collateral_cache_ttl_secs > 0.0
                and (now_ms - self.collateral_updated_ms)
                <= int(self.collateral_cache_ttl_secs * 1000.0)
            )
            used_cache = False
            if cache_fresh:
                bal = float(self.collateral_usdc)  # type: ignore[arg-type]
                used_cache = True
            else:
                try:
                    bal = await asyncio.to_thread(self._read_collateral_sync)
                    self.collateral_usdc = round(bal, 4)
                    self.collateral_updated_ms = int(time.time() * 1000)
                except Exception as exc:
                    self.consecutive_errors += 1
                    if self.consecutive_errors >= self.max_consecutive_errors:
                        self.hard_halted = True
                        self.hard_halt_reason = (
                            f"连续{self.consecutive_errors}次余额查询失败: {exc}"
                        )
                    return {
                        "executed": False,
                        "status": "balance_error",
                        "reason": f"余额读取失败:{type(exc).__name__}",
                    }

            stake_f, cash_err = self.compute_effective_stake(
                requested_usdc=req_stake_f,
                ask_price=float(ask),
                min_shares=float(meta.min_shares),
                fee_rate=float(meta.fee_rate),
                balance_usdc=bal,
            )
            if used_cache and (stake_f is None or stake_f + 1e-9 < req_stake_f):
                try:
                    bal = await asyncio.to_thread(self._read_collateral_sync)
                    self.collateral_usdc = round(bal, 4)
                    self.collateral_updated_ms = int(time.time() * 1000)
                except Exception as exc:
                    self.consecutive_errors += 1
                    if self.consecutive_errors >= self.max_consecutive_errors:
                        self.hard_halted = True
                        self.hard_halt_reason = (
                            f"连续{self.consecutive_errors}次余额查询失败: {exc}"
                        )
                    return {
                        "executed": False,
                        "status": "balance_error",
                        "reason": f"余额读取失败:{type(exc).__name__}",
                    }
                stake_f, cash_err = self.compute_effective_stake(
                    requested_usdc=req_stake_f,
                    ask_price=float(ask),
                    min_shares=float(meta.min_shares),
                    fee_rate=float(meta.fee_rate),
                    balance_usdc=bal,
                )
            if stake_f is None:
                return {
                    "executed": False,
                    "status": "insufficient_balance",
                    "reason": cash_err or f"可用USDC不足(余额={bal:.2f}u)",
                }
            if stake_f + 1e-9 < req_stake_f:
                return {
                    "executed": False,
                    "status": "insufficient_balance",
                    "reason": f"定额下单要求{req_stake_f:.2f}u，可用额度仅支持{stake_f:.2f}u",
                }
            stake_dec = Decimal(f"{stake_f:.2f}")
            fee_ratio = _fee_headroom_ratio(float(ask), float(meta.fee_rate))
            reserve_amt = round(stake_f * (1.0 + fee_ratio), 4)

            # Durable pre-insert BEFORE HTTP placement
            try:
                self.ledger.begin_order(
                    slug=meta.slug,
                    symbol=meta.symbol,
                    condition_id=meta.condition_id,
                    token_id=token_id,
                    side=side,
                    start_epoch=meta.start_epoch,
                    end_epoch=meta.end_epoch,
                    requested_usdc=stake_f,
                    max_price=max_px_f,
                    fee_rate=meta.fee_rate,
                    replace_no_fill=replace_no_fill,
                )
            except Exception as exc:
                return {"executed": False, "status": "ledger_blocked", "reason": str(exc)}

            # Atomically reserve shared wallet budget before placing order
            self._reservations.reserve(self.wallet_address, meta.slug, reserve_amt)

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
                self._reservations.release(meta.slug)
                err_s = str(exc)
                err_low = err_s.lower()
                is_safe_reject = any(k in err_low for k in _SAFE_REJECT_SUBSTRINGS)
                ledger_status = "rejected" if is_safe_reject else "unknown_after_error"
                self.ledger.finish_order(
                    meta.slug,
                    status=ledger_status,
                    response={"error": err_s, "type": type(exc).__name__},
                )
                if is_safe_reject:
                    cls_status, cls_reason = _classify_reject_reason(err_s)
                    if cls_status == "insufficient_balance":
                        try:
                            bal_now = await asyncio.to_thread(self._read_collateral_sync)
                            self.collateral_usdc = round(bal_now, 4)
                            self.collateral_updated_ms = int(time.time() * 1000)
                        except Exception:
                            pass
                else:
                    cls_status = "unknown_after_error"
                    cls_reason = f"实盘下单状态未知:{type(exc).__name__}"
                    self.consecutive_errors += 1
                    self.hard_halted = True
                    self.hard_halt_reason = (
                        f"下单异常状态未知({meta.slug}): {type(exc).__name__}: {err_s[:160]}"
                    )
                self.last_order_status = f"{meta.slug} {cls_status}: {cls_reason[:48]}"
                return {
                    "executed": False,
                    "status": cls_status,
                    "reason": cls_reason,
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
                # Keep reservation covering actual filled notional + fees until on-chain settle
                self._reservations.reserve(
                    self.wallet_address,
                    meta.slug,
                    round(making * (1.0 + fee_ratio), 4),
                    ttl_secs=45.0,
                )
            else:
                self._reservations.release(meta.slug)
                status = "accepted_no_fill" if accepted else "rejected"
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
            ret_status = status
            ret_reason = message or code or status
            if not filled and (message or code):
                ret_status, ret_reason = _classify_reject_reason(f"{code} {message}")
            self.last_order_status = (
                f"{meta.slug} {status} {making:.2f}u/{taking:.2f}sh@{avg_px:.3f}"
                if filled and avg_px is not None
                else f"{meta.slug} {ret_status} ({ret_reason[:48]})"
            )
            return {
                "executed": filled,
                "status": ret_status,
                "order_id": order_id,
                "requested_usdc": stake_f,
                "max_price": max_px_f,
                "filled_usdc": round(making, 6) if filled else 0.0,
                "filled_shares": round(taking, 6) if filled else 0.0,
                "avg_fill_price": avg_px,
                "trade_ids": trade_ids,
                "tx_hashes": tx_hashes,
                "reason": ret_reason,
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


