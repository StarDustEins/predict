"""Live runner: paper-runner parity plus real-money execution hooks."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from ....core.notify import fmt_bjt, format_live_halt_msg, format_live_redeem_msg
from ....core.util import append_jsonl as _append_jsonl
from ....core.util import utc_iso as _utc_iso
from ..execution import polymarket_fee
from ..paper import LOG, MarketMeta, PreOpenPaperRunner
from ..profiles import SERVICE_VARIANT
from ..strategy import PreOpenDecision
from .executor import LiveOrderExecutor
from .store import _mask_address


class PreOpenLiveRunner(PreOpenPaperRunner):
    """Real-money live runner inheriting all v7.2-Split feeds, gap-healing, and shadow capture."""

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

    def _notify_trade_cum_stats(self, sym: str) -> tuple[float, int, int]:
        if self.live_mode and self.executor is not None:
            ls = self.executor.ledger.summary()
            return (
                float(ls.get("realized_pnl_usdc") or 0.0),
                int(ls.get("wins") or 0),
                int(ls.get("losses") or 0),
            )
        return super()._notify_trade_cum_stats(sym)

    def _startup_telegram_text(self) -> str:
        if not self.live_mode or self.executor is None:
            return super()._startup_telegram_text()
        bal = (
            f"{self.executor.collateral_usdc:.2f}u"
            if self.executor.collateral_usdc is not None
            else "刷新中"
        )
        sym_lbl = "/".join(self.symbols)
        strat_lbl = " / ".join(self.strategy_ids)
        stake_note = (
            f"定额 {self.executor.fixed_stake_usdc:.0f}u"
            if self.executor.sizing_mode == "fixed"
            else f"上限 {self.executor.max_order_usdc:.0f}u"
        )
        return (
            f"🚀 [PreOpen LIVE [{sym_lbl}] 实盘启动]\n"
            f"时间：{fmt_bjt()} (+08:00)\n"
            f"策略：{strat_lbl} ({sym_lbl}) | 钱包 {_mask_address(self.executor.wallet_address)}\n"
            f"决策：{SERVICE_VARIANT} {self.executor.order_type} "
            f"(T-{self.trigger_secs:.0f}s~T-{self.min_secs_before_open:.0f}s / "
            f"{stake_note} & {self.executor.max_equity_pct * 100:.0f}%净值 / "
            f"日亏熔断 {self.executor.daily_loss_limit_usdc:.0f}u / "
            f"滑点缓冲 {self.tick_buffer:.2f})\n"
            f"结果：实盘+影子采集运行中 | 可用余额 {bal} | 自动赎回={self.auto_redeem}"
        )

    def _available_cash(self) -> float:
        if self.live_mode and self.executor is not None:
            return self.executor.available_cash_for_sizing()
        return super()._available_cash()

    def _can_submit_new_order(self, side: str | None = None) -> tuple[bool, str | None]:
        if not self.live_mode or self.executor is None:
            return False, "只读探针模式(未开启--execute)"
        return self.executor.risk_check(side=side)

    def _cash_block_reason(self, meta: MarketMeta, decision: PreOpenDecision) -> str | None:
        if not self.live_mode or self.executor is None:
            return None
        stake_f, reason = self.executor.compute_effective_stake(
            requested_usdc=float(decision.fill.amount_usdc),
            ask_price=float(decision.ask),
            min_shares=float(meta.min_shares),
            fee_rate=float(meta.fee_rate),
        )
        if stake_f is None:
            return reason
        requested = float(decision.fill.amount_usdc)
        if stake_f + 1e-9 >= requested:
            return None
        return f"定额下单要求{requested:.2f}u，可用额度仅支持{stake_f:.2f}u"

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
            row["action"] = "SHADOW"
            row["skip_reason"] = "只读探针模式(未开启--execute)"
            payload["shadow_captured"] = True
            payload["shadow_reason"] = row["skip_reason"]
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
            row["action"] = "SHADOW"
            ex_st = str(exec_res.get("status") or "rejected")
            ex_rsn = str(exec_res.get("reason") or ex_st)
            if ex_st in ("insufficient_balance", "fak_no_fill", "min_size", "market_not_ready"):
                row["skip_reason"] = ex_rsn
            else:
                row["skip_reason"] = f"实盘未成交:{ex_st}({ex_rsn})"
            payload["shadow_captured"] = True
            payload["shadow_reason"] = row["skip_reason"]
            LOG.warning(
                "[LIVE NOFILL->SHADOW] %s | side=%s req=%.2fu lim=%.2f -> %s",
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
            return {
                "mode": "live_probe_readonly",
                "risk_allowed": False,
                "cash_allowed": False,
                "trade_allowed": False,
                "trade_block_reasons": ["只读探针模式(未开启--execute)"],
            }
        now_ms = int(time.time() * 1000)
        risk_metrics = self.executor.risk_metrics()
        risk_allowed, risk_reason = self.executor.risk_check(metrics=risk_metrics)
        cooldown_sides = (
            [
                s
                for s in ("YES", "NO")
                if not self.executor.risk_check(metrics=risk_metrics, side=s)[0]
            ]
            if risk_allowed
            else []
        )
        cash_available = self.executor.available_cash_for_sizing()
        cash_allowed = cash_available > 0.0
        cash_reason = (
            None
            if cash_allowed
            else f"可用余额不足(扣除持仓预留与{self.executor.min_cash_reserve_usdc:.2f}u保留金)"
        )
        symbols_enabled = any(sym in self.enabled_symbols for sym in self.symbols)
        trade_reasons = [
            reason
            for reason in (
                None if self.accepting_new else "动态配置暂停新开仓(accepting_new=false)",
                None if symbols_enabled else "全部标的已禁用",
                risk_reason,
                cash_reason,
            )
            if reason
        ]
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
            "max_equity_pct": self.executor.max_equity_pct,
            "daily_loss_limit_usdc": self.executor.daily_loss_limit_usdc,
            "session_drawdown_limit_usdc": self.executor.session_drawdown_limit_usdc,
            "rolling_24h_loss_limit_usdc": self.executor.rolling_24h_loss_limit_usdc,
            "max_consecutive_losses": self.executor.max_consecutive_losses,
            "max_same_side_losses": self.executor.max_same_side_losses,
            "consecutive_loss_cooldown_secs": self.executor.consecutive_loss_cooldown_secs,
            "min_cash_reserve_usdc": self.executor.min_cash_reserve_usdc,
            "risk_metrics": risk_metrics,
            "risk_allowed": risk_allowed,
            "risk_block_reason": risk_reason,
            "cooldown_sides": cooldown_sides,
            "cash_available_usdc": round(cash_available, 4),
            "cash_allowed": cash_allowed,
            "cash_block_reason": cash_reason,
            "trade_allowed": not trade_reasons,
            "trade_block_reasons": trade_reasons,
            "hard_halted": self.executor.hard_halted,
            "hard_halt_reason": self.executor.hard_halt_reason,
            "consecutive_errors": self.executor.consecutive_errors,
            "last_order_status": self.executor.last_order_status,
            "live_summary": led_sum,
        }

    def _extra_runtime_defaults(self) -> dict[str, Any]:
        if not self.live_mode or self.executor is None:
            return {}
        return {
            "sizing_mode": self.executor.sizing_mode,
            "base_stake_usdc": float(self.executor.fixed_stake_usdc),
            "max_order_usdc": float(self.executor.max_order_usdc),
            "max_equity_pct": float(self.executor.max_equity_pct),
            "daily_loss_limit_usdc": float(self.executor.daily_loss_limit_usdc),
            "session_drawdown_limit_usdc": float(self.executor.session_drawdown_limit_usdc),
            "rolling_24h_loss_limit_usdc": float(self.executor.rolling_24h_loss_limit_usdc),
            "max_consecutive_losses": int(self.executor.max_consecutive_losses),
            "max_same_side_losses": int(self.executor.max_same_side_losses),
            "consecutive_loss_cooldown_secs": float(
                self.executor.consecutive_loss_cooldown_secs
            ),
            "min_cash_reserve_usdc": float(self.executor.min_cash_reserve_usdc),
        }

    def _apply_extra_runtime_overrides(self, effective: dict[str, Any]) -> None:
        if not self.live_mode or self.executor is None:
            return
        if "stake_usdc" in effective:
            self.executor.fixed_stake_usdc = float(effective["stake_usdc"])
        for name in (
            "max_order_usdc",
            "max_equity_pct",
            "daily_loss_limit_usdc",
            "session_drawdown_limit_usdc",
            "rolling_24h_loss_limit_usdc",
            "consecutive_loss_cooldown_secs",
            "min_cash_reserve_usdc",
        ):
            if name in effective:
                setattr(self.executor, name, float(effective[name]))
        if "max_consecutive_losses" in effective:
            self.executor.max_consecutive_losses = int(effective["max_consecutive_losses"])
        if "max_same_side_losses" in effective:
            self.executor.max_same_side_losses = int(effective["max_same_side_losses"])


