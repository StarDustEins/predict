"""Execution, 10-minute watcher daemon, settlement verifier, and TG callback loop for tail_sweep.

Safety invariants:
- Human confirmation is ALWAYS required before placing any order (no blind auto-buying).
- Before submitting any order, freshly re-verifies Gamma metadata (still open, 6h < rem < 72h,
  low fee <= max_fee_rate, UMA clean) AND live CLOB orderbook depth & tick precision.
- Enforces the 60% capital pool cap minus active open exposure & reserved open buy orders.
- Persists ``status='submitting'`` via atomic SQLite ``BEGIN IMMEDIATE`` BEFORE any HTTP POST.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from ...core.clients import create_secure_client
from ...core.config import load_settings
from ...core.trading import Trader
from .config import DEFAULT_DATA_DIR, TailSweepConfig
from .execution import (
    PoolBudget,
    SweepFillPlan,
    compute_pool_budget,
    official_resolution_yes,
    plan_maker_limit_buy,
    walk_tail_ask_depth,
)
from .notify import (
    TailSweepTelegramClient,
    candidate_inline_keyboard,
    confirm_buy_inline_keyboard,
    format_tail_candidate_msg,
    format_tail_order_msg,
)
from .pricing import (
    evaluate_crypto_tail_safety,
    fetch_binance_spot_and_vol,
    parse_crypto_contract,
)
from .scanner import (
    ScanResult,
    _parse_float,
    _parse_iso_dt,
    _parse_json_list,
    fetch_clob_books_batch,
    fetch_market_by_slug,
    parse_clob_book,
    scan_tail_markets,
)
from .store import TailSweepStore
from .whitelist import (
    BLOCKED_UMA_STATUSES,
    UserWhitelist,
    parse_gamma_fee_schedule,
)

LOG = logging.getLogger("predict.strategies.tail_sweep.runner")

_SAFE_REJECT_SUBSTRINGS = (
    "no orders found to match",
    "order couldn't be fully filled",
    "could not be fully filled",
    "fok_order_not_filled_error",
    "fak_not_filled",
    "fok_not_filled",
    "post-only",
    "post only",
    "not enough balance",
    "min size",
)


@dataclass(frozen=True, slots=True)
class TicketRevalidation:
    """Fresh live market + orderbook + 60% pool revalidation immediately before buying."""

    ok: bool
    reason: str
    ticket: dict[str, Any]
    budget: PoolBudget | None = None
    fill_plan: SweepFillPlan | None = None
    live_best_bid: float | None = None
    live_best_ask: float | None = None
    live_fee_rate: float | None = None
    live_hours_left: float | None = None
    live_uma_status: str | None = None
    live_tick_size: float | None = None
    live_min_shares: float | None = None


def db_path_for(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    return data_dir / "tail_sweep.sqlite3"


def whitelist_path_for(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    return data_dir / "whitelist.json"


def read_wallet_equity_and_cash(
    env_file: Path | None = None,
) -> tuple[float, float, float]:
    """Read ``(total_equity_usdc, available_cash_usdc, reserved_buy_usdc)`` from live wallet."""
    settings = load_settings(env_file)
    if not settings.can_trade:
        raise RuntimeError(
            "缺少交易凭证：请在 .env 中配置 POLYMARKET_PRIVATE_KEY 和 POLYMARKET_DEPOSIT_WALLET"
        )
    with create_secure_client(settings) as client:
        ba = client.get_balance_allowance(asset_type="COLLATERAL")
        cash = float(Decimal(ba.balance) / Decimal(1_000_000))
        reserved = 0.0
        try:
            for order in client.list_open_orders().iter_items():
                if str(getattr(order, "side", "")).upper() == "BUY":
                    orig = float(getattr(order, "original_size", 0) or 0)
                    matched = float(getattr(order, "size_matched", 0) or 0)
                    px = float(getattr(order, "price", 0) or 0)
                    reserved += max(orig - matched, 0.0) * px
        except Exception as exc:
            LOG.warning("读取挂单占款失败，保守忽略: %s", exc)

        portfolio_val = 0.0
        try:
            pv = client.get_portfolio_value(user=settings.deposit_wallet)
            portfolio_val = float(getattr(pv, "value", 0) or 0)
        except Exception:
            portfolio_val = 0.0

    avail_cash = max(cash - reserved, 0.0)
    total_equity = max(cash + portfolio_val, cash)
    return (round(total_equity, 2), round(avail_cash, 2), round(reserved, 2))


def revalidate_ticket(
    *,
    ticket: dict[str, Any],
    store: TailSweepStore,
    config: TailSweepConfig,
    http: httpx.Client,
    total_equity_usdc: float,
    available_cash_usdc: float,
    override_usdc: float | None = None,
    now_utc: datetime | None = None,
) -> TicketRevalidation:
    """Re-verify Gamma metadata, live CLOB book, risk checks, and 60% pool before buying."""
    now = now_utc or datetime.now(UTC)

    risk_paused, risk_reason = store.risk_status(config)
    if risk_paused:
        return TicketRevalidation(False, f"风控暂停: {risk_reason}", ticket)

    if store.has_active_order(ticket["candidate_key"]):
        return TicketRevalidation(False, "该盘口已有活跃/已成交订单（幂等保护）", ticket)

    ev_slug = str(ticket.get("event_slug") or "")
    if ev_slug and store.open_event_order_count(ev_slug) >= config.max_positions_per_event:
        return TicketRevalidation(
            False,
            f"同一事件({ev_slug})未结算持仓已达上限 "
            f"{config.max_positions_per_event} 笔（防相关性爆雷）",
            ticket,
        )

    # 1. Fresh Gamma metadata check
    try:
        m = fetch_market_by_slug(http, str(ticket["slug"]))
    except Exception as exc:
        return TicketRevalidation(False, f"拉取 Gamma 最新盘口失败: {exc}", ticket)

    if m.get("closed") is True or m.get("archived") is True or m.get("acceptingOrders") is False:
        return TicketRevalidation(False, "市场已关闭或暂停接单", ticket)

    uma_status = str(m.get("umaResolutionStatus") or "").strip() or None
    if uma_status and uma_status.lower() in BLOCKED_UMA_STATUSES:
        return TicketRevalidation(False, f"UMA 状态异常({uma_status})，禁止买入", ticket)

    end_dt = _parse_iso_dt(m.get("endDate"))
    if end_dt is None:
        return TicketRevalidation(False, "市场缺少有效结算时间", ticket)
    hours_left = (end_dt - now).total_seconds() / 3600.0
    if not (config.min_hours_to_expiry < hours_left < config.max_hours_to_expiry):
        return TicketRevalidation(
            False,
            f"剩余时间 {hours_left:.2f}h 已不在 "
            f"({config.min_hours_to_expiry}h, {config.max_hours_to_expiry}h) 窗口内",
            ticket,
            live_hours_left=hours_left,
            live_uma_status=uma_status,
        )

    fee_rate, fee_exp, _ = parse_gamma_fee_schedule(m)
    if fee_rate is None or fee_exp is None or fee_exp not in config.allowed_fee_exponents:
        return TicketRevalidation(False, "市场手续费结构缺失或指数异常", ticket)
    if fee_rate > config.max_fee_rate + 1e-12:
        return TicketRevalidation(
            False,
            f"手续费率 {fee_rate * 100:.2f}% 超过低费上限 {config.max_fee_rate * 100:.2f}%",
            ticket,
            live_fee_rate=fee_rate,
            live_hours_left=hours_left,
        )

    # 2. Fresh CLOB orderbook check
    asset_id = str(ticket["asset_id"])
    books = fetch_clob_books_batch(http, [asset_id])
    book_raw = books.get(asset_id)
    if not isinstance(book_raw, dict):
        return TicketRevalidation(False, "CLOB 实时订单簿不可用", ticket)

    best_bid, best_ask, asks, tick_size, min_shares, _ = parse_clob_book(
        book_raw,
        fallback_tick_size=float(ticket.get("tick_size") or 0.01),
        fallback_min_order_size=float(ticket.get("min_order_size") or 5.0),
    )
    if best_bid is None or best_ask is None:
        return TicketRevalidation(False, "CLOB 买一或卖一为空", ticket)

    min_px = (
        config.macro_min_price
        if str(ticket.get("category") or "") == "macro_econ"
        else config.min_price
    )
    if not (
        min_px - 1e-12 <= best_bid <= config.max_price + 1e-12
        and min_px - 1e-12 <= best_ask <= config.max_price + 1e-12
    ):
        return TicketRevalidation(
            False,
            f"实时盘口买一/卖一 ({best_bid:.3f}/{best_ask:.3f}) "
            f"已偏离 [{min_px:.3f}, {config.max_price:.3f}]",
            ticket,
            live_best_bid=best_bid,
            live_best_ask=best_ask,
            live_fee_rate=fee_rate,
            live_hours_left=hours_left,
        )

    # 3. 60% Capital pool budget computation
    open_exp = store.open_exposure_usdc()
    budget = compute_pool_budget(
        total_equity_usdc=total_equity_usdc,
        available_cash_usdc=available_cash_usdc,
        open_exposure_usdc=open_exp,
        config=config,
    )
    target = budget.suggested_target_usdc
    if override_usdc is not None:
        if override_usdc <= 0.0:
            return TicketRevalidation(False, "下单金额必须大于 0", ticket, budget=budget)
        # Never allow manual override to breach 60% pool remaining or spendable cash
        hard_cap = min(
            budget.pool_remaining_usdc, budget.spendable_cash_usdc, config.max_order_usdc
        )
        target = min(float(override_usdc), hard_cap)

    if target <= 0.0:
        return TicketRevalidation(
            False,
            f"60% 扫盘资金池余额或可用现金不足 "
            f"(池剩 ${budget.pool_remaining_usdc:.2f}, 可用现金 ${budget.spendable_cash_usdc:.2f})",
            ticket,
            budget=budget,
            live_best_bid=best_bid,
            live_best_ask=best_ask,
            live_fee_rate=fee_rate,
            live_hours_left=hours_left,
        )

    # 4. Walk live depth / build maker plan
    if config.order_mode == "limit_maker":
        elig_depth = sum(lv.price * lv.size for lv in asks if lv.price <= config.max_price + 1e-12)
        plan = plan_maker_limit_buy(
            best_bid=best_bid,
            best_ask=best_ask,
            eligible_depth_usdc=elig_depth,
            target_usdc=target,
            available_cash_usdc=budget.spendable_cash_usdc,
            min_shares=min_shares,
            tick_size=tick_size,
            hours_to_expiry=hours_left,
            config=config,
        )
    else:
        plan = walk_tail_ask_depth(
            asks,
            target_usdc=target,
            available_cash_usdc=budget.spendable_cash_usdc,
            min_shares=min_shares,
            fee_rate=fee_rate,
            tick_size=tick_size,
            hours_to_expiry=hours_left,
            config=config,
            fee_exponent=fee_exp,
        )

    if plan is None:
        return TicketRevalidation(
            False,
            "实时盘口深度不足、扣费后净利低于门槛或资金不足最小股数",
            ticket,
            budget=budget,
            live_best_bid=best_bid,
            live_best_ask=best_ask,
            live_fee_rate=fee_rate,
            live_hours_left=hours_left,
            live_tick_size=tick_size,
            live_min_shares=min_shares,
        )

    # 5. Live crypto spot+vol fat-tail distance re-check before order submission
    if config.enable_crypto_spot_model and str(ticket.get("category") or "") == "crypto_expiry":
        contract = parse_crypto_contract(str(ticket.get("question") or ""))
        if contract is None:
            return TicketRevalidation(
                False,
                "加密盘口行权价无法解析，拒绝无保护下单",
                ticket,
                budget=budget,
                live_best_bid=best_bid,
                live_best_ask=best_ask,
                live_fee_rate=fee_rate,
                live_hours_left=hours_left,
            )
        sv_map = fetch_binance_spot_and_vol(http, {contract.symbol})
        sv = sv_map.get(contract.symbol)
        if sv is None:
            return TicketRevalidation(
                False,
                f"Binance {contract.symbol.upper()} 现货/波动率暂不可用，拒绝无保护下单",
                ticket,
                budget=budget,
                live_best_bid=best_bid,
                live_best_ask=best_ask,
                live_fee_rate=fee_rate,
                live_hours_left=hours_left,
            )
        safety = evaluate_crypto_tail_safety(
            contract,
            side=str(ticket.get("side") or "YES"),
            spot=sv[0],
            sigma_h=sv[1],
            hours_to_expiry=hours_left,
            unit_cost=plan.unit_cost,
            min_z_european=config.min_crypto_z_european,
            min_z_barrier=config.min_crypto_z_barrier,
            min_fair_prob=config.min_model_fair_prob,
            min_model_edge=config.min_model_edge,
        )
        if not safety.allowed:
            return TicketRevalidation(
                False,
                f"现货肥尾风控拦截: {safety.reason}",
                ticket,
                budget=budget,
                live_best_bid=best_bid,
                live_best_ask=best_ask,
                live_fee_rate=fee_rate,
                live_hours_left=hours_left,
            )

    return TicketRevalidation(
        ok=True,
        reason="实时复验通过",
        ticket=ticket,
        budget=budget,
        fill_plan=plan,
        live_best_bid=best_bid,
        live_best_ask=best_ask,
        live_fee_rate=fee_rate,
        live_hours_left=hours_left,
        live_uma_status=uma_status,
        live_tick_size=tick_size,
        live_min_shares=min_shares,
    )


def execute_ticket(
    *,
    ticket_or_slug: str,
    store: TailSweepStore,
    config: TailSweepConfig,
    execute: bool = False,
    env_file: Path | None = None,
    override_usdc: float | None = None,
    assumed_equity_usdc: float = 1000.0,
    telegram_client: TailSweepTelegramClient | None = None,
) -> dict[str, Any]:
    """Preview (dry-run) or submit a real-money order for a human-confirmed candidate ticket."""
    ticket = store.get_candidate(ticket_or_slug)
    if ticket is None:
        return {"ok": False, "status": "not_found", "reason": f"未找到候选票据: {ticket_or_slug}"}

    if execute:
        total_equity, avail_cash, _ = read_wallet_equity_and_cash(env_file)
    else:
        try:
            total_equity, avail_cash, _ = read_wallet_equity_and_cash(env_file)
        except Exception:
            total_equity = assumed_equity_usdc
            avail_cash = assumed_equity_usdc

    with httpx.Client(timeout=15.0) as http:
        reval = revalidate_ticket(
            ticket=ticket,
            store=store,
            config=config,
            http=http,
            total_equity_usdc=total_equity,
            available_cash_usdc=avail_cash,
            override_usdc=override_usdc,
        )
        if not reval.ok or reval.fill_plan is None or reval.budget is None:
            return {
                "ok": False,
                "status": "revalidation_failed",
                "reason": reval.reason,
                "ticket_id": ticket["ticket_id"],
                "budget": reval.budget,
                "revalidation": reval,
            }

        plan = reval.fill_plan
        if not execute:
            return {
                "ok": True,
                "status": "dry_run",
                "reason": "干跑预览通过（传入 --execute --yes 提交实盘）",
                "ticket_id": ticket["ticket_id"],
                "budget": reval.budget,
                "plan": plan,
                "revalidation": reval,
            }

        # Atomic pre-insert BEFORE any network order submission (Rust store.rs discipline)
        try:
            store.begin_order(
                candidate_key=str(ticket["candidate_key"]),
                ticket_id=str(ticket["ticket_id"]),
                slug=str(ticket["slug"]),
                event_slug=str(ticket["event_slug"]),
                question=str(ticket["question"]),
                condition_id=str(ticket["condition_id"]),
                side=str(ticket["side"]),
                outcome_label=str(ticket["outcome_label"]),
                asset_id=str(ticket["asset_id"]),
                protocol_version=str(ticket["protocol_version"]),
                order_mode=plan.order_mode,
                requested_usdc=plan.amount_usdc,
                requested_shares=plan.shares,
                limit_price=str(plan.limit_price),
                fee_rate=plan.fee_rate,
            )
        except Exception as exc:
            return {
                "ok": False,
                "status": "ledger_blocked",
                "reason": str(exc),
                "ticket_id": ticket["ticket_id"],
            }

        settings = load_settings(env_file)
        try:
            with Trader(settings=settings) as trader:
                if plan.order_mode == "limit_maker":
                    result = trader.place_limit(
                        asset_id=str(ticket["asset_id"]),
                        price=plan.limit_price,
                        size=plan.order_param_value,
                        side="BUY",
                        post_only=True,
                    )
                else:
                    order_type = "FOK" if plan.order_mode == "fok" else "FAK"
                    if plan.order_param_kind == "shares":
                        result = trader.place_market(
                            asset_id=str(ticket["asset_id"]),
                            side="BUY",
                            shares=plan.order_param_value,
                            order_type=order_type,
                            max_price=plan.limit_price,
                        )
                    else:
                        result = trader.place_market(
                            asset_id=str(ticket["asset_id"]),
                            side="BUY",
                            amount=plan.order_param_value,
                            order_type=order_type,
                            max_price=plan.limit_price,
                        )
        except Exception as exc:
            err_s = str(exc)
            err_low = err_s.lower()
            is_safe_reject = any(k in err_low for k in _SAFE_REJECT_SUBSTRINGS)
            st = "rejected" if is_safe_reject else "unknown_after_error"
            store.finish_order(
                candidate_key=str(ticket["candidate_key"]),
                status=st,
                response={"error": err_s, "type": type(exc).__name__},
            )
            if telegram_client and telegram_client.enabled:
                telegram_client.send_message(
                    http,
                    format_tail_order_msg(
                        ticket_id=str(ticket["ticket_id"]),
                        question=str(ticket["question"]),
                        side=str(ticket["side"]),
                        status=st,
                        amount_usdc=plan.amount_usdc,
                        shares=plan.shares,
                        limit_price=str(plan.limit_price),
                        order_mode=plan.order_mode,
                        detail=err_s[:160],
                    ),
                )
            return {
                "ok": False,
                "status": st,
                "reason": err_s[:200],
                "ticket_id": ticket["ticket_id"],
                "plan": plan,
            }

        accepted = bool(getattr(result, "ok", False))
        order_id = str(getattr(result, "order_id", "") or "") or None
        making = float(getattr(result, "making_amount", Decimal("0")) or 0)
        taking = float(getattr(result, "taking_amount", Decimal("0")) or 0)
        order_st = str(getattr(result, "status", "") or "").lower()

        if not accepted:
            rej_msg = str(
                getattr(result, "message", "") or getattr(result, "code", "") or "rejected"
            )
            store.finish_order(
                candidate_key=str(ticket["candidate_key"]),
                status="rejected",
                order_id=order_id,
                response={"ok": False, "message": rej_msg},
            )
            final_status = "rejected"
            detail = rej_msg
        elif plan.order_mode == "limit_maker":
            final_status = "filled" if (taking > 0 and order_st == "matched") else "open_limit"
            avg_px = (making / taking) if (making > 0 and taking > 0) else float(plan.limit_price)
            store.finish_order(
                candidate_key=str(ticket["candidate_key"]),
                status=final_status,
                order_id=order_id,
                filled_usdc=making if making > 0 else plan.amount_usdc,
                filled_shares=taking if taking > 0 else plan.shares,
                avg_fill_price=avg_px,
                response={"ok": True, "status": order_st, "order_id": order_id},
            )
            detail = f"order_id={order_id or '-'}"
        elif making > 0 and taking > 0:
            final_status = "filled"
            avg_px = making / taking
            store.finish_order(
                candidate_key=str(ticket["candidate_key"]),
                status="filled",
                order_id=order_id,
                filled_usdc=round(making, 4),
                filled_shares=round(taking, 4),
                avg_fill_price=round(avg_px, 6),
                response={
                    "ok": True,
                    "status": order_st,
                    "order_id": order_id,
                    "trade_ids": [str(x) for x in getattr(result, "trade_ids", ())],
                },
            )
            detail = f"成交 ${making:.2f} / {taking:.2f}份 (均价 {avg_px:.4f})"
        else:
            final_status = "rejected"
            store.finish_order(
                candidate_key=str(ticket["candidate_key"]),
                status="rejected",
                order_id=order_id,
                response={"ok": True, "status": order_st, "making": making, "taking": taking},
            )
            detail = f"交易所未成交 ({order_st})"

        if telegram_client and telegram_client.enabled:
            telegram_client.send_message(
                http,
                format_tail_order_msg(
                    ticket_id=str(ticket["ticket_id"]),
                    question=str(ticket["question"]),
                    side=str(ticket["side"]),
                    status=final_status,
                    amount_usdc=making if making > 0 else plan.amount_usdc,
                    shares=taking if taking > 0 else plan.shares,
                    limit_price=str(plan.limit_price),
                    order_mode=plan.order_mode,
                    detail=detail,
                ),
            )
        return {
            "ok": final_status in ("filled", "open_limit"),
            "status": final_status,
            "order_id": order_id,
            "reason": detail,
            "ticket_id": ticket["ticket_id"],
            "plan": plan,
            "filled_usdc": making if making > 0 else None,
            "filled_shares": taking if taking > 0 else None,
        }


def settle_pending_orders(
    store: TailSweepStore, *, timeout_secs: float = 12.0
) -> list[dict[str, Any]]:
    """Verify official Polymarket resolution for unsettled orders (Rust ``official_up`` rules)."""
    settled: list[dict[str, Any]] = []
    pending = store.unsettled_orders()
    if not pending:
        return settled

    with httpx.Client(timeout=timeout_secs) as http:
        for order in pending:
            try:
                m = fetch_market_by_slug(http, str(order["slug"]))
            except Exception:
                continue
            prices = _parse_json_list(m.get("outcomePrices"))
            if len(prices) < 2:
                continue
            yp = _parse_float(prices[0])
            np_ = _parse_float(prices[1])
            yes_won = official_resolution_yes(
                closed=bool(m.get("closed")),
                yes_price=yp,
                no_price=np_,
                resolution_status=m.get("resolutionStatus"),
                uma_status=m.get("umaResolutionStatus"),
            )
            if yes_won is None:
                continue
            pnl = store.settle_order(
                candidate_key=str(order["candidate_key"]),
                yes_won=yes_won,
            )
            if pnl is not None:
                settled.append(
                    {
                        "ticket_id": order["ticket_id"],
                        "slug": order["slug"],
                        "side": order["side"],
                        "yes_won": yes_won,
                        "pnl_usdc": pnl,
                    }
                )
    return settled


def run_single_scan_cycle(
    *,
    config: TailSweepConfig,
    store: TailSweepStore,
    user_whitelist: UserWhitelist,
    telegram_client: TailSweepTelegramClient | None = None,
    enable_tg_buttons: bool = False,
    target_order_usdc: float | None = None,
    available_cash_usdc: float | None = None,
) -> tuple[ScanResult, list[dict[str, Any]], int]:
    """Run one Gamma v1+v2 + CLOB scan, persist candidates, and push new alerts to Telegram."""
    result = scan_tail_markets(
        config=config,
        user_whitelist=user_whitelist,
        target_order_usdc=target_order_usdc,
        available_cash_usdc=available_cash_usdc,
    )
    rows = store.record_scan(result)
    pushed = 0
    if telegram_client and telegram_client.enabled:
        with httpx.Client(timeout=12.0) as http:
            for row in rows:
                if not store.should_notify(row, config=config):
                    continue
                msg = format_tail_candidate_msg(row, include_cli_hint=not enable_tg_buttons)
                markup = (
                    candidate_inline_keyboard(str(row["ticket_id"]), float(row["suggested_usdc"]))
                    if enable_tg_buttons
                    else None
                )
                msg_id = telegram_client.send_message(http, msg, reply_markup=markup)
                if msg_id is not None:
                    store.mark_notified(str(row["ticket_id"]), float(row["best_ask"]))
                    pushed += 1
    return result, rows, pushed


def handle_telegram_callback(
    *,
    callback: dict[str, Any],
    http: httpx.Client,
    tg: TailSweepTelegramClient,
    store: TailSweepStore,
    user_whitelist: UserWhitelist,
    wl_path: Path,
    config: TailSweepConfig,
    execute: bool,
    env_file: Path | None,
) -> str | None:
    """Process one authorized Telegram inline-button callback (two-step buy confirmation)."""
    cb_id = str(callback.get("id") or "")
    data = str(callback.get("data") or "")
    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "ts":
        return None
    action, ticket_id = parts[1], parts[2]
    row = store.get_candidate(ticket_id)
    if row is None:
        tg.answer_callback(http, cb_id, f"未找到票据 {ticket_id}")
        return None

    if action == "ign":
        store.set_candidate_status(ticket_id, "ignored")
        tg.answer_callback(http, cb_id, f"已忽略 {ticket_id}")
        return f"Telegram 忽略 {ticket_id}"

    if action == "blk":
        user_whitelist.blocked_slugs.add(str(row["slug"]).lower())
        user_whitelist.save(wl_path)
        store.set_candidate_status(ticket_id, "ignored")
        tg.answer_callback(http, cb_id, f"已永久拉黑 {row['slug']}")
        return f"Telegram 永久拉黑 {row['slug']}"

    if action == "can":
        tg.answer_callback(http, cb_id, "已取消买入")
        return f"Telegram 取消 {ticket_id}"

    if action == "ask":
        if not execute:
            tg.answer_callback(
                http, cb_id, "当前守护进程为只读模式，请在终端执行 buy --execute --yes"
            )
            return f"Telegram 点击买入 {ticket_id}（只读模式拦截）"
        tg.answer_callback(http, cb_id, "请点击二次确认按钮执行买入")
        tg.send_message(
            http,
            f"⚠️ 二次确认 [{ticket_id}]\n"
            f"📌 {row['question']}\n"
            f"买 {row['side']} · 建议 ~${float(row['suggested_usdc']):.2f} "
            f"(限价≤{row['suggested_limit_price']})\n"
            "确认规则无歧义且低费率无争议？",
            reply_markup=confirm_buy_inline_keyboard(ticket_id),
        )
        return f"Telegram 请求二次确认 {ticket_id}"

    if action == "buy":
        if not execute:
            tg.answer_callback(http, cb_id, "只读模式禁止下单")
            return None
        tg.answer_callback(http, cb_id, f"正在实时复验并提交 {ticket_id}...")
        res = execute_ticket(
            ticket_or_slug=ticket_id,
            store=store,
            config=config,
            execute=True,
            env_file=env_file,
            telegram_client=tg,
        )
        return f"Telegram 一键买入 {ticket_id}: {res.get('status')} ({res.get('reason')})"

    return None


def watch_loop(
    *,
    config: TailSweepConfig,
    data_dir: Path = DEFAULT_DATA_DIR,
    telegram: bool = False,
    telegram_approve: bool = False,
    execute: bool = False,
    env_file: Path | None = None,
    max_cycles: int | None = None,
    on_cycle: Any = None,
    on_event: Any = None,
) -> None:
    """Run the 10-minute Gamma v1+v2 scan loop with optional TG push & two-step confirmation."""
    wl_path = whitelist_path_for(data_dir)
    store = TailSweepStore(db_path_for(data_dir))
    tg = TailSweepTelegramClient(env_path=env_file) if telegram else None
    enable_buttons = bool(tg and tg.enabled and telegram_approve)

    cycle = 0
    try:
        while True:
            cycle += 1
            wl = UserWhitelist.load(wl_path)
            target_usdc: float | None = None
            avail_cash: float | None = None
            if execute:
                try:
                    eq, cash, _ = read_wallet_equity_and_cash(env_file)
                    bud = compute_pool_budget(
                        total_equity_usdc=eq,
                        available_cash_usdc=cash,
                        open_exposure_usdc=store.open_exposure_usdc(),
                        config=config,
                    )
                    target_usdc = bud.suggested_target_usdc or config.max_order_usdc
                    avail_cash = max(bud.spendable_cash_usdc, 0.0)
                except Exception as exc:
                    LOG.warning("刷新实盘余额失败，使用默认目标金额预览: %s", exc)

            result, rows, pushed = run_single_scan_cycle(
                config=config,
                store=store,
                user_whitelist=wl,
                telegram_client=tg,
                enable_tg_buttons=enable_buttons,
                target_order_usdc=target_usdc,
                available_cash_usdc=avail_cash,
            )
            settled = settle_pending_orders(store)
            if on_cycle is not None:
                on_cycle(cycle, result, rows, pushed, settled)
            if max_cycles is not None and cycle >= max_cycles:
                break

            deadline = time.monotonic() + config.scan_interval_secs
            with httpx.Client(timeout=15.0) as poll_http:
                while time.monotonic() < deadline:
                    if enable_buttons and tg is not None:
                        callbacks = tg.poll_callbacks(poll_http, timeout=2)
                        for cq in callbacks:
                            wl_live = UserWhitelist.load(wl_path)
                            msg = handle_telegram_callback(
                                callback=cq,
                                http=poll_http,
                                tg=tg,
                                store=store,
                                user_whitelist=wl_live,
                                wl_path=wl_path,
                                config=config,
                                execute=execute,
                                env_file=env_file,
                            )
                            if msg and on_event is not None:
                                on_event(msg)
                    else:
                        time.sleep(min(2.0, max(deadline - time.monotonic(), 0.1)))
    finally:
        store.close()
