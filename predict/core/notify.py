"""Async non-blocking Telegram notification helper for paper & live trading."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from .util import REPO_ROOT as _REPO_ROOT
from .util import (
    fmt_bjt as fmt_bjt,
)
from .util import (
    fmt_side_cn as fmt_side_cn,
)
from .util import (
    fmt_window_bjt as fmt_window_bjt,
)
from .util import read_dotenv_values

LOG = logging.getLogger("predict.core.notify")


def resolve_telegram_credentials(
    *,
    token: str | None = None,
    chat_id: str | None = None,
    env_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Resolve TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from args, env_path, OS env, or repo .env."""
    explicit_dotenv = read_dotenv_values(env_path) if env_path is not None else {}
    repo_dotenv = read_dotenv_values(_REPO_ROOT / ".env")
    tok = (
        token
        or explicit_dotenv.get("TELEGRAM_BOT_TOKEN")
        or os.environ.get("TELEGRAM_BOT_TOKEN")
        or repo_dotenv.get("TELEGRAM_BOT_TOKEN")
    )
    cid = (
        chat_id
        or explicit_dotenv.get("TELEGRAM_CHAT_ID")
        or os.environ.get("TELEGRAM_CHAT_ID")
        or repo_dotenv.get("TELEGRAM_CHAT_ID")
    )
    return (tok.strip() if tok else None, cid.strip() if cid else None)



class AsyncTelegramNotifier:
    """Non-blocking asyncio queue notifier with optional sticky bottom status card."""

    def __init__(
        self,
        *,
        token: str | None = None,
        chat_id: str | None = None,
        enabled: bool = True,
        env_path: Path | None = None,
        max_queue: int = 200,
        enable_status_card: bool = False,
        card_state_path: Path | None = None,
        card_refresh_secs: float = 20.0,
        card_repost_debounce_secs: float = 1.5,
    ) -> None:
        tok, cid = resolve_telegram_credentials(token=token, chat_id=chat_id, env_path=env_path)
        self._token = tok
        self._chat_id = cid
        self.enabled = bool(enabled and tok and cid)
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=max_queue)
        self.sent_count = 0
        self.failed_count = 0
        self.dropped_count = 0

        self.card_enabled = bool(self.enabled and enable_status_card)
        self._card_state_path = card_state_path
        self._card_refresh_secs = max(float(card_refresh_secs), 5.0)
        self._card_repost_debounce_secs = max(float(card_repost_debounce_secs), 0.0)
        self.card_message_id: int | None = None
        self.card_updates = 0
        self._card_latest_text: str | None = None
        self._card_last_sent_text: str | None = None
        self._card_dirty_bottom = False
        self._card_last_sync_at = 0.0
        self._card_backoff_until = 0.0
        self._last_msg_sent_at = 0.0
        if self.card_enabled:
            self._load_card_state()

    def _load_card_state(self) -> None:
        if self._card_state_path is None or not self._card_state_path.exists():
            return
        try:
            data = json.loads(self._card_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if str(data.get("chat_id")) == str(self._chat_id) and isinstance(
            data.get("message_id"), int
        ):
            self.card_message_id = int(data["message_id"])
            self._card_dirty_bottom = True

    def _save_card_state(self) -> None:
        if self._card_state_path is None:
            return
        try:
            self._card_state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "chat_id": self._chat_id,
                "message_id": self.card_message_id,
            }
            tmp = self._card_state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._card_state_path)
        except OSError:
            pass

    def enqueue(self, text: str) -> bool:
        """Fire-and-forget enqueue; O(1) and never raises."""
        if not self.enabled or not text:
            return False
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped_count += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(text)
            return True
        except asyncio.QueueFull:
            self.dropped_count += 1
            return False

    def update_status_card(self, text: str) -> None:
        """Store latest sticky bottom status card snapshot; O(1) and non-blocking."""
        if not self.card_enabled or not text:
            return
        self._card_latest_text = text

    def _apply_rate_limit(self, resp: httpx.Response, now: float) -> None:
        retry_after = 10.0
        try:
            params = resp.json().get("parameters") or {}
            if "retry_after" in params:
                retry_after = max(float(params["retry_after"]), 1.0)
        except Exception:
            pass
        self._card_backoff_until = now + retry_after

    async def send_once(
        self,
        http: httpx.AsyncClient,
        text: str,
        *,
        disable_notification: bool = False,
        parse_mode: str | None = None,
    ) -> bool:
        if not self.enabled or not self._token or not self._chat_id:
            return False
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        payload: dict[str, Any] = {"chat_id": self._chat_id, "text": text}
        if disable_notification:
            payload["disable_notification"] = "true"
        if parse_mode:
            payload["parse_mode"] = parse_mode
        try:
            resp = await http.post(url, data=payload, timeout=8.0)
            if resp.status_code == 200:
                self.sent_count += 1
                self._card_dirty_bottom = True
                self._last_msg_sent_at = time.monotonic()
                return True
            self.failed_count += 1
            LOG.warning("Telegram 推送 HTTP %s: %s", resp.status_code, resp.text[:160])
            return False
        except Exception as exc:
            self.failed_count += 1
            LOG.warning("Telegram 推送失败: %s", exc)
            return False

    async def _delete_card_best_effort(self, http: httpx.AsyncClient, message_id: int) -> None:
        if not self._token or not self._chat_id:
            return
        url = f"https://api.telegram.org/bot{self._token}/deleteMessage"
        try:
            await http.post(
                url,
                data={"chat_id": self._chat_id, "message_id": str(message_id)},
                timeout=8.0,
            )
        except Exception:
            pass

    async def sync_status_card(self, http: httpx.AsyncClient, *, force: bool = False) -> bool:
        """Edit card in place while idle, or repost silently at bottom after new messages."""
        if not self.card_enabled or not self._token or not self._chat_id:
            return False
        text = self._card_latest_text
        if not text:
            return False
        now = time.monotonic()
        if not force and now < self._card_backoff_until:
            return False

        needs_repost = self.card_message_id is None or self._card_dirty_bottom
        if needs_repost:
            if (
                not force
                and self._last_msg_sent_at > 0.0
                and (now - self._last_msg_sent_at) < self._card_repost_debounce_secs
            ):
                return False
            if self.card_message_id is not None:
                await self._delete_card_best_effort(http, self.card_message_id)
                self.card_message_id = None
            url = f"https://api.telegram.org/bot{self._token}/sendMessage"
            try:
                resp = await http.post(
                    url,
                    data={
                        "chat_id": self._chat_id,
                        "text": text,
                        "disable_notification": "true",
                        "parse_mode": "HTML",
                    },
                    timeout=8.0,
                )
            except Exception as exc:
                LOG.warning("Telegram 状态卡发送失败: %s", exc)
                return False
            if resp.status_code == 200:
                msg_id = None
                try:
                    msg_id = (resp.json().get("result") or {}).get("message_id")
                except Exception:
                    msg_id = None
                if isinstance(msg_id, int):
                    self.card_message_id = msg_id
                    self._save_card_state()
                self._card_dirty_bottom = False
                self._card_last_sent_text = text
                self._card_last_sync_at = now
                self.card_updates += 1
                return True
            if resp.status_code == 429:
                self._apply_rate_limit(resp, now)
            LOG.warning("Telegram 状态卡发送 HTTP %s: %s", resp.status_code, resp.text[:160])
            return False

        if text == self._card_last_sent_text:
            return False
        if not force and (now - self._card_last_sync_at) < self._card_refresh_secs:
            return False

        url = f"https://api.telegram.org/bot{self._token}/editMessageText"
        try:
            resp = await http.post(
                url,
                data={
                    "chat_id": self._chat_id,
                    "message_id": str(self.card_message_id),
                    "text": text,
                    "parse_mode": "HTML",
                },
                timeout=8.0,
            )
        except Exception as exc:
            LOG.warning("Telegram 状态卡刷新失败: %s", exc)
            return False
        if resp.status_code == 200:
            self._card_last_sent_text = text
            self._card_last_sync_at = now
            self.card_updates += 1
            return True
        if resp.status_code == 400:
            body_low = resp.text.lower()
            if "message is not modified" in body_low:
                self._card_last_sent_text = text
                self._card_last_sync_at = now
                return False
            self.card_message_id = None
            self._card_dirty_bottom = True
            self._save_card_state()
            return False
        if resp.status_code == 429:
            self._apply_rate_limit(resp, now)
        LOG.warning("Telegram 状态卡刷新 HTTP %s: %s", resp.status_code, resp.text[:160])
        return False

    async def worker_loop(self, http: httpx.AsyncClient, stop_event: asyncio.Event) -> None:
        if not self.enabled:
            return
        while True:
            try:
                text = await asyncio.wait_for(self._queue.get(), timeout=0.5)
            except TimeoutError:
                if self.card_enabled:
                    await self.sync_status_card(http)
                if stop_event.is_set() and self._queue.empty():
                    break
                continue
            except asyncio.CancelledError:
                break
            await self.send_once(http, text)
            self._queue.task_done()
            await asyncio.sleep(0.15)


def _side_badge(side: str | None) -> str:
    if side == "YES":
        return "📈"
    if side == "NO":
        return "📉"
    return "❔"


def telegram_mode_label(mode_tag: str) -> str:
    """Canonical environment prefix shared by push messages, cards, and command replies."""
    tag = str(mode_tag or "").upper()
    if tag == "LIVE":
        return "💰 实盘"
    if tag == "SHADOW":
        return "👻 影子"
    if tag == "PROBE":
        return "🔍 只读"
    return "🧪 纸盘"


def _fmt_amt(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}u"
    return f"{val:.2f}u"


def _clip_reason(text: str, limit: int = 24) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def format_preopen_decision_msg(
    *,
    row: dict[str, Any],
    mode_tag: str = "PAPER",
) -> str:
    sym = str(row["symbol"])
    action = str(row["action"])
    if action in ("TRADE", "SHADOW"):
        side_ic = _side_badge(row.get("side"))
        stake = float(row.get("stake_usdc") or 0.0)
        px = float(row.get("avg_fill_price") or row.get("ask_price") or 0.0)
        ev = float(row.get("expected_ev") or 0.0) * 100.0
        if action == "TRADE":
            return (
                f"{telegram_mode_label(mode_tag)} · {sym} {side_ic} "
                f"{_fmt_amt(stake)} @{px:.3f} ({ev:+.1f}%)"
            )
        reason = _clip_reason(str(row.get("skip_reason") or "影子"), 18)
        return f"👻 影子 · {sym} {side_ic} {_fmt_amt(stake)} @{px:.3f} · {reason}"
    reason = _clip_reason(str(row.get("skip_reason") or "SKIP"), 28)
    if str(row.get("skip_reason") or "").startswith("实盘未成交"):
        return f"{telegram_mode_label(mode_tag)} · ⚠️ {sym} 拒单 · {reason}"
    return f"{telegram_mode_label(mode_tag)} · ⚪ {sym} · {reason}"


def format_preopen_settlement_msg(
    *,
    item: dict[str, Any],
    up_won: bool,
    is_win: bool,
    pnl_usdc: float,
    mode_tag: str = "PAPER",
    cum_pnl_usdc: float | None = None,
    cum_wins: int | None = None,
    cum_losses: int | None = None,
    collateral_usdc: float | None = None,
    is_shadow: bool = False,
    shadow_reason: str | None = None,
) -> str:
    _ = (up_won, cum_pnl_usdc, cum_wins, cum_losses, shadow_reason)
    sym = str(item["symbol"])
    side_ic = _side_badge(item.get("side"))
    icon = "✅" if is_win else "❌"
    if is_shadow:
        return f"👻 影子{icon} {sym} {side_ic} {pnl_usdc:+.2f}u"
    bal = f" · 💳 {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return f"{icon} {telegram_mode_label(mode_tag)} · {sym} {side_ic} {pnl_usdc:+.2f}u{bal}"


def format_live_redeem_msg(
    *,
    slug: str,
    symbol: str,
    tx_hash: str | None,
    collateral_usdc: float | None,
) -> str:
    _ = (slug, tx_hash)
    bal = f" · 💳 {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return f"💰 实盘赎回 · {symbol}{bal}"


def format_live_halt_msg(*, reason: str, collateral_usdc: float | None = None) -> str:
    bal = f" · 💳 {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return f"💰🚨 实盘熔断 · {_clip_reason(reason, 28)}{bal} · 🧪 纸盘继续"


def format_low_balance_notice_msg(
    *,
    symbol: str,
    reason: str,
    collateral_usdc: float | None = None,
    mode_tag: str = "LIVE",
) -> str:
    _ = (symbol, reason, mode_tag)
    bal = f" {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return f"{telegram_mode_label(mode_tag)} · 💸 余额不足{bal} · 纸盘继续运行"


def format_inplay_trigger_msg(*, row: dict[str, Any]) -> str:
    is_a = str(row["module"]) == "MODULE_A"
    sym = str(row["symbol"])
    parts: list[str] = []
    if row.get("salvage_side") and row.get("salvage_shares"):
        proc = float(row["salvage_net_proceeds"] or 0.0)
        parts.append(f"🔄 +{proc:.2f}u")
    if row.get("snipe_side") and row.get("snipe_shares"):
        snipe_usdc = float(row.get("snipe_stake_usdc") or row.get("snipe_usdc") or 0.0)
        avg_px = float(row.get("snipe_avg_price") or 0.0)
        parts.append(f"{_side_badge(row['snipe_side'])} {_fmt_amt(snipe_usdc)} @{avg_px:.3f}")
    act = " ".join(parts) if parts else "-"
    tag = "反手" if is_a else "捡漏"
    return f"👻⚡ {sym} {tag} {act}"


def format_inplay_settlement_msg(
    *,
    ip: dict[str, Any],
    up_won: bool,
    snipe_won: int | None,
    salvage_delta: float,
    snipe_pnl: float,
) -> str:
    _ = (up_won, snipe_won)
    is_a = str(ip["module"]) == "MODULE_A"
    sym = str(ip["symbol"])
    total_pnl = salvage_delta + snipe_pnl
    icon = "✅" if total_pnl >= 0 else "❌"
    tag = "反手" if is_a else "捡漏"
    return f"👻{icon} {sym} {tag} {total_pnl:+.2f}u"


def _fmt_maker_tier(tier: Any) -> str:
    raw = str(tier or "d5c").strip().lower()
    if raw == "d5c":
        return "-5c"
    if raw == "d3c":
        return "-3c"
    return raw


def format_inplay_maker_fill_msg(
    *,
    row: dict[str, Any],
    cur_ask: float,
    fill_secs_left: float,
) -> str:
    _ = (cur_ask, fill_secs_left)
    sym = str(row["symbol"])
    tier_lbl = _fmt_maker_tier(row.get("tier"))
    side_ic = _side_badge(row.get("side"))
    stake = float(row.get("stake_usdc") or 0.0)
    lim = float(row.get("limit_price") or 0.0)
    return f"👻🎯 {sym} [{tier_lbl}] {side_ic} {_fmt_amt(stake)} @{lim:.2f}"


def format_inplay_maker_settlement_msg(
    *,
    mk: dict[str, Any],
    up_won: bool,
    won: bool,
    pnl_strict: float,
    pnl_rescued: float | None = None,
) -> str:
    _ = up_won
    sym = str(mk["symbol"])
    tier_lbl = _fmt_maker_tier(mk.get("tier"))
    salvaged = int(mk.get("salvaged") or 0) == 1
    eff_pnl = pnl_rescued if (salvaged and pnl_rescued is not None) else pnl_strict
    if salvaged:
        saved = eff_pnl - pnl_strict
        return f"👻🛟 {sym} [{tier_lbl}] {eff_pnl:+.2f}u (省{saved:+.1f}u)"
    icon = "✅" if won else "❌"
    return f"👻{icon} {sym} [{tier_lbl}] {eff_pnl:+.2f}u"


def format_inplay_maker_salvage_msg(
    *,
    row: dict[str, Any],
    p_hold: float,
    salvage_px: float,
    salvage_net_usdc: float,
    secs_left: float,
) -> str:
    _ = (p_hold, salvage_px, secs_left)
    sym = str(row["symbol"])
    tier_lbl = _fmt_maker_tier(row.get("tier"))
    stake = float(row.get("stake_usdc") or 0.0)
    loss_u = salvage_net_usdc - stake
    return f"👻🛟 {sym} [{tier_lbl}] 止损 {loss_u:+.2f}u"


def format_inplay_circuit_breaker_msg(
    *,
    symbols: list[str],
    pause_mins: int,
    reason: str,
) -> str:
    _ = reason
    return f"👻🚨 熔断 {pause_mins}m · {','.join(symbols)}"


def _inplay_total_pnl(module: dict[str, Any]) -> float:
    return float(module.get("total_pnl", module.get("snipe_pnl")) or 0.0)


def format_inplay_shadow_digest_msg(status: dict[str, Any]) -> str:
    """Ultra-compact periodic shadow digest."""
    ip = status.get("inplay_shadow") or {}
    summ = status.get("summary") or {}
    ip_sum = summ.get("inplay_shadow") or {}
    mb = ip_sum.get("module_b") or {}
    mk = summ.get("inplay_maker_shadow") or {}
    by_tier = mk.get("by_tier") or {}
    rg = ip.get("risk_guard") or {}
    blocks = rg.get("guard_blocks") or {}
    blk_tot = sum(int(v or 0) for v in blocks.values())

    lines = [
        "👻📊 影子简报",
        (
            f"⚡ {mb.get('triggered', 0)}笔 "
            f"{mb.get('snipe_wins', 0)}W/{mb.get('snipe_losses', 0)}L "
            f"{_inplay_total_pnl(mb):+.2f}u"
        ),
    ]
    for tier, tm in by_tier.items():
        lbl = _fmt_maker_tier(tier)
        resc_pnl = float(tm.get("rescued_pnl_usdc", tm.get("strict_pnl_usdc")) or 0.0)
        salv = int(tm.get("salvaged") or 0)
        salv_txt = f" 🛟{salv}" if salv else ""
        lines.append(
            f"🎯 {lbl} {tm.get('strict_fills', 0)}/{tm.get('placed', 0)} "
            f"{tm.get('strict_wins', 0)}W/{tm.get('strict_losses', 0)}L {resc_pnl:+.2f}u{salv_txt}"
        )
    if blk_tot > 0:
        lines.append(f"🛡️ 拦截 {blk_tot}")
    return "\n".join(lines)


def _fmt_uptime(hours: Any) -> str:
    if not isinstance(hours, (int, float)):
        return "-"
    if hours < 1.0:
        return f"{int(round(hours * 60))}m"
    return f"{hours:.1f}h"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=False)


def _fmt_u(val: float | None, digits: int = 2) -> str:
    return f"{val:.{digits}f}u" if isinstance(val, (int, float)) else "-"


def _live_state(status: dict[str, Any]) -> tuple[str, str | None]:
    """Collapse the live gate flags into one compact emoji state + optional short detail."""
    if bool(status.get("hard_halted")):
        return "🔴 熔断", _clip_reason(status.get("hard_halt_reason") or "熔断", 24)
    if not bool(status.get("accepting_new", True)):
        return "⏸ 暂停", None
    if not bool(status.get("risk_allowed", True)):
        return "⏸ 风控", _clip_reason(status.get("risk_block_reason") or "风控限制", 24)
    if not bool(status.get("cash_allowed", True)):
        return "⚪ 待命", "余额不足"
    if not bool(status.get("trade_allowed", True)):
        reasons = ";".join(status.get("trade_block_reasons") or ["不可交易"])
        return "⚪ 待命", _clip_reason(reasons, 24)
    bal = status.get("collateral_usdc")
    reserve = float(status.get("min_cash_reserve_usdc") or 2.0)
    eq_pct = status.get("max_equity_pct")
    if isinstance(bal, (int, float)):
        usable = max(0.0, float(bal) - reserve)
        if usable < 2.0:
            return "⚪ 待命", "余额不足"
        if isinstance(eq_pct, (int, float)) and usable * float(eq_pct) < 2.0:
            return "⚪ 待命", "净值上限不足"
    return "🟢 运行", None


def _shadow_totals(status: dict[str, Any]) -> tuple[int, int, float]:
    by_sym = (status.get("summary") or {}).get("by_symbol") or {}
    settled = sum(int(v.get("shadow_settled") or 0) for v in by_sym.values())
    wins = sum(int(v.get("shadow_wins") or 0) for v in by_sym.values())
    pnl = sum(float(v.get("shadow_pnl_usdc") or 0.0) for v in by_sym.values())
    total = sum(int(v.get("shadow_total") or 0) for v in by_sym.values())
    if total <= 0:
        return 0, 0, 0.0
    return settled, wins, pnl


def format_status_card(status: dict[str, Any]) -> str:
    """Ultra-minimal sticky status card (2-4 lines, zero clutter; details via / commands)."""
    mode = str(status.get("mode") or "")
    syms = [str(s).upper() for s in (status.get("symbols") or [])]
    if not syms:
        feeds = status.get("feeds") or {}
        syms = [s for s in ("ETH", "BTC") if s in feeds] or ["ETH", "BTC"]
    sh_settled, sh_wins, sh_pnl = _shadow_totals(status)

    if mode == "real_live":
        state, detail = _live_state(status)
        ls = status.get("live_summary") or {}
        bal_txt = _fmt_u(status.get("collateral_usdc"))
        day_pnl = float(ls.get("utc_daily_pnl_usdc") or 0.0)
        open_n = int(ls.get("filled_open") or 0)
        open_exp = float(ls.get("open_exposure_usdc") or 0.0)
        pending_rd = int(ls.get("redeem_pending_count") or 0)

        head = f"💰 实盘 · {state} · 💳 {bal_txt} · 📅 {day_pnl:+.2f}u"
        if detail:
            head = f"💰 实盘 · {state}({_esc(detail)}) · 💳 {bal_txt} · 📅 {day_pnl:+.2f}u"

        ls_by_sym = ls.get("by_symbol") or {}
        sym_parts: list[str] = []
        if ls_by_sym:
            for sym, v in ls_by_sym.items():
                w = int(v.get("wins") or 0)
                lo = int(v.get("losses") or 0)
                pnl = float(v.get("realized_pnl_usdc") or 0.0)
                sym_parts.append(f"{str(sym).upper()} {w}/{lo} {pnl:+.2f}u")
        else:
            w = int(ls.get("wins") or 0)
            lo = int(ls.get("losses") or 0)
            pnl = float(ls.get("realized_pnl_usdc") or 0.0)
            sym_parts.append(f"{'/'.join(syms)} {w}/{lo} {pnl:+.2f}u")

        lines = [head, " · ".join(sym_parts)]
        extra: list[str] = []
        if open_n:
            extra.append(f"📦 {open_n}笔/{open_exp:.1f}u")
        if pending_rd:
            extra.append(f"⏳ 赎回{pending_rd}")
        if sh_settled > 0 or sh_wins > 0:
            extra.append(f"👻 {sh_wins}/{max(sh_settled - sh_wins, 0)} {sh_pnl:+.2f}u")
        if extra:
            lines.append(" · ".join(extra))
        if (status.get("inplay_shadow") or {}).get("enabled"):
            summ = status.get("summary") or {}
            mb = (summ.get("inplay_shadow") or {}).get("module_b") or {}
            mk = summ.get("inplay_maker_shadow") or {}
            mk_pnl = float(mk.get("rescued_pnl_usdc", mk.get("strict_pnl_usdc")) or 0.0)
            lines.append(
                f"👻⚡ {int(mb.get('triggered') or 0)}笔 {_inplay_total_pnl(mb):+.2f}u"
                f" · 🎯 {int(mk.get('strict_fills') or 0)}笔 {mk_pnl:+.2f}u"
            )
        return "\n".join(lines)

    uptime = _fmt_uptime(status.get("elapsed_hours"))
    by_sym = (status.get("summary") or {}).get("by_symbol") or {}
    sym_parts = []
    for sym, v in by_sym.items():
        w = int(v.get("wins") or 0)
        settled = int(v.get("trades_settled") or 0)
        pnl = float(v.get("total_pnl_usdc") or 0.0)
        sym_parts.append(f"{str(sym).upper()} {w}/{max(settled - w, 0)} {pnl:+.2f}u")
    if (status.get("inplay_shadow") or {}).get("enabled"):
        ip = (status.get("summary") or {}).get("inplay_shadow") or {}
        mb = ip.get("module_b") or {}
        sym_parts.append(
            f"⚡ {int(mb.get('triggered') or 0)}笔 {float(mb.get('total_pnl') or 0.0):+.2f}u"
        )
    lines = [f"🧪 纸盘 · ⏱ {uptime}"]
    if sym_parts:
        lines.append(" · ".join(sym_parts))
    if sh_settled > 0 or sh_wins > 0:
        lines.append(f"👻 {sh_wins}/{max(sh_settled - sh_wins, 0)} {sh_pnl:+.2f}u")
    return "\n".join(lines)


def format_runtime_config_msg(
    *,
    changes: dict[str, dict[str, Any]],
    reason: str | None = None,
    mode_tag: str = "LIVE",
) -> str:
    _ = reason
    parts = [f"{k}={v.get('new')}" for k, v in changes.items()]
    summary = " · ".join(parts) if parts else "无变更"
    return f"⚙️ {telegram_mode_label(mode_tag)} · {summary}"
