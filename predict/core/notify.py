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
from .util import fmt_bjt, fmt_side_cn, fmt_window_bjt, read_dotenv_values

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


def format_preopen_decision_msg(
    *,
    row: dict[str, Any],
    mode_tag: str = "PAPER",
) -> str:
    sym = str(row["symbol"])
    win_str = fmt_window_bjt(int(row["start_epoch"]), int(row["end_epoch"]))
    action = str(row["action"])
    if action in ("TRADE", "SHADOW"):
        side = fmt_side_cn(row.get("side"))
        stake = float(row.get("stake_usdc") or 0.0)
        px = float(row.get("avg_fill_price") or row.get("ask_price") or 0.0)
        p_mod = float(row.get("p_model") or 0.0)
        ev = float(row.get("expected_ev") or 0.0)
        stats = f"p={p_mod * 100:.1f}% · EV{ev * 100:+.1f}%"
        if action == "TRADE":
            return (
                f"🟢 {mode_tag} 开仓 {sym} · 买 {side} {stake:.2f}u@{px:.3f}\n"
                f"{stats} · {win_str}"
            )
        reason = str(row.get("skip_reason") or "影子信号")
        return (
            f"👻 {mode_tag} 影子信号 {sym} · 拟买 {side} {stake:.2f}u@{px:.3f}\n"
            f"{stats} · 未实盘({reason}) · {win_str}"
        )
    reason = str(row.get("skip_reason") or "SKIP")
    if reason.startswith("实盘未成交"):
        return f"⚠️ {mode_tag} 拒单 {sym} · {reason} · {win_str}"
    return f"⚪ {mode_tag} 跳过 {sym} · {reason} · {win_str}"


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
    sym = str(item["symbol"])
    win_str = fmt_window_bjt(int(item["start_epoch"]), int(item["end_epoch"]))
    side = fmt_side_cn(item.get("side"))
    px = float(item.get("avg_fill_price") or item.get("ask_price") or 0.0)
    stake = float(item.get("stake_usdc") or 0.0)
    outcome = "UP" if up_won else "DOWN"
    icon = "✅" if is_win else "❌"
    st = "WIN" if is_win else "LOSS"
    if is_shadow:
        reason_txt = str(shadow_reason or item.get("skip_reason") or "").strip()
        tail = f" · 原因:{reason_txt}" if reason_txt else ""
        return (
            f"👻{icon} {mode_tag} 影子结算 {sym} · {outcome} 模拟{st} {pnl_usdc:+.2f}u\n"
            f"拟买 {side} {stake:.2f}u@{px:.3f}{tail} · {win_str}"
        )

    return (
        f"{icon} {mode_tag} 结算 {sym} · {outcome} {st} {pnl_usdc:+.2f}u\n"
        f"买 {side} {stake:.2f}u@{px:.3f} · {win_str}"
    )


def format_live_redeem_msg(
    *,
    slug: str,
    symbol: str,
    tx_hash: str | None,
    collateral_usdc: float | None,
) -> str:
    _ = slug
    short_tx = (
        f"{tx_hash[:8]}..{tx_hash[-4:]}"
        if tx_hash and len(tx_hash) > 14
        else (tx_hash or "ok")
    )
    bal = f"{collateral_usdc:.2f}u" if collateral_usdc is not None else "-"
    return f"💰 LIVE 赎回 {symbol} · 成功 ({short_tx}) · 余额 {bal}"


def format_live_halt_msg(*, reason: str, collateral_usdc: float | None = None) -> str:
    bal = f" · 余额 {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return f"🚨 LIVE 熔断 · 停止新开仓\n{reason}{bal} · {fmt_bjt()}"


def format_inplay_trigger_msg(*, row: dict[str, Any]) -> str:
    title = "模块A 跳车+反手" if str(row["module"]) == "MODULE_A" else "模块B 尾盘捡漏"
    sym = str(row["symbol"])
    secs_left = float(row.get("secs_left") or 0.0)
    parts: list[str] = []
    if row.get("salvage_side") and row.get("salvage_shares"):
        proc = float(row["salvage_net_proceeds"] or 0.0)
        parts.append(f"平 {fmt_side_cn(row['salvage_side'])} +{proc:.2f}u")
    if row.get("snipe_side") and row.get("snipe_shares"):
        snipe_usdc = float(row.get("snipe_stake_usdc") or row.get("snipe_usdc") or 0.0)
        parts.append(
            f"买 {fmt_side_cn(row['snipe_side'])} "
            f"{snipe_usdc:.2f}u@{float(row.get('snipe_avg_price') or 0.0):.3f}"
        )
    decision_txt = " / ".join(parts) if parts else "无动作"
    ev = float(row.get("expected_ev") or 0.0) * 100
    comp = float(row.get("total_compute_us") or 0.0)
    return (
        f"👻 [SHADOW] ⚡ {title} {sym} · 剩{secs_left:.0f}s\n"
        f"{decision_txt} · EV{ev:+.1f}% · {comp:.0f}us"
    )


def format_inplay_settlement_msg(
    *,
    ip: dict[str, Any],
    up_won: bool,
    snipe_won: int | None,
    salvage_delta: float,
    snipe_pnl: float,
) -> str:
    title = "模块A" if str(ip["module"]) == "MODULE_A" else "模块B"
    sym = str(ip["symbol"])
    win_str = fmt_window_bjt(int(ip["start_epoch"]), int(ip["end_epoch"]))
    total_pnl = salvage_delta + snipe_pnl
    icon = "✅" if total_pnl >= 0 else "❌"
    outcome = "UP" if up_won else "DOWN"
    st = "WIN" if snipe_won == 1 else ("LOSS" if snipe_won == 0 else "NA")
    parts: list[str] = []
    if ip.get("salvage_side") and ip.get("salvage_shares"):
        parts.append(f"平 {fmt_side_cn(ip['salvage_side'])}")
    if ip.get("snipe_side") and ip.get("snipe_shares"):
        avg = float(ip.get("snipe_avg_price") or 0.0)
        parts.append(f"买 {fmt_side_cn(ip['snipe_side'])}@{avg:.3f}")
    decision_txt = " / ".join(parts) if parts else "无动作"
    return (
        f"👻 [SHADOW] {icon} {title} 结算 {sym} · {outcome} {st} 合{total_pnl:+.2f}u\n"
        f"{decision_txt} · 跳车{salvage_delta:+.2f}u / 捡漏{snipe_pnl:+.2f}u · {win_str}"
    )


def _fmt_ms(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{int(round(val))}ms"
    return "-"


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


def _stat_table(rows: list[tuple[str, str, str, str, str]]) -> str:
    """Fixed-width ASCII table rendered inside Telegram ``<pre>`` for alignment."""
    lines = [f"{'SYM':<7}{'N':>4} {'W/L':>7} {'WR%':>6} {'PnL':>9}"]
    for name, n, wl, wr, pnl in rows:
        lines.append(f"{name:<7}{n:>4} {wl:>7} {wr:>6} {pnl:>9}")
    return "<pre>" + "\n".join(lines) + "</pre>"


def _wl_wr(wins: int, losses: int) -> tuple[str, str]:
    settled = wins + losses
    wl = f"{wins}/{losses}"
    wr = f"{wins / settled * 100.0:.1f}" if settled > 0 else "-"
    return wl, wr


def _live_state(status: dict[str, Any]) -> tuple[str, str | None]:
    """Collapse the live gate flags into one state label + optional short reason."""
    if bool(status.get("hard_halted")):
        return "🔴 已熔断", str(status.get("hard_halt_reason") or "熔断")
    if not bool(status.get("accepting_new", True)):
        return "👻 影子采集", None
    if not bool(status.get("risk_allowed", True)):
        return "🟡 暂停开仓", str(status.get("risk_block_reason") or "风控限制")
    if not bool(status.get("cash_allowed", True)):
        return "👻 影子待命", str(status.get("cash_block_reason") or "余额不足")
    if not bool(status.get("trade_allowed", True)):
        reasons = ";".join(status.get("trade_block_reasons") or ["不可交易"])
        return "👻 影子待命", reasons
    bal = status.get("collateral_usdc")
    reserve = float(status.get("min_cash_reserve_usdc") or 2.0)
    eq_pct = status.get("max_equity_pct")
    if isinstance(bal, (int, float)):
        usable = max(0.0, float(bal) - reserve)
        if usable < 2.0:
            return "👻 影子待命", f"余额不足({float(bal):.2f}u)"
        if isinstance(eq_pct, (int, float)) and usable * float(eq_pct) < 2.0:
            return "👻 影子待命", f"净值上限不足({usable * float(eq_pct):.2f}u)"
    return "🟢 运行中", None


def _feed_line(status: dict[str, Any], syms: list[str]) -> str:
    feeds = status.get("feeds") or {}
    parts = [f"CLOB {_fmt_ms(feeds.get('clob_age_ms'))}"]
    for sym in syms:
        sf = feeds.get(sym) or {}
        p_ms = _fmt_ms(sf.get("perp_age_ms"))
        c_ms = _fmt_ms(sf.get("chainlink_age_ms"))
        parts.append(f"{sym} p{p_ms}/c{c_ms}")
    return "📡 " + " · ".join(parts)


def format_status_card(status: dict[str, Any]) -> str:
    """Compact sticky status card: one table row per strategy, minimal chrome.

    Rendered with Telegram HTML parse mode; the per-strategy stats table sits in
    a ``<pre>`` block so columns stay aligned.
    """
    from ..strategies.preopen_alpha.profiles import SERVICE_VARIANT

    mode = str(status.get("mode") or "")
    variant = _esc(status.get("strategy_variant") or SERVICE_VARIANT)
    pid = status.get("pid")
    uptime = _fmt_uptime(status.get("elapsed_hours"))
    syms = [str(s).upper() for s in (status.get("symbols") or [])]
    if not syms:
        feeds = status.get("feeds") or {}
        syms = [s for s in ("ETH", "BTC") if s in feeds] or ["ETH", "BTC"]
    ts_val = status.get("ts")
    ts_str = fmt_bjt(ts_val if isinstance(ts_val, (int, float)) else None)
    tg = status.get("telegram") or {}
    footer = f"🕐 {ts_str} · TG {int(tg.get('sent') or 0)}/{int(tg.get('failed') or 0)}"

    summary = status.get("summary") or {}
    by_sym = summary.get("by_symbol") or {}
    sh_tot = sum(int(v.get("shadow_total") or 0) for v in by_sym.values())
    sh_set = sum(int(v.get("shadow_settled") or 0) for v in by_sym.values())
    sh_w = sum(int(v.get("shadow_wins") or 0) for v in by_sym.values())
    sh_pnl = sum(float(v.get("shadow_pnl_usdc") or 0.0) for v in by_sym.values())

    if mode == "real_live":
        state, detail = _live_state(status)
        ls = status.get("live_summary") or {}
        ls_by_sym = ls.get("by_symbol") or {}
        rows: list[tuple[str, str, str, str, str]] = []
        if ls_by_sym:
            for sym, v in ls_by_sym.items():
                w, l_ = int(v.get("wins") or 0), int(v.get("losses") or 0)
                wl, wr = _wl_wr(w, l_)
                rows.append(
                    (
                        _esc(str(sym).upper())[:7],
                        str(w + l_),
                        wl,
                        wr,
                        f"{float(v.get('realized_pnl_usdc') or 0.0):+.2f}",
                    )
                )
        else:
            w, l_ = int(ls.get("wins") or 0), int(ls.get("losses") or 0)
            wl, wr = _wl_wr(w, l_)
            rows.append(
                (
                    ",".join(syms)[:7],
                    str(w + l_),
                    wl,
                    wr,
                    f"{float(ls.get('realized_pnl_usdc') or 0.0):+.2f}",
                )
            )
        if sh_tot > 0:
            wl, wr = _wl_wr(sh_w, max(sh_set - sh_w, 0))
            rows.append(("SHADOW", str(sh_tot), wl, wr, f"{sh_pnl:+.2f}"))

        bal_txt = _fmt_u(status.get("collateral_usdc"))
        open_n = int(ls.get("filled_open") or 0)
        open_exp = float(ls.get("open_exposure_usdc") or 0.0)
        day_pnl = float(ls.get("utc_daily_pnl_usdc") or 0.0)
        day_lim = float(status.get("daily_loss_limit_usdc") or 20.0)
        redeemed = int(ls.get("redeemed_count") or 0)
        pending_rd = int(ls.get("redeem_pending_count") or 0)
        day_line = f"📅 今日 {day_pnl:+.2f}u (限-{day_lim:.0f}u) · 持仓 {open_n}笔/{open_exp:.2f}u"
        if redeemed or pending_rd:
            day_line += f" · 赎回 {redeemed}" + (f"(待{pending_rd})" if pending_rd else "")

        lines = [f"📊 LIVE · {variant}", f"{state} · PID {pid} · {uptime} · 余额 {bal_txt}"]
        if detail:
            lines.append(f"🛡 {_esc(detail)}")
        lines.append(_stat_table(rows))
        lines.append(day_line)
        lines.append(_feed_line(status, syms))
        lines.append(footer)
        return "\n".join(lines)

    rows = []
    for sym, v in by_sym.items():
        w = int(v.get("wins") or 0)
        settled = int(v.get("trades_settled") or 0)
        wl, wr = _wl_wr(w, max(settled - w, 0))
        rows.append(
            (
                _esc(str(sym).upper())[:7],
                str(settled),
                wl,
                wr,
                f"{float(v.get('total_pnl_usdc') or 0.0):+.2f}",
            )
        )
    if sh_tot > 0:
        wl, wr = _wl_wr(sh_w, max(sh_set - sh_w, 0))
        rows.append(("SHADOW", str(sh_tot), wl, wr, f"{sh_pnl:+.2f}"))
    if (status.get("inplay_shadow") or {}).get("enabled"):
        ip = summary.get("inplay_shadow") or {}
        for label, key in (("MOD-A", "module_a"), ("MOD-B", "module_b")):
            mod = ip.get(key) or {}
            n = int(mod.get("triggered") or 0)
            pnl = float(mod.get("total_pnl") or 0.0)
            rows.append((label, str(n), "-", "-", f"{pnl:+.2f}"))

    lines = [f"📊 PAPER · {variant}", f"🟢 运行中 · PID {pid} · {uptime}"]
    if rows:
        lines.append(_stat_table(rows))
    lines.append(_feed_line(status, syms))
    lines.append(footer)
    return "\n".join(lines)


def format_runtime_config_msg(
    *,
    changes: dict[str, dict[str, Any]],
    reason: str | None = None,
    mode_tag: str = "LIVE",
) -> str:
    parts = [f"{k}: {v.get('old')} -> {v.get('new')}" for k, v in changes.items()]
    summary = " | ".join(parts) if parts else "无变更"
    note = f" ({reason})" if reason else ""
    return (
        f"⚙️ {mode_tag} 动态调参 · {summary}\n"
        f"热加载生效{note} · {fmt_bjt()}"
    )
