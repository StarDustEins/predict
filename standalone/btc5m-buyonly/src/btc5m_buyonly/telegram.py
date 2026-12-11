"""Non-blocking Telegram Bot notifier for standalone btc5m-buyonly telemetry.

Uses a single daemon thread draining a bounded queue so strategy callbacks on the
NautilusTrader event loop never block on HTTP I/O. Automatically disables itself
(pure O(1) no-op) when ``TELEGRAM_BOT_TOKEN`` or ``TELEGRAM_CHAT_ID`` is unset.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping

logger = logging.getLogger(__name__)

_DEFAULT_TAG = "独立Seg1-5u"


def resolve_tg_tag(tag: str | None = None) -> str:
    """Resolve Telegram message tag from explicit arg, ``TG_TAG`` env, or default."""
    if tag is not None and tag.strip():
        return tag.strip()
    env_tag = (os.environ.get("TG_TAG") or "").strip()
    return env_tag or _DEFAULT_TAG


class TelegramNotifier:
    """Thread-safe, bounded-queue Telegram Bot push client."""

    def __init__(
        self,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
        proxy_url: str | None = None,
        enabled: bool = True,
        max_queue: int = 64,
        timeout_sec: float = 8.0,
    ) -> None:
        self._bot_token = (bot_token or "").strip()
        self._chat_id = (chat_id or "").strip()
        self._proxy_url = (proxy_url or "").strip() or None
        self._enabled = bool(enabled and self._bot_token and self._chat_id)
        self._timeout_sec = max(1.0, float(timeout_sec))

        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=max(4, max_queue))
        self._throttle_lock = threading.Lock()
        self._last_sent: dict[str, float] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sent_count: int = 0
        self._error_count: int = 0

        if self._enabled:
            self._opener = self._build_opener(self._proxy_url)
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="btc5m-buyonly-tg-notifier",
                daemon=True,
            )
            self._thread.start()
        else:
            self._opener = None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        proxy_url: str | None = None,
        enabled: bool = True,
    ) -> TelegramNotifier:
        """Construct notifier from environment variables (safe no-op if unset)."""
        source = os.environ if env is None else env
        token = (source.get("TELEGRAM_BOT_TOKEN") or "").strip()
        chat_id = (source.get("TELEGRAM_CHAT_ID") or "").strip()
        resolved_proxy = (
            proxy_url
            or source.get("TELEGRAM_PROXY_URL")
            or source.get("HTTPS_PROXY")
            or source.get("https_proxy")
        )
        return cls(
            bot_token=token,
            chat_id=chat_id,
            proxy_url=resolved_proxy,
            enabled=enabled,
        )

    @staticmethod
    def _build_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
        if proxy_url:
            handler = urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
            return urllib.request.build_opener(handler)
        return urllib.request.build_opener()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def sent_count(self) -> int:
        return self._sent_count

    @property
    def error_count(self) -> int:
        return self._error_count

    def send(self, text: str) -> bool:
        """Enqueue a Telegram message without blocking the caller."""
        if not self._enabled or not text:
            return False
        msg = text.strip()
        if not msg:
            return False
        if len(msg) > 3800:
            msg = msg[:3790] + "\n...(truncated)"
        try:
            self._queue.put_nowait(msg)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(msg)
                return True
            except queue.Empty:
                return False

    def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> bool:
        """Enqueue a message at most once per ``min_interval_sec`` for a given dedup key."""
        if not self._enabled or not text:
            return False
        now = time.monotonic()
        with self._throttle_lock:
            prev = self._last_sent.get(key)
            if prev is not None and (now - prev) < min_interval_sec:
                return False
            self._last_sent[key] = now
            if len(self._last_sent) > 128:
                cutoff = now - max(min_interval_sec, 600.0)
                self._last_sent = {k: ts for k, ts in self._last_sent.items() if ts >= cutoff}
        return self.send(text)

    def send_sync(self, text: str) -> bool:
        """Synchronously send a single message (for CLI smoke checks and shutdown flush)."""
        if not self._enabled or not text:
            return False
        return self._post_message(text.strip())

    def stop(self, *, wait_sec: float = 2.0) -> None:
        """Flush queued messages and stop background worker cleanly."""
        if not self._enabled or self._thread is None:
            return
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=max(0.1, wait_sec))

    def _post_message(self, text: str) -> bool:
        if self._opener is None:
            return False
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        payload = json.dumps(
            {
                "chat_id": self._chat_id,
                "text": text,
                "disable_web_page_preview": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self._timeout_sec) as resp:
                ok = 200 <= getattr(resp, "status", 200) < 300
                if ok:
                    self._sent_count += 1
                else:
                    self._error_count += 1
                return ok
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._error_count += 1
            logger.warning("Telegram sendMessage failed: %s", exc)
            return False

    def _worker_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if item is None:
                break
            self._post_message(item)


_INTENT_LABELS = {
    "BUILD": "开仓",
    "TP_LOCK": "锁利",
    "SOFT_SL": "软止损",
    "HARD_SL": "硬止损",
}


def _short_time(time_bj: str) -> str:
    parts = time_bj.strip().split()
    return parts[-1] if parts else time_bj.strip()


def _fmt_num(val: float, decimals: int = 1) -> str:
    s = f"{val:.{decimals}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _fmt_odds(price: float) -> str:
    if price <= 1e-6:
        return "-"
    return f"{1.0 / price:.2f}x"


def format_fill_alert(
    *,
    mode: str,
    time_bj: str,
    symbol: str,
    interval_mins: int,
    outcome: str,
    amount_usdc: float,
    price: float | None = None,
    qty: float | None = None,
    intent: str | None = None,
    book_up_bid: float | None = None,
    book_up_ask: float | None = None,
    book_dn_bid: float | None = None,
    book_dn_ask: float | None = None,
    tag: str | None = None,
) -> str:
    """Format a clean multi-line mobile-friendly Telegram alert for an executed fill."""
    _ = (book_up_bid, book_up_ask, book_dn_bid, book_dn_ask)
    eff_tag = resolve_tg_tag(tag)
    is_live = mode.upper() == "LIVE"
    icon = "⚡" if is_live else "📝"
    prefix = "实盘" if is_live else "模拟"
    action = _INTENT_LABELS.get((intent or "").upper(), "下单")
    t_str = _short_time(time_bj)

    amt = f"${amount_usdc:.2f}"
    if qty is not None and qty > 0.0:
        amt = f"{amt} ({_fmt_num(qty, 1)}股)"

    lines = [
        f"{icon} [{eff_tag}] {prefix}{action}",
        "",
        f"🕐 {t_str}",
        f"🎯 {symbol.upper()} {interval_mins}m · 买{outcome}",
        f"💵 {amt}",
    ]
    if price is not None and price > 0.0:
        lines.append(f"📈 {_fmt_num(price * 100.0, 1)}¢ · {_fmt_odds(price)}")
    return "\n".join(lines)


def format_window_alert(
    *,
    mode: str,
    time_bj: str,
    symbol: str,
    interval_mins: int,
    side_label: str = "",
    amount_usdc: float,
    net_pnl: float,
    cumulative_pnl: float | None = None,
    wins: int | None = None,
    losses: int | None = None,
    tag: str | None = None,
) -> str:
    """Format a clean multi-line mobile-friendly Telegram alert for a settled window."""
    _ = side_label
    eff_tag = resolve_tg_tag(tag)
    is_live = mode.upper() == "LIVE"
    prefix = "实盘" if is_live else "模拟"
    t_str = _short_time(time_bj)
    target = f"{symbol.upper()} {interval_mins}m"

    if net_pnl > 1e-6:
        dot, pnl_icon = "🟢", "💰"
    elif net_pnl < -1e-6:
        dot, pnl_icon = "🔴", "💸"
    else:
        dot, pnl_icon = "⚪", "➖"

    sign_pnl = f"+${net_pnl:.2f}" if net_pnl >= 0 else f"-${abs(net_pnl):.2f}"
    lines = [
        f"{dot} [{eff_tag}] {prefix}结算",
        "",
        f"🕐 {t_str}",
        f"🎯 {target}",
        f"💵 投入 ${amount_usdc:.2f}",
        f"{pnl_icon} 盈亏 {sign_pnl}",
    ]

    if cumulative_pnl is not None:
        sign_cum = (
            f"+${cumulative_pnl:.2f}" if cumulative_pnl >= 0 else f"-${abs(cumulative_pnl):.2f}"
        )
        lines.append(f"📊 累计 {sign_cum}")
    if wins is not None and losses is not None and (wins + losses) > 0:
        total = wins + losses
        wr = wins / total * 100.0
        lines.append(f"🏆 胜率 {wr:.1f}% ({wins}/{total})")
    return "\n".join(lines)


def format_stats_summary(
    *,
    mode: str,
    time_bj: str,
    symbol: str,
    interval_mins: int,
    traded_windows: int,
    wins: int,
    losses: int,
    total_volume: float,
    total_pnl: float,
    maker_fills: int = 0,
    taker_fills: int = 0,
    merged_shares: float = 0.0,
    max_drawdown: float | None = None,
    extra_line: str | None = None,
    tag: str | None = None,
) -> str:
    """Format periodic or on-demand Telegram performance summary."""
    eff_tag = resolve_tg_tag(tag)
    is_live = mode.upper() == "LIVE"
    prefix = "实盘" if is_live else "模拟"
    wr = (wins / traded_windows * 100.0) if traded_windows > 0 else 0.0
    roi = (total_pnl / total_volume * 100.0) if total_volume > 0 else 0.0
    sign_pnl = f"+${total_pnl:.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):.2f}"
    tot_fills = maker_fills + taker_fills
    maker_pct = (maker_fills / tot_fills * 100.0) if tot_fills > 0 else 0.0

    lines = [
        f"📊 [{eff_tag}] {prefix}统计汇总",
        "",
        f"🕐 {time_bj}",
        f"🎯 {symbol.upper()} {interval_mins}m",
        f"💰 累计盈亏 {sign_pnl} (ROI {roi:+.2f}%)",
        f"🏆 胜率 {wr:.1f}% ({wins}W/{losses}L · 共{traded_windows}窗)",
        f"💵 总投入 ${total_volume:.2f} · 合并 {_fmt_num(merged_shares, 1)}股",
        f"🧾 成交 {tot_fills}笔 (Maker {maker_pct:.1f}% · {maker_fills}M/{taker_fills}T)",
    ]
    if max_drawdown is not None:
        lines.append(f"📉 最大回撤 ${max_drawdown:.2f}")
    if extra_line:
        lines.append(extra_line)
    return "\n".join(lines)


__all__ = [
    "TelegramNotifier",
    "format_fill_alert",
    "format_stats_summary",
    "format_window_alert",
    "resolve_tg_tag",
]
