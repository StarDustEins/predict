"""Non-blocking Telegram Bot notifier for live & paper poly-mm telemetry.

Uses a single daemon thread draining a bounded queue so strategy callbacks on the
NautilusTrader event loop never block on HTTP I/O. Automatically disables itself
(pure O(1) no-op) when ``TELEGRAM_BOT_TOKEN`` or ``TELEGRAM_CHAT_ID`` is unset.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import queue
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, Literal

logger = logging.getLogger(__name__)


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection resolving AF_INET only to bypass blackholed IPv6 routes."""

    def connect(self) -> None:
        infos = socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_STREAM)
        last_err: OSError | None = None
        ctx = getattr(self, "_context", None) or ssl.create_default_context()
        for family, socktype, proto, _, sockaddr in infos:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                if self.timeout is not None:
                    sock.settimeout(self.timeout)
                sock.connect(sockaddr)
                self.sock = ctx.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
        if last_err is not None:
            raise last_err
        super().connect()


class _IPv4HTTPSHandler(urllib.request.HTTPSHandler):
    """urllib HTTPSHandler preferring IPv4 sockets for reliable Telegram API pushes."""

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_IPv4HTTPSConnection, req, context=self._context)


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
        max_retries: int = 3,
        retry_backoff_sec: float = 0.5,
    ) -> None:
        self._bot_token = (bot_token or "").strip()
        self._chat_id = (chat_id or "").strip()
        self._proxy_url = (proxy_url or "").strip() or None
        self._enabled = bool(enabled and self._bot_token and self._chat_id)
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._max_retries = max(1, int(max_retries))
        self._retry_backoff_sec = max(0.0, float(retry_backoff_sec))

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
                name="poly-mm-tg-notifier",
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
        return urllib.request.build_opener(_IPv4HTTPSHandler(context=ssl.create_default_context()))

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
            # Drop oldest queued message to prefer freshest live status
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
            headers={
                "Content-Type": "application/json",
                "Connection": "close",
            },
            method="POST",
        )
        title = text.splitlines()[0][:60] if text else ""
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                with self._opener.open(req, timeout=self._timeout_sec) as resp:
                    status = int(getattr(resp, "status", 200))
                    ok = 200 <= status < 300
                    if ok:
                        self._sent_count += 1
                        print(
                            f"[TG] sent ok (#{self._sent_count}, attempt={attempt}): {title}",
                            file=sys.stderr,
                            flush=True,
                        )
                        return True
                    last_exc = RuntimeError(f"HTTP {status}")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                # Non-retryable 4xx client error (except 429 rate-limit)
                if (
                    isinstance(exc, urllib.error.HTTPError)
                    and 400 <= exc.code < 500
                    and exc.code != 429
                ):
                    break
            if attempt < self._max_retries and self._retry_backoff_sec > 0.0:
                time.sleep(self._retry_backoff_sec * attempt)

        self._error_count += 1
        logger.warning(
            "Telegram sendMessage failed after %d attempt(s) (%s): %s",
            self._max_retries,
            title,
            last_exc,
        )
        print(
            f"[TG] sendMessage FAILED after {self._max_retries} attempt(s) ({title}): {last_exc}",
            file=sys.stderr,
            flush=True,
        )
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


__all__ = [
    "TelegramNotifier",
    "format_circuit_breaker_alert",
    "format_fill_alert",
    "format_service_lifecycle_alert",
    "format_target_header",
    "format_window_alert",
    "resolve_strategy_label",
]


_INTENT_LABELS = {
    "BUILD": "开仓",
    "TP_LOCK": "锁利",
    "SOFT_SL": "软止损",
    "HARD_SL": "硬止损",
}

_LIFECYCLE_EVENTS: dict[str, tuple[str, str]] = {
    "STARTED": ("🚀", "服务启动"),
    "STOPPED": ("⏹️", "服务停止"),
    "SUMMARY": ("📊", "运行摘要"),
}


def _mode_prefix(mode: str) -> tuple[bool, str]:
    """Return ``(is_live, zh_prefix)`` normalized from mode string."""
    is_live = mode.strip().upper() == "LIVE"
    return is_live, ("实盘" if is_live else "模拟")


def _short_time(time_bj: str) -> str:
    """Keep compact HH:MM:SS for single-line mobile headers."""
    parts = time_bj.strip().split()
    return parts[-1] if parts else time_bj.strip()


def _fmt_num(val: float, decimals: int = 1) -> str:
    """Format number without trailing .0 (e.g. 6.0 -> '6', 6.5 -> '6.5')."""
    s = f"{val:.{decimals}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _fmt_odds(price: float) -> str:
    """Format Polymarket binary price (0..1) as decimal odds (1/p)."""
    if price <= 1e-6:
        return "-"
    return f"{1.0 / price:.2f}x"


def _fmt_signed_usdc(val: float) -> str:
    """Format a signed USDC amount (e.g. '+$1.20', '-$3.50'), avoiding '-$0.00'."""
    if val >= 0.0 or abs(val) < 0.005:
        return f"+${abs(val):.2f}"
    return f"-${abs(val):.2f}"


def _render_alert_card(header: str, rows: Sequence[str]) -> str:
    """Render a unified mobile-friendly Telegram card: header + blank line + rows."""
    clean_header = header.strip()
    clean_rows = [row for row in rows if row and row.strip()]
    if not clean_rows:
        return clean_header
    return "\n".join([clean_header, "", *clean_rows])


def resolve_strategy_label(
    *,
    strategy_type: str = "favorite_mm",
    custom_label: str | None = None,
    explicit_default: bool = False,
) -> str | None:
    """Resolve human-readable strategy badge for Telegram alert headers.

    Priority:
    1. Non-empty ``custom_label`` (stripped).
    2. ``"Sniper"`` when ``strategy_type == "mtf_sniper"``.
    3. ``"Favorite-MM"`` when ``explicit_default`` is True.
    4. ``None`` otherwise (backward-compatible default).
    """
    if custom_label is not None:
        cleaned = custom_label.strip()
        if cleaned:
            return cleaned
    if strategy_type.strip().lower() == "mtf_sniper":
        return "Sniper"
    if explicit_default:
        return "Favorite-MM"
    return None


_NUMBER_EMOJIS: tuple[str, ...] = (
    "1️⃣",
    "2️⃣",
    "3️⃣",
    "4️⃣",
    "5️⃣",
    "6️⃣",
    "7️⃣",
    "8️⃣",
    "9️⃣",
    "🔟",
)


def _index_badge(index: int) -> str:
    """Return 1-based keycap emoji badge (1️⃣..🔟), falling back to ``N.``."""
    if 1 <= index <= len(_NUMBER_EMOJIS):
        return _NUMBER_EMOJIS[index - 1]
    return f"{index}."


def _fmt_interval(interval_mins: int) -> str:
    """Format interval minutes compactly (e.g. 5 -> '5m', 60 -> '1h')."""
    if interval_mins >= 60 and interval_mins % 60 == 0:
        return f"{interval_mins // 60}h"
    return f"{interval_mins}m"


def format_target_header(
    symbol: str,
    interval_mins: int,
    strategy_label: str | None = None,
    strategy_id: str | None = None,
) -> str:
    """Format compact market target (e.g. ``BTC 5m``); strategy renders on its own line."""
    _ = (strategy_label, strategy_id)
    sym = symbol.strip().upper()
    return f"{sym} {interval_mins}m"


def _strategy_row(
    strategy_label: str | None = None,
    strategy_id: str | None = None,
) -> str | None:
    """Return dedicated single-line strategy row (e.g. ``🧩 v5-Chop``)."""
    clean_label = (strategy_label or "").strip()
    if clean_label:
        return f"🧩 {clean_label}"
    clean_id = (strategy_id or "").strip()
    if clean_id:
        return f"🧩 {clean_id}"
    return None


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
    strategy_label: str | None = None,
    strategy_id: str | None = None,
) -> str:
    """Format a clean multi-line mobile-friendly Telegram alert for an executed fill."""
    _ = (book_up_bid, book_up_ask, book_dn_bid, book_dn_ask)
    is_live, prefix = _mode_prefix(mode)
    icon = "⚡" if is_live else "📝"
    action = _INTENT_LABELS.get((intent or "").upper(), "下单")
    t_str = _short_time(time_bj)

    amt = f"${amount_usdc:.2f}"
    if qty is not None and qty > 0.0:
        amt = f"{amt} ({_fmt_num(qty, 1)}股)"

    target_str = format_target_header(symbol, interval_mins)
    rows: list[str] = [f"🕐 {t_str}"]
    strat_row = _strategy_row(strategy_label, strategy_id)
    if strat_row is not None:
        rows.append(strat_row)
    rows.append(f"🎯 {target_str} · 买{outcome}")
    rows.append(f"💵 {amt}")
    if price is not None and price > 0.0:
        rows.append(f"📈 {_fmt_num(price * 100.0, 1)}¢ · {_fmt_odds(price)}")
    return _render_alert_card(f"{icon} {prefix}{action}", rows)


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
    strategy_label: str | None = None,
    strategy_id: str | None = None,
) -> str:
    """Format a clean multi-line mobile-friendly Telegram alert for a settled window."""
    _ = side_label  # Aggregate stats pushes strictly by asset+interval (no Up/Down split)
    _is_live, prefix = _mode_prefix(mode)
    t_str = _short_time(time_bj)
    target = format_target_header(symbol, interval_mins)

    if net_pnl > 1e-6:
        dot, pnl_icon = "🟢", "💰"
    elif net_pnl < -1e-6:
        dot, pnl_icon = "🔴", "💸"
    else:
        dot, pnl_icon = "⚪", "➖"

    rows: list[str] = [f"🕐 {t_str}"]
    strat_row = _strategy_row(strategy_label, strategy_id)
    if strat_row is not None:
        rows.append(strat_row)
    rows.extend(
        [
            f"🎯 {target}",
            f"💵 投入 ${amount_usdc:.2f}",
            f"{pnl_icon} 盈亏 {_fmt_signed_usdc(net_pnl)}",
        ]
    )

    if cumulative_pnl is not None:
        rows.append(f"📊 累计 {_fmt_signed_usdc(cumulative_pnl)}")
    if wins is not None and losses is not None and (wins + losses) > 0:
        total = wins + losses
        wr = wins / total * 100.0
        rows.append(f"🏆 胜率 {wr:.1f}% ({wins}/{total})")
    return _render_alert_card(f"{dot} {prefix}结算", rows)


def format_circuit_breaker_alert(
    *,
    mode: str,
    time_bj: str,
    symbol: str,
    interval_mins: int,
    reason_title: str,
    detail_lines: Sequence[str] = (),
    strategy_label: str | None = None,
    strategy_id: str | None = None,
    action_note: str = "已暂停新开仓(BUILD)，保留止盈/止损与撤单",
) -> str:
    """Format a unified mobile-friendly Telegram alert for a risk circuit breaker."""
    is_live, prefix = _mode_prefix(mode)
    mode_tag = "LIVE" if is_live else (mode.strip().upper() or "PAPER")
    t_str = _short_time(time_bj)
    target = format_target_header(symbol, interval_mins)

    rows: list[str] = [f"🕐 {t_str}"]
    strat_row = _strategy_row(strategy_label, strategy_id)
    if strat_row is not None:
        rows.append(strat_row)
    rows.append(f"🎯 {target}")
    rows.append(f"🚫 原因：{reason_title.strip()}")
    for detail in detail_lines:
        cleaned = detail.strip()
        if cleaned:
            rows.append(cleaned)
    clean_note = action_note.strip()
    if clean_note:
        rows.append(f"🛡️ {clean_note}")
    return _render_alert_card(f"🛑 {prefix}风控熔断 · {mode_tag}", rows)


def _format_strategy_summary_line(
    item: Mapping[str, Any],
    *,
    index: int,
    compact_startup: bool = False,
    show_mode_tag: bool = False,
    default_mode: str = "LIVE",
) -> str:
    """Format a single numbered strategy line (e.g. ``1️⃣ v5-Chop · BTC 5m ($25)``)."""
    symbol = str(item.get("symbol") or "?").strip().upper()
    raw_interval = item.get("interval_mins")
    interval_mins = int(raw_interval) if raw_interval is not None else 0
    market = f"{symbol} {_fmt_interval(interval_mins)}"

    raw_label = item.get("label") if "label" in item else item.get("strategy_label")
    raw_type = item.get("strategy_type")
    if raw_label is not None or raw_type:
        label = resolve_strategy_label(
            strategy_type=str(raw_type or "favorite_mm"),
            custom_label=str(raw_label) if raw_label is not None else None,
            explicit_default=False,
        )
    else:
        label = None

    raw_id = item.get("id") if "id" in item else item.get("strategy_id")
    clean_id = str(raw_id).strip() if raw_id is not None else ""
    name = label or clean_id

    badge = _index_badge(index)
    mode_tag = ""
    if show_mode_tag:
        raw_mode = item.get("mode")
        _, item_prefix = _mode_prefix(str(raw_mode) if raw_mode is not None else default_mode)
        mode_tag = f"[{item_prefix}] "

    head = f"{name} · {market}" if name else market
    budget = item.get("budget_usdc")
    if budget is not None:
        head = f"{head} (${_fmt_num(float(budget), 2)})"

    if compact_startup:
        return f"{badge} {mode_tag}{head}"

    parts: list[str] = [head]
    pnl = item.get("pnl")
    wins = item.get("wins")
    losses = item.get("losses")
    has_trades = (
        wins is not None and losses is not None and (int(wins) + int(losses)) > 0
    )
    if pnl is not None and (has_trades or abs(float(pnl)) >= 0.005):
        parts.append(_fmt_signed_usdc(float(pnl)))
    if has_trades and wins is not None and losses is not None:
        w_int, l_int = int(wins), int(losses)
        total = w_int + l_int
        parts.append(f"{w_int}W/{l_int}L ({w_int / total * 100.0:.0f}%)")
    return f"{badge} {mode_tag}" + " · ".join(parts)


def format_service_lifecycle_alert(
    *,
    mode: str,
    event: Literal["STARTED", "STOPPED", "SUMMARY"],
    time_bj: str,
    service_name: str,
    strategies: Sequence[Mapping[str, Any]],
    free_usdc: float | None = None,
    total_pnl: float | None = None,
) -> str:
    """Format a compact mobile-friendly service lifecycle or summary card."""
    _ = service_name
    _is_live, prefix = _mode_prefix(mode)
    ev_key = event.strip().upper()
    icon, title = _LIFECYCLE_EVENTS.get(ev_key, ("ℹ️", f"服务通知 ({ev_key})"))
    t_str = _short_time(time_bj)
    is_startup = ev_key == "STARTED"

    normalized_modes = {
        _mode_prefix(str(item.get("mode") or mode))[1] for item in strategies
    }
    is_mixed = len(normalized_modes) > 1

    rows: list[str] = [f"🕐 {t_str}"]
    if free_usdc is not None:
        bal_label = f"{prefix}余额" if is_mixed else "余额"
        rows.append(f"💵 {bal_label} ${free_usdc:.2f}")
    if not is_startup and total_pnl is not None:
        pnl_label = f"{prefix}累计" if is_mixed else "累计"
        rows.append(f"💰 {pnl_label} {_fmt_signed_usdc(total_pnl)}")

    if strategies:
        for idx, item in enumerate(strategies, start=1):
            rows.append(
                _format_strategy_summary_line(
                    item,
                    index=idx,
                    compact_startup=is_startup,
                    show_mode_tag=is_mixed,
                    default_mode=mode,
                )
            )
    else:
        rows.append("• 无活跃策略")

    header = f"{icon} {title}" if is_mixed else f"{icon} {prefix}{title}"
    return _render_alert_card(header, rows)
