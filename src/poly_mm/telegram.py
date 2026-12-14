"""Non-blocking Telegram Bot notifier for live & paper poly-mm telemetry.

Uses a single daemon thread draining a bounded queue so strategy callbacks on the
NautilusTrader event loop never block on HTTP I/O. Automatically disables itself
(pure O(1) no-op) when ``TELEGRAM_BOT_TOKEN`` or ``TELEGRAM_CHAT_ID`` is unset.
"""

from __future__ import annotations

import http.client
import inspect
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
from collections.abc import Callable, Mapping, Sequence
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
    "TelegramCommandPoller",
    "TelegramNotifier",
    "format_circuit_breaker_alert",
    "format_daily_maintenance_card",
    "format_fill_alert",
    "format_paper_monitors_card",
    "format_risk_allocation_card",
    "format_risk_tier_change_alert",
    "format_service_lifecycle_alert",
    "format_service_status_card",
    "format_target_header",
    "format_tg_help_card",
    "format_window_alert",
    "resolve_strategy_label",
]


_BOT_COMMANDS: tuple[tuple[str, str], ...] = (
    ("summary", "查看周期运行汇总（实盘 + 模拟纸盘）"),
    ("risk", "查看动态风控分池、下注档位与纸盘降级状态"),
    ("daily", "查看最近一次每日 06:00 运维与盈利兑换记录"),
    ("paper", "查看模拟纸盘明细（ETH / SOL 5m）"),
    ("status", "查看服务运行状态与余额"),
    ("pause", "暂停策略：停止新的实盘建仓"),
    ("resume", "恢复未降级策略的开仓"),
    ("demote", "把策略降为纸盘"),
    ("promote", "把策略升为观察仓"),
    ("quota", "设定或清除策略实盘配额"),
    ("help", "显示全部可用指令"),
)

_COMMAND_ALIASES: dict[str, str] = {
    "/summary": "summary",
    "/s": "summary",
    "/report": "summary",
    "/周期": "summary",
    "/汇总": "summary",
    "/risk": "risk",
    "/r": "risk",
    "/风控": "risk",
    "/daily": "daily",
    "/ops": "daily",
    "/运维": "daily",
    "/巡检": "daily",
    "/paper": "paper",
    "/p": "paper",
    "/纸盘": "paper",
    "/模拟": "paper",
    "/status": "status",
    "/状态": "status",
    "/pause": "pause",
    "/暂停": "pause",
    "/resume": "resume",
    "/恢复": "resume",
    "/demote": "demote",
    "/降级": "demote",
    "/promote": "promote",
    "/升级": "promote",
    "/quota": "quota",
    "/配额": "quota",
    "/设配额": "quota",
    "/help": "help",
    "/start": "help",
    "/帮助": "help",
}


class TelegramCommandPoller:
    """Authorized, fail-open Telegram Bot command poller (``getUpdates`` long-polling).

    Only responds to commands arriving from ``notifier._chat_id``; all other chats,
    non-command text, and stale backlog messages before startup are silently ignored.
    """

    def __init__(
        self,
        notifier: TelegramNotifier,
        handlers: Mapping[str, Callable[..., str]],
        *,
        poll_timeout_sec: int = 15,
    ) -> None:
        self._notifier = notifier
        self._handlers = {k.strip().lower(): v for k, v in handlers.items()}
        self._poll_timeout_sec = max(1, int(poll_timeout_sec))
        self._offset: int | None = None
        self._menu_registered: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self._notifier.enabled and self._notifier._opener is not None)

    @staticmethod
    def split_command(text: str) -> tuple[str, str] | None:
        """Return ``(canonical_command, remainder)`` from raw message text."""
        stripped = (text or "").strip()
        if not stripped.startswith("/"):
            return None
        parts = stripped.split(maxsplit=1)
        base = parts[0].split("@", 1)[0].lower()
        cmd = _COMMAND_ALIASES.get(base)
        if cmd is None:
            return None
        arg = parts[1].strip() if len(parts) > 1 else ""
        return cmd, arg

    @staticmethod
    def normalize_command(text: str) -> str | None:
        """Extract canonical command name from raw message text (e.g. '/summary@Bot')."""
        parsed = TelegramCommandPoller.split_command(text)
        return parsed[0] if parsed is not None else None

    def dispatch_command(self, text: str) -> str | None:
        """Return reply card for a recognized command text, or ``None`` if unrecognized."""
        parsed = self.split_command(text)
        if parsed is None:
            return None
        cmd, arg = parsed
        handler = self._handlers.get(cmd)
        if handler is None:
            return None
        return _invoke_command_handler(handler, arg)

    def _api_post(self, method: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        opener = self._notifier._opener
        if opener is None or not self._notifier._bot_token:
            return {}
        url = f"https://api.telegram.org/bot{self._notifier._bot_token}/{method}"
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(body)
        return parsed if isinstance(parsed, dict) else {}

    def register_menu(self) -> bool:
        """Register ``/summary``, ``/paper``, ``/status``, ``/help`` in Telegram's bot menu."""
        if not self.enabled or self._menu_registered:
            return self._menu_registered
        try:
            cmds = [{"command": cmd, "description": desc} for cmd, desc in _BOT_COMMANDS]
            res = self._api_post("setMyCommands", {"commands": cmds}, timeout=8.0)
            self._menu_registered = bool(res.get("ok"))
            return self._menu_registered
        except Exception as exc:
            logger.debug("Telegram setMyCommands failed (non-fatal): %s", exc)
            return False

    def drain_backlog(self) -> int:
        """Advance update offset past any stale commands queued before service startup."""
        if not self.enabled:
            return 0
        try:
            res = self._api_post(
                "getUpdates",
                {"timeout": 0, "limit": 100, "allowed_updates": ["message"]},
                timeout=8.0,
            )
            updates = res.get("result") or []
            if isinstance(updates, list) and updates:
                max_id = max(int(u.get("update_id", 0)) for u in updates if isinstance(u, dict))
                self._offset = max_id + 1
                return len(updates)
        except Exception as exc:
            logger.debug("Telegram drain_backlog failed (non-fatal): %s", exc)
        return 0

    def handle_updates(self, updates: Sequence[Mapping[str, Any]]) -> list[str]:
        """Process fetched update payloads, enforcing strict ``chat_id`` authorization."""
        replies: list[str] = []
        allowed_chat = self._notifier._chat_id
        for upd in updates:
            uid = upd.get("update_id")
            if isinstance(uid, int):
                self._offset = max(self._offset or 0, uid + 1)
            msg = upd.get("message")
            if not isinstance(msg, Mapping):
                continue
            chat = msg.get("chat")
            chat_id = str(chat.get("id", "")) if isinstance(chat, Mapping) else ""
            if not allowed_chat or chat_id != allowed_chat:
                continue
            text = msg.get("text")
            if not isinstance(text, str):
                continue
            reply = self.dispatch_command(text)
            if reply:
                self._notifier.send(reply)
                replies.append(reply)
        return replies

    def fetch_updates(self) -> list[dict[str, Any]]:
        """Execute one blocking ``getUpdates`` HTTP long-poll (safe in worker thread).

        Does NOT invoke command handlers or touch any PyO3 Strategy objects; callers
        MUST pass the returned updates to :meth:`handle_updates` on the main event loop.
        """
        if not self.enabled:
            return []
        payload: dict[str, Any] = {
            "timeout": self._poll_timeout_sec,
            "limit": 20,
            "allowed_updates": ["message"],
        }
        if self._offset is not None:
            payload["offset"] = self._offset
        res = self._api_post(
            "getUpdates",
            payload,
            timeout=float(self._poll_timeout_sec) + 8.0,
        )
        updates = res.get("result") or []
        if not isinstance(updates, list):
            return []
        return [u for u in updates if isinstance(u, dict)]

    def poll_once(self) -> list[str]:
        """Convenience synchronous fetch + dispatch (use only on main thread or tests)."""
        updates = self.fetch_updates()
        if not updates:
            return []
        return self.handle_updates(updates)


def _invoke_command_handler(handler: Callable[..., str], argument: str) -> str:
    """Call a zero-arg card handler or a one-arg control handler."""
    try:
        params = [
            p
            for p in inspect.signature(handler).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return handler()
    if not params:
        return handler()
    return handler(argument)


_INTENT_LABELS = {
    "BUILD": "开仓",
    "TP_LOCK": "锁利",
    "SOFT_SL": "软止损",
    "HARD_SL": "硬止损",
    "EXIT": "平仓",
}

_LIFECYCLE_EVENTS: dict[str, tuple[str, str]] = {
    "STARTED": ("🚀", "服务启动"),
    "STOPPED": ("⏹️", "服务停止"),
    "SUMMARY": ("📊", "周期汇总"),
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


_CARD_DIVIDER = "━━━━━━━━━━━━━━━━━━"


def _fmt_bar(ratio: float, *, width: int = 5) -> str:
    """Render a compact mobile-safe Unicode progress / win-rate bar (e.g. ``▮▮▮▮▯``)."""
    w = max(1, int(width))
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = max(0, min(w, int(round(clamped * w))))
    return ("▮" * filled) + ("▯" * (w - filled))


def _fmt_risk_tier_tag(risk_tier: str | None) -> str:
    """Render a compact status badge for a strategy's portfolio risk tier."""
    if not risk_tier:
        return ""
    tier_s = str(risk_tier).strip().upper()
    if tier_s == "PROFIT":
        return " [🟢 PROFIT]"
    if tier_s == "WARMUP":
        return " [🟡 WARMUP]"
    if tier_s == "SMALL_LOSS":
        return " [🟠 最小池]"
    if tier_s == "DEMOTED_PAPER":
        return " [🧊 降级纸盘]"
    if tier_s == "ELIMINATED":
        return " [⛔ 已淘汰]"
    return ""


def _render_alert_card(header: str, rows: Sequence[str]) -> str:
    """Render a unified mobile-friendly Telegram card: header + blank line + rows."""
    clean_header = header.strip()
    clean_rows = [row for row in rows if row and row.strip()]
    if not clean_rows:
        return clean_header
    return "\n".join([clean_header, "", *clean_rows])


def _render_framed_card(header: str, lines: Sequence[str]) -> str:
    """Render a structured Telegram card with a crisp horizontal divider under the title."""
    clean_header = header.strip()
    if not lines:
        return clean_header
    return "\n".join([clean_header, _CARD_DIVIDER, *lines])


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
    """Format interval minutes compactly (e.g. 5 -> '5m', 60 -> '1h', 1440 -> '1d')."""
    if interval_mins >= 1440 and interval_mins % 1440 == 0:
        return f"{interval_mins // 1440}d"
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
    side: str | None = None,
    market: str | None = None,
    note: str | None = None,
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

    target_str = market.strip() if market and market.strip() else format_target_header(
        symbol, interval_mins
    )
    verb = "卖" if (side or "").strip().upper() == "SELL" else "买"
    rows: list[str] = [f"🕐 {t_str} BJ", _CARD_DIVIDER]
    strat_row = _strategy_row(strategy_label, strategy_id)
    if strat_row is not None:
        rows.append(strat_row)
    rows.append(f"🎯 {target_str} · {verb}{outcome}")
    rows.append(f"💵 {amt}")
    if price is not None and price > 0.0:
        rows.append(f"📈 {_fmt_num(price * 100.0, 1)}¢ · {_fmt_odds(price)}")
    if note and note.strip():
        rows.append(note.strip())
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

    rows: list[str] = [f"🕐 {t_str} BJ", _CARD_DIVIDER]
    strat_row = _strategy_row(strategy_label, strategy_id)
    if strat_row is not None:
        rows.append(strat_row)
    amt_line = f"💵 投入 ${amount_usdc:.2f}"
    if amount_usdc > 1e-6:
        roi_pct = net_pnl / amount_usdc * 100.0
        amt_line = f"{amt_line} · ROI {roi_pct:+.1f}%"
    rows.extend(
        [
            f"🎯 {target}",
            amt_line,
            f"{pnl_icon} 盈亏 {_fmt_signed_usdc(net_pnl)}",
        ]
    )

    if cumulative_pnl is not None:
        rows.append(f"📊 累计 {_fmt_signed_usdc(cumulative_pnl)}")
    if wins is not None and losses is not None and (wins + losses) > 0:
        total = wins + losses
        wr = wins / total * 100.0
        rows.append(f"🏆 胜率 {wr:.1f}% ({wins}/{total}) {_fmt_bar(wins / total, width=5)}")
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

    rows: list[str] = [f"🕐 {t_str} BJ", _CARD_DIVIDER]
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
        rows.append(_CARD_DIVIDER)
        rows.append(f"🛡️ {clean_note}")
    return _render_alert_card(f"🛑 {prefix}风控熔断 · {mode_tag}", rows)


def _pnl_status_dot(pnl: float | None, *, has_trades: bool) -> str:
    if not has_trades and (pnl is None or abs(pnl) < 0.005):
        return "⚪"
    val = float(pnl or 0.0)
    if val > 1e-6:
        return "🟢"
    if val < -1e-6:
        return "🔴"
    return "⚪"


def _aggregate_wl(items: Sequence[Mapping[str, Any]]) -> tuple[int, int, float, float]:
    wins = sum(int(item.get("wins") or 0) for item in items)
    losses = sum(int(item.get("losses") or 0) for item in items)
    pnl = sum(float(item.get("pnl") or 0.0) for item in items)
    vol = sum(float(item.get("volume_usdc") or 0.0) for item in items)
    return wins, losses, pnl, vol


_PROVISIONAL_KEYS = (
    "provisional_wins",
    "provisional_losses",
    "provisional_pnl",
    "provisional_volume_usdc",
)


def _item_has_provisional(item: Mapping[str, Any]) -> bool:
    return any(key in item for key in _PROVISIONAL_KEYS)


def _aggregate_provisional(
    items: Sequence[Mapping[str, Any]],
) -> tuple[int, int, float, float] | None:
    """Sum unconfirmed TWAP fields. ``None`` when no item carries those keys."""
    if not any(_item_has_provisional(item) for item in items):
        return None
    wins = sum(int(item.get("provisional_wins") or 0) for item in items)
    losses = sum(int(item.get("provisional_losses") or 0) for item in items)
    pnl = sum(float(item.get("provisional_pnl") or 0.0) for item in items)
    vol = sum(float(item.get("provisional_volume_usdc") or 0.0) for item in items)
    return wins, losses, pnl, vol


def _provisional_total_suffix(items: Sequence[Mapping[str, Any]]) -> str:
    agg = _aggregate_provisional(items)
    if agg is None:
        return ""
    wins, losses, pnl, _vol = agg
    if wins + losses <= 0 and abs(pnl) < 0.005:
        return ""
    suffix = f" · 未确认 TWAP {_fmt_signed_usdc(pnl)}"
    if wins + losses > 0:
        suffix += f" · {_fmt_wl_badge(wins, losses)}"
    return suffix


def _format_provisional_clause(item: Mapping[str, Any]) -> str | None:
    """Second scorecard line for Binance TWAP grades that the contract has not confirmed."""
    if not _item_has_provisional(item):
        return None
    wins = int(item.get("provisional_wins") or 0)
    losses = int(item.get("provisional_losses") or 0)
    raw_pnl = item.get("provisional_pnl")
    pnl = float(raw_pnl) if raw_pnl is not None else 0.0
    raw_vol = item.get("provisional_volume_usdc")
    vol = float(raw_vol) if raw_vol is not None else 0.0
    if wins + losses <= 0 and abs(pnl) < 0.005 and vol <= 0.0:
        return None
    parts = [f"未确认 TWAP {_fmt_signed_usdc(pnl)}"]
    if wins + losses > 0:
        parts.append(_fmt_wl_badge(wins, losses))
    if vol > 0.0:
        roi = pnl / vol * 100.0
        parts.append(f"投入 ${vol:.2f} ({roi:+.1f}%)")
    return " · ".join(parts)


def _sort_paper_items_by_pnl(
    items: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Sort paper strategy entries by confirmed PnL descending (provisional PnL tie-break)."""
    return sorted(
        items,
        key=lambda item: (
            float(item.get("pnl") or 0.0),
            float(item.get("provisional_pnl") or 0.0),
        ),
        reverse=True,
    )


def _fmt_wl_badge(wins: int, losses: int) -> str:
    total = wins + losses
    if total <= 0:
        return "待成交"
    wr = wins / total * 100.0
    return f"{wins}W/{losses}L ({wr:.0f}%)"


def _format_strategy_summary_line(
    item: Mapping[str, Any],
    *,
    index: int,
    compact_startup: bool = False,
    show_mode_tag: bool = False,
    default_mode: str = "LIVE",
    multiline: bool = False,
) -> str:
    """Format a numbered strategy entry for startup or beautified periodic summaries."""
    symbol = str(item.get("symbol") or "?").strip().upper()
    raw_interval = item.get("interval_mins")
    interval_mins = int(raw_interval) if raw_interval is not None else 0
    market = symbol if interval_mins <= 0 else f"{symbol} {_fmt_interval(interval_mins)}"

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
    budget_pct = item.get("budget_pct")
    budget = item.get("budget_usdc")
    if budget_pct is not None and budget is not None:
        head = f"{head} ({float(budget_pct) * 100:.0f}%·${_fmt_num(float(budget), 2)})"
    elif budget_pct is not None:
        head = f"{head} ({float(budget_pct) * 100:.0f}%)"
    elif budget is not None:
        head = f"{head} (${_fmt_num(float(budget), 2)})"
    risk_tier = item.get("risk_tier")
    head = f"{head}{_fmt_risk_tier_tag(str(risk_tier) if risk_tier is not None else None)}"

    if compact_startup:
        return f"{badge} {mode_tag}{head}"

    pnl = item.get("pnl")
    wins = item.get("wins")
    losses = item.get("losses")
    vol = item.get("volume_usdc")
    w_int = int(wins) if wins is not None else 0
    l_int = int(losses) if losses is not None else 0
    has_trades = (w_int + l_int) > 0
    has_pnl = pnl is not None and (has_trades or abs(float(pnl)) >= 0.005)

    if multiline:
        dot = _pnl_status_dot(float(pnl) if pnl is not None else None, has_trades=has_trades)
        metric_parts: list[str] = []
        if has_pnl and pnl is not None:
            metric_parts.append(_fmt_signed_usdc(float(pnl)))
        if has_trades:
            wr_bar = _fmt_bar(w_int / (w_int + l_int), width=5)
            metric_parts.append(f"{_fmt_wl_badge(w_int, l_int)} {wr_bar}")
        if vol is not None and float(vol) > 0.0 and pnl is not None:
            roi = float(pnl) / float(vol) * 100.0
            metric_parts.append(f"投入 ${float(vol):.2f} ({roi:+.1f}%)")
        provisional = _format_provisional_clause(item)
        if not metric_parts and provisional is not None:
            detail = "合约未确认"
        else:
            detail = " · ".join(metric_parts) if metric_parts else "待成交"
        text = f"{badge} {dot} {mode_tag}{head}\n   {detail}"
        if provisional is not None:
            text += f"\n   {provisional}"
        return text

    parts: list[str] = [head]
    if has_pnl and pnl is not None:
        parts.append(_fmt_signed_usdc(float(pnl)))
    if has_trades:
        parts.append(_fmt_wl_badge(w_int, l_int))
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
    slot_label: str | None = None,
    hourly_delta: Mapping[str, Any] | None = None,
    cash_reserve_pct: float | None = None,
    allocated_pct: float | None = None,
    next_summary_label: str | None = None,
) -> str:
    """Format a clean, mobile-friendly service lifecycle or hourly/periodic summary card.

    When both LIVE and PAPER strategies are present, cleanly separates them into
    ``━━ ⚡ 实盘策略 ━━`` and ``━━ 📝 模拟纸盘（仅周期）━━`` sections so paper
    results never mix visually with live bankroll balances.
    """
    _ = service_name
    _is_live, prefix = _mode_prefix(mode)
    ev_key = event.strip().upper()
    icon, title = _LIFECYCLE_EVENTS.get(ev_key, ("ℹ️", f"服务通知 ({ev_key})"))
    t_str = _short_time(time_bj)
    is_startup = ev_key == "STARTED"
    is_summary = ev_key == "SUMMARY"

    live_items: list[Mapping[str, Any]] = []
    paper_items: list[Mapping[str, Any]] = []
    for item in strategies:
        item_is_live, _ = _mode_prefix(str(item.get("mode") or mode))
        if item_is_live:
            live_items.append(item)
        else:
            paper_items.append(item)

    is_mixed = bool(live_items and paper_items)

    clean_slot = (slot_label or "").strip() if is_summary else ""
    if is_summary and clean_slot:
        header = (
            f"⏰ 整点汇总 · {clean_slot} BJ"
            if is_mixed
            else f"⏰ {prefix}整点汇总 · {clean_slot} BJ"
        )
    else:
        header = f"{icon} {title}" if is_mixed else f"{icon} {prefix}{title}"

    time_line = f"🕐 {t_str} BJ"
    clean_next = (next_summary_label or "").strip() if is_summary else ""
    if clean_next:
        time_line = f"{time_line} · 下次 {clean_next} BJ"
    lines: list[str] = [time_line]

    if free_usdc is not None:
        bal_label = "实盘余额" if is_mixed else "余额"
        if cash_reserve_pct is not None or allocated_pct is not None:
            res_p = max(
                0.0,
                min(
                    1.0,
                    float(
                        cash_reserve_pct
                        if cash_reserve_pct is not None
                        else 1.0 - float(allocated_pct or 0.0)
                    ),
                ),
            )
            dep_p = max(
                0.0,
                min(
                    1.0,
                    float(allocated_pct if allocated_pct is not None else 1.0 - res_p),
                ),
            )
            lines.append(
                f"💵 {bal_label} ${free_usdc:.2f} · "
                f"预留 {res_p * 100.0:.0f}% {_fmt_bar(dep_p, width=8)}"
            )
        else:
            lines.append(f"💵 {bal_label} ${free_usdc:.2f}")

    if not is_startup and hourly_delta is not None:
        d_pnl = float(hourly_delta.get("pnl") or 0.0)
        d_w = int(hourly_delta.get("wins") or 0)
        d_l = int(hourly_delta.get("losses") or 0)
        raw_d_trades = hourly_delta.get("trades")
        d_trades = int(raw_d_trades) if raw_d_trades is not None else (d_w + d_l)
        w_lbl = str(hourly_delta.get("window_label") or "本小时").strip() or "本小时"
        d_icon = "📈" if d_pnl > 1e-6 else ("📉" if d_pnl < -1e-6 else "⏱️")
        trade_sfx = f" ({d_w}W/{d_l}L)" if d_trades > 0 else " (无新成交)"
        cum_sfx = f" | 累计 {_fmt_signed_usdc(total_pnl)}" if total_pnl is not None else ""
        lines.append(f"{d_icon} {w_lbl} {_fmt_signed_usdc(d_pnl)}{trade_sfx}{cum_sfx}")

    if not is_startup and total_pnl is not None:
        pnl_label = "实盘累计" if is_mixed else "累计"
        primary_group = live_items if is_mixed else list(strategies)
        gw, gl, _, _ = _aggregate_wl(primary_group)
        if (gw + gl) > 0:
            wl_suffix = f" · {_fmt_wl_badge(gw, gl)} {_fmt_bar(gw / (gw + gl), width=5)}"
        else:
            wl_suffix = ""
        lines.append(f"💰 {pnl_label} {_fmt_signed_usdc(total_pnl)}{wl_suffix}")

    if not strategies:
        lines.append("• 无活跃策略")
    elif is_mixed:
        lines.append("")
        lines.append("━━ ⚡ 实盘策略 ━━")
        for idx, item in enumerate(live_items, start=1):
            lines.append(
                _format_strategy_summary_line(
                    item,
                    index=idx,
                    compact_startup=is_startup,
                    show_mode_tag=False,
                    default_mode="LIVE",
                    multiline=is_summary,
                )
            )
        lines.append("")
        lines.append("━━ 📝 模拟纸盘（仅周期）━━")
        if not is_startup:
            pw, pl, ppnl, _ = _aggregate_wl(paper_items)
            p_bar = f" {_fmt_bar(pw / (pw + pl), width=5)}" if (pw + pl) > 0 else ""
            p_delta_sfx = ""
            if hourly_delta is not None:
                p_dpnl = float(hourly_delta.get("paper_pnl") or 0.0)
                p_dt = int(hourly_delta.get("paper_trades") or 0)
                if p_dt > 0 or abs(p_dpnl) >= 0.005:
                    p_delta_sfx = f" · Δ {_fmt_signed_usdc(p_dpnl)}"
            lines.append(
                f"💼 纸盘合计 {_fmt_signed_usdc(ppnl)} · "
                f"{_fmt_wl_badge(pw, pl)}{p_bar}{p_delta_sfx}"
                f"{_provisional_total_suffix(paper_items)}"
            )
        ordered_paper = paper_items if is_startup else _sort_paper_items_by_pnl(paper_items)
        for idx, item in enumerate(ordered_paper, start=1):
            lines.append(
                _format_strategy_summary_line(
                    item,
                    index=idx,
                    compact_startup=is_startup,
                    show_mode_tag=False,
                    default_mode="PAPER",
                    multiline=is_summary,
                )
            )
    else:
        if is_summary:
            lines.append("")
        ordered_items = (
            _sort_paper_items_by_pnl(strategies)
            if (not is_startup and mode.strip().upper() == "PAPER")
            else list(strategies)
        )
        for idx, item in enumerate(ordered_items, start=1):
            lines.append(
                _format_strategy_summary_line(
                    item,
                    index=idx,
                    compact_startup=is_startup,
                    show_mode_tag=False,
                    default_mode=mode,
                    multiline=is_summary,
                )
            )

    if is_summary:
        lines.append(_CARD_DIVIDER)
        lines.append("💡 /summary · /risk · /paper · /status")

    return _render_framed_card(header, lines)


def format_paper_monitors_card(
    *,
    time_bj: str,
    paper_strategies: Sequence[Mapping[str, Any]],
) -> str:
    """Format a dedicated Telegram card for ``/paper`` showing all paper strategies."""
    t_str = _short_time(time_bj)
    lines: list[str] = [f"🕐 {t_str} BJ"]
    if not paper_strategies:
        lines.append("• 当前未启用模拟纸盘策略")
        return _render_framed_card("📝 模拟纸盘明细", lines)

    pw, pl, ppnl, pvol = _aggregate_wl(paper_strategies)
    tot_line = f"💼 纸盘合计 {_fmt_signed_usdc(ppnl)} · {_fmt_wl_badge(pw, pl)}"
    if pvol > 0.0:
        tot_line += f" · 投入 ${pvol:.2f} ({ppnl / pvol * 100.0:+.1f}%)"
    if (pw + pl) > 0:
        tot_line += f" {_fmt_bar(pw / (pw + pl), width=5)}"
    tot_line += _provisional_total_suffix(paper_strategies)
    lines.append(tot_line)
    lines.append("")
    ordered_paper = _sort_paper_items_by_pnl(paper_strategies)
    for idx, item in enumerate(ordered_paper, start=1):
        lines.append(
            _format_strategy_summary_line(
                item,
                index=idx,
                compact_startup=False,
                show_mode_tag=False,
                default_mode="PAPER",
                multiline=True,
            )
        )
    lines.append(_CARD_DIVIDER)
    lines.append("💡 /summary · /risk · /status · /help")
    return _render_framed_card("📝 模拟纸盘明细（仅周期）", lines)


def format_service_status_card(
    *,
    time_bj: str,
    service_name: str,
    uptime_sec: float,
    free_usdc: float | None,
    live_count: int,
    paper_count: int,
    summary_mins: int,
    h1_tp_lock_enabled: bool | None = None,
    align_hourly: bool = False,
    next_summary_slot: str | None = None,
    cash_reserve_pct: float | None = None,
) -> str:
    """Format a concise operational status card for the ``/status`` TG command."""
    t_str = _short_time(time_bj)
    total_mins = max(0, int(uptime_sec // 60))
    hrs, mins = divmod(total_mins, 60)
    up_str = f"{hrs}h {mins}m" if hrs > 0 else f"{mins}m"

    lines: list[str] = [
        f"🕐 {t_str} BJ",
        f"🖥️ 服务 {service_name} · 已运行 {up_str}",
    ]
    if free_usdc is not None:
        if cash_reserve_pct is not None:
            lines.append(
                f"💵 实盘余额 ${free_usdc:.2f} · 现金预留 {cash_reserve_pct * 100.0:.0f}%"
            )
        else:
            lines.append(f"💵 实盘余额 ${free_usdc:.2f}")
    lines.append(f"🧩 策略 {live_count} 实盘 + {paper_count} 模拟纸盘（同进程）")

    clean_slot = (next_summary_slot or "").strip()
    if align_hourly and clean_slot:
        lines.append(f"⏰ 整点汇总 每 {summary_mins} 分钟 · 下次整点推送：{clean_slot} BJ")
        lines.append("🔕 纸盘实时推送：关闭")
    elif clean_slot:
        lines.append(f"⏱️ 周期汇总 每 {summary_mins} 分钟 · 下次推送：{clean_slot} BJ")
        lines.append("🔕 纸盘实时推送：关闭")
    else:
        lines.append(f"⏱️ 周期汇总 每 {summary_mins} 分钟 · 纸盘实时推送：关闭")

    if h1_tp_lock_enabled is not None:
        lines.append(f"🔒 1h 锁利：{'开启' if h1_tp_lock_enabled else '关闭'}")
    lines.append(_CARD_DIVIDER)
    lines.append("💡 指令：/summary · /risk · /paper · /help")
    return _render_framed_card("🩺 服务运行状态", lines)


def format_risk_allocation_card(
    *,
    time_bj: str,
    wallet_equity_usdc: float | None,
    decisions: Sequence[Any],
    total_allocated_pct: float,
    idle_cash_pct: float,
) -> str:
    """Format a Telegram card for ``/risk`` showing live dynamic tiers & pool shares."""
    from poly_mm.risk_allocator import BetSizeMode, format_tier_badge

    t_str = _short_time(time_bj)
    alloc_bar = _fmt_bar(total_allocated_pct, width=10)
    lines: list[str] = [f"🕐 {t_str} BJ"]
    if wallet_equity_usdc is not None:
        alloc_usdc = wallet_equity_usdc * total_allocated_pct
        reserve_usdc = wallet_equity_usdc * idle_cash_pct
        lines.append(f"💼 实盘净值 ${wallet_equity_usdc:.2f}")
        lines.append(f"📊 资金分布 {alloc_bar}")
        lines.append(
            f"   实盘分配 {total_allocated_pct * 100.0:.0f}% (${alloc_usdc:.2f}) · "
            f"现金预留 {idle_cash_pct * 100.0:.0f}% (${reserve_usdc:.2f})"
        )
    else:
        lines.append(f"📊 资金分布 {alloc_bar}")
        lines.append(
            f"   实盘分配 {total_allocated_pct * 100.0:.0f}% · "
            f"现金预留 {idle_cash_pct * 100.0:.0f}%"
        )
    lines.append("")
    if not decisions:
        lines.append("• 当前未启用动态风控分池")
        return _render_framed_card("🛡️ 实盘动态风控分池", lines)

    lines.append("━━ 🎯 策略分池明细 ━━")
    for idx, d in enumerate(decisions, start=1):
        badge = _index_badge(idx)
        t_badge = format_tier_badge(d.tier)
        pct_s = f"{d.allocated_budget_pct * 100.0:.0f}%"
        usdc_s = (
            f" (${d.allocated_budget_usdc:.2f})"
            if d.allocated_budget_usdc is not None
            else ""
        )
        if d.bet_size_mode == BetSizeMode.PAPER_ONLY:
            bet_s = "纸盘隔离"
        elif d.bet_size_mode == BetSizeMode.MIN_FLOOR:
            bet_s = "最小单注"
        else:
            bet_s = f"比例下注 {d.risk_scale:.2f}x"
        m = d.metrics
        if m.trades > 0:
            wr_bar = _fmt_bar(m.wins / max(1, m.wins + m.losses), width=5)
            stat_s = (
                f"{_fmt_signed_usdc(m.net_pnl)} · {m.wins}W/{m.losses}L "
                f"{wr_bar} ({m.roi * 100.0:+.1f}%)"
            )
        else:
            stat_s = "观察期(0笔)"
        lines.append(f"{badge} {t_badge} {d.label} · {pct_s}{usdc_s} · {bet_s}")
        lines.append(f"   {stat_s} · {d.reason}")
    lines.append(_CARD_DIVIDER)
    lines.append("💡 /summary · /daily · /status · /help")
    return _render_framed_card("🛡️ 实盘动态风控分池", lines)


def format_risk_tier_change_alert(
    *,
    time_bj: str,
    decision: Any,
    wallet_equity_usdc: float | None = None,
) -> str:
    """Format an immediate Telegram alert whenever a strategy changes risk tier."""
    from poly_mm.risk_allocator import RiskTier, format_tier_badge

    t_str = _short_time(time_bj)
    prev_s = format_tier_badge(decision.previous_tier) if decision.previous_tier else "初始"
    new_s = format_tier_badge(decision.tier)
    if decision.tier == RiskTier.DEMOTED_PAPER:
        header = "🔻 风控触发：实盘降级纸盘"
        action = "已撤销新开仓挂单并切入纸盘隔离（实盘配额 → 0%，释放资金自动回流盈利池）"
    elif decision.tier == RiskTier.SMALL_LOSS:
        header = "🟡 风控降档：切换最小配额"
        action = (
            f"分池收缩至 {decision.allocated_budget_pct * 100.0:.0f}% 并锁定最小下注档"
            "（多余资金自动回流盈利池）"
        )
    elif decision.tier == RiskTier.PROFIT:
        header = "🟢 风控提权：恢复盈利按比例分池"
        action = (
            f"动态分池 {decision.allocated_budget_pct * 100.0:.0f}% · "
            f"下注比例系数 {decision.risk_scale:.2f}x"
        )
    else:
        header = "ℹ️ 风控档位变更"
        action = f"动态分池 {decision.allocated_budget_pct * 100.0:.0f}%"

    m = decision.metrics
    lines: list[str] = [
        f"🕐 {t_str} BJ",
        f"🎯 策略：{decision.label} ({decision.strategy_id})",
        f"🔄 档位：{prev_s} → {new_s}",
        f"⚡ 动作：{action}",
        _CARD_DIVIDER,
        f"📊 实盘：{_fmt_signed_usdc(m.net_pnl)} · {m.wins}W/{m.losses}L · "
        f"ROI {m.roi * 100.0:+.1f}% · 近{m.rolling_trades}笔 {_fmt_signed_usdc(m.rolling_pnl)}",
        f"📝 原因：{decision.reason}",
    ]
    if wallet_equity_usdc is not None:
        lines.append(f"💵 当前实盘净值：${wallet_equity_usdc:.2f}")
    return _render_framed_card(header, lines)


def format_daily_maintenance_card(
    *,
    time_bj: str,
    report: Any,
) -> str:
    """Format the 06:00 daily treasury sweep & ops maintenance Telegram briefing."""
    from poly_mm.risk_allocator import RiskTier, format_tier_badge

    t_str = _short_time(time_bj)
    status_icon = "✅" if report.ok else "⚠️"
    mode_tag = " [演练]" if report.dry_run else ""
    lines: list[str] = [
        f"🕐 {t_str} BJ · 耗时 {report.duration_sec:.1f}s{mode_tag}",
    ]

    # 1. Treasury redeem sweep
    sw = report.redeem_sweep
    if sw is not None:
        if sw.discovered_count == 0:
            lines.append("🏦 盈利兑换：无待领取盈利（已全部归集）")
        elif sw.dry_run:
            lines.append(
                f"🏦 盈利兑换(演练)：发现 {sw.discovered_count} 笔待领 ≈ ${sw.discovered_usdc:.2f}"
            )
        else:
            lines.append(
                f"🏦 盈利兑换：已兑换 {sw.redeemed_count}/{sw.discovered_count} 笔 "
                f"(≈ ${sw.redeemed_usdc:.2f})"
            )

    # 2. Wallet equity & dynamic reallocation
    eq_b = report.wallet_equity_before_usdc
    eq_a = report.wallet_equity_after_usdc
    if eq_b is not None and eq_a is not None and abs(eq_a - eq_b) >= 0.01:
        lines.append(f"💵 实盘净值：${eq_b:.2f} → ${eq_a:.2f}")
    elif eq_a is not None:
        lines.append(f"💵 实盘净值：${eq_a:.2f}")

    rb = report.rebalance_summary
    if rb is not None:
        alloc_p = float(rb.get("total_allocated_pct", 0.0))
        idle_p = float(rb.get("idle_cash_pct", 0.0))
        lines.append(
            f"🛡️ 配额重算：已分配 {alloc_p * 100.0:.0f}% · "
            f"闲置 {idle_p * 100.0:.0f}% {_fmt_bar(alloc_p, width=8)}"
        )
        for item in rb.get("strategies", []):
            try:
                badge = format_tier_badge(RiskTier(str(item["tier"])))
            except ValueError:
                badge = str(item["tier"])
            pct = float(item.get("allocated_budget_pct", 0.0)) * 100.0
            usdc = item.get("allocated_budget_usdc")
            usdc_s = f" (${float(usdc):.2f})" if usdc is not None else ""
            lines.append(f"   • {badge} {item['label']}：{pct:.1f}%{usdc_s}")

    # 3. Hot/cold archiving & backup (zero data deletion)
    ar = getattr(report, "archive_result", None)
    pr = report.prune_result
    bk = report.backup_result
    db_parts: list[str] = []
    if ar is not None:
        db_parts.append(
            f"冷热归档 tape={ar.get('tape_archived', 0)}/oe={ar.get('order_events_archived', 0)} "
            f"(热库 {ar.get('size_before_mb', 0):.1f}→{ar.get('size_after_mb', 0):.1f}MB)"
        )
    elif pr is not None:
        db_parts.append(
            f"清理 tape={pr.get('tape_deleted', 0)}/oe={pr.get('order_events_deleted', 0)} "
            f"({pr.get('size_before_mb', 0):.1f}→{pr.get('size_after_mb', 0):.1f}MB)"
        )
    if bk is not None and bk.ok:
        rot_tag = f" 轮转-{bk.rotated_count}" if bk.rotated_count > 0 else " 全量留存"
        db_parts.append(f"热备 {bk.size_mb:.1f}MB{rot_tag}")
    if db_parts:
        lines.append("🗄️ 数据库：" + " · ".join(db_parts))

    # 4. Environment audit
    aud = report.env_audit
    if aud is not None:
        clob_s = ""
        if aud.latency is not None:
            clob = next(
                (e for e in aud.latency.endpoints if "CLOB /time" in e.name), None
            )
            if clob is not None and clob.ttfb_p50_ms is not None:
                clob_s = f" · CLOB {clob.ttfb_p50_ms:.0f}ms"
        disk_s = (
            f" · 磁盘余 {aud.server.disk_free_gb:.1f}GB"
            if aud.server is not None
            else ""
        )
        lines.append(
            f"🩺 环境评估：Grade {aud.grade} ({aud.score}/100 · "
            f"W={aud.warnings} F={aud.failures}){clob_s}{disk_s}"
        )

    if report.errors:
        lines.append(f"⚠️ 异常 ({len(report.errors)})：{report.errors[0][:80]}")

    return _render_framed_card(f"{status_icon} 🌅 每日例行运维简报", lines)


def format_tg_help_card() -> str:
    """Format the Telegram command help menu for ``/help`` and ``/start``."""
    lines = [
        "⏰ /summary — 立即查看整点/周期汇总（实盘 + 纸盘）",
        "🛡️ /risk — 查看实盘动态风控分池、下注档位与降级状态",
        "🌅 /daily — 查看最近一次每日 06:00 盈利兑换与运维简报",
        "📝 /paper — 查看模拟纸盘明细与胜率统计",
        "🩺 /status — 查看服务状态、余额与下次整点推送时间",
        "⏸️ /pause <strategy_id> — 暂停策略，停止新的实盘建仓",
        "▶️ /resume <strategy_id> — 恢复未降级策略的开仓",
        "🧊 /demote <strategy_id> — 把策略降为纸盘",
        "🟠 /promote <strategy_id> — 把策略升为观察仓",
        "📐 /quota <strategy_id> <percent> — 固定实盘配额；auto 恢复自动分配",
        "❓ /help — 显示本指令菜单",
        _CARD_DIVIDER,
        "🇨🇳 中文别名：/周期 · /汇总 · /风控 · /运维 · /纸盘 · /状态 · "
        "/暂停 · /恢复 · /降级 · /升级 · /配额 · /帮助",
    ]
    return _render_framed_card("🤖 poly-mm TG 指令菜单", lines)


def format_operator_control_card(
    *,
    strategy_id: str,
    action: str,
    new_tier: str,
    paused: bool,
    message: str,
    rejected: bool = False,
) -> str:
    """Chinese confirmation for /pause, /resume, /demote, /promote, and /quota."""
    action_zh = {
        "pause": "暂停",
        "resume": "恢复",
        "demote": "降级",
        "promote": "升级",
        "quota": "配额",
    }.get(action, action)
    if rejected and action == "promote":
        header = "⛔ 拒绝升级"
        state = "纸盘"
    elif action == "pause":
        header = "⏸️ 策略已暂停"
        state = "已暂停"
    elif action == "resume":
        header = "▶️ 策略已恢复"
        state = "降级纸盘" if new_tier == "DEMOTED_PAPER" else "已恢复开仓"
    elif action == "demote":
        header = "🧊 策略已降为纸盘"
        state = new_tier or "DEMOTED_PAPER"
    elif action == "promote":
        header = "🟠 策略已升为观察"
        state = new_tier or "SMALL_LOSS"
    elif action == "quota":
        header = "⛔ 配额未改" if rejected else "📐 配额已更新"
        state = new_tier or "—"
    else:
        header = "ℹ️ 策略操作"
        state = new_tier or ("已暂停" if paused else "—")
    lines = [
        f"🧩 {strategy_id}",
        f"动作：{action_zh}",
        f"状态：{state}",
    ]
    if new_tier and new_tier not in {"PAUSED", "RUNNING", "PAPER", ""}:
        lines.append(f"档位：{new_tier}")
    if message:
        lines.append(message)
    return _render_framed_card(header, lines)
