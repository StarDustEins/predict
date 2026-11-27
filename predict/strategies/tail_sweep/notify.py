"""Telegram alert formatting and optional two-step inline confirmation for Tail Certainty Sweep."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from ...core.notify import resolve_telegram_credentials

LOG = logging.getLogger("predict.strategies.tail_sweep.notify")

CATEGORY_EMOJI: dict[str, str] = {
    "macro_econ": "📊",
    "sports_official": "🏆",
    "crypto_expiry": "₿",
    "weather_official": "🌡️",
    "manual_whitelist": "✅",
}


def format_tail_candidate_msg(
    row: dict[str, Any],
    *,
    include_cli_hint: bool = True,
) -> str:
    """Format a concise Telegram alert card for human confirmation."""
    cat = str(row.get("category") or "")
    emoji = CATEGORY_EMOJI.get(cat, "🎯")
    tid = str(row["ticket_id"])
    side = str(row["side"])
    hrs = float(row.get("hours_to_expiry") or 0.0)
    ask = float(row.get("best_ask") or 0.0)
    net_c = float(row.get("net_profit_per_share") or 0.0) * 100.0
    roi_pct = float(row.get("expected_net_roi") or 0.0) * 100.0
    apr_pct = float(row.get("annualized_apr") or 0.0) * 100.0
    depth = float(row.get("eligible_depth_usdc") or 0.0)
    sug_usdc = float(row.get("suggested_usdc") or 0.0)
    lim_px = str(row.get("suggested_limit_price") or f"{ask:.3f}")
    ev_slug = str(row.get("event_slug") or row.get("slug") or "")
    url = f"https://polymarket.com/event/{ev_slug}"

    lines = [
        f"{emoji} [{tid}] {row['question']}",
        f"🎯 {side} @{lim_px} · ${sug_usdc:.0f} · ⏱ {hrs:.1f}h · 深${depth:,.0f}",
        f"📈 +{net_c:.2f}¢ · ROI {roi_pct:.2f}% · APR {apr_pct:.0f}%",
        f"🔗 {url}",
    ]
    if include_cli_hint:
        lines.append(f"⚡ uv run predict tail-sweep buy {tid} --execute --yes")
    return "\n".join(lines)


def candidate_inline_keyboard(ticket_id: str, suggested_usdc: float) -> dict[str, Any]:
    """First-step inline keyboard: review & request confirmation, ignore, or permanently block."""
    return {
        "inline_keyboard": [
            [
                {
                    "text": f"✅ 确认买入 ~${suggested_usdc:.0f}",
                    "callback_data": f"ts:ask:{ticket_id}",
                }
            ],
            [
                {"text": "⏭ 忽略", "callback_data": f"ts:ign:{ticket_id}"},
                {"text": "🚫 拉黑", "callback_data": f"ts:blk:{ticket_id}"},
            ],
        ]
    }


def confirm_buy_inline_keyboard(ticket_id: str) -> dict[str, Any]:
    """Second-step safety confirmation keyboard to prevent accidental single-tap buys."""
    return {
        "inline_keyboard": [
            [
                {
                    "text": f"🔥 立即买入 [{ticket_id}]",
                    "callback_data": f"ts:buy:{ticket_id}",
                },
                {"text": "取消", "callback_data": f"ts:can:{ticket_id}"},
            ]
        ]
    }


def format_tail_order_msg(
    *,
    ticket_id: str,
    question: str,
    side: str,
    status: str,
    amount_usdc: float,
    shares: float,
    limit_price: str,
    order_mode: str,
    detail: str = "",
) -> str:
    _ = (shares, order_mode)
    icon = "🟢" if status in ("filled", "open_limit") else ("⚠️" if status == "rejected" else "🚨")
    tail = f" · {detail}" if detail else ""
    return (
        f"{icon} [{ticket_id}] {side} ${amount_usdc:.2f} @≤{limit_price} ({status.upper()}){tail}\n"
        f"📌 {question}"
    )


class TailSweepTelegramClient:
    """Thin Telegram HTTP helper supporting inline keyboards & authorized callback polling."""

    def __init__(
        self,
        *,
        token: str | None = None,
        chat_id: str | None = None,
        env_path: Any = None,
    ) -> None:
        tok, cid = resolve_telegram_credentials(token=token, chat_id=chat_id, env_path=env_path)
        self.token = tok
        self.chat_id = cid
        self.enabled = bool(tok and cid)
        self._update_offset: int | None = None

    def send_message(
        self,
        http: httpx.Client,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
        disable_web_page_preview: bool = True,
    ) -> int | None:
        if not self.enabled or not self.token or not self.chat_id:
            return None
        payload: dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text,
            "disable_web_page_preview": disable_web_page_preview,
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        try:
            resp = http.post(
                f"https://api.telegram.org/bot{self.token}/sendMessage",
                json=payload,
                timeout=10.0,
            )
            if resp.status_code == 200:
                return (resp.json().get("result") or {}).get("message_id")
            LOG.warning("Telegram 发送失败 HTTP %s: %s", resp.status_code, resp.text[:160])
        except Exception as exc:
            LOG.warning("Telegram 发送异常: %s", exc)
        return None

    def answer_callback(self, http: httpx.Client, callback_id: str, text: str) -> None:
        if not self.enabled or not self.token:
            return
        try:
            http.post(
                f"https://api.telegram.org/bot{self.token}/answerCallbackQuery",
                json={"callback_query_id": callback_id, "text": text[:190]},
                timeout=8.0,
            )
        except Exception:
            pass

    def poll_callbacks(self, http: httpx.Client, *, timeout: int = 1) -> list[dict[str, Any]]:
        """Fetch pending authorized callback queries from ``TELEGRAM_CHAT_ID`` only."""
        if not self.enabled or not self.token or not self.chat_id:
            return []
        params: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": json.dumps(["callback_query"]),
        }
        if self._update_offset is not None:
            params["offset"] = self._update_offset
        try:
            resp = http.get(
                f"https://api.telegram.org/bot{self.token}/getUpdates",
                params=params,
                timeout=float(timeout) + 8.0,
            )
            if resp.status_code != 200:
                return []
            items = resp.json().get("result") or []
        except Exception:
            return []

        callbacks: list[dict[str, Any]] = []
        for upd in items:
            uid = upd.get("update_id")
            if isinstance(uid, int):
                self._update_offset = uid + 1
            cq = upd.get("callback_query")
            if not isinstance(cq, dict):
                continue
            msg = cq.get("message") or {}
            chat_id = str((msg.get("chat") or {}).get("id") or "")
            if chat_id != str(self.chat_id):
                continue
            callbacks.append(cq)
        return callbacks
