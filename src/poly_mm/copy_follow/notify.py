"""Telegram notice for a copy-follow fill. No message is sent without both env vars."""

from __future__ import annotations

import json
import os
import urllib.request

_TIMEOUT_SEC = 8.0


def format_fill(
    *,
    alias: str,
    side: str,
    delta: float,
    price: float,
    matched: float,
    shares: float,
    order_id: str,
    outcome: str = "",
    title: str = "",
    mode: str = "LIVE",
) -> str:
    """One fill, rendered with the shared strategy-center card."""
    from poly_mm.ledger_book import CopyFill, format_copy_fill

    return format_copy_fill(
        CopyFill(
            alias=alias,
            side=side,
            delta=delta,
            price=price,
            matched=matched,
            shares=shares,
            order_id=order_id,
            condition_id="",
            token_id="",
            outcome=outcome,
            title=title,
            mode=mode,
        )
    )


def send_telegram(text: str) -> bool:
    """Post ``text`` to the chat in the environment. Missing credentials return False."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id or not text.strip():
        return False
    payload = json.dumps(
        {
            "chat_id": chat_id,
            "text": text.strip(),
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SEC) as response:
            return 200 <= int(response.status) < 300
    except Exception as exc:
        message = str(exc).replace(token, "***")
        raise RuntimeError(message) from None
