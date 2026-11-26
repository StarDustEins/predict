"""Telegram alert formatting and optional two-step inline confirmation for Tail Certainty Sweep."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

import httpx

from ...core.notify import fmt_bjt, resolve_telegram_credentials
from ...core.util import BJT

LOG = logging.getLogger("predict.strategies.tail_sweep.notify")

CATEGORY_EMOJI: dict[str, str] = {
    "macro_econ": "📊",
    "sports_official": "🏆",
    "crypto_expiry": "₿",
    "weather_official": "🌡️",
    "manual_whitelist": "✅",
}


def _fmt_end_bjt(end_iso: str) -> str:
    try:
        dt = datetime.fromisoformat(end_iso.replace("Z", "+00:00")).astimezone(BJT)
        return dt.strftime("%m-%d %H:%M BJT")
    except ValueError:
        return end_iso


def format_tail_candidate_msg(
    row: dict[str, Any],
    *,
    include_cli_hint: bool = True,
) -> str:
    """Format a concise, rule-auditable Telegram alert card for human confirmation."""
    cat = str(row.get("category") or "")
    emoji = CATEGORY_EMOJI.get(cat, "🎯")
    cat_label = str(row.get("category_label") or cat)
    tid = str(row["ticket_id"])
    ver = str(row.get("protocol_version") or "v1")
    side = str(row["side"])
    outcome = str(row.get("outcome_label") or side)
    hrs = float(row.get("hours_to_expiry") or 0.0)
    bid = float(row.get("best_bid") or 0.0)
    ask = float(row.get("best_ask") or 0.0)
    fee_pct = float(row.get("fee_rate") or 0.0) * 100.0
    net_c = float(row.get("net_profit_per_share") or 0.0) * 100.0
    roi_pct = float(row.get("expected_net_roi") or 0.0) * 100.0
    apr_pct = float(row.get("annualized_apr") or 0.0) * 100.0
    depth = float(row.get("eligible_depth_usdc") or 0.0)
    sug_usdc = float(row.get("suggested_usdc") or 0.0)
    sug_sh = float(row.get("suggested_shares") or 0.0)
    lim_px = str(row.get("suggested_limit_price") or f"{ask:.3f}")
    end_bjt = _fmt_end_bjt(str(row.get("end_date_iso") or ""))
    res_src = str(row.get("resolution_source") or "(未提供，请人工核查)")
    uma = str(row.get("uma_status") or "无争议")
    ev_slug = str(row.get("event_slug") or row.get("slug") or "")
    url = f"https://polymarket.com/event/{ev_slug}"

    payload = {}
    if isinstance(row.get("payload_json"), str):
        try:
            payload = json.loads(row["payload_json"])
        except json.JSONDecodeError:
            payload = {}
    rule_summary = str(payload.get("rule_summary") or "")
    if not rule_summary and row.get("description"):
        rule_summary = " ".join(str(row["description"]).split())[:220]

    lines = [
        f"{emoji} 尾盘扫盘候选 [{tid}] · {cat_label} ({ver})",
        f"📌 {row['question']}",
        f"🎯 方向: 买 {side} ({outcome}) · 剩 {hrs:.1f}h (到期 {end_bjt})",
        f"💵 盘口: 买一 {bid:.3f} / 卖一 {ask:.3f} · 合格深度 ${depth:,.0f}",
        (
            f"📈 收益: 费率 {fee_pct:.1f}% · 净利 +{net_c:.2f}¢/份 · "
            f"净回报 {roi_pct:.2f}% · 年化 {apr_pct:.0f}%"
        ),
        f"🛡 60%池建议: ${sug_usdc:.2f} ({sug_sh:.2f}份 @ 限价≤{lim_px})",
        f"🔎 官方源: {res_src} · UMA: {uma}",
    ]
    z_val = payload.get("z_safety")
    p_fair = payload.get("model_fair_prob")
    m_edge = payload.get("model_edge")
    if z_val is not None and p_fair is not None:
        spot_v = payload.get("spot_price")
        strike_v = payload.get("strike_price")
        spot_part = f"现货 {spot_v:g} vs 行权 {strike_v:g} · " if spot_v and strike_v else ""
        edge_part = f" · Edge {float(m_edge) * 100:+.2f}¢" if m_edge is not None else ""
        lines.append(
            f"📐 肥尾安全: {spot_part}{float(z_val):.2f}σ · P_fair {float(p_fair) * 100:.2f}%"
            f"{edge_part}"
        )
    rng6 = payload.get("range_6h")
    dw_h = payload.get("dwell_hours")
    if rng6 is not None and dw_h is not None:
        lines.append(f"🧊 盘口稳定: 6h振幅 {float(rng6) * 100:.2f}¢ · 高位驻留 {float(dw_h):.1f}h")
    if rule_summary:
        lines.append(f"📜 规则摘要: {rule_summary}")
    lines.append(f"🔗 核对原文: {url}")
    if include_cli_hint:
        lines.append(
            f"⚡ 确认无歧义后一键买入:\nuv run predict tail-sweep buy {tid} --execute --yes"
        )
    return "\n".join(lines)


def candidate_inline_keyboard(ticket_id: str, suggested_usdc: float) -> dict[str, Any]:
    """First-step inline keyboard: review & request confirmation, ignore, or permanently block."""
    return {
        "inline_keyboard": [
            [
                {
                    "text": f"✅ 确认规则无歧义 · 买入 ~${suggested_usdc:.0f}",
                    "callback_data": f"ts:ask:{ticket_id}",
                }
            ],
            [
                {"text": "⏭ 忽略本次", "callback_data": f"ts:ign:{ticket_id}"},
                {"text": "🚫 永久拉黑", "callback_data": f"ts:blk:{ticket_id}"},
            ],
        ]
    }


def confirm_buy_inline_keyboard(ticket_id: str) -> dict[str, Any]:
    """Second-step safety confirmation keyboard to prevent accidental single-tap buys."""
    return {
        "inline_keyboard": [
            [
                {
                    "text": f"🔥 确认立即实盘买入 [{ticket_id}]",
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
    icon = "🟢" if status in ("filled", "open_limit") else ("⚠️" if status == "rejected" else "🚨")
    tail = f"\nℹ️ {detail}" if detail else ""
    return (
        f"{icon} 尾盘扫盘下单 [{ticket_id}] · {status.upper()} ({order_mode})\n"
        f"📌 {question}\n"
        f"买 {side} · ${amount_usdc:.2f} / {shares:.2f}份 @ ≤{limit_price} · {fmt_bjt()}{tail}"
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
