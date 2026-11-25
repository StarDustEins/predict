"""Async non-blocking Telegram notification helper for paper & live trading."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

LOG = logging.getLogger("predict.core.notify")
_BJT = timezone(timedelta(hours=8))
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_dotenv_values(env_path: Path | None = None) -> dict[str, str]:
    path = env_path or (_REPO_ROOT / ".env")
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        return {}
    return out


def resolve_telegram_credentials(
    *,
    token: str | None = None,
    chat_id: str | None = None,
    env_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Resolve TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from args, env_path, OS env, or repo .env."""
    explicit_dotenv = _read_dotenv_values(env_path) if env_path is not None else {}
    repo_dotenv = _read_dotenv_values(_REPO_ROOT / ".env")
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


def fmt_bjt(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz=_BJT) if ts is not None else datetime.now(tz=_BJT)
    return dt.strftime("%H:%M:%S")


def fmt_window_bjt(start_epoch: int, end_epoch: int | None = None) -> str:
    end_ep = end_epoch if end_epoch is not None else start_epoch + 300
    s = datetime.fromtimestamp(start_epoch, tz=_BJT).strftime("%H:%M")
    e = datetime.fromtimestamp(end_ep, tz=_BJT).strftime("%H:%M")
    return f"{s}-{e}"


def fmt_side_cn(side: str | None) -> str:
    if side == "YES":
        return "UP"
    if side == "NO":
        return "DOWN"
    return "NONE"


class AsyncTelegramNotifier:
    """Non-blocking asyncio queue notifier that never stalls the trading loop."""

    def __init__(
        self,
        *,
        token: str | None = None,
        chat_id: str | None = None,
        enabled: bool = True,
        env_path: Path | None = None,
        max_queue: int = 200,
    ) -> None:
        tok, cid = resolve_telegram_credentials(token=token, chat_id=chat_id, env_path=env_path)
        self._token = tok
        self._chat_id = cid
        self.enabled = bool(enabled and tok and cid)
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=max_queue)
        self.sent_count = 0
        self.failed_count = 0
        self.dropped_count = 0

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

    async def send_once(self, http: httpx.AsyncClient, text: str) -> bool:
        if not self.enabled or not self._token or not self._chat_id:
            return False
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        try:
            resp = await http.post(
                url,
                data={"chat_id": self._chat_id, "text": text},
                timeout=8.0,
            )
            if resp.status_code == 200:
                self.sent_count += 1
                return True
            self.failed_count += 1
            LOG.warning("Telegram 推送 HTTP %s: %s", resp.status_code, resp.text[:160])
            return False
        except Exception as exc:
            self.failed_count += 1
            LOG.warning("Telegram 推送失败: %s", exc)
            return False

    async def worker_loop(self, http: httpx.AsyncClient, stop_event: asyncio.Event) -> None:
        if not self.enabled:
            return
        while True:
            try:
                text = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except TimeoutError:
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
    if str(row["action"]) == "TRADE":
        side = fmt_side_cn(row.get("side"))
        stake = float(row.get("stake_usdc") or 0.0)
        px = float(row.get("avg_fill_price") or row.get("ask_price") or 0.0)
        p_mod = float(row.get("p_model") or 0.0)
        ev = float(row.get("expected_ev") or 0.0)
        return (
            f"🟢 {mode_tag} 开仓\n"
            f"时间：{fmt_bjt()} ({win_str})\n"
            f"标的：{sym}\n"
            f"决策：买 {side} {stake:.2f}u@{px:.3f} (p={p_mod * 100:.1f}% EV{ev * 100:+.1f}%)\n"
            f"结果：待结算"
        )
    reason = str(row.get("skip_reason") or "SKIP")
    is_rej = reason.startswith("实盘未成交")
    head = f"⚠️ {mode_tag} 拒单" if is_rej else f"⚪ {mode_tag} 跳过"
    res = "未成交" if is_rej else "观望"
    return (
        f"{head}\n"
        f"时间：{fmt_bjt()} ({win_str})\n"
        f"标的：{sym}\n"
        f"决策：SKIP · {reason}\n"
        f"结果：{res}"
    )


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
) -> str:
    sym = str(item["symbol"])
    win_str = fmt_window_bjt(int(item["start_epoch"]), int(item["end_epoch"]))
    side = fmt_side_cn(item.get("side"))
    px = float(item.get("avg_fill_price") or item.get("ask_price") or 0.0)
    stake = float(item.get("stake_usdc") or 0.0)
    outcome = "UP" if up_won else "DOWN"
    icon = "✅" if is_win else "❌"
    st = "WIN" if is_win else "LOSS"
    extras: list[str] = []
    if cum_pnl_usdc is not None and cum_wins is not None and cum_losses is not None:
        extras.append(f"累计 {cum_pnl_usdc:+.2f}u ({cum_wins}W/{cum_losses}L)")
    if collateral_usdc is not None:
        extras.append(f"余额 {collateral_usdc:.2f}u")
    tail = (" | " + " | ".join(extras)) if extras else ""
    return (
        f"{icon} {mode_tag} 结算\n"
        f"时间：{fmt_bjt()} ({win_str})\n"
        f"标的：{sym}\n"
        f"决策：买 {side} {stake:.2f}u@{px:.3f}\n"
        f"结果：{outcome} · {st} {pnl_usdc:+.2f}u{tail}"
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
    return (
        f"💰 LIVE 赎回\n"
        f"时间：{fmt_bjt()}\n"
        f"标的：{symbol}\n"
        f"决策：自动赎回\n"
        f"结果：成功 ({short_tx}) | 余额 {bal}"
    )


def format_live_halt_msg(*, reason: str, collateral_usdc: float | None = None) -> str:
    bal = f" | 余额 {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return (
        f"🚨 LIVE 熔断\n"
        f"时间：{fmt_bjt()}\n"
        f"标的：ALL\n"
        f"决策：停止新开仓\n"
        f"结果：{reason}{bal}"
    )


def format_inplay_trigger_msg(*, row: dict[str, Any]) -> str:
    title = "模块A 跳车+反手" if str(row["module"]) == "MODULE_A" else "模块B 尾盘捡漏"
    sym = str(row["symbol"])
    secs_left = float(row.get("secs_left") or 0.0)
    parts: list[str] = []
    if row.get("salvage_side") and row.get("salvage_shares"):
        proc = float(row["salvage_net_proceeds"] or 0.0)
        parts.append(f"平 {fmt_side_cn(row['salvage_side'])} +{proc:.2f}u")
    if row.get("snipe_side") and row.get("snipe_shares"):
        parts.append(
            f"买 {fmt_side_cn(row['snipe_side'])} "
            f"{float(row['snipe_usdc'] or 0.0):.2f}u@{float(row['snipe_avg_price'] or 0.0):.3f}"
        )
    decision_txt = " / ".join(parts) if parts else "无动作"
    ev = float(row.get("expected_ev") or 0.0) * 100
    comp = float(row.get("total_compute_us") or 0.0)
    return (
        f"⚡ {title}\n"
        f"时间：{fmt_bjt()} (剩{secs_left:.0f}s)\n"
        f"标的：{sym}\n"
        f"决策：{decision_txt} (EV{ev:+.1f}%)\n"
        f"结果：待结算 ({comp:.0f}us)"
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
        f"{icon} {title} 结算\n"
        f"时间：{fmt_bjt()} ({win_str})\n"
        f"标的：{sym}\n"
        f"决策：{decision_txt}\n"
        f"结果：{outcome} · {st} | 跳车 {salvage_delta:+.2f}u / "
        f"捡漏 {snipe_pnl:+.2f}u / 合 {total_pnl:+.2f}u"
    )
