"""Multi-process-safe Telegram '/' command assistant for live & shadow runners."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from .notify import (
    _clip_reason,
    _fmt_maker_tier,
    _fmt_u,
    _fmt_uptime,
    _inplay_total_pnl,
    _live_state,
)
from .runtime_config import load_runtime_config_file, save_runtime_config_file

LOG = logging.getLogger("predict.core.tg_bot")

BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "s", "description": "总览（实盘+影子状态）"},
    {"command": "pnl", "description": "盈亏明细（各币种+影子）"},
    {"command": "sh", "description": "影子盘详情（Taker/Maker/拦截）"},
    {"command": "pos", "description": "持仓与待赎回"},
    {"command": "risk", "description": "余额与风控状态"},
    {"command": "health", "description": "节点延迟与在线时长"},
    {"command": "cfg", "description": "当前核心参数"},
    {"command": "pause", "description": "暂停实盘开仓（不影响影子）"},
    {"command": "resume", "description": "恢复实盘开仓"},
    {"command": "help", "description": "指令列表"},
]

DEFAULT_DISCOVERY_SUBDIRS: tuple[str, ...] = (
    "preopen-live/data/live",
    "preopen-live/data/live/eth",
    "preopen-live/data/live/btc",
)


def _fmt_ms(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{int(round(val))}ms"
    return "-"


def _service_label(status: dict[str, Any], data_dir: Path) -> str:
    mode = str(status.get("mode") or "")
    syms = [str(s).upper() for s in (status.get("symbols") or [])]
    if mode == "real_live":
        if len(syms) == 1:
            return f"LIVE-{syms[0]}"
        return "LIVE"
    ip = status.get("inplay_shadow") or {}
    if bool(ip.get("inplay_only")) or bool(ip.get("enabled")):
        return "影子"
    if mode == "live_probe_readonly":
        return "PROBE"
    return data_dir.name.upper() or "PAPER"


def _is_recent(status: dict[str, Any], now: float, max_age_secs: float = 600.0) -> bool:
    ts = status.get("ts")
    if not isinstance(ts, (int, float)):
        return True
    return (now - float(ts)) <= max_age_secs


def _is_alive(status: dict[str, Any], now: float, alive_secs: float = 180.0) -> bool:
    ts = status.get("ts")
    if not isinstance(ts, (int, float)):
        return True
    return (now - float(ts)) <= alive_secs


class TelegramCommandBot:
    """Long-polling Telegram '/' command handler with cross-process leader lock."""

    def __init__(
        self,
        *,
        token: str | None,
        chat_id: str | None,
        data_dir: Path,
        extra_dirs: list[Path] | None = None,
        auto_discover: bool = True,
        lock_path: Path | None = None,
    ) -> None:
        self._token = token.strip() if token else None
        self._chat_id = str(chat_id).strip() if chat_id else None
        self.enabled = bool(self._token and self._chat_id)
        self._data_dir = Path(data_dir)
        self._extra_dirs = [Path(p) for p in (extra_dirs or [])]
        self._auto_discover = bool(auto_discover)
        self._offset: int | None = None
        self._commands_registered = False
        self._lock_fd: int | None = None
        if lock_path is not None:
            self._lock_path = Path(lock_path)
        else:
            tok_hash = hashlib.sha1((self._token or "none").encode("utf-8")).hexdigest()[:10]
            self._lock_path = Path(tempfile.gettempdir()) / f"predict_tg_bot_{tok_hash}.lock"

    def _candidate_dirs(self) -> list[Path]:
        raw: list[Path] = [self._data_dir, *self._extra_dirs]
        if self._auto_discover:
            home = Path.home()
            for rel in DEFAULT_DISCOVERY_SUBDIRS:
                raw.append(home / rel)
        seen: set[Path] = set()
        out: list[Path] = []
        for p in raw:
            try:
                rp = p.resolve()
            except OSError:
                rp = p
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        return out

    def _load_services(self, *, include_stale: bool = False) -> list[tuple[Path, dict[str, Any]]]:
        now = time.time()
        found: list[tuple[Path, dict[str, Any]]] = []
        for d in self._candidate_dirs():
            st_path = d / "status.json"
            if not st_path.exists():
                continue
            try:
                st = json.loads(st_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(st, dict):
                continue
            if not include_stale and not _is_recent(st, now):
                continue
            found.append((d, st))
        found.sort(key=lambda x: (0 if x[1].get("mode") == "real_live" else 1, str(x[0])))
        return found

    def _try_acquire_leader(self) -> bool:
        if self._lock_fd is not None:
            return True
        try:
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                return False
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
            self._lock_fd = fd
            return True
        except OSError:
            return False

    def _release_leader(self) -> None:
        fd = self._lock_fd
        self._lock_fd = None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def handle_command(self, text: str) -> str | None:
        """Dispatch a Telegram slash command and return the concise reply text."""
        raw = (text or "").strip()
        if not raw.startswith("/"):
            return None
        parts = raw.split()
        cmd = parts[0].split("@", 1)[0].lower()
        args = parts[1:]

        if cmd in ("/s", "/status"):
            return self._cmd_status()
        if cmd in ("/p", "/pnl"):
            return self._cmd_pnl()
        if cmd in ("/sh", "/shadow"):
            return self._cmd_shadow()
        if cmd == "/pos":
            return self._cmd_pos()
        if cmd == "/risk":
            return self._cmd_risk()
        if cmd == "/health":
            return self._cmd_health()
        if cmd == "/cfg":
            return self._cmd_cfg()
        if cmd == "/pause":
            return self._cmd_toggle_live(accepting=False, args=args)
        if cmd == "/resume":
            return self._cmd_toggle_live(accepting=True, args=args)
        if cmd in ("/help", "/start"):
            return self._cmd_help()
        return "❓ 未知指令，发 /help 查看"

    def _cmd_help(self) -> str:
        return (
            "🤖 指令\n"
            "/s 总览 · /pnl 盈亏 · /sh 影子\n"
            "/pos 持仓 · /risk 风控 · /health 延迟\n"
            "/cfg 参数 · /pause 暂停 · /resume 恢复\n"
            "标识：💰 实盘 · 🧪 纸盘 · 👻 影子"
        )

    def _cmd_status(self) -> str:
        svcs = self._load_services()
        if not svcs:
            return "📊 暂无在线服务"
        now = time.time()
        lines = ["📊 总览"]
        for d, st in svcs:
            lbl = _service_label(st, d)
            alive = _is_alive(st, now)
            if st.get("mode") == "real_live":
                state, detail = _live_state(st)
                if not alive:
                    state = "⚫ 离线"
                bal = _fmt_u(st.get("collateral_usdc"))
                ls = st.get("live_summary") or {}
                day = float(ls.get("utc_daily_pnl_usdc") or 0.0)
                det = f"({detail})" if detail else ""
                lines.append(f"💰 {state} {lbl}{det} · 💳 {bal} · 📅 {day:+.2f}u")
                ip = st.get("inplay_shadow") or {}
                if ip.get("enabled"):
                    summ = st.get("summary") or {}
                    mb = (summ.get("inplay_shadow") or {}).get("module_b") or {}
                    by_tier = (summ.get("inplay_maker_shadow") or {}).get("by_tier") or {}
                    mk_parts = [
                        f"{_fmt_maker_tier(t)}:{v.get('strict_fills', 0)}/{v.get('placed', 0)}"
                        for t, v in by_tier.items()
                    ]
                    mk_txt = f" · 🎯 {' '.join(mk_parts)}" if mk_parts else ""
                    syms = ip.get("symbols") or []
                    lines.append(
                        f"👻 影子({len(syms)}币) · ⚡{mb.get('triggered', 0)}笔{mk_txt}"
                    )
            else:
                ip = st.get("inplay_shadow") or {}
                ic = "👻" if alive else "⚫"
                syms = ip.get("symbols") or st.get("symbols") or []
                summ = st.get("summary") or {}
                mb = (summ.get("inplay_shadow") or {}).get("module_b") or {}
                by_tier = (summ.get("inplay_maker_shadow") or {}).get("by_tier") or {}
                mk_parts = [
                    f"{_fmt_maker_tier(t)}:{v.get('strict_fills', 0)}/{v.get('placed', 0)}"
                    for t, v in by_tier.items()
                ]
                mk_txt = f" · 🎯 {' '.join(mk_parts)}" if mk_parts else ""
                lines.append(
                    f"{ic} {lbl}({len(syms)}币) · ⚡{mb.get('triggered', 0)}笔{mk_txt}"
                )
        return "\n".join(lines)

    def _cmd_pnl(self) -> str:
        svcs = self._load_services()
        if not svcs:
            return "💰 暂无在线服务"
        lines = ["💰 盈亏"]
        for d, st in svcs:
            lbl = _service_label(st, d)
            if st.get("mode") == "real_live":
                ls = st.get("live_summary") or {}
                day = float(ls.get("utc_daily_pnl_usdc") or 0.0)
                tot = float(ls.get("realized_pnl_usdc") or 0.0)
                lines.append(f"💰 实盘 {lbl} · 今日 {day:+.2f}u · 累计 {tot:+.2f}u")
                ls_by = ls.get("by_symbol") or {}
                if ls_by:
                    parts = []
                    for sym, v in ls_by.items():
                        w = int(v.get("wins") or 0)
                        lo = int(v.get("losses") or 0)
                        pnl = float(v.get("realized_pnl_usdc") or 0.0)
                        parts.append(f"{str(sym).upper()} {w}W/{lo}L {pnl:+.2f}u")
                    lines.append("  " + " · ".join(parts))
                if (st.get("inplay_shadow") or {}).get("enabled"):
                    summ = st.get("summary") or {}
                    mb = (summ.get("inplay_shadow") or {}).get("module_b") or {}
                    by_tier = (summ.get("inplay_maker_shadow") or {}).get("by_tier") or {}
                    lines.append("👻 影子")
                    lines.append(
                        f"  ⚡ {mb.get('triggered', 0)}笔 "
                        f"{mb.get('snipe_wins', 0)}W/{mb.get('snipe_losses', 0)}L "
                        f"{_inplay_total_pnl(mb):+.2f}u"
                    )
                    for tier, tm in by_tier.items():
                        t_lbl = _fmt_maker_tier(tier)
                        pnl = float(
                            tm.get("rescued_pnl_usdc", tm.get("strict_pnl_usdc")) or 0.0
                        )
                        lines.append(
                            f"  🎯 {t_lbl} {tm.get('strict_fills', 0)}/{tm.get('placed', 0)} "
                            f"{tm.get('strict_wins', 0)}W/{tm.get('strict_losses', 0)}L "
                            f"{pnl:+.2f}u"
                        )
            else:
                summ = st.get("summary") or {}
                mb = (summ.get("inplay_shadow") or {}).get("module_b") or {}
                by_tier = (summ.get("inplay_maker_shadow") or {}).get("by_tier") or {}
                is_shadow = bool((st.get("inplay_shadow") or {}).get("enabled"))
                lines.append(f"{'👻 影子' if is_shadow else '🧪 纸盘'} {lbl}")
                lines.append(
                    f"  ⚡ {mb.get('triggered', 0)}笔 "
                    f"{mb.get('snipe_wins', 0)}W/{mb.get('snipe_losses', 0)}L "
                    f"{_inplay_total_pnl(mb):+.2f}u"
                )
                for tier, tm in by_tier.items():
                    t_lbl = _fmt_maker_tier(tier)
                    pnl = float(tm.get("rescued_pnl_usdc", tm.get("strict_pnl_usdc")) or 0.0)
                    lines.append(
                        f"  🎯 {t_lbl} {tm.get('strict_fills', 0)}/{tm.get('placed', 0)} "
                        f"{tm.get('strict_wins', 0)}W/{tm.get('strict_losses', 0)}L {pnl:+.2f}u"
                    )
        return "\n".join(lines)

    def _cmd_shadow(self) -> str:
        svcs = self._load_services()
        sh_list = [
            (d, st)
            for d, st in svcs
            if (st.get("inplay_shadow") or {}).get("enabled")
            or (st.get("inplay_shadow") or {}).get("inplay_only")
        ]
        if not sh_list:
            return "👻 暂无在线影子盘"
        d, st = sh_list[0]
        _ = d
        ip = st.get("inplay_shadow") or {}
        syms = ip.get("symbols") or st.get("symbols") or []
        summ = st.get("summary") or {}
        mb = (summ.get("inplay_shadow") or {}).get("module_b") or {}
        by_tier = (summ.get("inplay_maker_shadow") or {}).get("by_tier") or {}
        rg = ip.get("risk_guard") or {}
        blocks = rg.get("guard_blocks") or {}
        blk_tot = sum(int(v or 0) for v in blocks.values())
        cb_left = float(rg.get("circuit_breaker_remaining_secs") or 0.0)

        head = f"👻 影子 ({len(syms)}币 · ⏱ {_fmt_uptime(st.get('elapsed_hours'))})"
        if cb_left > 0:
            head += f" · 🚨熔断剩{int(cb_left)}s"
        lines = [
            head,
            f"⚡ Taker {mb.get('triggered', 0)}笔 · "
            f"{mb.get('snipe_wins', 0)}W/{mb.get('snipe_losses', 0)}L · "
            f"{_inplay_total_pnl(mb):+.2f}u",
        ]
        for tier, tm in by_tier.items():
            t_lbl = _fmt_maker_tier(tier)
            pnl = float(tm.get("rescued_pnl_usdc", tm.get("strict_pnl_usdc")) or 0.0)
            canc = int(tm.get("cancelled") or 0)
            salv = int(tm.get("salvaged") or 0)
            saved = float(tm.get("salvage_saved_usdc") or 0.0)
            extra: list[str] = []
            if canc:
                extra.append(f"🚫{canc}")
            if salv:
                extra.append(f"🛟{salv}({saved:+.1f}u)")
            tail = f" · {' '.join(extra)}" if extra else ""
            lines.append(
                f"🎯 {t_lbl} {tm.get('strict_fills', 0)}/{tm.get('placed', 0)} · "
                f"{tm.get('strict_wins', 0)}W/{tm.get('strict_losses', 0)}L · "
                f"{pnl:+.2f}u{tail}"
            )
        if blk_tot > 0:
            top = sorted(blocks.items(), key=lambda kv: -int(kv[1] or 0))[:4]
            blk_s = " ".join(f"{k}:{v}" for k, v in top)
            lines.append(f"🛡️ 拦截 {blk_tot} ({blk_s})")
        return "\n".join(lines)

    def _cmd_pos(self) -> str:
        svcs = [(d, st) for d, st in self._load_services() if st.get("mode") == "real_live"]
        if not svcs:
            return "📦 暂无在线实盘"
        lines = ["📦 持仓与赎回"]
        for d, st in svcs:
            lbl = _service_label(st, d)
            ls = st.get("live_summary") or {}
            open_n = int(ls.get("filled_open") or 0)
            open_exp = float(ls.get("open_exposure_usdc") or 0.0)
            redeemed = int(ls.get("redeemed_count") or 0)
            pending = int(ls.get("redeem_pending_count") or 0)
            lines.append(
                f"• {lbl} · 在途 {open_n}笔/{open_exp:.1f}u · 赎回 {redeemed}"
                + (f"(⏳{pending})" if pending else "")
            )
        return "\n".join(lines)

    def _cmd_risk(self) -> str:
        svcs = [(d, st) for d, st in self._load_services() if st.get("mode") == "real_live"]
        if not svcs:
            return "🛡️ 暂无在线实盘"
        lines = ["🛡️ 风控与余额"]
        for d, st in svcs:
            lbl = _service_label(st, d)
            state, detail = _live_state(st)
            bal = _fmt_u(st.get("collateral_usdc"))
            ls = st.get("live_summary") or {}
            day = float(ls.get("utc_daily_pnl_usdc") or 0.0)
            lines.append(f"💰 {state} {lbl} · 💳 {bal} · 📅 {day:+.2f}u")
            if detail:
                lines.append(f"  原因: {_clip_reason(detail, 36)}")
        return "\n".join(lines)

    def _cmd_health(self) -> str:
        svcs = self._load_services()
        if not svcs:
            return "📡 暂无在线服务"
        now = time.time()
        lines = ["📡 节点状态"]
        for d, st in svcs:
            lbl = _service_label(st, d)
            ic = "🟢" if _is_alive(st, now) else "⚫"
            up = _fmt_uptime(st.get("elapsed_hours"))
            feeds = st.get("feeds") or {}
            clob = _fmt_ms(feeds.get("clob_age_ms"))
            books = feeds.get("books_cached")
            bk_txt = f" · 盘口{books}" if isinstance(books, int) else ""
            lines.append(f"{ic} {lbl} · ⏱ {up} · CLOB {clob}{bk_txt}")
        return "\n".join(lines)

    def _cmd_cfg(self) -> str:
        svcs = [(d, st) for d, st in self._load_services() if st.get("mode") == "real_live"]
        if not svcs:
            return "⚙️ 暂无在线实盘"
        lines = ["⚙️ 核心参数"]
        for d, st in svcs:
            lbl = _service_label(st, d)
            eff = (st.get("runtime_config") or {}).get("effective") or {}
            acc = "🟢" if st.get("accepting_new", True) else "⏸"
            stake = eff.get("stake_usdc")
            min_ev = eff.get("min_ev")
            lo = eff.get("min_ask")
            hi = eff.get("max_ask")
            dlim = eff.get("daily_loss_limit_usdc")
            parts = [f"开仓{acc}"]
            if isinstance(stake, (int, float)):
                parts.append(f"{stake:g}u")
            if isinstance(min_ev, (int, float)):
                parts.append(f"EV≥{min_ev * 100:.1f}%")
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                parts.append(f"Ask {lo:.2f}-{hi:.2f}")
            if isinstance(dlim, (int, float)):
                parts.append(f"日限{dlim:g}u")
            lines.append(f"• {lbl} · " + " · ".join(parts))
        return "\n".join(lines)

    def _cmd_toggle_live(self, *, accepting: bool, args: list[str]) -> str:
        svcs = [(d, st) for d, st in self._load_services() if st.get("mode") == "real_live"]
        if not svcs:
            return "⚠️ 未找到在线实盘目录"
        filt = args[0].strip().lower() if args else "all"
        targets: list[tuple[Path, str]] = []
        for d, st in svcs:
            lbl = _service_label(st, d)
            syms = [str(s).lower() for s in (st.get("symbols") or [])]
            if filt in ("all", "") or filt == lbl.lower() or filt in syms:
                targets.append((d, lbl))
        if not targets:
            return f"⚠️ 未匹配实盘目标: {filt}"

        updated: list[str] = []
        for d, lbl in targets:
            cfg_path = d / "runtime_config.json"
            try:
                cur = load_runtime_config_file(cfg_path)
                ov = dict(cur.get("overrides") or {})
                ov["accepting_new"] = bool(accepting)
                save_runtime_config_file(
                    cfg_path,
                    ov,
                    strategy_overrides=cur.get("strategy_overrides"),
                    reason="TG /resume" if accepting else "TG /pause",
                    updated_by="telegram",
                )
                updated.append(lbl)
            except Exception as exc:
                LOG.warning("Telegram 切换 %s accepting_new 失败: %s", lbl, exc)
        if not updated:
            return "❌ 写入配置失败"
        if accepting:
            return f"▶️ 已恢复实盘 ({', '.join(updated)})"
        return f"⏸ 已暂停实盘 ({', '.join(updated)}) · 👻影子不受影响"

    async def _register_commands(self, http: httpx.AsyncClient) -> None:
        if not self._token or self._commands_registered:
            return
        url = f"https://api.telegram.org/bot{self._token}/setMyCommands"
        try:
            resp = await http.post(url, json={"commands": BOT_COMMANDS}, timeout=8.0)
            if resp.status_code == 200:
                self._commands_registered = True
                LOG.info("Telegram / 指令菜单已注册 (%d 项)", len(BOT_COMMANDS))
        except Exception as exc:
            LOG.debug("Telegram setMyCommands 失败: %s", exc)

    async def _reply(self, http: httpx.AsyncClient, text: str) -> None:
        if not self._token or not self._chat_id or not text:
            return
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        try:
            await http.post(
                url,
                data={"chat_id": self._chat_id, "text": text},
                timeout=8.0,
            )
        except Exception as exc:
            LOG.warning("Telegram 指令回复失败: %s", exc)

    async def poll_once(self, http: httpx.AsyncClient, *, poll_timeout: int = 20) -> int:
        """Fetch and handle pending slash commands once; returns handled count."""
        if not self.enabled or not self._token or not self._chat_id:
            return 0
        url = f"https://api.telegram.org/bot{self._token}/getUpdates"
        params: dict[str, Any] = {
            "timeout": poll_timeout,
            "allowed_updates": json.dumps(["message"]),
        }
        if self._offset is not None:
            params["offset"] = self._offset
        try:
            resp = await http.get(url, params=params, timeout=float(poll_timeout) + 10.0)
        except Exception as exc:
            LOG.debug("Telegram getUpdates 网络异常: %s", exc)
            await asyncio.sleep(3.0)
            return 0
        if resp.status_code == 409:
            LOG.warning("Telegram getUpdates 409 冲突，5s 后重试")
            await asyncio.sleep(5.0)
            return 0
        if resp.status_code != 200:
            await asyncio.sleep(3.0)
            return 0
        try:
            updates = resp.json().get("result") or []
        except Exception:
            return 0

        handled = 0
        now = time.time()
        for upd in updates:
            uid = upd.get("update_id")
            if isinstance(uid, int):
                self._offset = uid + 1
            msg = upd.get("message") or {}
            msg_date = msg.get("date")
            if isinstance(msg_date, (int, float)) and (now - float(msg_date)) > 120.0:
                continue
            chat = msg.get("chat") or {}
            if str(chat.get("id", "")) != self._chat_id:
                continue
            text = str(msg.get("text") or "").strip()
            if not text.startswith("/"):
                continue
            reply = self.handle_command(text)
            if reply:
                await self._reply(http, reply)
                handled += 1
        return handled

    async def run_loop(self, http: httpx.AsyncClient, stop_event: asyncio.Event) -> None:
        if not self.enabled:
            return
        try:
            while not stop_event.is_set():
                if not self._try_acquire_leader():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=15.0)
                    except TimeoutError:
                        continue
                    break
                if not self._commands_registered:
                    await self._register_commands(http)
                await self.poll_once(http, poll_timeout=20)
        except asyncio.CancelledError:
            pass
        finally:
            self._release_leader()
