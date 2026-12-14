"""Real-time NautilusTrader 2.0 Paper Trading mode against live Binance + Polymarket feeds.

Runs inside a NautilusTrader 2.0 ``LiveNode(Environment.SANDBOX)`` wired with the
framework's native Rust ``SandboxExecutionClient`` (``ProbabilityPriceFeeModel`` +
``StaticLatencyModel`` + live ``pUSD``/``USDC`` balances).

``PaperBuyOnlyMMStrategy`` inherits 100% of the live quote routing and order
execution path from ``BuyOnlyFavoriteMMStrategy`` — adding only:
- 5-second post-fill Binance spot markout tracking (live Cancel-on-Move validation)
- Simulated in-window Merge cash recycling & expiry settlement (preferring native
  ``on_instrument_close`` outcomes, with 60s TWAP fallback)
- Append-only JSONL event log + atomic status JSON snapshot every 60 seconds
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import resource
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nautilus_trader.common import TimeEvent
from nautilus_trader.model import (
    BinaryOption,
    LiquiditySide,
    OrderFilled,
    OrderSide,
    QuoteTick,
)

from btc5m_buyonly.config import BuyOnlyMMConfig
from btc5m_buyonly.state_machine import OrderIntent, Outcome
from btc5m_buyonly.storage import TradeStore
from btc5m_buyonly.strategy import (
    BuyOnlyFavoriteMMStrategy,
    _bj_time_str,
    _WindowContext,
)
from btc5m_buyonly.telegram import (
    format_fill_alert,
    format_stats_summary,
    format_window_alert,
    resolve_tg_tag,
)

_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000


class _DarwinRUsageInfoV2(ctypes.Structure):
    """macOS ``rusage_info_v2`` struct layout for zero-fork memory telemetry."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
    ]


_DARWIN_LIBSYSTEM: Any = None


def _get_process_memory_mb() -> tuple[float, float]:
    """Return ``(rss_mb, phys_footprint_mb)`` without spawning subprocesses on macOS."""
    global _DARWIN_LIBSYSTEM
    if sys.platform == "darwin":
        try:
            if _DARWIN_LIBSYSTEM is None:
                _DARWIN_LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            info = _DarwinRUsageInfoV2()
            if _DARWIN_LIBSYSTEM.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) == 0:
                rss = info.ri_resident_size / (1024.0 * 1024.0)
                phys = info.ri_phys_footprint / (1024.0 * 1024.0)
                if rss > 0.0:
                    return (rss, phys if phys > 0.0 else rss)
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        kb = int(out.strip())
        if kb > 0:
            mb = kb / 1024.0
            return (mb, mb)
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mb = ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0
    return (mb, mb)


def _get_process_rss_mb() -> float:
    """Return current process RSS in MiB."""
    return _get_process_memory_mb()[0]


@dataclass(slots=True)
class _PendingMerge:
    condition_id: str
    matched_shares: float
    confirm_at_ns: int


@dataclass(slots=True)
class _PendingMarkout:
    condition_id: str
    outcome: Outcome
    is_taker: bool
    fill_price: float
    fill_qty: float
    spot_at_fill: float
    eval_at_ns: int


@dataclass(slots=True)
class _SettledWindowRecord:
    condition_id: str
    winner: Outcome
    resolution_source: str
    spot_open: float | None
    spot_close: float | None
    up_shares: float
    dn_shares: float
    merged_shares: float
    total_cost: float
    total_fees: float
    payout: float
    net_pnl: float
    maker_fills: int
    taker_fills: int
    flips: int
    settled_at: str


@dataclass
class PaperLedger:
    """Cumulative paper-trading telemetry across all rolling windows."""

    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    spot_ticks: int = 0
    poly_quotes: int = 0
    windows_discovered: int = 0
    windows_settled: int = 0
    winning_windows: int = 0
    losing_windows: int = 0
    flat_windows: int = 0
    sell_orders_submitted: int = 0
    maker_fills: int = 0
    taker_fills: int = 0
    adverse_inflight_fills: int = 0
    merges_completed: int = 0
    merged_shares: float = 0.0
    total_fees: float = 0.0
    realized_pnl: float = 0.0
    peak_pnl: float = 0.0
    max_drawdown: float = 0.0
    resolved_by_exchange: int = 0
    markout_5s_samples: list[float] = field(default_factory=list)
    recent_settled: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=20))


class PaperBuyOnlyMMStrategy(BuyOnlyFavoriteMMStrategy):
    """Thin telemetry & settlement subclass running on native ``SandboxExecutionClient``."""

    def __new__(cls, config: BuyOnlyMMConfig, **_kwargs: Any) -> PaperBuyOnlyMMStrategy:
        return super().__new__(cls, config)

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        base_latency_ms: int = 120,
        cancel_latency_ms: int = 120,
        merge_delay_sec: float = 15.0,
        data_dir: str | Path = "data/paper",
        heartbeat_sec: int = 60,
        initial_bankroll_usdc: float | None = None,
    ) -> None:
        super().__init__(config)
        self._base_latency_ms = max(0, int(base_latency_ms))
        self._cancel_latency_ms = max(0, int(cancel_latency_ms))
        self._merge_delay_ns = max(0, int(merge_delay_sec * _NS_PER_SEC))
        self._heartbeat_sec = max(5, int(heartbeat_sec))
        self._paper_initial_bankroll_usdc: float = float(
            initial_bankroll_usdc
            if initial_bankroll_usdc is not None
            else self.params.paper_initial_bankroll_usdc
        )
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._events_path = self._data_dir / "paper_events.jsonl"
        self._status_path = self._data_dir / "paper_status.json"
        if self._store is None:
            self._store = TradeStore(self._data_dir / "trades.db")

        self._pending_merges: list[_PendingMerge] = []
        self._pending_markouts: list[_PendingMarkout] = []
        self._settled_cids: set[str] = set()
        self._window_cost: dict[str, float] = {}
        self._window_side: dict[str, str] = {}
        self.ledger = PaperLedger()
        if self._store is not None and hasattr(self._store, "query_target_stats"):
            w, lo, pnl = self._store.query_target_stats(
                self._store.db_path,
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
            )
            self.ledger.winning_windows = w
            self.ledger.losing_windows = lo
            self.ledger.realized_pnl = pnl
            self.ledger.peak_pnl = max(0.0, pnl)
        if (
            self._bankroll_tracker.peak_equity_usdc is None
            and self._store is not None
            and hasattr(self._store, "load_runtime_state")
        ):
            raw_hwm = self._store.load_runtime_state(self._hwm_state_key)
            if raw_hwm is not None:
                try:
                    parsed_hwm = float(raw_hwm)
                    if parsed_hwm > 0.0:
                        self._bankroll_tracker.peak_equity_usdc = parsed_hwm
                        self._last_persisted_hwm = parsed_hwm
                except ValueError:
                    pass
        if self.params.dynamic_sizing_enabled:
            init_eq = max(0.0, self._paper_initial_bankroll_usdc + self.ledger.realized_pnl)
            self._evaluate_bankroll(
                equity_usdc=init_eq,
                free_usdc=init_eq,
                is_flat=True,
                cumulative_pnl=self.ledger.realized_pnl,
                allow_withdrawal_rebase=False,
            )

    def _runtime_mode(self) -> str:
        return "PAPER"

    def _sizing_cumulative_pnl(self) -> float:
        return self.ledger.realized_pnl

    def _allow_withdrawal_rebase(self) -> bool:
        return False

    def _sizing_balances(self) -> tuple[float, float] | None:
        base_equity = self._paper_initial_bankroll_usdc + self.ledger.realized_pnl
        open_net_spent = 0.0
        open_inv_value = 0.0
        resting_locked = 0.0
        for cid, ctx in self._windows.items():
            spent = max(0.0, self._window_cost.get(cid, 0.0) - ctx.sm.merged_shares)
            open_net_spent += spent
            open_inv_value += ctx.sm.open_inventory_value_usdc()
            if ctx.sm.active_order is not None:
                resting_locked += ctx.sm.active_order.price * ctx.sm.active_order.size
        paper_equity = max(0.0, base_equity - open_net_spent + open_inv_value)
        paper_free = max(0.0, base_equity - open_net_spent - resting_locked)
        return (paper_equity, paper_free)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        super().on_start()
        for cid in self._windows:
            self._window_cost.setdefault(cid, 0.0)
        self.clock.set_timer(
            name="paper_heartbeat",
            interval=timedelta(seconds=self._heartbeat_sec),
        )
        self.clock.set_timer(
            name="tg_summary",
            interval=timedelta(minutes=max(5, int(self.config.tg_summary_mins))),
        )
        self._tg_summary_only = os.environ.get("TG_SUMMARY_ONLY", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self._tg_send(
            "\n".join(
                [
                    f"🚀 [{resolve_tg_tag()}] 模拟盘启动",
                    "",
                    f"🕐 {_bj_time_str()}",
                    f"🎯 {self.params.symbol.upper()} {self.params.interval_mins}m · "
                    f"锁仓 {self.params.clip_shares:g}/{self.params.max_net_shares:g}股 "
                    f"(上限≤${self.params.max_net_shares * self.params.entry_max_price:.2f})",
                    f"⏱ 模拟延迟 base={self._base_latency_ms}ms / cxl={self._cancel_latency_ms}ms",
                    f"📈 MA过滤={'开' if self.params.ma_enabled else '关'} · "
                    f"统计推送=每{self.config.tg_summary_mins}分钟"
                    + (" (仅汇总)" if self._tg_summary_only else ""),
                ]
            )
        )
        self._emit_event(
            "PAPER_STARTED",
            {
                "execution_engine": "SandboxExecutionClient",
                "symbol": self.params.symbol,
                "interval_mins": self.params.interval_mins,
                "clip_shares": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "base_latency_ms": self._base_latency_ms,
                "cancel_latency_ms": self._cancel_latency_ms,
                "ma_enabled": self.params.ma_enabled,
                "ma_warm": bool(
                    self._ma_engine is not None and self._ma_engine.snapshot().warm
                ),
                "dynamic_sizing_enabled": self.params.dynamic_sizing_enabled,
                "paper_initial_bankroll_usdc": self._paper_initial_bankroll_usdc,
            },
        )
        self._write_status_snapshot()

    def on_stop(self) -> None:
        super().on_stop()
        s = self._write_status_snapshot()
        self._emit_event("PAPER_STOPPED", s)
        if self._notifier is not None:
            self._notifier.stop(wait_sec=2.0)
        if self._store is not None:
            self._store.close(wait_sec=5.0)

    def on_instrument(self, instrument: Any) -> None:
        before = len(self._windows)
        if isinstance(instrument, BinaryOption):
            now_ns = self._now_ns()
            if now_ns > 0 and instrument.expiration_ns <= now_ns:
                return
            cond_id = self._extract_condition_id(instrument)
            if cond_id in self._settled_cids:
                return
        super().on_instrument(instrument)
        if len(self._windows) > before:
            self.ledger.windows_discovered += len(self._windows) - before
            for cid, ctx in self._windows.items():
                if cid not in self._window_cost:
                    self._window_cost[cid] = 0.0
                    self._emit_event(
                        "WINDOW_REGISTERED",
                        {
                            "condition_id": cid,
                            "up_id": ctx.up_instrument_id.value,
                            "down_id": ctx.down_instrument_id.value,
                            "window_start_ns": ctx.sm.window_start_ns,
                            "window_end_ns": ctx.sm.window_end_ns,
                        },
                    )

    def on_time_event(self, event: TimeEvent) -> None:
        ts_ns = self._now_ns(event.ts_event)
        self._process_scheduled(ts_ns)
        super().on_time_event(event)
        if event.name == "paper_heartbeat":
            gc.collect()
            s = self._write_status_snapshot()
            top_block = ""
            if s["blocked_by_reason"]:
                reason, cnt = max(s["blocked_by_reason"].items(), key=lambda kv: kv[1])
                top_block = f" top_block={reason}:{cnt}"
            ma_str = (
                f" {self._ma_engine.snapshot(self._last_spot_mid).format_heartbeat()}"
                if self._ma_engine is not None
                else ""
            )
            sz_str = ""
            if self.params.dynamic_sizing_enabled:
                dec = self._bankroll_tracker.last_decision
                if dec is None:
                    bal = self._sizing_balances()
                    if bal is not None:
                        dec, _ = self._evaluate_bankroll(
                            equity_usdc=bal[0],
                            free_usdc=bal[1],
                            is_flat=self._is_flat_across_windows(),
                            cumulative_pnl=self.ledger.realized_pnl,
                            allow_withdrawal_rebase=False,
                        )
                if dec is not None:
                    sz_str = f" {dec.format_heartbeat()}"
            self.log.info(
                f"[PAPER {self.params.symbol.upper()} {self.params.interval_mins}m] "
                f"spot={s['last_spot_mid']} vol={s['sigma_1m_bps']}bp "
                f"active_win={s['active_windows']} "
                f"settled={s['windows_settled']} ({s['winning_windows']}W/{s['losing_windows']}L) "
                f"fills={s['maker_fills']}M/{s['taker_fills']}T "
                f"merges={s['merged_shares']:.1f}sh "
                f"pnl={s['realized_pnl']:+.2f} dd={s['max_drawdown']:.2f} "
                f"mk5s={s['avg_markout_5s_bps']} rss={s['rss_mb']:.1f}MB "
                f"phys={s['phys_footprint_mb']:.1f}MB{top_block}{ma_str}{sz_str}"
            )
        elif event.name == "tg_summary":
            self._push_tg_stats_summary()

    def _push_tg_stats_summary(self) -> None:
        """Send periodic performance summary from SQLite (fallback to in-memory ledger)."""
        traded = self.ledger.winning_windows + self.ledger.losing_windows
        wins = self.ledger.winning_windows
        losses = self.ledger.losing_windows
        total_vol = self.ledger.total_cost_usdc
        total_pnl = self.ledger.realized_pnl
        maker_fills = self.ledger.maker_fills
        taker_fills = self.ledger.taker_fills
        merged_sh = self.ledger.merged_shares

        if self._store is not None and self._store.db_path.exists():
            res = TradeStore.query_summary(
                self._store.db_path,
                mode="PAPER",
                symbol=self.params.symbol,
            )
            if res.get("exists"):
                w = res["windows"]
                f = res["fills"]
                traded = int(w.get("traded_windows") or 0)
                wins = int(w.get("wins") or 0)
                losses = int(w.get("losses") or 0)
                total_vol = float(w.get("total_volume") or 0.0)
                total_pnl = float(w.get("total_pnl") or 0.0)
                merged_sh = float(w.get("merged_shares") or 0.0)
                tot_f = int(f.get("total_fills") or 0)
                maker_fills = int(f.get("maker_fills") or 0)
                taker_fills = max(0, tot_f - maker_fills)

        spot_str = f"BTC ${self._last_spot_mid:,.1f}" if self._last_spot_mid else "BTC -"
        extra = (
            f"📡 {spot_str} · 活跃窗 {len(self._windows)} · 已结算 {self.ledger.windows_settled}"
        )
        self._tg_send(
            format_stats_summary(
                mode="PAPER",
                time_bj=_bj_time_str(),
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                traded_windows=traded,
                wins=wins,
                losses=losses,
                total_volume=total_vol,
                total_pnl=total_pnl,
                maker_fills=maker_fills,
                taker_fills=taker_fills,
                merged_shares=merged_sh,
                max_drawdown=self.ledger.max_drawdown,
                extra_line=extra,
            )
        )

    # ------------------------------------------------------------------
    # Market Data & Native Sandbox Execution Callbacks
    # ------------------------------------------------------------------

    def on_quote(self, quote: QuoteTick) -> None:
        if self._stopping:
            return
        if quote.instrument_id == self.config.spot_instrument_id:
            self.ledger.spot_ticks += 1
        elif quote.instrument_id in self._inst_to_window:
            self.ledger.poly_quotes += 1

        super().on_quote(quote)
        if self._pending_merges or self._pending_markouts:
            self._process_scheduled(self._now_ns(quote.ts_event))

    def _handle_merge_request(
        self,
        condition_id: str,
        matched_shares: float,
        ts_ns: int,
    ) -> None:
        """Simulate asynchronous relayer merge confirmation after ``merge_delay_sec``."""
        if not any(m.condition_id == condition_id for m in self._pending_merges):
            self._pending_merges.append(
                _PendingMerge(
                    condition_id=condition_id,
                    matched_shares=matched_shares,
                    confirm_at_ns=ts_ns + self._merge_delay_ns,
                )
            )

    def _finish_entry(self, cid: str, now: int, status: str) -> None:
        """Record terminal timing for both filled and missed BUILD orders."""
        watch = self._entry_watch
        super()._finish_entry(cid, now, status)
        if not watch or watch.cid != cid:
            return
        payload = {
            "condition_id": watch.condition_id,
            "order_id": cid,
            "status": status,
            "outcome": watch.outcome,
            "limit": watch.limit,
            "fair_up": watch.fair_up,
            "submitted_ns": watch.submitted_ns,
            "accept_ms": (
                (watch.accepted_ns - watch.submitted_ns) / _NS_PER_MS if watch.accepted_ns else None
            ),
            "first_fill_event_ms": (
                (watch.first_fill_event_ns - watch.submitted_ns) / _NS_PER_MS
                if watch.first_fill_event_ns else None
            ),
            "first_fill_received_ms": (
                (watch.first_fill_received_ns - watch.submitted_ns) / _NS_PER_MS
                if watch.first_fill_received_ns else None
            ),
            "terminal_ms": (now - watch.submitted_ns) / _NS_PER_MS,
            "cancel_intent_to_terminal_ms": (
                (now - watch.cancel_intent_ns) / _NS_PER_MS if watch.cancel_intent_ns else None
            ),
            "timed_out": watch.timed_out,
        }
        try:
            self._emit_event("BUILD_TERMINAL", payload)
        except OSError as exc:
            self.log.warning(f"Paper BUILD timing write failed for {cid}: {exc}")

    def on_order_filled(self, event: OrderFilled) -> None:
        """Record paper fill telemetry from native ``SandboxExecutionClient`` events."""
        cid = event.client_order_id.value
        if cid.startswith("EXPIRATION-"):
            return
        adverse_inflight = self._is_adverse_inflight_fill(cid)
        order_meta = self._order_to_window.get(cid)
        inst_meta = self._inst_to_window.get(event.instrument_id)

        if event.order_side == OrderSide.SELL:
            self.ledger.sell_orders_submitted += 1

        super().on_order_filled(event)

        if inst_meta is None:
            return
        cond_id, outcome = inst_meta
        intent: OrderIntent | None = order_meta[1] if order_meta is not None else None
        qty = event.last_qty.as_double()
        price = event.last_px.as_double()
        fee = event.commission.as_double() if event.commission is not None else 0.0
        is_taker = event.liquidity_side == LiquiditySide.TAKER
        ts_ns = self._now_ns(event.ts_event)

        self._window_cost[cond_id] = self._window_cost.get(cond_id, 0.0) + qty * price + fee
        self._window_side.setdefault(cond_id, outcome)
        if is_taker:
            self.ledger.taker_fills += 1
        else:
            self.ledger.maker_fills += 1
        if adverse_inflight:
            self.ledger.adverse_inflight_fills += 1
        self.ledger.total_fees += fee

        if self._last_spot_mid is not None:
            self._pending_markouts.append(
                _PendingMarkout(
                    condition_id=cond_id,
                    outcome=outcome,
                    is_taker=is_taker,
                    fill_price=price,
                    fill_qty=qty,
                    spot_at_fill=self._last_spot_mid,
                    eval_at_ns=ts_ns + 5 * _NS_PER_SEC,
                )
            )

        self._emit_event(
            "PAPER_FILL",
            {
                "symbol": self.params.symbol,
                "condition_id": cond_id,
                "order_id": cid,
                "outcome": outcome,
                "qty": round(qty, 4),
                "price": round(price, 4),
                "fee": round(fee, 6),
                "liquidity": "TAKER" if is_taker else "MAKER",
                "intent": intent.value if intent is not None else "UNKNOWN",
                "adverse_inflight": adverse_inflight,
                "spot_mid": self._last_spot_mid,
            },
        )
        if self._store is not None:
            self._store.record_fill(
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                condition_id=cond_id,
                order_id=cid,
                outcome=outcome,
                side="BUY",
                intent=intent.value if intent is not None else "UNKNOWN",
                liquidity="TAKER" if is_taker else "MAKER",
                qty=qty,
                price=price,
                fee=fee,
                adverse_inflight=adverse_inflight,
                spot_mid=self._last_spot_mid,
            )
        ctx_p = self._windows.get(cond_id)
        if not getattr(self, "_tg_summary_only", False):
            self._tg_send(
                format_fill_alert(
                    mode="PAPER",
                    time_bj=_bj_time_str(),
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    outcome=outcome,
                    amount_usdc=qty * price + fee,
                    price=price,
                    qty=qty,
                    intent=intent.value if intent is not None else None,
                    book_up_bid=ctx_p.book_up.bid if (ctx_p and ctx_p.book_up) else None,
                    book_up_ask=ctx_p.book_up.ask if (ctx_p and ctx_p.book_up) else None,
                    book_dn_bid=ctx_p.book_dn.bid if (ctx_p and ctx_p.book_dn) else None,
                    book_dn_ask=ctx_p.book_dn.ask if (ctx_p and ctx_p.book_dn) else None,
                )
            )

    # ------------------------------------------------------------------
    # Simulated Merge, 5s Markout & Expiry Settlement
    # ------------------------------------------------------------------

    def _process_scheduled(self, ts_ns: int) -> None:
        if self._pending_merges:
            still_merges: list[_PendingMerge] = []
            for pm in self._pending_merges:
                if ts_ns >= pm.confirm_at_ns:
                    ctx = self._windows.get(pm.condition_id)
                    if ctx is not None:
                        actual = min(pm.matched_shares, ctx.sm.matched_shares)
                        if actual > 0.0:
                            ctx.sm.on_merge_confirmed(actual)
                            self.ledger.merges_completed += 1
                            self.ledger.merged_shares += actual
                            self._emit_event(
                                "PAPER_MERGE",
                                {
                                    "symbol": self.params.symbol,
                                    "condition_id": pm.condition_id,
                                    "merged_shares": round(actual, 4),
                                    "cash_recycled_usdc": round(actual, 4),
                                },
                            )
                            if self._store is not None:
                                self._store.record_capital_event(
                                    mode="PAPER",
                                    symbol=self.params.symbol,
                                    interval_mins=self.params.interval_mins,
                                    condition_id=pm.condition_id,
                                    event_type="MERGE",
                                    amount_usdc=actual,
                                )
                else:
                    still_merges.append(pm)
            self._pending_merges = still_merges

        if self._pending_markouts and self._last_spot_mid is not None:
            still_mk: list[_PendingMarkout] = []
            for mk in self._pending_markouts:
                if ts_ns >= mk.eval_at_ns:
                    sign = 1.0 if mk.outcome == "Up" else -1.0
                    ret_bps = (
                        sign * (self._last_spot_mid - mk.spot_at_fill) / mk.spot_at_fill * 10_000.0
                    )
                    self.ledger.markout_5s_samples.append(ret_bps)
                    if len(self.ledger.markout_5s_samples) > 500:
                        self.ledger.markout_5s_samples = self.ledger.markout_5s_samples[-500:]
                else:
                    still_mk.append(mk)
            self._pending_markouts = still_mk

    def _report_entry(self, ctx: _WindowContext, *, complete: bool) -> None:
        trace = ctx.sm.entry_trace
        if trace:
            self._emit_event("ENTRY_DIAGNOSTICS", trace.summary(ctx.sm, complete))

    def _on_window_expiring(self, ctx: _WindowContext, now_ns: int) -> None:
        """Settle window PnL right before ``BuyOnlyFavoriteMMStrategy`` prunes it."""
        self._settle_window(ctx, now_ns)

    def _settle_window(self, ctx: _WindowContext, ts_ns: int) -> None:
        _ = ts_ns
        cid = ctx.condition_id
        if cid in self._settled_cids:
            return
        self._settled_cids.add(cid)

        sm = ctx.sm
        spot_open = sm.spot_open
        spot_close: float | None = None
        if self.params.twap_window_sec > 0.0:
            spot_close = self._spot_twap.twap(
                end_ms=sm.window_end_ns // _NS_PER_MS,
                window_sec=self.params.twap_window_sec,
            )
        if spot_close is None:
            spot_close = self._last_spot_mid

        resolution_source = "twap_close"
        winner: Outcome = "Up"
        if ctx.resolved_winner is not None:
            winner = ctx.resolved_winner
            resolution_source = "instrument_close"
            self.ledger.resolved_by_exchange += 1
        elif spot_open is not None and spot_close is not None:
            winner = "Up" if spot_close >= spot_open else "Down"
        elif ctx.book_up is not None and ctx.book_dn is not None:
            winner = "Up" if ctx.book_up.bid >= ctx.book_dn.bid else "Down"
            resolution_source = "book_bid"

        total_cost = self._window_cost.pop(cid, 0.0)
        first_side = self._window_side.pop(cid, None)
        unmerged_payout = sm.up_shares if winner == "Up" else sm.dn_shares
        total_payout = sm.merged_shares + unmerged_payout
        net_pnl = total_payout - total_cost

        self.ledger.windows_settled += 1
        if total_cost > 0.0 or sm.maker_fills + sm.taker_fills > 0:
            if net_pnl > 1e-6:
                self.ledger.winning_windows += 1
            elif net_pnl < -1e-6:
                self.ledger.losing_windows += 1
            else:
                self.ledger.flat_windows += 1
        else:
            self.ledger.flat_windows += 1

        self.ledger.realized_pnl += net_pnl
        if self.ledger.realized_pnl > self.ledger.peak_pnl:
            self.ledger.peak_pnl = self.ledger.realized_pnl
        dd = self.ledger.peak_pnl - self.ledger.realized_pnl
        if dd > self.ledger.max_drawdown:
            self.ledger.max_drawdown = dd

        if self.params.dynamic_sizing_enabled:
            other_flat = all(
                c.sm.up_shares <= self.params.dust_shares
                and c.sm.dn_shares <= self.params.dust_shares
                and c.sm.active_order is None
                for other_cid, c in self._windows.items()
                if other_cid != cid
            )
            if other_flat:
                eq = max(0.0, self._paper_initial_bankroll_usdc + self.ledger.realized_pnl)
                self._evaluate_bankroll(
                    equity_usdc=eq,
                    free_usdc=eq,
                    is_flat=True,
                    cumulative_pnl=self.ledger.realized_pnl,
                    allow_withdrawal_rebase=False,
                )

        rec = _SettledWindowRecord(
            condition_id=cid,
            winner=winner,
            resolution_source=resolution_source,
            spot_open=spot_open,
            spot_close=spot_close,
            up_shares=round(sm.up_shares, 4),
            dn_shares=round(sm.dn_shares, 4),
            merged_shares=round(sm.merged_shares, 4),
            total_cost=round(total_cost, 4),
            total_fees=round(sm.total_fees, 4),
            payout=round(total_payout, 4),
            net_pnl=round(net_pnl, 4),
            maker_fills=sm.maker_fills,
            taker_fills=sm.taker_fills,
            flips=sm.flips,
            settled_at=datetime.now(UTC).isoformat(),
        )
        rec_dict = {
            "symbol": self.params.symbol,
            "condition_id": rec.condition_id,
            "winner": rec.winner,
            "resolution_source": rec.resolution_source,
            "spot_open": rec.spot_open,
            "spot_close": rec.spot_close,
            "up_shares": rec.up_shares,
            "dn_shares": rec.dn_shares,
            "merged_shares": rec.merged_shares,
            "total_cost": rec.total_cost,
            "total_fees": rec.total_fees,
            "payout": rec.payout,
            "net_pnl": rec.net_pnl,
            "maker_fills": rec.maker_fills,
            "taker_fills": rec.taker_fills,
            "flips": rec.flips,
            "settled_at": rec.settled_at,
        }
        self.ledger.recent_settled.append(rec_dict)
        self._emit_event("WINDOW_SETTLED", rec_dict)

        if self._pending_merges:
            self._pending_merges = [m for m in self._pending_merges if m.condition_id != cid]
        summary = self._write_status_snapshot()
        if self._store is not None:
            self._store.record_window_result(
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                condition_id=cid,
                winner=winner,
                resolution_source=resolution_source,
                side_traded=first_side or "",
                spot_open=spot_open,
                spot_close=spot_close,
                up_shares=sm.up_shares,
                dn_shares=sm.dn_shares,
                merged_shares=sm.merged_shares,
                total_cost=total_cost,
                total_fees=sm.total_fees,
                payout=total_payout,
                net_pnl=net_pnl,
                cumulative_pnl=self.ledger.realized_pnl,
                maker_fills=sm.maker_fills,
                taker_fills=sm.taker_fills,
                flips=sm.flips,
            )
        if (total_cost > 0.0 or sm.maker_fills + sm.taker_fills > 0) and not getattr(
            self, "_tg_summary_only", False
        ):
            side_label = first_side or winner
            cum_pnl = summary["realized_pnl"]
            self._tg_send(
                format_window_alert(
                    mode="PAPER",
                    time_bj=_bj_time_str(),
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    side_label=side_label,
                    amount_usdc=total_cost,
                    net_pnl=net_pnl,
                    cumulative_pnl=cum_pnl,
                    wins=summary["winning_windows"],
                    losses=summary["losing_windows"],
                )
            )

    # ------------------------------------------------------------------
    # Telemetry Persistence
    # ------------------------------------------------------------------

    def get_paper_summary(self) -> dict[str, Any]:
        metrics = self.get_metrics()
        mk = self.ledger.markout_5s_samples
        avg_mk = round(sum(mk) / len(mk), 2) if mk else None
        total_fills = self.ledger.maker_fills + self.ledger.taker_fills
        active_window_snapshots = {
            cid: ctx.sm.pricing_snapshot() for cid, ctx in self._windows.items()
        }

        rss_mb, phys_mb = _get_process_memory_mb()
        return {
            "updated_at": datetime.now(UTC).isoformat(),
            "started_at": self.ledger.started_at,
            "execution_engine": "SandboxExecutionClient",
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "last_spot_mid": round(self._last_spot_mid, 2) if self._last_spot_mid else None,
            "sigma_1m_bps": round(self._vol_estimator.sigma_1m_bps, 2),
            "spot_ticks": self.ledger.spot_ticks,
            "poly_quotes": self.ledger.poly_quotes,
            "active_windows": len(self._windows),
            "windows_discovered": self.ledger.windows_discovered,
            "windows_settled": self.ledger.windows_settled,
            "winning_windows": self.ledger.winning_windows,
            "losing_windows": self.ledger.losing_windows,
            "flat_windows": self.ledger.flat_windows,
            "resolved_by_exchange": self.ledger.resolved_by_exchange,
            "orders_submitted": metrics["orders_submitted"],
            "entry_route": self.params.entry_guard.route if self.params.entry_guard else None,
            "entry_unresolved": metrics["entry_unresolved"],
            "rtt_paused": metrics["rtt_paused"],
            "rtt_pause_trips": metrics["rtt_pause_trips"],
            "sell_orders_submitted": self.ledger.sell_orders_submitted,
            "rejected_post_only": metrics["rejected_post_only"],
            "maker_fills": self.ledger.maker_fills,
            "taker_fills": self.ledger.taker_fills,
            "maker_ratio": round(self.ledger.maker_fills / total_fills, 4) if total_fills else 0.0,
            "adverse_inflight_fills": self.ledger.adverse_inflight_fills,
            "merges_completed": self.ledger.merges_completed,
            "merged_shares": round(self.ledger.merged_shares, 2),
            "total_fees": round(self.ledger.total_fees, 4),
            "realized_pnl": round(self.ledger.realized_pnl, 4),
            "max_drawdown": round(self.ledger.max_drawdown, 4),
            "avg_markout_5s_bps": avg_mk,
            "markout_5s_count": len(mk),
            "rss_mb": round(rss_mb, 2),
            "phys_footprint_mb": round(phys_mb, 2),
            "cancels_by_reason": dict(metrics["cancels_by_reason"]),
            "blocked_by_reason": dict(metrics["blocked_by_reason"]),
            "ma_regime": metrics["ma_regime"],
            "dynamic_sizing": metrics["dynamic_sizing"],
            **(
                {
                    "paper_equity_usdc": round(
                        max(0.0, self._paper_initial_bankroll_usdc + self.ledger.realized_pnl), 4
                    )
                }
                if self.params.dynamic_sizing_enabled
                else {}
            ),
            "active_window_snapshots": active_window_snapshots,
            "recent_settled": list(self.ledger.recent_settled)[-5:],
        }

    def _emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        line = json.dumps(
            {
                "ts": datetime.now(UTC).isoformat(),
                "event": event_type,
                **payload,
            },
            separators=(",", ":"),
        )
        with self._events_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _write_status_snapshot(self) -> dict[str, Any]:
        summary = self.get_paper_summary()
        tmp = self._status_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self._status_path)
        return summary
