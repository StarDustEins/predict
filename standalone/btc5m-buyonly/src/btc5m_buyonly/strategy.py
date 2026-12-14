"""NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

import re
import statistics
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.common import TimeEvent
from nautilus_trader.model import (
    BinaryOption,
    ClientOrderId,
    InstrumentClose,
    InstrumentCloseType,
    InstrumentId,
    LiquiditySide,
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderPendingCancel,
    OrderRejected,
    OrderSide,
    OrderUpdated,
    Price,
    Quantity,
    QuoteTick,
    TimeInForce,
)
from nautilus_trader.trading import Strategy

from btc5m_buyonly.config import BuyOnlyMMConfig, StrategyParams
from btc5m_buyonly.ma_regime import MultiTimeframeMAEngine
from btc5m_buyonly.pricing import RollingSubsampledVolEstimator, SpotTwapTracker
from btc5m_buyonly.sizing import BankrollTracker, SizingDecision
from btc5m_buyonly.state_machine import (
    Action,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
    WindowStateMachine,
)
from btc5m_buyonly.telegram import format_fill_alert, format_window_alert
from btc5m_buyonly.trial import Trial


class Notifier(Protocol):
    """Optional asynchronous notification interface (no-op by default)."""

    enabled: bool

    def send(self, text: str) -> bool: ...

    def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> bool: ...

    def stop(self, *, wait_sec: float = 2.0) -> None: ...


class NoOpNotifier:
    """Zero-overhead no-op notifier when external alerting is not configured."""

    enabled: bool = False

    def send(self, text: str) -> bool:
        _ = text
        return False

    def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> bool:
        _ = (key, text, min_interval_sec)
        return False

    def stop(self, *, wait_sec: float = 2.0) -> None:
        _ = wait_sec


def hwm_state_key(mode: str, symbol: str, interval_mins: int) -> str:
    """Canonical ``runtime_state`` key for persisted ``peak_equity_usdc`` HWM."""
    clean_sym = symbol.strip().upper().removesuffix("USDT")
    return f"peak_equity_usdc:{mode.strip().upper()}:{clean_sym}:{int(interval_mins)}"


_BJ_TZ = timezone(timedelta(hours=8))


def _bj_time_str() -> str:
    return datetime.now(_BJ_TZ).strftime("%m-%d %H:%M:%S")


_SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "BTC": ("btc", "bitcoin"),
    "ETH": ("eth", "ethereum"),
    "SOL": ("sol", "solana"),
    "XRP": ("xrp", "ripple"),
    "DOGE": ("doge", "dogecoin"),
}


@dataclass
class _EntryWatch:
    cid: str
    condition_id: str
    submitted_ns: int
    accepted_ns: int = 0
    cancel_intent_ns: int = 0
    timed_out: bool = False
    outcome: Outcome | None = None
    limit: float | None = None
    fair_up: float | None = None
    first_fill_event_ns: int = 0
    first_fill_received_ns: int = 0


@dataclass
class _WindowContext:
    """Runtime binding between a Polymarket Up/Down instrument pair and its state machine."""

    condition_id: str
    up_instrument_id: InstrumentId
    down_instrument_id: InstrumentId
    sm: WindowStateMachine
    book_up: BookTop | None = None
    book_dn: BookTop | None = None
    resolved_winner: Outcome | None = None
    reject_backoff_until_ns: int = 0
    consecutive_po_rejects: int = 0
    consecutive_tp_min_size_rejects: int = 0
    tp_lock_extra_buffer_until_ns: int = 0
    up_ts_ns: int = 0
    down_ts_ns: int = 0


class BuyOnlyFavoriteMMStrategy(Strategy):
    """NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy.

    Subscribes to Binance spot quotes for sub-millisecond Cancel-on-Move protection
    and Polymarket Up/Down BinaryOption quotes for single-level best-bid pegging,
    buy-opposite TP_LOCK, and two-stage synthetic stop-loss. Never submits SELL orders.
    """

    config: BuyOnlyMMConfig

    def __init__(self, config: BuyOnlyMMConfig) -> None:
        super().__init__(config)
        self.params: StrategyParams = config.params
        self._vol_estimator = RollingSubsampledVolEstimator(
            default_sigma_1m_bps=self.params.default_sigma_1m_bps,
            lookback_sec=self.params.vol_lookback_sec,
            sample_sec=self.params.vol_sample_sec,
            iv_scale=self.params.vol_iv_scale,
            min_sigma_1m_bps=self.params.min_sigma_1m_bps,
            max_sigma_1m_bps=self.params.max_sigma_1m_bps,
        )
        self._spot_twap = SpotTwapTracker(window_sec=max(1.0, self.params.twap_window_sec))
        self._ma_engine: MultiTimeframeMAEngine | None = (
            config.ma_engine
            if config.ma_engine is not None
            else (
                MultiTimeframeMAEngine.from_params(self.params)
                if self.params.ma_enabled
                else None
            )
        )
        self._windows: dict[str, _WindowContext] = {}
        self._inst_to_window: dict[InstrumentId, tuple[str, Outcome]] = {}
        self._order_to_window: dict[str, tuple[str, OrderIntent]] = {}
        self._pending_cancel_cids: set[str] = set()
        self._cancel_reasons: dict[str, str] = {}
        self._unaccepted_cids: set[str] = set()
        self._deferred_emergency_cancels: dict[str, str] = {}
        self._deferred_requote_cids: set[str] = set()
        self._order_submit_ts_ns: dict[str, int] = {}
        self._order_cancel_ts_ns: dict[str, int] = {}
        self._rtt_samples_ms: deque[float] = deque(maxlen=self.params.rtt_guard_window)
        self._rtt_pause_until_ns: int = 0
        self._rtt_pause_trips: int = 0
        self._pending_instruments: dict[str, dict[Outcome, BinaryOption]] = {}
        self._spot_ts_ns = 0
        self._entry_watch: _EntryWatch | None = None
        self._trial: Trial | None = None
        self._order_history: dict[str, tuple[str, OrderIntent]] = {}
        self._last_spot_mid: float | None = None
        self._monotonic_ts_ns: int = 0
        self._orders_submitted: int = 0
        self._rejected_post_only_count: int = 0
        self._stopping: bool = False
        self._notifier: Any = config.notifier if config.notifier is not None else NoOpNotifier()
        self._store: Any | None = config.store
        self._store_mode: str = self._runtime_mode()
        self._hwm_state_key: str = hwm_state_key(
            self._store_mode,
            self.params.symbol,
            self.params.interval_mins,
        )
        self._recycled_cash_credit: float = 0.0
        self._recycled_cash_updated_at: float = 0.0
        self._last_reported_acct_free: float | None = None
        self._unsettled_fill_spend: float = 0.0
        self._merge_enqueue_acct_free: dict[str, float] = {}
        self._redeem_enqueue_acct_free: dict[str, float] = {}
        self._last_capital_confirm_mono: float = 0.0
        self._last_account_query_mono: float = 0.0
        self._live_window_cost: dict[str, float] = {}
        self._live_window_side: dict[str, str] = {}
        self._live_settled_cids: set[str] = set()
        self._live_wins: int = 0
        self._live_losses: int = 0
        self._live_cumulative_pnl: float = 0.0
        init_peak_hwm = config.initial_peak_equity_usdc
        if (
            init_peak_hwm is None
            and self._store is not None
            and hasattr(self._store, "load_runtime_state")
        ):
            raw_hwm = self._store.load_runtime_state(self._hwm_state_key)
            if raw_hwm is not None:
                try:
                    parsed_hwm = float(raw_hwm)
                    if parsed_hwm > 0.0:
                        init_peak_hwm = parsed_hwm
                except ValueError:
                    pass
        self._bankroll_tracker = BankrollTracker(
            initial_equity_usdc=config.initial_equity_usdc,
            initial_peak_equity_usdc=init_peak_hwm,
        )
        self._last_persisted_hwm: float | None = self._bankroll_tracker.peak_equity_usdc
        self._backtest_fixed_equity: float | None = config.initial_equity_usdc
        self._pending_redeem_usdc: dict[str, tuple[float, float]] = {}
        if (
            type(self) is BuyOnlyFavoriteMMStrategy
            and self._store is not None
            and hasattr(self._store, "query_target_stats")
        ):
            w, lo, pnl = self._store.query_target_stats(
                self._store.db_path,
                mode="LIVE",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
            )
            self._live_wins = w
            self._live_losses = lo
            self._live_cumulative_pnl = pnl
        self._archived_maker_fills: int = 0
        self._archived_taker_fills: int = 0
        self._archived_merges_requested: int = 0
        self._archived_merged_shares: float = 0.0
        self._archived_total_fees: float = 0.0
        self._archived_cancels_by_reason: dict[str, int] = {}
        self._archived_blocked_by_reason: dict[str, int] = {}
        self._archived_windows: deque[tuple[str, dict[str, Any]]] = deque(maxlen=32)

    def _runtime_mode(self) -> str:
        return "LIVE"

    def _persist_hwm_if_changed(self) -> None:
        """Asynchronously persist HWM updates to SQLite ``runtime_state``."""
        peak = self._bankroll_tracker.peak_equity_usdc
        if peak is None:
            return
        if self._last_persisted_hwm is None or abs(peak - self._last_persisted_hwm) > 1e-6:
            self._last_persisted_hwm = peak
            if self._store is not None and hasattr(self._store, "save_runtime_state"):
                self._store.save_runtime_state(self._hwm_state_key, f"{peak:.6f}")

    def _evaluate_bankroll(
        self,
        *,
        equity_usdc: float,
        free_usdc: float,
        is_flat: bool,
        cumulative_pnl: float,
        allow_withdrawal_rebase: bool,
        allow_hwm_update: bool = True,
    ) -> tuple[SizingDecision, bool]:
        decision, rebased = self._bankroll_tracker.evaluate(
            equity_usdc=equity_usdc,
            free_usdc=free_usdc,
            params=self.params,
            sigma_1m_bps=self._vol_estimator.sigma_1m_bps,
            is_flat=is_flat,
            cumulative_pnl=cumulative_pnl,
            allow_withdrawal_rebase=allow_withdrawal_rebase,
            allow_hwm_update=allow_hwm_update,
        )
        self._persist_hwm_if_changed()
        return decision, rebased

    def _update_shared_spot_trackers(self, mid: float, ts_ns: int) -> None:
        """Continuously warm strategy-level 60s TWAP and 15s/15m vol estimators."""
        self._last_spot_mid = mid
        ts_ms = ts_ns // 1_000_000
        if self.params.twap_window_sec > 0.0:
            self._spot_twap.update(mid, ts_ms)
        self._vol_estimator.update(mid, ts_ms)
        if self._ma_engine is not None:
            self._ma_engine.on_spot_tick(mid, ts_ns)

    def _now_ns(self, fallback_ts_ns: int = 0) -> int:
        """Return a single strictly monotonic timestamp across all venues.

        Uses ``self.clock.timestamp_ns()`` inside ``LiveNode`` and ``BacktestEngine``
        so cross-venue exchange clock skew (Binance vs Polymarket ``ts_event``) can
        never cause time to jump backwards. Falls back to ``fallback_ts_ns`` in
        unregistered unit tests or before the kernel clock advances past 0.
        """
        clock_ts = 0
        if self.is_running or self.is_ready:
            try:
                clock_ts = self.clock.timestamp_ns()
            except RuntimeError:
                clock_ts = 0
        candidate = clock_ts if clock_ts > 0 else fallback_ts_ns
        if candidate > self._monotonic_ts_ns:
            self._monotonic_ts_ns = candidate
        return self._monotonic_ts_ns

    def _safe_unsubscribe_quotes(self, instrument_id: InstrumentId) -> None:
        """Unsubscribe quote stream for expired instruments; ignore unregistered errors."""
        try:
            self.unsubscribe_quotes(instrument_id)
        except RuntimeError:
            pass

    def _safe_subscribe_instrument_close(self, instrument_id: InstrumentId) -> None:
        """Subscribe to native Polymarket resolution events; ignore unregistered errors."""
        try:
            self.subscribe_instrument_close(instrument_id)
        except RuntimeError:
            pass

    def _safe_unsubscribe_instrument_close(self, instrument_id: InstrumentId) -> None:
        """Unsubscribe instrument close stream; ignore unregistered errors."""
        try:
            self.unsubscribe_instrument_close(instrument_id)
        except RuntimeError:
            pass

    def _safe_cancel_all_orders(self, instrument_id: InstrumentId) -> None:
        """Cancel all resting orders on an instrument; ignore unregistered errors."""
        if self._trial:
            # The pilot submits IOC only. Never issue account-wide cancels on a shared wallet.
            return
        try:
            self.cancel_all_orders(instrument_id)
        except RuntimeError:
            pass

    def _prune_order_map_for_window(self, condition_id: str) -> None:
        self._order_history = {
            k: v for k, v in self._order_history.items() if v[0] != condition_id
        }
        stale_cids = [
            cid for cid, meta in self._order_to_window.items() if meta[0] == condition_id
        ]
        for cid in stale_cids:
            self._order_to_window.pop(cid, None)
            self._pending_cancel_cids.discard(cid)
            self._cancel_reasons.pop(cid, None)
            self._unaccepted_cids.discard(cid)
            self._deferred_emergency_cancels.pop(cid, None)
            self._deferred_requote_cids.discard(cid)
            self._order_submit_ts_ns.pop(cid, None)
            self._order_cancel_ts_ns.pop(cid, None)

    def _prune_pending_instruments(self, now_ns: int) -> None:
        if now_ns <= 0 or not self._pending_instruments:
            return
        stale_conds = [
            cid
            for cid, pair in self._pending_instruments.items()
            if all(inst.expiration_ns <= now_ns for inst in pair.values())
        ]
        for cid in stale_conds:
            self._pending_instruments.pop(cid, None)

    def _summarize_window(self, sm: WindowStateMachine) -> dict[str, Any]:
        snap = sm.pricing_snapshot()
        summary: dict[str, Any] = {
            "phase": sm.phase.value,
            "up_shares": sm.up_shares,
            "dn_shares": sm.dn_shares,
            "net_shares": sm.net_shares,
            "matched_shares": sm.matched_shares,
            "merged_shares": sm.merged_shares,
            "dominant_side": sm.dominant_side,
            "dominant_vwap": sm.dominant_vwap,
            "flips": sm.flips,
            "tp_cycles": sm.tp_cycles,
            "open_crosses": sm.shock_monitor.open_crosses,
            "maker_fills": sm.maker_fills,
            "taker_fills": sm.taker_fills,
            "merge_requests": sm.merge_requests,
            "total_fees": sm.total_fees,
            "spot_twap_open": snap["spot_twap_open"],
            "sigma_1m_bps": snap["sigma_1m_bps"],
            "p_twap_bs_up": snap["p_twap_bs_up"],
            "best_bid_peg": snap["best_bid_peg"],
            "delta_cents_per_bp": snap["delta_cents_per_bp"],
            "blocked_by_reason": dict(sm.blocked_by_reason),
        }
        if self.params.dynamic_sizing_enabled:
            summary["effective_clip_shares"] = snap["effective_clip_shares"]
            summary["effective_max_net_shares"] = snap["effective_max_net_shares"]
            summary["sizing_frozen"] = snap["sizing_frozen"]
            summary["sizing_reason"] = snap["sizing_reason"]
        return summary

    def _account_balance_pair(self) -> tuple[float, float] | None:
        """Return (free, total) collateral for Polymarket (pUSD -> USDC -> first balance)."""
        if not (self.is_running or self.is_ready):
            return None
        try:
            acct = self.cache.account_for_venue(POLYMARKET_VENUE)
        except RuntimeError:
            return None
        if acct is None:
            return None
        balances = acct.balances()
        if not balances:
            return None
        items = list(balances.values()) if isinstance(balances, dict) else list(balances)
        for code in ("pUSD", "USDC"):
            for bal in items:
                if bal.currency.code == code:
                    return (bal.free.as_double(), bal.total.as_double())
        return (items[0].free.as_double(), items[0].total.as_double())

    def _free_collateral(self) -> float | None:
        """Return free Polymarket collateral (pUSD or USDC) from NautilusTrader cache."""
        pair = self._account_balance_pair()
        if pair is None:
            return None
        acct_free = pair[0]

        # Expire stale out-of-band credit failsafe (120s TTL; live query_account normally
        # reconciles AccountState within seconds after merge/redeem confirmation).
        if (
            self._recycled_cash_credit > 0.0
            and self._recycled_cash_updated_at > 0.0
            and (time.monotonic() - self._recycled_cash_updated_at) > 120.0
        ):
            self._recycled_cash_credit = 0.0
            self._recycled_cash_updated_at = 0.0

        # Reset unsettled fill spend tracker once Nautilus AccountState reflects a balance change
        if (
            self._last_reported_acct_free is not None
            and abs(acct_free - self._last_reported_acct_free) > 0.01
        ):
            self._unsettled_fill_spend = 0.0

        # Reconcile out-of-band Relayer merge/redeem cash inflows with cached balance
        if (
            self._last_reported_acct_free is not None
            and acct_free > self._last_reported_acct_free + 0.01
            and self._recycled_cash_credit > 0.0
        ):
            inflow = acct_free - self._last_reported_acct_free
            self._recycled_cash_credit = max(0.0, self._recycled_cash_credit - inflow)
        self._last_reported_acct_free = acct_free
        return acct_free + self._recycled_cash_credit

    def _pending_redeem_total(self) -> float:
        """Total pending on-chain redemption USDC bridging expiry -> confirm_redeem."""
        if not self._pending_redeem_usdc:
            return 0.0
        now = time.monotonic()
        ttl = max(180.0, self.params.redeem_poll_sec * 3.0)
        stale = [cid for cid, (_, ts) in self._pending_redeem_usdc.items() if (now - ts) > ttl]
        for cid in stale:
            self._pending_redeem_usdc.pop(cid, None)
            self._redeem_enqueue_acct_free.pop(cid, None)
        return sum(val for val, _ in self._pending_redeem_usdc.values())

    def _is_flat_across_windows(self) -> bool:
        """Return True iff every active window has zero net/gross shares and no resting order."""
        return all(
            ctx.sm.up_shares <= self.params.dust_shares
            and ctx.sm.dn_shares <= self.params.dust_shares
            and ctx.sm.active_order is None
            for ctx in self._windows.values()
        )

    def _sizing_cumulative_pnl(self) -> float:
        """Cumulative realized PnL used for external withdrawal detection (overridable)."""
        return self._live_cumulative_pnl

    def _allow_withdrawal_rebase(self) -> bool:
        """Allow HWM withdrawal rebasing only when live balances are settled and unencumbered."""
        if self._pending_redeem_total() > 0.0:
            return False
        if self._backtest_fixed_equity is not None:
            return False
        if self._recycled_cash_credit > 0.01:
            return False
        if (
            self._last_capital_confirm_mono > 0.0
            and (time.monotonic() - self._last_capital_confirm_mono) < 180.0
        ):
            return False
        return True

    def _allow_hwm_update(self) -> bool:
        """Allow HWM updates only when equity has no provisional bridge credits."""
        return self._recycled_cash_credit <= 0.01 and self._pending_redeem_total() <= 0.01

    def _live_account_id(self) -> Any | None:
        """Return cached Polymarket AccountId, or None if unavailable."""
        try:
            acct = self.cache.account_for_venue(POLYMARKET_VENUE)
        except RuntimeError:
            return None
        return acct.id if acct is not None else None

    def _request_live_account_refresh(
        self,
        *,
        force: bool = False,
        min_interval_sec: float = 5.0,
    ) -> bool:
        """Trigger a CLOB REST account query in rolling live mode to sync pUSD balance.

        Out-of-band Relayer merges/redemptions and Polymarket v2 auto-settlements do
        not emit a CLOB fill, leaving NautilusTrader's cached ``AccountState`` stale
        until the next fill unless ``query_account`` is invoked explicitly.
        """
        if (
            type(self) is not BuyOnlyFavoriteMMStrategy
            or self.config.up_instrument_id is not None
            or self._backtest_fixed_equity is not None
            or not self.is_running
        ):
            return False
        now_mono = time.monotonic()
        if (
            not force
            and self._last_account_query_mono > 0.0
            and (now_mono - self._last_account_query_mono) < min_interval_sec
        ):
            return False
        try:
            account_id = self._live_account_id()
            if account_id is None:
                return False
            self.query_account(account_id)
            self._last_account_query_mono = now_mono
            return True
        except Exception as exc:
            self.log.debug(f"Live account refresh skipped: {exc}")
            return False

    def _sizing_balances(self) -> tuple[float, float] | None:
        """Return continuous (equity_usdc, free_usdc) for dynamic sizing (overridable)."""
        if self._backtest_fixed_equity is not None:
            eq = max(0.0, self._backtest_fixed_equity)
            return (eq, eq)
        free_cash = self._free_collateral()
        if free_cash is None:
            return None
        pair = self._account_balance_pair()
        locked = max(0.0, pair[1] - pair[0]) if pair is not None else 0.0
        open_inv = sum(ctx.sm.open_inventory_value_usdc() for ctx in self._windows.values())
        pending_redeem = self._pending_redeem_total()
        equity = free_cash + locked + open_inv + pending_redeem
        return (equity, free_cash)

    def _refresh_window_sizing(
        self,
        ctx: _WindowContext,
        ts_ns: int,
    ) -> SizingDecision | None:
        """Refresh per-window dynamic sizing while flat; no-op when disabled or frozen."""
        if not self.params.dynamic_sizing_enabled:
            return None
        if ctx.sm.sizing_frozen:
            return ctx.sm.sizing_decision
        t_rel = (ts_ns - ctx.sm.window_start_ns) / 1e9
        if t_rel < self.params.min_open_sec - 1e-9 or ts_ns >= ctx.sm.window_end_ns:
            return None
        bal = self._sizing_balances()
        if bal is None:
            return None
        equity_usdc, free_usdc = bal
        is_flat = self._is_flat_across_windows()
        decision, rebased = self._evaluate_bankroll(
            equity_usdc=equity_usdc,
            free_usdc=free_usdc,
            is_flat=is_flat,
            cumulative_pnl=self._sizing_cumulative_pnl(),
            allow_withdrawal_rebase=self._allow_withdrawal_rebase(),
            allow_hwm_update=self._allow_hwm_update(),
        )
        if rebased and self._bankroll_tracker.peak_equity_usdc is not None:
            self.log.warning(
                "[LIVE] External withdrawal detected; rebased HWM to "
                f"${self._bankroll_tracker.peak_equity_usdc:.2f}"
            )
        ctx.sm.set_unfrozen_sizing(decision)
        return decision

    def _tg_send(self, text: str) -> None:
        if self._notifier is not None and getattr(self._notifier, "enabled", True):
            self._notifier.send(text)

    def _tg_send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> None:
        if self._notifier is not None and getattr(self._notifier, "enabled", True):
            self._notifier.send_throttled(key, text, min_interval_sec=min_interval_sec)

    def _on_window_expiring(self, ctx: _WindowContext, now_ns: int) -> None:
        """Lifecycle hook called right before an expired window is unsubscribed and pruned."""
        _ = now_ns
        sm = ctx.sm
        cid = ctx.condition_id
        total_cost = self._live_window_cost.pop(cid, 0.0)
        first_side = self._live_window_side.pop(cid, None)

        winner: Outcome | None = ctx.resolved_winner
        resolution_source = "instrument_close" if winner is not None else "twap_close"
        spot_close: float | None = None
        if self.params.twap_window_sec > 0.0:
            spot_close = self._spot_twap.twap(
                end_ms=sm.window_end_ns // 1_000_000,
                window_sec=self.params.twap_window_sec,
            )
        if spot_close is None:
            spot_close = self._last_spot_mid
        if winner is None:
            if sm.spot_open is not None and spot_close is not None:
                winner = "Up" if spot_close >= sm.spot_open else "Down"
            elif ctx.book_up is not None and ctx.book_dn is not None:
                winner = "Up" if ctx.book_up.bid >= ctx.book_dn.bid else "Down"
                resolution_source = "book_bid"

        if type(self) is BuyOnlyFavoriteMMStrategy and cid not in self._live_settled_cids:
            self._live_settled_cids.add(cid)
            unmerged_payout = (
                sm.up_shares if winner == "Up" else (sm.dn_shares if winner == "Down" else 0.0)
            )
            payout = sm.merged_shares + unmerged_payout
            net_pnl = payout - total_cost
            if total_cost > 0.0 or sm.maker_fills + sm.taker_fills > 0:
                if net_pnl > 1e-6:
                    self._live_wins += 1
                elif net_pnl < -1e-6:
                    self._live_losses += 1
                self._live_cumulative_pnl += net_pnl
                side_label = first_side or winner or ""
                self._tg_send(
                    format_window_alert(
                        mode="LIVE",
                        time_bj=_bj_time_str(),
                        symbol=self.params.symbol,
                        interval_mins=self.params.interval_mins,
                        side_label=side_label,
                        amount_usdc=total_cost,
                        net_pnl=net_pnl,
                        cumulative_pnl=self._live_cumulative_pnl,
                        wins=self._live_wins,
                        losses=self._live_losses,
                    )
                )
            if self._store is not None:
                self._store.record_window_result(
                    mode="LIVE",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    condition_id=cid,
                    winner=winner or "Unknown",
                    resolution_source=resolution_source,
                    side_traded=first_side or "",
                    spot_open=sm.spot_open,
                    spot_close=spot_close,
                    up_shares=sm.up_shares,
                    dn_shares=sm.dn_shares,
                    merged_shares=sm.merged_shares,
                    total_cost=total_cost,
                    total_fees=sm.total_fees,
                    payout=payout,
                    net_pnl=net_pnl,
                    cumulative_pnl=self._live_cumulative_pnl,
                    maker_fills=sm.maker_fills,
                    taker_fills=sm.taker_fills,
                    flips=sm.flips,
                )

        if self.config.redeem_callback is None:
            return
        pending_m = min(sm.pending_merge_shares, sm.up_shares, sm.dn_shares)
        rem_up = max(0.0, sm.up_shares - pending_m)
        rem_dn = max(0.0, sm.dn_shares - pending_m)
        if rem_up + rem_dn < self.params.dust_shares:
            return
        est_usdc = (
            rem_up
            if winner == "Up"
            else (rem_dn if winner == "Down" else max(rem_up, rem_dn))
        )
        if est_usdc >= self.params.min_redeem_usdc:
            self._pending_redeem_usdc[cid] = (est_usdc, time.monotonic())
            pair = self._account_balance_pair()
            if pair is not None:
                self._redeem_enqueue_acct_free[cid] = pair[0]
            self.config.redeem_callback(cid, est_usdc)

    def _prune_expired_windows(self, now_ns: int, *, grace_ns: int = 5_000_000_000) -> None:
        """Unsubscribe and release expired windows to keep 24/7 memory flat."""
        self._prune_pending_instruments(now_ns)
        if now_ns <= 0 or not self._windows:
            return
        expired = [
            ctx
            for ctx in self._windows.values()
            if now_ns >= ctx.sm.window_end_ns + grace_ns
        ]
        had_unmerged_expiry = any(
            ctx.sm.up_shares > self.params.dust_shares
            or ctx.sm.dn_shares > self.params.dust_shares
            for ctx in expired
        )
        for ctx in expired:
            cid = ctx.condition_id
            sm = ctx.sm
            sm.phase = WindowPhase.EXPIRED
            self._report_entry(ctx, complete=True)
            self._on_window_expiring(ctx, now_ns)
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)
            self._archived_maker_fills += sm.maker_fills
            self._archived_taker_fills += sm.taker_fills
            self._archived_merges_requested += sm.merge_requests
            self._archived_merged_shares += sm.merged_shares
            self._archived_total_fees += sm.total_fees
            for reason, count in sm.cancels_by_reason.items():
                self._archived_cancels_by_reason[reason] = (
                    self._archived_cancels_by_reason.get(reason, 0) + count
                )
            for reason, count in sm.blocked_by_reason.items():
                self._archived_blocked_by_reason[reason] = (
                    self._archived_blocked_by_reason.get(reason, 0) + count
                )
            self._archived_windows.append((cid, self._summarize_window(sm)))

            self._safe_unsubscribe_quotes(ctx.up_instrument_id)
            self._safe_unsubscribe_quotes(ctx.down_instrument_id)
            self._safe_unsubscribe_instrument_close(ctx.up_instrument_id)
            self._safe_unsubscribe_instrument_close(ctx.down_instrument_id)
            self._windows.pop(cid, None)
            self._inst_to_window.pop(ctx.up_instrument_id, None)
            self._inst_to_window.pop(ctx.down_instrument_id, None)
            self._pending_instruments.pop(cid, None)
            self._prune_order_map_for_window(cid)
        if expired and (had_unmerged_expiry or self._pending_redeem_total() > 0.01):
            self._request_live_account_refresh(min_interval_sec=5.0)
        if expired and self.params.dynamic_sizing_enabled and self._is_flat_across_windows():
            bal = self._sizing_balances()
            if bal is not None:
                self._evaluate_bankroll(
                    equity_usdc=bal[0],
                    free_usdc=bal[1],
                    is_flat=True,
                    cumulative_pnl=self._sizing_cumulative_pnl(),
                    allow_withdrawal_rebase=self._allow_withdrawal_rebase(),
                    allow_hwm_update=self._allow_hwm_update(),
                )

    # ------------------------------------------------------------------
    # Lifecycle Hooks
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        """Subscribe to spot feed, native housekeeping timer, and Polymarket windows."""
        self._stopping = False
        if self.params.entry_guard:
            if self._runtime_mode() != "PAPER" and not self._trial:
                raise RuntimeError("Guarded entries are for paper testing only")
            if self._trial and self.params.entry_guard.route != "ioc_stop":
                raise RuntimeError("The bounded pilot requires AB5")
            self.clock.set_timer(name="entry_watch", interval=timedelta(milliseconds=100))
        self.subscribe_quotes(self.config.spot_instrument_id)
        self.clock.set_timer(
            name="window_housekeeping",
            interval=timedelta(seconds=5),
        )
        if type(self) is BuyOnlyFavoriteMMStrategy:
            self.clock.set_timer(
                name="live_heartbeat",
                interval=timedelta(seconds=60),
            )

        if self.config.up_instrument_id is not None and self.config.down_instrument_id is not None:
            up_id = self.config.up_instrument_id
            dn_id = self.config.down_instrument_id
            up_inst = self.cache.instrument(up_id)

            cond_id = self.config.condition_id
            if cond_id is None:
                cond_id = (
                    self._extract_condition_id(up_inst)
                    if isinstance(up_inst, BinaryOption)
                    else f"{up_id.symbol.value}:{dn_id.symbol.value}"
                )

            start_ns, end_ns = self._resolve_window_bounds(up_inst)
            self._register_window(
                condition_id=cond_id,
                up_instrument_id=up_id,
                down_instrument_id=dn_id,
                window_start_ns=start_ns,
                window_end_ns=end_ns,
            )
        else:
            self.subscribe_instruments(POLYMARKET_VENUE)
            for inst in self.cache.instruments(venue=POLYMARKET_VENUE):
                self.on_instrument(inst)

    def on_stop(self) -> None:
        """Cancel all open Polymarket orders cleanly across every active window."""
        self._stopping = True
        for ctx in self._windows.values():
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)
            self._report_entry(ctx, complete=False)
        if type(self) is BuyOnlyFavoriteMMStrategy:
            if self._notifier is not None:
                self._notifier.stop(wait_sec=2.0)
            if self._store is not None:
                self._store.close(wait_sec=5.0)

    def on_time_event(self, event: TimeEvent) -> None:
        """Handle native NautilusTrader periodic housekeeping timers."""
        if event.name == "entry_watch":
            if not self._stopping:
                now = self._now_ns(event.ts_event)
                if self._trial:
                    self._trial.poll(now)
                for ctx in self._windows.values():
                    fresh = self._fresh(ctx, now)
                    if ctx.sm.entry_trace:
                        ctx.sm.entry_trace.check_feed(
                            now, self._spot_ts_ns, ctx.up_ts_ns, ctx.down_ts_ns
                        )
                    if not fresh:
                        ctx.sm.reset_build_confirmation()
                        ctx.sm.reset_ioc_stop_confirmation()
                self._check_entry(now)
        elif event.name == "window_housekeeping":
            self._prune_expired_windows(self._now_ns(event.ts_event))
        elif event.name == "live_heartbeat":
            is_flat = self._is_flat_across_windows()
            if (
                self._recycled_cash_credit > 0.01
                or self._pending_redeem_total() > 0.01
                or is_flat
            ):
                self._request_live_account_refresh(min_interval_sec=30.0)
            m = self.get_metrics()
            free = self._free_collateral()
            free_str = f"{free:.2f}" if free is not None else "n/a"
            top_block = ""
            if m["blocked_by_reason"]:
                reason, cnt = max(m["blocked_by_reason"].items(), key=lambda kv: kv[1])
                top_block = f" top_block={reason}:{cnt}"
            ma_str = (
                f" {self._ma_engine.snapshot(self._last_spot_mid).format_heartbeat()}"
                if self._ma_engine is not None
                else ""
            )
            sz_str = ""
            if self.params.dynamic_sizing_enabled:
                dec = self._bankroll_tracker.last_decision
                if dec is None or is_flat:
                    bal = self._sizing_balances()
                    if bal is not None:
                        dec, _ = self._evaluate_bankroll(
                            equity_usdc=bal[0],
                            free_usdc=bal[1],
                            is_flat=is_flat,
                            cumulative_pnl=self._sizing_cumulative_pnl(),
                            allow_withdrawal_rebase=self._allow_withdrawal_rebase(),
                            allow_hwm_update=self._allow_hwm_update(),
                        )
                if dec is not None:
                    sz_str = f" {dec.format_heartbeat()}"
            rtt_str = ""
            if m["rtt_p50_ms"] is not None or m["rtt_paused"]:
                p50_s = f"{m['rtt_p50_ms']:.0f}ms" if m["rtt_p50_ms"] is not None else "n/a"
                pause_s = " PAUSED" if m["rtt_paused"] else ""
                rtt_str = f" rtt_p50={p50_s}(trips={m['rtt_pause_trips']}{pause_s})"
            self.log.info(
                f"[LIVE {self.params.symbol.upper()} {self.params.interval_mins}m] "
                f"spot={round(self._last_spot_mid, 2) if self._last_spot_mid else None} "
                f"vol={m['sigma_1m_bps']}bp free_pusd={free_str} "
                f"active_win={len(self._windows)} orders={m['orders_submitted']} "
                f"fills={m['maker_fills']}M/{m['taker_fills']}T "
                f"merges={m['merged_shares']:.1f}sh fees=${m['total_fees']:.4f}"
                f"{rtt_str}{top_block}{ma_str}{sz_str}"
            )

    def on_instrument_close(self, close: InstrumentClose) -> None:
        """Consume native Polymarket resolution events (``resolve_poll_enabled=True``)."""
        mapping = self._inst_to_window.get(close.instrument_id)
        if mapping is None:
            return
        cond_id, outcome = mapping
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return
        close_px = close.close_price.as_double()
        if close_px >= 0.5:
            ctx.resolved_winner = outcome
        else:
            ctx.resolved_winner = "Down" if outcome == "Up" else "Up"
        if close.close_type in (
            InstrumentCloseType.CONTRACT_EXPIRED,
            InstrumentCloseType.SETTLEMENT,
        ):
            ctx.sm.phase = WindowPhase.EXPIRED
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)

    # ------------------------------------------------------------------
    # Instrument Discovery & Window Registration
    # ------------------------------------------------------------------

    def on_instrument(self, instrument: Any) -> None:
        """Discover and pair rolling Polymarket Up/Down BinaryOption instruments."""
        if not isinstance(instrument, BinaryOption):
            return
        if instrument.id.venue != POLYMARKET_VENUE:
            return
        if not self._matches_symbol(instrument):
            return

        outcome = self._normalize_outcome(instrument.outcome)
        if outcome is None:
            return

        cond_id = self._extract_condition_id(instrument)
        if cond_id in self._windows:
            return

        pair = self._pending_instruments.setdefault(cond_id, {})
        pair[outcome] = instrument

        if "Up" in pair and "Down" in pair:
            up_inst = pair["Up"]
            dn_inst = pair["Down"]
            del self._pending_instruments[cond_id]

            duration_ns = int(self.params.interval_mins * 60 * 1_000_000_000)
            end_ns = up_inst.expiration_ns
            start_ns = max(up_inst.activation_ns, end_ns - duration_ns)

            # Ignore expired or far-future (+24h) markets pushed by subscribe_new_markets
            now_ns = self._now_ns()
            self._prune_pending_instruments(now_ns)
            if now_ns > 0:
                max_horizon_ns = max(3600 * 1_000_000_000, 6 * duration_ns)
                if end_ns <= now_ns or start_ns > now_ns + max_horizon_ns:
                    return

            self._register_window(
                condition_id=cond_id,
                up_instrument_id=up_inst.id,
                down_instrument_id=dn_inst.id,
                window_start_ns=start_ns,
                window_end_ns=end_ns,
            )

    def _register_window(
        self,
        condition_id: str,
        up_instrument_id: InstrumentId,
        down_instrument_id: InstrumentId,
        window_start_ns: int,
        window_end_ns: int,
    ) -> _WindowContext:
        if condition_id in self._windows:
            return self._windows[condition_id]

        sm = WindowStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=self.params,
            vol_estimator=self._vol_estimator,
            twap_tracker=self._spot_twap,
            ma_engine=self._ma_engine,
        )
        now_ns = self._now_ns()
        if sm.entry_trace:
            sm.entry_trace.registered_ns = now_ns
        if now_ns >= window_start_ns and self._last_spot_mid is not None:
            anchor: float | None = None
            if self.params.twap_window_sec > 0.0:
                anchor = self._spot_twap.twap(
                    end_ms=window_start_ns // 1_000_000,
                    window_sec=self.params.twap_window_sec,
                )
                if anchor is None:
                    anchor = self._spot_twap.twap(window_sec=self.params.twap_window_sec)
            sm.set_spot_open(anchor if anchor is not None else self._last_spot_mid)
        ctx = _WindowContext(
            condition_id=condition_id,
            up_instrument_id=up_instrument_id,
            down_instrument_id=down_instrument_id,
            sm=sm,
        )
        self._windows[condition_id] = ctx
        self._inst_to_window[up_instrument_id] = (condition_id, "Up")
        self._inst_to_window[down_instrument_id] = (condition_id, "Down")

        self.subscribe_quotes(up_instrument_id)
        self.subscribe_quotes(down_instrument_id)
        self._safe_subscribe_instrument_close(up_instrument_id)
        self._safe_subscribe_instrument_close(down_instrument_id)
        return ctx

    def _resolve_window_bounds(self, inst: Any) -> tuple[int, int]:
        duration_ns = int(self.params.interval_mins * 60 * 1_000_000_000)
        start_ns = self.config.window_start_ns
        end_ns = self.config.window_end_ns

        if isinstance(inst, BinaryOption):
            if end_ns is None:
                end_ns = inst.expiration_ns
            if start_ns is None:
                start_ns = max(inst.activation_ns, end_ns - duration_ns)

        if start_ns is None or end_ns is None:
            now_ns = self._now_ns()
            if start_ns is None:
                start_ns = now_ns
            if end_ns is None:
                end_ns = start_ns + duration_ns

        return (start_ns, end_ns)

    @staticmethod
    def _normalize_outcome(outcome: str | None) -> Outcome | None:
        if not outcome:
            return None
        low = outcome.strip().lower()
        if low == "up":
            return "Up"
        if low == "down":
            return "Down"
        return None

    @staticmethod
    def _extract_condition_id(instrument: BinaryOption) -> str:
        info = instrument.info
        if isinstance(info, dict):
            for key in ("condition_id", "conditionId"):
                val = info.get(key)
                if isinstance(val, str) and val:
                    return val
        sym_val = instrument.id.symbol.value
        if "-" in sym_val:
            return sym_val.split("-", 1)[0]
        return f"{instrument.activation_ns}_{instrument.expiration_ns}"

    def _matches_symbol(self, instrument: BinaryOption) -> bool:
        target = self.params.symbol.strip().upper().removesuffix("USDT")
        aliases = _SYMBOL_ALIASES.get(target, (target.lower(),))

        # 1. If Polymarket slug metadata is present, match asset prefix + timeframe strictly
        slug = ""
        if isinstance(instrument.info, dict):
            slug = str(
                instrument.info.get("market_slug")
                or instrument.info.get("slug")
                or instrument.info.get("event_slug")
                or ""
            ).lower()
        if slug and "updown-" in slug:
            if not any(slug.startswith(f"{a}-updown-") for a in aliases):
                return False
            tf_tag = (
                f"-{self.params.interval_mins // 60}h-"
                if self.params.interval_mins >= 60 and self.params.interval_mins % 60 == 0
                else f"-{self.params.interval_mins}m-"
            )
            return tf_tag in slug

        text_parts: list[str] = []
        if instrument.description:
            text_parts.append(instrument.description.lower())
        if isinstance(instrument.info, dict):
            for key in ("question", "market_slug", "slug", "event_slug", "title"):
                val = instrument.info.get(key)
                if isinstance(val, str) and val:
                    text_parts.append(val.lower())

        # If no descriptive metadata is present (e.g., synthetic test instruments), accept
        if not text_parts:
            return True

        # 2. Fallback to word-boundary regex on description/question/title
        #    (prevents "eth" matching "whether"/"method"/"together"/"tether"!)
        haystack = " ".join(text_parts)
        pattern = re.compile(
            r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in aliases) + r")(?![a-z0-9])"
        )
        return bool(pattern.search(haystack))

    # ------------------------------------------------------------------
    # Market Data Callbacks
    # ------------------------------------------------------------------

    def on_quote(self, quote: QuoteTick) -> None:
        """Route spot ticks (fast Cancel-on-Move path) and Polymarket book quotes."""
        if self._stopping:
            return

        ts_ns = self._now_ns(quote.ts_event)

        if quote.instrument_id == self.config.spot_instrument_id:
            mid = 0.5 * (quote.bid_price.as_double() + quote.ask_price.as_double())
            if mid <= 0.0:
                return
            self._spot_ts_ns = min(quote.ts_event, ts_ns)
            self._update_shared_spot_trackers(mid, ts_ns)
            for ctx in self._windows.values():
                if ctx.sm.phase == WindowPhase.EXPIRED:
                    continue
                if (
                    self.params.dynamic_sizing_enabled
                    and not ctx.sm.sizing_frozen
                    and ctx.book_up is not None
                    and ctx.book_dn is not None
                ):
                    self._refresh_window_sizing(ctx, ts_ns)
                if self.params.entry_guard and not self._fresh(ctx, ts_ns):
                    ctx.sm.reset_build_confirmation()
                    ctx.sm.reset_ioc_stop_confirmation()
                    if self.params.entry_guard.route != "maker" or (
                        ctx.sm.active_order is None and ctx.sm.abs_net == 0
                    ):
                        ctx.sm.on_spot_tick(mid, ts_ns)
                        continue
                actions = ctx.sm.on_spot_tick(mid, ts_ns, ctx.book_up, ctx.book_dn)
                if actions:
                    self._execute_actions(ctx, actions, ts_ns)
            return

        mapping = self._inst_to_window.get(quote.instrument_id)
        if mapping is None:
            return

        cond_id, outcome = mapping
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return
        top = BookTop(
            bid=quote.bid_price.as_double(),
            ask=quote.ask_price.as_double(),
            bid_size=quote.bid_size.as_double(),
            ask_size=quote.ask_size.as_double(),
        )
        if outcome == "Up":
            ctx.up_ts_ns = min(quote.ts_event, ts_ns)
            ctx.book_up = top
        else:
            ctx.down_ts_ns = min(quote.ts_event, ts_ns)
            ctx.book_dn = top

        if ctx.book_up is not None and ctx.book_dn is not None:
            if self.params.dynamic_sizing_enabled and not ctx.sm.sizing_frozen:
                self._refresh_window_sizing(ctx, ts_ns)
            if self.params.entry_guard and not self._fresh(ctx, ts_ns):
                ctx.sm.reset_build_confirmation()
                ctx.sm.reset_ioc_stop_confirmation()
                if self.params.entry_guard.route != "maker" or (
                    ctx.sm.active_order is None and ctx.sm.abs_net == 0
                ):
                    return
            actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)

    # ------------------------------------------------------------------
    # Order Execution
    # ------------------------------------------------------------------

    def _handle_merge_request(
        self,
        condition_id: str,
        matched_shares: float,
        ts_ns: int,
    ) -> None:
        """Dispatch a merge request (overridable for simulated merges in paper mode)."""
        _ = ts_ns
        pair = self._account_balance_pair()
        if pair is not None:
            if (
                self._last_reported_acct_free is not None
                and abs(pair[0] - self._last_reported_acct_free) > 0.01
            ):
                self._unsettled_fill_spend = 0.0
            adjusted_free = max(0.0, pair[0] - self._unsettled_fill_spend)
            if condition_id not in self._merge_enqueue_acct_free:
                self._merge_enqueue_acct_free[condition_id] = adjusted_free
            else:
                self._merge_enqueue_acct_free[condition_id] = min(
                    self._merge_enqueue_acct_free[condition_id],
                    adjusted_free,
                )
        if self.config.merge_callback is not None:
            self.config.merge_callback(condition_id, matched_shares)

    _NON_ADVERSE_CANCEL_REASONS: frozenset[str] = frozenset({"requote", "stale_order"})

    def _is_adverse_inflight_fill(self, client_order_id: str) -> bool:
        """Return True for adverse/risk cancel fills, excluding benign requotes."""
        if client_order_id not in self._pending_cancel_cids:
            return False
        reason = self._cancel_reasons.get(client_order_id)
        return reason not in self._NON_ADVERSE_CANCEL_REASONS

    def _report_entry(self, ctx: _WindowContext, *, complete: bool) -> None:
        trace = ctx.sm.entry_trace
        if trace and self._trial:
            self._trial.record("entry_diagnostics", **trace.summary(ctx.sm, complete))

    def _fresh(self, ctx: _WindowContext, now: int) -> bool:
        guard = self.params.entry_guard
        oldest = min(self._spot_ts_ns, ctx.up_ts_ns, ctx.down_ts_ns)
        return guard is None or (oldest > 0 and now - oldest <= guard.max_feed_age_ms * 1_000_000)

    def _watch_build(
        self, ctx: _WindowContext, cid: str, side: Outcome, price: float, now: int
    ) -> None:
        guard = self.params.entry_guard
        assert guard is not None
        if ctx.sm.entry_trace:
            ctx.sm.entry_trace.submitted_ns = now
        self._entry_watch = _EntryWatch(
            cid, ctx.condition_id, now, outcome=side, limit=price, fair_up=ctx.sm.last_p_twap_bs_up
        )
        self.log.info(
            f"BUILD route={guard.route} cid={cid} condition={ctx.condition_id} "
            f"side={side} limit={price} fair_up={ctx.sm.last_p_twap_bs_up}"
        )

    def _check_entry(self, now: int, *, terminal: bool = False) -> None:
        """Count queued cancels from intent. A timeout never releases open exposure."""
        guard, watch = self.params.entry_guard, self._entry_watch
        if not guard or not watch:
            return
        ctx = self._windows.get(watch.condition_id)
        reason = None
        # For IOC, acceptance is not terminal. Keep the reservation until fill/expiry.
        waiting = guard.route != "maker" or not watch.accepted_ns
        if waiting and now - watch.submitted_ns >= guard.accept_ms * 1_000_000:
            reason = "ioc_timeout" if guard.route != "maker" else "accept_timeout"
        if watch.cancel_intent_ns and now - watch.cancel_intent_ns >= guard.cancel_ms * 1_000_000:
            reason = "cancel_timeout"
        if reason and not watch.timed_out:
            watch.timed_out = True
            self._rtt_pause_trips += 1
            self._rtt_pause_until_ns = max(
                self._rtt_pause_until_ns, now + int(self.params.rtt_guard_pause_sec * 1e9)
            )
            self.log.warning(f"BUILD {reason} cid={watch.cid}, pausing new entries")
        if terminal or ctx is None or guard.route != "maker" or watch.cancel_intent_ns:
            return
        if not self._fresh(ctx, now):
            reason = reason or "feed_stale"
        reason = reason or ctx.sm.build_deadline_reason(now)
        active = ctx.sm.active_order
        if reason and active and active.client_order_id == watch.cid:
            self._execute_actions(ctx, ctx.sm._cancel_active(reason), now)

    def _finish_entry(self, cid: str, now: int, status: str) -> None:
        watch = self._entry_watch
        if watch and watch.cid == cid:
            self._check_entry(now, terminal=True)
            cancel_ms = (now - watch.cancel_intent_ns) / 1e6 if watch.cancel_intent_ns else None
            self.log.info(
                f"BUILD terminal cid={cid} status={status} "
                f"lag_ms={(now - watch.submitted_ns) / 1e6:.1f} "
                f"intent_to_terminal_ms={cancel_ms}"
            )
            self._entry_watch = None

    def _execute_actions(self, ctx: _WindowContext, actions: list[Action], ts_ns: int) -> None:
        for action in actions:
            trial = self._trial
            if trial:
                if not isinstance(action, PlaceTakerBuy) or not self._fresh(ctx, ts_ns):
                    ctx.sm._record_blocked("trial_invalid_or_stale")
                    continue
                if action.intent == OrderIntent.BUILD and (
                    ctx.sm.window_start_ns < trial.started_ns + 60_000_000_000
                    or self._live_cumulative_pnl < 0 or not self._is_flat_across_windows()
                ):
                    ctx.sm._record_blocked("trial_not_ready")
                    continue
                bounded = trial.limit(action, ctx.condition_id, ts_ns, self._free_collateral())
                if bounded is None:
                    ctx.sm._record_blocked("trial_breaker")
                    continue
                action = bounded
            if (
                self.params.entry_guard
                and isinstance(action, (PlaceMakerBid, PlaceTakerBuy))
                and action.intent == OrderIntent.BUILD
            ):
                if self._runtime_mode() != "PAPER" and not trial:
                    ctx.sm._record_blocked("paper_only")
                    continue
                if (
                    self._entry_watch
                    or ts_ns < self._rtt_pause_until_ns
                    or not self._fresh(ctx, ts_ns)
                ):
                    ctx.sm.reset_build_confirmation()
                    reason = "entry_unresolved" if self._entry_watch else (
                        "circuit_breaker_rtt" if ts_ns < self._rtt_pause_until_ns else "feed_stale"
                    )
                    ctx.sm._record_blocked(reason)
                    continue
            if isinstance(action, CancelOrder):
                cid = action.client_order_id
                is_benign_requote = action.reason in self._NON_ADVERSE_CANCEL_REASONS
                watch = self._entry_watch
                if watch and watch.cid == cid:
                    watch.cancel_intent_ns = watch.cancel_intent_ns or ts_ns
                    is_benign_requote = False  # A one-shot BUILD is never replaced.
                if cid in self._unaccepted_cids:
                    if is_benign_requote:
                        # Defer non-emergency repricing until venue OrderAccepted arrives.
                        self._deferred_requote_cids.add(cid)
                        ctx.sm.clear_pending_cancel(cid)
                    else:
                        # Queue emergency cancel to flush immediately on OrderAccepted so Nautilus
                        # never drops it as "Cannot cancel order that is not open" (zombie order)
                        # and never queues a venue_order_id=None cancel race.
                        self._deferred_emergency_cancels[cid] = action.reason
                        self._pending_cancel_cids.add(cid)
                        self._cancel_reasons[cid] = action.reason
                        self.log.info(
                            f"Queued pre-accept cancel cid={cid} reason={action.reason}"
                        )
                    continue
                self._pending_cancel_cids.add(cid)
                self._cancel_reasons[cid] = action.reason
                self._order_cancel_ts_ns.setdefault(cid, ts_ns)
                self.log.info(f"CancelOrder cid={cid} reason={action.reason}")
                self.cancel_order(ClientOrderId(cid))

            elif isinstance(action, PlaceMakerBid):
                if (
                    self.params.min_order_shares > 0.0
                    and action.size < self.params.min_order_shares - 1e-9
                ):
                    ctx.sm._record_blocked("below_min_order_size")
                    continue
                if action.intent == OrderIntent.BUILD:
                    if (
                        self.params.rtt_guard_max_median_ms > 0.0
                        and ts_ns < self._rtt_pause_until_ns
                    ):
                        ctx.sm._record_blocked("circuit_breaker_rtt")
                        continue
                    is_live = type(self) is BuyOnlyFavoriteMMStrategy
                    if (
                        is_live
                        and self.params.max_session_loss_usdc > 0.0
                        and self._live_cumulative_pnl <= -self.params.max_session_loss_usdc
                    ):
                        ctx.sm._record_blocked("circuit_breaker_loss")
                        free_cash = self._free_collateral()
                        bal_line = (
                            f"\n💵 可用余额：${free_cash:.2f}" if free_cash is not None else ""
                        )
                        self._tg_send_throttled(
                            f"circuit_breaker_loss:{self.params.symbol}:{self.params.interval_mins}",
                            (
                                "🛑 实盘风控熔断 · LIVE\n\n"
                                f"🕐 时间：{_bj_time_str()}\n"
                                f"🎯 标的：{self.params.symbol.upper()}"
                                f" {self.params.interval_mins}m\n"
                                "🚫 原因：累计亏损触及硬上限\n"
                                f"📊 累计盈亏：{self._live_cumulative_pnl:+.2f} USDC"
                                f" (上限 -{self.params.max_session_loss_usdc:.2f})"
                                f"{bal_line}\n"
                                "🛡️ 已暂停新开仓(BUILD)，保留止盈/止损与撤单"
                            ),
                            min_interval_sec=1800.0,
                        )
                        continue

                    if self.params.dynamic_sizing_enabled:
                        dec = ctx.sm.sizing_decision or self._bankroll_tracker.last_decision
                        if dec is not None and dec.pause_build and dec.reason == "dd_stop":
                            ctx.sm._record_blocked("circuit_breaker_dd_stop")
                            if is_live:
                                self._tg_send_throttled(
                                    (
                                        f"circuit_breaker_dd_stop:{self.params.symbol}:"
                                        f"{self.params.interval_mins}"
                                    ),
                                    (
                                        "🛑 实盘风控熔断 · LIVE\n\n"
                                        f"🕐 时间：{_bj_time_str()}\n"
                                        f"🎯 标的：{self.params.symbol.upper()}"
                                        f" {self.params.interval_mins}m\n"
                                        "🚫 原因：动态回撤触及熔断上限\n"
                                        f"📉 当前权益：${dec.equity_usdc:.2f} / "
                                        f"HWM ${dec.peak_equity_usdc:.2f} "
                                        f"(DD {dec.drawdown_pct * 100.0:.1f}% >= "
                                        f"{self.params.dynamic_max_drawdown_stop_pct * 100:.0f}%"
                                        ")\n"
                                        "🛡️ 已暂停新开仓(BUILD)，保留止盈/止损与撤单"
                                    ),
                                    min_interval_sec=1800.0,
                                )
                            continue

                        eff_floor = (
                            dec.eff_min_free_usdc
                            if dec is not None
                            else self.params.min_free_balance_usdc
                        )
                        bal = self._sizing_balances()
                        free_cash = bal[1] if bal is not None else self._free_collateral()
                        if (
                            dec is not None
                            and dec.pause_build
                            and dec.reason == "below_free_reserve"
                        ) or (
                            eff_floor > 0.0
                            and free_cash is not None
                            and free_cash < eff_floor - 1e-9
                        ):
                            ctx.sm._record_blocked("circuit_breaker_balance")
                            if is_live:
                                shown_free = (
                                    free_cash
                                    if free_cash is not None
                                    else (dec.free_usdc if dec is not None else 0.0)
                                )
                                self._tg_send_throttled(
                                    (
                                        f"circuit_breaker_balance:{self.params.symbol}:"
                                        f"{self.params.interval_mins}"
                                    ),
                                    (
                                        "🛑 实盘风控熔断 · LIVE\n\n"
                                        f"🕐 时间：{_bj_time_str()}\n"
                                        f"🎯 标的：{self.params.symbol.upper()}"
                                        f" {self.params.interval_mins}m\n"
                                        "🚫 原因：可用余额低于动态储备底线\n"
                                        f"💵 可用余额：${shown_free:.2f}"
                                        f" (底线 ${eff_floor:.2f})\n"
                                        "🛡️ 已暂停新开仓(BUILD)，保留止盈/止损与撤单"
                                    ),
                                    min_interval_sec=1800.0,
                                )
                            continue

                        if (
                            dec is not None
                            and dec.pause_build
                            and dec.reason == "insufficient_affordable_cash"
                        ):
                            ctx.sm._record_blocked("insufficient_affordable_cash")
                            continue

                        required = action.price * action.size + 0.05
                        if free_cash is not None and free_cash < required:
                            ctx.sm._record_blocked("insufficient_balance")
                            continue
                    else:
                        free_cash = self._free_collateral()
                        if (
                            is_live
                            and self.params.min_free_balance_usdc > 0.0
                            and free_cash is not None
                            and free_cash < self.params.min_free_balance_usdc
                        ):
                            ctx.sm._record_blocked("circuit_breaker_balance")
                            self._tg_send_throttled(
                                (
                                    f"circuit_breaker_balance:{self.params.symbol}:"
                                    f"{self.params.interval_mins}"
                                ),
                                (
                                    "🛑 实盘风控熔断 · LIVE\n\n"
                                    f"🕐 时间：{_bj_time_str()}\n"
                                    f"🎯 标的：{self.params.symbol.upper()}"
                                    f" {self.params.interval_mins}m\n"
                                    "🚫 原因：可用余额低于硬底线\n"
                                    f"💵 可用余额：${free_cash:.2f}"
                                    f" (底线 ${self.params.min_free_balance_usdc:.2f})\n"
                                    "🛡️ 已暂停新开仓(BUILD)，保留止盈/止损与撤单"
                                ),
                                min_interval_sec=1800.0,
                            )
                            continue

                        required = action.price * action.size + 0.05
                        if free_cash is not None and free_cash < required:
                            ctx.sm._record_blocked("insufficient_balance")
                            continue

                if ts_ns < ctx.reject_backoff_until_ns:
                    ctx.sm._record_blocked("reject_backoff")
                    continue
                inst_id = (
                    ctx.up_instrument_id if action.outcome == "Up" else ctx.down_instrument_id
                )
                submit_price = action.price
                if (
                    action.intent == OrderIntent.TP_LOCK
                    and ts_ns < ctx.tp_lock_extra_buffer_until_ns
                    and action.price * action.size < 1.0 - 1e-9
                ):
                    tick = self.params.tick_size
                    stepped = round(action.price - tick, 4)
                    if stepped >= tick - 1e-9:
                        submit_price = stepped
                px = self._make_price(inst_id, submit_price)
                qty = self._make_qty(inst_id, action.size)
                order = self.order_factory.limit(
                    instrument_id=inst_id,
                    order_side=OrderSide.BUY,
                    quantity=qty,
                    price=px,
                    time_in_force=TimeInForce.GTC,
                    post_only=True,
                    tags=[action.intent.value],
                )
                cid = order.client_order_id.value
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                self._order_history[cid] = (ctx.condition_id, action.intent)
                self._unaccepted_cids.add(cid)
                self._order_submit_ts_ns[cid] = ts_ns
                ctx.sm.on_order_acked(
                    client_order_id=cid,
                    outcome=action.outcome,
                    price=px.as_double(),
                    size=qty.as_double(),
                    intent=action.intent,
                    ts_ns=ts_ns,
                )
                if self.params.entry_guard and action.intent == OrderIntent.BUILD:
                    self._watch_build(ctx, cid, action.outcome, px.as_double(), ts_ns)
                self._orders_submitted += 1
                self.submit_order(order)
                if self.params.dynamic_sizing_enabled and action.intent == OrderIntent.BUILD:
                    ctx.sm.freeze_sizing()

            elif isinstance(action, PlaceTakerBuy):
                if (
                    self.params.min_order_shares > 0.0
                    and action.shares < self.params.min_order_shares - 1e-9
                ):
                    ctx.sm._record_blocked("below_min_order_size")
                    continue
                inst_id = (
                    ctx.up_instrument_id if action.outcome == "Up" else ctx.down_instrument_id
                )
                px = self._make_price(inst_id, action.max_price)
                qty = self._make_qty(inst_id, action.shares)
                order = self.order_factory.limit(
                    instrument_id=inst_id,
                    order_side=OrderSide.BUY,
                    quantity=qty,
                    price=px,
                    time_in_force=TimeInForce.IOC,
                    post_only=False,
                    tags=[action.intent.value],
                )
                cid = order.client_order_id.value
                if trial:
                    if qty.as_double() != action.shares or px.as_double() > action.max_price:
                        trial.halt("rounding")
                        continue
                    now = self._now_ns(ts_ns)
                    if not self._fresh(ctx, now) or not trial.reserve(
                        action, cid, ctx.condition_id, now, self._free_collateral(),
                        dict(spot=self._last_spot_mid, spot_ns=self._spot_ts_ns,
                             up_ns=ctx.up_ts_ns, down_ns=ctx.down_ts_ns,
                             fair_up=ctx.sm.last_p_twap_bs_up,
                             up_ask=ctx.book_up.ask if ctx.book_up else None,
                             down_ask=ctx.book_dn.ask if ctx.book_dn else None),
                    ):
                        continue
                    after = self._now_ns(now)
                    if not self._fresh(ctx, after) or after - ts_ns > 100_000_000 or (
                        action.intent == OrderIntent.BUILD and after >= trial.until_ns
                    ):
                        trial.halt("stale_pre_submit")
                        continue
                    trial.record("submit", cid=cid, signal_ns=ts_ns, command_ns=after)
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                self._order_history[cid] = (ctx.condition_id, action.intent)
                self._order_submit_ts_ns[cid] = ts_ns
                ctx.sm.on_taker_submitted(cid, ts_ns, shares=qty.as_double())
                if self.params.entry_guard and action.intent == OrderIntent.BUILD:
                    self._watch_build(ctx, cid, action.outcome, px.as_double(), ts_ns)
                self._orders_submitted += 1
                self.submit_order(order)

            elif isinstance(action, RequestMerge):
                self._handle_merge_request(action.condition_id, action.matched_shares, ts_ns)

    def _make_price(self, instrument_id: InstrumentId, value: float) -> Price:
        inst = self.cache.instrument(instrument_id)
        if inst is not None:
            return inst.make_price(value)
        return Price(value, 2)

    def _make_qty(self, instrument_id: InstrumentId, value: float) -> Quantity:
        inst = self.cache.instrument(instrument_id)
        if inst is not None:
            return inst.make_qty(value)
        return Quantity(value, 2)

    # ------------------------------------------------------------------
    # Order Event Callbacks
    # ------------------------------------------------------------------

    def _record_rtt_sample(self, rtt_ms: float, now_ns: int, *, kind: str) -> None:
        """Record an observed CLOB RTT sample and trip the BUILD pause if median exceeds cap."""
        if not (0.0 <= rtt_ms <= 60_000.0):
            return
        if self.params.rtt_guard_max_median_ms > 0.0 and now_ns < self._rtt_pause_until_ns:
            # While paused, do not retain stale RTT samples across the cooldown boundary.
            return
        self._rtt_samples_ms.append(rtt_ms)
        if (
            self.params.rtt_guard_max_median_ms <= 0.0
            or len(self._rtt_samples_ms) < self.params.rtt_guard_window
        ):
            return
        med_ms = float(statistics.median(self._rtt_samples_ms))
        if med_ms <= self.params.rtt_guard_max_median_ms:
            return
        pause_ns = int(self.params.rtt_guard_pause_sec * 1_000_000_000)
        self._rtt_pause_until_ns = max(self._rtt_pause_until_ns, now_ns + pause_ns)
        self._rtt_pause_trips += 1
        samples_snapshot = [round(x, 1) for x in self._rtt_samples_ms]
        # Clear stale samples so fresh post-pause RTTs are required after cooldown expires.
        self._rtt_samples_ms.clear()
        self.log.warning(
            f"[RTT-GUARD] Tripped on {kind} RTT: median={med_ms:.0f}ms > "
            f"{self.params.rtt_guard_max_median_ms:.0f}ms (samples={samples_snapshot}); "
            f"pausing BUILD for {self.params.rtt_guard_pause_sec:.0f}s (SL/TP preserved)"
        )
        # Immediately cancel any resting BUILD orders across active windows (never cancel SL/TP).
        for wctx in list(self._windows.values()):
            active = wctx.sm.active_order
            if active is not None and active.intent == OrderIntent.BUILD:
                cancels = wctx.sm._cancel_active("circuit_breaker_rtt")
                if cancels:
                    self._execute_actions(wctx, cancels, now_ns)
        if type(self) is BuyOnlyFavoriteMMStrategy:
            self._tg_send_throttled(
                f"circuit_breaker_rtt:{self.params.symbol}:{self.params.interval_mins}",
                (
                    "⏱️ 实盘 RTT 熔断暂停 · LIVE\n\n"
                    f"🕐 时间：{_bj_time_str()}\n"
                    f"🎯 标的：{self.params.symbol.upper()} {self.params.interval_mins}m\n"
                    f"📶 近期 {self.params.rtt_guard_window} 笔 RTT 中位数：{med_ms:.0f}ms "
                    f"(上限 {self.params.rtt_guard_max_median_ms:.0f}ms)\n"
                    f"🛡️ 已暂停新开仓(BUILD) {self.params.rtt_guard_pause_sec / 60.0:.0f} 分钟，"
                    "已有仓位的止盈/止损照常运行"
                ),
                min_interval_sec=300.0,
            )

    def on_order_accepted(self, event: OrderAccepted) -> None:
        """Reset rejection backoff, flush any queued pre-accept cancel, or re-evaluate requotes."""
        cid = event.client_order_id.value
        now_ns = self._now_ns(event.ts_event)
        if self._trial and cid in self._trial.pending:
            self._trial.record("accepted",cid=cid,callback_ns=now_ns,event_ns=event.ts_event)
        watch = self._entry_watch
        if watch and watch.cid == cid:
            self._check_entry(now_ns)
            watch.accepted_ns = now_ns
            self.log.info(f"BUILD accepted cid={cid} lag_ms={(now_ns-watch.submitted_ns)/1e6:.1f}")
        submit_ts = self._order_submit_ts_ns.pop(cid, None)
        if submit_ts is not None:
            self._record_rtt_sample((now_ns - submit_ts) / 1e6, now_ns, kind="accept")
        self._unaccepted_cids.discard(cid)
        deferred_reason = self._deferred_emergency_cancels.pop(cid, None)
        had_deferred_requote = cid in self._deferred_requote_cids
        self._deferred_requote_cids.discard(cid)

        meta = self._order_to_window.get(cid)
        cond_id = meta[0] if meta is not None else None
        if cond_id is None:
            inst_meta = self._inst_to_window.get(event.instrument_id)
            if inst_meta is not None:
                cond_id = inst_meta[0]
        ctx = self._windows.get(cond_id) if cond_id is not None else None
        if ctx is not None:
            ctx.consecutive_po_rejects = 0
            ctx.consecutive_tp_min_size_rejects = 0

        if deferred_reason is not None:
            self._pending_cancel_cids.add(cid)
            self._cancel_reasons[cid] = deferred_reason
            self._order_cancel_ts_ns.setdefault(cid, now_ns)
            self.log.info(f"Flush pre-accept cancel cid={cid} reason={deferred_reason}")
            self.cancel_order(event.client_order_id)
            return

        if (
            had_deferred_requote
            and ctx is not None
            and not self._stopping
            and ctx.book_up is not None
            and ctx.book_dn is not None
            and ctx.sm.phase not in (WindowPhase.COOLDOWN, WindowPhase.EXPIRED)
        ):
            if self.params.entry_guard and not self._fresh(ctx, now_ns):
                return
            actions = ctx.sm.on_book_update(now_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, now_ns)

    def _is_order_closed(self, client_order_id: ClientOrderId) -> bool:
        try:
            order = self.cache.order(client_order_id)
        except RuntimeError:
            order = None
        if order is None:
            # Missing cache evidence cannot release a guarded partial fill.
            return self.params.entry_guard is None
        return order.is_closed

    def on_order_updated(self, event: OrderUpdated) -> None:
        cid = event.client_order_id.value
        if not self._trial or cid not in (self._trial.build_id, self._trial.stop_id):
            return
        now = self._now_ns(event.ts_event)
        self._trial.record("updated",cid=cid,callback_ns=now,event_ns=event.ts_event,
                           qty=event.quantity.as_double() if event.quantity else None)
        if cid in self._trial.pending and self._is_order_closed(event.client_order_id):
            self._clear_order_state(cid,event.instrument_id,now,"closed_after_update")

    def on_order_filled(self, event: OrderFilled) -> None:
        """Update window state machine on maker or taker fill and trigger merge if ready."""
        cid = event.client_order_id.value
        # Ignore NautilusTrader synthetic expiration-settlement close fills (EXPIRATION-*)
        if cid.startswith("EXPIRATION-"):
            return
        adverse_inflight = self._is_adverse_inflight_fill(cid)
        order_meta = self._order_to_window.get(cid) or self._order_history.get(cid)
        inst_meta = self._inst_to_window.get(event.instrument_id)
        if self._trial:
            now = self._now_ns(event.ts_event)
            if not self._trial.fill(
                cid, str(event.trade_id), event.last_qty.as_double(), event.last_px.as_double(),
                event.commission.as_double() if event.commission else 0.0, now, event.ts_event,
                init_ns=event.ts_init, liquidity=str(event.liquidity_side),
            ):
                return
            if self._is_order_closed(event.client_order_id):
                self._trial.terminal(cid,now,"filled")

        if inst_meta is None:
            return

        cond_id, outcome = inst_meta
        intent = order_meta[1] if order_meta is not None else None
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return

        ctx.consecutive_po_rejects = 0
        ctx.consecutive_tp_min_size_rejects = 0

        is_taker = event.liquidity_side == LiquiditySide.TAKER
        fee = event.commission.as_double() if event.commission is not None else 0.0
        ts_ns = self._now_ns(event.ts_event)

        order_closed = self._is_order_closed(event.client_order_id)
        watch = self._entry_watch
        if watch and watch.cid == cid:
            if not watch.first_fill_received_ns:
                watch.first_fill_event_ns = event.ts_event
                watch.first_fill_received_ns = ts_ns
            if order_closed:
                self._finish_entry(cid, ts_ns, "filled")
        qty_val = event.last_qty.as_double()
        px_val = event.last_px.as_double()
        fill_notional = qty_val * px_val + fee
        if qty_val > 0.0:
            self._unsettled_fill_spend += fill_notional

        ctx.sm.on_fill(
            outcome=outcome,
            qty=qty_val,
            price=px_val,
            is_taker=is_taker,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=cid,
            intent=intent,
            order_closed=order_closed,
        )

        # Clean order tracking once active or in-flight taker order is fully filled
        if (
            (ctx.sm.active_order is None or ctx.sm.active_order.client_order_id != cid)
            and ctx.sm._pending_taker_sl_id != cid
        ):
            self._order_to_window.pop(cid, None)
            self._pending_cancel_cids.discard(cid)
            self._cancel_reasons.pop(cid, None)
            self._unaccepted_cids.discard(cid)
            self._deferred_emergency_cancels.pop(cid, None)
            self._deferred_requote_cids.discard(cid)
            self._order_submit_ts_ns.pop(cid, None)
            self._order_cancel_ts_ns.pop(cid, None)

        if type(self) is BuyOnlyFavoriteMMStrategy:
            self._live_window_cost[cond_id] = (
                self._live_window_cost.get(cond_id, 0.0) + fill_notional
            )
            self._live_window_side.setdefault(cond_id, outcome)
            if self._store is not None:
                self._store.record_fill(
                    mode="LIVE",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    condition_id=cond_id,
                    order_id=cid,
                    outcome=outcome,
                    side="BUY",
                    intent=intent.value if intent is not None else "UNKNOWN",
                    liquidity="TAKER" if is_taker else "MAKER",
                    qty=qty_val,
                    price=px_val,
                    fee=fee,
                    adverse_inflight=adverse_inflight,
                    spot_mid=self._last_spot_mid,
                )
            self._tg_send(
                format_fill_alert(
                    mode="LIVE",
                    time_bj=_bj_time_str(),
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    outcome=outcome,
                    amount_usdc=fill_notional,
                    price=px_val,
                    qty=qty_val,
                    intent=intent.value if intent is not None else None,
                    book_up_bid=ctx.book_up.bid if ctx.book_up is not None else None,
                    book_up_ask=ctx.book_up.ask if ctx.book_up is not None else None,
                    book_dn_bid=ctx.book_dn.bid if ctx.book_dn is not None else None,
                    book_dn_ask=ctx.book_dn.ask if ctx.book_dn is not None else None,
                )
            )

        merge_action = ctx.sm.check_merge(ts_ns)
        if merge_action is not None:
            self._execute_actions(ctx, [merge_action], ts_ns)

    def on_order_pending_cancel(self, event: OrderPendingCancel) -> None:
        """Track native in-flight cancel state for adverse-fill telemetry."""
        self._pending_cancel_cids.add(event.client_order_id.value)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        """Clear canceled order state and immediately re-evaluate if not in cooldown."""
        cid = event.client_order_id.value
        now_ns = self._now_ns(event.ts_event)
        cancel_ts = self._order_cancel_ts_ns.pop(cid, None)
        if cancel_ts is not None:
            self._record_rtt_sample((now_ns - cancel_ts) / 1e6, now_ns, kind="cancel")
        ctx = self._clear_order_state(cid, event.instrument_id, event.ts_event, "canceled")
        if (
            ctx is not None
            and not self._stopping
            and ctx.book_up is not None
            and ctx.book_dn is not None
            and ctx.sm.phase not in (WindowPhase.COOLDOWN, WindowPhase.EXPIRED)
        ):
            if self.params.entry_guard and not self._fresh(ctx, now_ns):
                return
            actions = ctx.sm.on_book_update(now_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, now_ns)

    def on_order_rejected(self, event: OrderRejected) -> None:
        """Cleanly clear rejected order (including post-only rejections) and apply backoff."""
        cid = event.client_order_id.value
        order_meta = self._order_to_window.get(cid)
        rejected_intent = order_meta[1] if order_meta is not None else None
        if event.due_post_only:
            self._rejected_post_only_count += 1
        ctx = self._clear_order_state(cid, event.instrument_id, event.ts_event, "rejected")
        if ctx is None:
            return
        now_ns = self._now_ns(event.ts_event)
        reason_lower = (event.reason or "").lower()
        if event.due_post_only:
            if rejected_intent == OrderIntent.SOFT_SL:
                backoff_ns = 0
            else:
                ctx.consecutive_po_rejects += 1
                if ctx.consecutive_po_rejects == 1:
                    backoff_ns = 150_000_000
                elif ctx.consecutive_po_rejects == 2:
                    backoff_ns = 350_000_000
                else:
                    backoff_ns = 600_000_000
        elif (
            "min size" in reason_lower
            or "invalid amount" in reason_lower
            or "lower than minimum" in reason_lower
        ):
            if rejected_intent == OrderIntent.TP_LOCK:
                ctx.consecutive_tp_min_size_rejects += 1
                if ctx.consecutive_tp_min_size_rejects == 1:
                    backoff_ns = 250_000_000
                elif ctx.consecutive_tp_min_size_rejects == 2:
                    backoff_ns = 500_000_000
                else:
                    backoff_ns = 1_000_000_000
                ctx.tp_lock_extra_buffer_until_ns = max(
                    ctx.tp_lock_extra_buffer_until_ns,
                    now_ns + 3_000_000_000,
                )
            else:
                backoff_ns = 5_000_000_000
        else:
            backoff_ns = 2_000_000_000
        if backoff_ns > 0:
            ctx.reject_backoff_until_ns = max(ctx.reject_backoff_until_ns, now_ns + backoff_ns)

    def on_order_expired(self, event: OrderExpired) -> None:
        """Cleanly clear expired order (e.g., unfilled IOC Hard SL)."""
        self._clear_order_state(
            event.client_order_id.value, event.instrument_id, event.ts_event, "expired"
        )

    def on_order_denied(self, event: OrderDenied) -> None:
        """Cleanly clear risk-engine denied order."""
        self._clear_order_state(
            event.client_order_id.value, event.instrument_id, event.ts_event, "denied"
        )

    def _clear_order_state(
        self,
        client_order_id: str,
        instrument_id: InstrumentId,
        event_ns: int,
        status: str,
    ) -> _WindowContext | None:
        if self._trial:
            self._trial.terminal(client_order_id,self._now_ns(event_ns),status)
        if self._entry_watch:
            self._finish_entry(client_order_id, self._now_ns(event_ns), status)
        meta = self._order_to_window.pop(client_order_id, None)
        self._pending_cancel_cids.discard(client_order_id)
        self._cancel_reasons.pop(client_order_id, None)
        self._unaccepted_cids.discard(client_order_id)
        self._deferred_emergency_cancels.pop(client_order_id, None)
        self._deferred_requote_cids.discard(client_order_id)
        self._order_submit_ts_ns.pop(client_order_id, None)
        self._order_cancel_ts_ns.pop(client_order_id, None)
        cond_id = meta[0] if meta is not None else None
        if cond_id is None:
            inst_meta = self._inst_to_window.get(instrument_id)
            if inst_meta is not None:
                cond_id = inst_meta[0]
        if cond_id is None:
            return None
        ctx = self._windows.get(cond_id)
        if ctx is not None:
            ctx.sm.on_order_canceled(client_order_id)
        return ctx

    # ------------------------------------------------------------------
    # Merge Confirmation & Telemetry
    # ------------------------------------------------------------------

    def confirm_merge(self, condition_id: str, merged_shares: float) -> None:
        """Confirm completed on-chain/relayer merge for a window and credit recycled cash."""
        base_free = self._merge_enqueue_acct_free.pop(condition_id, None)
        if merged_shares > 0.0:
            pair = self._account_balance_pair()
            if base_free is not None and pair is not None:
                already_reflected = max(0.0, pair[0] - base_free)
                credit_delta = max(0.0, merged_shares - already_reflected)
                if (
                    self._last_reported_acct_free is not None
                    and abs(pair[0] - self._last_reported_acct_free) > 0.01
                ):
                    self._unsettled_fill_spend = 0.0
                self._last_reported_acct_free = pair[0]
            else:
                credit_delta = merged_shares
            now_mono = time.monotonic()
            if credit_delta > 0.0:
                self._recycled_cash_credit += credit_delta
                self._recycled_cash_updated_at = now_mono
            self._last_capital_confirm_mono = now_mono
            self._request_live_account_refresh(force=True)
            if type(self) is BuyOnlyFavoriteMMStrategy and self._store is not None:
                self._store.record_capital_event(
                    mode="LIVE",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    condition_id=condition_id,
                    event_type="MERGE",
                    amount_usdc=merged_shares,
                )
        ctx = self._windows.get(condition_id)
        if ctx is not None:
            ctx.sm.on_merge_confirmed(merged_shares)

    def confirm_redeem(self, condition_id: str, est_usdc: float) -> None:
        """Confirm completed on-chain/relayer redemption and credit recycled cash."""
        self._pending_redeem_usdc.pop(condition_id, None)
        base_free = self._redeem_enqueue_acct_free.pop(condition_id, None)
        if est_usdc > 0.0:
            pair = self._account_balance_pair()
            if base_free is not None and pair is not None:
                already_reflected = max(0.0, pair[0] - base_free)
                credit_delta = max(0.0, est_usdc - already_reflected)
                if (
                    self._last_reported_acct_free is not None
                    and abs(pair[0] - self._last_reported_acct_free) > 0.01
                ):
                    self._unsettled_fill_spend = 0.0
                self._last_reported_acct_free = pair[0]
            else:
                credit_delta = est_usdc
            now_mono = time.monotonic()
            if credit_delta > 0.0:
                self._recycled_cash_credit += credit_delta
                self._recycled_cash_updated_at = now_mono
            self._last_capital_confirm_mono = now_mono
            self._request_live_account_refresh(force=True)
            if type(self) is BuyOnlyFavoriteMMStrategy and self._store is not None:
                self._store.record_capital_event(
                    mode="LIVE",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    condition_id=condition_id,
                    event_type="REDEEM",
                    amount_usdc=est_usdc,
                )

    def clear_pending_redeem(self, condition_id: str) -> None:
        """Clear provisional pending-redeem bridge after auto-settlement and refresh balance."""
        removed = self._pending_redeem_usdc.pop(condition_id, None)
        self._redeem_enqueue_acct_free.pop(condition_id, None)
        if removed is not None:
            self._last_capital_confirm_mono = time.monotonic()
            self._request_live_account_refresh(force=True)

    def get_metrics(self) -> dict[str, Any]:
        """Return aggregated execution, cancel, merge, and per-window inventory telemetry."""
        maker_fills = self._archived_maker_fills
        taker_fills = self._archived_taker_fills
        merges_requested = self._archived_merges_requested
        merged_shares = self._archived_merged_shares
        total_fees = self._archived_total_fees
        cancels_by_reason: dict[str, int] = dict(self._archived_cancels_by_reason)
        blocked_by_reason: dict[str, int] = dict(self._archived_blocked_by_reason)
        windows_summary: dict[str, dict[str, Any]] = dict(self._archived_windows)

        for cond_id, ctx in self._windows.items():
            sm = ctx.sm
            maker_fills += sm.maker_fills
            taker_fills += sm.taker_fills
            merges_requested += sm.merge_requests
            merged_shares += sm.merged_shares
            total_fees += sm.total_fees
            for reason, count in sm.cancels_by_reason.items():
                cancels_by_reason[reason] = cancels_by_reason.get(reason, 0) + count
            for reason, count in sm.blocked_by_reason.items():
                blocked_by_reason[reason] = blocked_by_reason.get(reason, 0) + count

            windows_summary[cond_id] = self._summarize_window(sm)

        return {
            "orders_submitted": self._orders_submitted,
            "maker_fills": maker_fills,
            "taker_fills": taker_fills,
            "total_fills": maker_fills + taker_fills,
            "total_fees": total_fees,
            "sigma_1m_bps": round(self._vol_estimator.sigma_1m_bps, 2),
            "cancels_by_reason": cancels_by_reason,
            "blocked_by_reason": blocked_by_reason,
            "merges_requested": merges_requested,
            "merged_shares": merged_shares,
            "rejected_post_only": self._rejected_post_only_count,
            "rtt_p50_ms": (
                round(float(statistics.median(self._rtt_samples_ms)), 1)
                if self._rtt_samples_ms
                else None
            ),
            "entry_unresolved": self._entry_watch is not None,
            "rtt_pause_trips": self._rtt_pause_trips,
            "rtt_paused": self._monotonic_ts_ns < self._rtt_pause_until_ns,
            "ma_regime": (
                self._ma_engine.snapshot(self._last_spot_mid).to_dict()
                if self._ma_engine is not None
                else None
            ),
            "dynamic_sizing": (
                self._bankroll_tracker.last_decision.to_dict()
                if (
                    self.params.dynamic_sizing_enabled
                    and self._bankroll_tracker.last_decision is not None
                )
                else None
            ),
            "windows": windows_summary,
        }
