"""NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

import inspect
import re
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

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
    PositionClosed,
    Price,
    Quantity,
    QuoteTick,
    TimeInForce,
)
from nautilus_trader.trading import Strategy

from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.cross_asset import CrossAssetConfirmMonitor
from poly_mm.ma_regime import MultiTimeframeMAEngine
from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotTwapTracker,
    effective_taker_price,
)
from poly_mm.session_regime import evaluate_session_regime
from poly_mm.sizing import BankrollTracker, SizingDecision
from poly_mm.sniper_state_machine import SniperWindowStateMachine
from poly_mm.state_machine import (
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
from poly_mm.storage import PROVISIONAL_RESOLUTION_SOURCE
from poly_mm.telegram import (
    format_circuit_breaker_alert,
    format_fill_alert,
    format_window_alert,
    resolve_strategy_label,
)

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
    taker_sl_backoff_until_ns: int = 0
    consecutive_taker_sl_rejects: int = 0
    consecutive_build_fak_rejects: int = 0
    canonical_spot_open: float | None = None
    last_poly_quote_ns: int = 0
    last_poly_wall_ns: int = 0
    last_poly_price_change_ns: int = 0
    last_poly_lag_ms: float = 0.0
    last_poly_eval_ns: int = 0
    last_up_quote_ns: int = 0
    last_dn_quote_ns: int = 0


MECHANISM_BLOCK_REASONS: frozenset[str] = frozenset(
    {
        "event_loop_lag",
        "dust_ask",
        "stale_frozen_book",
        "complement_desync",
        "spot_stale",
        "reject_backoff",
        "fak_backoff",
        "taker_sl_reject_backoff",
        "wide_spread",
        "below_min_order_size",
        "invalid_book",
        "shadow_stale_book",
        "shadow_frozen_book",
        "draining_upgrade",
    }
)

_EXEC_META_KEYS: tuple[str, ...] = (
    "signal_ask",
    "limit_price",
    "slippage_cents",
    "submit_to_fill_ms",
    "book_age_ms",
    "spot_lag_ms",
    "entry_regime",
    "exec_channel",
)


def classify_blocked_reasons(
    blocked_by_reason: dict[str, int],
) -> dict[str, dict[str, int]]:
    """Split ``blocked_by_reason`` counts into ``mechanism`` vs ``strategy`` buckets."""
    mechanism: dict[str, int] = {}
    strategy: dict[str, int] = {}
    for reason, count in blocked_by_reason.items():
        if reason in MECHANISM_BLOCK_REASONS:
            mechanism[reason] = count
        else:
            strategy[reason] = count
    return {"mechanism": mechanism, "strategy": strategy}


class BuyOnlyFavoriteMMStrategy(Strategy):
    """NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy.

    Supports both 100% Polymarket-native pure-book mode (zero Binance feed,
    ``spot_instrument_id=None`` / ``use_binance_feed=False``) and legacy
    Binance-spot-assisted mode. Subscribes to Polymarket Up/Down BinaryOption
    quotes and never submits SELL orders.
    """

    MECHANISM_BLOCK_REASONS: frozenset[str] = MECHANISM_BLOCK_REASONS
    _is_paper_strategy: bool = False
    _is_registered_live_strategy: bool = False
    # Hard event-loop lag & feed-silence circuit breakers for live/paper LiveClock BUILD entries
    _MAX_LIVE_QUOTE_LAG_MS: float = 1500.0
    _MAX_LIVE_SPOT_SILENCE_MS: float = 3000.0
    _MAX_LIVE_POLY_SILENCE_MS: float = 10000.0
    # Unified live/paper book hygiene guardrails (overridable by concrete subclasses)
    _MAX_BOOK_FROZEN_SEC: float = 30.0
    _REJECT_COMPLEMENT_DESYNC: bool = True
    _COMPLEMENT_DESYNC_THR: float = 0.02
    # Unified exponential backoff ladder for BUILD FAK no-match rejections (ms)
    _BUILD_FAK_BACKOFF_MS: tuple[int, ...] = (500, 1000, 2000, 4000, 8000)
    # LiveClock Binance spot hot-path throttle (prevents 200Hz x N CPU saturation)
    _LIVE_SPOT_THROTTLE_IDLE_NS: int = 100_000_000  # 10 Hz when no order is resting
    _LIVE_SPOT_THROTTLE_RESTING_NS: int = 25_000_000  # 40 Hz for fast Cancel-on-Move
    # A BUY limit IOC is collateral-sized. An ask already under this floor fills
    # far more shares than the strategy clip. Refuse it before submit.
    _DUST_ASK_FLOOR: float = 0.40

    @staticmethod
    def classify_blocked_reasons(
        blocked_by_reason: dict[str, int],
    ) -> dict[str, dict[str, int]]:
        """Split ``blocked_by_reason`` counts into ``mechanism`` vs ``strategy`` buckets."""
        return classify_blocked_reasons(blocked_by_reason)

    def _is_live_strategy(self) -> bool:
        """Return ``True`` for live strategy instances (including registered NT subclasses)."""
        if getattr(self, "_is_paper_strategy", False):
            return False
        return type(self) is BuyOnlyFavoriteMMStrategy or bool(
            getattr(type(self), "_is_registered_live_strategy", False)
        )

    config: BuyOnlyMMConfig

    def __new__(cls, config: BuyOnlyMMConfig, **_kwargs: Any) -> BuyOnlyFavoriteMMStrategy:
        return super().__new__(cls, config)

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(config)
        self.params: StrategyParams = config.params
        cfg_use_binance = getattr(config, "use_binance_feed", None)
        if self.params.strategy_type == "pure_poly":
            self._use_binance_feed: bool = False
        elif use_binance_feed is not None:
            self._use_binance_feed = bool(use_binance_feed) and (
                config.spot_instrument_id is not None
            )
        elif cfg_use_binance is not None:
            self._use_binance_feed = bool(cfg_use_binance) and (
                config.spot_instrument_id is not None
            )
        else:
            self._use_binance_feed = config.spot_instrument_id is not None
        self._state_machine_factory: Callable[..., Any] | None = (
            state_machine_factory
            if state_machine_factory is not None
            else getattr(config, "state_machine_factory", None)
        )
        from poly_mm.promotion import compute_strategy_fingerprint

        self._config_fingerprint: str = compute_strategy_fingerprint(self.params)
        self._vol_estimator = RollingSubsampledVolEstimator(
            default_sigma_1m_bps=self.params.default_sigma_1m_bps,
            lookback_sec=self.params.vol_lookback_sec,
            sample_sec=self.params.vol_sample_sec,
            iv_scale=self.params.vol_iv_scale,
            min_sigma_1m_bps=self.params.min_sigma_1m_bps,
            max_sigma_1m_bps=self.params.max_sigma_1m_bps,
            fast_lookback_sec=self.params.vol_fast_lookback_sec,
        )
        self._trial_started_ns = time.time_ns()
        self._trial_price_cap: float | None = None
        self._trend_distance = (self.params.har_mr_1h or {}).get("trend_distance_v2", False)
        if (self.params.convex_reversal or {}).get("retry_zero_fill_v3"):
            self._trial_price_cap = 0.51
        if self._trend_distance:
            self._trial_price_cap = 0.94
        self._persistent_v4 = (self.params.convex_reversal or {}).get("persistent_v4", False)
        history_sec = 70.0 if self._trend_distance or self._persistent_v4 else 1.0
        self._spot_twap = SpotTwapTracker(window_sec=max(history_sec, self.params.twap_window_sec))
        self._cross_asset_monitor: CrossAssetConfirmMonitor | None = (
            CrossAssetConfirmMonitor(
                lookback_sec=self.params.cross_asset_lookback_sec,
                max_stale_ms=self.params.cross_asset_max_stale_ms,
            )
            if (self._use_binance_feed and self.params.cross_asset_enabled)
            else None
        )
        self._ma_engine: MultiTimeframeMAEngine | None = (
            (
                config.ma_engine
                if config.ma_engine is not None
                else (
                    MultiTimeframeMAEngine.from_params(self.params)
                    if self.params.needs_ma_engine
                    else None
                )
            )
            if self._use_binance_feed
            else None
        )
        self._chop_monitor: ChopRegimeMonitor | None = (
            (
                config.chop_monitor
                if config.chop_monitor is not None
                else (
                    ChopRegimeMonitor(
                        lookback_bars=self.params.chop_lookback_bars,
                        min_bars=self.params.chop_min_bars,
                    )
                    if self.params.chop_regime_enabled
                    else None
                )
            )
            if self._use_binance_feed
            else None
        )
        self._har_mr_tracker: Any | None = None
        needs_har = self.params.execution_family in (
            "btc_1h_har_mr",
            "btc_5m_preopen_mr",
            "convex_reversal",
            "regime_mm",
            "apex_alpha",
            "multi_horizon_15m",
        ) or (
            self.params.strategy_type == "almach_btc5m"
            and (
                self.params.interval_mins >= 60
                or bool((self.params.almach_btc5m or {}).get("use_har_vol"))
            )
        )
        if needs_har:
            cfg_tracker = getattr(config, "har_mr_tracker", None)
            if cfg_tracker is not None:
                self._har_mr_tracker = cfg_tracker
            else:
                from poly_mm.har_mr_1h import HarMr1hTracker

                self._har_mr_tracker = HarMr1hTracker()
        self._intel_hub: Any | None = getattr(config, "intel_hub", None)
        self._windows: dict[str, _WindowContext] = {}
        self._inst_to_window: dict[InstrumentId, tuple[str, Outcome]] = {}
        self._settled_inst_map: dict[InstrumentId, tuple[str, Outcome]] = {}
        self._pending_close_subs: dict[str, tuple[int, InstrumentId, InstrumentId]] = {}
        self._live_realtime_mode: bool = bool(getattr(config, "live_realtime_mode", False))
        self._last_spot_dispatch_ns: int = 0
        self._last_eth_dispatch_ns: int = 0
        self._last_spot_lag_ms: float = 0.0
        self._last_poly_lag_ms: float = 0.0
        self._last_spot_wall_ns: int = 0
        self._last_lag_block_log_ns: int = 0
        self._order_to_window: dict[str, tuple[str, OrderIntent]] = {}
        self._pending_cancel_cids: set[str] = set()
        self._cancel_reasons: dict[str, str] = {}
        self._unaccepted_cids: set[str] = set()
        self._deferred_emergency_cancels: dict[str, str] = {}
        self._deferred_requote_cids: set[str] = set()
        self._pending_instruments: dict[str, dict[Outcome, BinaryOption]] = {}
        self._last_spot_mid: float | None = None
        self._last_eth_mid: float | None = None
        self._order_submit_ts_ms: dict[str, int] = {}
        self._order_cancel_ts_ms: dict[str, int] = {}
        self._order_cancel_queued_ts_ms: dict[str, int] = {}
        self._order_outcome_map: dict[str, str] = {}
        self._order_exec_meta: dict[str, dict[str, Any]] = {}
        self._record_fill_sig_cache: tuple[Any, bool, frozenset[str]] | None = None
        self._last_tape_ts_ms: dict[str, int] = {}
        self._monotonic_ts_ns: int = 0
        self._orders_submitted: int = 0
        self._rejected_post_only_count: int = 0
        self._cancel_queued_count: int = 0
        self._deferred_requote_count: int = 0
        self._accept_latencies_ms: deque[float] = deque(maxlen=256)
        self._cancel_latencies_ms: deque[float] = deque(maxlen=256)
        self._pre_accept_cancel_waits_ms: deque[float] = deque(maxlen=256)
        self._stopping: bool = False
        self._notifier: Any | None = config.notifier
        self._store: Any | None = config.store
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
        self._live_epoch_pnl: float = 0.0
        # Paper TWAP grades stay out of the decision headline until the contract confirms them.
        self._provisional_wins: int = 0
        self._provisional_losses: int = 0
        self._provisional_pnl: float = 0.0
        self._provisional_volume_usdc: float = 0.0
        self._bankroll_tracker = BankrollTracker(
            initial_equity_usdc=config.initial_equity_usdc,
            initial_peak_equity_usdc=config.initial_peak_equity_usdc,
        )
        self._backtest_fixed_equity: float | None = config.initial_equity_usdc
        self._pending_redeem_usdc: dict[str, tuple[float, float]] = {}
        if (
            self._is_live_strategy()
            and self._store is not None
            and hasattr(self._store, "query_target_stats")
        ):
            w, lo, pnl = self._store.query_target_stats(
                self._store.dsn,
                mode="LIVE",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                strategy_id=str(self.strategy_id),
            )
            self._live_wins = w
            self._live_losses = lo
            self._live_cumulative_pnl = pnl
            self._live_epoch_pnl = pnl
            # Honor evaluation_epoch_utc after manual/daily promotion so pre-demotion historical
            # losses never immediately re-trip max_session_loss_usdc on the first live signal!
            if hasattr(self._store, "query_strategy_risk_states"):
                try:
                    rs_map = self._store.query_strategy_risk_states(self._store.dsn)
                    rs_cur = rs_map.get(str(self.strategy_id))
                    if rs_cur is not None and rs_cur.evaluation_epoch_utc:
                        _, _, ep_pnl = self._store.query_target_stats(
                            self._store.dsn,
                            mode="LIVE",
                            symbol=self.params.symbol,
                            interval_mins=self.params.interval_mins,
                            strategy_id=str(self.strategy_id),
                            since_utc=rs_cur.evaluation_epoch_utc,
                        )
                        self._live_epoch_pnl = ep_pnl
                except Exception:
                    pass
        self._archived_maker_fills: int = 0
        self._archived_taker_fills: int = 0
        self._archived_merges_requested: int = 0
        self._archived_merged_shares: float = 0.0
        self._archived_total_fees: float = 0.0
        self._archived_cancels_by_reason: dict[str, int] = {}
        self._archived_blocked_by_reason: dict[str, int] = {}
        self._archived_windows: deque[tuple[str, dict[str, Any]]] = deque(maxlen=32)

        # Permanent dynamic portfolio risk-control overrides & hot-demotion state
        self._risk_tier: str | None = None
        self._risk_reason: str = ""
        self._dynamic_budget_pct_override: float | None = None
        self._risk_scale_override: float = 1.0
        self._force_min_bet_override: bool = False
        self._demoted_to_paper: bool = False
        self._demoted_window_cids: set[str] = set()
        self._demoted_shadow_orders: dict[str, dict[str, Any]] = {}
        self._demoted_shadow_merges: list[tuple[str, float, int]] = []
        self._demoted_window_cost: dict[str, float] = {}
        self._demoted_window_side: dict[str, str] = {}
        self._demoted_settled_cids: set[str] = set()
        self._demoted_order_seq: int = 0
        self._on_circuit_breaker_demote_fn: Callable[[str, str], None] | None = (
            config.on_circuit_breaker_demote_fn
        )
        self._demoted_paper_hydrated: bool = False
        self._demoted_paper_wins: int = 0
        self._demoted_paper_losses: int = 0
        self._demoted_paper_pnl: float = 0.0
        self._demoted_paper_volume_usdc: float = 0.0
        self._demoted_provisional_wins: int = 0
        self._demoted_provisional_losses: int = 0
        self._demoted_provisional_pnl: float = 0.0
        self._demoted_provisional_volume_usdc: float = 0.0

        # Zero-loss upgrade / crash-safe checkpoint & graceful drain state
        self._draining: bool = False
        self._hydrated_checkpoints: dict[str, dict[str, Any]] = {}
        if (
            self._is_live_strategy()
            and self._store is not None
            and hasattr(self._store, "query_open_position_checkpoints")
        ):
            for ckpt in self._store.query_open_position_checkpoints(
                self._store.dsn,
                strategy_id=str(self.strategy_id),
            ):
                self._hydrated_checkpoints[str(ckpt["condition_id"])] = ckpt

    @property
    def use_binance_feed(self) -> bool:
        """Whether this strategy consumes an external Binance spot feed."""
        return self._use_binance_feed

    def _update_shared_spot_trackers(self, mid: float, ts_ns: int) -> None:
        """Continuously warm strategy-level 60s TWAP, 15s/15m vol, and cross-asset trackers."""
        self._last_spot_mid = mid
        ts_ms = ts_ns // 1_000_000
        if self.params.twap_window_sec > 0.0:
            self._spot_twap.update(mid, ts_ms)
        self._vol_estimator.update(mid, ts_ms)
        if self._cross_asset_monitor is not None:
            self._cross_asset_monitor.update_primary(mid, ts_ms)
        if self._ma_engine is not None:
            self._ma_engine.on_spot_tick(mid, ts_ns)
        if self._chop_monitor is not None:
            self._chop_monitor.on_spot_tick(mid, ts_ns)
        if self._har_mr_tracker is not None:
            self._har_mr_tracker.on_spot_tick(mid, ts_ns)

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

    def _is_live_clock(self) -> bool:
        """Return True when running in real-time LiveNode service mode."""
        return self._live_realtime_mode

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
        try:
            self.cancel_all_orders(instrument_id)
        except RuntimeError:
            pass

    def _prune_order_map_for_window(self, condition_id: str) -> None:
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
            self._order_submit_ts_ms.pop(cid, None)
            self._order_cancel_ts_ms.pop(cid, None)
            self._order_cancel_queued_ts_ms.pop(cid, None)
            self._order_outcome_map.pop(cid, None)
            self._order_exec_meta.pop(cid, None)
        self._last_tape_ts_ms.pop(condition_id, None)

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
        shock_mon = getattr(sm, "shock_monitor", None)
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
            "open_crosses": shock_mon.open_crosses if shock_mon is not None else 0,
            "maker_fills": sm.maker_fills,
            "taker_fills": sm.taker_fills,
            "merge_requests": sm.merge_requests,
            "total_fees": sm.total_fees,
            "spot_twap_open": snap.get("spot_twap_open"),
            "sigma_1m_bps": snap.get("sigma_1m_bps"),
            "p_twap_bs_up": snap.get("p_twap_bs_up"),
            "best_bid_peg": snap.get("best_bid_peg"),
            "delta_cents_per_bp": snap.get("delta_cents_per_bp"),
            "blocked_by_reason": dict(sm.blocked_by_reason),
        }
        if self.params.dynamic_sizing_enabled:
            summary["effective_clip_shares"] = snap.get("effective_clip_shares")
            summary["effective_max_net_shares"] = snap.get("effective_max_net_shares")
            summary["sizing_frozen"] = snap.get("sizing_frozen")
            summary["sizing_reason"] = snap.get("sizing_reason")
        if isinstance(sm, SniperWindowStateMachine):
            summary["strategy_type"] = "mtf_sniper"
            summary["p_model_up"] = snap.get("p_model_up")
            summary["p_stat_up"] = snap.get("p_stat_up")
            summary["z_score"] = snap.get("z_score")
            summary["expected_return_bps"] = snap.get("expected_return_bps")
            summary["spot_return_bps"] = snap.get("spot_return_bps")
            summary["sigma_cons_1m_bps"] = snap.get("sigma_cons_1m_bps")
            summary["spot_open_clean"] = snap.get("spot_open_clean")
            summary["signal_track"] = snap.get("signal_track")
            summary["entries_filled"] = snap.get("entries_filled", 0)
            summary["entries_by_track"] = snap.get("entries_by_track", {})
            summary["mtf_trend"] = snap.get("mtf_trend")
            summary["settlement_timing"] = snap.get("settlement_timing")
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

    def _wallet_free_collateral(self) -> float | None:
        """Return raw wallet free Polymarket collateral (pUSD or USDC) from NautilusTrader cache."""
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

    def _free_collateral(self) -> float | None:
        """Return effective free collateral, capped by isolated per-strategy budget if set."""
        wallet_free = self._wallet_free_collateral()
        if wallet_free is None:
            return None
        avail = self.strategy_available_budget_usdc()
        if avail is not None:
            return min(wallet_free, avail)
        return wallet_free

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
        """Return True iff every active window has zero net/gross shares and no live orders."""
        now_ns = self._now_ns()
        for ctx in self._windows.values():
            if (
                ctx.sm.up_shares > self.params.dust_shares
                or ctx.sm.dn_shares > self.params.dust_shares
                or ctx.sm.active_order is not None
            ):
                return False
            is_inflight = getattr(ctx.sm, "_is_taker_sl_inflight", None)
            if callable(is_inflight) and is_inflight(now_ns):
                return False
        return True

    def _budget_realized_pnl(self) -> float:
        """Per-strategy realized cumulative PnL used for isolated budget accounting."""
        return self._live_cumulative_pnl

    def effective_allocated_budget_pct(self) -> float | None:
        """Return dynamic wallet-equity share in [0, 1] if configured, else None."""
        if self._dynamic_budget_pct_override is not None:
            return max(0.0, float(self._dynamic_budget_pct_override))
        if self.config.allocated_budget_pct is not None:
            return float(self.config.allocated_budget_pct)
        if self.params.allocated_budget_pct is not None:
            return float(self.params.allocated_budget_pct)
        return None

    @property
    def risk_tier(self) -> str | None:
        return self._risk_tier

    @property
    def is_demoted_to_paper(self) -> bool:
        return self._demoted_to_paper

    @property
    def is_draining(self) -> bool:
        return self._draining

    def set_draining(self, enabled: bool) -> None:
        """Enable/disable graceful upgrade drain mode (blocks new BUILD, keeps exits/redeems)."""
        was_draining = self._draining
        self._draining = bool(enabled)
        if self._draining and not was_draining:
            for ctx in self._windows.values():
                ao = ctx.sm.active_order
                if ao is not None and ao.intent == OrderIntent.BUILD:
                    order_cid = ao.client_order_id
                    if order_cid not in self._demoted_shadow_orders:
                        if order_cid in self._unaccepted_cids:
                            self._deferred_emergency_cancels[order_cid] = "upgrade_drain"
                        else:
                            self._pending_cancel_cids.add(order_cid)
                            self._cancel_reasons[order_cid] = "upgrade_drain"
                            try:
                                self.cancel_order(ClientOrderId(order_cid))
                            except RuntimeError:
                                pass

    def _checkpoint_window(
        self,
        ctx: _WindowContext,
        *,
        pending_redeem_usdc: float = 0.0,
    ) -> bool:
        """Persist one active live window's position state into SQLite for zero-loss restart."""
        if not self._is_live_strategy() or self._store is None:
            return False
        cid = ctx.condition_id
        if cid in self._demoted_window_cids:
            return False
        sm = ctx.sm
        has_state = (
            sm.up_shares > self.params.dust_shares
            or sm.dn_shares > self.params.dust_shares
            or sm.merged_shares > 0.0
            or self._live_window_cost.get(cid, 0.0) > 1e-6
            or pending_redeem_usdc > 1e-6
        )
        if not has_state:
            return False
        self._store.upsert_open_position_checkpoint(
            self._store.dsn,
            strategy_id=str(self.strategy_id),
            condition_id=cid,
            symbol=self.params.symbol,
            interval_mins=self.params.interval_mins,
            window_start_ns=sm.window_start_ns,
            window_end_ns=sm.window_end_ns,
            up_shares=sm.up_shares,
            dn_shares=sm.dn_shares,
            merged_shares=sm.merged_shares,
            total_cost=self._live_window_cost.get(cid, 0.0),
            total_fees=sm.total_fees,
            side_traded=self._live_window_side.get(cid, ""),
            spot_open=getattr(sm, "spot_open", None),
            maker_fills=sm.maker_fills,
            taker_fills=sm.taker_fills,
            flips=sm.flips,
            dominant_vwap=sm.dominant_vwap,
            tp_cycles=int(getattr(sm, "tp_cycles", 0) or 0),
            pending_redeem_usdc=pending_redeem_usdc,
        )
        return True

    def checkpoint_open_positions(self) -> int:
        """Flush checkpoints for every active live window with inventory or pending redeem."""
        if not self._is_live_strategy() or self._store is None:
            return 0
        saved = 0
        for cid, ctx in self._windows.items():
            pend = self._pending_redeem_usdc.get(cid, (0.0, 0.0))[0]
            if self._checkpoint_window(ctx, pending_redeem_usdc=pend):
                saved += 1
        return saved

    def _hydrate_window_from_checkpoint(self, ctx: _WindowContext) -> bool:
        """Restore live inventory & cost basis from SQLite checkpoint into a newly registered SM."""
        cid = ctx.condition_id
        ckpt = self._hydrated_checkpoints.pop(cid, None)
        if ckpt is None:
            return False
        sm = ctx.sm
        up_sh = float(ckpt.get("up_shares") or 0.0)
        dn_sh = float(ckpt.get("dn_shares") or 0.0)
        merged_sh = float(ckpt.get("merged_shares") or 0.0)
        total_cost = float(ckpt.get("total_cost") or 0.0)
        total_fees = float(ckpt.get("total_fees") or 0.0)
        maker_fills = int(ckpt.get("maker_fills") or 0)
        taker_fills = int(ckpt.get("taker_fills") or 0)
        flips = int(ckpt.get("flips") or 0)
        tp_cycles = int(ckpt.get("tp_cycles") or 0)
        vwap = ckpt.get("dominant_vwap")
        spot_open = ckpt.get("spot_open")
        side_traded = str(ckpt.get("side_traded") or "")

        sm.up_shares = up_sh
        sm.dn_shares = dn_sh
        sm.merged_shares = merged_sh
        sm.total_fees = total_fees
        sm.maker_fills = maker_fills
        sm.taker_fills = taker_fills
        sm.flips = flips
        if hasattr(sm, "tp_cycles"):
            sm.tp_cycles = tp_cycles

        # Reconstruct up_cost / dn_cost so dominant_vwap & open_inventory_value_usdc match exactly
        est_open_cost = max(0.0, total_cost - merged_sh - total_fees)
        px_up = 0.0
        px_dn = 0.0
        if hasattr(sm, "up_cost") and hasattr(sm, "dn_cost"):
            if up_sh > dn_sh + 1e-6:
                px_up = float(vwap) if vwap is not None and float(vwap) > 0.0 else (
                    est_open_cost / up_sh if up_sh > 1e-9 else 0.5
                )
                sm.up_cost = up_sh * px_up
                sm.dn_cost = max(0.0, est_open_cost - sm.up_cost) if dn_sh > 1e-9 else 0.0
                if dn_sh > 1e-9:
                    px_dn = sm.dn_cost / dn_sh
            elif dn_sh > up_sh + 1e-6:
                px_dn = float(vwap) if vwap is not None and float(vwap) > 0.0 else (
                    est_open_cost / dn_sh if dn_sh > 1e-9 else 0.5
                )
                sm.dn_cost = dn_sh * px_dn
                sm.up_cost = max(0.0, est_open_cost - sm.dn_cost) if up_sh > 1e-9 else 0.0
                if up_sh > 1e-9:
                    px_up = sm.up_cost / up_sh

        if spot_open is not None and float(spot_open) > 0.0:
            sm.set_spot_open(float(spot_open))

        # Prevent double-entry on resumed windows across all strategy state machines
        if up_sh > 1e-6 or dn_sh > 1e-6 or merged_sh > 1e-6:
            for opt_attr, opt_val in (
                ("entries_count", max(1, maker_fills + taker_fills)),
                ("_late_tranche_filled", True),
                ("_early_tranche_filled", True),
                ("_mode_locked", True),
                ("risk_increasing_cost_usdc", total_cost),
            ):
                if hasattr(sm, opt_attr):
                    setattr(sm, opt_attr, opt_val)
            for px_val, px_attrs in (
                (px_up, ("up_max_fill_px", "up_min_fill_px")),
                (px_dn, ("dn_max_fill_px", "dn_min_fill_px")),
            ):
                if px_val > 0.0:
                    for px_attr in px_attrs:
                        if hasattr(sm, px_attr):
                            setattr(sm, px_attr, px_val)
            # B-01: Restore Mode B on mid-window restart when hydrated dominant leg is < 0.50
            dom_px = px_up if up_sh > dn_sh + 1e-6 else (px_dn if dn_sh > up_sh + 1e-6 else 0.0)
            if 0.0 < dom_px < 0.50 - 1e-9:
                for mode_attr, mode_val in (("window_mode", "mode_b"),):
                    if hasattr(sm, mode_attr):
                        setattr(sm, mode_attr, mode_val)
            sm.freeze_sizing()

        if total_cost > 1e-9:
            self._live_window_cost[cid] = total_cost
        if side_traded:
            self._live_window_side[cid] = side_traded

        self.log.info(
            f"[LIVE-RECOVER {self.strategy_id.value}] Hydrated active window {cid[:12]} "
            f"up={up_sh:.2f} dn={dn_sh:.2f} merged={merged_sh:.2f} cost=${total_cost:.2f}"
        )
        return True

    def recover_expired_checkpoints(self, now_ns: int | None = None) -> int:
        """Enqueue Relayer redemptions for checkpoints that expired while the service restarted."""
        if not self._is_live_strategy() or not self._hydrated_checkpoints:
            return 0
        cur_ns = now_ns if now_ns is not None else int(time.time() * 1_000_000_000)
        recovered = 0
        for cid, ckpt in list(self._hydrated_checkpoints.items()):
            win_end_ns = int(ckpt.get("window_end_ns") or 0)
            if win_end_ns > cur_ns:
                continue
            self._hydrated_checkpoints.pop(cid, None)
            up_sh = float(ckpt.get("up_shares") or 0.0)
            dn_sh = float(ckpt.get("dn_shares") or 0.0)
            pend = float(ckpt.get("pending_redeem_usdc") or 0.0)
            est_usdc = max(pend, max(up_sh, dn_sh))
            if est_usdc >= self.params.min_redeem_usdc and self.config.redeem_callback is not None:
                self._pending_redeem_usdc[cid] = (est_usdc, time.monotonic())
                self.config.redeem_callback(cid, est_usdc)
                recovered += 1
                self.log.info(
                    f"[LIVE-RECOVER {self.strategy_id.value}] Enqueued post-restart redeem "
                    f"cid={cid[:12]} est=${est_usdc:.2f}"
                )
            elif self._store is not None:
                self._store.delete_open_position_checkpoint(
                    self._store.dsn,
                    strategy_id=str(self.strategy_id),
                    condition_id=cid,
                )
        return recovered

    def set_on_circuit_breaker_demote_callback(
        self,
        callback: Callable[[str, str], None] | None,
    ) -> None:
        """Register callback invoked after a live circuit breaker hot-demotes this strategy."""
        self._on_circuit_breaker_demote_fn = callback

    @staticmethod
    def _clear_paused_sizing_for_paper(ctx: _WindowContext) -> None:
        """Clear any paused live dynamic sizing so a flat demoted window keeps trading in paper."""
        sm = ctx.sm
        if (
            sm.up_shares > 1e-9
            or sm.dn_shares > 1e-9
            or sm.active_order is not None
            or sm.maker_fills > 0
            or sm.taker_fills > 0
        ):
            return
        if sm.sizing_decision is not None and sm.sizing_decision.pause_build:
            sm.sizing_decision = None
            sm.sizing_frozen = False

    def _window_has_live_position(self, ctx: _WindowContext) -> bool:
        return (
            ctx.sm.up_shares > self.params.dust_shares
            or ctx.sm.dn_shares > self.params.dust_shares
            or ctx.sm.merged_shares > 0.0
            or ctx.condition_id in self._live_window_cost
        )

    def _demote_to_paper_on_circuit_breaker(
        self,
        ctx: _WindowContext,
        *,
        reason: str,
    ) -> None:
        """Hot-demote a live strategy to Shadow Paper instead of pausing on circuit breaker."""
        if self._demoted_to_paper:
            return
        prev_tier_str = self._risk_tier
        strat_id = str(self.strategy_id)
        self.apply_risk_directive(
            tier="DEMOTED_PAPER",
            allocated_budget_pct=0.0,
            risk_scale=0.0,
            force_min_bet=False,
            demoted_to_paper=True,
            reason=reason,
        )
        self._clear_paused_sizing_for_paper(ctx)
        self.log.warning(
            f"[LIVE-RISK {strat_id}] Circuit breaker tripped ({reason}) -> "
            "hot-demoted to Shadow Paper (0 live orders; strategy continues in paper mode)."
        )
        if self._store is not None:
            try:
                from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier
                from poly_mm.storage import TradeStore

                now_utc = datetime.now(UTC).isoformat()
                # PG note: a DSN string always "exists"; the query itself degrades
                # to {} when PostgreSQL is unreachable.
                prev_states = TradeStore.query_strategy_risk_states(self._store.dsn)
                prev = prev_states.get(strat_id)
                TradeStore.upsert_strategy_risk_state(
                    self._store.dsn,
                    PersistedRiskState(
                        strategy_id=strat_id,
                        tier=RiskTier.DEMOTED_PAPER,
                        allocated_budget_pct=0.0,
                        bet_size_mode=BetSizeMode.PAPER_ONLY,
                        risk_scale=0.0,
                        reason=reason,
                        updated_at_utc=now_utc,
                        demoted_at_utc=now_utc,
                        evaluation_epoch_utc=prev.evaluation_epoch_utc if prev else None,
                        manual_override=None,
                    ),
                )
                TradeStore.record_risk_tier_event(
                    self._store.dsn,
                    strategy_id=strat_id,
                    prev_tier=(
                        prev.tier.value
                        if prev is not None
                        else (prev_tier_str or None)
                    ),
                    new_tier=RiskTier.DEMOTED_PAPER.value,
                    allocated_budget_pct=0.0,
                    bet_size_mode=BetSizeMode.PAPER_ONLY.value,
                    reason=reason,
                    wallet_equity_usdc=self._total_wallet_equity_usdc(),
                    net_pnl=self._live_cumulative_pnl,
                    trades=self._live_wins + self._live_losses,
                )
            except Exception as exc:
                self.log.warning(
                    f"[LIVE-RISK {strat_id}] Failed to persist circuit-breaker demotion: {exc}"
                )
        if self._on_circuit_breaker_demote_fn is not None:
            try:
                self._on_circuit_breaker_demote_fn(strat_id, reason)
            except Exception as exc:
                self.log.warning(
                    f"[LIVE-RISK {strat_id}] Post-demotion portfolio rebalance failed: {exc}"
                )

    def apply_risk_directive(
        self,
        *,
        tier: str,
        allocated_budget_pct: float,
        risk_scale: float = 1.0,
        force_min_bet: bool = False,
        demoted_to_paper: bool = False,
        reason: str = "",
    ) -> None:
        """Apply live portfolio risk-control directive (safe to call on main asyncio thread)."""
        was_demoted = self._demoted_to_paper
        old_pct = self.effective_allocated_budget_pct()
        new_pct = max(0.0, min(1.0, float(allocated_budget_pct)))
        self._risk_tier = str(tier)
        self._risk_reason = str(reason)
        self._dynamic_budget_pct_override = new_pct
        self._risk_scale_override = max(0.0, min(1.5, float(risk_scale)))
        self._force_min_bet_override = bool(force_min_bet)
        is_eliminated = str(tier).upper() == "ELIMINATED"
        self._demoted_to_paper = False if is_eliminated else bool(demoted_to_paper)
        if is_eliminated:
            self.set_draining(True)

        # Proportionally scale per-strategy HWM when portfolio allocator resizes pool share
        # (e.g. PROFIT 10.3% -> SMALL_LOSS 6.0%) so intentional allocation cuts never masquerade
        # as synthetic drawdowns in BankrollTracker.
        if (
            not self._demoted_to_paper
            and old_pct is not None
            and old_pct > 1e-6
            and new_pct > 1e-6
            and abs(new_pct - old_pct) > 1e-6
            and self._bankroll_tracker.peak_equity_usdc is not None
        ):
            ratio = new_pct / old_pct
            self._bankroll_tracker.peak_equity_usdc = round(
                self._bankroll_tracker.peak_equity_usdc * ratio, 6
            )
            if self._bankroll_tracker._last_flat_equity is not None:
                self._bankroll_tracker._last_flat_equity = round(
                    self._bankroll_tracker._last_flat_equity * ratio, 6
                )

        if self._demoted_to_paper and not was_demoted:
            self._hydrate_demoted_paper_stats()
            # Hot-demote: cancel all resting live BUILD orders; leave existing live positions
            # untouched so they finish/merge/redeem naturally, and mark flat windows as paper.
            for cid, ctx in self._windows.items():
                has_live_pos = self._window_has_live_position(ctx)
                ao = ctx.sm.active_order
                if ao is not None and ao.intent == OrderIntent.BUILD:
                    order_cid = ao.client_order_id
                    if order_cid not in self._demoted_shadow_orders:
                        if order_cid in self._unaccepted_cids:
                            self._deferred_emergency_cancels[order_cid] = "risk_demoted_paper"
                        else:
                            self._pending_cancel_cids.add(order_cid)
                            self._cancel_reasons[order_cid] = "risk_demoted_paper"
                            try:
                                self.cancel_order(ClientOrderId(order_cid))
                            except RuntimeError:
                                pass
                if not has_live_pos and ao is None:
                    self._clear_paused_sizing_for_paper(ctx)
                    self._demoted_window_cids.add(cid)
        elif not self._demoted_to_paper and was_demoted:
            # Promoted back from hot-demoted paper to live probation; keep already-active
            # paper windows finishing in paper, while future windows trade live.
            pass

    def _hydrate_demoted_paper_stats(self) -> None:
        """Load persisted PAPER history on first hot-demotion for parity with ShadowPaper."""
        if self._demoted_paper_hydrated:
            return
        self._demoted_paper_hydrated = True
        if self._store is None or not hasattr(self._store, "query_target_stats"):
            return
        try:
            w, lo, pnl = self._store.query_target_stats(
                self._store.dsn,
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                strategy_id=str(self.strategy_id),
                exclude_provisional=True,
            )
            self._demoted_paper_wins += w
            self._demoted_paper_losses += lo
            self._demoted_paper_pnl += pnl
            pw, plo, ppnl = self._store.query_target_stats(
                self._store.dsn,
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                strategy_id=str(self.strategy_id),
                only_provisional=True,
            )
            self._demoted_provisional_wins += pw
            self._demoted_provisional_losses += plo
            self._demoted_provisional_pnl += ppnl
            if hasattr(self._store, "query_target_volume"):
                self._demoted_paper_volume_usdc += self._store.query_target_volume(
                    self._store.dsn,
                    mode="PAPER",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    strategy_id=str(self.strategy_id),
                    exclude_provisional=True,
                )
                self._demoted_provisional_volume_usdc += self._store.query_target_volume(
                    self._store.dsn,
                    mode="PAPER",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    strategy_id=str(self.strategy_id),
                    only_provisional=True,
                )
        except Exception:
            pass

    def _total_wallet_equity_usdc(self) -> float | None:
        """Total live portfolio equity (wallet free + locked + own/sibling open + pending)."""
        wallet_free = self._wallet_free_collateral()
        if wallet_free is None:
            return None
        pair = self._account_balance_pair()
        locked = max(0.0, pair[1] - pair[0]) if pair is not None else 0.0
        open_inv = sum(
            ctx.sm.open_inventory_value_usdc()
            for cid, ctx in self._windows.items()
            if cid not in self._demoted_window_cids
        )
        pending_redeem = self._pending_redeem_total()
        sibling_locked = (
            max(0.0, float(self.config.sibling_locked_collateral_fn()))
            if self.config.sibling_locked_collateral_fn is not None
            else 0.0
        )
        return max(0.0, wallet_free + locked + open_inv + pending_redeem + sibling_locked)

    def effective_allocated_budget_usdc(self) -> float | None:
        """Return this strategy's dynamic or static virtual bankroll budget cap, or None."""
        pct = self.effective_allocated_budget_pct()
        if pct is not None:
            wallet_eq = self._total_wallet_equity_usdc()
            if wallet_eq is not None and wallet_eq > 0.0:
                return wallet_eq * pct
        if self.config.allocated_budget_usdc is not None:
            return float(self.config.allocated_budget_usdc)
        if self.params.allocated_budget_usdc is not None:
            return float(self.params.allocated_budget_usdc)
        return None

    def strategy_available_budget_usdc(self) -> float | None:
        """Return isolated available budget, or None if using shared wallet."""
        pct = self.effective_allocated_budget_pct()
        if pct is not None:
            wallet_eq = self._total_wallet_equity_usdc()
            if wallet_eq is not None:
                return max(0.0, wallet_eq * pct - self.locked_collateral_usdc())
        eff_budget = self.effective_allocated_budget_usdc()
        if eff_budget is None:
            return None
        return max(0.0, eff_budget + self._budget_realized_pnl() - self.locked_collateral_usdc())

    def _sizing_cumulative_pnl(self) -> float:
        """Cumulative realized PnL used for external withdrawal detection (overridable)."""
        if self.effective_allocated_budget_usdc() is not None:
            return self._budget_realized_pnl()
        sibling_pnl = (
            float(self.config.sibling_cumulative_pnl_fn())
            if self.config.sibling_cumulative_pnl_fn is not None
            else 0.0
        )
        return self._live_cumulative_pnl + sibling_pnl

    def locked_collateral_usdc(self) -> float:
        """Open inventory + pending redeems + provisional recycled credit owned by this strategy."""
        open_inv = sum(
            ctx.sm.open_inventory_value_usdc()
            for cid, ctx in self._windows.items()
            if cid not in self._demoted_window_cids
        )
        return open_inv + self._pending_redeem_total() + max(0.0, self._recycled_cash_credit)

    def _tg_strategy_label(self) -> str | None:
        custom = (self.config.strategy_label or "").strip() or (
            self.params.strategy_label or ""
        ).strip()
        return resolve_strategy_label(
            strategy_type=self.params.strategy_type,
            custom_label=custom or None,
        )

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
            not self._is_live_strategy()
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
        sibling_locked = (
            max(0.0, float(self.config.sibling_locked_collateral_fn()))
            if self.config.sibling_locked_collateral_fn is not None
            else 0.0
        )
        pct = self.effective_allocated_budget_pct()
        if pct is not None:
            wallet_eq = self._total_wallet_equity_usdc()
            if wallet_eq is not None:
                pool_eq = max(0.0, wallet_eq * pct)
                avail = max(0.0, pool_eq - self.locked_collateral_usdc())
                return (pool_eq, min(free_cash, avail))
        eff_budget = self.effective_allocated_budget_usdc()
        if eff_budget is not None:
            avail = self.strategy_available_budget_usdc()
            assert avail is not None
            wallet_free_for_eq = (
                pair[0] + self._recycled_cash_credit if pair is not None else free_cash
            )
            wallet_equity = (
                wallet_free_for_eq + locked + open_inv + pending_redeem + sibling_locked
            )
            virtual_equity = max(0.0, eff_budget + self._budget_realized_pnl())
            return (min(wallet_equity, virtual_equity), min(free_cash, avail))
        equity = free_cash + locked + open_inv + pending_redeem + sibling_locked
        return (equity, free_cash)

    def _sizing_peak_equity_usdc(self, current_equity: float) -> float:
        """Return high-water-mark equity for calibrated Kelly + CPPI drawdown braking."""
        peak = self._bankroll_tracker.peak_equity_usdc
        if peak is None or peak < current_equity:
            return current_equity
        return float(peak)

    def _refresh_window_sizing(
        self,
        ctx: _WindowContext,
        ts_ns: int,
    ) -> SizingDecision | None:
        """Refresh per-window dynamic sizing while flat; no-op when disabled or frozen."""
        if not self.params.dynamic_sizing_enabled:
            return None
        if self._demoted_to_paper or ctx.condition_id in self._demoted_window_cids:
            self._clear_paused_sizing_for_paper(ctx)
            return None
        if ctx.sm.sizing_frozen:
            return ctx.sm.sizing_decision
        if self.params.strategy_type == "mtf_sniper":
            if ts_ns < ctx.sm.window_start_ns or ts_ns >= ctx.sm.window_end_ns:
                return None
        else:
            t_rel = (ts_ns - ctx.sm.window_start_ns) / 1e9
            eff_min_open = self.params.min_open_sec
            if self.params.strategy_type == "almach_btc5m" and self.params.almach_btc5m:
                al_cfg = self.params.almach_btc5m
                if "mode_a_start_sec" in al_cfg:
                    eff_min_open = min(eff_min_open, float(al_cfg["mode_a_start_sec"]))
                if al_cfg.get("mode_b_enabled"):
                    eff_min_open = min(
                        eff_min_open,
                        float(al_cfg.get("mode_b_start_sec", 12.0)),
                    )
            if t_rel < eff_min_open - 1e-9 or ts_ns >= ctx.sm.window_end_ns:
                return None
        bal = self._sizing_balances()
        if bal is None:
            return None
        equity_usdc, free_usdc = bal
        is_flat = self._is_flat_across_windows()
        sess = evaluate_session_regime(ts_ns, self.params)
        chop_mult = 1.0
        if self.params.chop_regime_enabled and self._chop_monitor is not None:
            chop_snap = self._chop_monitor.evaluate(self.params)
            if not chop_snap.pause_build and chop_snap.risk_mult > 0.0:
                chop_mult = chop_snap.risk_mult
        decision, rebased = self._bankroll_tracker.evaluate(
            equity_usdc=equity_usdc,
            free_usdc=free_usdc,
            params=self.params,
            sigma_1m_bps=self._vol_estimator.sigma_1m_bps if self._use_binance_feed else None,
            is_flat=is_flat,
            cumulative_pnl=self._sizing_cumulative_pnl(),
            allow_withdrawal_rebase=self._allow_withdrawal_rebase(),
            allow_hwm_update=self._allow_hwm_update(),
            session_risk_mult=sess.risk_mult * chop_mult,
            portfolio_risk_scale=self._risk_scale_override,
            force_min_bet=self._force_min_bet_override,
        )
        if rebased and self._bankroll_tracker.peak_equity_usdc is not None:
            self.log.warning(
                "[LIVE] External withdrawal detected; rebased HWM to "
                f"${self._bankroll_tracker.peak_equity_usdc:.2f}"
            )
        ctx.sm.set_unfrozen_sizing(decision)
        return decision

    def _tg_fills_enabled(self) -> bool:
        if self.config.tg_notify_fills is not None:
            return bool(self.config.tg_notify_fills)
        return bool(self.params.tg_notify_fills)

    def _tg_settlements_enabled(self) -> bool:
        if self.config.tg_notify_settlements is not None:
            return bool(self.config.tg_notify_settlements)
        return bool(self.params.tg_notify_settlements)

    def _tg_circuit_breakers_enabled(self) -> bool:
        if self.config.tg_notify_circuit_breakers is not None:
            return bool(self.config.tg_notify_circuit_breakers)
        return bool(self.params.tg_notify_circuit_breakers)

    def _tg_send(self, text: str) -> None:
        if self._notifier is not None:
            self._notifier.send(text)

    def _tg_send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> None:
        if self._notifier is not None:
            self._notifier.send_throttled(key, text, min_interval_sec=min_interval_sec)

    def _resolve_window_winner(
        self,
        ctx: _WindowContext,
    ) -> tuple[Outcome | None, str, float | None, float | None]:
        """Resolve an expired window's winning outcome without requiring Binance spot.

        Resolution precedence:
        1. Native Polymarket ``InstrumentClose`` / Gamma resolution (``ctx.resolved_winner``).
        2. Binance Spot TWAP/close vs ``spot_open`` when Binance feed is active and present.
        3. Polymarket last-tick orderbook high-confidence bid (``up_bid >= 0.85`` /
           ``dn_bid >= 0.85``).
        4. Polymarket last-tick orderbook relative bid / mid fallback.
        5. ``(None, "unresolved", spot_open, spot_close)`` if no market data is available.
        """
        sm = ctx.sm
        spot_open: float | None = getattr(sm, "spot_open", None)
        spot_close: float | None = None
        if self._use_binance_feed:
            if self.params.twap_window_sec > 0.0:
                spot_close = self._spot_twap.twap(
                    end_ms=sm.window_end_ns // 1_000_000,
                    window_sec=self.params.twap_window_sec,
                )
            if spot_close is None:
                spot_close = self._last_spot_mid

        if ctx.resolved_winner is not None:
            return (ctx.resolved_winner, "instrument_close", spot_open, spot_close)

        # Independent engine-level spot_open drift guard: prevents a buggy strategy from
        # grading its own homework against a stale/corrupted sm.spot_open (> 25 bps drift).
        if (
            spot_open is not None
            and ctx.canonical_spot_open is not None
            and ctx.canonical_spot_open > 0.0
        ):
            drift_bps = (
                abs(spot_open - ctx.canonical_spot_open) / ctx.canonical_spot_open * 10_000.0
            )
            if drift_bps > 25.0:
                self.log.error(
                    f"[SPOT_OPEN_DRIFT_GUARD {self.strategy_id}] "
                    f"cid={ctx.condition_id[:12]} sm.spot_open={spot_open:.2f} drifted "
                    f"{drift_bps:.1f}bps from canonical_spot_open={ctx.canonical_spot_open:.2f} "
                    "— using canonical_spot_open for settlement"
                )
                spot_open = ctx.canonical_spot_open
        elif spot_open is None and ctx.canonical_spot_open is not None:
            spot_open = ctx.canonical_spot_open

        up_bid = ctx.book_up.bid if ctx.book_up is not None else None
        dn_bid = ctx.book_dn.bid if ctx.book_dn is not None else None
        # Unambiguous terminal Polymarket CLOB consensus (>=0.92 vs <=0.08) catches stale spot_open
        terminal_book_winner: Outcome | None = None
        if up_bid is not None and dn_bid is not None:
            if up_bid >= 0.92 and dn_bid <= 0.08:
                terminal_book_winner = "Up"
            elif dn_bid >= 0.92 and up_bid <= 0.08:
                terminal_book_winner = "Down"

        if spot_open is not None and spot_close is not None:
            winner: Outcome = "Up" if spot_close >= spot_open else "Down"
            if terminal_book_winner is not None and terminal_book_winner != winner:
                self.log.error(
                    f"[SETTLEMENT_SPOT_OPEN_CONFLICT {self.strategy_id}] "
                    f"cid={ctx.condition_id[:12]} twap_winner={winner} "
                    f"(spot_open={spot_open:.2f} spot_close={spot_close:.2f}) "
                    f"contradicts terminal CLOB {terminal_book_winner} "
                    f"(up_bid={up_bid:.2f} dn_bid={dn_bid:.2f}) — overriding with CLOB"
                )
                return (terminal_book_winner, "book_bid_override", spot_open, spot_close)
            return (winner, "twap_close", spot_open, spot_close)

        if up_bid is not None and up_bid >= 0.85 and (dn_bid is None or dn_bid <= 0.25):
            return ("Up", "book_bid", spot_open, spot_close)
        if dn_bid is not None and dn_bid >= 0.85 and (up_bid is None or up_bid <= 0.25):
            return ("Down", "book_bid", spot_open, spot_close)

        # Require >= 20c decisive lead for relative book fallback; NEVER tie-break frozen 0.50/0.51
        if ctx.book_up is not None and ctx.book_dn is not None:
            if abs(ctx.book_up.bid - ctx.book_dn.bid) >= 0.20 - 1e-9:
                winner = "Up" if ctx.book_up.bid > ctx.book_dn.bid else "Down"
                return (winner, "book_bid", spot_open, spot_close)

        return (None, "unresolved", spot_open, spot_close)

    def _settle_window(self, ctx: _WindowContext, ts_ns: int) -> None:
        """Settle an expired window's PnL, persistence, TG alert, and redemption enqueue."""
        _ = ts_ns
        sm = ctx.sm
        cid = ctx.condition_id
        if cid in self._demoted_window_cids:
            self._settle_demoted_paper_window(ctx)
            return
        total_cost = self._live_window_cost.pop(cid, 0.0)
        first_side = self._live_window_side.pop(cid, None)

        winner, resolution_source, spot_open, spot_close = self._resolve_window_winner(ctx)

        if self._is_live_strategy() and cid not in self._live_settled_cids:
            self._live_settled_cids.add(cid)
            unmerged_payout = (
                sm.up_shares if winner == "Up" else (sm.dn_shares if winner == "Down" else 0.0)
            )
            payout = sm.merged_shares + unmerged_payout
            net_pnl = payout - total_cost
            on_settled = getattr(sm, "on_window_settled", None)
            if callable(on_settled):
                on_settled(
                    net_pnl=net_pnl,
                    total_cost=total_cost,
                    winner=winner,
                    ts_ns=self._now_ns(),
                )
            if total_cost > 0.0 or sm.maker_fills + sm.taker_fills > 0:
                if net_pnl > 1e-6:
                    self._live_wins += 1
                elif net_pnl < -1e-6:
                    self._live_losses += 1
                self._live_cumulative_pnl += net_pnl
                self._live_epoch_pnl += net_pnl
                side_label = first_side or winner or ""
                if self._tg_settlements_enabled():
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
                            strategy_label=self._tg_strategy_label(),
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
                    spot_open=spot_open,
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
                    strategy_id=str(self.strategy_id),
                    config_fingerprint=self._config_fingerprint,
                    sub_mode=str(getattr(sm, "window_mode", "") or ""),
                )

        def _clear_settled_checkpoint() -> None:
            if self._is_live_strategy() and self._store is not None:
                self._store.delete_open_position_checkpoint(
                    self._store.dsn,
                    strategy_id=str(self.strategy_id),
                    condition_id=cid,
                )

        if self.config.redeem_callback is None:
            _clear_settled_checkpoint()
            return
        pending_m = min(sm.pending_merge_shares, sm.up_shares, sm.dn_shares)
        rem_up = max(0.0, sm.up_shares - pending_m)
        rem_dn = max(0.0, sm.dn_shares - pending_m)
        if rem_up + rem_dn < self.params.dust_shares:
            _clear_settled_checkpoint()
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
            self._checkpoint_window(ctx, pending_redeem_usdc=est_usdc)
            self.config.redeem_callback(cid, est_usdc)
        else:
            _clear_settled_checkpoint()

    def _on_window_expiring(self, ctx: _WindowContext, now_ns: int) -> None:
        """Lifecycle hook called right before an expired window is unsubscribed and pruned."""
        self._settle_window(ctx, now_ns)

    def _prune_expired_windows(self, now_ns: int, *, grace_ns: int = 5_000_000_000) -> None:
        """Unsubscribe and release expired windows to keep 24/7 memory flat."""
        self._prune_pending_instruments(now_ns)
        if now_ns > 0 and self._pending_close_subs:
            close_ttl_ns = 15 * 60 * 1_000_000_000
            stale_close_cids = [
                cid
                for cid, (win_end_ns, _, _) in self._pending_close_subs.items()
                if now_ns >= win_end_ns + close_ttl_ns
            ]
            for cid in stale_close_cids:
                _, up_id, dn_id = self._pending_close_subs.pop(cid)
                self._safe_unsubscribe_instrument_close(up_id)
                self._safe_unsubscribe_instrument_close(dn_id)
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
            if ctx.resolved_winner is not None:
                self._safe_unsubscribe_instrument_close(ctx.up_instrument_id)
                self._safe_unsubscribe_instrument_close(ctx.down_instrument_id)
            else:
                # Keep InstrumentClose subscribed briefly (15m TTL) so delayed Polymarket
                # on-chain resolution events can still arrive and promote twap_close rows.
                self._pending_close_subs[cid] = (
                    sm.window_end_ns,
                    ctx.up_instrument_id,
                    ctx.down_instrument_id,
                )
            self._windows.pop(cid, None)
            self._inst_to_window.pop(ctx.up_instrument_id, None)
            self._inst_to_window.pop(ctx.down_instrument_id, None)
            self._pending_instruments.pop(cid, None)
            self._prune_order_map_for_window(cid)
        if expired and (had_unmerged_expiry or self._pending_redeem_total() > 0.01):
            self._request_live_account_refresh(min_interval_sec=5.0)
        if (
            expired
            and self.params.dynamic_sizing_enabled
            and not self._demoted_to_paper
            and self._is_flat_across_windows()
        ):
            bal = self._sizing_balances()
            if bal is not None:
                self._bankroll_tracker.evaluate(
                    equity_usdc=bal[0],
                    free_usdc=bal[1],
                    params=self.params,
                    sigma_1m_bps=(
                        self._vol_estimator.sigma_1m_bps if self._use_binance_feed else None
                    ),
                    is_flat=True,
                    cumulative_pnl=self._sizing_cumulative_pnl(),
                    allow_withdrawal_rebase=self._allow_withdrawal_rebase(),
                    allow_hwm_update=self._allow_hwm_update(),
                    portfolio_risk_scale=self._risk_scale_override,
                    force_min_bet=self._force_min_bet_override,
                )

    # ------------------------------------------------------------------
    # Lifecycle Hooks
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        """Subscribe to optional spot feed, housekeeping timer, and Polymarket windows."""
        self._stopping = False
        if self._use_binance_feed and self.config.spot_instrument_id is not None:
            self.subscribe_quotes(self.config.spot_instrument_id)
            if (
                self.config.cross_asset_instrument_id is not None
                and self.config.cross_asset_instrument_id != self.config.spot_instrument_id
            ):
                self.subscribe_quotes(self.config.cross_asset_instrument_id)
        self.clock.set_timer(
            name="window_housekeeping",
            interval=timedelta(seconds=5),
        )
        if self.params.strategy_type == "almach_btc5m":
            self.clock.set_timer(
                name="sm_timer",
                interval=timedelta(seconds=1),
            )
        if self._is_live_strategy():
            self.recover_expired_checkpoints()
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
        """Checkpoint open live positions, cancel resting orders, and close store cleanly."""
        self._stopping = True
        if self._is_live_strategy():
            self.checkpoint_open_positions()
        for ctx in self._windows.values():
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)
        if self._is_live_strategy():
            if self._notifier is not None:
                self._notifier.stop(wait_sec=2.0)
            if self._store is not None:
                self._store.close(wait_sec=2.0)

    def on_time_event(self, event: TimeEvent) -> None:
        """Handle native NautilusTrader periodic housekeeping timers."""
        now_ns = self._now_ns(event.ts_event)
        if self._demoted_shadow_orders or self._demoted_shadow_merges:
            self._step_demoted_paper_orders(now_ns)
        if event.name == "sm_timer":
            if not self._stopping:
                for ctx in list(self._windows.values()):
                    if ctx.resolved_winner is not None:
                        continue
                    timer_fn = getattr(ctx.sm, "on_timer", None)
                    if callable(timer_fn):
                        actions = timer_fn(now_ns)
                        if actions:
                            self._execute_actions(ctx, actions, now_ns)
        elif event.name == "window_housekeeping":
            self._prune_expired_windows(now_ns)
            if self._is_live_strategy() and not self._is_flat_across_windows():
                self.checkpoint_open_positions()
        elif event.name == "live_heartbeat":
            self.log.info(self.format_live_heartbeat_line(now_ns))

    def format_live_heartbeat_line(self, now_ns: int) -> str:
        """Build the formatted [LIVE ...] heartbeat string and refresh idle balances."""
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
        sess_prof = (
            evaluate_session_regime(now_ns, self.params)
            if self.params.session_regime_enabled
            else None
        )
        sess_str = f" sess={sess_prof.name}" if sess_prof is not None else ""
        chop_str = ""
        chop_mult = 1.0
        if self._chop_monitor is not None:
            chop_snap = self._chop_monitor.evaluate(self.params)
            chop_str = f" chop={chop_snap.format_heartbeat()}"
            if (
                self.params.chop_regime_enabled
                and not chop_snap.pause_build
                and chop_snap.risk_mult > 0.0
            ):
                chop_mult = chop_snap.risk_mult
        eth_str = ""
        if self._cross_asset_monitor is not None:
            ca = self._cross_asset_monitor.snapshot(now_ns // 1_000_000)
            if ca.ready and self._last_eth_mid is not None:
                eth_str = f" eth={self._last_eth_mid:.2f}({ca.relative_lead_bps('Up'):+.1f}bp)"
            else:
                status = "stale" if ca.stale else "unready"
                eth_px = round(self._last_eth_mid, 2) if self._last_eth_mid else None
                eth_str = f" eth={eth_px}({status})"
        sz_str = ""
        if self.params.dynamic_sizing_enabled and not self._demoted_to_paper:
            dec = self._bankroll_tracker.last_decision
            if dec is None or is_flat:
                bal = self._sizing_balances()
                if bal is not None:
                    dec, _ = self._bankroll_tracker.evaluate(
                        equity_usdc=bal[0],
                        free_usdc=bal[1],
                        params=self.params,
                        sigma_1m_bps=(
                            self._vol_estimator.sigma_1m_bps if self._use_binance_feed else None
                        ),
                        is_flat=is_flat,
                        cumulative_pnl=self._sizing_cumulative_pnl(),
                        allow_withdrawal_rebase=self._allow_withdrawal_rebase(),
                        allow_hwm_update=self._allow_hwm_update(),
                        session_risk_mult=(
                            (sess_prof.risk_mult if sess_prof is not None else 1.0) * chop_mult
                        ),
                        portfolio_risk_scale=self._risk_scale_override,
                        force_min_bet=self._force_min_bet_override,
                    )
            if dec is not None:
                sz_str = f" {dec.format_heartbeat()}"
        feed_str = (
            f"spot={round(self._last_spot_mid, 2) if self._last_spot_mid else None} "
            f"vol={m['sigma_1m_bps']}bp"
            if self._use_binance_feed
            else "feed=poly-native"
        )
        tier_str = ""
        if self._risk_tier is not None:
            pct = self.effective_allocated_budget_pct()
            pct_tag = f"({pct * 100.0:.0f}%)" if pct is not None else ""
            tier_str = f" tier={self._risk_tier}{pct_tag}"
        prefix = "DEMOTED-PAPER" if self._demoted_to_paper else "LIVE"
        return (
            f"[{prefix} {self.params.symbol.upper()} {self.params.interval_mins}m] "
            f"{feed_str} free_pusd={free_str} "
            f"active_win={len(self._windows)} orders={m['orders_submitted']} "
            f"fills={m['maker_fills']}M/{m['taker_fills']}T "
            f"merges={m['merged_shares']:.1f}sh fees=${m['total_fees']:.4f}"
            f"{sess_str}{chop_str}{eth_str}{top_block}{ma_str}{sz_str}{tier_str}"
        )

    def _shift_wl_pnl(
        self,
        *,
        wins_attr: str,
        losses_attr: str,
        pnl_attr: str,
        old_pnl: float,
        new_pnl: float,
        epoch_attr: str | None = None,
    ) -> None:
        """Move one settled outcome from ``old_pnl`` to ``new_pnl`` on a counter bucket."""
        was_win = old_pnl > 1e-6
        was_loss = old_pnl < -1e-6
        is_win = new_pnl > 1e-6
        is_loss = new_pnl < -1e-6
        wins = int(getattr(self, wins_attr))
        losses = int(getattr(self, losses_attr))
        if was_win and not is_win:
            wins = max(0, wins - 1)
        elif not was_win and is_win:
            wins += 1
        if was_loss and not is_loss:
            losses = max(0, losses - 1)
        elif not was_loss and is_loss:
            losses += 1
        setattr(self, wins_attr, wins)
        setattr(self, losses_attr, losses)
        setattr(self, pnl_attr, float(getattr(self, pnl_attr)) + (new_pnl - old_pnl))
        if epoch_attr is not None:
            setattr(self, epoch_attr, float(getattr(self, epoch_attr)) + (new_pnl - old_pnl))

    def _apply_reconciled_settlement(self, mode: str, res: dict[str, Any]) -> None:
        """Apply one reconcile result to the counters that own that mode."""
        old_pnl = float(res["old_net_pnl"])
        new_pnl = float(res["new_net_pnl"])
        old_source = str(res.get("old_source") or "")
        new_source = str(res.get("new_source") or "")
        changed = bool(res.get("changed"))
        promoted = (
            mode == "PAPER"
            and old_source == PROVISIONAL_RESOLUTION_SOURCE
            and new_source != PROVISIONAL_RESOLUTION_SOURCE
        )
        if not changed and not promoted:
            return
        shadow = bool(getattr(self, "_is_paper_strategy", False)) and hasattr(
            self, "_shadow_volume_usdc"
        )
        if mode == "PAPER" and shadow and promoted:
            self._shift_wl_pnl(
                wins_attr="_provisional_wins",
                losses_attr="_provisional_losses",
                pnl_attr="_provisional_pnl",
                old_pnl=old_pnl,
                new_pnl=0.0,
            )
            self._shift_wl_pnl(
                wins_attr="_live_wins",
                losses_attr="_live_losses",
                pnl_attr="_live_cumulative_pnl",
                old_pnl=0.0,
                new_pnl=new_pnl,
                epoch_attr="_live_epoch_pnl",
            )
            cost = float(res.get("total_cost") or 0.0)
            if cost > 0.0:
                self._provisional_volume_usdc = max(0.0, self._provisional_volume_usdc - cost)
                self._shadow_volume_usdc += cost
        elif mode == "PAPER" and self._demoted_to_paper and not shadow:
            if promoted:
                self._shift_wl_pnl(
                    wins_attr="_demoted_provisional_wins",
                    losses_attr="_demoted_provisional_losses",
                    pnl_attr="_demoted_provisional_pnl",
                    old_pnl=old_pnl,
                    new_pnl=0.0,
                )
                self._shift_wl_pnl(
                    wins_attr="_demoted_paper_wins",
                    losses_attr="_demoted_paper_losses",
                    pnl_attr="_demoted_paper_pnl",
                    old_pnl=0.0,
                    new_pnl=new_pnl,
                )
                cost = float(res.get("total_cost") or 0.0)
                if cost > 0.0:
                    self._demoted_provisional_volume_usdc = max(
                        0.0, self._demoted_provisional_volume_usdc - cost
                    )
                    self._demoted_paper_volume_usdc += cost
            elif changed:
                is_still_prov = new_source == PROVISIONAL_RESOLUTION_SOURCE
                self._shift_wl_pnl(
                    wins_attr=(
                        "_demoted_provisional_wins" if is_still_prov else "_demoted_paper_wins"
                    ),
                    losses_attr=(
                        "_demoted_provisional_losses"
                        if is_still_prov
                        else "_demoted_paper_losses"
                    ),
                    pnl_attr=(
                        "_demoted_provisional_pnl" if is_still_prov else "_demoted_paper_pnl"
                    ),
                    old_pnl=old_pnl,
                    new_pnl=new_pnl,
                )
        elif changed:
            self._shift_wl_pnl(
                wins_attr="_live_wins",
                losses_attr="_live_losses",
                pnl_attr="_live_cumulative_pnl",
                old_pnl=old_pnl,
                new_pnl=new_pnl,
                epoch_attr="_live_epoch_pnl",
            )
        self.log.warning(
            f"[ONCHAIN_SETTLEMENT_RECONCILED] mode={mode} cid={str(res.get('row_id'))} "
            f"source {old_source}->{new_source} "
            f"winner {res.get('old_winner')}->{res.get('new_winner')} "
            f"net_pnl {old_pnl:+.2f}->{new_pnl:+.2f} "
            f"confirmed={self._live_cumulative_pnl:+.2f} "
            f"W/L={self._live_wins}/{self._live_losses} "
            f"provisional={self._provisional_pnl:+.2f}"
        )

    def _reconcile_onchain_winner(
        self,
        condition_id: str,
        winner: Outcome,
        *,
        source: str,
    ) -> None:
        """Rewrite a preliminary grade when the Polymarket contract resolves.

        Live rows already sit in the decision counters, so a correction is a delta.
        Shadow-paper ``twap_close`` rows sit in the provisional counters and move
        into the decision counters once the contract confirms them, even when the
        winner does not change.
        """
        ctx = self._windows.get(condition_id)
        if ctx is not None:
            ctx.resolved_winner = winner
        if self._store is None or not hasattr(self._store, "reconcile_live_window_settlement"):
            return
        modes: list[str] = []
        if self._is_live_strategy():
            modes.append("LIVE")
        if getattr(self, "_is_paper_strategy", False) or self._demoted_to_paper:
            modes.append("PAPER")
        if not modes:
            return
        if hasattr(self._store, "flush"):
            try:
                self._store.flush(timeout_sec=1.0)
            except Exception:
                pass
        for mode in modes:
            try:
                res = self._store.reconcile_live_window_settlement(
                    self._store.dsn,
                    strategy_id=str(self.strategy_id),
                    condition_id=condition_id,
                    winner=winner,
                    resolution_source=source,
                    mode=mode,
                )
            except Exception as exc:
                self.log.warning(
                    f"[ONCHAIN_RECONCILE_ERR] mode={mode} cid={condition_id[:12]} err={exc}"
                )
                continue
            if not res:
                continue
            self._apply_reconciled_settlement(mode, res)

    def _effective_dust_ask_floor(self, ctx: _WindowContext) -> float:
        """Return dust-ask guardrail honoring legitimate underdog entry_min_price (>= 0.14)."""
        sm_params = getattr(ctx.sm, "params", None)
        sm_floor = getattr(sm_params, "entry_min_price", None)
        if sm_floor is not None and float(sm_floor) > 0.0:
            return max(0.14, min(self._DUST_ASK_FLOOR, float(sm_floor)))
        cfg_floor = float(getattr(self.params, "entry_min_price", 0.0) or 0.0)
        if cfg_floor > 0.0:
            return max(0.14, min(self._DUST_ASK_FLOOR, cfg_floor))
        return self._DUST_ASK_FLOOR

    def _allows_minimum_trial(
        self, start_ns: int, intent: OrderIntent, shares: float, price: float,
    ) -> bool:
        """Enforce limits after venue rounding and skip windows already open at restart."""
        return self._trial_price_cap is None or (
            intent == OrderIntent.BUILD and shares == 5.0
            and 0.20 <= price <= self._trial_price_cap
            and (not self._is_live_clock() or start_ns >= self._trial_started_ns)
        )

    def _live_taker_blocked_by_dust_ask(self, ctx: _WindowContext, action: PlaceTakerBuy) -> bool:
        """Refuse a live BUY whose visible ask is already a dust print."""
        book = ctx.book_up if action.outcome == "Up" else ctx.book_dn
        if book is None:
            return False
        ask = float(book.ask)
        floor = self._effective_dust_ask_floor(ctx)
        if ask >= floor:
            return False
        ctx.sm._record_blocked("dust_ask")
        self.log.warning(
            f"[DUST_ASK_BLOCKED] cid={ctx.condition_id[:12]} outcome={action.outcome} "
            f"ask={ask:.4f} floor={floor:.4f} limit={float(action.max_price):.4f} "
            f"shares={float(action.shares):.2f}"
        )
        return True

    def on_instrument_close(self, close: InstrumentClose) -> None:
        """Consume native Polymarket resolution events (``resolve_poll_enabled=True``)."""
        mapping = self._inst_to_window.get(close.instrument_id) or self._settled_inst_map.get(
            close.instrument_id
        )
        if mapping is None:
            return
        cond_id, outcome = mapping
        close_px = close.close_price.as_double()
        winner: Outcome = outcome if close_px >= 0.5 else ("Down" if outcome == "Up" else "Up")
        ctx = self._windows.get(cond_id)
        if ctx is not None:
            ctx.resolved_winner = winner
            if close.close_type in (
                InstrumentCloseType.CONTRACT_EXPIRED,
                InstrumentCloseType.SETTLEMENT,
            ):
                ctx.sm.phase = WindowPhase.EXPIRED
                self._safe_cancel_all_orders(ctx.up_instrument_id)
                self._safe_cancel_all_orders(ctx.down_instrument_id)
        if close.close_type in (
            InstrumentCloseType.CONTRACT_EXPIRED,
            InstrumentCloseType.SETTLEMENT,
        ):
            self._reconcile_onchain_winner(
                cond_id,
                winner,
                source="onchain_instrument_close",
            )
            pending_sub = self._pending_close_subs.pop(cond_id, None)
            if pending_sub is not None:
                _, up_id, dn_id = pending_sub
                self._safe_unsubscribe_instrument_close(up_id)
                self._safe_unsubscribe_instrument_close(dn_id)

    def on_position_closed(self, event: PositionClosed) -> None:
        """Reconcile live window results when Nautilus settles an expired binary option."""
        if not self._is_live_strategy():
            return
        # Contract-expiration settlement sets closing_order_id=None and avg_px_close in {0.0, 1.0}
        if event.closing_order_id is not None:
            return
        close_px = float(event.avg_px_close)
        if not (close_px <= 0.01 or close_px >= 0.99):
            return
        mapping = self._inst_to_window.get(event.instrument_id) or self._settled_inst_map.get(
            event.instrument_id
        )
        if mapping is None:
            return
        cond_id, outcome = mapping
        if close_px <= 0.01:
            self._pending_redeem_usdc.pop(cond_id, None)
        winner: Outcome = outcome if close_px >= 0.5 else ("Down" if outcome == "Up" else "Up")
        self._reconcile_onchain_winner(
            cond_id,
            winner,
            source="onchain_position_closed",
        )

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

            # Ignore expired or far-future markets pushed by subscribe_new_markets
            now_ns = self._now_ns()
            self._prune_pending_instruments(now_ns)
            if now_ns > 0:
                if self.params.interval_mins >= 240:
                    max_horizon_ns = min(
                        2 * 86400 * 1_000_000_000,
                        max(3600 * 1_000_000_000, 2 * duration_ns),
                    )
                else:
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

    def _create_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> WindowStateMachine:
        """Factory seam for per-window state machine construction.

        Override or supply ``state_machine_factory`` to plug in a zero-Binance
        pure-orderbook engine (e.g. ``PurePolyStateMachine``) without duplicating
        instrument discovery, order lifecycle, merge/redeem, or settlement wiring.
        """
        if self._state_machine_factory is not None:
            return self._state_machine_factory(
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=self.params,
            )

        if self.params.strategy_type == "pure_poly":
            from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine

            overrides: dict[str, Any] = {
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
            }
            if self.params.pure_poly:
                overrides.update(self.params.pure_poly)
            pure_params = PurePolyParams.for_interval(self.params.interval_mins, **overrides)
            return PurePolyStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=pure_params,
            )

        if self.params.strategy_type == "btc_1h_har_mr":
            from poly_mm.har_mr_1h import Btc1hHarMrParams, Btc1hHarMrStateMachine

            har_overrides: dict[str, Any] = {
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
                "entry_min_price": self.params.entry_min_price,
            }
            if self.params.har_mr_1h:
                har_overrides.update(self.params.har_mr_1h)
            har_params = Btc1hHarMrParams(**har_overrides)
            return Btc1hHarMrStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=har_params,
                tracker=self._har_mr_tracker,
            )

        if self.params.strategy_type == "btc_5m_preopen_mr":
            from poly_mm.preopen_mr_5m import PreOpenMr5mParams, PreOpenMr5mStateMachine

            po_overrides: dict[str, Any] = {
                "symbol": self.params.symbol,
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
            }
            if self.params.preopen_mr_5m:
                po_overrides.update(self.params.preopen_mr_5m)
            po_params = PreOpenMr5mParams(**po_overrides)
            return PreOpenMr5mStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=po_params,
                tracker=self._har_mr_tracker,
                intel_hub=self._intel_hub,
            )

        if self.params.strategy_type == "twap_endgame":
            from poly_mm.twap_endgame import TwapEndgameParams, TwapEndgameStateMachine

            te_overrides: dict[str, Any] = {
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
                "twap_window_sec": self.params.twap_window_sec,
            }
            if self.params.twap_endgame:
                te_overrides.update(self.params.twap_endgame)
            te_params = TwapEndgameParams(**te_overrides)
            return TwapEndgameStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=te_params,
                vol_estimator=self._vol_estimator,
                twap_tracker=self._spot_twap,
            )

        if self.params.strategy_type == "almach_btc5m":
            from poly_mm.almach_btc5m import (
                AlmachBtc5mParams,
                AlmachBtc5mRegimeTracker,
                AlmachBtc5mStateMachine,
            )

            if not hasattr(self, "_almach_regime_tracker"):
                self._almach_regime_tracker = AlmachBtc5mRegimeTracker()
            al_overrides: dict[str, Any] = {
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "min_order_shares": max(
                    1.0, self.params.min_order_shares or self.params.clip_shares
                ),
                "taker_fee_theta": self.params.taker_fee_theta,
                "twap_window_sec": self.params.twap_window_sec,
                "min_merge_shares": self.params.min_merge_shares,
            }
            if self.params.almach_btc5m:
                al_overrides.update(self.params.almach_btc5m)
            al_params = AlmachBtc5mParams(**al_overrides)
            return AlmachBtc5mStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=al_params,
                vol_estimator=self._vol_estimator,
                twap_tracker=self._spot_twap,
                regime_tracker=self._almach_regime_tracker,
                har_tracker=self._har_mr_tracker,
            )

        if self.params.execution_family == "convex_reversal":
            from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine

            dur_sec = max(60.0, float(self.params.interval_mins) * 60.0)
            cr_overrides: dict[str, Any] = {
                "interval_mins": self.params.interval_mins,
                "entry_start_sec": round(0.15 * dur_sec, 2),
                "entry_cutoff_sec": round(0.15 * dur_sec, 2),
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "min_order_shares": max(
                    1.0, self.params.min_order_shares or self.params.clip_shares
                ),
                "taker_fee_theta": self.params.taker_fee_theta,
                "taker_slip_cap": self.params.taker_slip_cap,
                "min_merge_shares": max(1.0, self.params.min_merge_shares),
            }
            if self.params.convex_reversal:
                cr_overrides.update(self.params.convex_reversal)
            cr_params = ConvexReversalParams(**cr_overrides)
            return ConvexReversalStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=cr_params,
                har_tracker=self._har_mr_tracker,
            )

        if self.params.strategy_type == "apex_alpha":
            from poly_mm.apex_alpha import ApexAlphaParams, ApexAlphaStateMachine

            dur_sec = max(60.0, float(self.params.interval_mins) * 60.0)
            ap_overrides: dict[str, Any] = {
                "interval_mins": self.params.interval_mins,
                "entry_start_sec": round(min(45.0, 0.15 * dur_sec), 2),
                "entry_cutoff_sec": round(min(90.0, 0.15 * dur_sec), 2),
                "taker_fee_theta": self.params.taker_fee_theta,
                "taker_slip_cap": self.params.taker_slip_cap,
                "min_order_shares": max(1.0, self.params.min_order_shares or 5.0),
                "default_equity_usdc": self.params.paper_initial_bankroll_usdc,
                "min_merge_shares": max(1.0, self.params.min_merge_shares),
            }
            if self.params.apex_alpha:
                ap_overrides.update(self.params.apex_alpha)
            ap_params = ApexAlphaParams(**ap_overrides)
            return ApexAlphaStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=ap_params,
                har_tracker=self._har_mr_tracker,
            )

        if self.params.strategy_type == "multi_horizon_15m":
            from poly_mm.multi_horizon_15m import (
                MultiHorizon15mParams,
                MultiHorizon15mStateMachine,
            )

            mh_overrides: dict[str, Any] = {
                "interval_mins": self.params.interval_mins,
                "taker_fee_theta": self.params.taker_fee_theta,
                "taker_slip_cap": self.params.taker_slip_cap,
                "min_order_shares": max(1.0, self.params.min_order_shares or 5.0),
                "default_equity_usdc": self.params.paper_initial_bankroll_usdc,
                "min_merge_shares": max(1.0, self.params.min_merge_shares),
            }
            if self.params.multi_horizon_15m:
                mh_overrides.update(self.params.multi_horizon_15m)
            mh_params = MultiHorizon15mParams(**mh_overrides)
            return MultiHorizon15mStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=mh_params,
                har_tracker=self._har_mr_tracker,
                cross_asset_monitor=self._cross_asset_monitor,
            )

        if self.params.strategy_type == "regime_mm":
            from poly_mm.regime_mm import RegimeAdaptiveMMParams, RegimeAdaptiveMMStateMachine

            rg_overrides: dict[str, Any] = {
                "symbol": self.params.symbol,
                "interval_mins": self.params.interval_mins,
                "twap_window_sec": self.params.twap_window_sec,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
                "entry_min_price": self.params.entry_min_price,
                "entry_max_price": self.params.entry_max_price,
                "entry_cutoff_sec": self.params.entry_cutoff_sec,
            }
            if self.params.min_order_shares > 0.0:
                rg_overrides["min_order_shares"] = min(
                    self.params.min_order_shares,
                    self.params.max_net_shares,
                )
            if self.params.regime_mm:
                rg_overrides.update(self.params.regime_mm)
            rg_params = RegimeAdaptiveMMParams.model_validate(rg_overrides)
            return RegimeAdaptiveMMStateMachine(  # type: ignore[return-value]
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=rg_params,
                tracker=self._har_mr_tracker,
                twap_tracker=self._spot_twap,
            )

        if self.params.strategy_type == "mtf_sniper":
            sniper_kwargs: dict[str, Any] = {
                "condition_id": condition_id,
                "window_start_ns": window_start_ns,
                "window_end_ns": window_end_ns,
                "params": self.params,
                "vol_estimator": self._vol_estimator,
                "twap_tracker": self._spot_twap,
                "ma_engine": self._ma_engine,
            }
            sniper_sig = inspect.signature(SniperWindowStateMachine.__init__).parameters
            if "cross_asset_monitor" in sniper_sig:
                sniper_kwargs["cross_asset_monitor"] = self._cross_asset_monitor
            if "chop_monitor" in sniper_sig:
                sniper_kwargs["chop_monitor"] = self._chop_monitor
            return SniperWindowStateMachine(**sniper_kwargs)

        return WindowStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=self.params,
            vol_estimator=self._vol_estimator,
            twap_tracker=self._spot_twap,
            ma_engine=self._ma_engine,
            cross_asset_monitor=self._cross_asset_monitor,
            chop_monitor=self._chop_monitor,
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

        sm = self._create_state_machine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
        )
        now_ns = self._now_ns()
        if (
            self._use_binance_feed
            and self.params.strategy_type != "twap_endgame"
            and now_ns >= window_start_ns
            and self._last_spot_mid is not None
        ):
            anchor: float | None = None
            from_window_start_twap = False
            start_ms = window_start_ns // 1_000_000
            max_lag_sec = float(getattr(self.params, "sniper_max_open_anchor_lag_sec", 60.0))
            max_lag_ms = int(round(max_lag_sec * 1000.0))
            if self.params.twap_window_sec > 0.0:
                anchor = self._spot_twap.twap(
                    end_ms=start_ms,
                    window_sec=self.params.twap_window_sec,
                )
                has_fresh_fn = getattr(self._spot_twap, "has_fresh_sample_near", None)
                if (
                    anchor is not None
                    and anchor > 0.0
                    and callable(has_fresh_fn)
                    and has_fresh_fn(start_ms, max_lag_ms)
                ):
                    from_window_start_twap = True
                elif anchor is None or anchor <= 0.0:
                    anchor = self._spot_twap.twap(window_sec=self.params.twap_window_sec)
            resolved_anchor = (
                anchor if anchor is not None and anchor > 0.0 else self._last_spot_mid
            )
            if (
                isinstance(sm, SniperWindowStateMachine)
                and "clean" in inspect.signature(sm.set_spot_open).parameters
            ):
                lag_sec = max(0.0, (now_ns - window_start_ns) / 1e9)
                clean_anchor = from_window_start_twap or (lag_sec <= max_lag_sec + 1e-9)
                sm.set_spot_open(resolved_anchor, clean=clean_anchor)
            elif (
                self.params.execution_family
                in (
                    "btc_1h_har_mr",
                    "convex_reversal",
                    "regime_mm",
                    "apex_alpha",
                    "multi_horizon_15m",
                )
                and "clean" in inspect.signature(sm.set_spot_open).parameters
            ):
                # Never inject dirty mid-window fallback; rely on exact bar/TWAP seeding
                lag_sec = max(0.0, (now_ns - window_start_ns) / 1e9)
                sm.set_spot_open(resolved_anchor, clean=(lag_sec <= 5.0))
            else:
                sm.set_spot_open(resolved_anchor)
        ctx = _WindowContext(
            condition_id=condition_id,
            up_instrument_id=up_instrument_id,
            down_instrument_id=down_instrument_id,
            sm=sm,
        )
        self._windows[condition_id] = ctx
        self._inst_to_window[up_instrument_id] = (condition_id, "Up")
        self._inst_to_window[down_instrument_id] = (condition_id, "Down")
        self._settled_inst_map[up_instrument_id] = (condition_id, "Up")
        self._settled_inst_map[down_instrument_id] = (condition_id, "Down")
        while len(self._settled_inst_map) > 512:
            self._settled_inst_map.pop(next(iter(self._settled_inst_map)))
        if self._is_live_strategy():
            self._hydrate_window_from_checkpoint(ctx)
            if self._demoted_to_paper and not self._window_has_live_position(ctx):
                self._demoted_window_cids.add(condition_id)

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
            iv = self.params.interval_mins
            if iv >= 1440 and iv % 1440 == 0:
                tf_tag = f"-{iv // 1440}d-"
            elif iv >= 60 and iv % 60 == 0:
                tf_tag = f"-{iv // 60}h-"
            else:
                tf_tag = f"-{iv}m-"
            return tf_tag in slug

        # 1b. Human-readable Polymarket 1h / 1d slugs (prevent leaking 1h/1d into 5m/15m/4h!)
        if slug and "up-or-down-" in slug:
            if not any(slug.startswith(f"{a}-up-or-down-") for a in aliases):
                return False
            if re.search(r"-\d{1,2}(?:am|pm)-et(?:\b|$)", slug):
                return self.params.interval_mins == 60
            if re.search(r"-on-[a-z]+-\d{1,2}(?:\b|$)", slug) or re.search(
                r"-(?:january|february|march|april|may|june|july|august|september|"
                r"october|november|december)-\d{1,2}$",
                slug,
            ):
                return self.params.interval_mins == 1440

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
        if self._demoted_shadow_orders or self._demoted_shadow_merges:
            self._step_demoted_paper_orders(ts_ns)

        if (
            self._use_binance_feed
            and self.config.spot_instrument_id is not None
            and quote.instrument_id == self.config.spot_instrument_id
        ):
            mid = 0.5 * (quote.bid_price.as_double() + quote.ask_price.as_double())
            if mid <= 0.0:
                return
            if self._is_live_clock():
                wall_now_ns = time.time_ns()
                self._last_spot_wall_ns = wall_now_ns
                ref_ts_ns = quote.ts_init if quote.ts_init > 0 else quote.ts_event
                lag_ns = max(
                    ts_ns - ref_ts_ns,
                    ts_ns - quote.ts_event,
                    wall_now_ns - ref_ts_ns,
                )
                self._last_spot_lag_ms = max(0.0, lag_ns / 1_000_000.0)
                has_resting = any(
                    c.sm.active_order is not None for c in self._windows.values()
                )
                min_gap_ns = (
                    self._LIVE_SPOT_THROTTLE_RESTING_NS
                    if has_resting
                    else self._LIVE_SPOT_THROTTLE_IDLE_NS
                )
                if (
                    self._last_spot_dispatch_ns > 0
                    and (ts_ns - self._last_spot_dispatch_ns) < min_gap_ns
                ):
                    self._last_spot_mid = mid
                    return
                self._last_spot_dispatch_ns = ts_ns
            self._update_shared_spot_trackers(mid, ts_ns)
            for ctx in self._windows.values():
                sm = ctx.sm
                if sm.phase == WindowPhase.EXPIRED:
                    continue
                # Latch independent canonical_spot_open once on live window opening
                if (
                    ctx.canonical_spot_open is None
                    and sm.window_start_ns <= ts_ns <= sm.window_start_ns + 10_000_000_000
                ):
                    canon_px: float | None = None
                    if self._trend_distance or self._persistent_v4:
                        end_ms = sm.window_start_ns // 1_000_000
                        weighted, covered = self._spot_twap.interval_stats(end_ms - 60_000, end_ms)
                        if covered >= 60.0:
                            sm.distance_anchor = weighted / covered
                    if self.params.twap_window_sec > 0.0:
                        canon_px = self._spot_twap.twap(
                            end_ms=sm.window_start_ns // 1_000_000,
                            window_sec=self.params.twap_window_sec,
                        )
                    ctx.canonical_spot_open = (
                        float(canon_px) if (canon_px is not None and canon_px > 0.0) else float(mid)
                    )
                # Skip far-future pre-open windows on the spot hot path to cut redundant evals.
                cls_lead_ns = int(
                    max(0.0, float(getattr(self, "PREOPEN_QUOTE_LEAD_SEC", 0.0))) * 1_000_000_000
                )
                spot_preopen_lead_ns = max(
                    cls_lead_ns,
                    120_000_000_000
                    if self.params.strategy_type == "btc_5m_preopen_mr"
                    else 5_000_000_000,
                )
                if (
                    ts_ns + spot_preopen_lead_ns < sm.window_start_ns
                    and sm.active_order is None
                    and sm.up_shares <= 0.0
                    and sm.dn_shares <= 0.0
                ):
                    continue
                # Skip dynamic sizing recomputation while an order is resting on the book
                # so the Binance spot hot path hits Cancel-on-Move with zero extra overhead.
                if (
                    self.params.dynamic_sizing_enabled
                    and not sm.sizing_frozen
                    and sm.active_order is None
                    and ctx.book_up is not None
                    and ctx.book_dn is not None
                ):
                    self._refresh_window_sizing(ctx, ts_ns)
                actions = sm.on_spot_tick(mid, ts_ns, ctx.book_up, ctx.book_dn)
                if actions:
                    self._execute_actions(ctx, actions, ts_ns)
            return

        if (
            self._use_binance_feed
            and self.config.cross_asset_instrument_id is not None
            and quote.instrument_id == self.config.cross_asset_instrument_id
        ):
            mid = 0.5 * (quote.bid_price.as_double() + quote.ask_price.as_double())
            if mid > 0.0:
                self._last_eth_mid = mid
                if self._is_live_clock():
                    if (
                        self._last_eth_dispatch_ns > 0
                        and (ts_ns - self._last_eth_dispatch_ns)
                        < self._LIVE_SPOT_THROTTLE_IDLE_NS
                    ):
                        return
                    self._last_eth_dispatch_ns = ts_ns
                if self._cross_asset_monitor is not None:
                    self._cross_asset_monitor.update_reference(mid, ts_ns // 1_000_000)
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
        prev_top = ctx.book_up if outcome == "Up" else ctx.book_dn
        if outcome == "Up":
            ctx.book_up = top
            ctx.last_up_quote_ns = ts_ns
        else:
            ctx.book_dn = top
            ctx.last_dn_quote_ns = ts_ns
        ctx.last_poly_quote_ns = ts_ns
        if self._is_live_clock():
            wall_now_ns = time.time_ns()
            ctx.last_poly_wall_ns = wall_now_ns
            if quote.ts_init > 0:
                poly_lag_ms = max(
                    0.0,
                    max(ts_ns - quote.ts_init, wall_now_ns - quote.ts_init) / 1_000_000.0,
                )
                ctx.last_poly_lag_ms = poly_lag_ms
                self._last_poly_lag_ms = poly_lag_ms
        if (
            prev_top is None
            or abs(prev_top.bid - top.bid) > 1e-9
            or abs(prev_top.ask - top.ask) > 1e-9
        ):
            ctx.last_poly_price_change_ns = ts_ns

        sm = ctx.sm
        if sm.phase == WindowPhase.EXPIRED:
            return
        # Keep top-of-book warm for future windows, but skip heavy book evaluation & tape
        # until window_start_ns (or pre-open lead) so future windows don't starve loop.
        cls_book_lead_ns = int(
            max(0.0, float(getattr(self, "PREOPEN_QUOTE_LEAD_SEC", 0.0))) * 1_000_000_000
        )
        book_preopen_lead_ns = max(
            cls_book_lead_ns,
            120_000_000_000 if self.params.strategy_type == "btc_5m_preopen_mr" else 0,
        )
        if (
            ts_ns + book_preopen_lead_ns < sm.window_start_ns
            and sm.active_order is None
            and sm.up_shares <= 0.0
            and sm.dn_shares <= 0.0
        ):
            return

        if ctx.book_up is not None and ctx.book_dn is not None:
            if self._is_live_clock() and prev_top is not None:
                same_prices = (
                    abs(prev_top.bid - top.bid) <= 1e-9 and abs(prev_top.ask - top.ask) <= 1e-9
                )
                same_l1 = (
                    same_prices
                    and abs(prev_top.bid_size - top.bid_size) <= 1e-9
                    and abs(prev_top.ask_size - top.ask_size) <= 1e-9
                )
                elapsed_eval_ns = ts_ns - ctx.last_poly_eval_ns
                if same_l1 and elapsed_eval_ns < 250_000_000:
                    self._maybe_record_market_tape(ctx, ts_ns)
                    return
                if (
                    same_prices
                    and sm.active_order is None
                    and elapsed_eval_ns < 100_000_000
                ):
                    record_change = getattr(sm, "record_l1_change", None)
                    if callable(record_change):
                        record_change(ts_ns, ctx.book_up, ctx.book_dn)
                    self._maybe_record_market_tape(ctx, ts_ns)
                    return
            ctx.last_poly_eval_ns = ts_ns
            if self.params.dynamic_sizing_enabled and not sm.sizing_frozen:
                self._refresh_window_sizing(ctx, ts_ns)
            set_bankroll = getattr(sm, "set_bankroll_context", None)
            if callable(set_bankroll):
                bal = self._sizing_balances()
                if bal is not None:
                    eq_usdc, free_usdc = bal
                    set_bankroll(eq_usdc, free_usdc, self._sizing_peak_equity_usdc(eq_usdc))
            if self._intel_hub is not None:
                set_intel = getattr(sm, "set_intel_snapshot", None)
                if callable(set_intel):
                    set_intel(self._intel_hub.snapshot())
            actions = sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)
            self._maybe_record_market_tape(ctx, ts_ns)

    def _live_telemetry_context(
        self,
        ctx: _WindowContext | None,
        ts_ns: int,
    ) -> tuple[
        float | None,
        float | None,
        float | None,
        float | None,
        float | None,
        float | None,
        float | None,
        float | None,
        str,
        Any | None,
    ]:
        up_bid = ctx.book_up.bid if (ctx is not None and ctx.book_up is not None) else None
        up_ask = ctx.book_up.ask if (ctx is not None and ctx.book_up is not None) else None
        dn_bid = ctx.book_dn.bid if (ctx is not None and ctx.book_dn is not None) else None
        dn_ask = ctx.book_dn.ask if (ctx is not None and ctx.book_dn is not None) else None
        p_fair_up = getattr(ctx.sm, "last_p_twap_bs_up", None) if ctx is not None else None
        sigma_1m = self._vol_estimator.sigma_1m_bps if self._use_binance_feed else None
        sess_name = (
            evaluate_session_regime(ts_ns, self.params).name
            if self.params.session_regime_enabled
            else "day"
        )
        ca_snap = (
            self._cross_asset_monitor.snapshot(ts_ns // 1_000_000)
            if self._cross_asset_monitor is not None
            else None
        )
        return (
            self._last_spot_mid,
            self._last_eth_mid,
            up_bid,
            up_ask,
            dn_bid,
            dn_ask,
            p_fair_up,
            sigma_1m,
            sess_name,
            ca_snap,
        )

    def _maybe_record_market_tape(self, ctx: _WindowContext, ts_ns: int) -> None:
        if (
            not self._is_live_strategy()
            or self._store is None
            or not self.params.record_market_tape
            or ctx.book_up is None
            or ctx.book_dn is None
        ):
            return
        if ts_ns < ctx.sm.window_start_ns or ts_ns > ctx.sm.window_end_ns:
            return
        ts_ms = ts_ns // 1_000_000
        last_ms = self._last_tape_ts_ms.get(ctx.condition_id)
        if last_ms is not None and (ts_ms - last_ms) < self.params.record_market_tape_interval_ms:
            return
        self._last_tape_ts_ms[ctx.condition_id] = ts_ms
        (
            btc_mid,
            eth_mid,
            up_bid,
            up_ask,
            dn_bid,
            dn_ask,
            p_fair_up,
            sigma_1m,
            sess_name,
            ca_snap,
        ) = self._live_telemetry_context(ctx, ts_ns)
        eth_ready = bool(ca_snap is not None and ca_snap.ready)
        self._store.record_market_tape(
            ts_ms=ts_ms,
            symbol=self.params.symbol,
            interval_mins=self.params.interval_mins,
            condition_id=ctx.condition_id,
            window_start_sec=ctx.sm.window_start_ns // 1_000_000_000,
            window_end_sec=ctx.sm.window_end_ns // 1_000_000_000,
            t_rel=(ts_ns - ctx.sm.window_start_ns) / 1e9,
            btc_mid=btc_mid,
            eth_mid=eth_mid,
            spot_open=getattr(ctx.sm, "spot_open", None),
            up_bid=up_bid,
            up_ask=up_ask,
            dn_bid=dn_bid,
            dn_ask=dn_ask,
            up_bid_sz=ctx.book_up.bid_size,
            up_ask_sz=ctx.book_up.ask_size,
            dn_bid_sz=ctx.book_dn.bid_size,
            dn_ask_sz=ctx.book_dn.ask_size,
            sigma_1m_bps=sigma_1m,
            p_fair_up=p_fair_up,
            session=sess_name,
            eth_ready=eth_ready,
            btc_ret_60s_bps=ca_snap.primary_ret_bps if eth_ready else None,
            eth_ret_60s_bps=ca_snap.ref_ret_bps if eth_ready else None,
            eth_rel_up_bps=ca_snap.relative_lead_bps("Up") if eth_ready else None,
            phase=ctx.sm.phase.value,
            up_shares=ctx.sm.up_shares,
            dn_shares=ctx.sm.dn_shares,
            strategy_id=str(self.strategy_id),
        )

    def _record_order_event(
        self,
        *,
        ctx: _WindowContext | None,
        condition_id: str,
        order_id: str,
        event_type: str,
        ts_ns: int,
        outcome: str | None = None,
        intent: str | None = None,
        price: float | None = None,
        qty: float | None = None,
        reason: str | None = None,
        latency_ms: float | None = None,
        adverse_inflight: bool = False,
    ) -> None:
        if not self._is_live_strategy() or self._store is None:
            return
        (
            btc_mid,
            eth_mid,
            up_bid,
            up_ask,
            dn_bid,
            dn_ask,
            p_fair_up,
            sigma_1m,
            sess_name,
            ca_snap,
        ) = self._live_telemetry_context(ctx, ts_ns)
        eth_rel_bps: float | None = None
        if ca_snap is not None and ca_snap.ready:
            ref_side: Outcome = "Down" if outcome == "Down" else "Up"
            eth_rel_bps = ca_snap.relative_lead_bps(ref_side)
        self._store.record_order_event(
            ts_ms=ts_ns // 1_000_000,
            symbol=self.params.symbol,
            interval_mins=self.params.interval_mins,
            condition_id=condition_id,
            order_id=order_id,
            event_type=event_type,
            outcome=outcome,
            intent=intent,
            price=price,
            qty=qty,
            reason=reason,
            latency_ms=latency_ms,
            adverse_inflight=adverse_inflight,
            btc_mid=btc_mid,
            eth_mid=eth_mid,
            up_bid=up_bid,
            up_ask=up_ask,
            dn_bid=dn_bid,
            dn_ask=dn_ask,
            p_fair_up=p_fair_up,
            sigma_1m_bps=sigma_1m,
            session=sess_name,
            eth_rel_bps=eth_rel_bps,
            strategy_id=str(self.strategy_id),
        )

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

    def _capture_order_exec_meta(
        self,
        cid: str,
        *,
        ctx: _WindowContext,
        outcome: Outcome,
        limit_price: float,
        ts_ns: int,
    ) -> dict[str, Any]:
        """Snapshot signal-time book, lag, and regime context for post-fill telemetry."""
        book = ctx.book_up if outcome == "Up" else ctx.book_dn
        signal_ask = float(book.ask) if (book is not None and book.ask > 0.0) else None
        book_age_ms = (
            max(0.0, (ts_ns - ctx.last_poly_quote_ns) / 1_000_000.0)
            if ctx.last_poly_quote_ns > 0
            else None
        )
        if book_age_ms is not None and book_age_ms <= 0.0 and ctx.last_poly_lag_ms > 0.0:
            book_age_ms = float(ctx.last_poly_lag_ms)
        spot_lag_ms = float(self._last_spot_lag_ms) if self._use_binance_feed else None
        entry_regime = str(
            getattr(ctx.sm, "entry_regime", None)
            or getattr(ctx.sm, "current_regime", "")
            or ""
        )
        meta: dict[str, Any] = {
            "submit_ts_ns": int(ts_ns),
            "submit_wall_ms": time.time() * 1000.0,
            "signal_ask": signal_ask,
            "limit_price": float(limit_price),
            "book_age_ms": book_age_ms,
            "spot_lag_ms": spot_lag_ms,
            "entry_regime": entry_regime,
        }
        self._order_exec_meta[cid] = meta
        return meta

    @staticmethod
    def _extract_fill_exec_telemetry(
        meta: dict[str, Any] | None,
        *,
        fill_px: float,
        ts_ns: int,
    ) -> dict[str, Any]:
        """Compute fill latency and slippage telemetry from an order's submit snapshot."""
        if meta is None:
            return {
                "signal_ask": None,
                "limit_price": None,
                "slippage_cents": None,
                "submit_to_fill_ms": None,
                "book_age_ms": None,
                "spot_lag_ms": None,
                "entry_regime": "",
            }
        submit_ts_ns = meta.get("submit_ts_ns")
        submit_wall_ms = meta.get("submit_wall_ms")
        if submit_ts_ns is not None and int(submit_ts_ns) > 0 and ts_ns >= int(submit_ts_ns):
            submit_to_fill_ms: float | None = (ts_ns - int(submit_ts_ns)) / 1_000_000.0
        elif submit_wall_ms is not None:
            submit_to_fill_ms = max(0.0, time.time() * 1000.0 - float(submit_wall_ms))
        else:
            submit_to_fill_ms = None
        signal_ask = meta.get("signal_ask")
        slippage_cents = (
            (float(fill_px) - float(signal_ask)) * 100.0
            if signal_ask is not None
            else None
        )
        return {
            "signal_ask": signal_ask,
            "limit_price": meta.get("limit_price"),
            "slippage_cents": slippage_cents,
            "submit_to_fill_ms": submit_to_fill_ms,
            "book_age_ms": meta.get("book_age_ms"),
            "spot_lag_ms": meta.get("spot_lag_ms"),
            "entry_regime": str(meta.get("entry_regime") or ""),
        }

    def _store_record_fill_supported_kwargs(self) -> tuple[bool, frozenset[str]]:
        """Inspect and cache whether ``self._store.record_fill`` accepts exec telemetry kwargs."""
        store = self._store
        if store is None:
            return (False, frozenset())
        fn = getattr(store, "record_fill", None)
        if fn is None:
            return (False, frozenset())
        cache_key = getattr(fn, "__func__", fn)
        cached = self._record_fill_sig_cache
        if cached is not None and cached[0] is cache_key:
            return (cached[1], cached[2])
        try:
            params = inspect.signature(fn).parameters
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            supported = frozenset(k for k in _EXEC_META_KEYS if k in params)
        except (TypeError, ValueError):
            has_varkw = False
            supported = frozenset()
        self._record_fill_sig_cache = (cache_key, has_varkw, supported)
        return (has_varkw, supported)

    def _record_fill_with_exec_meta(
        self,
        *,
        exec_channel: str,
        exec_meta: dict[str, Any] | None,
        ts_ns: int,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        order_id: str,
        outcome: str,
        side: str,
        intent: str,
        liquidity: str,
        qty: float,
        price: float,
        fee: float,
        adverse_inflight: bool,
        spot_mid: float | None,
        strategy_id: str,
        config_fingerprint: str,
        sub_mode: str,
    ) -> bool:
        """Persist a fill to ``self._store``, forwarding supported execution telemetry kwargs."""
        if self._store is None:
            return False
        telemetry = self._extract_fill_exec_telemetry(
            exec_meta,
            fill_px=price,
            ts_ns=ts_ns,
        )
        telemetry["exec_channel"] = exec_channel
        has_varkw, supported = self._store_record_fill_supported_kwargs()
        extra_kwargs = (
            telemetry
            if has_varkw
            else {k: v for k, v in telemetry.items() if k in supported}
        )
        return bool(
            self._store.record_fill(
                mode=mode,
                symbol=symbol,
                interval_mins=interval_mins,
                condition_id=condition_id,
                order_id=order_id,
                outcome=outcome,
                side=side,
                intent=intent,
                liquidity=liquidity,
                qty=qty,
                price=price,
                fee=fee,
                adverse_inflight=adverse_inflight,
                spot_mid=spot_mid,
                strategy_id=strategy_id,
                config_fingerprint=config_fingerprint,
                sub_mode=sub_mode,
                **extra_kwargs,
            )
        )

    def _check_book_hygiene(self, ctx: _WindowContext, ts_ns: int | None = None) -> bool:
        """Enforce unified live/paper Polymarket orderbook hygiene before BUILD submission."""
        eff_ts_ns = ts_ns if ts_ns is not None else (self._now_ns() or ctx.last_poly_quote_ns)
        if (
            self._is_live_clock()
            and self._MAX_BOOK_FROZEN_SEC > 0.0
            and ctx.last_poly_price_change_ns > 0
            and eff_ts_ns > ctx.sm.window_start_ns + 15_000_000_000
            and (eff_ts_ns - ctx.last_poly_price_change_ns) / 1e9 >= self._MAX_BOOK_FROZEN_SEC
        ):
            ctx.sm._record_blocked("stale_frozen_book")
            return False
        if (
            self._is_live_clock()
            and self._REJECT_COMPLEMENT_DESYNC
            and ctx.book_up is not None
            and ctx.book_dn is not None
            and ctx.book_up.bid > 0.0
            and ctx.book_dn.ask > 0.0
            and abs(ctx.book_up.bid + ctx.book_dn.ask - 1.0) >= self._COMPLEMENT_DESYNC_THR - 1e-9
        ):
            ctx.sm._record_blocked("complement_desync")
            return False
        return True

    def _check_build_circuit_breakers(
        self,
        ctx: _WindowContext,
        required_usdc: float,
        ts_ns: int | None = None,
    ) -> bool:
        """Check BUILD-only loss, drawdown, reserve, book hygiene, and free-cash guards.

        Returns True when the BUILD order is allowed to proceed, or False after
        recording the block reason and sending any throttled live TG alert.
        """
        is_live = self._is_live_strategy()
        if self._draining:
            ctx.sm._record_blocked("draining_upgrade")
            return False
        if self._is_live_clock():
            wall_now_ns = time.time_ns()
            spot_lag = self._last_spot_lag_ms if self._use_binance_feed else 0.0
            spot_silence = (
                max(0.0, (wall_now_ns - self._last_spot_wall_ns) / 1_000_000.0)
                if (self._use_binance_feed and self._last_spot_wall_ns > 0)
                else 0.0
            )
            poly_silence = (
                max(0.0, (wall_now_ns - ctx.last_poly_wall_ns) / 1_000_000.0)
                if ctx.last_poly_wall_ns > 0
                else 0.0
            )
            max_lag = max(spot_lag, ctx.last_poly_lag_ms)
            if (
                max_lag > self._MAX_LIVE_QUOTE_LAG_MS
                or spot_silence > self._MAX_LIVE_SPOT_SILENCE_MS
                or poly_silence > self._MAX_LIVE_POLY_SILENCE_MS
            ):
                ctx.sm._record_blocked("event_loop_lag")
                now_ns = self._now_ns()
                if now_ns - self._last_lag_block_log_ns >= 10_000_000_000:
                    self._last_lag_block_log_ns = now_ns
                    self.log.error(
                        f"[EVENT_LOOP_LAG_BLOCK] sid={self.strategy_id} "
                        f"lag={max_lag:.0f}ms (spot={spot_lag:.0f}ms "
                        f"poly={ctx.last_poly_lag_ms:.0f}ms "
                        f"spot_sil={spot_silence:.0f}ms poly_sil={poly_silence:.0f}ms) "
                        f"> {self._MAX_LIVE_QUOTE_LAG_MS:.0f}ms; blocking BUILD order"
                    )
                return False
        if not self._check_book_hygiene(ctx, ts_ns=ts_ns):
            return False
        strat_label = self._tg_strategy_label()
        strat_id = str(self.strategy_id)
        avail_budget = self.strategy_available_budget_usdc()
        if (
            is_live
            and self.params.max_session_loss_usdc > 0.0
            and self._live_epoch_pnl <= -self.params.max_session_loss_usdc
        ):
            ctx.sm._record_blocked("circuit_breaker_loss")
            free_cash = self._free_collateral()
            if avail_budget is not None:
                free_cash = (
                    min(free_cash, avail_budget) if free_cash is not None else avail_budget
                )
            details = [
                f"📊 本轮累计盈亏：{self._live_epoch_pnl:+.2f} USDC "
                f"(上限 -{self.params.max_session_loss_usdc:.2f})",
            ]
            if free_cash is not None:
                details.append(f"💵 可用余额：${free_cash:.2f}")
            demote_on_cb = bool(self.params.demote_to_paper_on_circuit_breaker)
            if demote_on_cb:
                self._demote_to_paper_on_circuit_breaker(
                    ctx,
                    reason=(
                        f"circuit_breaker_loss("
                        f"pnl={self._live_epoch_pnl:+.2f}<=-{self.params.max_session_loss_usdc:.2f})"
                    ),
                )
            if self._tg_circuit_breakers_enabled():
                self._tg_send_throttled(
                    f"circuit_breaker_loss:{strat_id}",
                    format_circuit_breaker_alert(
                        mode="LIVE",
                        time_bj=_bj_time_str(),
                        symbol=self.params.symbol,
                        interval_mins=self.params.interval_mins,
                        reason_title="累计亏损触及硬上限",
                        detail_lines=details,
                        strategy_label=strat_label,
                        strategy_id=strat_id,
                        action_note=(
                            "已自动降级为同进程模拟纸盘继续运行（0实盘下单，已有持仓照常平仓/赎回）"
                            if demote_on_cb
                            else "已暂停新开仓(BUILD)，保留止盈/止损与撤单"
                        ),
                    ),
                    min_interval_sec=1800.0,
                )
            return False

        if self.params.dynamic_sizing_enabled:
            dec = ctx.sm.sizing_decision or self._bankroll_tracker.last_decision
            if dec is not None and dec.pause_build and dec.reason == "dd_stop":
                ctx.sm._record_blocked("circuit_breaker_dd_stop")
                demote_on_cb = bool(is_live and self.params.demote_to_paper_on_circuit_breaker)
                if demote_on_cb:
                    self._demote_to_paper_on_circuit_breaker(
                        ctx,
                        reason=(
                            f"circuit_breaker_dd_stop("
                            f"dd={dec.drawdown_pct * 100.0:.1f}%>="
                            f"{self.params.dynamic_max_drawdown_stop_pct * 100:.0f}%)"
                        ),
                    )
                if is_live and self._tg_circuit_breakers_enabled():
                    self._tg_send_throttled(
                        f"circuit_breaker_dd_stop:{strat_id}",
                        format_circuit_breaker_alert(
                            mode="LIVE",
                            time_bj=_bj_time_str(),
                            symbol=self.params.symbol,
                            interval_mins=self.params.interval_mins,
                            reason_title="动态回撤触及熔断上限",
                            detail_lines=[
                                f"📉 当前权益：${dec.equity_usdc:.2f} / "
                                f"HWM ${dec.peak_equity_usdc:.2f} "
                                f"(DD {dec.drawdown_pct * 100.0:.1f}% >= "
                                f"{self.params.dynamic_max_drawdown_stop_pct * 100:.0f}%)",
                            ],
                            strategy_label=strat_label,
                            strategy_id=strat_id,
                            action_note=(
                                "已自动降级为同进程模拟纸盘继续运行（0实盘下单，已有持仓照常平仓/赎回）"
                                if demote_on_cb
                                else "已暂停新开仓(BUILD)，保留止盈/止损与撤单"
                            ),
                        ),
                        min_interval_sec=1800.0,
                    )
                return False

            eff_floor = (
                dec.eff_min_free_usdc if dec is not None else self.params.min_free_balance_usdc
            )
            bal = self._sizing_balances()
            free_cash = bal[1] if bal is not None else self._free_collateral()
            if avail_budget is not None:
                free_cash = (
                    min(free_cash, avail_budget) if free_cash is not None else avail_budget
                )
            if (dec is not None and dec.pause_build and dec.reason == "below_free_reserve") or (
                eff_floor > 0.0 and free_cash is not None and free_cash < eff_floor - 1e-9
            ):
                ctx.sm._record_blocked("circuit_breaker_balance")
                if is_live and self._tg_circuit_breakers_enabled():
                    shown_free = (
                        free_cash
                        if free_cash is not None
                        else (dec.free_usdc if dec is not None else 0.0)
                    )
                    self._tg_send_throttled(
                        f"circuit_breaker_balance:{strat_id}",
                        format_circuit_breaker_alert(
                            mode="LIVE",
                            time_bj=_bj_time_str(),
                            symbol=self.params.symbol,
                            interval_mins=self.params.interval_mins,
                            reason_title="可用余额低于动态储备底线",
                            detail_lines=[
                                f"💵 可用余额：${shown_free:.2f} (底线 ${eff_floor:.2f})",
                            ],
                            strategy_label=strat_label,
                            strategy_id=strat_id,
                        ),
                        min_interval_sec=1800.0,
                    )
                return False

            if (
                dec is not None
                and dec.pause_build
                and dec.reason == "insufficient_affordable_cash"
            ):
                ctx.sm._record_blocked("insufficient_affordable_cash")
                return False

            if free_cash is not None and free_cash < required_usdc:
                ctx.sm._record_blocked("insufficient_balance")
                return False
        else:
            raw_wallet_free = self._wallet_free_collateral()
            wallet_free = (
                raw_wallet_free if raw_wallet_free is not None else self._free_collateral()
            )
            if (
                is_live
                and self.params.min_free_balance_usdc > 0.0
                and wallet_free is not None
                and wallet_free < self.params.min_free_balance_usdc
            ):
                ctx.sm._record_blocked("circuit_breaker_balance")
                if self._tg_circuit_breakers_enabled():
                    self._tg_send_throttled(
                        f"circuit_breaker_balance:{strat_id}",
                        format_circuit_breaker_alert(
                            mode="LIVE",
                            time_bj=_bj_time_str(),
                            symbol=self.params.symbol,
                            interval_mins=self.params.interval_mins,
                            reason_title="可用余额低于硬底线",
                            detail_lines=[
                                f"💵 可用余额：${wallet_free:.2f} "
                                f"(底线 ${self.params.min_free_balance_usdc:.2f})",
                            ],
                            strategy_label=strat_label,
                            strategy_id=strat_id,
                        ),
                        min_interval_sec=1800.0,
                    )
                return False

            effective_free = wallet_free
            if avail_budget is not None:
                effective_free = (
                    min(wallet_free, avail_budget) if wallet_free is not None else avail_budget
                )
            if effective_free is not None and effective_free < required_usdc:
                ctx.sm._record_blocked("insufficient_balance")
                return False

        return True
    _NON_ADVERSE_CANCEL_REASONS: frozenset[str] = frozenset({"requote", "stale_order"})

    def _is_adverse_inflight_fill(
        self,
        client_order_id: str,
        *,
        fill_price: float | None = None,
        p_fair: float | None = None,
        intent: OrderIntent | None = None,
    ) -> bool:
        """Return True for adverse/risk cancel fills, excluding benign requotes.

        Even if a resting BUILD bid was initially canceling for a benign ``requote``,
        a fill that occurs after ``p_fair`` has already dropped below ``fill_price``
        is classified as adverse in-flight (toxic dump sweep during cancel RTT).
        """
        if client_order_id not in self._pending_cancel_cids:
            return False
        reason = self._cancel_reasons.get(client_order_id)
        if reason not in self._NON_ADVERSE_CANCEL_REASONS:
            return True
        return bool(
            intent == OrderIntent.BUILD
            and fill_price is not None
            and p_fair is not None
            and fill_price > p_fair + 1e-9
        )

    def _execute_actions(self, ctx: _WindowContext, actions: list[Action], ts_ns: int) -> None:
        has_live_risk_reducing = any(
            isinstance(a, (CancelOrder, RequestMerge))
            or (
                isinstance(a, (PlaceMakerBid, PlaceTakerBuy))
                and a.intent != OrderIntent.BUILD
            )
            for a in actions
        )
        if ctx.condition_id in self._demoted_window_cids:
            if not has_live_risk_reducing or not any(
                (
                    isinstance(a, CancelOrder)
                    and a.client_order_id not in self._demoted_shadow_orders
                )
                or (
                    isinstance(a, (PlaceMakerBid, PlaceTakerBuy))
                    and a.intent != OrderIntent.BUILD
                    and not self._demoted_shadow_orders
                    and ctx.sm.up_shares <= self.params.dust_shares
                    and ctx.sm.dn_shares <= self.params.dust_shares
                )
                for a in actions
            ):
                self._execute_demoted_paper_actions(ctx, actions, ts_ns)
                return
        if self._demoted_to_paper:
            has_live_pos = self._window_has_live_position(ctx)
            if not has_live_pos and ctx.sm.active_order is None and not has_live_risk_reducing:
                self._demoted_window_cids.add(ctx.condition_id)
                self._execute_demoted_paper_actions(ctx, actions, ts_ns)
                return
            # Window holds live inventory or carries live risk-reducing exits/cancels:
            # block any new live BUILD while letting live exits/cancels/merges execute cleanly.
            actions = [
                a
                for a in actions
                if not (
                    isinstance(a, (PlaceMakerBid, PlaceTakerBuy))
                    and a.intent == OrderIntent.BUILD
                )
            ]
            if not actions:
                return

        for action in actions:
            if isinstance(action, CancelOrder):
                cid = action.client_order_id
                is_benign_requote = action.reason in self._NON_ADVERSE_CANCEL_REASONS
                if cid in self._unaccepted_cids:
                    if is_benign_requote:
                        # Defer non-emergency repricing until venue OrderAccepted arrives.
                        self._deferred_requote_cids.add(cid)
                        self._deferred_requote_count += 1
                        ctx.sm.clear_pending_cancel(cid)
                    else:
                        # Queue emergency cancel to flush immediately on OrderAccepted so Nautilus
                        # never drops it as "Cannot cancel order that is not open" (zombie order)
                        # and never queues a venue_order_id=None cancel race.
                        self._deferred_emergency_cancels[cid] = action.reason
                        self._pending_cancel_cids.add(cid)
                        self._cancel_reasons[cid] = action.reason
                        self._order_cancel_queued_ts_ms.setdefault(cid, ts_ns // 1_000_000)
                        self._cancel_queued_count += 1
                        self.log.info(
                            f"Queued pre-accept cancel cid={cid} reason={action.reason}"
                        )
                        self._record_order_event(
                            ctx=ctx,
                            condition_id=ctx.condition_id,
                            order_id=cid,
                            event_type="CANCEL_QUEUED",
                            ts_ns=ts_ns,
                            outcome=self._order_outcome_map.get(cid),
                            intent=self._order_to_window[cid][1].value
                            if cid in self._order_to_window
                            else None,
                            reason=action.reason,
                        )
                    continue
                self._pending_cancel_cids.add(cid)
                self._cancel_reasons[cid] = action.reason
                self._order_cancel_ts_ms[cid] = ts_ns // 1_000_000
                self.log.info(f"CancelOrder cid={cid} reason={action.reason}")
                self._record_order_event(
                    ctx=ctx,
                    condition_id=ctx.condition_id,
                    order_id=cid,
                    event_type="CANCEL_SENT",
                    ts_ns=ts_ns,
                    outcome=self._order_outcome_map.get(cid),
                    intent=self._order_to_window[cid][1].value
                    if cid in self._order_to_window
                    else None,
                    reason=action.reason,
                )
                self.cancel_order(ClientOrderId(cid))

            elif isinstance(action, PlaceMakerBid):
                if (
                    self.params.min_order_shares > 0.0
                    and action.size < self.params.min_order_shares - 1e-9
                ):
                    ctx.sm._record_blocked("below_min_order_size")
                    continue
                if action.intent == OrderIntent.BUILD and not self._check_build_circuit_breakers(
                    ctx, action.price * action.size + 0.05, ts_ns=ts_ns
                ):
                    if (
                        self._demoted_to_paper
                        and not self._window_has_live_position(ctx)
                        and ctx.sm.active_order is None
                        and not has_live_risk_reducing
                    ):
                        self._demoted_window_cids.add(ctx.condition_id)
                        self._execute_demoted_paper_actions(ctx, [action], ts_ns)
                    continue

                if action.intent != OrderIntent.SOFT_SL and ts_ns < ctx.reject_backoff_until_ns:
                    ctx.sm._record_blocked("reject_backoff")
                    continue
                inst_id = (
                    ctx.up_instrument_id if action.outcome == "Up" else ctx.down_instrument_id
                )
                submit_price = action.price
                if (
                    action.intent == OrderIntent.BUILD
                    and ctx.consecutive_po_rejects >= 2
                ):
                    tick = self.params.tick_size
                    stepped = round(action.price - tick, 4)
                    if stepped >= tick - 1e-9:
                        submit_price = stepped
                elif (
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
                self._order_submit_ts_ms[cid] = ts_ns // 1_000_000
                self._order_outcome_map[cid] = action.outcome
                self._unaccepted_cids.add(cid)
                self._capture_order_exec_meta(
                    cid,
                    ctx=ctx,
                    outcome=action.outcome,
                    limit_price=px.as_double(),
                    ts_ns=ts_ns,
                )
                ctx.sm.on_order_acked(
                    client_order_id=cid,
                    outcome=action.outcome,
                    price=px.as_double(),
                    size=qty.as_double(),
                    intent=action.intent,
                    ts_ns=ts_ns,
                )
                self._orders_submitted += 1
                self._record_order_event(
                    ctx=ctx,
                    condition_id=ctx.condition_id,
                    order_id=cid,
                    event_type="SUBMIT_MAKER",
                    ts_ns=ts_ns,
                    outcome=action.outcome,
                    intent=action.intent.value,
                    price=px.as_double(),
                    qty=qty.as_double(),
                )
                self.submit_order(order)
                # M-06: Only freeze sizing on actual fill (on_fill), never on resting Maker submit

            elif isinstance(action, PlaceTakerBuy):
                if (
                    self.params.min_order_shares > 0.0
                    and action.shares < self.params.min_order_shares - 1e-9
                ):
                    ctx.sm._record_blocked("below_min_order_size")
                    continue
                eff_taker_px = effective_taker_price(
                    action.max_price, self.params.taker_fee_theta
                )
                if action.intent == OrderIntent.BUILD and not self._check_build_circuit_breakers(
                    ctx, eff_taker_px * action.shares + 0.05, ts_ns=ts_ns
                ):
                    if (
                        self._demoted_to_paper
                        and not self._window_has_live_position(ctx)
                        and ctx.sm.active_order is None
                        and not has_live_risk_reducing
                    ):
                        self._demoted_window_cids.add(ctx.condition_id)
                        self._execute_demoted_paper_actions(ctx, [action], ts_ns)
                    continue
                if action.intent == OrderIntent.BUILD and ts_ns < ctx.reject_backoff_until_ns:
                    ctx.sm._record_blocked("reject_backoff")
                    continue
                if (
                    action.intent in (OrderIntent.HARD_SL, OrderIntent.TP_LOCK)
                    and ts_ns < ctx.taker_sl_backoff_until_ns
                ):
                    ctx.sm._record_blocked("taker_sl_reject_backoff")
                    continue
                if self._is_live_strategy() and self._live_taker_blocked_by_dust_ask(ctx, action):
                    continue
                inst_id = (
                    ctx.up_instrument_id if action.outcome == "Up" else ctx.down_instrument_id
                )
                px = self._make_price(inst_id, action.max_price)
                qty = self._make_qty(inst_id, action.shares)
                v4_lock = (
                    self._persistent_v4 and action.intent == OrderIntent.TP_LOCK
                    and ctx.sm.v4_lock_allowed(action.outcome, qty.as_double(), px.as_double())
                    and (not self._is_live_clock()
                         or ctx.sm.window_start_ns >= self._trial_started_ns)
                )
                if (self._trial_price_cap is not None and not v4_lock
                        and not self._allows_minimum_trial(
                        ctx.sm.window_start_ns, action.intent, qty.as_double(), px.as_double(),
                    )
                ):
                    ctx.sm._record_blocked("minimum_trial_guard")
                    continue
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
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                self._order_submit_ts_ms[cid] = ts_ns // 1_000_000
                self._order_outcome_map[cid] = action.outcome
                self._capture_order_exec_meta(
                    cid,
                    ctx=ctx,
                    outcome=action.outcome,
                    limit_price=px.as_double(),
                    ts_ns=ts_ns,
                )
                ctx.sm.on_taker_submitted(cid, ts_ns, shares=qty.as_double(), intent=action.intent)
                self._orders_submitted += 1
                self._record_order_event(
                    ctx=ctx,
                    condition_id=ctx.condition_id,
                    order_id=cid,
                    event_type="SUBMIT_TAKER",
                    ts_ns=ts_ns,
                    outcome=action.outcome,
                    intent=action.intent.value,
                    price=px.as_double(),
                    qty=qty.as_double(),
                )
                self.submit_order(order)
                if self.params.dynamic_sizing_enabled and action.intent == OrderIntent.BUILD:
                    ctx.sm.freeze_sizing()

            elif isinstance(action, RequestMerge):
                self._handle_merge_request(action.condition_id, action.matched_shares, ts_ns)

    # ------------------------------------------------------------------
    # Hot-Demoted In-Process Shadow Paper Execution (Zero Live Orders)
    # ------------------------------------------------------------------

    def _execute_demoted_paper_actions(
        self,
        ctx: _WindowContext,
        actions: list[Action],
        ts_ns: int,
    ) -> None:
        """Simulate actions locally in PAPER mode for a risk-demoted strategy window."""
        for action in actions:
            if isinstance(action, CancelOrder):
                rec = self._demoted_shadow_orders.get(action.client_order_id)
                if rec is None or rec["cancel_at_ns"] is not None:
                    continue
                rec["cancel_at_ns"] = ts_ns + 120_000_000
                self._pending_cancel_cids.add(action.client_order_id)
            elif isinstance(action, PlaceMakerBid):
                if (
                    self.params.min_order_shares > 0.0
                    and action.size < self.params.min_order_shares - 1e-9
                ):
                    ctx.sm._record_blocked("below_min_order_size")
                    continue
                if action.intent == OrderIntent.BUILD and not self._check_book_hygiene(
                    ctx, ts_ns=ts_ns
                ):
                    continue
                if action.intent != OrderIntent.SOFT_SL and ts_ns < ctx.reject_backoff_until_ns:
                    ctx.sm._record_blocked("reject_backoff")
                    continue
                self._demoted_order_seq += 1
                cid = f"DEMP-{self.strategy_id.value}-{self._demoted_order_seq}"
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                self._order_outcome_map[cid] = action.outcome
                self._capture_order_exec_meta(
                    cid,
                    ctx=ctx,
                    outcome=action.outcome,
                    limit_price=action.price,
                    ts_ns=ts_ns,
                )
                ctx.sm.on_order_acked(
                    client_order_id=cid,
                    outcome=action.outcome,
                    price=action.price,
                    size=action.size,
                    intent=action.intent,
                    ts_ns=ts_ns,
                )
                self._orders_submitted += 1
                self._demoted_shadow_orders[cid] = {
                    "cid": cid,
                    "condition_id": ctx.condition_id,
                    "outcome": action.outcome,
                    "intent": action.intent,
                    "is_taker": False,
                    "limit_price": action.price,
                    "qty": action.size,
                    "ready_ts_ns": ts_ns + 120_000_000,
                    "accepted": False,
                    "cancel_at_ns": None,
                }
            elif isinstance(action, PlaceTakerBuy):
                if (
                    self.params.min_order_shares > 0.0
                    and action.shares < self.params.min_order_shares - 1e-9
                ):
                    ctx.sm._record_blocked("below_min_order_size")
                    continue
                if action.intent == OrderIntent.BUILD and not self._check_book_hygiene(
                    ctx, ts_ns=ts_ns
                ):
                    continue
                if action.intent == OrderIntent.BUILD and ts_ns < ctx.reject_backoff_until_ns:
                    ctx.sm._record_blocked("reject_backoff")
                    continue
                self._demoted_order_seq += 1
                cid = f"DEMP-{self.strategy_id.value}-{self._demoted_order_seq}"
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                self._order_outcome_map[cid] = action.outcome
                self._capture_order_exec_meta(
                    cid,
                    ctx=ctx,
                    outcome=action.outcome,
                    limit_price=action.max_price,
                    ts_ns=ts_ns,
                )
                ctx.sm.on_taker_submitted(cid, ts_ns, shares=action.shares, intent=action.intent)
                self._orders_submitted += 1
                ready_ts_ns = ts_ns + 400_000_000
                self._demoted_shadow_orders[cid] = {
                    "cid": cid,
                    "condition_id": ctx.condition_id,
                    "outcome": action.outcome,
                    "intent": action.intent,
                    "is_taker": True,
                    "limit_price": action.max_price,
                    "qty": action.shares,
                    "ready_ts_ns": ready_ts_ns,
                    "submit_poly_quote_ns": ctx.last_poly_quote_ns,
                    "max_fresh_wait_ts_ns": ready_ts_ns + 1_500_000_000,
                    "accepted": False,
                    "cancel_at_ns": None,
                }
            elif isinstance(action, RequestMerge):
                self._demoted_shadow_merges.append(
                    (
                        action.condition_id,
                        action.matched_shares,
                        ts_ns + int(self.params.merge_poll_sec * 1_000_000_000),
                    )
                )

    def _step_demoted_paper_orders(self, now_ns: int) -> None:
        if now_ns <= 0:
            return
        if self._demoted_shadow_merges:
            still: list[tuple[str, float, int]] = []
            for cond_id, m_sh, confirm_ns in self._demoted_shadow_merges:
                if now_ns >= confirm_ns:
                    ctx = self._windows.get(cond_id)
                    if ctx is not None:
                        actual = min(m_sh, ctx.sm.matched_shares)
                        if actual > 0.0:
                            ctx.sm.on_merge_confirmed(actual)
                else:
                    still.append((cond_id, m_sh, confirm_ns))
            self._demoted_shadow_merges = still

        if not self._demoted_shadow_orders:
            return
        to_remove: list[str] = []
        followup_cids: list[str] = []
        for cid, rec in list(self._demoted_shadow_orders.items()):
            ctx = self._windows.get(rec["condition_id"])
            if ctx is None:
                to_remove.append(cid)
                self._pending_cancel_cids.discard(cid)
                continue
            book = ctx.book_up if rec["outcome"] == "Up" else ctx.book_dn
            if rec["is_taker"]:
                if now_ns < rec["ready_ts_ns"]:
                    continue
                submit_q_ns = int(rec.get("submit_poly_quote_ns", 0) or 0)
                max_wait_ns = int(rec.get("max_fresh_wait_ts_ns", 0) or 0)
                if (
                    submit_q_ns > 0
                    and ctx.last_poly_quote_ns <= submit_q_ns
                    and now_ns < max_wait_ns
                ):
                    continue
                to_remove.append(cid)
                if book is not None and 0.0 < book.ask <= rec["limit_price"] + 1e-9:
                    fill_px = book.ask
                    fee = (
                        rec["qty"]
                        * self.params.taker_fee_theta
                        * fill_px
                        * max(0.0, 1.0 - fill_px)
                    )
                    self._apply_demoted_paper_fill(ctx, rec, fill_px, fee, now_ns, adverse=False)
                    followup_cids.append(ctx.condition_id)
                else:
                    if hasattr(ctx.sm, "on_order_rejected"):
                        ctx.sm.on_order_rejected(
                            client_order_id=cid,
                            reason="demoted_paper_fak_no_match",
                            ts_ns=now_ns,
                            intent=rec["intent"],
                        )
                    else:
                        ctx.sm.on_order_canceled(cid)
                    if rec["intent"] == OrderIntent.BUILD:
                        idx = min(
                            ctx.consecutive_build_fak_rejects,
                            len(self._BUILD_FAK_BACKOFF_MS) - 1,
                        )
                        ctx.consecutive_build_fak_rejects += 1
                        backoff_ns = int(self._BUILD_FAK_BACKOFF_MS[idx]) * 1_000_000
                        ctx.reject_backoff_until_ns = max(
                            ctx.reject_backoff_until_ns,
                            now_ns + backoff_ns,
                        )
                continue
            if not rec["accepted"] and now_ns >= rec["ready_ts_ns"]:
                if book is not None and 0.0 < book.ask <= rec["limit_price"] + 1e-9:
                    to_remove.append(cid)
                    self._pending_cancel_cids.discard(cid)
                    if hasattr(ctx.sm, "on_order_rejected"):
                        ctx.sm.on_order_rejected(
                            client_order_id=cid,
                            reason="demoted_post_only_crossed",
                            ts_ns=now_ns,
                            intent=rec["intent"],
                        )
                    else:
                        ctx.sm.on_order_canceled(cid)
                    continue
                rec["accepted"] = True
                ctx.sm.on_order_venue_accepted(cid, now_ns)
            in_cancel_race = rec["cancel_at_ns"] is not None
            fill_thr = (
                rec["limit_price"] + 1e-9
                if in_cancel_race
                else rec["limit_price"] - self.params.tick_size + 1e-9
            )
            if rec["accepted"] and book is not None and 0.0 < book.ask <= fill_thr:
                adverse = in_cancel_race
                to_remove.append(cid)
                self._pending_cancel_cids.discard(cid)
                self._apply_demoted_paper_fill(
                    ctx, rec, rec["limit_price"], 0.0, now_ns, adverse=adverse
                )
                followup_cids.append(ctx.condition_id)
                continue
            if rec["cancel_at_ns"] is not None and now_ns >= rec["cancel_at_ns"]:
                to_remove.append(cid)
                self._pending_cancel_cids.discard(cid)
                ctx.sm.on_order_canceled(cid)

        for cid in to_remove:
            self._demoted_shadow_orders.pop(cid, None)
            self._order_exec_meta.pop(cid, None)

        for cond_id in dict.fromkeys(followup_cids):
            ctx = self._windows.get(cond_id)
            if ctx is not None:
                merge_act = ctx.sm.check_merge(now_ns)
                if merge_act is not None:
                    self._execute_demoted_paper_actions(ctx, [merge_act], now_ns)

    def _apply_demoted_paper_fill(
        self,
        ctx: _WindowContext,
        rec: dict[str, Any],
        fill_px: float,
        fee: float,
        ts_ns: int,
        *,
        adverse: bool,
    ) -> None:
        cid = rec["cid"]
        exec_meta = self._order_exec_meta.pop(cid, None)
        ctx.consecutive_po_rejects = 0
        ctx.consecutive_tp_min_size_rejects = 0
        ctx.consecutive_taker_sl_rejects = 0
        ctx.consecutive_build_fak_rejects = 0
        ctx.taker_sl_backoff_until_ns = 0
        self._demoted_window_cost[ctx.condition_id] = (
            self._demoted_window_cost.get(ctx.condition_id, 0.0) + rec["qty"] * fill_px + fee
        )
        if ctx.condition_id not in self._demoted_window_side:
            self._demoted_window_side[ctx.condition_id] = rec["outcome"]
        ctx.sm.on_fill(
            outcome=rec["outcome"],
            qty=rec["qty"],
            price=fill_px,
            is_taker=rec["is_taker"],
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=cid,
            intent=rec["intent"],
            order_closed=True,
        )
        if self._store is not None:
            self._record_fill_with_exec_meta(
                exec_channel="DEMOTED_PAPER",
                exec_meta=exec_meta,
                ts_ns=ts_ns,
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                condition_id=ctx.condition_id,
                order_id=cid,
                outcome=rec["outcome"],
                side="BUY",
                intent=rec["intent"].value,
                liquidity="TAKER" if rec["is_taker"] else "MAKER",
                qty=rec["qty"],
                price=fill_px,
                fee=fee,
                adverse_inflight=adverse,
                spot_mid=self._last_spot_mid,
                strategy_id=str(self.strategy_id),
                config_fingerprint=self._config_fingerprint,
                sub_mode=str(getattr(ctx.sm, "window_mode", "") or ""),
            )

    def _settle_demoted_paper_window(self, ctx: _WindowContext) -> None:
        cid = ctx.condition_id
        self._demoted_window_cids.discard(cid)
        if cid in self._demoted_settled_cids:
            return
        self._demoted_settled_cids.add(cid)
        for oid, rec in list(self._demoted_shadow_orders.items()):
            if rec["condition_id"] == cid:
                self._demoted_shadow_orders.pop(oid, None)
                self._pending_cancel_cids.discard(oid)
                self._order_exec_meta.pop(oid, None)
        self._demoted_shadow_merges = [m for m in self._demoted_shadow_merges if m[0] != cid]
        sm = ctx.sm
        total_cost = self._demoted_window_cost.pop(cid, 0.0)
        first_side = self._demoted_window_side.pop(cid, None)
        winner, resolution_source, spot_open, spot_close = self._resolve_window_winner(ctx)
        unmerged_payout = (
            sm.up_shares if winner == "Up" else (sm.dn_shares if winner == "Down" else 0.0)
        )
        payout = sm.merged_shares + unmerged_payout
        net_pnl = payout - total_cost
        on_settled = getattr(sm, "on_window_settled", None)
        if callable(on_settled):
            on_settled(
                net_pnl=net_pnl,
                total_cost=total_cost,
                winner=winner,
                ts_ns=self._now_ns(),
            )
        is_provisional = resolution_source == PROVISIONAL_RESOLUTION_SOURCE
        if total_cost > 0.0 or sm.maker_fills + sm.taker_fills > 0:
            if is_provisional:
                self._demoted_provisional_volume_usdc += total_cost
                if net_pnl > 1e-6:
                    self._demoted_provisional_wins += 1
                elif net_pnl < -1e-6:
                    self._demoted_provisional_losses += 1
                self._demoted_provisional_pnl += net_pnl
            else:
                self._demoted_paper_volume_usdc += total_cost
                if net_pnl > 1e-6:
                    self._demoted_paper_wins += 1
                elif net_pnl < -1e-6:
                    self._demoted_paper_losses += 1
                self._demoted_paper_pnl += net_pnl
        if self._store is not None:
            self._store.record_window_result(
                mode="PAPER",
                symbol=self.params.symbol,
                interval_mins=self.params.interval_mins,
                condition_id=cid,
                winner=winner or "Unknown",
                resolution_source=resolution_source,
                side_traded=first_side or "",
                spot_open=spot_open,
                spot_close=spot_close,
                up_shares=sm.up_shares,
                dn_shares=sm.dn_shares,
                merged_shares=sm.merged_shares,
                total_cost=total_cost,
                total_fees=sm.total_fees,
                payout=payout,
                net_pnl=net_pnl,
                cumulative_pnl=self._demoted_paper_pnl + self._demoted_provisional_pnl,
                maker_fills=sm.maker_fills,
                taker_fills=sm.taker_fills,
                flips=sm.flips,
                strategy_id=str(self.strategy_id),
                config_fingerprint=self._config_fingerprint,
                sub_mode=str(getattr(sm, "window_mode", "") or ""),
            )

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

    def on_order_accepted(self, event: OrderAccepted) -> None:
        """Reset rejection backoff, flush any queued pre-accept cancel, or re-evaluate requotes."""
        cid = event.client_order_id.value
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
            ctx.consecutive_taker_sl_rejects = 0
            ctx.consecutive_build_fak_rejects = 0
            ctx.taker_sl_backoff_until_ns = 0

        acc_ts_ns = self._now_ns(event.ts_event)
        acc_ts_ms = acc_ts_ns // 1_000_000
        if ctx is not None:
            ctx.sm.on_order_venue_accepted(cid, acc_ts_ns)
        sub_ts_ms = self._order_submit_ts_ms.get(cid)
        acc_lat = float(acc_ts_ms - sub_ts_ms) if sub_ts_ms is not None else None
        if acc_lat is not None and acc_lat >= 0.0:
            self._accept_latencies_ms.append(acc_lat)
        if cond_id is not None:
            self._record_order_event(
                ctx=ctx,
                condition_id=cond_id,
                order_id=cid,
                event_type="ACCEPTED",
                ts_ns=acc_ts_ns,
                outcome=self._order_outcome_map.get(cid),
                intent=meta[1].value if meta is not None else None,
                latency_ms=acc_lat,
            )

        if deferred_reason is not None:
            cq_ts_ms = self._order_cancel_queued_ts_ms.pop(cid, None)
            cq_wait_ms = (
                float(max(0, acc_ts_ms - cq_ts_ms)) if cq_ts_ms is not None else None
            )
            if cq_wait_ms is not None:
                self._pre_accept_cancel_waits_ms.append(cq_wait_ms)
            self._pending_cancel_cids.add(cid)
            self._cancel_reasons[cid] = deferred_reason
            self._order_cancel_ts_ms[cid] = acc_ts_ms
            self.log.info(f"Flush pre-accept cancel cid={cid} reason={deferred_reason}")
            if cond_id is not None:
                self._record_order_event(
                    ctx=ctx,
                    condition_id=cond_id,
                    order_id=cid,
                    event_type="CANCEL_SENT",
                    ts_ns=acc_ts_ns,
                    outcome=self._order_outcome_map.get(cid),
                    intent=meta[1].value if meta is not None else None,
                    reason=deferred_reason,
                    latency_ms=cq_wait_ms,
                )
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
            ts_ns = self._now_ns(event.ts_event)
            actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)

    def _cached_order_qty(self, client_order_id: ClientOrderId) -> float | None:
        try:
            order = self.cache.order(client_order_id)
        except Exception:
            return None
        if order is None:
            return None
        qty = getattr(order, "quantity", None)
        if qty is None or not hasattr(qty, "as_double"):
            return None
        return float(qty.as_double())

    def _is_order_closed(self, client_order_id: ClientOrderId) -> bool:
        try:
            order = self.cache.order(client_order_id)
        except RuntimeError:
            return True
        return order is None or order.is_closed

    def on_order_filled(self, event: OrderFilled) -> None:
        """Update window state machine on maker or taker fill and trigger merge if ready."""
        cid = event.client_order_id.value
        # Ignore NautilusTrader synthetic expiration-settlement close fills (EXPIRATION-*)
        if cid.startswith("EXPIRATION-"):
            return
        order_meta = self._order_to_window.get(cid)
        inst_meta = self._inst_to_window.get(event.instrument_id)

        if inst_meta is None:
            return

        cond_id, outcome = inst_meta
        intent = order_meta[1] if order_meta is not None else None
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return

        px_val = event.last_px.as_double()
        p_fair_fill: float | None = None
        last_p_up = getattr(ctx.sm, "last_p_twap_bs_up", None)
        if last_p_up is not None:
            p_fair_fill = last_p_up if outcome == "Up" else 1.0 - last_p_up
        adverse_inflight = self._is_adverse_inflight_fill(
            cid,
            fill_price=px_val,
            p_fair=p_fair_fill,
            intent=intent,
        )

        ctx.consecutive_po_rejects = 0
        ctx.consecutive_tp_min_size_rejects = 0
        ctx.consecutive_taker_sl_rejects = 0
        ctx.consecutive_build_fak_rejects = 0
        ctx.taker_sl_backoff_until_ns = 0

        is_taker = event.liquidity_side == LiquiditySide.TAKER
        fee = event.commission.as_double() if event.commission is not None else 0.0
        ts_ns = self._now_ns(event.ts_event)

        order_closed = self._is_order_closed(event.client_order_id)
        qty_val = event.last_qty.as_double()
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

        ts_ms = ts_ns // 1_000_000
        sub_ts_ms = self._order_submit_ts_ms.get(cid)
        fill_lat = float(ts_ms - sub_ts_ms) if sub_ts_ms is not None else None
        cancel_reason = self._cancel_reasons.get(cid)

        # Clean order tracking once active or in-flight taker order is fully filled
        is_order_done = (
            (ctx.sm.active_order is None or ctx.sm.active_order.client_order_id != cid)
            and getattr(ctx.sm, "_pending_taker_sl_id", None) != cid
        )
        exec_meta = (
            self._order_exec_meta.pop(cid, None)
            if is_order_done
            else self._order_exec_meta.get(cid)
        )
        if is_order_done:
            self._order_to_window.pop(cid, None)
            self._pending_cancel_cids.discard(cid)
            self._cancel_reasons.pop(cid, None)
            self._unaccepted_cids.discard(cid)
            self._deferred_emergency_cancels.pop(cid, None)
            self._deferred_requote_cids.discard(cid)
            self._order_submit_ts_ms.pop(cid, None)
            self._order_cancel_ts_ms.pop(cid, None)
            self._order_cancel_queued_ts_ms.pop(cid, None)
            self._order_outcome_map.pop(cid, None)

        if self._is_live_strategy():
            if px_val < self._DUST_ASK_FLOOR and qty_val > 0.0:
                submitted = self._cached_order_qty(event.client_order_id)
                if submitted is not None and qty_val > 2.0 * submitted:
                    self.log.warning(
                        f"[DUST_FILL] cid={cond_id[:12]} px={px_val:.4f} "
                        f"filled={qty_val:.2f} submitted={submitted:.2f}"
                    )
            self._record_order_event(
                ctx=ctx,
                condition_id=cond_id,
                order_id=cid,
                event_type="FILLED",
                ts_ns=ts_ns,
                outcome=outcome,
                intent=intent.value if intent is not None else "UNKNOWN",
                price=px_val,
                qty=qty_val,
                reason=cancel_reason,
                latency_ms=fill_lat,
                adverse_inflight=adverse_inflight,
            )
            self._live_window_cost[cond_id] = (
                self._live_window_cost.get(cond_id, 0.0) + fill_notional
            )
            self._live_window_side.setdefault(cond_id, outcome)
            if self._store is not None:
                self._record_fill_with_exec_meta(
                    exec_channel="LIVE",
                    exec_meta=exec_meta,
                    ts_ns=ts_ns,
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
                    strategy_id=str(self.strategy_id),
                    config_fingerprint=self._config_fingerprint,
                    sub_mode=str(getattr(ctx.sm, "window_mode", "") or ""),
                )
            if self._tg_fills_enabled():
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
                        strategy_label=self._tg_strategy_label(),
                    )
                )

        if self._is_live_strategy():
            self._checkpoint_window(ctx)
        merge_action = ctx.sm.check_merge(ts_ns)
        if merge_action is not None:
            self._execute_actions(ctx, [merge_action], ts_ns)

    def on_order_pending_cancel(self, event: OrderPendingCancel) -> None:
        """Track native in-flight cancel state for adverse-fill telemetry."""
        self._pending_cancel_cids.add(event.client_order_id.value)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        """Clear canceled order state and immediately re-evaluate if not in cooldown."""
        cid = event.client_order_id.value
        ts_ns = self._now_ns(event.ts_event)
        ts_ms = ts_ns // 1_000_000
        meta = self._order_to_window.get(cid)
        cancel_ts_ms = self._order_cancel_ts_ms.get(cid)
        cancel_reason = self._cancel_reasons.get(cid)
        outcome = self._order_outcome_map.get(cid)
        ctx = self._clear_order_state(cid, event.instrument_id)
        if ctx is not None:
            can_lat = float(ts_ms - cancel_ts_ms) if cancel_ts_ms is not None else None
            if can_lat is not None and can_lat >= 0.0:
                self._cancel_latencies_ms.append(can_lat)
            self._record_order_event(
                ctx=ctx,
                condition_id=ctx.condition_id,
                order_id=cid,
                event_type="CANCELED",
                ts_ns=ts_ns,
                outcome=outcome,
                intent=meta[1].value if meta is not None else None,
                reason=cancel_reason,
                latency_ms=can_lat,
            )
        if (
            ctx is not None
            and not self._stopping
            and ctx.book_up is not None
            and ctx.book_dn is not None
            and ctx.sm.phase not in (WindowPhase.COOLDOWN, WindowPhase.EXPIRED)
        ):
            actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)

    def on_order_rejected(self, event: OrderRejected) -> None:
        """Cleanly clear rejected order (including post-only rejections) and apply backoff."""
        cid = event.client_order_id.value
        now_ns = self._now_ns(event.ts_event)
        now_ms = now_ns // 1_000_000
        order_meta = self._order_to_window.get(cid)
        rejected_intent = order_meta[1] if order_meta is not None else None
        sub_ts_ms = self._order_submit_ts_ms.get(cid)
        outcome = self._order_outcome_map.get(cid)
        if event.due_post_only:
            self._rejected_post_only_count += 1
        ctx = self._clear_order_state(cid, event.instrument_id, notify_sm=False)
        if ctx is None:
            return
        if hasattr(ctx.sm, "on_order_rejected"):
            ctx.sm.on_order_rejected(
                client_order_id=cid,
                reason=event.reason or "",
                ts_ns=now_ns,
                intent=rejected_intent,
            )
        else:
            ctx.sm.on_order_canceled(cid)
        self._record_order_event(
            ctx=ctx,
            condition_id=ctx.condition_id,
            order_id=cid,
            event_type="REJECTED",
            ts_ns=now_ns,
            outcome=outcome,
            intent=rejected_intent.value if rejected_intent is not None else None,
            reason=event.reason,
            latency_ms=float(now_ms - sub_ts_ms) if sub_ts_ms is not None else None,
        )
        reason_lower = (event.reason or "").lower()
        is_fak_no_match = (
            "no orders found to match" in reason_lower
            or "fak" in reason_lower
            or "fok" in reason_lower
            or "ioc" in reason_lower
            or "no_match" in reason_lower
            or "no match" in reason_lower
        )
        if rejected_intent in (OrderIntent.HARD_SL, OrderIntent.TP_LOCK) and is_fak_no_match:
            ctx.consecutive_taker_sl_rejects += 1
            if ctx.consecutive_taker_sl_rejects == 1:
                sl_backoff_ns = 150_000_000
            elif ctx.consecutive_taker_sl_rejects == 2:
                sl_backoff_ns = 300_000_000
            else:
                sl_backoff_ns = 500_000_000
            ctx.taker_sl_backoff_until_ns = max(
                ctx.taker_sl_backoff_until_ns,
                now_ns + sl_backoff_ns,
            )
            return
        if rejected_intent == OrderIntent.BUILD and is_fak_no_match:
            idx = min(
                ctx.consecutive_build_fak_rejects,
                len(self._BUILD_FAK_BACKOFF_MS) - 1,
            )
            ctx.consecutive_build_fak_rejects += 1
            backoff_ns = int(self._BUILD_FAK_BACKOFF_MS[idx]) * 1_000_000
        elif event.due_post_only:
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
        cid = event.client_order_id.value
        ts_ns = self._now_ns(event.ts_event)
        meta = self._order_to_window.get(cid)
        sub_ts_ms = self._order_submit_ts_ms.get(cid)
        outcome = self._order_outcome_map.get(cid)
        ctx = self._clear_order_state(cid, event.instrument_id)
        if ctx is not None:
            self._record_order_event(
                ctx=ctx,
                condition_id=ctx.condition_id,
                order_id=cid,
                event_type="EXPIRED",
                ts_ns=ts_ns,
                outcome=outcome,
                intent=meta[1].value if meta is not None else None,
                latency_ms=float((ts_ns // 1_000_000) - sub_ts_ms)
                if sub_ts_ms is not None
                else None,
            )

    def on_order_denied(self, event: OrderDenied) -> None:
        """Cleanly clear risk-engine denied order."""
        cid = event.client_order_id.value
        ts_ns = self._now_ns(event.ts_event)
        meta = self._order_to_window.get(cid)
        outcome = self._order_outcome_map.get(cid)
        ctx = self._clear_order_state(cid, event.instrument_id)
        if ctx is not None:
            self._record_order_event(
                ctx=ctx,
                condition_id=ctx.condition_id,
                order_id=cid,
                event_type="DENIED",
                ts_ns=ts_ns,
                outcome=outcome,
                intent=meta[1].value if meta is not None else None,
                reason=getattr(event, "reason", None),
            )

    def _clear_order_state(
        self,
        client_order_id: str,
        instrument_id: InstrumentId,
        *,
        notify_sm: bool = True,
    ) -> _WindowContext | None:
        meta = self._order_to_window.pop(client_order_id, None)
        self._pending_cancel_cids.discard(client_order_id)
        self._cancel_reasons.pop(client_order_id, None)
        self._unaccepted_cids.discard(client_order_id)
        self._deferred_emergency_cancels.pop(client_order_id, None)
        self._deferred_requote_cids.discard(client_order_id)
        self._order_submit_ts_ms.pop(client_order_id, None)
        self._order_cancel_ts_ms.pop(client_order_id, None)
        self._order_cancel_queued_ts_ms.pop(client_order_id, None)
        self._order_outcome_map.pop(client_order_id, None)
        self._order_exec_meta.pop(client_order_id, None)
        cond_id = meta[0] if meta is not None else None
        if cond_id is None:
            inst_meta = self._inst_to_window.get(instrument_id)
            if inst_meta is not None:
                cond_id = inst_meta[0]
        if cond_id is None:
            return None
        ctx = self._windows.get(cond_id)
        if ctx is not None and notify_sm:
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
            if self._is_live_strategy() and self._store is not None:
                self._store.record_capital_event(
                    mode="LIVE",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    condition_id=condition_id,
                    event_type="MERGE",
                    amount_usdc=merged_shares,
                    strategy_id=str(self.strategy_id),
                )
        ctx = self._windows.get(condition_id)
        if ctx is not None:
            ctx.sm.on_merge_confirmed(merged_shares)
            self._checkpoint_window(ctx)

    def confirm_redeem(self, condition_id: str, est_usdc: float) -> None:
        """Confirm completed on-chain/relayer redemption and credit recycled cash."""
        self._pending_redeem_usdc.pop(condition_id, None)
        base_free = self._redeem_enqueue_acct_free.pop(condition_id, None)
        if self._is_live_strategy() and self._store is not None:
            self._store.delete_open_position_checkpoint(
                self._store.dsn,
                strategy_id=str(self.strategy_id),
                condition_id=condition_id,
            )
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
            if self._is_live_strategy() and self._store is not None:
                self._store.record_capital_event(
                    mode="LIVE",
                    symbol=self.params.symbol,
                    interval_mins=self.params.interval_mins,
                    condition_id=condition_id,
                    event_type="REDEEM",
                    amount_usdc=est_usdc,
                    strategy_id=str(self.strategy_id),
                )

    def clear_pending_redeem(self, condition_id: str) -> None:
        """Clear provisional pending-redeem bridge after auto-settlement and refresh balance."""
        removed = self._pending_redeem_usdc.pop(condition_id, None)
        self._redeem_enqueue_acct_free.pop(condition_id, None)
        if self._is_live_strategy() and self._store is not None:
            self._store.delete_open_position_checkpoint(
                self._store.dsn,
                strategy_id=str(self.strategy_id),
                condition_id=condition_id,
            )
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
            "blocked_split": self.classify_blocked_reasons(blocked_by_reason),
            "merges_requested": merges_requested,
            "merged_shares": merged_shares,
            "rejected_post_only": self._rejected_post_only_count,
            "execution_latency": {
                "cancel_queued_count": self._cancel_queued_count,
                "deferred_requote_count": self._deferred_requote_count,
                "accept_latency_p50_ms": (
                    round(statistics.median(self._accept_latencies_ms), 2)
                    if self._accept_latencies_ms
                    else None
                ),
                "accept_latency_max_ms": (
                    round(max(self._accept_latencies_ms), 2)
                    if self._accept_latencies_ms
                    else None
                ),
                "cancel_latency_p50_ms": (
                    round(statistics.median(self._cancel_latencies_ms), 2)
                    if self._cancel_latencies_ms
                    else None
                ),
                "cancel_latency_max_ms": (
                    round(max(self._cancel_latencies_ms), 2)
                    if self._cancel_latencies_ms
                    else None
                ),
                "pre_accept_cancel_wait_p50_ms": (
                    round(statistics.median(self._pre_accept_cancel_waits_ms), 2)
                    if self._pre_accept_cancel_waits_ms
                    else None
                ),
                "pre_accept_cancel_wait_max_ms": (
                    round(max(self._pre_accept_cancel_waits_ms), 2)
                    if self._pre_accept_cancel_waits_ms
                    else None
                ),
            },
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
