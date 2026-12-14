"""Tests for base-class execution hygiene, mechanism/strategy split, and 4-channel fill parity."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import ProbabilityPriceFeeModel, StaticLatencyModel
from nautilus_trader.model import (
    AccountType,
    BookType,
    ClientOrderId,
    Currency,
    InstrumentId,
    LiquiditySide,
    Money,
    OmsType,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    TraderId,
)

from poly_mm.backtest import _make_binary_option, _make_spot_instrument
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.paper import PaperBuyOnlyMMStrategy, ShadowPaperBuyOnlyMMStrategy
from poly_mm.pricing import compute_ev_capped_taker_limit
from poly_mm.risk_allocator import RiskTier
from poly_mm.service import ServiceManifest, StrategySlotSpec, build_multi_strategy_runtime
from poly_mm.state_machine import (
    BookTop,
    OrderIntent,
    PlaceTakerBuy,
)
from poly_mm.strategy import (
    MECHANISM_BLOCK_REASONS,
    BuyOnlyFavoriteMMStrategy,
    _WindowContext,
    classify_blocked_reasons,
)

_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000
REPO_ROOT = Path(__file__).resolve().parents[1]


class _TelemetryCaptureStore:
    """Mock TradeStore accepting all 8 new execution telemetry kwargs."""

    def __init__(self) -> None:
        self.fills: list[dict[str, Any]] = []
        self.window_results: list[dict[str, Any]] = []
        self.dsn = None

    def record_fill(
        self,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        order_id: str,
        outcome: str,
        side: str = "BUY",
        intent: str = "BUILD",
        liquidity: str = "MAKER",
        qty: float,
        price: float,
        fee: float = 0.0,
        adverse_inflight: bool = False,
        spot_mid: float | None = None,
        strategy_id: str = "",
        config_fingerprint: str = "",
        sub_mode: str = "",
        signal_ask: float | None = None,
        limit_price: float | None = None,
        slippage_cents: float | None = None,
        submit_to_fill_ms: float | None = None,
        book_age_ms: float | None = None,
        spot_lag_ms: float | None = None,
        entry_regime: str = "",
        exec_channel: str = "",
    ) -> bool:
        self.fills.append(
            {
                "mode": mode,
                "symbol": symbol,
                "interval_mins": interval_mins,
                "condition_id": condition_id,
                "order_id": order_id,
                "outcome": outcome,
                "side": side,
                "intent": intent,
                "liquidity": liquidity,
                "qty": qty,
                "price": price,
                "fee": fee,
                "adverse_inflight": adverse_inflight,
                "spot_mid": spot_mid,
                "strategy_id": strategy_id,
                "config_fingerprint": config_fingerprint,
                "sub_mode": sub_mode,
                "signal_ask": signal_ask,
                "limit_price": limit_price,
                "slippage_cents": slippage_cents,
                "submit_to_fill_ms": submit_to_fill_ms,
                "book_age_ms": book_age_ms,
                "spot_lag_ms": spot_lag_ms,
                "entry_regime": entry_regime,
                "exec_channel": exec_channel,
            }
        )
        return True

    def record_window_result(self, **kwargs: Any) -> bool:
        self.window_results.append(kwargs)
        return True

    def record_capital_event(self, **_kwargs: Any) -> bool:
        return True

    def record_order_event(self, **_kwargs: Any) -> bool:
        return True

    def upsert_open_position_checkpoint(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def delete_open_position_checkpoint(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def query_target_stats(self, *_args: Any, **_kwargs: Any) -> tuple[int, int, float]:
        return (0, 0, 0.0)

    def query_target_volume(self, *_args: Any, **_kwargs: Any) -> float:
        return 0.0

    def query_open_position_checkpoints(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    def close(self, wait_sec: float = 2.0) -> None:
        _ = wait_sec


class _LegacySignatureStore:
    """Mock store WITHOUT the 8 new kwargs (verifies signature-safe fallback)."""

    def __init__(self) -> None:
        self.fills: list[dict[str, Any]] = []
        self.dsn = None

    def record_fill(
        self,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        order_id: str,
        outcome: str,
        side: str = "BUY",
        intent: str = "BUILD",
        liquidity: str = "MAKER",
        qty: float,
        price: float,
        fee: float = 0.0,
        adverse_inflight: bool = False,
        spot_mid: float | None = None,
        strategy_id: str = "",
        config_fingerprint: str = "",
        sub_mode: str = "",
    ) -> bool:
        self.fills.append({"order_id": order_id, "price": price, "mode": mode})
        return True


def _make_base_config(
    *,
    store: Any = None,
    strategy_id: str = "TEST-HYGIENE-01",
    use_binance_feed: bool = False,
    live_realtime_mode: bool = False,
    min_order_shares: float = 5.0,
) -> BuyOnlyMMConfig:
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=5.0,
        max_net_shares=25.0,
        min_order_shares=min_order_shares,
        taker_fee_theta=0.05,
        tick_size=0.01,
    )
    return BuyOnlyMMConfig(
        spot_instrument_id=(
            InstrumentId.from_str("BTCUSDT.BINANCE") if use_binance_feed else None  # type: ignore[arg-type]
        ),
        params=params,
        store=store,
        strategy_id=StrategyId(strategy_id),
        use_binance_feed=use_binance_feed,
        live_realtime_mode=live_realtime_mode,
    )


def _make_ctx(
    strat: BuyOnlyFavoriteMMStrategy,
    *,
    cid: str = "0xhygiene",
    start_ns: int = 1_796_706_000 * _NS_PER_SEC,
    book_up: BookTop | None = None,
    book_dn: BookTop | None = None,
    last_poly_quote_ns: int = 0,
    last_poly_price_change_ns: int = 0,
) -> _WindowContext:
    sm = strat._create_state_machine(
        condition_id=cid,
        window_start_ns=start_ns,
        window_end_ns=start_ns + 300 * _NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id=cid,
        up_instrument_id=InstrumentId.from_str(f"{cid}-UP.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str(f"{cid}-DN.POLYMARKET"),
        sm=sm,
        book_up=book_up,
        book_dn=book_dn,
        last_poly_quote_ns=last_poly_quote_ns,
        last_poly_price_change_ns=last_poly_price_change_ns,
    )
    strat._windows[cid] = ctx
    strat._inst_to_window[ctx.up_instrument_id] = (cid, "Up")
    strat._inst_to_window[ctx.down_instrument_id] = (cid, "Down")
    return ctx


# ======================================================================
# 1. compute_ev_capped_taker_limit
# ======================================================================


def test_compute_ev_capped_taker_limit_boundaries_and_ev_floor() -> None:
    # EV caps slippage before slip_cap / max_price:
    # at 0.56: 0.56 + 0.05*0.56*0.44 = 0.57232 <= 0.58; at 0.57: 0.582255 > 0.58
    lim = compute_ev_capped_taker_limit(
        best_ask=0.55,
        fair_prob=0.60,
        min_ev=0.02,
        slip_cap=0.10,
        max_price=0.95,
        taker_fee_theta=0.05,
    )
    assert lim == pytest.approx(0.56)

    # max_price & 0.99 ceiling respected when EV allows full range
    assert compute_ev_capped_taker_limit(
        best_ask=0.80,
        fair_prob=0.95,
        min_ev=0.01,
        slip_cap=0.05,
        max_price=0.83,
        taker_fee_theta=0.05,
    ) == pytest.approx(0.83)
    assert compute_ev_capped_taker_limit(
        best_ask=0.97,
        fair_prob=0.999,
        min_ev=0.0,
        slip_cap=0.05,
        max_price=1.00,
        taker_fee_theta=0.01,
    ) == pytest.approx(0.99)

    # Zero slip_cap returns best_ask if EV holds
    assert compute_ev_capped_taker_limit(
        best_ask=0.55,
        fair_prob=0.60,
        min_ev=0.01,
        slip_cap=0.0,
        max_price=0.95,
        taker_fee_theta=0.05,
    ) == pytest.approx(0.55)

    # Negative EV at best_ask or best_ask > max_price -> 0.0
    assert compute_ev_capped_taker_limit(
        best_ask=0.60,
        fair_prob=0.59,
        min_ev=0.01,
        slip_cap=0.03,
        max_price=0.95,
        taker_fee_theta=0.05,
    ) == 0.0
    assert compute_ev_capped_taker_limit(
        best_ask=0.86,
        fair_prob=0.95,
        min_ev=0.01,
        slip_cap=0.03,
        max_price=0.85,
        taker_fee_theta=0.05,
    ) == 0.0
    assert compute_ev_capped_taker_limit(
        best_ask=0.0,
        fair_prob=0.80,
        min_ev=0.01,
        slip_cap=0.03,
        max_price=0.95,
        taker_fee_theta=0.05,
    ) == 0.0


# ======================================================================
# 2. Base Book Hygiene (stale_frozen_book & complement_desync)
# ======================================================================


def test_base_hygiene_stale_frozen_book_and_complement_desync_guards() -> None:
    t0 = 1_796_706_000 * _NS_PER_SEC
    cfg = _make_base_config(live_realtime_mode=True)
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)

    # A. last_poly_price_change_ns == 0 must NOT trigger stale_frozen_book (legacy test compat)
    ctx = _make_ctx(
        strat,
        start_ns=t0,
        book_up=BookTop(bid=0.55, ask=0.56, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.44, ask=0.45, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t0 + 40 * _NS_PER_SEC,
        last_poly_price_change_ns=0,
    )
    assert strat._check_build_circuit_breakers(ctx, 3.0, ts_ns=t0 + 40 * _NS_PER_SEC) is True

    # B. Live clock, >15s post-open, and >=30s since last_poly_price_change_ns -> stale_frozen_book
    ctx.last_poly_price_change_ns = t0 + 5 * _NS_PER_SEC
    assert strat._check_build_circuit_breakers(ctx, 3.0, ts_ns=t0 + 35 * _NS_PER_SEC) is False
    assert ctx.sm.blocked_by_reason.get("stale_frozen_book") == 1

    # C. Complement desync: |up.bid + dn.ask - 1.0| >= 0.02 -> complement_desync
    ctx.last_poly_price_change_ns = t0 + 34 * _NS_PER_SEC  # fresh book price change
    ctx.book_up = BookTop(bid=0.55, ask=0.56, bid_size=50.0, ask_size=50.0)
    ctx.book_dn = BookTop(bid=0.41, ask=0.42, bid_size=50.0, ask_size=50.0)  # 0.55+0.42=0.97
    assert strat._check_build_circuit_breakers(ctx, 3.0, ts_ns=t0 + 35 * _NS_PER_SEC) is False
    assert ctx.sm.blocked_by_reason.get("complement_desync") == 1

    # Subclass / instance override works cleanly
    strat._REJECT_COMPLEMENT_DESYNC = False
    assert strat._check_build_circuit_breakers(ctx, 3.0, ts_ns=t0 + 35 * _NS_PER_SEC) is True

    # D. ShadowPaper shares exact same complement_desync & stale_frozen_book guardrails
    shadow = ShadowPaperBuyOnlyMMStrategy(cfg, use_binance_feed=False)
    s_ctx = _make_ctx(
        shadow,
        cid="0xshdw_hyg",
        start_ns=t0,
        book_up=BookTop(bid=0.55, ask=0.56, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.41, ask=0.42, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t0 + 20 * _NS_PER_SEC,
        last_poly_price_change_ns=t0 + 20 * _NS_PER_SEC,
    )
    shadow._execute_actions(
        s_ctx,
        [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.58, intent=OrderIntent.BUILD)],
        t0 + 20 * _NS_PER_SEC,
    )
    assert len(shadow._shadow_orders) == 0
    assert s_ctx.sm.blocked_by_reason.get("complement_desync") == 1


# ======================================================================
# 3. Exponential BUILD FAK Backoff & Fill Reset
# ======================================================================


def test_exponential_build_fak_backoff_and_reset_on_fill() -> None:
    t0 = 1_796_706_000 * _NS_PER_SEC
    cfg = _make_base_config()
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)
    ctx = _make_ctx(strat, start_ns=t0)
    assert strat._BUILD_FAK_BACKOFF_MS == (500, 1000, 2000, 4000, 8000)

    for step, exp_ms in enumerate((500, 1000, 2000, 4000, 8000, 8000), start=1):
        oid = f"FAK-{step}"
        rej_ts = t0 + step * 20 * _NS_PER_SEC
        strat._order_to_window[oid] = (ctx.condition_id, OrderIntent.BUILD)
        strat._order_outcome_map[oid] = "Up"
        ctx.sm.on_taker_submitted(
            oid, rej_ts - 50 * _NS_PER_MS, shares=5.0, intent=OrderIntent.BUILD
        )
        evt = SimpleNamespace(
            client_order_id=ClientOrderId(oid),
            instrument_id=ctx.up_instrument_id,
            reason="no orders found to match",
            due_post_only=False,
            ts_event=rej_ts,
        )
        strat.on_order_rejected(evt)  # type: ignore[arg-type]
        assert ctx.consecutive_build_fak_rejects == step
        assert ctx.reject_backoff_until_ns == rej_ts + exp_ms * _NS_PER_MS

    # Successful fill clears consecutive_build_fak_rejects back to 0
    fill_oid = "FAK-FILL"
    fill_ts = t0 + 200 * _NS_PER_SEC
    strat._order_to_window[fill_oid] = (ctx.condition_id, OrderIntent.BUILD)
    strat._order_outcome_map[fill_oid] = "Up"
    ctx.sm.on_taker_submitted(
        fill_oid, fill_ts - 50 * _NS_PER_MS, shares=5.0, intent=OrderIntent.BUILD
    )
    fill_evt = SimpleNamespace(
        client_order_id=ClientOrderId(fill_oid),
        instrument_id=ctx.up_instrument_id,
        last_px=Price(0.60, 2),
        last_qty=Quantity(5.0, 2),
        commission=Money(0.05, Currency.from_str("USDC")),
        liquidity_side=LiquiditySide.TAKER,
        ts_event=fill_ts,
    )
    strat.on_order_filled(fill_evt)  # type: ignore[arg-type]
    assert ctx.consecutive_build_fak_rejects == 0


# ======================================================================
# 4. classify_blocked_reasons & get_metrics()["blocked_split"]
# ======================================================================


def test_classify_blocked_reasons_and_metrics_blocked_split() -> None:
    expected_mechanism = {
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
    assert expected_mechanism.issubset(MECHANISM_BLOCK_REASONS)

    raw = {
        "stale_frozen_book": 4,
        "complement_desync": 2,
        "dust_ask": 1,
        "overpriced_vs_fair": 11,
        "low_vol_chop_flat": 7,
    }
    split = classify_blocked_reasons(raw)
    assert split == {
        "mechanism": {
            "stale_frozen_book": 4,
            "complement_desync": 2,
            "dust_ask": 1,
        },
        "strategy": {
            "overpriced_vs_fair": 11,
            "low_vol_chop_flat": 7,
        },
    }

    strat = BuyOnlyFavoriteMMStrategy(_make_base_config())
    ctx = _make_ctx(strat)
    ctx.sm._record_blocked("complement_desync")
    ctx.sm._record_blocked("entry_cutoff")
    metrics = strat.get_metrics()
    assert metrics["blocked_split"] == {
        "mechanism": {"complement_desync": 1},
        "strategy": {"entry_cutoff": 1},
    }


# ======================================================================
# 5. Four-Channel Execution Telemetry & Signature-Safe Store Fallback
# ======================================================================


def test_shadow_paper_exec_telemetry_and_markout_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _TelemetryCaptureStore()
    cfg = _make_base_config(store=store, strategy_id="SHDW-TEL-01", use_binance_feed=True)
    shadow = ShadowPaperBuyOnlyMMStrategy(
        cfg,
        maker_latency_ms=100,
        taker_latency_ms=400,
        use_binance_feed=True,
    )
    shadow._last_spot_lag_ms = 12.5
    shadow._last_spot_mid = 95_000.0
    t0 = 1_796_706_000 * _NS_PER_SEC
    t_sub = t0 + 30 * _NS_PER_SEC
    ctx = _make_ctx(
        shadow,
        cid="0xshdw_tel",
        start_ns=t0,
        book_up=BookTop(bid=0.59, ask=0.60, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.40, ask=0.41, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t_sub - 25 * _NS_PER_MS,
        last_poly_price_change_ns=t_sub - 25 * _NS_PER_MS,
    )
    ctx.sm.current_regime = "momentum_trend"  # type: ignore[attr-defined]

    shadow._execute_actions(
        ctx,
        [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.63, intent=OrderIntent.BUILD)],
        t_sub,
    )
    assert len(shadow._shadow_orders) == 1

    # Reprice ask up from 0.60 -> 0.62 by fill time -> +2.0 cents slippage, 450ms latency
    ctx.book_up = BookTop(bid=0.61, ask=0.62, bid_size=50.0, ask_size=50.0)
    fill_ts = t_sub + 450 * _NS_PER_MS
    shadow._step_shadow_orders(fill_ts)

    assert len(store.fills) == 1
    row = store.fills[0]
    assert row["mode"] == "PAPER"
    assert row["exec_channel"] == "SHADOW_PAPER"
    assert row["signal_ask"] == pytest.approx(0.60)
    assert row["limit_price"] == pytest.approx(0.63)
    assert row["price"] == pytest.approx(0.62)
    assert row["slippage_cents"] == pytest.approx(2.0)
    assert row["submit_to_fill_ms"] == pytest.approx(450.0)
    assert row["book_age_ms"] == pytest.approx(25.0)
    assert row["spot_lag_ms"] == pytest.approx(12.5)
    assert row["entry_regime"] == "momentum_trend"

    stats = shadow.get_shadow_markout_stats()
    assert stats["avg_fill_latency_ms"] == pytest.approx(450.0)
    assert stats["avg_slippage_cents"] == pytest.approx(2.0)

    # Legacy store without 8 new kwargs still records cleanly without TypeError
    legacy_store = _LegacySignatureStore()
    shadow_legacy = ShadowPaperBuyOnlyMMStrategy(
        _make_base_config(store=legacy_store, strategy_id="SHDW-LEG-01"),
        taker_latency_ms=100,
        use_binance_feed=False,
    )
    l_ctx = _make_ctx(
        shadow_legacy,
        cid="0xleg",
        start_ns=t0,
        book_up=BookTop(bid=0.59, ask=0.60, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.40, ask=0.41, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t_sub,
    )
    shadow_legacy._execute_actions(
        l_ctx,
        [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.61, intent=OrderIntent.BUILD)],
        t_sub,
    )
    shadow_legacy._step_shadow_orders(t_sub + 150 * _NS_PER_MS)
    assert len(legacy_store.fills) == 1


def test_live_and_demoted_paper_exec_telemetry_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _TelemetryCaptureStore()
    cfg = _make_base_config(store=store, strategy_id="LIVE-TEL-01", use_binance_feed=True)
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    strat._last_spot_lag_ms = 8.0
    t0 = 1_796_706_000 * _NS_PER_SEC
    ctx = _make_ctx(
        strat,
        cid="0xlive_tel",
        start_ns=t0,
        book_up=BookTop(bid=0.69, ask=0.70, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.30, ask=0.31, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t0 + 29_990 * _NS_PER_MS,
    )

    # 1. LIVE channel
    submitted: list[Any] = []
    monkeypatch.setattr(strat, "submit_order", submitted.append)
    monkeypatch.setattr(strat, "_is_order_closed", lambda _cid: True)
    monkeypatch.setattr(strat, "_make_price", lambda _inst, val: Price(val, 2))
    monkeypatch.setattr(strat, "_make_qty", lambda _inst, val: Quantity(val, 2))
    fake_factory = SimpleNamespace(
        limit=lambda **_kw: SimpleNamespace(client_order_id=ClientOrderId("LIVE-ORD-1"))
    )
    monkeypatch.setattr(type(strat), "order_factory", property(lambda _self: fake_factory))

    sub_ts = t0 + 30 * _NS_PER_SEC
    strat._execute_actions(
        ctx,
        [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.72, intent=OrderIntent.BUILD)],
        sub_ts,
    )
    assert len(submitted) == 1
    fill_evt = SimpleNamespace(
        client_order_id=ClientOrderId("LIVE-ORD-1"),
        instrument_id=ctx.up_instrument_id,
        last_px=Price(0.71, 2),
        last_qty=Quantity(5.0, 2),
        commission=Money(0.05, Currency.from_str("USDC")),
        liquidity_side=LiquiditySide.TAKER,
        ts_event=sub_ts + 180 * _NS_PER_MS,
    )
    strat.on_order_filled(fill_evt)  # type: ignore[arg-type]
    assert len(store.fills) == 1
    live_row = store.fills[0]
    assert live_row["mode"] == "LIVE"
    assert live_row["exec_channel"] == "LIVE"
    assert live_row["signal_ask"] == pytest.approx(0.70)
    assert live_row["limit_price"] == pytest.approx(0.72)
    assert live_row["slippage_cents"] == pytest.approx(1.0)
    assert live_row["submit_to_fill_ms"] == pytest.approx(180.0)
    assert live_row["book_age_ms"] == pytest.approx(10.0)
    assert live_row["spot_lag_ms"] == pytest.approx(8.0)

    # 2. DEMOTED_PAPER channel
    ctx2 = _make_ctx(
        strat,
        cid="0xdem_tel",
        start_ns=t0,
        book_up=BookTop(bid=0.69, ask=0.70, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.30, ask=0.31, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t0 + 40 * _NS_PER_SEC,
    )
    strat.apply_risk_directive(
        tier=RiskTier.DEMOTED_PAPER.value,
        allocated_budget_pct=0.0,
        risk_scale=0.0,
        force_min_bet=False,
        demoted_to_paper=True,
        reason="test_demote",
    )
    dem_sub = t0 + 40 * _NS_PER_SEC + 15 * _NS_PER_MS
    strat._execute_actions(
        ctx2,
        [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.72, intent=OrderIntent.BUILD)],
        dem_sub,
    )
    ctx2.last_poly_quote_ns = dem_sub + 410 * _NS_PER_MS
    strat._step_demoted_paper_orders(dem_sub + 420 * _NS_PER_MS)
    assert len(store.fills) == 2
    dem_row = store.fills[1]
    assert dem_row["mode"] == "PAPER"
    assert dem_row["exec_channel"] == "DEMOTED_PAPER"
    assert dem_row["signal_ask"] == pytest.approx(0.70)
    assert dem_row["limit_price"] == pytest.approx(0.72)
    assert dem_row["slippage_cents"] == pytest.approx(0.0)
    assert dem_row["submit_to_fill_ms"] == pytest.approx(420.0)
    assert dem_row["book_age_ms"] == pytest.approx(15.0)


def test_sandbox_paper_exec_telemetry_channel(tmp_path: Path) -> None:
    store = _TelemetryCaptureStore()
    t0 = 1_796_470_000 * _NS_PER_SEC
    t_end = t0 + 300 * _NS_PER_SEC

    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("PAPER-TEL-BT"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    usdc = Currency.from_str("USDC")
    from nautilus_trader.execution import MakerTakerFeeModel

    from poly_mm.backtest import BINANCE_VENUE

    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=ProbabilityPriceFeeModel(Decimal("0"), Decimal("0.05")),
        latency_model=StaticLatencyModel(
            base_latency_nanos=100 * _NS_PER_MS,
            cancel_latency_nanos=100 * _NS_PER_MS,
        ),
    )
    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option("0xSBX", "UP", "Up", t0, t_end, symbol="BTC")
    dn_inst = _make_binary_option("0xSBX", "DN", "Down", t0, t_end, symbol="BTC")
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=25.0,
        max_net_shares=100.0,
        min_open_sec=10.0,
        entry_cutoff_sec=40.0,
        maker_entry_edge=0.02,
        max_fair_overpay=0.00,
        max_delta_cents_per_bp=0.0,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xSBX",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        store=store,
        strategy_id=StrategyId("PAPER-SBX-TEL"),
    )
    strat = PaperBuyOnlyMMStrategy(
        cfg,
        base_latency_ms=100,
        cancel_latency_ms=100,
        data_dir=tmp_path,
        use_binance_feed=True,
    )
    engine.add_strategy(strat)

    def _q(inst_id: InstrumentId, bid: float, ask: float, ts_ns: int) -> QuoteTick:
        return QuoteTick(
            instrument_id=inst_id,
            bid_price=Price(bid, 2),
            ask_price=Price(ask, 2),
            bid_size=Quantity(100.0, 2),
            ask_size=Quantity(100.0, 2),
            ts_event=ts_ns,
            ts_init=ts_ns,
        )

    engine.add_data(
        [
            _q(spot_inst.id, 50_000.0, 50_000.0, t0),
            _q(spot_inst.id, 50_120.0, 50_120.0, t0 + 20 * _NS_PER_SEC),
            _q(up_inst.id, 0.70, 0.72, t0 + 21 * _NS_PER_SEC),
            _q(dn_inst.id, 0.28, 0.30, t0 + 21 * _NS_PER_SEC + 1),
            _q(up_inst.id, 0.70, 0.72, t0 + 21 * _NS_PER_SEC + 500 * _NS_PER_MS),
            _q(up_inst.id, 0.68, 0.70, t0 + 22 * _NS_PER_SEC),
        ]
    )
    engine.run()
    engine.dispose()

    assert len(store.fills) >= 1
    sbx_row = store.fills[0]
    assert sbx_row["mode"] == "PAPER"
    assert sbx_row["exec_channel"] == "SANDBOX_PAPER"
    assert sbx_row["signal_ask"] == pytest.approx(0.72)
    assert sbx_row["limit_price"] is not None
    assert sbx_row["submit_to_fill_ms"] == pytest.approx(1000.0)


def test_service_shadow_paper_latency_and_fresh_quote_wiring() -> None:
    manifest = ServiceManifest(
        service_name="test-hygiene-svc",
        mode="live",
        base_latency_ms=120,
        strategies=[
            StrategySlotSpec(
                id="POLY-PAPER-TEST",
                config=str(REPO_ROOT / "config" / "research" / "btc_5m_regime_mm_paper.json"),
                mode="paper",
                tg_notify_fills=False,
                tg_notify_settlements=False,
                tg_notify_circuit_breakers=False,
            )
        ],
    )
    rt = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        strat = rt.strategies[0]
        assert isinstance(strat, ShadowPaperBuyOnlyMMStrategy)
        assert strat._taker_latency_ns == 400 * _NS_PER_MS
        assert strat._require_fresh_poly_quote_for_taker is True
    finally:
        rt.close()


def test_live_order_events_recorded_when_market_tape_disabled() -> None:
    """LIVE order_events must persist even when high-frequency record_market_tape is False."""
    from types import SimpleNamespace

    recorded: list[dict[str, Any]] = []

    class _CapturingStore(_TelemetryCaptureStore):
        def record_order_event(self, **kwargs: Any) -> bool:
            recorded.append(kwargs)
            return True

    store = _CapturingStore()
    strat = SimpleNamespace(
        strategy_id="POLY-LIVE-RGMM5M",
        params=StrategyParams(record_market_tape=False),
        _store=store,
        _is_live_strategy=lambda: True,
        _live_telemetry_context=lambda _ctx, _ts: (
            50_000.0,
            None,
            0.49,
            0.50,
            0.49,
            0.50,
            0.55,
            8.0,
            "ASIA",
            None,
        ),
        _order_exec_meta={},
        _use_binance_feed=True,
        _last_spot_lag_ms=1.2,
    )

    BuyOnlyFavoriteMMStrategy._record_order_event(
        strat,  # type: ignore[arg-type]
        ctx=None,
        condition_id="0xcond_live",
        order_id="O-1",
        event_type="REJECTED",
        ts_ns=1_700_000_000_000_000_000,
        outcome="Up",
        intent="BUILD",
        price=0.50,
        qty=5.0,
        reason="no orders found to match with FAK order",
        latency_ms=1286.0,
    )
    assert len(recorded) == 1
    assert recorded[0]["event_type"] == "REJECTED"
    assert recorded[0]["order_id"] == "O-1"

    # Paper strategy must still NOT emit live order_events.
    strat._is_live_strategy = lambda: False
    BuyOnlyFavoriteMMStrategy._record_order_event(
        strat,  # type: ignore[arg-type]
        ctx=None,
        condition_id="0xcond_paper",
        order_id="O-2",
        event_type="SUBMITTED",
        ts_ns=1_700_000_001_000_000_000,
    )
    assert len(recorded) == 1


def test_capture_order_exec_meta_falls_back_to_poly_lag_when_same_tick() -> None:
    """Synchronous quote-callback orders should report poly feed lag instead of constant 0.0."""
    from types import SimpleNamespace

    strat = SimpleNamespace(
        _use_binance_feed=True,
        _last_spot_lag_ms=1.5,
        _order_exec_meta={},
    )

    ts_ns = 1_700_000_000_000_000_000
    ctx = SimpleNamespace(
        book_up=SimpleNamespace(ask=0.52),
        book_dn=SimpleNamespace(ask=0.49),
        last_poly_quote_ns=ts_ns,
        last_poly_lag_ms=37.4,
        sm=SimpleNamespace(entry_regime="LOW_VOL_CHOP", current_regime="LOW_VOL_CHOP"),
    )
    meta_sync = BuyOnlyFavoriteMMStrategy._capture_order_exec_meta(
        strat,  # type: ignore[arg-type]
        "O-sync",
        ctx=ctx,  # type: ignore[arg-type]
        outcome="Up",
        limit_price=0.54,
        ts_ns=ts_ns,
    )
    assert meta_sync["book_age_ms"] == pytest.approx(37.4)

    # Async trigger 85ms later keeps true elapsed quote age.
    meta_async = BuyOnlyFavoriteMMStrategy._capture_order_exec_meta(
        strat,  # type: ignore[arg-type]
        "O-async",
        ctx=ctx,  # type: ignore[arg-type]
        outcome="Up",
        limit_price=0.54,
        ts_ns=ts_ns + 85 * _NS_PER_MS,
    )
    assert meta_async["book_age_ms"] == pytest.approx(85.0)
