"""Deterministic zero-network tests for Dynamic Fractional-Kelly & CPPI Bankroll Sizer."""

from __future__ import annotations

import gc
import math
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)
from pydantic import ValidationError
from typer.testing import CliRunner

from poly_mm.backtest import BINANCE_VENUE, _make_binary_option, _make_spot_instrument, run_backtest
from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.sizing import BankrollTracker, SizingDecision, compute_dynamic_sizing
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowStateMachine,
)
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
runner = CliRunner()
_NS = 1_000_000_000


def _btc_compounding_params() -> StrategyParams:
    return load_params(CONFIG_DIR / "btc_5m_compounding_ma_merge.json")


def _eth_compounding_params() -> StrategyParams:
    return load_params(CONFIG_DIR / "eth_5m_compounding_ma_merge.json")


def _make_dummy_strategy(
    params: StrategyParams,
    *,
    notifier: Any | None = None,
    redeem_cb: Any | None = None,
    merge_cb: Any | None = None,
) -> tuple[BuyOnlyFavoriteMMStrategy, _WindowContext]:
    t0 = 1_700_000_000 * _NS
    t_end = t0 + 300 * _NS
    spot_id = InstrumentId(Symbol("BTCUSDT"), Venue("BINANCE"))
    up_inst = _make_binary_option(
        condition_id="0xDYNTEST",
        token_suffix="UP",
        outcome="Up",
        activation_ns=t0,
        expiration_ns=t_end,
        symbol="BTC",
    )
    dn_inst = _make_binary_option(
        condition_id="0xDYNTEST",
        token_suffix="DN",
        outcome="Down",
        activation_ns=t0,
        expiration_ns=t_end,
        symbol="BTC",
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xDYNTEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        notifier=notifier,
        redeem_callback=redeem_cb,
        merge_callback=merge_cb,
        strategy_id=StrategyId("POLY-DYN-TEST"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    sm = WindowStateMachine(
        condition_id="0xDYNTEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        vol_estimator=strat._vol_estimator,
    )
    ctx = _WindowContext(
        condition_id="0xDYNTEST",
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        sm=sm,
    )
    strat._windows["0xDYNTEST"] = ctx
    return strat, ctx


# ======================================================================
# 1. Zero-Regression Bit-for-Bit Passthrough
# ======================================================================


def test_dynamic_sizing_disabled_bit_for_bit_passthrough() -> None:
    params = StrategyParams(clip_shares=10.0, max_net_shares=15.0, min_free_balance_usdc=30.0)
    assert params.dynamic_sizing_enabled is False

    dec = compute_dynamic_sizing(
        equity_usdc=10.0,
        free_usdc=5.0,
        peak_equity_usdc=500.0,
        params=params,
        sigma_1m_bps=80.0,
    )
    assert dec.clip_shares == 10.0
    assert dec.max_net_shares == 15.0
    assert dec.dd_mult == 1.0
    assert dec.vol_mult == 1.0
    assert dec.drawdown_pct == 0.0
    assert dec.eff_min_free_usdc == 30.0
    assert dec.pause_build is False
    assert dec.brake_active is False
    assert dec.capped_by_liquidity is False
    assert dec.reason == "static_disabled"

    # All 15 legacy configs must remain dynamic_sizing_enabled=False
    legacy_paths = [
        p for p in sorted(CONFIG_DIR.glob("*.json")) if "compounding" not in p.name
    ]
    assert len(legacy_paths) >= 15
    for path in legacy_paths:
        loaded = load_params(path)
        assert loaded.dynamic_sizing_enabled is False, f"{path.name} should default to disabled"

    # Static backtest leaves compounding summary fields None and is bit-for-bit deterministic
    static_params = load_params(CONFIG_DIR / "btc_5m_36u_ma_merge.json")
    s1 = run_backtest(static_params, n_windows=4, seed=42)
    s2 = run_backtest(static_params, n_windows=4, seed=42)
    assert s1.initial_bankroll_usdc is None
    assert s1.final_equity_usdc is None
    assert s1.peak_equity_usdc is None
    assert s1.max_drawdown_pct is None
    assert s1.total_pnl == s2.total_pnl
    assert s1.orders_submitted == s2.orders_submitted
    assert [w.net_pnl for w in s1.windows] == [w.net_pnl for w in s2.windows]
    assert all(w.equity_before is None and w.eff_clip_shares is None for w in s1.windows)


# ======================================================================
# 2. Exact BTC & ETH Sizing Schedule + Liquidity Caps
# ======================================================================


def test_btc_and_eth_sizing_schedule_and_liquidity_caps() -> None:
    btc = _btc_compounding_params()
    expected_btc = [
        (40.0, 5.0, 5.0, False),
        (60.0, 7.0, 7.0, False),
        (80.0, 9.0, 9.0, False),
        (100.0, 5.0, 10.0, False),
        (150.0, 8.0, 16.0, False),
        (250.0, 14.0, 28.0, False),
        (300.0, 17.0, 34.0, False),
        (500.0, 25.0, 50.0, False),
        (1000.0, 51.0, 102.0, False),
        (2000.0, 75.0, 150.0, True),
    ]
    for eq, exp_clip, exp_max, exp_liq in expected_btc:
        dec = compute_dynamic_sizing(
            equity_usdc=eq,
            free_usdc=eq,
            peak_equity_usdc=eq,
            params=btc,
            sigma_1m_bps=20.0,
        )
        assert dec.pause_build is False, f"unexpected pause at ${eq}: {dec}"
        assert dec.clip_shares == exp_clip, f"BTC ${eq}: got {dec.clip_shares}, want {exp_clip}"
        assert dec.max_net_shares == exp_max, f"BTC ${eq}: got {dec.max_net_shares}, want {exp_max}"
        assert dec.capped_by_liquidity is exp_liq, f"BTC ${eq} liq mismatch"

    eth = _eth_compounding_params()
    eth_150 = compute_dynamic_sizing(
        equity_usdc=150.0, free_usdc=150.0, peak_equity_usdc=150.0, params=eth, sigma_1m_bps=30.0
    )
    assert (eth_150.clip_shares, eth_150.max_net_shares) == (7.0, 14.0)
    assert eth_150.capped_by_liquidity is False

    eth_500 = compute_dynamic_sizing(
        equity_usdc=500.0, free_usdc=500.0, peak_equity_usdc=500.0, params=eth, sigma_1m_bps=30.0
    )
    assert (eth_500.clip_shares, eth_500.max_net_shares) == (15.0, 30.0)
    assert eth_500.capped_by_liquidity is True
    assert "liquidity_cap" in eth_500.reason


# ======================================================================
# 3. 3-Tier CPPI Drawdown Brake & Smooth HWM Recovery
# ======================================================================


def test_three_tier_cppi_drawdown_brake_and_smooth_hwm_recovery() -> None:
    btc = _btc_compounding_params()
    peak = 300.0

    # Healthy (0% DD)
    d0 = compute_dynamic_sizing(
        equity_usdc=300.0, free_usdc=300.0, peak_equity_usdc=peak, params=btc, sigma_1m_bps=20.0
    )
    assert d0.dd_mult == 1.0
    assert d0.brake_active is False
    assert (d0.clip_shares, d0.max_net_shares) == (17.0, 34.0)

    # Tier 1 (>= 8% DD -> 0.70x)
    d1 = compute_dynamic_sizing(
        equity_usdc=276.0, free_usdc=276.0, peak_equity_usdc=peak, params=btc, sigma_1m_bps=20.0
    )
    assert d1.dd_mult == pytest.approx(0.70)
    assert d1.brake_active is True
    assert d1.reason == "dd_brake_1"
    assert d1.max_net_shares < d0.max_net_shares

    # Tier 2 (>= 14% DD -> 0.45x)
    d2 = compute_dynamic_sizing(
        equity_usdc=258.0, free_usdc=258.0, peak_equity_usdc=peak, params=btc, sigma_1m_bps=20.0
    )
    assert d2.dd_mult == pytest.approx(0.45)
    assert d2.brake_active is True
    assert d2.reason == "dd_brake_2"
    assert d2.max_net_shares < d1.max_net_shares

    # Tier 3 (>= 20% DD -> 0.25x)
    d3 = compute_dynamic_sizing(
        equity_usdc=240.0, free_usdc=240.0, peak_equity_usdc=peak, params=btc, sigma_1m_bps=20.0
    )
    assert d3.dd_mult == pytest.approx(0.25)
    assert d3.brake_active is True
    assert d3.reason == "dd_brake_3"
    assert d3.pause_build is False
    assert d3.max_net_shares < d2.max_net_shares

    # Smooth recovery when equity climbs back within <8% of HWM (e.g. $285 = 5% DD)
    d_rec = compute_dynamic_sizing(
        equity_usdc=285.0, free_usdc=285.0, peak_equity_usdc=peak, params=btc, sigma_1m_bps=20.0
    )
    assert d_rec.dd_mult == 1.0
    assert d_rec.brake_active is False
    assert d_rec.reason == "kelly_ok"

    # At $100 equity in deep 20% DD (HWM $125), gracefully drops to 5/5 single-clip survival floor
    d_small = compute_dynamic_sizing(
        equity_usdc=100.0, free_usdc=100.0, peak_equity_usdc=125.0, params=btc, sigma_1m_bps=20.0
    )
    assert d_small.dd_mult == pytest.approx(0.25)
    assert (d_small.clip_shares, d_small.max_net_shares) == (5.0, 5.0)
    assert d_small.pause_build is False


# ======================================================================
# 4. 2-Tier Causal Volatility Throttle
# ======================================================================


def test_two_tier_causal_vol_throttle() -> None:
    btc = _btc_compounding_params()

    d_calm = compute_dynamic_sizing(
        equity_usdc=300.0, free_usdc=300.0, peak_equity_usdc=300.0, params=btc, sigma_1m_bps=22.0
    )
    assert d_calm.vol_mult == 1.0
    assert (d_calm.clip_shares, d_calm.max_net_shares) == (17.0, 34.0)

    d_v1 = compute_dynamic_sizing(
        equity_usdc=300.0, free_usdc=300.0, peak_equity_usdc=300.0, params=btc, sigma_1m_bps=28.0
    )
    assert d_v1.vol_mult == pytest.approx(0.60)
    assert d_v1.reason == "vol_thr_1"
    assert (d_v1.clip_shares, d_v1.max_net_shares) == (10.0, 20.0)
    assert "vol=0.60x" in d_v1.format_heartbeat()

    d_v2 = compute_dynamic_sizing(
        equity_usdc=300.0, free_usdc=300.0, peak_equity_usdc=300.0, params=btc, sigma_1m_bps=38.0
    )
    assert d_v2.vol_mult == pytest.approx(0.40)
    assert d_v2.reason == "vol_thr_2"
    assert (d_v2.clip_shares, d_v2.max_net_shares) == (6.0, 12.0)

    # Multiplicative combination with CPPI DD brake
    d_both = compute_dynamic_sizing(
        equity_usdc=276.0, free_usdc=276.0, peak_equity_usdc=300.0, params=btc, sigma_1m_bps=30.0
    )
    assert d_both.dd_mult == pytest.approx(0.70)
    assert d_both.vol_mult == pytest.approx(0.60)
    assert d_both.reason == "dd_brake_1+vol_thr_1"
    assert "brk=0.70x" in d_both.format_heartbeat()
    assert "vol=0.60x" in d_both.format_heartbeat()

    # ETH uses 1.5x scaled thresholds (42 / 58 bps)
    eth = _eth_compounding_params()
    assert (
        compute_dynamic_sizing(
            equity_usdc=300.0,
            free_usdc=300.0,
            peak_equity_usdc=300.0,
            params=eth,
            sigma_1m_bps=35.0,
        ).vol_mult
        == 1.0
    )
    assert (
        compute_dynamic_sizing(
            equity_usdc=300.0,
            free_usdc=300.0,
            peak_equity_usdc=300.0,
            params=eth,
            sigma_1m_bps=42.0,
        ).vol_mult
        == pytest.approx(0.60)
    )
    assert (
        compute_dynamic_sizing(
            equity_usdc=300.0,
            free_usdc=300.0,
            peak_equity_usdc=300.0,
            params=eth,
            sigma_1m_bps=58.0,
        ).vol_mult
        == pytest.approx(0.40)
    )


# ======================================================================
# 5. No-Orphan-Stub Invariant Across Dense Equity Sweep
# ======================================================================


@pytest.mark.parametrize("clip_ratio", [0.50, 0.67, 0.33])
@pytest.mark.parametrize("share_step", [1.0, 2.0, 5.0])
def test_no_orphan_stub_invariant_dense_sweep(clip_ratio: float, share_step: float) -> None:
    params = _btc_compounding_params().model_copy(
        update={
            "dynamic_clip_ratio": clip_ratio,
            "dynamic_share_step": share_step,
        }
    )
    min_order = max(params.min_order_shares, params.dust_shares)
    min_clip = max(params.dynamic_min_clip_shares, min_order)

    for eq in range(30, 2501, 5):
        dec = compute_dynamic_sizing(
            equity_usdc=float(eq),
            free_usdc=float(eq),
            peak_equity_usdc=float(eq),
            params=params,
            sigma_1m_bps=20.0,
        )
        if dec.pause_build:
            continue
        assert dec.clip_shares >= min_clip - 1e-9
        assert dec.clip_shares <= params.dynamic_max_clip_shares + 1e-9
        assert dec.clip_shares <= dec.max_net_shares + 1e-9
        assert dec.max_net_shares <= params.dynamic_max_net_shares_cap + 1e-9
        rem = round(
            dec.max_net_shares
            - math.floor((dec.max_net_shares + 1e-9) / dec.clip_shares) * dec.clip_shares,
            6,
        )
        assert rem <= 1e-9 or rem >= min_order - 1e-9, (
            f"Orphan stub at eq=${eq}, ratio={clip_ratio}, step={share_step}: "
            f"clip={dec.clip_shares}, max_net={dec.max_net_shares}, rem={rem}"
        )


# ======================================================================
# 6. Dual Entry + SL-Hedge Cash Affordability Clamp & Reserve Pause
# ======================================================================


def test_dual_entry_and_sl_hedge_affordability_clamp_and_reserve_pause() -> None:
    btc = _btc_compounding_params()

    # Profit-ratchet reserve floor: max($18, 25% of equity)
    assert (
        compute_dynamic_sizing(
            equity_usdc=40.0, free_usdc=40.0, peak_equity_usdc=40.0, params=btc
        ).eff_min_free_usdc
        == pytest.approx(18.0)
    )
    assert (
        compute_dynamic_sizing(
            equity_usdc=100.0, free_usdc=100.0, peak_equity_usdc=100.0, params=btc
        ).eff_min_free_usdc
        == pytest.approx(25.0)
    )
    assert (
        compute_dynamic_sizing(
            equity_usdc=500.0, free_usdc=500.0, peak_equity_usdc=500.0, params=btc
        ).eff_min_free_usdc
        == pytest.approx(125.0)
    )

    # Free cash below dynamic reserve -> pause below_free_reserve
    d_res = compute_dynamic_sizing(
        equity_usdc=100.0, free_usdc=24.0, peak_equity_usdc=100.0, params=btc
    )
    assert d_res.pause_build is True
    assert d_res.reason == "below_free_reserve"

    # Free cash just above reserve, cannot afford 5 shares -> insufficient_affordable_cash
    d_insuff = compute_dynamic_sizing(
        equity_usdc=100.0, free_usdc=27.0, peak_equity_usdc=100.0, params=btc
    )
    assert d_insuff.pause_build is True
    assert d_insuff.reason == "insufficient_affordable_cash"

    # Partially locked cash clamps max_net cleanly
    d_clamp = compute_dynamic_sizing(
        equity_usdc=300.0, free_usdc=83.0, peak_equity_usdc=300.0, params=btc
    )
    # eff_min_free = $75 -> (83 - 75) / 0.674 = 11.86 -> 11 -> 5/10 (cash_cap)
    assert d_clamp.pause_build is False
    assert (d_clamp.clip_shares, d_clamp.max_net_shares) == (5.0, 10.0)
    assert "cash_cap" in d_clamp.reason

    # SL-hedge headroom check even when reserve floor is disabled
    no_res = btc.model_copy(
        update={"min_free_balance_usdc": 0.0, "dynamic_min_free_reserve_pct": 0.0}
    )
    # sl_hedge_unit_cost = 0.674 + min(0.99, 0.78 + 0.03) = 1.484 -> free=15 -> floor(14.9/1.484)=10
    d_sl = compute_dynamic_sizing(
        equity_usdc=200.0, free_usdc=15.0, peak_equity_usdc=200.0, params=no_res
    )
    assert d_sl.pause_build is False
    assert d_sl.max_net_shares == 10.0
    assert "cash_cap" in d_sl.reason


# ======================================================================
# 7. Catastrophe dd_stop Pauses ONLY BUILD, Never Blocks Exits/Merges
# ======================================================================


def test_catastrophe_dd_stop_pauses_only_build_never_blocks_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = _btc_compounding_params()
    tg_alerts: list[tuple[str, str]] = []
    merges: list[tuple[str, float]] = []

    class _FakeNotifier:
        def send(self, text: str) -> None:
            tg_alerts.append(("send", text))

        def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> None:
            _ = min_interval_sec
            tg_alerts.append((key, text))

    t0 = 1_700_000_000 * _NS
    t_end = t0 + 300 * _NS
    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("DYN-DDSTOP-01"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")
    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdt)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(1_000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option("0xDYNTEST", "UP", "Up", t0, t_end, symbol="BTC")
    dn_inst = _make_binary_option("0xDYNTEST", "DN", "Down", t0, t_end, symbol="BTC")
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xDYNTEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        notifier=_FakeNotifier(),
        merge_callback=lambda cid, sh: merges.append((cid, sh)),
        strategy_id=StrategyId("POLY-DYN-DDSTOP"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strat)
    try:
        sm = WindowStateMachine(
            condition_id="0xDYNTEST",
            window_start_ns=t0,
            window_end_ns=t_end,
            params=params,
            vol_estimator=strat._vol_estimator,
        )
        ctx = _WindowContext("0xDYNTEST", up_inst.id, dn_inst.id, sm)
        strat._windows["0xDYNTEST"] = ctx

        # Evaluate at 41% drawdown (>= 40% catastrophe dd_stop)
        dec = compute_dynamic_sizing(
            equity_usdc=59.0, free_usdc=59.0, peak_equity_usdc=100.0, params=params
        )
        assert dec.pause_build is True
        assert dec.reason == "dd_stop"
        ctx.sm.set_unfrozen_sizing(dec)

        submitted_orders: list[Any] = []
        canceled_ids: list[str] = []
        monkeypatch.setattr(strat, "_free_collateral", lambda: 59.0)
        monkeypatch.setattr(strat, "submit_order", submitted_orders.append)
        monkeypatch.setattr(strat, "cancel_order", lambda cid: canceled_ids.append(cid.value))

        ts_ns = ctx.sm.window_start_ns + 20 * _NS
        actions = [
            PlaceMakerBid(outcome="Up", price=0.65, size=5.0, intent=OrderIntent.BUILD),
            CancelOrder(client_order_id="O-OLD", reason="cancel_on_move"),
            PlaceMakerBid(outcome="Down", price=0.05, size=5.0, intent=OrderIntent.TP_LOCK),
            PlaceMakerBid(outcome="Down", price=0.74, size=5.0, intent=OrderIntent.SOFT_SL),
            PlaceTakerBuy(outcome="Down", shares=5.0, max_price=0.81, intent=OrderIntent.HARD_SL),
            RequestMerge(condition_id="0xDYNTEST", matched_shares=5.0),
        ]
        strat._execute_actions(ctx, actions, ts_ns)

        # BUILD was blocked and triggered a throttled TG alert
        assert ctx.sm.blocked_by_reason.get("circuit_breaker_dd_stop") == 1
        assert any("circuit_breaker_dd_stop" in k for k, _ in tg_alerts)
        assert all(o.tags != ["BUILD"] for o in submitted_orders)

        # All exits, cancels, and merges executed cleanly!
        assert canceled_ids == ["O-OLD"]
        assert len(submitted_orders) == 3
        assert all(o.side == OrderSide.BUY for o in submitted_orders)
        submitted_tags = [o.tags[0] for o in submitted_orders]
        assert submitted_tags == ["TP_LOCK", "SOFT_SL", "HARD_SL"]
        assert merges == [("0xDYNTEST", 5.0)]
    finally:
        engine.dispose()


# ======================================================================
# 8. Per-Window Atomic Sizing Freeze Prevents Mid-Window Thrash
# ======================================================================


def test_per_window_atomic_sizing_freeze_prevents_mid_window_thrash() -> None:
    params = _btc_compounding_params().model_copy(
        update={
            "entry_min_signed_30s_bps": None,
            "add_min_signed_30s_bps": None,
            "entry_max_fav_10s_bps": 0.0,
        }
    )
    t0 = 1_700_000_000 * _NS
    sm = WindowStateMachine(
        condition_id="0xFREEZE",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * _NS,
        params=params,
    )

    d_initial = compute_dynamic_sizing(
        equity_usdc=300.0, free_usdc=300.0, peak_equity_usdc=300.0, params=params, sigma_1m_bps=20.0
    )
    assert (d_initial.clip_shares, d_initial.max_net_shares) == (17.0, 34.0)
    assert sm.set_unfrozen_sizing(d_initial) is True
    assert (sm.effective_clip_shares, sm.effective_max_net_shares) == (17.0, 34.0)

    # First fill defensively freezes sizing even if freeze_sizing wasn't called yet
    sm.on_fill(outcome="Up", qty=17.0, price=0.65, is_taker=False, ts_ns=t0 + 15 * _NS)
    assert sm.sizing_frozen is True

    # Mid-window cash drop must NOT alter frozen clip/max_net
    d_smaller = compute_dynamic_sizing(
        equity_usdc=80.0, free_usdc=40.0, peak_equity_usdc=300.0, params=params, sigma_1m_bps=20.0
    )
    assert sm.set_unfrozen_sizing(d_smaller) is False
    assert (sm.effective_clip_shares, sm.effective_max_net_shares) == (17.0, 34.0)

    # Early ramp (t_rel=45 < 60, early_ramp_max_inv_pct=0.5 -> 17 sh) caps Clip #2 using frozen 34
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_000.0, t0 + 15 * _NS, None, None)
    sm.on_spot_tick(100_050.0, t0 + 45 * _NS, None, None)
    actions_early = sm.on_book_update(
        t0 + 45 * _NS,
        BookTop(bid=0.60, ask=0.61),
        BookTop(bid=0.39, ask=0.40),
    )
    assert not any(isinstance(a, PlaceMakerBid) for a in actions_early)
    assert sm.blocked_by_reason.get("early_ramp_cap", 0) >= 1

    # After early_ramp (t_rel=85), Clip #2 sizes cleanly at frozen 17 sh (not 5 sh!)
    sm.on_spot_tick(100_250.0, t0 + 55 * _NS, None, None)
    sm.on_spot_tick(100_300.0, t0 + 85 * _NS, None, None)
    actions_clip2 = sm.on_book_update(
        t0 + 85 * _NS,
        BookTop(bid=0.58, ask=0.59),
        BookTop(bid=0.41, ask=0.42),
    )
    bids = [a for a in actions_clip2 if isinstance(a, PlaceMakerBid)]
    assert len(bids) == 1
    assert bids[0].size == pytest.approx(17.0)


# ======================================================================
# 9. SOFT_SL Sizing & Partial-Fill Tail Preservation
# ======================================================================


def test_soft_sl_sizing_and_partial_fill_tail_preservation() -> None:
    params = _btc_compounding_params().model_copy(
        update={
            "ma_enabled": False,
            "entry_min_signed_30s_bps": None,
            "add_min_signed_30s_bps": None,
            "entry_max_fav_10s_bps": 0.0,
        }
    )
    t0 = 1_700_000_000 * _NS
    sm = WindowStateMachine(
        condition_id="0xSOFTSL",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * _NS,
        params=params,
    )
    dec = SizingDecision(
        clip_shares=10.0,
        max_net_shares=20.0,
        equity_usdc=140.0,
        free_usdc=140.0,
        peak_equity_usdc=140.0,
        drawdown_pct=0.0,
        dd_mult=1.0,
        vol_mult=1.0,
        eff_min_free_usdc=35.0,
        capped_by_liquidity=False,
        brake_active=False,
        pause_build=False,
        reason="kelly_ok",
    )
    assert sm.apply_window_sizing(dec) is True
    sm.set_spot_open(100_000.0)

    # 12 Up @ $0.68: net_qty - eff_clip (2 < min_order 5) => absorbs tail and bids full 12 sh
    sm.on_fill(outcome="Up", qty=12.0, price=0.68, is_taker=False, ts_ns=t0 + 20 * _NS)
    sm.on_spot_tick(99_800.0, t0 + 90 * _NS, None, None)
    actions = sm.on_book_update(
        t0 + 90 * _NS,
        BookTop(bid=0.24, ask=0.25),
        BookTop(bid=0.75, ask=0.76),
    )
    soft_bids = [
        a for a in actions if isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.SOFT_SL
    ]
    assert len(soft_bids) == 1
    assert soft_bids[0].size == pytest.approx(12.0)

    # New BUILD with remaining_cap < min_order_shares (3 sh left on 20 max_net) is blocked
    sm2 = WindowStateMachine(
        condition_id="0xTAIL",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * _NS,
        params=params,
    )
    assert sm2.apply_window_sizing(dec) is True
    sm2.set_spot_open(100_000.0)
    sm2.on_fill(outcome="Up", qty=17.0, price=0.60, is_taker=False, ts_ns=t0 + 20 * _NS)
    sm2.on_spot_tick(100_050.0, t0 + 50 * _NS, None, None)
    sm2.on_spot_tick(100_120.0, t0 + 80 * _NS, None, None)
    actions2 = sm2.on_book_update(
        t0 + 80 * _NS,
        BookTop(bid=0.60, ask=0.61),
        BookTop(bid=0.39, ask=0.40),
    )
    assert not any(isinstance(a, PlaceMakerBid) for a in actions2)
    assert sm2.blocked_by_reason.get("below_min_order_size", 0) >= 1


# ======================================================================
# 10. Continuous Equity Accounting (Matched Pairs & Pending Redeems)
# ======================================================================


def test_continuous_equity_accounting_matched_pairs_and_pending_redeems() -> None:
    params = _btc_compounding_params()
    redeems: list[tuple[str, float]] = []
    strat, ctx = _make_dummy_strategy(
        params,
        redeem_cb=lambda cid, usdc: redeems.append((cid, usdc)),
    )
    sm = ctx.sm

    # Case A: TP_LOCK matched pair valued at exact $1.00/sh (captures +$2.30 locked profit)
    # 10 Up @ 0.72 ($7.20) + 10 Down @ 0.05 ($0.50) = $7.70 spent, liquidation value = $10.00
    sm.on_fill("Up", 10.0, 0.72, False, sm.window_start_ns + 20 * _NS)
    sm.on_fill("Down", 10.0, 0.05, False, sm.window_start_ns + 100 * _NS)
    assert sm.open_inventory_value_usdc() == pytest.approx(10.0)

    # Case B: SL matched pair valued at $1.00/sh (immediately reflects -$4.60 locked loss!)
    sm_sl = WindowStateMachine("0xSL", sm.window_start_ns, sm.window_end_ns, params)
    # 10 Up @ 0.70 ($7.00) + 10 Down @ 0.76 ($7.60) = $14.60 spent, liquidation value = $10.00
    sm_sl.on_fill("Up", 10.0, 0.70, False, sm.window_start_ns + 20 * _NS)
    sm_sl.on_fill("Down", 10.0, 0.76, True, sm.window_start_ns + 100 * _NS)
    assert sm_sl.open_inventory_value_usdc() == pytest.approx(10.0)

    # Case C: Pending redeem continuity across window expiry -> confirm_redeem -> CLOB sync
    strat._windows.clear()
    sm_win = WindowStateMachine("0xWIN", sm.window_start_ns, sm.window_end_ns, params)
    sm_win.set_spot_open(100_000.0)
    sm_win.on_fill("Up", 10.0, 0.65, False, sm.window_start_ns + 20 * _NS)
    ctx_win = _WindowContext(
        condition_id="0xWIN",
        up_instrument_id=ctx.up_instrument_id,
        down_instrument_id=ctx.down_instrument_id,
        sm=sm_win,
        resolved_winner="Up",
    )
    strat._windows["0xWIN"] = ctx_win
    strat._live_window_cost["0xWIN"] = 6.50

    # Before expiry: free=$93.50 + open_inv=$6.50 = $100.00
    acct_free_ref = [93.50]
    strat._account_balance_pair = lambda: (acct_free_ref[0], acct_free_ref[0])  # type: ignore[method-assign]
    bal_before = strat._sizing_balances()
    assert bal_before is not None
    assert bal_before[0] == pytest.approx(100.0)

    # Window expires: redeem_callback queues $10.00 pending redeem; open window pruned
    strat._on_window_expiring(ctx_win, sm.window_end_ns + 10 * _NS)
    strat._windows.pop("0xWIN")
    assert redeems == [("0xWIN", 10.0)]
    bal_pending = strat._sizing_balances()
    assert bal_pending is not None
    assert bal_pending[0] == pytest.approx(103.50)  # $93.50 free + $10.00 pending redeem (no DD!)

    # confirm_redeem fires: pops pending_redeem and credits _recycled_cash_credit
    strat.confirm_redeem("0xWIN", 10.0)
    assert strat._pending_redeem_total() == 0.0
    bal_confirmed = strat._sizing_balances()
    assert bal_confirmed is not None
    assert bal_confirmed[0] == pytest.approx(103.50)
    assert bal_confirmed[1] == pytest.approx(103.50)

    # CLOB AccountState finally syncs +$10.00 inflow -> _recycled_cash_credit reconciles to 0
    acct_free_ref[0] = 103.50
    bal_synced = strat._sizing_balances()
    assert bal_synced is not None
    assert bal_synced[0] == pytest.approx(103.50)
    assert bal_synced[1] == pytest.approx(103.50)
    assert strat._recycled_cash_credit == pytest.approx(0.0)


# ======================================================================
# 11. External Withdrawal HWM Rebase vs Real Trading Loss
# ======================================================================


def test_bankroll_tracker_external_withdrawal_rebase_vs_trading_loss() -> None:
    params = _btc_compounding_params()
    tracker = BankrollTracker()

    # Fresh start at $200 initializes HWM to $200 (0% DD)
    d0, reb0 = tracker.evaluate(
        equity_usdc=200.0, free_usdc=200.0, params=params, is_flat=True, cumulative_pnl=0.0
    )
    assert reb0 is False
    assert tracker.peak_equity_usdc == pytest.approx(200.0)
    assert d0.drawdown_pct == 0.0

    # External deposit to $300 raises HWM cleanly
    d1, reb1 = tracker.evaluate(
        equity_usdc=300.0, free_usdc=300.0, params=params, is_flat=True, cumulative_pnl=0.0
    )
    assert reb1 is False
    assert tracker.peak_equity_usdc == pytest.approx(300.0)
    assert d1.drawdown_pct == 0.0

    # Real trading loss of -$45 (15% DD): actual_delta == pnl_delta => NO rebase, brake active!
    d2, reb2 = tracker.evaluate(
        equity_usdc=255.0, free_usdc=255.0, params=params, is_flat=True, cumulative_pnl=-45.0
    )
    assert reb2 is False
    assert tracker.external_withdrawal_rebases == 0
    assert tracker.peak_equity_usdc == pytest.approx(300.0)
    assert d2.brake_active is True
    assert d2.dd_mult == pytest.approx(0.45)

    # External withdrawal of -$100 (cum_pnl unchanged at -45) => rebases HWM by -$100 to $200!
    d3, reb3 = tracker.evaluate(
        equity_usdc=155.0, free_usdc=155.0, params=params, is_flat=True, cumulative_pnl=-45.0
    )
    assert reb3 is True
    assert tracker.external_withdrawal_rebases == 1
    assert tracker.peak_equity_usdc == pytest.approx(200.0)
    assert d3.drawdown_pct == pytest.approx(45.0 / 200.0)


# ======================================================================
# 12. Paper Mode Dynamic Sizing & Heartbeat Telemetry
# ======================================================================


def test_paper_mode_dynamic_sizing_and_heartbeat_telemetry(tmp_path: Path) -> None:
    class _CapturingPaperStrategy(PaperBuyOnlyMMStrategy):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.captured_logs: list[str] = []
            self._fake_log = SimpleNamespace(
                info=self.captured_logs.append,
                warning=self.captured_logs.append,
            )

        @property
        def log(self) -> Any:
            return self._fake_log

    params_on = _btc_compounding_params()
    spot_id = _make_spot_instrument("BTC").id
    cfg_on = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params_on,
        strategy_id=StrategyId("PAPER-DYN-ON"),
    )
    paper_on = _CapturingPaperStrategy(
        cfg_on,
        data_dir=tmp_path / "on",
        initial_bankroll_usdc=100.0,
    )

    # Paper mode uses real bankroll ($100), ignoring $1M sandbox venue balance
    bal = paper_on._sizing_balances()
    assert bal == (100.0, 100.0)
    dec0 = paper_on._bankroll_tracker.last_decision
    assert dec0 is not None
    assert (dec0.clip_shares, dec0.max_net_shares) == (5.0, 10.0)

    # Simulate winning settlement (+$50 -> equity $150 -> sizing compounds to 8/16!)
    t0 = 1_700_000_000 * _NS
    up_inst = _make_binary_option("0xPWIN", "UP", "Up", t0, t0 + 300 * _NS, symbol="BTC")
    dn_inst = _make_binary_option("0xPWIN", "DN", "Down", t0, t0 + 300 * _NS, symbol="BTC")
    sm = WindowStateMachine("0xPWIN", t0, t0 + 300 * _NS, params_on)
    sm.set_spot_open(100_000.0)
    sm.on_fill("Up", 100.0, 0.50, False, t0 + 20 * _NS)
    ctx = _WindowContext("0xPWIN", up_inst.id, dn_inst.id, sm, resolved_winner="Up")
    paper_on._windows["0xPWIN"] = ctx
    paper_on._window_cost["0xPWIN"] = 50.0
    paper_on._settle_window(ctx, t0 + 305 * _NS)
    paper_on._windows.pop("0xPWIN")

    assert paper_on.ledger.realized_pnl == pytest.approx(50.0)
    assert paper_on._bankroll_tracker.peak_equity_usdc == pytest.approx(150.0)
    dec1 = paper_on._bankroll_tracker.last_decision
    assert dec1 is not None
    assert (dec1.clip_shares, dec1.max_net_shares) == (8.0, 16.0)

    summary_on = paper_on.get_paper_summary()
    assert summary_on["paper_equity_usdc"] == pytest.approx(150.0)
    assert summary_on["dynamic_sizing"]["clip_shares"] == 8.0

    # Heartbeat appends sz=... ONLY when enabled
    hb_event = SimpleNamespace(name="paper_heartbeat", ts_event=t0 + 310 * _NS)
    paper_on.on_time_event(hb_event)  # type: ignore[arg-type]
    assert any("sz=8/16 hwm=150.0 dd=0.0%" in msg for msg in paper_on.captured_logs)

    # Disabled paper mode emits zero sz= tag and dynamic_sizing=None
    params_off = load_params(CONFIG_DIR / "btc_5m_36u_ma_merge.json")
    cfg_off = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params_off,
        strategy_id=StrategyId("PAPER-DYN-OFF"),
    )
    paper_off = _CapturingPaperStrategy(cfg_off, data_dir=tmp_path / "off")
    paper_off.on_time_event(hb_event)  # type: ignore[arg-type]
    assert paper_off.get_paper_summary()["dynamic_sizing"] is None
    assert "paper_equity_usdc" not in paper_off.get_paper_summary()
    assert all("sz=" not in msg for msg in paper_off.captured_logs)


# ======================================================================
# 13. Backtest End-to-End Compounding (Zero SELLs, Deterministic)
# ======================================================================


def test_backtest_end_to_end_compounding_zero_sells_deterministic() -> None:
    params = _btc_compounding_params().model_copy(update={"ma_enabled": False})

    s1 = run_backtest(
        params,
        n_windows=6,
        seed=42,
        initial_bankroll_usdc=100.0,
        name="dyn_bt",
    )
    s2 = run_backtest(
        params,
        n_windows=6,
        seed=42,
        initial_bankroll_usdc=100.0,
        name="dyn_bt",
    )

    assert s1.sell_orders_submitted == 0
    assert s1.initial_bankroll_usdc == pytest.approx(100.0)
    assert s1.final_equity_usdc is not None
    assert s1.peak_equity_usdc is not None
    assert s1.max_drawdown_pct is not None
    assert s1.final_equity_usdc == pytest.approx(max(0.0, 100.0 + s1.total_pnl))
    assert s1.peak_equity_usdc >= s1.initial_bankroll_usdc
    assert 0.0 <= s1.max_drawdown_pct <= 1.0

    # Sequential equity propagation across windows
    running = 100.0
    for w in s1.windows:
        assert w.equity_before == pytest.approx(running)
        assert w.equity_after == pytest.approx(max(0.0, running + w.net_pnl))
        assert w.eff_clip_shares is not None and w.eff_clip_shares >= 5.0
        assert w.eff_max_net_shares is not None and w.eff_max_net_shares >= w.eff_clip_shares
        running = w.equity_after

    # Deterministic replay
    assert s1.final_equity_usdc == pytest.approx(s2.final_equity_usdc)
    assert [w.net_pnl for w in s1.windows] == [w.net_pnl for w in s2.windows]


# ======================================================================
# 14. Pydantic Validators, Production Configs & CLI Dry-Run / Doctor
# ======================================================================


def test_config_pydantic_validators_and_compounding_configs_and_cli() -> None:
    base = _btc_compounding_params().model_dump()

    bad_cases = [
        {"dynamic_min_clip_shares": 80.0, "dynamic_max_clip_shares": 75.0},
        {"dynamic_max_clip_shares": 160.0, "dynamic_max_net_shares_cap": 150.0},
        {"dynamic_sizing_enabled": True, "min_order_shares": 10.0, "dynamic_max_clip_shares": 8.0},
        {"dynamic_dd_brake_1_pct": 0.15, "dynamic_dd_brake_2_pct": 0.10},
        {"dynamic_dd_brake_2_pct": 0.22, "dynamic_dd_brake_3_pct": 0.18},
        {"dynamic_dd_brake_1_mult": 0.50, "dynamic_dd_brake_2_mult": 0.60},
        {"dynamic_dd_brake_2_mult": 0.30, "dynamic_dd_brake_3_mult": 0.40},
        {"dynamic_dd_brake_3_pct": 0.25, "dynamic_max_drawdown_stop_pct": 0.20},
        {"dynamic_vol_throttle_1_bps": 40.0, "dynamic_vol_throttle_2_bps": 30.0},
        {"dynamic_vol_throttle_1_mult": 0.40, "dynamic_vol_throttle_2_mult": 0.60},
        {"dynamic_max_risk_pct": 0.40, "dynamic_min_free_reserve_pct": 0.70},
    ]
    for override in bad_cases:
        with pytest.raises(ValidationError):
            StrategyParams.model_validate({**base, **override})

    # Verify both production compounding configs match spec
    btc = _btc_compounding_params()
    assert btc.symbol == "BTC"
    assert btc.dynamic_sizing_enabled is True
    assert (btc.clip_shares, btc.max_net_shares) == (7.0, 14.0)
    assert btc.max_session_loss_usdc == 0.0
    assert (btc.dynamic_max_clip_shares, btc.dynamic_max_net_shares_cap) == (75.0, 150.0)
    assert (btc.dynamic_vol_throttle_1_bps, btc.dynamic_vol_throttle_2_bps) == (28.0, 38.0)

    eth = _eth_compounding_params()
    assert eth.symbol == "ETH"
    assert eth.dynamic_sizing_enabled is True
    assert eth.dynamic_max_risk_pct == pytest.approx(0.065)
    assert (eth.dynamic_max_clip_shares, eth.dynamic_max_net_shares_cap) == (15.0, 30.0)
    assert (eth.dynamic_vol_throttle_1_bps, eth.dynamic_vol_throttle_2_bps) == (42.0, 58.0)

    # CLI doctor shows dyn=on for compounding configs only
    res_doc = runner.invoke(app, ["doctor"])
    assert res_doc.exit_code == 0, res_doc.output
    assert "btc_5m_compounding_ma_merge.json" in res_doc.output
    assert "eth_5m_compounding_ma_merge.json" in res_doc.output
    assert "dyn=on(max=75/150)" in res_doc.output
    assert "dyn=on(max=15/30)" in res_doc.output

    # CLI live --dry-run on both compounding configs
    for cfg_name in ("btc_5m_compounding_ma_merge.json", "eth_5m_compounding_ma_merge.json"):
        res_live = runner.invoke(
            app, ["live", "--config", str(CONFIG_DIR / cfg_name), "--dry-run"]
        )
        assert res_live.exit_code == 0, res_live.output
        assert "Dynamic Sizing" in res_live.output
        assert "dyn(" in res_live.output
        gc.collect()


# ======================================================================
# 15. Wave-2 Pure-Poly Sizing Fixes (sl_enabled=False & Zero-Binance Vol)
# ======================================================================


def test_pure_poly_sl_disabled_does_not_over_reserve_hedge_collateral() -> None:
    """pure_poly with sl_enabled=False sizes affordability on entry cost only (no SL reserve)."""
    base_kwargs: dict[str, Any] = {
        "symbol": "BTC",
        "interval_mins": 15,
        "strategy_type": "pure_poly",
        "clip_shares": 8.0,
        "max_net_shares": 8.0,
        "min_order_shares": 5.0,
        "dynamic_sizing_enabled": True,
        "dynamic_max_risk_pct": 0.40,
        "dynamic_clip_ratio": 1.0,
        "dynamic_ref_entry_price": 0.89,
        "dynamic_min_clip_shares": 5.0,
        "dynamic_max_clip_shares": 30.0,
        "dynamic_max_net_shares_cap": 30.0,
        "dynamic_share_step": 1.0,
        "min_free_balance_usdc": 2.0,
        "dynamic_min_free_reserve_pct": 0.0,
        "soft_sl_opp_price": 0.65,
        "hard_sl_opp_price": 0.72,
        "taker_slip_cap": 0.04,
    }
    p_no_sl = StrategyParams(**base_kwargs, pure_poly={"sl_enabled": False})
    p_with_sl = StrategyParams(
        **base_kwargs,
        pure_poly={"sl_enabled": True, "soft_sl_opp_price": 0.65, "hard_sl_opp_price": 0.72},
    )

    # Free = $12.00, equity = $30.00 -> risk target = floor(12 / 0.89) = 13 shares
    # Entry affordability = floor((12 - 2) / 0.89) = 11 shares
    # With SL enabled: hedge cost = 0.89 + 0.76 = 1.65 -> floor(11.9 / 1.65) = 7 shares!
    # With SL disabled: hedge cost = 0.89 -> floor(11.9 / 0.89) = 13 -> min(11, 13) = 11 shares!
    dec_no_sl = compute_dynamic_sizing(
        equity_usdc=30.0,
        free_usdc=12.0,
        peak_equity_usdc=30.0,
        params=p_no_sl,
        sigma_1m_bps=None,
    )
    dec_with_sl = compute_dynamic_sizing(
        equity_usdc=30.0,
        free_usdc=12.0,
        peak_equity_usdc=30.0,
        params=p_with_sl,
        sigma_1m_bps=None,
    )
    assert dec_no_sl.pause_build is False
    assert dec_no_sl.clip_shares == pytest.approx(11.0)
    assert dec_with_sl.clip_shares == pytest.approx(7.0)

    # pure_poly SL override respected when sl_enabled=True (higher opp_price reserves more cash)
    p_high_sl = StrategyParams(
        **base_kwargs,
        pure_poly={"sl_enabled": True, "soft_sl_opp_price": 0.85, "hard_sl_opp_price": 0.90},
    )
    dec_high_sl = compute_dynamic_sizing(
        equity_usdc=30.0,
        free_usdc=12.0,
        peak_equity_usdc=30.0,
        params=p_high_sl,
        sigma_1m_bps=None,
    )
    # 0.89 + 0.94 = 1.83 -> floor(11.9 / 1.83) = 6 shares
    assert dec_high_sl.clip_shares == pytest.approx(6.0)


def test_zero_binance_refresh_window_sizing_ignores_frozen_default_sigma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-Binance strategies pass sigma_1m_bps=None so frozen default vol never throttles."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=15,
        strategy_type="pure_poly",
        clip_shares=8.0,
        max_net_shares=8.0,
        min_open_sec=0.0,
        dynamic_sizing_enabled=True,
        dynamic_max_risk_pct=0.20,
        dynamic_clip_ratio=1.0,
        dynamic_ref_entry_price=0.89,
        dynamic_min_clip_shares=5.0,
        dynamic_max_clip_shares=30.0,
        dynamic_max_net_shares_cap=30.0,
        dynamic_share_step=1.0,
        min_free_balance_usdc=5.0,
        default_sigma_1m_bps=22.0,
        # Intentionally set throttle BELOW default_sigma_1m_bps (22.0) to catch any leak!
        dynamic_vol_throttle_1_bps=15.0,
        dynamic_vol_throttle_1_mult=0.5,
        dynamic_vol_throttle_2_bps=20.0,
        dynamic_vol_throttle_2_mult=0.25,
        pure_poly={"sl_enabled": False},
    )
    t0 = 1_700_000_000 * _NS
    up_id = InstrumentId(Symbol("0xPUREVOL-UP"), Venue("POLYMARKET"))
    dn_id = InstrumentId(Symbol("0xPUREVOL-DN"), Venue("POLYMARKET"))
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        condition_id="0xPUREVOL",
        window_start_ns=t0,
        window_end_ns=t0 + 900 * _NS,
        params=params,
        strategy_id=StrategyId("POLY-PURE-VOLTEST"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)
    sm = strat._create_state_machine(
        condition_id="0xPUREVOL", window_start_ns=t0, window_end_ns=t0 + 900 * _NS
    )
    ctx = _WindowContext(
        condition_id="0xPUREVOL",
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        sm=sm,
    )
    strat._windows["0xPUREVOL"] = ctx
    monkeypatch.setattr(strat, "_account_balance_pair", lambda: (100.0, 100.0))

    dec = strat._refresh_window_sizing(ctx, t0 + 10 * _NS)
    assert dec is not None
    assert dec.vol_mult == pytest.approx(1.0)
    assert "vol_thr" not in dec.reason

