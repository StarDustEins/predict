"""Unit tests for mtf_sniper schema, configs, CLI wiring, and PlaceTakerBuy(BUILD)."""

from __future__ import annotations

import gc
import math
from decimal import Decimal
from pathlib import Path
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
    TraderId,
)
from pydantic import ValidationError
from typer.testing import CliRunner

from poly_mm.backtest import BINANCE_VENUE, _make_binary_option, _make_spot_instrument
from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.sizing import compute_dynamic_sizing
from poly_mm.state_machine import OrderIntent, PlaceTakerBuy, WindowStateMachine
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
NS_PER_SEC = 1_000_000_000
W_START = 1_750_000_000 * NS_PER_SEC
W_END = W_START + 900 * NS_PER_SEC

runner = CliRunner()


class _RecordingNotifier:
    def __init__(self) -> None:
        self.throttled: list[tuple[str, str, float]] = []

    def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> bool:
        self.throttled.append((key, text, min_interval_sec))
        return True


def _build_registered_strategy(
    monkeypatch: pytest.MonkeyPatch,
    params: StrategyParams,
    *,
    notifier: Any | None = None,
    strategy_id_str: str = "SNIPER-TEST-1",
) -> tuple[
    BacktestEngine,
    BuyOnlyFavoriteMMStrategy,
    _WindowContext,
    list[Any],
]:
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("SNIPER-CB-TEST"),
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
        starting_balances=[Money(1000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    cond_id = "0xSNIPER_TEST"
    spot_inst = _make_spot_instrument(params.symbol)
    up_inst = _make_binary_option(cond_id, "101", "Up", W_START, W_END)
    dn_inst = _make_binary_option(cond_id, "102", "Down", W_START, W_END)
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        params=params,
        notifier=notifier,
        strategy_id=StrategyId(strategy_id_str),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strat)

    sm = WindowStateMachine(
        condition_id=cond_id,
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=params,
        vol_estimator=strat._vol_estimator,
    )
    ctx = _WindowContext(cond_id, up_inst.id, dn_inst.id, sm)
    strat._windows[cond_id] = ctx
    strat._inst_to_window[up_inst.id] = (cond_id, "Up")
    strat._inst_to_window[dn_inst.id] = (cond_id, "Down")

    submitted: list[Any] = []
    monkeypatch.setattr(strat, "submit_order", submitted.append)
    return engine, strat, ctx, submitted


# ======================================================================
# 1. Config Loading & Schema Validation
# ======================================================================


@pytest.mark.parametrize(
    ("filename", "expected_interval", "expected_dynamic"),
    [
        ("btc_15m_mtf_sniper_paper.json", 15, False),
        ("btc_15m_mtf_sniper_compounding.json", 15, True),
        ("btc_1h_mtf_sniper_paper.json", 60, False),
        ("btc_1h_mtf_sniper_compounding.json", 60, True),
    ],
)
def test_sniper_configs_load_cleanly(
    filename: str,
    expected_interval: int,
    expected_dynamic: bool,
) -> None:
    cfg_path = CONFIG_DIR / filename
    assert cfg_path.is_file(), f"Missing sniper config {cfg_path}"

    params = load_params(cfg_path)
    assert params.symbol == "BTC"
    assert params.interval_mins == expected_interval
    assert params.strategy_type == "mtf_sniper"
    assert params.ma_enabled is True
    assert params.needs_ma_engine is True
    assert params.dynamic_sizing_enabled is expected_dynamic
    assert ("compounding" in filename) is params.dynamic_sizing_enabled

    # Shared production safety defaults
    assert params.twap_window_sec == pytest.approx(60.0)
    assert params.tp_max_opp_price == pytest.approx(0.0)
    assert params.tp_dust_opp_price == pytest.approx(0.02)
    assert params.tp_taker_max_ask == pytest.approx(0.02)
    assert params.tp_taker_min_notional_usdc == pytest.approx(1.02)
    assert params.tp_min_tau_sec == pytest.approx(30.0)
    assert params.min_order_shares == pytest.approx(5.0)
    assert params.clip_shares == pytest.approx(10.0)
    assert params.max_net_shares == pytest.approx(20.0)
    assert params.sniper_max_entries_per_window == 2

    # Legacy C7 opt-in fields kept at 0.0
    assert params.early_min_fair_sec == 0.0
    assert params.early_min_fair_prob == 0.0
    assert params.entry_signed_30s_cancel_hyst_bps == 0.0
    assert params.ma5_5m_max_counter_trend_atr == 0.0

    # Horizon-specific timing windows
    if expected_interval == 15:
        assert params.sniper_dip_min_open_sec == pytest.approx(60.0)
        assert params.sniper_dip_min_tau_sec == pytest.approx(180.0)
        assert params.sniper_settle_max_tau_sec == pytest.approx(180.0)
        assert params.sniper_settle_min_tau_sec == pytest.approx(8.0)
        assert params.sniper_settle_maker_min_tau_sec == pytest.approx(22.0)
    else:
        assert params.sniper_dip_min_open_sec == pytest.approx(180.0)
        assert params.sniper_dip_min_tau_sec == pytest.approx(360.0)
        assert params.sniper_settle_max_tau_sec == pytest.approx(300.0)
        assert params.sniper_settle_min_tau_sec == pytest.approx(10.0)
        assert params.sniper_settle_maker_min_tau_sec == pytest.approx(30.0)

    if expected_dynamic:
        assert params.dynamic_max_risk_pct == pytest.approx(0.08)
        assert params.dynamic_alpha_high_eq_pct == pytest.approx(0.07)
        assert params.dynamic_alpha_taper_start_usdc == pytest.approx(250.0)
        assert params.dynamic_alpha_taper_end_usdc == pytest.approx(500.0)
        assert params.dynamic_min_clip_shares == pytest.approx(5.0)
        assert params.dynamic_max_clip_shares == pytest.approx(75.0)
        assert params.dynamic_max_net_shares_cap == pytest.approx(150.0)
        assert params.dynamic_min_free_reserve_pct == pytest.approx(0.25)
        assert params.dynamic_max_drawdown_stop_pct == pytest.approx(0.35)
        assert params.paper_initial_bankroll_usdc == pytest.approx(100.0)


def test_needs_ma_engine_and_strategy_init() -> None:
    default_p = StrategyParams()
    assert default_p.strategy_type == "favorite_mm"
    assert default_p.ma_enabled is False
    assert default_p.needs_ma_engine is False

    ma_only = StrategyParams(ma_enabled=True)
    assert ma_only.needs_ma_engine is True

    sniper_without_ma_flag = StrategyParams(strategy_type="mtf_sniper", ma_enabled=False)
    assert sniper_without_ma_flag.needs_ma_engine is True

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=sniper_without_ma_flag,
        strategy_id=StrategyId("SNIPER-MA-INIT"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    assert strat._ma_engine is not None


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"sniper_dip_min_price": 0.75, "sniper_dip_max_price": 0.70},
        {"sniper_settle_min_price": 0.90, "sniper_settle_max_price": 0.85},
        {"sniper_settle_min_tau_sec": 200.0, "sniper_settle_max_tau_sec": 180.0},
        {"sniper_settle_min_tau_sec": 30.0, "sniper_settle_maker_min_tau_sec": 20.0},
        {"sniper_tf_weights_1m_5m_15m_1h": (-0.1, 0.2, 0.4, 0.5)},
        {"sniper_tf_weights_1m_5m_15m_1h": (0.0, 0.0, 0.0, 0.0)},
        {"sniper_tf_weights_1m_5m_15m_1h": (math.nan, 0.2, 0.4, 0.4)},
        {"strategy_type": "unknown_strategy"},
    ],
)
def test_sniper_param_bounds_reject_invalid_values(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        StrategyParams(**bad_kwargs)


# ======================================================================
# 2. PlaceTakerBuy(BUILD) Circuit Breakers, Backoff & Dynamic Sizing Freeze
# ======================================================================


def test_taker_buy_build_obeys_max_session_loss_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notifier = _RecordingNotifier()
    params = StrategyParams(
        strategy_type="mtf_sniper",
        max_session_loss_usdc=10.0,
        min_order_shares=5.0,
    )
    engine, strat, ctx, submitted = _build_registered_strategy(
        monkeypatch, params, notifier=notifier, strategy_id_str="SNIPER-LOSS-1"
    )
    try:
        t0 = W_START + 100 * NS_PER_SEC
        monkeypatch.setattr(strat, "_free_collateral", lambda: 100.0)
        strat._live_cumulative_pnl = -10.50
        strat._live_epoch_pnl = -10.50

        # Simulate an active live position so HARD_SL must still pass through live
        # even after circuit_breaker_loss hot-demotes the strategy to Shadow Paper.
        ctx.sm.up_shares = 10.0

        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Up", 10.0, 0.65, OrderIntent.BUILD)],
            t0,
        )
        assert submitted == []
        assert strat.is_demoted_to_paper is True
        assert ctx.sm.blocked_by_reason.get("circuit_breaker_loss", 0) == 1
        assert len(notifier.throttled) == 1
        assert "circuit_breaker_loss" in notifier.throttled[0][0]
        assert "降级为同进程模拟纸盘" in notifier.throttled[0][1]

        # Risk-reducing HARD_SL taker buy for existing live inventory must still pass through live
        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Down", 10.0, 0.72, OrderIntent.HARD_SL)],
            t0 + NS_PER_SEC,
        )
        assert len(submitted) == 1
        assert submitted[0].side == OrderSide.BUY
        assert submitted[0].tags == ["HARD_SL"]
    finally:
        engine.dispose()


def test_taker_buy_build_obeys_dd_stop_and_freezes_sizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notifier = _RecordingNotifier()
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_compounding.json")
    engine, strat, ctx, submitted = _build_registered_strategy(
        monkeypatch, params, notifier=notifier, strategy_id_str="SNIPER-DD-1"
    )
    try:
        t0 = W_START + 100 * NS_PER_SEC

        # 36% drawdown breaches dynamic_max_drawdown_stop_pct (35%) -> blocks live BUILD
        # and immediately hot-demotes strategy to Shadow Paper instead of pausing it.
        dec_stop = compute_dynamic_sizing(
            equity_usdc=64.0, free_usdc=64.0, peak_equity_usdc=100.0, params=params
        )
        assert dec_stop.pause_build is True
        assert dec_stop.reason == "dd_stop"
        ctx.sm.set_unfrozen_sizing(dec_stop)
        monkeypatch.setattr(strat, "_sizing_balances", lambda: (64.0, 64.0))

        # Active live inventory keeps this window's HARD_SL on the live venue
        ctx.sm.up_shares = 10.0
        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Up", 10.0, 0.65, OrderIntent.BUILD)],
            t0,
        )
        assert submitted == []
        assert strat.is_demoted_to_paper is True
        assert ctx.sm.blocked_by_reason.get("circuit_breaker_dd_stop", 0) == 1
        assert ctx.sm.sizing_frozen is False
        assert any("circuit_breaker_dd_stop" in key for key, _, _ in notifier.throttled)
        assert any("降级为同进程模拟纸盘" in txt for _, txt, _ in notifier.throttled)

        # HARD_SL bypasses dd_stop and does NOT freeze sizing
        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Down", 10.0, 0.78, OrderIntent.HARD_SL)],
            t0 + NS_PER_SEC,
        )
        assert len(submitted) == 1
        assert submitted[0].tags == ["HARD_SL"]
        assert ctx.sm.sizing_frozen is False

        # After manual promotion back to live + healthy equity -> live BUILD submits & freezes
        ctx.sm.up_shares = 0.0
        strat.apply_risk_directive(
            tier="SMALL_LOSS",
            allocated_budget_pct=0.06,
            risk_scale=0.5,
            force_min_bet=True,
            demoted_to_paper=False,
            reason="manual_promote",
        )
        dec_ok = compute_dynamic_sizing(
            equity_usdc=100.0, free_usdc=100.0, peak_equity_usdc=100.0, params=params
        )
        assert dec_ok.pause_build is False
        ctx.sm.set_unfrozen_sizing(dec_ok)
        monkeypatch.setattr(strat, "_sizing_balances", lambda: (100.0, 100.0))

        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Up", 10.0, 0.65, OrderIntent.BUILD)],
            t0 + 2 * NS_PER_SEC,
        )
        assert len(submitted) == 2
        assert submitted[-1].tags == ["BUILD"]
        assert ctx.sm.sizing_frozen is True
    finally:
        engine.dispose()


def test_taker_buy_build_obeys_insufficient_balance_and_reject_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json")
    engine, strat, ctx, submitted = _build_registered_strategy(
        monkeypatch, params, strategy_id_str="SNIPER-BAL-1"
    )
    try:
        t0 = W_START + 100 * NS_PER_SEC

        # Required = 0.65 * 10 + 0.05 = 6.55; free = 6.00 -> blocked
        monkeypatch.setattr(strat, "_free_collateral", lambda: 6.00)
        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Up", 10.0, 0.65, OrderIntent.BUILD)],
            t0,
        )
        assert submitted == []
        assert ctx.sm.blocked_by_reason.get("insufficient_balance", 0) == 1

        # Reject backoff blocks BUILD taker orders, but never HARD_SL / TP_LOCK exits
        monkeypatch.setattr(strat, "_free_collateral", lambda: 100.0)
        ctx.reject_backoff_until_ns = t0 + 10 * NS_PER_SEC

        strat._execute_actions(
            ctx,
            [
                PlaceTakerBuy("Up", 10.0, 0.65, OrderIntent.BUILD),
                PlaceTakerBuy("Down", 10.0, 0.02, OrderIntent.TP_LOCK),
                PlaceTakerBuy("Down", 10.0, 0.78, OrderIntent.HARD_SL),
            ],
            t0 + NS_PER_SEC,
        )
        assert ctx.sm.blocked_by_reason.get("reject_backoff", 0) == 1
        assert [o.tags[0] for o in submitted] == ["TP_LOCK", "HARD_SL"]
    finally:
        engine.dispose()


# ======================================================================
# 3. CLI Dry-Run & Doctor Visibility
# ======================================================================


def test_cli_doctor_and_dry_runs_show_mtf_sniper() -> None:
    gc.collect()
    res_doc = runner.invoke(app, ["doctor"], env={"COLUMNS": "220"})
    assert res_doc.exit_code == 0, res_doc.output
    assert "btc_15m_mtf_sniper_paper.json" in res_doc.output
    assert "btc_15m_mtf_sniper_compounding.json" in res_doc.output
    assert "btc_1h_mtf_sniper_paper.json" in res_doc.output
    assert "btc_1h_mtf_sniper_compounding.json" in res_doc.output
    assert "mtf_sniper" in res_doc.output

    res_paper = runner.invoke(
        app,
        ["paper", "--config", str(CONFIG_DIR / "btc_15m_mtf_sniper_paper.json"), "--dry-run"],
        env={"COLUMNS": "220"},
    )
    assert res_paper.exit_code == 0, res_paper.output
    assert "mtf_sniper" in res_paper.output
    assert "100% Polymarket-Native" in res_paper.output
    gc.collect()

    res_live = runner.invoke(
        app,
        [
            "live",
            "--config",
            str(CONFIG_DIR / "btc_1h_mtf_sniper_compounding.json"),
            "--binance-feed",
            "--dry-run",
        ],
        env={"COLUMNS": "220"},
    )
    assert res_live.exit_code == 0, res_live.output
    assert "mtf_sniper" in res_live.output
    assert "Enabled (warmup skipped in dry-run)" in res_live.output
    gc.collect()
