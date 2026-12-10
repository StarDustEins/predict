"""Tests for multi-strategy LiveNode isolation, series_ids discovery, and micro-live configs."""

from __future__ import annotations

from pathlib import Path

import pytest
from nautilus_trader.model import InstrumentId, StrategyId
from typer.testing import CliRunner

from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, load_params
from poly_mm.node import (
    POLYMARKET_UPDOWN_SERIES_IDS,
    build_polymarket_multi_interval_instrument_config,
)
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy
from poly_mm.telegram import format_fill_alert, format_window_alert

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_micro_live_sniper_configs_minimal_stake_and_isolation() -> None:
    c15 = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_micro_live.json")
    c60 = load_params(CONFIG_DIR / "btc_1h_mtf_sniper_micro_live.json")

    for cfg, iv, theta, min_sig in (
        (c15, 15, 0.05, 10.0),
        (c60, 60, 0.01, 18.0),
    ):
        assert cfg.strategy_type == "mtf_sniper"
        assert cfg.symbol == "BTC"
        assert cfg.interval_mins == iv
        assert cfg.taker_fee_theta == pytest.approx(theta)
        assert cfg.min_sigma_1m_bps == pytest.approx(min_sig)
        # Strict Polymarket minimal stake: 5 shares / 1 entry / fixed static sizing
        assert cfg.clip_shares == pytest.approx(5.0)
        assert cfg.max_net_shares == pytest.approx(5.0)
        assert cfg.min_order_shares == pytest.approx(5.0)
        assert cfg.sniper_max_entries_per_window == 1
        assert cfg.dynamic_sizing_enabled is False
        # Independent capital circuit breakers
        assert cfg.min_free_balance_usdc == pytest.approx(20.0)
        assert cfg.max_session_loss_usdc == pytest.approx(15.0)
        assert cfg.needs_ma_engine is True


def test_multi_interval_instrument_config_uses_verified_series_ids() -> None:
    single = build_polymarket_multi_interval_instrument_config([("BTC", 5)])
    assert single.event_slug_builder is not None
    assert single.series_ids is None

    multi = build_polymarket_multi_interval_instrument_config(
        [("BTC", 5), ("BTC", 15), ("BTC", 60)]
    )
    assert multi.series_ids == [
        POLYMARKET_UPDOWN_SERIES_IDS[("btc", 5)],
        POLYMARKET_UPDOWN_SERIES_IDS[("btc", 15)],
        POLYMARKET_UPDOWN_SERIES_IDS[("btc", 60)],
    ]
    assert multi.use_gamma_markets is True

    with pytest.raises(ValueError, match="series_id"):
        build_polymarket_multi_interval_instrument_config([("DOGE", 5), ("DOGE", 15)])


def test_sibling_collateral_isolation_protects_c7_equity() -> None:
    c5 = load_params(CONFIG_DIR / "btc_5m_compounding_ma_merge.json")
    c15 = load_params(CONFIG_DIR / "btc_15m_mtf_sniper_micro_live.json")
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")

    s15 = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=c15,
            strategy_id=StrategyId("POLY-SNIPER-BTC15M"),
        )
    )
    # Simulate $3.25 locked in a 15m sniper position (e.g. pending redeem or recycled credit)
    s15._pending_redeem_usdc["0x15m"] = (3.25, 1e18)
    s15._live_cumulative_pnl = 1.50

    s5 = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            params=c5,
            sibling_locked_collateral_fn=s15.locked_collateral_usdc,
            sibling_cumulative_pnl_fn=lambda: s15._live_cumulative_pnl,
            strategy_id=StrategyId("POLY-MM-BTC5M"),
        )
    )
    s5._live_cumulative_pnl = 25.40
    # Mock wallet free cash dropped by $3.25 from $65.00 to $61.75
    s5._free_collateral = lambda: 61.75  # type: ignore[method-assign]
    s5._account_balance_pair = lambda: (61.75, 61.75)  # type: ignore[method-assign]

    bal = s5._sizing_balances()
    assert bal is not None
    equity, free_cash = bal
    assert free_cash == pytest.approx(61.75)
    assert equity == pytest.approx(65.00)
    assert s5._sizing_cumulative_pnl() == pytest.approx(26.90)


def test_telegram_strategy_label_separates_sniper_from_c7() -> None:
    msg_c7 = format_window_alert(
        mode="LIVE",
        time_bj="2026-12-06 23:00:00",
        symbol="BTC",
        interval_mins=5,
        amount_usdc=5.0,
        net_pnl=1.2,
    )
    assert "🎯 BTC 5m" in msg_c7
    assert "🧩" not in msg_c7

    msg_sniper = format_window_alert(
        mode="LIVE",
        time_bj="2026-12-06 23:00:00",
        symbol="BTC",
        interval_mins=15,
        amount_usdc=3.0,
        net_pnl=2.0,
        strategy_label="Sniper",
    )
    assert "\n🧩 Sniper\n🎯 BTC 15m\n" in msg_sniper

    fill_sniper = format_fill_alert(
        mode="LIVE",
        time_bj="2026-12-06 23:00:00",
        symbol="BTC",
        interval_mins=60,
        outcome="Up",
        amount_usdc=3.10,
        price=0.62,
        qty=5.0,
        intent="BUILD",
        strategy_label="Sniper",
    )
    assert "\n🧩 Sniper\n🎯 BTC 60m · 买Up\n" in fill_sniper


def test_cli_live_dry_run_multi_strategy_5m_15m_1h() -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "live",
            "--config",
            str(CONFIG_DIR / "btc_5m_compounding_ma_merge.json"),
            "--config",
            str(CONFIG_DIR / "btc_15m_mtf_sniper_micro_live.json"),
            "--config",
            str(CONFIG_DIR / "btc_1h_mtf_sniper_micro_live.json"),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "POLY-MM-BTC5M" in result.output
    assert "POLY-SNIPER-BTC15M" in result.output
    assert "POLY-SNIPER-BTC60M" in result.output
    assert "cid-routed (3 isolated strategies)" in result.output
