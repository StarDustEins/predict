"""Config validation, PaperBuyOnlyMMStrategy instantiation, and CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from nautilus_trader.model import InstrumentId
from typer.testing import CliRunner

from btc5m_buyonly.cli import app
from btc5m_buyonly.config import BuyOnlyMMConfig, load_params
from btc5m_buyonly.paper import PaperBuyOnlyMMStrategy
from btc5m_buyonly.storage import TradeStore
from btc5m_buyonly.strategy import NoOpNotifier
from btc5m_buyonly.telegram import (
    TelegramNotifier,
    format_fill_alert,
    format_stats_summary,
    format_window_alert,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SEG1_CFG = (
    REPO_ROOT
    / "archive"
    / "20261206-07-profit-period"
    / "segment1_20261206-btc5m-buyonly"
    / "config"
    / "btc_5m_compounding_ma_merge.json"
)


def test_configs_strict_validation_and_exact_fidelity() -> None:
    seg1_path = PKG_ROOT / "configs" / "btc_5m_dec6_segment1.json"
    v42_path = PKG_ROOT / "configs" / "btc_5m_dec6am_v42.json"

    assert json.loads(seg1_path.read_text(encoding="utf-8")) == json.loads(
        ARCHIVE_SEG1_CFG.read_text(encoding="utf-8")
    )

    p_seg1 = load_params(seg1_path)
    assert p_seg1.symbol == "BTC"
    assert p_seg1.interval_mins == 5
    assert p_seg1.ma_enabled is True
    assert p_seg1.dynamic_sizing_enabled is True
    assert p_seg1.entry_max_price == pytest.approx(0.82)

    p_v42 = load_params(v42_path)
    assert p_v42.symbol == "BTC"
    assert p_v42.interval_mins == 5
    assert p_v42.clip_shares == pytest.approx(5.0)
    assert p_v42.max_net_shares == pytest.approx(10.0)
    assert p_v42.entry_max_price == pytest.approx(0.92)
    assert p_v42.max_fair_overpay == pytest.approx(-0.02)
    assert p_v42.ma_enabled is False
    assert p_v42.dynamic_sizing_enabled is False
    assert p_v42.tp_max_opp_price == pytest.approx(0.08)
    assert p_v42.max_flips == 0

    seg1_5u_path = PKG_ROOT / "configs" / "btc_5m_dec6_segment1_5u.json"
    p_5u = load_params(seg1_5u_path)
    assert p_5u.clip_shares == pytest.approx(5.0)
    assert p_5u.max_net_shares == pytest.approx(5.0)
    assert p_5u.dynamic_sizing_enabled is False
    assert p_5u.ma_enabled is True
    assert p_5u.entry_max_price == pytest.approx(0.82)
    assert p_5u.max_net_shares * p_5u.entry_max_price <= 5.0


def test_telegram_formatters_and_disabled_notifier() -> None:
    notifier = TelegramNotifier.from_env(env={}, enabled=True)
    assert notifier.enabled is False
    assert notifier.send("ignored") is False
    notifier.stop(wait_sec=0.5)

    fill_txt = format_fill_alert(
        mode="PAPER",
        time_bj="12-10 19:00:01",
        symbol="BTC",
        interval_mins=5,
        outcome="Up",
        amount_usdc=3.40,
        price=0.68,
        qty=5.0,
        intent="BUILD",
    )
    assert "独立Seg1-5u" in fill_txt
    assert "$3.40" in fill_txt

    win_txt = format_window_alert(
        mode="PAPER",
        time_bj="12-10 19:05:05",
        symbol="BTC",
        interval_mins=5,
        amount_usdc=3.40,
        net_pnl=1.60,
        cumulative_pnl=1.60,
        wins=1,
        losses=0,
    )
    assert "+$1.60" in win_txt
    assert "100.0%" in win_txt

    summary_txt = format_stats_summary(
        mode="PAPER",
        time_bj="12-10 19:30:00",
        symbol="BTC",
        interval_mins=5,
        traded_windows=4,
        wins=3,
        losses=1,
        total_volume=13.5,
        total_pnl=2.1,
        maker_fills=4,
        taker_fills=0,
        merged_shares=0.0,
        max_drawdown=1.5,
    )
    assert "统计汇总" in summary_txt
    assert "75.0%" in summary_txt


def test_paper_strategy_instantiation_with_noop_notifier(tmp_path: Path) -> None:
    params = load_params(PKG_ROOT / "configs" / "btc_5m_dec6am_v42.json")
    db_path = tmp_path / "paper_trades.db"
    store = TradeStore(db_path)
    try:
        cfg = BuyOnlyMMConfig(
            spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
            params=params,
            store=store,
        )
        strat = PaperBuyOnlyMMStrategy(cfg, data_dir=tmp_path / "paper")
        assert isinstance(strat._notifier, NoOpNotifier)
        assert strat._notifier.enabled is False
        assert strat._tg_send("noop") is None
        assert strat.get_paper_summary()["symbol"] == "BTC"
    finally:
        store.close(wait_sec=5.0)


def test_cli_surface_doctor_and_stats_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()

    # Verify minimal CLI exposes only the 4 required commands
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("live", "paper", "stats", "doctor"):
        assert cmd in help_res.stdout
    for removed in ("backtest", "test-merge", "test-tg"):
        assert removed not in help_res.stdout

    # Run doctor from standalone package directory so configs/*.json are discovered
    monkeypatch.chdir(PKG_ROOT)
    doc_res = runner.invoke(app, ["doctor"])
    assert doc_res.exit_code == 0, doc_res.stdout
    assert "btc_5m_dec6_segment1.json" in doc_res.stdout
    assert "btc_5m_dec6am_v42.json" in doc_res.stdout

    # Dry-run paper & live wiring smoke checks
    paper_dry = runner.invoke(
        app,
        [
            "paper",
            "--config",
            "configs/btc_5m_dec6am_v42.json",
            "--dry-run",
            "--data-dir",
            str(tmp_path / "p"),
        ],
    )
    assert paper_dry.exit_code == 0, paper_dry.stdout

    live_dry = runner.invoke(
        app,
        ["live", "--config", "configs/btc_5m_dec6_segment1.json", "--dry-run"],
    )
    assert live_dry.exit_code == 0, live_dry.stdout

    # Stats on valid temp DB exits 0; missing DB exits 1
    temp_db = tmp_path / "stats_smoke.db"
    store = TradeStore(temp_db)
    store.record_window_result(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xsmoke",
        winner="Up",
        resolution_source="twap_close",
        side_traded="Up",
        spot_open=98000.0,
        spot_close=98050.0,
        up_shares=5.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=3.0,
        total_fees=0.0,
        payout=5.0,
        net_pnl=2.0,
        cumulative_pnl=2.0,
        maker_fills=1,
        taker_fills=0,
        flips=0,
    )
    store.close(wait_sec=5.0)

    stats_ok = runner.invoke(app, ["stats", "--db-path", str(temp_db)])
    assert stats_ok.exit_code == 0, stats_ok.stdout
    assert "+2.00" in stats_ok.stdout

    stats_missing = runner.invoke(app, ["stats", "--db-path", str(tmp_path / "does_not_exist.db")])
    assert stats_missing.exit_code == 1
