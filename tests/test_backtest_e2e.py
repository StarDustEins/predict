"""End-to-end tests for NautilusTrader 2.0 backtest harness, ablation suite, configs, and CLI."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import poly_mm
from poly_mm.backtest import BacktestSummary, MarketRegime, run_ablation_suite, run_backtest
from poly_mm.cli import app
from poly_mm.config import StrategyParams, load_params

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
runner = CliRunner()


# ======================================================================
# 1. Public Exports & All 4 Production Configs
# ======================================================================


def test_public_package_exports() -> None:
    expected = (
        "StrategyParams",
        "BuyOnlyMMConfig",
        "BuyOnlyFavoriteMMStrategy",
        "BatchMergeRedeemWorker",
        "build_live_node",
        "run_backtest",
        "run_ablation_suite",
    )
    for name in expected:
        assert hasattr(poly_mm, name), f"poly_mm missing public export: {name}"


@pytest.mark.parametrize(
    "filename",
    [
        "btc_5m_paper.json",
        "btc_5m_small.json",
        "btc_5m_full.json",
        "btc_15m.json",
        "btc_1h.json",
    ],
)
def test_all_production_configs_load_via_load_params(filename: str) -> None:
    path = CONFIG_DIR / filename
    params = load_params(path)
    assert isinstance(params, StrategyParams)
    assert params.symbol == "BTC"
    assert params.interval_mins in (5, 15, 60)
    assert 0.0 < params.max_pyramid_cents <= 0.20
    assert 0.0 < params.soft_sl_loss_cents < params.hard_sl_loss_cents < 1.0
    assert 0.5 < params.entry_cutoff_pct < 1.0
    assert params.max_entry_elapsed_sec() > params.min_open_sec
    assert params.chop_filter_enabled is False
    assert params.twap_window_sec == 60.0
    assert params.vol_iv_scale == pytest.approx(0.80)


# ======================================================================
# 2. NautilusTrader 2.0 BacktestEngine E2E & Historical Spot File
# ======================================================================


def test_run_backtest_e2e_zero_sells_and_sane_metrics() -> None:
    params = load_params(CONFIG_DIR / "btc_5m_small.json")
    summary = run_backtest(
        params,
        cancel_latency_ms=50,
        base_latency_ms=20,
        n_windows=8,
        seed=42,
    )

    assert isinstance(summary, BacktestSummary)
    assert summary.n_windows == 8
    assert summary.sell_orders_submitted == 0
    assert summary.orders_submitted > 0
    assert summary.maker_fills > 0
    assert summary.merged_shares > 0.0
    assert summary.cash_recycled == pytest.approx(summary.merged_shares)
    assert 0.0 <= summary.win_rate <= 1.0
    assert 0.0 < summary.maker_ratio <= 1.0
    assert summary.max_drawdown >= 0.0
    assert set(summary.regime_breakdown.keys()) == {
        MarketRegime.CLEAN_TREND.value,
        MarketRegime.SINGLE_REVERSAL.value,
        MarketRegime.MULTI_FLIP_WHIPSAW.value,
        MarketRegime.TOXIC_SPOT_SHOCK.value,
    }
    assert summary.cancels_by_reason.get("cancel_on_move_500ms", 0) >= 1
    assert all(w.sell_orders_submitted == 0 for w in summary.windows)


def test_run_backtest_with_spot_file_ingestion(tmp_path: Path) -> None:
    # Synthesize 2 consecutive 5m windows (600 1s Binance bars)
    base_ts = 1_735_689_600
    bars: dict[str, list[float]] = {}
    px = 100_000.0
    for sec in range(601):
        # Window 0 trends up cleanly; Window 1 trends down cleanly
        step = 1.8 if sec < 300 else -1.8
        px = round(px + step, 2)
        bars[str(base_ts + sec)] = [px, px + 1.0, px - 1.0, px, 1.25]

    spot_path = tmp_path / "btc_1s_bars.json"
    spot_path.write_text(json.dumps(bars), encoding="utf-8")

    params = load_params(CONFIG_DIR / "btc_5m_small.json")
    summary = run_backtest(params, n_windows=2, spot_file=str(spot_path))

    assert summary.n_windows == 2
    assert summary.sell_orders_submitted == 0
    assert summary.orders_submitted > 0
    assert MarketRegime.HISTORICAL_SPOT.value in summary.regime_breakdown


# ======================================================================
# 3. 4-Scenario Latency & Risk-Guard Ablation Suite
# ======================================================================


def test_run_ablation_suite_four_scenarios_and_edge() -> None:
    # Synthetic shock fixture quotes ~1c below fair; relax discount to 0.00 so no_com gets filled
    params = load_params(CONFIG_DIR / "btc_5m_small.json").model_copy(
        update={"max_fair_overpay": 0.0}
    )
    summaries = run_ablation_suite(params, n_windows=8, seed=42)

    assert len(summaries) == 4
    by_name = {s.name: s for s in summaries}
    assert set(by_name.keys()) == {
        "baseline_slow_2000ms",
        "upgraded_fast_50ms",
        "ablation_no_cancel_on_move",
        "ablation_unlimited_flips",
    }

    for s in summaries:
        assert s.n_windows == 8
        assert s.sell_orders_submitted == 0
        assert s.orders_submitted > 0

    baseline = by_name["baseline_slow_2000ms"]
    upgraded = by_name["upgraded_fast_50ms"]
    no_com = by_name["ablation_no_cancel_on_move"]
    unlim_flips = by_name["ablation_unlimited_flips"]

    # Upgraded 50ms strictly improves total PnL & drawdown over 2000ms unguarded baseline
    assert upgraded.total_pnl > baseline.total_pnl
    assert upgraded.max_drawdown < baseline.max_drawdown
    assert upgraded.total_flips < baseline.total_flips
    assert upgraded.maker_ratio >= baseline.maker_ratio

    # Cancel-on-Move isolates toxic_spot_shock protection
    shock_reg = MarketRegime.TOXIC_SPOT_SHOCK.value
    assert upgraded.regime_breakdown[shock_reg].net_pnl > no_com.regime_breakdown[shock_reg].net_pnl

    # max_flips=1 isolates reversal/whipsaw bleed
    assert upgraded.total_pnl > unlim_flips.total_pnl
    assert upgraded.total_flips < unlim_flips.total_flips


# ======================================================================
# 4. Typer CLI End-to-End Tests
# ======================================================================


def test_cli_version() -> None:
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0, res.output
    assert "poly-mm" in res.output
    assert "nautilus_trader" in res.output
    assert "polymarket-client" in res.output


def test_cli_doctor() -> None:
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0, res.output
    assert "eu-west-1" in res.output
    assert "btc_5m_small.json" in res.output
    assert "btc_1h.json" in res.output


def test_cli_backtest_single_and_ablation() -> None:
    res_single = runner.invoke(
        app,
        ["backtest", "--config", str(CONFIG_DIR / "btc_5m_small.json"), "--windows", "4"],
    )
    assert res_single.exit_code == 0, res_single.output
    assert "Backtest Summary" in res_single.output
    assert "Per-Regime Breakdown" in res_single.output

    res_ablation = runner.invoke(
        app,
        [
            "backtest",
            "--config",
            str(CONFIG_DIR / "btc_5m_small.json"),
            "--ablation",
            "--windows",
            "4",
        ],
    )
    assert res_ablation.exit_code == 0, res_ablation.output
    assert "baseline_slow_2000ms" in res_ablation.output
    assert "upgraded_fast_50ms" in res_ablation.output
    assert "ablation_no_cancel_on_move" in res_ablation.output
    assert "ablation_unlimited_flips" in res_ablation.output


def test_cli_test_merge_dry_run() -> None:
    res = runner.invoke(
        app,
        ["test-merge", "--condition-id", "0xabc", "--shares", "10", "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    assert "DRY-RUN" in res.output
    assert "0xabc" in res.output
    assert "10.0000" in res.output


def test_cli_live_dry_run() -> None:
    # Ensure any LiveNode from earlier unit tests in the same process is released
    gc.collect()
    res = runner.invoke(
        app,
        ["live", "--config", str(CONFIG_DIR / "btc_5m_small.json"), "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    assert "LiveNode Dry-Run Validation" in res.output
    assert "BuyOnlyFavoriteMMStrategy" in res.output
    assert "DryRunRelayerBackend" in res.output
