"""End-to-end tests for native NautilusTrader 2.0 analytics, visualization, and catalog backtest."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from nautilus_trader.analysis import PortfolioAnalyzer
from nautilus_trader.model import Currency, Money, PositionId

from poly_mm.analytics import (
    DEFAULT_TEARSHEET_THEME,
    PLOTLY_AVAILABLE,
    FrameworkBacktestResult,
    NautilusMetricsReport,
    analyze_backtest_engine,
    available_charts,
    available_themes,
    default_tearsheet_config,
    generate_backtest_tearsheet,
    load_catalog_windows,
    register_default_polymarket_statistics,
    run_framework_backtest,
    write_windows_to_catalog,
)
from poly_mm.analytics.catalog_backtest import _run_window_engine
from poly_mm.backtest import BacktestSummary, generate_multi_regime_windows
from poly_mm.config import StrategyParams
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy


def _assert_all_finite(mapping: dict[str, object]) -> None:
    for key, val in mapping.items():
        if isinstance(val, dict):
            _assert_all_finite(val)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            assert math.isfinite(float(val)), f"Non-finite statistic {key!r}: {val!r}"


def _pure_poly_params() -> StrategyParams:
    return StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="pure_poly",
        strategy_label="PurePoly-Test-5m",
        clip_shares=10.0,
        max_net_shares=20.0,
        pure_poly={
            "entry_mode": "taker_fak",
            "entry_start_sec": 15.0,
            "entry_cutoff_sec": 30.0,
            "entry_min_price": 0.55,
            "entry_max_price": 0.95,
            "min_lead_hold_sec": 3.0,
            "max_book_spread": 0.10,
            "book_whipsaw_max_crosses": 5,
        },
    )


def _favorite_mm_params() -> StrategyParams:
    return StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="favorite_mm",
        strategy_label="FavoriteMM-Test-5m",
        clip_shares=15.0,
        max_net_shares=45.0,
    )


def _twap_endgame_params() -> StrategyParams:
    return StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="twap_endgame",
        strategy_label="TwapEndgame-Test-5m",
        clip_shares=10.0,
        max_net_shares=10.0,
        entry_min_price=0.90,
        entry_max_price=0.985,
        twap_endgame={
            "interval_mins": 5,
            "twap_window_sec": 30.0,
            "entry_last_sec": 180.0,
            "cancel_cutoff_sec": 5.0,
            "min_open_twap_coverage_sec": 5.0,
            "min_closing_twap_coverage_frac": 0.10,
            "min_z_score": 1.0,
            "cancel_z_score": 0.5,
            "min_p_true": 0.85,
            "cancel_p_true": 0.80,
            "min_book_mid": 0.85,
            "max_book_spread": 0.10,
            "min_entry_price": 0.90,
            "max_entry_price": 0.985,
            "min_maker_ev": 0.0,
            "min_taker_ev": 0.0,
            "basis_buffer_bps": 0.0,
            "order_size": 10.0,
            "max_net_shares": 10.0,
        },
    )


def test_plotly_available_and_tearsheet_config_validation() -> None:
    assert PLOTLY_AVAILABLE is True
    themes = available_themes()
    assert DEFAULT_TEARSHEET_THEME in themes
    assert "plotly_white" in themes
    charts = available_charts()
    assert {"equity", "drawdown", "distribution", "rolling_sharpe"}.issubset(set(charts))

    cfg = default_tearsheet_config(title="Custom Title", theme="plotly_white", height=1200)
    assert cfg.theme == "plotly_white"
    assert cfg.height == 1200
    assert "stats_table" in cfg.chart_names
    assert "equity" in cfg.chart_names
    assert "drawdown" in cfg.chart_names

    with pytest.raises(ValueError, match="Unknown NautilusTrader tearsheet theme"):
        default_tearsheet_config(theme="nonexistent_theme_xyz")


def test_register_default_polymarket_statistics_on_native_analyzer() -> None:
    analyzer = PortfolioAnalyzer()
    register_default_polymarket_statistics(analyzer)

    pusd = Currency.from_str("pUSD")
    base_ns = 1_735_689_600_000_000_000
    day_ns = 86_400_000_000_000
    samples = [(0.025, 25.0), (-0.010, -10.0), (0.030, 30.0), (-0.005, -5.0), (0.015, 15.0)]
    for i, (ret, pnl) in enumerate(samples):
        ts = base_ns + i * day_ns
        analyzer.add_return(ts, ret)
        analyzer.add_trade(PositionId(f"SYN-{i}"), ts, Money(pnl, pusd))

    stats_pnls = analyzer.get_performance_stats_pnls(pusd, None)
    stats_returns = analyzer.get_performance_stats_returns()

    for key in ("Win Rate", "Expectancy", "Avg Winner", "Avg Loser"):
        assert key in stats_pnls
        assert math.isfinite(stats_pnls[key])

    for key in (
        "Sharpe Ratio (252 days)",
        "Sortino Ratio (252 days)",
        "Calmar Ratio (252 days)",
        "Max Drawdown",
        "Profit Factor",
        "Average (Return)",
        "Returns Volatility (252 days)",
        "Risk Return Ratio",
    ):
        assert key in stats_returns
        assert math.isfinite(stats_returns[key])


def test_analyze_backtest_engine_pure_poly_and_favorite_mm() -> None:
    windows = generate_multi_regime_windows(n_windows=8, seed=42, interval_mins=5, symbol="BTC")

    for params in (_favorite_mm_params(), _pure_poly_params()):
        win_results = []
        win_end_ns = []
        last_engine = None
        try:
            for idx, window in enumerate(windows):
                engine, res = _run_window_engine(
                    window,
                    params,
                    strategy_cls=BuyOnlyFavoriteMMStrategy,
                    cancel_latency_ms=50,
                    base_latency_ms=20,
                )
                win_results.append(res)
                win_end_ns.append(window.end_ns)
                if idx == len(windows) - 1:
                    last_engine = engine
                else:
                    engine.dispose()

            assert last_engine is not None
            report = analyze_backtest_engine(
                last_engine,
                window_results=win_results,
                window_timestamps_ns=win_end_ns,
                initial_bankroll_usdc=1000.0,
                currency_code="pUSD",
            )
            assert isinstance(report, NautilusMetricsReport)
            assert "pUSD" in report.stats_pnls
            pnl_stats = report.stats_pnls["pUSD"]
            for key in (
                "PnL (total)",
                "PnL% (total)",
                "Win Rate",
                "Expectancy",
                "Avg Winner",
                "Avg Loser",
            ):
                assert key in pnl_stats
            for key in (
                "Sharpe Ratio (252 days)",
                "Sortino Ratio (252 days)",
                "Calmar Ratio (252 days)",
                "Max Drawdown",
                "Profit Factor",
                "Average (Return)",
                "Returns Volatility (252 days)",
                "Risk Return Ratio",
            ):
                assert key in report.stats_returns

            _assert_all_finite(report.stats_pnls)
            _assert_all_finite(report.stats_returns)
            _assert_all_finite(report.stats_general)

            assert isinstance(report.window_returns_series, pd.Series)
            assert len(report.window_returns_series) == len(windows)
            assert isinstance(report.equity_curve_series, pd.Series)
            assert len(report.equity_curve_series) == len(windows) + 1
            assert report.orders_count > 0
            assert report.fills_count > 0

            # Strict JSON serialization check (rejects NaN / Infinity)
            payload = report.to_dict()
            encoded = json.dumps(payload, allow_nan=False)
            assert "Sharpe Ratio (252 days)" in encoded

            # Pure engine call (window_results=None) must also succeed without crash
            engine_only_report = analyze_backtest_engine(last_engine, currency_code="pUSD")
            _assert_all_finite(engine_only_report.stats_returns)
        finally:
            if last_engine is not None:
                last_engine.dispose()


def test_generate_backtest_tearsheet_html_and_png(tmp_path: Path) -> None:
    res = run_framework_backtest(
        _pure_poly_params(),
        n_windows=8,
        seed=42,
        initial_bankroll_usdc=1000.0,
    )

    html_out = tmp_path / "nested" / "reports" / "poly_tearsheet.html"
    saved_html = generate_backtest_tearsheet(
        metrics=res.metrics,
        output_path=html_out,
        title="Poly-MM Native Tearsheet Test",
        theme="nautilus_dark",
    )
    assert saved_html == html_out
    assert saved_html.exists()
    html_text = saved_html.read_text(encoding="utf-8")
    assert saved_html.stat().st_size > 10_000
    assert "plotly" in html_text.lower()
    assert "NautilusTrader" in html_text
    assert "Settlement Equity Curve" in html_text
    assert "PortfolioAnalyzer Performance" in html_text

    png_out = tmp_path / "images" / "poly_tearsheet.png"
    saved_png = generate_backtest_tearsheet(
        metrics=res.metrics,
        output_path=png_out,
        title="Poly-MM PNG Tearsheet Test",
        theme="plotly_white",
    )
    assert saved_png == png_out
    assert saved_png.exists()
    raw_bytes = saved_png.read_bytes()
    assert len(raw_bytes) > 10_000
    assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_run_framework_backtest_e2e_pure_poly_and_twap_endgame(tmp_path: Path) -> None:
    pure_html = tmp_path / "pure_poly_report.html"
    pure_res = run_framework_backtest(
        _pure_poly_params(),
        n_windows=8,
        seed=42,
        base_latency_ms=30,
        cancel_latency_ms=50,
        initial_bankroll_usdc=1000.0,
        output_tearsheet=pure_html,
        tearsheet_theme="nautilus_dark",
    )
    assert isinstance(pure_res, FrameworkBacktestResult)
    assert isinstance(pure_res.summary, BacktestSummary)
    assert pure_res.summary.sell_orders_submitted == 0
    assert pure_res.summary.n_windows == 8
    assert pure_res.summary.orders_submitted > 0
    assert pure_res.tearsheet_path == pure_html
    assert pure_html.exists() and pure_html.stat().st_size > 10_000
    json.dumps(pure_res.metrics.to_dict(), allow_nan=False)

    twap_html = tmp_path / "twap_endgame_report.html"
    twap_res = run_framework_backtest(
        _twap_endgame_params(),
        n_windows=8,
        seed=42,
        base_latency_ms=30,
        cancel_latency_ms=50,
        initial_bankroll_usdc=1000.0,
        output_tearsheet=twap_html,
        tearsheet_theme="nautilus",
    )
    assert isinstance(twap_res, FrameworkBacktestResult)
    assert twap_res.summary.sell_orders_submitted == 0
    assert twap_res.summary.n_windows == 8
    assert twap_res.tearsheet_path == twap_html
    assert twap_html.exists() and twap_html.stat().st_size > 10_000
    _assert_all_finite(twap_res.metrics.stats_pnls)
    _assert_all_finite(twap_res.metrics.stats_returns)
    json.dumps(twap_res.metrics.to_dict(), allow_nan=False)


def test_run_framework_backtest_parquet_catalog_and_streaming(tmp_path: Path) -> None:
    windows = generate_multi_regime_windows(n_windows=4, seed=7, interval_mins=5, symbol="BTC")
    catalog_dir = tmp_path / "catalog"
    streaming_dir = tmp_path / "streaming"
    tearsheet_file = tmp_path / "catalog_report.html"

    written_path = write_windows_to_catalog(windows, catalog_dir)
    assert written_path == catalog_dir

    loaded = load_catalog_windows(catalog_dir, symbol="BTC", interval_mins=5)
    assert len(loaded) == len(windows)
    assert all(len(w.ticks) > 0 for w in loaded)

    res = run_framework_backtest(
        _favorite_mm_params(),
        windows=None,
        catalog_path=catalog_dir,
        streaming_path=streaming_dir,
        initial_bankroll_usdc=1000.0,
        output_tearsheet=tearsheet_file,
    )
    assert res.summary.n_windows == len(windows)
    assert res.summary.sell_orders_submitted == 0
    assert res.catalog_path == catalog_dir
    assert res.streaming_path == streaming_dir
    assert streaming_dir.exists()
    assert res.tearsheet_path == tearsheet_file
    assert tearsheet_file.exists() and tearsheet_file.stat().st_size > 10_000
    _assert_all_finite(res.metrics.stats_pnls)
    _assert_all_finite(res.metrics.stats_returns)
    json.dumps(res.metrics.to_dict(), allow_nan=False)
