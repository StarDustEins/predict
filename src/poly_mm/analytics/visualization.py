"""Default backtest visualization engine built on ``nautilus_trader[visualization]``.

Wraps NautilusTrader 2.0's native Plotly tearsheet API
(:func:`nautilus_trader.analysis.tearsheet.create_tearsheet` and
:func:`nautilus_trader.analysis.tearsheet.create_tearsheet_from_stats`) so
Polymarket binary-option backtests render interactive HTML tearsheets (and optional
static Kaleido PNG exports) with accurate off-CLOB settlement equity curves,
drawdowns, returns distributions, rolling Sharpe ratios, and ``PortfolioAnalyzer``
statistics tables.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from nautilus_trader.analysis import (
    GridLayout,
    TearsheetChart,
    TearsheetConfig,
    TearsheetDistributionChart,
    TearsheetDrawdownChart,
    TearsheetEquityChart,
    TearsheetMonthlyReturnsChart,
    TearsheetRollingSharpeChart,
    TearsheetRunInfoChart,
    TearsheetStatsTableChart,
    TearsheetYearlyReturnsChart,
    list_themes,
)
from nautilus_trader.analysis.tearsheet import (
    PLOTLY_AVAILABLE,
    create_tearsheet,
    create_tearsheet_from_stats,
    list_charts,
)
from nautilus_trader.backtest import BacktestEngine

from poly_mm.analytics.metrics import NautilusMetricsReport, analyze_backtest_engine

DEFAULT_TEARSHEET_THEME = "nautilus_dark"
_STATIC_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf"})


def available_themes() -> list[str]:
    """Return valid NautilusTrader 2.0 tearsheet theme names."""
    return list(list_themes())


def available_charts() -> list[str]:
    """Return registered NautilusTrader 2.0 standalone chart names."""
    return list(list_charts())


def _validate_theme(theme: str) -> str:
    """Validate that ``theme`` is a registered NautilusTrader 2.0 theme."""
    valid = available_themes()
    if theme not in valid:
        raise ValueError(
            f"Unknown NautilusTrader tearsheet theme {theme!r}. Valid themes: {', '.join(valid)}"
        )
    return theme


def default_tearsheet_config(
    *,
    title: str = "Poly-MM NautilusTrader Backtest",
    theme: str = DEFAULT_TEARSHEET_THEME,
    height: int = 1400,
    include_run_info: bool = True,
    include_monthly_yearly: bool = False,
) -> TearsheetConfig:
    """Build the default NautilusTrader 2.0 :class:`TearsheetConfig` for Poly-MM.

    Defaults to the ``"nautilus_dark"`` theme (verified via ``list_themes()``) and a
    6-chart layout (run info, stats table, equity curve, drawdown, returns distribution,
    rolling Sharpe) tailored for Polymarket binary-option settlement windows.
    """
    validated_theme = _validate_theme(theme)
    charts: list[TearsheetChart] = []
    if include_run_info:
        charts.append(TearsheetRunInfoChart(title="Run & Account Summary"))
    charts.extend(
        [
            TearsheetStatsTableChart(title="PortfolioAnalyzer Performance"),
            TearsheetEquityChart(title="Settlement Equity Curve"),
            TearsheetDrawdownChart(title="Drawdown (%)"),
            TearsheetDistributionChart(title="Window Returns Distribution"),
            TearsheetRollingSharpeChart(title="Rolling Sharpe Ratio"),
        ]
    )
    if include_monthly_yearly:
        charts.extend(
            [
                TearsheetMonthlyReturnsChart(title="Monthly Returns"),
                TearsheetYearlyReturnsChart(title="Yearly Returns"),
            ]
        )

    n_charts = len(charts)
    if n_charts <= 2:
        layout = GridLayout(rows=1, cols=2, heights=[1.0])
    elif n_charts <= 4:
        layout = GridLayout(rows=2, cols=2, heights=[0.55, 0.45])
    elif n_charts <= 6:
        layout = GridLayout(rows=3, cols=2, heights=[0.42, 0.30, 0.28])
    else:
        layout = GridLayout(rows=4, cols=2, heights=[0.38, 0.24, 0.19, 0.19])

    return TearsheetConfig(
        charts=charts,
        theme=validated_theme,
        layout=layout,
        title=title,
        height=height,
        show_logo=True,
    )


def _with_config_overrides(
    config: TearsheetConfig,
    *,
    theme: str | None,
    title: str,
) -> TearsheetConfig:
    """Apply optional theme/title overrides onto an existing TearsheetConfig."""
    target_theme = _validate_theme(theme) if theme is not None else _validate_theme(config.theme)
    target_title = title if config.title == "NautilusTrader Backtest Results" else config.title
    if target_theme == config.theme and target_title == config.title:
        return config
    return TearsheetConfig(
        charts=list(config.charts),
        theme=target_theme,
        layout=config.layout,
        title=target_title,
        include_benchmark=config.include_benchmark,
        benchmark_name=config.benchmark_name,
        height=config.height,
        show_logo=config.show_logo,
    )


def _engine_has_native_returns(engine: BacktestEngine) -> bool:
    """Return True if a live BacktestEngine already has non-empty native returns."""
    try:
        res = engine.get_result()
        return bool(res.returns_series)
    except Exception:
        return False


def generate_backtest_tearsheet(
    engine: BacktestEngine | None = None,
    *,
    metrics: NautilusMetricsReport | None = None,
    output_path: Path | str = "reports/tearsheet.html",
    title: str = "Poly-MM NautilusTrader Backtest",
    theme: str | None = None,
    config: TearsheetConfig | None = None,
    export_png: bool = False,
    benchmark_returns: pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> Path:
    """Generate a native NautilusTrader 2.0 interactive HTML (or static PNG) tearsheet.

    Uses :func:`create_tearsheet` when a live ``BacktestEngine`` carries native returns
    and no override ``metrics`` are supplied, and :func:`create_tearsheet_from_stats`
    whenever a :class:`NautilusMetricsReport` is provided (or when off-CLOB binary
    settlements leave native engine returns empty).

    Supports static image export via Kaleido when ``output_path`` ends with ``.png``
    (or another static image suffix) or when ``export_png=True`` (which additionally
    writes a sibling ``.png`` next to the HTML tearsheet).
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError(
            "plotly is required for NautilusTrader visualization. "
            "Install it with `uv sync` (nautilus-trader[visualization])."
        )

    if engine is None and metrics is None:
        raise ValueError("Provide at least one of `engine` or `metrics` to generate a tearsheet.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_theme = theme or (config.theme if config is not None else DEFAULT_TEARSHEET_THEME)
    if config is None:
        effective_config = default_tearsheet_config(title=title, theme=resolved_theme)
    else:
        effective_config = _with_config_overrides(config, theme=theme, title=title)

    def _render_to(target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if metrics is not None:
            create_tearsheet_from_stats(
                stats_pnls=metrics.stats_pnls,
                stats_returns=metrics.stats_returns,
                stats_general=metrics.stats_general,
                returns=metrics.window_returns_series,
                output_path=str(target_path),
                title=title,
                config=effective_config,
                benchmark_returns=benchmark_returns,
                benchmark_name=benchmark_name,
                run_info=metrics.run_info or None,
                account_info=metrics.account_info or None,
                engine=engine,
            )
            return

        assert engine is not None
        if _engine_has_native_returns(engine):
            create_tearsheet(
                engine=engine,
                output_path=str(target_path),
                title=title,
                config=effective_config,
                benchmark_returns=benchmark_returns,
                benchmark_name=benchmark_name,
            )
            return

        derived = analyze_backtest_engine(engine)
        create_tearsheet_from_stats(
            stats_pnls=derived.stats_pnls,
            stats_returns=derived.stats_returns,
            stats_general=derived.stats_general,
            returns=derived.window_returns_series,
            output_path=str(target_path),
            title=title,
            config=effective_config,
            benchmark_returns=benchmark_returns,
            benchmark_name=benchmark_name,
            run_info=derived.run_info or None,
            account_info=derived.account_info or None,
            engine=engine,
        )

    _render_to(out_path)

    if export_png and out_path.suffix.lower() not in _STATIC_IMAGE_SUFFIXES:
        _render_to(out_path.with_suffix(".png"))

    return out_path
