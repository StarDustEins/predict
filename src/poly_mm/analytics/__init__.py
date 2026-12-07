"""Native NautilusTrader 2.0 portfolio analytics, visualization, and backtest runner."""

from poly_mm.analytics.catalog_backtest import (
    FrameworkBacktestResult,
    load_catalog_windows,
    run_framework_backtest,
    write_windows_to_catalog,
)
from poly_mm.analytics.metrics import (
    NautilusMetricsReport,
    analyze_backtest_engine,
    build_default_polymarket_statistics,
    register_default_polymarket_statistics,
)
from poly_mm.analytics.visualization import (
    DEFAULT_TEARSHEET_THEME,
    PLOTLY_AVAILABLE,
    available_charts,
    available_themes,
    default_tearsheet_config,
    generate_backtest_tearsheet,
)

__all__ = [
    "DEFAULT_TEARSHEET_THEME",
    "FrameworkBacktestResult",
    "NautilusMetricsReport",
    "PLOTLY_AVAILABLE",
    "analyze_backtest_engine",
    "available_charts",
    "available_themes",
    "build_default_polymarket_statistics",
    "default_tearsheet_config",
    "generate_backtest_tearsheet",
    "load_catalog_windows",
    "register_default_polymarket_statistics",
    "run_framework_backtest",
    "write_windows_to_catalog",
]
