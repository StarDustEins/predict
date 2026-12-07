"""Native NautilusTrader 2.0 PortfolioAnalyzer metrics for Polymarket binary options.

In Polymarket binary options, Buy-Only strategies purchase Up/Down outcome shares
(``cost = qty * px + fee``) and settle off-CLOB at window expiry
(``payout = winning_shares * $1.00 + merged_shares * $1.00``). Because positions do
not close via CLOB sell orders, ``BacktestEngine``'s built-in portfolio tracker sees
open BUY positions unless per-window settlement returns and realized trade PnLs are
fed into a native :class:`nautilus_trader.analysis.PortfolioAnalyzer`.

This module bridges both worlds:
1. Extracts native ``BacktestEngine.get_result()`` statistics and ``ReportProvider``
   reports (orders, fills, positions, accounts) safely.
2. Registers standard NautilusTrader ``PortfolioStatistic`` instances onto a dedicated
   ``PortfolioAnalyzer`` and feeds exact per-window settlement returns + realized
   PnLs so Sharpe, Sortino, Calmar, MaxDrawdown, WinRate, ProfitFactor, Expectancy,
   AvgWinner, AvgLoser, ReturnsAverage, ReturnsVolatility, and RiskReturnRatio are
   computed natively by NautilusTrader 2.0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from nautilus_trader.analysis import (
    AvgLoser,
    AvgWinner,
    CalmarRatio,
    Expectancy,
    LongRatio,
    MaxDrawdown,
    PortfolioAnalyzer,
    PortfolioStatistic,
    ProfitFactor,
    ReportProvider,
    ReturnsAverage,
    ReturnsVolatility,
    RiskReturnRatio,
    SharpeRatio,
    SortinoRatio,
    WinRate,
)
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.core import unix_nanos_to_iso8601
from nautilus_trader.model import Currency, Money, PositionId

from poly_mm.backtest import BASE_EPOCH_SEC, NS_PER_SEC, WindowBacktestResult

_NS_PER_DAY = 86_400 * NS_PER_SEC
_DEFAULT_WINDOW_SPACING_NS = 300 * NS_PER_SEC
_PNL_EPSILON = 1e-9
_MAX_FINITE_PROFIT_FACTOR = 999.99


def _sanitize_number(value: Any, *, default: float = 0.0) -> Any:
    """Convert NaN/Inf floats into clean finite values while preserving non-floats."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            return default
        if fval == 0.0:
            return 0.0
        return fval
    return value


def _sanitize_stat_map(stats: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a flat statistics dict with finite floats."""
    return {str(k): _sanitize_number(v) for k, v in stats.items()}


def _sanitize_nested_stat_map(
    stats: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Normalize currency-keyed PnL statistics into ``dict[str, dict[str, Any]]``."""
    out: dict[str, dict[str, Any]] = {}
    for key, val in stats.items():
        if isinstance(val, dict):
            out[str(key)] = _sanitize_stat_map(val)
        else:
            out.setdefault("ALL", {})[str(key)] = _sanitize_number(val)
    return out


def _resolve_currency(currency_code: str) -> Currency:
    """Resolve a NautilusTrader Currency, falling back safely to USDC if unknown."""
    try:
        return Currency.from_str(currency_code)
    except Exception:
        return Currency.from_str("USDC")


def build_default_polymarket_statistics(*, period: int = 252) -> list[PortfolioStatistic]:
    """Construct the standard NautilusTrader ``PortfolioStatistic`` suite for Polymarket."""
    return [
        SharpeRatio(period=period),
        SortinoRatio(period=period),
        CalmarRatio(period=period),
        MaxDrawdown(),
        WinRate(),
        ProfitFactor(),
        Expectancy(),
        AvgWinner(),
        AvgLoser(),
        ReturnsAverage(),
        ReturnsVolatility(period=period),
        RiskReturnRatio(),
        LongRatio(),
    ]


def register_default_polymarket_statistics(
    analyzer: PortfolioAnalyzer | Any,
    *,
    period: int = 252,
) -> None:
    """Register standard NautilusTrader ``PortfolioStatistic`` instances on an analyzer.

    Accepts either a :class:`nautilus_trader.analysis.PortfolioAnalyzer` or a
    NautilusTrader 2.0 ``Portfolio`` (both expose ``register_statistic``).
    """
    for stat in build_default_polymarket_statistics(period=period):
        analyzer.register_statistic(stat)


@dataclass(slots=True)
class NautilusMetricsReport:
    """Native NautilusTrader 2.0 portfolio analytics report for a backtest run."""

    stats_pnls: dict[str, dict[str, Any]]
    stats_returns: dict[str, Any]
    stats_general: dict[str, Any]
    window_returns_series: pd.Series
    equity_curve_series: pd.Series
    orders_count: int
    fills_count: int
    positions_count: int
    currency_code: str = "pUSD"
    initial_bankroll_usdc: float = 1000.0
    final_equity_usdc: float = 1000.0
    native_engine_stats_pnls: dict[str, dict[str, Any]] = field(default_factory=dict)
    native_engine_stats_returns: dict[str, Any] = field(default_factory=dict)
    native_engine_stats_general: dict[str, Any] = field(default_factory=dict)
    orders_report: pd.DataFrame | None = None
    fills_report: pd.DataFrame | None = None
    positions_report: pd.DataFrame | None = None
    account_reports: dict[str, pd.DataFrame] = field(default_factory=dict)
    run_info: dict[str, Any] = field(default_factory=dict)
    account_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report metrics and curves into a JSON-friendly dictionary."""
        returns_records = {
            ts.isoformat() if hasattr(ts, "isoformat") else str(ts): _sanitize_number(val)
            for ts, val in self.window_returns_series.items()
        }
        equity_records = {
            ts.isoformat() if hasattr(ts, "isoformat") else str(ts): _sanitize_number(val)
            for ts, val in self.equity_curve_series.items()
        }
        return {
            "currency_code": self.currency_code,
            "initial_bankroll_usdc": _sanitize_number(self.initial_bankroll_usdc),
            "final_equity_usdc": _sanitize_number(self.final_equity_usdc),
            "orders_count": int(self.orders_count),
            "fills_count": int(self.fills_count),
            "positions_count": int(self.positions_count),
            "stats_pnls": _sanitize_nested_stat_map(self.stats_pnls),
            "stats_returns": _sanitize_stat_map(self.stats_returns),
            "stats_general": _sanitize_stat_map(self.stats_general),
            "native_engine_stats_pnls": _sanitize_nested_stat_map(self.native_engine_stats_pnls),
            "native_engine_stats_returns": _sanitize_stat_map(self.native_engine_stats_returns),
            "native_engine_stats_general": _sanitize_stat_map(self.native_engine_stats_general),
            "window_returns_series": returns_records,
            "equity_curve_series": equity_records,
            "run_info": dict(self.run_info),
            "account_info": dict(self.account_info),
        }


def _extract_engine_artifacts(
    engine: BacktestEngine | None,
) -> dict[str, Any]:
    """Safely extract native BacktestResult stats and ReportProvider tables."""
    empty: dict[str, Any] = {
        "native_stats_pnls": {},
        "native_stats_returns": {},
        "native_stats_general": {},
        "native_returns_series": pd.Series(dtype="float64", name="returns"),
        "orders_report": None,
        "fills_report": None,
        "positions_report": None,
        "account_reports": {},
        "orders_count": 0,
        "fills_count": 0,
        "positions_count": 0,
        "run_info": {},
        "account_info": {},
    }
    if engine is None:
        return empty

    result = engine.get_result()
    empty["native_stats_pnls"] = _sanitize_nested_stat_map(dict(result.stats_pnls))
    empty["native_stats_returns"] = _sanitize_stat_map(dict(result.stats_returns))
    empty["native_stats_general"] = _sanitize_stat_map(dict(result.stats_general))

    if result.returns_series:
        series = pd.Series(dict(result.returns_series), dtype="float64", name="returns")
        series.index = pd.to_datetime(series.index, unit="ns", utc=True)
        empty["native_returns_series"] = series.sort_index()

    try:
        orders = list(engine.cache.orders())
    except Exception:
        orders = []

    try:
        positions = list(engine.cache.positions())
    except Exception:
        positions = []

    try:
        orders_df = ReportProvider.generate_orders_report(orders)
    except Exception:
        orders_df = pd.DataFrame()

    try:
        fills_df = ReportProvider.generate_fills_report(orders)
    except Exception:
        fills_df = pd.DataFrame()

    try:
        positions_df = ReportProvider.generate_positions_report(positions)
    except Exception:
        positions_df = pd.DataFrame()

    account_reports: dict[str, pd.DataFrame] = {}
    account_info: dict[str, Any] = {}
    try:
        venues = list(engine.list_venues())
    except Exception:
        venues = []

    for venue in venues:
        venue_key = str(venue)
        try:
            account = engine.cache.account_for_venue(venue)
            if account is not None:
                acct_df = ReportProvider.generate_account_report(account)
            else:
                acct_df = engine.generate_account_report(venue)
        except Exception:
            acct_df = pd.DataFrame()
        account_reports[venue_key] = acct_df
        if not acct_df.empty and "currency" in acct_df.columns and "total" in acct_df.columns:
            for code in sorted(acct_df["currency"].dropna().unique()):
                sub = acct_df[acct_df["currency"] == code].sort_index()
                if not sub.empty:
                    account_info[f"Starting balance ({venue_key} {code})"] = str(
                        sub["total"].iloc[0]
                    )
                    account_info[f"Ending balance ({venue_key} {code})"] = str(
                        sub["total"].iloc[-1]
                    )

    empty["orders_report"] = orders_df
    empty["fills_report"] = fills_df
    empty["positions_report"] = positions_df
    empty["account_reports"] = account_reports
    empty["orders_count"] = len(orders)
    empty["fills_count"] = int(len(fills_df))
    empty["positions_count"] = len(positions)
    empty["run_info"] = {
        "Trader ID": str(result.trader_id),
        "Run ID": str(result.run_id) if result.run_id is not None else "N/A",
        "Backtest start": (
            unix_nanos_to_iso8601(result.backtest_start, nanos_precision=False)
            if result.backtest_start is not None
            else "N/A"
        ),
        "Backtest end": (
            unix_nanos_to_iso8601(result.backtest_end, nanos_precision=False)
            if result.backtest_end is not None
            else "N/A"
        ),
        "Iterations": int(result.iterations),
        "Total events": int(result.total_events),
        "Total orders": int(result.total_orders),
        "Total positions": int(result.total_positions),
    }
    empty["account_info"] = account_info
    return empty


def _resolve_window_timestamps_ns(
    window_results: Sequence[WindowBacktestResult],
    window_timestamps_ns: Sequence[int] | None,
    engine: BacktestEngine | None,
) -> list[int]:
    """Resolve strictly monotonic UTC nanosecond settlement timestamps for windows."""
    n = len(window_results)
    if n == 0:
        return []

    if window_timestamps_ns is not None and len(window_timestamps_ns) == n:
        resolved = [int(ts) for ts in window_timestamps_ns]
    elif n == 1 and engine is not None and engine.backtest_end is not None:
        resolved = [int(engine.backtest_end)]
    else:
        base_ns = BASE_EPOCH_SEC * NS_PER_SEC
        resolved = [
            base_ns + (int(wr.window_idx) + 1) * _DEFAULT_WINDOW_SPACING_NS
            for wr in window_results
        ]

    # Ensure strictly increasing timestamps so PortfolioAnalyzer never overwrites a key
    for i in range(1, len(resolved)):
        if resolved[i] <= resolved[i - 1]:
            resolved[i] = resolved[i - 1] + _DEFAULT_WINDOW_SPACING_NS
    return resolved


def _analyze_settlement_windows(
    window_results: Sequence[WindowBacktestResult],
    timestamps_ns: Sequence[int],
    *,
    initial_bankroll_usdc: float,
    currency_code: str,
    period: int,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    pd.Series,
    pd.Series,
    float,
]:
    """Feed per-window binary-option settlements into a native PortfolioAnalyzer."""
    currency = _resolve_currency(currency_code)
    start_equity = max(float(initial_bankroll_usdc), 1e-9)
    running_equity = start_equity

    returns_vals: list[float] = []
    equity_vals: list[float] = []
    pnl_vals: list[float] = []

    analyzer = PortfolioAnalyzer()
    register_default_polymarket_statistics(analyzer, period=period)

    for idx, (wr, ts_ns) in enumerate(zip(window_results, timestamps_ns, strict=True)):
        pnl = float(wr.net_pnl)
        eq_before = (
            float(wr.equity_before)
            if wr.equity_before is not None and wr.equity_before > _PNL_EPSILON
            else running_equity
        )
        ret = pnl / eq_before if eq_before > _PNL_EPSILON else 0.0
        running_equity = (
            float(wr.equity_after)
            if wr.equity_after is not None
            else max(0.0, running_equity + pnl)
        )

        returns_vals.append(ret)
        equity_vals.append(running_equity)
        pnl_vals.append(pnl)

        analyzer.add_return(int(ts_ns), float(ret))
        analyzer.add_trade(
            PositionId(f"POLY-WIN-{wr.window_idx:04d}-{idx:04d}"),
            int(ts_ns),
            Money(pnl, currency),
        )

    dt_index = pd.to_datetime(list(timestamps_ns), unit="ns", utc=True)
    window_returns_series = pd.Series(
        returns_vals,
        index=dt_index,
        dtype="float64",
        name="returns",
    )

    if len(timestamps_ns) >= 2:
        step_ns = max(int(timestamps_ns[1] - timestamps_ns[0]), NS_PER_SEC)
    else:
        step_ns = _DEFAULT_WINDOW_SPACING_NS
    baseline_ts = pd.to_datetime([max(int(timestamps_ns[0]) - step_ns, 0)], unit="ns", utc=True)
    equity_index = baseline_ts.append(dt_index)
    equity_curve_series = pd.Series(
        [start_equity, *equity_vals],
        index=equity_index,
        dtype="float64",
        name="equity",
    )

    raw_pnls = dict(analyzer.get_performance_stats_pnls(currency, None))
    raw_returns = dict(analyzer.get_performance_stats_returns())
    raw_general = dict(analyzer.get_performance_stats_general())

    # NautilusTrader 2.0's SharpeRatio/SortinoRatio/ReturnsVolatility/RiskReturnRatio
    # downsample returns into UTC calendar-day bins. When all simulated windows fall
    # within a single UTC day (e.g. 12 x 5m = 1 hour), daily binning collapses them
    # to 1 point and yields NaN. Run a companion native PortfolioAnalyzer with one
    # calendar bin per window so NautilusTrader computes finite per-window risk stats.
    distinct_days = {int(ts) // _NS_PER_DAY for ts in timestamps_ns}
    if len(window_results) >= 2 and len(distinct_days) < 2:
        per_window_analyzer = PortfolioAnalyzer()
        register_default_polymarket_statistics(per_window_analyzer, period=period)
        base_day_ns = (int(timestamps_ns[0]) // _NS_PER_DAY) * _NS_PER_DAY
        for i, ret in enumerate(returns_vals):
            per_window_analyzer.add_return(base_day_ns + i * _NS_PER_DAY, float(ret))
        per_window_returns_stats = dict(per_window_analyzer.get_performance_stats_returns())
        for key, val in per_window_returns_stats.items():
            current = raw_returns.get(key)
            current_invalid = (
                current is None
                or (isinstance(current, float) and not math.isfinite(current))
                or (
                    key.startswith("Calmar Ratio")
                    and isinstance(current, float)
                    and abs(current) > 1e6
                )
            )
            if current_invalid and isinstance(val, (int, float)) and math.isfinite(float(val)):
                raw_returns[key] = float(val)

    total_pnl = float(sum(pnl_vals))
    total_pnl_pct = (total_pnl / start_equity) * 100.0 if start_equity > _PNL_EPSILON else 0.0
    raw_pnls["PnL (total)"] = total_pnl
    raw_pnls["PnL% (total)"] = total_pnl_pct

    # Handle all-wins ProfitFactor cleanly (undefined division by 0 in Rust -> NaN)
    pf_val = raw_returns.get("Profit Factor")
    if pf_val is None or (isinstance(pf_val, float) and not math.isfinite(pf_val)):
        gross_pos = sum(r for r in returns_vals if r > 0.0)
        gross_neg = abs(sum(r for r in returns_vals if r < 0.0))
        if gross_pos > _PNL_EPSILON and gross_neg <= _PNL_EPSILON:
            raw_returns["Profit Factor"] = _MAX_FINITE_PROFIT_FACTOR
        elif gross_neg > _PNL_EPSILON:
            raw_returns["Profit Factor"] = gross_pos / gross_neg
        else:
            raw_returns["Profit Factor"] = 0.0

    clean_pnls = _sanitize_stat_map(raw_pnls)
    clean_returns = _sanitize_stat_map(raw_returns)

    wins = sum(1 for p in pnl_vals if p > _PNL_EPSILON)
    losses = sum(1 for p in pnl_vals if p < -_PNL_EPSILON)
    flat = len(pnl_vals) - wins - losses
    total_orders = sum(int(wr.orders_submitted) for wr in window_results)
    total_fills = sum(int(wr.maker_fills + wr.taker_fills) for wr in window_results)
    total_sells = sum(int(wr.sell_orders_submitted) for wr in window_results)

    general_stats: dict[str, Any] = _sanitize_stat_map(raw_general)
    general_stats.setdefault("Win Rate", clean_pnls.get("Win Rate", 0.0))
    general_stats.setdefault("Expectancy", clean_pnls.get("Expectancy", 0.0))
    general_stats.setdefault("Avg Winner", clean_pnls.get("Avg Winner", 0.0))
    general_stats.setdefault("Avg Loser", clean_pnls.get("Avg Loser", 0.0))
    if "Long Ratio" not in general_stats or not math.isfinite(
        float(general_stats.get("Long Ratio", 0.0))
    ):
        general_stats["Long Ratio"] = (
            1.0 if (total_orders > 0 and total_sells == 0) else 0.0
        )
    general_stats["Windows"] = len(window_results)
    general_stats["Winning Windows"] = wins
    general_stats["Losing Windows"] = losses
    general_stats["Flat Windows"] = flat
    general_stats["Total Orders"] = total_orders
    general_stats["Total Fills"] = total_fills

    return (
        {currency_code: clean_pnls},
        clean_returns,
        general_stats,
        window_returns_series,
        equity_curve_series,
        running_equity,
    )


def analyze_backtest_engine(
    engine: BacktestEngine | None,
    *,
    window_results: Sequence[WindowBacktestResult] | None = None,
    window_timestamps_ns: Sequence[int] | None = None,
    initial_bankroll_usdc: float = 1000.0,
    currency_code: str = "pUSD",
    period: int = 252,
) -> NautilusMetricsReport:
    """Compute native NautilusTrader 2.0 portfolio metrics from a ``BacktestEngine``.

    Extracts native engine statistics and ``ReportProvider`` tables safely, and when
    ``window_results`` are supplied, feeds exact per-window binary-option settlement
    returns and realized PnLs into a dedicated ``PortfolioAnalyzer`` so every metric
    (Sharpe, Sortino, Calmar, MaxDrawdown, WinRate, ProfitFactor, Expectancy,
    AvgWinner, AvgLoser, ReturnsAverage, ReturnsVolatility, RiskReturnRatio) reflects
    true binary-option settlement performance without NaN crashes.
    """
    artifacts = _extract_engine_artifacts(engine)

    if window_results:
        timestamps_ns = _resolve_window_timestamps_ns(
            window_results,
            window_timestamps_ns,
            engine,
        )
        (
            stats_pnls,
            stats_returns,
            stats_general,
            returns_series,
            equity_series,
            final_equity,
        ) = _analyze_settlement_windows(
            window_results,
            timestamps_ns,
            initial_bankroll_usdc=initial_bankroll_usdc,
            currency_code=currency_code,
            period=period,
        )

        # Merge multi-window counts when window_results spans more than a single engine
        win_orders = sum(int(wr.orders_submitted) for wr in window_results)
        win_fills = sum(int(wr.maker_fills + wr.taker_fills) for wr in window_results)
        orders_count = max(int(artifacts["orders_count"]), win_orders)
        fills_count = max(int(artifacts["fills_count"]), win_fills)
        positions_count = max(
            int(artifacts["positions_count"]),
            sum(
                1
                for wr in window_results
                if wr.up_bought_shares > _PNL_EPSILON or wr.dn_bought_shares > _PNL_EPSILON
            ),
        )

        run_info = dict(artifacts["run_info"])
        run_info["Windows"] = len(window_results)
        run_info["Total orders"] = orders_count
        run_info["Total fills"] = fills_count
        run_info["Total positions"] = positions_count
        if timestamps_ns:
            run_info.setdefault(
                "Backtest start",
                unix_nanos_to_iso8601(int(timestamps_ns[0]), nanos_precision=False),
            )
            run_info["Backtest end"] = unix_nanos_to_iso8601(
                int(timestamps_ns[-1]),
                nanos_precision=False,
            )

        account_info = dict(artifacts["account_info"])
        account_info[f"Initial bankroll ({currency_code})"] = f"{initial_bankroll_usdc:.2f}"
        account_info[f"Final equity ({currency_code})"] = f"{final_equity:.2f}"

        return NautilusMetricsReport(
            stats_pnls=stats_pnls,
            stats_returns=stats_returns,
            stats_general=stats_general,
            window_returns_series=returns_series,
            equity_curve_series=equity_series,
            orders_count=orders_count,
            fills_count=fills_count,
            positions_count=positions_count,
            currency_code=currency_code,
            initial_bankroll_usdc=float(initial_bankroll_usdc),
            final_equity_usdc=float(final_equity),
            native_engine_stats_pnls=artifacts["native_stats_pnls"],
            native_engine_stats_returns=artifacts["native_stats_returns"],
            native_engine_stats_general=artifacts["native_stats_general"],
            orders_report=artifacts["orders_report"],
            fills_report=artifacts["fills_report"],
            positions_report=artifacts["positions_report"],
            account_reports=artifacts["account_reports"],
            run_info=run_info,
            account_info=account_info,
        )

    # Pure engine path (no per-window settlement records supplied)
    native_returns: pd.Series = artifacts["native_returns_series"]
    if not native_returns.empty:
        equity_series = float(initial_bankroll_usdc) * (1.0 + native_returns).cumprod()
        equity_series.name = "equity"
        final_equity = float(equity_series.iloc[-1])
    else:
        equity_series = pd.Series(
            [float(initial_bankroll_usdc)],
            index=pd.to_datetime([BASE_EPOCH_SEC * NS_PER_SEC], unit="ns", utc=True),
            dtype="float64",
            name="equity",
        )
        final_equity = float(initial_bankroll_usdc)

    stats_pnls = dict(artifacts["native_stats_pnls"])
    if not stats_pnls:
        stats_pnls = {
            currency_code: {
                "PnL (total)": 0.0,
                "PnL% (total)": 0.0,
                "Win Rate": 0.0,
                "Expectancy": 0.0,
                "Avg Winner": 0.0,
                "Avg Loser": 0.0,
            }
        }

    # Ensure standard statistic keys exist cleanly even on an empty engine
    fallback_analyzer = PortfolioAnalyzer()
    register_default_polymarket_statistics(fallback_analyzer, period=period)
    if not native_returns.empty:
        for ts, ret in native_returns.items():
            ts_ns = int(pd.Timestamp(ts).value)
            fallback_analyzer.add_return(ts_ns, float(ret))
    stats_returns = _sanitize_stat_map(
        {
            **fallback_analyzer.get_performance_stats_returns(),
            **artifacts["native_stats_returns"],
        }
    )
    stats_general = _sanitize_stat_map(dict(artifacts["native_stats_general"]))
    stats_general.setdefault("Orders", int(artifacts["orders_count"]))
    stats_general.setdefault("Fills", int(artifacts["fills_count"]))
    stats_general.setdefault("Positions", int(artifacts["positions_count"]))

    return NautilusMetricsReport(
        stats_pnls=stats_pnls,
        stats_returns=stats_returns,
        stats_general=stats_general,
        window_returns_series=native_returns,
        equity_curve_series=equity_series,
        orders_count=int(artifacts["orders_count"]),
        fills_count=int(artifacts["fills_count"]),
        positions_count=int(artifacts["positions_count"]),
        currency_code=currency_code,
        initial_bankroll_usdc=float(initial_bankroll_usdc),
        final_equity_usdc=final_equity,
        native_engine_stats_pnls=artifacts["native_stats_pnls"],
        native_engine_stats_returns=artifacts["native_stats_returns"],
        native_engine_stats_general=artifacts["native_stats_general"],
        orders_report=artifacts["orders_report"],
        fills_report=artifacts["fills_report"],
        positions_report=artifacts["positions_report"],
        account_reports=artifacts["account_reports"],
        run_info=artifacts["run_info"],
        account_info=artifacts["account_info"],
    )
