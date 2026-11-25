"""Realistic T-1.5s TWAP60 + CLOB backtest driver using PreOpenAlpha5mStrategy directly.

Guarantees 100% code parity between backtesting and live orderbook execution by
calling ``PreOpenAlpha5mStrategy.evaluate_orderbook`` and ``record_outcome`` on
every out-of-sample 5-minute window.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .execution import DepthLevel, all_in_unit_cost
from .model import (
    DEFAULT_CONT_ALPHA,
    DEFAULT_CONT_L2,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_L2,
    DEFAULT_TRAIN_DAYS,
    fit_model,
    predict_tilt,
    training_frame,
)
from .strategy import PreOpenAlpha5mStrategy, PreOpenOrderbookSnapshot


def backtest_twap_clob(
    raw_1m: pd.DataFrame,
    strategy: PreOpenAlpha5mStrategy,
    *,
    since: str | None = None,
    train_days: int | None = DEFAULT_TRAIN_DAYS,
    half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS,
    oos_days: int = 10,
    l2: float = DEFAULT_L2,
    cont_alpha: float = DEFAULT_CONT_ALPHA,
    cont_l2: float = DEFAULT_CONT_L2,
    half_spread: float = 0.005,
    tick_buffer: float | None = None,
    secs_before_open: float = 1.5,
    initial_cash: float = 1000.0,
    book_level_shares: float = 500.0,
) -> tuple[pd.DataFrame, dict]:
    """Run strictly causal OOS TWAP60 CLOB backtest via ``strategy.evaluate_orderbook``."""
    frame = training_frame(raw_1m)
    if frame.empty:
        raise ValueError(f"preopen-alpha-5m ({strategy.symbol}) 无可用回测数据")

    since_ts = (
        frame.index.max() - pd.Timedelta(days=int(oos_days))
        if since is None
        else pd.Timestamp(since)
    )
    model = fit_model(
        raw_1m,
        symbol=strategy.symbol,
        train_end=since_ts.isoformat(),
        train_days=train_days,
        half_life_days=half_life_days,
        l2=l2,
        cont_alpha=cont_alpha,
        cont_l2=cont_l2,
    )
    strategy._model = model
    strategy.reset()

    orig_tick_buf = strategy.tick_buffer
    if tick_buffer is not None:
        strategy.tick_buffer = float(tick_buffer)

    try:
        oos = frame[frame.index >= since_ts].copy()
        tilts = predict_tilt(oos, model)

        cash = float(initial_cash)
        records: list[dict] = []

        for ts, row in oos.iterrows():
            p_mm = float(row["p_mm"])
            up_bid = min(max(p_mm - half_spread, 0.01), 0.98)
            up_ask = min(max(p_mm + half_spread, up_bid + 0.005), 0.99)
            dn_mid = 1.0 - p_mm
            dn_bid = min(max(dn_mid - half_spread, 0.01), 0.98)
            dn_ask = min(max(dn_mid + half_spread, dn_bid + 0.005), 0.99)

            slug = f"{strategy.symbol.lower()}-updown-5m-{int(ts.timestamp())}"
            snap = PreOpenOrderbookSnapshot(
                slug=slug,
                secs_before_open=secs_before_open,
                up_bid=up_bid,
                up_ask=up_ask,
                down_bid=dn_bid,
                down_ask=dn_ask,
                up_depth=(
                    DepthLevel(price=up_ask, size=book_level_shares),
                    DepthLevel(price=min(up_ask + 0.01, 0.99), size=book_level_shares * 2.0),
                ),
                down_depth=(
                    DepthLevel(price=dn_ask, size=book_level_shares),
                    DepthLevel(price=min(dn_ask + 0.01, 0.99), size=book_level_shares * 2.0),
                ),
                available_cash=cash,
                fee_rate=strategy.fee_rate,
                min_shares=5.0,
                cl_lag_secs=0.5,
            )

            up_won = bool(int(row["up_twap"]) == 1)
            decision = strategy.evaluate_orderbook(
                snap,
                alpha_tilt=float(tilts.loc[ts]),
                vol_shock_1h_7d=float(row.get("vol_shock_1h_7d", 0.0)),
                shock_15m_7d=float(row.get("shock_15m_7d", 0.0)),
            )
            if decision is None:
                if strategy.use_bayesian and strategy.last_shadow_obs is not None:
                    s_slug, s_side, s_ask, s_p = strategy.last_shadow_obs
                    strategy.record_shadow_outcome(s_slug, s_side, s_ask, s_p, up_won=up_won)
                continue

            won = (decision.side == "YES" and up_won) or (decision.side == "NO" and not up_won)
            strategy.record_outcome(decision, up_won=up_won)

            fill = decision.fill
            # Actual settlement cost = avg_price + official Polymarket quadratic fee
            unit_cost = all_in_unit_cost(fill.avg_price, strategy.fee_rate, 0.0)
            actual_shares = fill.amount_usdc / unit_cost
            pnl = (actual_shares - fill.amount_usdc) if won else -fill.amount_usdc
            cash = max(cash + pnl, 10.0)

            records.append(
                {
                    "window_start": ts,
                    "slug": slug,
                    "side": decision.side,
                    "regime": decision.regime,
                    "p_prior": decision.p_prior,
                    "alpha_tilt": decision.alpha_tilt,
                    "p_model": decision.p_model,
                    "p_lead": decision.p_lead,
                    "ask": decision.ask,
                    "avg_price": fill.avg_price,
                    "limit_price": fill.limit_price,
                    "unit_cost": round(unit_cost, 4),
                    "stake_usdc": fill.amount_usdc,
                    "shares": round(actual_shares, 4),
                    "expected_ev": fill.expected_ev,
                    "won": int(won),
                    "pnl_usdc": round(pnl, 4),
                    "equity_usdc": round(cash, 2),
                }
            )
    finally:
        strategy.tick_buffer = orig_tick_buf

    trades = pd.DataFrame(records)
    summary = summarize_clob_trades(
        trades,
        total_windows=len(oos),
        skip_counts=strategy.skip_counts,
    )
    return trades, summary


def summarize_clob_trades(
    trades: pd.DataFrame,
    *,
    total_windows: int,
    skip_counts: dict[str, int] | None = None,
) -> dict:
    """Compute OOS performance metrics including regime breakdown and z-score vs cost."""
    n = len(trades)
    if n == 0:
        return {
            "total_windows": total_windows,
            "trades": 0,
            "coverage": 0.0,
            "skip_counts": dict(skip_counts or {}),
        }

    pnl = trades["pnl_usdc"].to_numpy(dtype=float)
    stake = trades["stake_usdc"].to_numpy(dtype=float)
    won = trades["won"].to_numpy(dtype=float)
    cost = trades["unit_cost"].to_numpy(dtype=float)

    eq = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    max_dd = float(np.min(eq - peak))
    total_stake = float(stake.sum())
    total_pnl = float(pnl.sum())
    roi = total_pnl / total_stake if total_stake > 0 else 0.0
    wr = float(won.mean())
    avg_cost = float(cost.mean())
    se = math.sqrt(max(avg_cost * (1.0 - avg_cost), 1e-6) / n)
    z_vs_cost = (wr - avg_cost) / se if se > 0 else 0.0

    # Normalized 1-unit ROI/PnL view (independent of stake size)
    pnl_1u = np.where(won > 0.5, 1.0 / cost - 1.0, -1.0)
    eq_1u = np.cumsum(pnl_1u)
    peak_1u = np.maximum.accumulate(np.concatenate([[0.0], eq_1u]))[1:]
    max_dd_1u = float(np.min(eq_1u - peak_1u))

    breakdown: dict[str, dict] = {}
    for reg in ("contrarian", "neutral", "aligned"):
        sub = trades[trades["regime"] == reg]
        if sub.empty:
            continue
        r_stake = float(sub["stake_usdc"].sum())
        r_pnl = float(sub["pnl_usdc"].sum())
        breakdown[reg] = {
            "trades": int(len(sub)),
            "win_rate": round(float(sub["won"].mean()), 4),
            "avg_ask": round(float(sub["ask"].mean()), 4),
            "pnl_usdc": round(r_pnl, 2),
            "roi": round(r_pnl / r_stake, 4) if r_stake > 0 else 0.0,
        }

    return {
        "total_windows": int(total_windows),
        "trades": int(n),
        "coverage": round(n / max(total_windows, 1), 4),
        "win_rate": round(wr, 4),
        "avg_ask": round(float(trades["ask"].mean()), 4),
        "avg_unit_cost": round(avg_cost, 4),
        "total_stake_usdc": round(total_stake, 2),
        "total_pnl_usdc": round(total_pnl, 2),
        "roi": round(roi, 4),
        "max_dd_usdc": round(max_dd, 2),
        "unit_pnl_1u": round(float(pnl_1u.sum()), 2),
        "unit_max_dd_1u": round(max_dd_1u, 2),
        "z_vs_cost": round(z_vs_cost, 2),
        "breakdown": breakdown,
        "skip_counts": dict(skip_counts or {}),
    }
