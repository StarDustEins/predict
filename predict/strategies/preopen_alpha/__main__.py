"""CLI entrypoint for training and OOS TWAP60 CLOB evaluation of preopen-alpha-5m.

Usage:
    uv run python -m predict.strategies.preopen_alpha
    uv run python -m predict.strategies.preopen_alpha --fit-live --train-days 30
    uv run python -m predict.strategies.preopen_alpha --symbol ETH --min-ev 0.025 --kelly
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import backtest_twap_clob
from .model import (
    DATA_DIR,
    DEFAULT_CONT_ALPHA,
    DEFAULT_CONT_L2,
    DEFAULT_FEE_RATES,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_L2,
    DEFAULT_TRAIN_DAYS,
    fit_model,
    save_model,
)
from .strategy import PreOpenAlpha5mStrategy


def _fit_and_save_live(
    symbol: str,
    *,
    train_days: int,
    half_life_days: float | None,
    l2: float,
    cont_alpha: float,
    cont_l2: float,
) -> dict:
    sym = symbol.upper()
    parquet = DATA_DIR / f"{sym.lower()}_1m.parquet"
    if not parquet.exists():
        raise FileNotFoundError(f"缺少 {parquet}")
    raw = pd.read_parquet(parquet)
    model = fit_model(
        raw,
        symbol=sym,
        train_end=None,
        train_days=train_days,
        half_life_days=half_life_days,
        l2=l2,
        cont_alpha=cont_alpha,
        cont_l2=cont_l2,
    )
    path = save_model(model)
    print(
        f"[LIVE FIT {sym}] v{model['version']} | {len(model['features'])} features | "
        f"rows={model['train_rows']} (n_eff={model['n_eff']}, hl={model['half_life_days']}d) | "
        f"({model['train_start']} ~ {model['train_end']}) | "
        f"l2={model['l2']:.0f} cont={model['cont_alpha']:.2f} -> {path}"
    )
    return model


def _run_one(
    symbol: str,
    *,
    since: str | None,
    train_days: int | None,
    half_life_days: float | None,
    oos_days: int,
    l2: float,
    cont_alpha: float,
    cont_l2: float,
    min_ev: float,
    max_ask: float,
    half_spread: float,
    tick_buffer: float,
    use_kelly: bool,
    use_bayesian: bool,
    allow_contrarian: bool,
    save_trades_dir: Path | None,
) -> dict:
    sym = symbol.upper()
    parquet = DATA_DIR / f"{sym.lower()}_1m.parquet"
    if not parquet.exists():
        raise FileNotFoundError(f"缺少 {parquet}")
    raw = pd.read_parquet(parquet)

    strategy = PreOpenAlpha5mStrategy(
        symbol=sym,
        fee_rate=DEFAULT_FEE_RATES.get(sym, 0.01),
        min_ev=min_ev,
        max_ask=max_ask,
        use_kelly=use_kelly,
        use_bayesian=use_bayesian,
        allow_contrarian=allow_contrarian,
        tick_buffer=tick_buffer,
    )
    trades, summary = backtest_twap_clob(
        raw,
        strategy,
        since=since,
        train_days=train_days,
        half_life_days=half_life_days,
        oos_days=oos_days,
        l2=l2,
        cont_alpha=cont_alpha,
        cont_l2=cont_l2,
        half_spread=half_spread,
        tick_buffer=tick_buffer,
    )

    if save_trades_dir is not None and not trades.empty:
        save_trades_dir.mkdir(parents=True, exist_ok=True)
        out_csv = save_trades_dir / f"backtest_preopen-alpha-5m_{sym.lower()}.csv"
        trades.to_csv(out_csv, index=False)

    bd = summary.get("breakdown", {})
    bd_text = " | ".join(
        f"{k}:{v['trades']}({v['roi'] * 100:+.1f}%@{v['avg_ask']:.2f})" for k, v in bd.items()
    )
    mode = "Kelly+Bayes" if (use_kelly and use_bayesian) else ("Bayes" if use_bayesian else "Fixed")
    print(
        f"[{sym} fee={strategy.fee_rate * 100:.0f}% | {mode:11s} | spread={half_spread * 200:.0f}c "
        f"| ev>={min_ev:.3f} ask<={max_ask:.2f}] "
        f"n={summary['trades']:4d}/{summary['total_windows']} "
        f"({summary['coverage'] * 100:4.1f}%) | "
        f"WR={summary.get('win_rate', 0.0) * 100:5.2f}% vs "
        f"cost={summary.get('avg_unit_cost', 0.0) * 100:5.2f}% | "
        f"ROI={summary.get('roi', 0.0) * 100:+6.2f}% | "
        f"PnL={summary.get('total_pnl_usdc', 0.0):+8.2f}u | "
        f"DD={summary.get('max_dd_usdc', 0.0):+7.2f}u | "
        f"z={summary.get('z_vs_cost', 0.0):+5.2f}"
    )
    if bd_text:
        print(f"    breakdown -> {bd_text}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="preopen-alpha-5m 训练与 OOS TWAP60 CLOB 回测")
    parser.add_argument("--symbol", default="BOTH", choices=("ETH", "BTC", "BOTH"))
    parser.add_argument(
        "--since",
        default=None,
        help="OOS 起始 UTC 时间（省略则取最近 oos-days 天）",
    )
    parser.add_argument("--train-days", type=int, default=DEFAULT_TRAIN_DAYS)
    parser.add_argument("--half-life-days", type=float, default=DEFAULT_HALF_LIFE_DAYS)
    parser.add_argument("--oos-days", type=int, default=10)
    parser.add_argument("--l2", type=float, default=DEFAULT_L2)
    parser.add_argument("--cont-alpha", type=float, default=DEFAULT_CONT_ALPHA)
    parser.add_argument("--cont-l2", type=float, default=DEFAULT_CONT_L2)
    parser.add_argument("--min-ev", type=float, default=0.02)
    parser.add_argument("--max-ask", type=float, default=0.66)
    parser.add_argument("--half-spread", type=float, default=0.005)
    parser.add_argument("--tick-buffer", type=float, default=0.0)
    parser.add_argument("--kelly", action="store_true")
    parser.add_argument("--no-bayesian", action="store_true")
    parser.add_argument("--allow-contrarian", action="store_true")
    parser.add_argument(
        "--fit-live",
        action="store_true",
        help="用最近 train-days 天训练并保存实盘模型",
    )
    parser.add_argument("--save-csv", action="store_true")
    args = parser.parse_args()

    hl = args.half_life_days if args.half_life_days > 0 else None
    symbols = ("ETH", "BTC") if args.symbol == "BOTH" else (args.symbol,)
    if args.fit_live:
        for sym in symbols:
            _fit_and_save_live(
                sym,
                train_days=args.train_days,
                half_life_days=hl,
                l2=args.l2,
                cont_alpha=args.cont_alpha,
                cont_l2=args.cont_l2,
            )
        return

    train_days = args.train_days if args.train_days > 0 else None
    out: dict[str, dict] = {}
    for sym in symbols:
        if args.symbol == "BOTH" and not args.kelly:
            out[f"{sym}_fixed"] = _run_one(
                sym,
                since=args.since,
                train_days=train_days,
                half_life_days=hl,
                oos_days=args.oos_days,
                l2=args.l2,
                cont_alpha=args.cont_alpha,
                cont_l2=args.cont_l2,
                min_ev=args.min_ev,
                max_ask=args.max_ask,
                half_spread=args.half_spread,
                tick_buffer=args.tick_buffer,
                use_kelly=False,
                use_bayesian=False,
                allow_contrarian=args.allow_contrarian,
                save_trades_dir=DATA_DIR if args.save_csv else None,
            )
            out[f"{sym}_kelly_bayes"] = _run_one(
                sym,
                since=args.since,
                train_days=train_days,
                half_life_days=hl,
                oos_days=args.oos_days,
                l2=args.l2,
                cont_alpha=args.cont_alpha,
                cont_l2=args.cont_l2,
                min_ev=max(args.min_ev, 0.025),
                max_ask=args.max_ask,
                half_spread=args.half_spread,
                tick_buffer=args.tick_buffer,
                use_kelly=True,
                use_bayesian=not args.no_bayesian,
                allow_contrarian=args.allow_contrarian,
                save_trades_dir=None,
            )
        else:
            out[sym] = _run_one(
                sym,
                since=args.since,
                train_days=train_days,
                half_life_days=hl,
                oos_days=args.oos_days,
                l2=args.l2,
                cont_alpha=args.cont_alpha,
                cont_l2=args.cont_l2,
                min_ev=args.min_ev,
                max_ask=args.max_ask,
                half_spread=args.half_spread,
                tick_buffer=args.tick_buffer,
                use_kelly=args.kelly,
                use_bayesian=not args.no_bayesian,
                allow_contrarian=args.allow_contrarian,
                save_trades_dir=DATA_DIR if args.save_csv else None,
            )

    report_path = DATA_DIR / "preopen_alpha_evaluation.json"
    report_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {report_path}")


if __name__ == "__main__":
    main()
