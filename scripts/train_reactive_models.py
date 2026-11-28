#!/usr/bin/env python3
"""Train & export Smart-Vol MM + User-Alpha reactive models for BTC 15m, ETH 15m, ETH 5m."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from predict.strategies.reactive_inplay import fit_reactive_bundle, save_reactive_bundle


def _load_pair(data_dir: Path, sym: str) -> pd.DataFrame:
    sp = pd.read_parquet(data_dir / f"{sym}_1m.parquet")
    pp = pd.read_parquet(data_dir / f"{sym}_perp_1m.parquet")
    for df in (sp, pp):
        df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df.set_index("ts", inplace=True)
        df.sort_index(inplace=True)
    sp = sp[~sp.index.duplicated(keep="last")].asfreq("1min")
    pp = pp[~pp.index.duplicated(keep="last")].asfreq("1min")
    idx = sp.index.intersection(pp.index)
    out = pd.DataFrame(index=idx)
    for col in ("open", "high", "low", "close", "volume", "taker_buy_base"):
        out[col] = sp.loc[idx, col].astype(float).ffill()
        out[f"p_{col}"] = pp.loc[idx, col].astype(float).ffill()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train reactive in-play cross-asset LightGBM models."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/reactive_models"))
    parser.add_argument("--train-days", type=int, default=540)
    args = parser.parse_args()

    btc = _load_pair(args.data_dir, "btc")
    eth = _load_pair(args.data_dir, "eth")
    idx = btc.index.intersection(eth.index)
    btc, eth = btc.loc[idx], eth.loc[idx]

    targets = [
        ("btc", btc, eth, 15),
        ("eth", eth, btc, 15),
        ("eth", eth, btc, 5),
    ]
    for sym, df, other_df, horizon in targets:
        bundle = fit_reactive_bundle(
            df,
            other_df,
            symbol=sym,
            horizon_min=horizon,
            train_days=args.train_days,
        )
        meta_path = save_reactive_bundle(bundle, args.out_dir)
        m = bundle.meta
        print(
            f"[SAVED] {m['strategy_id']:<18} | val_n={m['n_windows_val']:,} | "
            f"LL_bs={m['val_ll_bs']:.6f} -> LL_mm={m['val_ll_mm']:.6f} -> "
            f"LL_alpha={m['val_ll_alpha']:.6f} (dLL={m['val_dll_alpha']:+.6f}) -> {meta_path}"
        )


if __name__ == "__main__":
    main()
