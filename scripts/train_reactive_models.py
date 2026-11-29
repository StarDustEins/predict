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
        ot = df["open_time"]
        if pd.api.types.is_datetime64_any_dtype(ot):
            df["ts"] = pd.to_datetime(ot, utc=True)
        else:
            df["ts"] = pd.to_datetime(ot, unit="ms", utc=True)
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
    parser.add_argument(
        "--targets",
        type=str,
        default="btc:15,eth:15,eth:5",
        help="Comma-separated sym:horizon_min list (e.g. sol:15 or btc:15,eth:15,eth:5,sol:15)",
    )
    args = parser.parse_args()

    wanted = []
    for item in args.targets.split(","):
        item = item.strip()
        if not item:
            continue
        sym_s, h_s = item.split(":")
        wanted.append((sym_s.strip().lower(), int(h_s)))

    needed_syms = {s for s, _ in wanted} | {"btc"}
    if "btc" in {s for s, _ in wanted}:
        needed_syms.add("eth")
    pairs = {s: _load_pair(args.data_dir, s) for s in sorted(needed_syms)}

    for sym, horizon in wanted:
        other_sym = "eth" if sym == "btc" else "btc"
        df_a, df_b = pairs[sym], pairs[other_sym]
        idx = df_a.index.intersection(df_b.index)
        bundle = fit_reactive_bundle(
            df_a.loc[idx],
            df_b.loc[idx],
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
