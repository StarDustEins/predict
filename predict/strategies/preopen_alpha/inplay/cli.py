"""CLI entrypoint for training in-play tail models."""

from __future__ import annotations

import argparse

import pandas as pd

from .constants import DATA_DIR
from .model import fit_inplay_model, save_inplay_model


def train_and_save_cli(symbols: list[str], *, val_days: int = 30) -> None:
    cross_map = {"ETH": "BTC", "BTC": "ETH"}
    for sym in [s.upper() for s in symbols]:
        cross = cross_map[sym]
        spot = pd.read_parquet(DATA_DIR / f"{sym.lower()}_1m.parquet")
        perp = pd.read_parquet(DATA_DIR / f"{sym.lower()}_perp_1m.parquet")
        cspot = pd.read_parquet(DATA_DIR / f"{cross.lower()}_1m.parquet")
        cperp = pd.read_parquet(DATA_DIR / f"{cross.lower()}_perp_1m.parquet")
        model = fit_inplay_model(spot, perp, cspot, cperp, symbol=sym, val_days=val_days)
        dest = save_inplay_model(model)
        print(
            f"已保存 {sym} 盘中尾盘模型 -> {dest} | trees={model['tree_counts']} | "
            f"cal=({model['cal_a']},{model['cal_b']:+.4f}) | "
            f"val_LL: base={model['val_logloss_base_twap']} -> lgbm={model['val_logloss_lgbm']} | "
            f"train={model['train_rows']} val={model['val_rows']}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="盘中最后60秒 TWAP LightGBM 模型训练工具")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="训练并保存 ETH/BTC 盘中尾盘 LightGBM 模型")
    tr.add_argument("--symbols", default="ETH,BTC", help="逗号分隔标的，默认 ETH,BTC")
    tr.add_argument("--val-days", type=int, default=30, help="验证与温度校准窗口天数")
    args = parser.parse_args(argv)
    if args.cmd == "train":
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        train_and_save_cli(syms, val_days=args.val_days)


if __name__ == "__main__":
    main()
