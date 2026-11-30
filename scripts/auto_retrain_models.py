#!/usr/bin/env python3
"""Incremental Binance 1m spot+perp kline updater + automated reactive LightGBM retrain.

Designed to run periodically (e.g. every 12 hours via macOS LaunchAgent) on macmini:
1. Appends closed 1m Binance Spot (`data-api.binance.vision`) & Perp (`fapi.binance.com`)
   klines to `data/{sym}_{,perp_}1m.parquet` atomically.
2. Retrains LightGBM reactive bundles (`btc:15,eth:15,eth:5,sol:15`) via
   `fit_reactive_bundle` and saves them atomically (`mm.txt` & `alpha.txt` replaced
   before `meta.json` so running `ReactivePaperService._refresh_models` hot-reloads
   in-place without restarting live WebSockets or cancelling open orders).
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from predict.strategies.reactive_inplay import fit_reactive_bundle, save_reactive_bundle
from scripts.train_reactive_models import _load_pair

LOG = logging.getLogger("auto_retrain")

SPOT_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
PERP_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
PARQUET_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
]
FLOAT_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_base",
    "taker_buy_quote",
]


def _rows_to_frame(rows: list[list[Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=PARQUET_COLS)
    trimmed = [r[:11] for r in rows]
    df = pd.DataFrame(trimmed, columns=PARQUET_COLS)
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).astype(
        "datetime64[ns, UTC]"
    )
    df["close_time"] = pd.to_datetime(
        df["close_time"].astype("int64"), unit="ms", utc=True
    ).astype("datetime64[ns, UTC]")
    for col in FLOAT_COLS:
        df[col] = df[col].astype("float64")
    df["trades"] = df["trades"].astype("int64")
    return df


def fetch_incremental_klines(
    cli: httpx.Client,
    *,
    symbol: str,
    is_perp: bool,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Fetch closed 1m Binance klines in [start_ms, end_ms] with pagination."""
    url = PERP_KLINES_URL if is_perp else SPOT_KLINES_URL
    limit = 1500 if is_perp else 1000
    pair = f"{symbol.upper()}USDT"
    all_rows: list[list[Any]] = []
    cur = int(start_ms)
    while cur <= end_ms:
        resp = cli.get(
            url,
            params={
                "symbol": pair,
                "interval": "1m",
                "startTime": cur,
                "endTime": end_ms,
                "limit": limit,
            },
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        if last_open_ms < cur:
            break
        cur = last_open_ms + 60_000
        if len(batch) < limit:
            break
        time.sleep(0.15)
    df = _rows_to_frame(all_rows)
    if df.empty:
        return df
    cutoff = pd.Timestamp(end_ms, unit="ms", tz="UTC")
    return df[df["open_time"] <= cutoff].drop_duplicates("open_time").sort_values("open_time")


def update_parquet_file(
    cli: httpx.Client,
    path: Path,
    *,
    symbol: str,
    is_perp: bool,
    now_utc: pd.Timestamp | None = None,
) -> int:
    """Append newly closed 1m bars to an existing parquet file atomically."""
    if not path.exists():
        raise FileNotFoundError(f"Base parquet missing: {path}")
    existing = pd.read_parquet(path)
    ot = existing["open_time"]
    if pd.api.types.is_datetime64_any_dtype(ot):
        existing["open_time"] = pd.to_datetime(ot, utc=True).astype("datetime64[ns, UTC]")
    else:
        existing["open_time"] = pd.to_datetime(ot, unit="ms", utc=True).astype(
            "datetime64[ns, UTC]"
        )
    if "close_time" in existing.columns:
        ct = existing["close_time"]
        if pd.api.types.is_datetime64_any_dtype(ct):
            existing["close_time"] = pd.to_datetime(ct, utc=True).astype("datetime64[ns, UTC]")
        else:
            existing["close_time"] = pd.to_datetime(ct, unit="ms", utc=True).astype(
                "datetime64[ns, UTC]"
            )

    last_ts = existing["open_time"].max()
    now_t = (now_utc or pd.Timestamp.now(tz="UTC")).floor("min")
    # Latest fully closed 1m bar starts at now_t - 1min
    end_ts = now_t - pd.Timedelta(minutes=1)
    start_ts = last_ts + pd.Timedelta(minutes=1)
    if start_ts > end_ts:
        LOG.info("%s up to date (last=%s)", path.name, last_ts)
        return 0

    new_df = fetch_incremental_klines(
        cli,
        symbol=symbol,
        is_perp=is_perp,
        start_ms=int(start_ts.value // 10**6),
        end_ms=int(end_ts.value // 10**6),
    )
    if new_df.empty:
        LOG.warning("%s fetched 0 rows for [%s .. %s]", path.name, start_ts, end_ts)
        return 0

    cols = [c for c in PARQUET_COLS if c in existing.columns]
    merged = (
        pd.concat([existing[cols], new_df[cols]], ignore_index=True)
        .drop_duplicates("open_time", keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )
    added = len(merged) - len(existing)
    tmp_path = path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    LOG.info(
        "%s updated: +%d bars (total=%d, last=%s)",
        path.name,
        added,
        len(merged),
        merged["open_time"].iloc[-1],
    )
    return added


def _parse_targets(raw: str) -> list[tuple[str, int]]:
    wanted: list[tuple[str, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        sym_s, h_s = item.split(":")
        wanted.append((sym_s.strip().lower(), int(h_s)))
    return wanted


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Incremental kline sync + automated LightGBM retrain."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/reactive_models"))
    parser.add_argument("--train-days", type=int, default=540)
    parser.add_argument("--targets", type=str, default="btc:15,eth:15,eth:5,sol:15")
    parser.add_argument(
        "--proxy",
        type=str,
        default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or None,
    )
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--dry-run-fetch", action="store_true")
    args = parser.parse_args()

    lock_path = args.out_dir / ".retrain.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        LOG.warning("Another auto_retrain_models run is active (%s); exiting.", lock_path)
        return

    try:
        t0 = time.perf_counter()
        wanted = _parse_targets(args.targets)
        needed_syms = {s for s, _ in wanted} | {"btc"}
        if "btc" in {s for s, _ in wanted}:
            needed_syms.add("eth")

        if not args.skip_fetch:
            with httpx.Client(
                proxy=args.proxy,
                timeout=20.0,
                headers={"User-Agent": "predict-auto-retrain/1.0"},
            ) as cli:
                for sym in sorted(needed_syms):
                    for is_perp in (False, True):
                        fname = f"{sym}_perp_1m.parquet" if is_perp else f"{sym}_1m.parquet"
                        update_parquet_file(
                            cli,
                            args.data_dir / fname,
                            symbol=sym,
                            is_perp=is_perp,
                        )
        if args.dry_run_fetch:
            LOG.info("Dry-run fetch completed in %.1fs", time.perf_counter() - t0)
            return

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
            LOG.info(
                "[RETRAIN SAVED] %s | val_end=%s | val_n=%d | LL_bs=%.6f -> LL_mm=%.6f -> "
                "LL_alpha=%.6f (dLL=%+.6f) -> %s",
                m["strategy_id"],
                m["val_end"],
                m["n_windows_val"],
                m["val_ll_bs"],
                m["val_ll_mm"],
                m["val_ll_alpha"],
                m["val_dll_alpha"],
                meta_path,
            )
        LOG.info("All %d targets retrained in %.1fs", len(wanted), time.perf_counter() - t0)
    finally:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()


if __name__ == "__main__":
    main()
