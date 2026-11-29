"""Download Binance spot 1m klines (monthly + daily zips) to data/<sym>_1m.parquet.

Usage: .venv/bin/python scripts/download_spot_klines.py SOL BNB HYPE
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://data.binance.vision/data/spot"
COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base",
    "taker_buy_quote", "ignore",
]
DATA_START = pd.Timestamp("2024-11-26 13:35", tz="UTC")


def fetch(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def read_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = z.namelist()[0]
        df = pd.read_csv(z.open(name), header=None, names=COLS)
    # Binance switched open_time/close_time to microseconds in newer dumps;
    # detect per-file since old and new archives get concatenated.
    # Use the row max, not the first row: some dumps carry a stray blank/NaN first row.
    df = df.dropna(subset=["open_time"])
    unit = "us" if df["open_time"].max() > 10**14 else "ms"
    df["open_time"] = pd.to_datetime(df["open_time"], unit=unit, utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit=unit, utc=True)
    return df


def download_symbol(sym: str) -> None:
    pair = f"{sym}USDT"
    frames: list[pd.DataFrame] = []
    now = pd.Timestamp.now(tz="UTC")

    # monthly archives
    for period in pd.period_range("2024-11", now.tz_localize(None), freq="M"):
        url = f"{BASE}/monthly/klines/{pair}/1m/{pair}-1m-{period}.zip"
        raw = fetch(url)
        if raw is None:
            continue
        frames.append(read_zip(raw))
        print(f"  {pair} {period}: ok", flush=True)

    if not frames:
        print(f"  {pair}: no monthly data found", flush=True)
        return

    last = pd.concat(frames, ignore_index=True)["open_time"].max()

    # daily archives to fill up to today
    for day in pd.date_range(last.normalize() + pd.Timedelta(days=1), now.normalize(), freq="D"):
        d = day.strftime("%Y-%m-%d")
        url = f"{BASE}/daily/klines/{pair}/1m/{pair}-1m-{d}.zip"
        raw = fetch(url)
        if raw is None:
            continue
        frames.append(read_zip(raw))
        print(f"  {pair} {d}: ok", flush=True)

    df = pd.concat(frames, ignore_index=True)
    df = df[df["open_time"] >= DATA_START]
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype("int64")
    df = df[COLS[:-1]]

    out = Path(f"data/{sym.lower()}_1m.parquet")
    df.to_parquet(out, index=False)
    print(f"  -> {out}  rows={len(df):,}  range={df['open_time'].iloc[0]} ~ {df['open_time'].iloc[-1]}", flush=True)


if __name__ == "__main__":
    for sym in sys.argv[1:]:
        print(f"Downloading {sym}USDT 1m ...", flush=True)
        download_symbol(sym.upper())
