#!/usr/bin/env python3
"""Resumable 7-Day Historical Polymarket L2 -> 1Hz L1 Tape + Spot/Intel ETL.

Ingests tick-level Polymarket BTC 15m (series_id=10192) and BTC 1h (series_id=10114)
orderbook events from PendulumFlow V3.1 HuggingFace Parquet archive, joins causal
1s Binance Spot (BTCUSDT, ETHUSDT), builds strictly causal 1m MarketIntel snapshots
(Binance Spot/Perp 1m, Deribit DVOL, Coinbase BTC-USD), and writes schema-aligned
Parquet files under ``data/research/historical_tape_7d/``.

Uses ``duckdb`` CLI for streaming HTTPS Parquet pushdown and ZSTD Parquet output,
never touching production PostgreSQL or modifying repository source/config files.

Download-first mode (``--download-first``, added for the 90-day extension):
the default behaviour is unchanged so the verified 7-day dataset remains
reproducible with the original remote-DuckDB path. With ``--download-first``,
each day's hourly Parquet files are first downloaded whole with parallel
``curl`` into ``<out-dir>/_raw/{YYYY-MM-DD}/`` (primary
``{date}T{hh}.crypto.bitcoin.parquet``, fallback ``{date}T{hh}.crypto.parquet``),
the identical DuckDB export queries then run against the LOCAL files, and the
raw day directory is deleted after successful processing (``--keep-raw`` to
retain). Whole-file transfer is unavoidable: PendulumFlow ``market`` is a
length-prefixed serialized blob, so byte/blob-equality pushdown filtering
cannot skip remote bytes, and remote HTTPS scans throttle to 0 rows under
concurrency. In download-first mode ``opening_state.parquet`` is skipped:
all BTC 15m/1h windows align to hour boundaries and the first in-hour
``book``/``best_bid_ask`` event initializes L2 state (the first 27 days of
the 90-day tape, ingested remotely, did use opening_state; the difference is
confined to the first seconds of a window before its first tick event).
Download-first additionally verifies the downloaded hour set against the HF
tree (one retry pass, then fail without saving) so a throttled transfer can
never silently produce a partial day; ``--force-tape`` rebuilds a single
day's tape without rebuilding catalog/spot/intel.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
DATA_RESOLUTIONS_URL = "https://data-api.polymarket.com/v2/resolutions"
HF_BASE_URL = (
    "https://huggingface.co/datasets/chitoyuuri/polymarket-l2-v3-1-archive/resolve/main/v3.1"
)
HF_TREE_URL = (
    "https://huggingface.co/api/datasets/chitoyuuri/polymarket-l2-v3-1-archive/tree/main/v3.1"
)
BINANCE_VISION_BASE = "https://data.binance.vision/data"
BINANCE_SPOT_REST = "https://data-api.binance.vision/api/v3/klines"
BINANCE_PERP_REST = "https://fapi.binance.com/fapi/v1/klines"
DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"

SERIES_MAP = {
    10192: 15,
    10114: 60,
}

_SQRT_MIN_PER_YEAR = math.sqrt(525_600.0)
_MS_PER_MIN = 60_000


def _iso_to_sec(s: str | None) -> int | None:
    if not s:
        return None
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return int(datetime.fromisoformat(s).timestamp())
    except ValueError:
        return None


def _token_dec_to_hex(token_id_str: str) -> str:
    return "0x" + int(token_id_str).to_bytes(32, "big").hex()


def _df_to_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """Write DataFrame to ZSTD Parquet via DuckDB CLI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        os.environ.get("OPENCODE_TMP", "/private/var/folders/pd/31n_28yj5n53j5yrz2y2khm40000gn/T/opencode")
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", dir=tmp_dir, delete=False
    ) as tmp_csv:
        tmp_csv_path = Path(tmp_csv.name)
    tmp_pq_path = out_path.with_suffix(".parquet.tmp")
    try:
        df.to_csv(tmp_csv_path, index=False)
        sql = (
            f"COPY (SELECT * FROM read_csv('{tmp_csv_path}', header=true, auto_detect=true, "
            f"nullstr='', sample_size=-1)) TO '{tmp_pq_path}' (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
        res = subprocess.run(["duckdb", "-c", sql], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"DuckDB parquet write failed for {out_path}: {res.stderr}")
        tmp_pq_path.replace(out_path)
    finally:
        tmp_csv_path.unlink(missing_ok=True)
        tmp_pq_path.unlink(missing_ok=True)


def read_parquet_df(path: Path, columns: list[str] | None = None, where: str | None = None) -> pd.DataFrame:
    """Read a Parquet file into DataFrame via DuckDB CLI."""
    cols = ", ".join(columns) if columns else "*"
    sql = f"SELECT {cols} FROM read_parquet('{path}')"
    if where:
        sql += f" WHERE {where}"
    tmp_dir = Path(
        os.environ.get("OPENCODE_TMP", "/private/var/folders/pd/31n_28yj5n53j5yrz2y2khm40000gn/T/opencode")
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".csv", dir=tmp_dir, delete=False) as tf:
        tmp_csv = Path(tf.name)
    try:
        copy_sql = f"COPY ({sql}) TO '{tmp_csv}' (HEADER, DELIMITER ',');"
        res = subprocess.run(["duckdb", "-c", copy_sql], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"DuckDB read_parquet failed for {path}: {res.stderr}")
        return pd.read_csv(tmp_csv)
    finally:
        tmp_csv.unlink(missing_ok=True)


def _http_get_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    max_retries: int = 4,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = client.get(url, params=params, follow_redirects=True)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            return r
        except Exception as exc:
            last_exc = exc
            time.sleep(min(8.0, 0.75 * (2**attempt)))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"HTTP retries exhausted for {url}")


# ---------------------------------------------------------------------------
# Step 1: Market Catalog & Ground-Truth Settlements
# ---------------------------------------------------------------------------


def build_catalog(
    start_d: date,
    end_d: date,
    out_dir: Path,
    *,
    force: bool = False,
) -> pd.DataFrame:
    cat_path = out_dir / "catalog.parquet"
    if cat_path.exists() and not force:
        print(f"[Step 1] Using cached {cat_path}")
        return read_parquet_df(cat_path)

    start_ts_sec = int(datetime(start_d.year, start_d.month, start_d.day, 0, 0, 0, tzinfo=UTC).timestamp())
    end_ts_sec = int(datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=UTC).timestamp())
    cutoff_iso = (
        datetime.fromtimestamp(start_ts_sec - 2 * 86400, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    rows_by_cid: dict[str, dict[str, Any]] = {}
    with httpx.Client(timeout=25.0, headers={"User-Agent": "poly-mm-etl/1.0"}) as client:
        for sid, iv_mins in SERIES_MAP.items():
          # Gamma rejects offset >~2000 (422 "offset too large, use
          # /events/keyset"); paginate in 7-day endDate chunks instead
          # (<=~672 events/chunk for 15m), deduped by condition_id below.
          chunk_start = start_d
          while chunk_start <= end_d:
            chunk_end_excl = min(chunk_start + timedelta(days=7), end_d + timedelta(days=1))
            chunk_min_iso = datetime(chunk_start.year, chunk_start.month, chunk_start.day, tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            chunk_max_iso = datetime(chunk_end_excl.year, chunk_end_excl.month, chunk_end_excl.day, tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            offset = 0
            while True:
                r = _http_get_retry(
                    client,
                    GAMMA_EVENTS_URL,
                    params={
                        "series_id": sid,
                        "closed": "true",
                        "limit": 100,
                        "offset": offset,
                        "order": "endDate",
                        "ascending": "false",
                        "end_date_min": chunk_min_iso,
                        "end_date_max": chunk_max_iso,
                    },
                )
                r.raise_for_status()
                evs = r.json()
                if not evs:
                    break
                min_ed = None
                for ev in evs:
                    ed_str = ev.get("endDate") or ""
                    if min_ed is None or ed_str < min_ed:
                        min_ed = ed_str
                    for m in ev.get("markets") or []:
                        cid = str(m.get("conditionId") or "").lower().strip()
                        if not cid.startswith("0x"):
                            continue
                        slug = str(m.get("slug") or ev.get("slug") or "")
                        we_sec = _iso_to_sec(m.get("endDate") or ev.get("endDate"))
                        ws_sec = _iso_to_sec(m.get("eventStartTime"))
                        if ws_sec is None:
                            try:
                                ws_sec = int(slug.rsplit("-", 1)[-1])
                            except Exception:
                                ws_sec = (we_sec - iv_mins * 60) if we_sec is not None else None
                        if ws_sec is None or we_sec is None:
                            continue
                        if not (we_sec > start_ts_sec and ws_sec <= end_ts_sec):
                            continue

                        try:
                            outcomes = json.loads(m.get("outcomes") or "[]")
                            clob_ids = json.loads(m.get("clobTokenIds") or "[]")
                            out_prices = json.loads(m.get("outcomePrices") or "[]")
                        except Exception:
                            continue
                        if len(outcomes) != 2 or len(clob_ids) != 2:
                            continue

                        out_lower = [str(o).strip().lower() for o in outcomes]
                        if "up" not in out_lower or "down" not in out_lower:
                            continue
                        up_idx = out_lower.index("up")
                        dn_idx = out_lower.index("down")

                        up_tid = str(clob_ids[up_idx])
                        dn_tid = str(clob_ids[dn_idx])
                        gamma_winner = None
                        if len(out_prices) == 2:
                            try:
                                p_up = float(out_prices[up_idx])
                                p_dn = float(out_prices[dn_idx])
                                if p_up >= 0.99 and p_dn <= 0.01:
                                    gamma_winner = "Up"
                                elif p_dn >= 0.99 and p_up <= 0.01:
                                    gamma_winner = "Down"
                            except Exception:
                                pass

                        rows_by_cid[cid] = {
                            "condition_id": cid,
                            "slug": slug,
                            "symbol": "BTC",
                            "interval_mins": int(iv_mins),
                            "window_start_sec": int(ws_sec),
                            "window_end_sec": int(we_sec),
                            "up_token_id": up_tid,
                            "dn_token_id": dn_tid,
                            "up_token_hex": _token_dec_to_hex(up_tid),
                            "dn_token_hex": _token_dec_to_hex(dn_tid),
                            "up_idx": int(up_idx),
                            "dn_idx": int(dn_idx),
                            "gamma_winner": gamma_winner,
                            "official_winner": None,
                            "resolution_source": None,
                        }
                if (min_ed and min_ed < chunk_min_iso) or len(evs) < 100:
                    break
                offset += 100
            chunk_start = chunk_end_excl

        # Cross-check official settlements via data-api v2/resolutions in batches of 15 (API max <= 20)
        cids_sorted = sorted(rows_by_cid.keys())
        for i in range(0, len(cids_sorted), 15):
            batch = cids_sorted[i : i + 15]
            try:
                rr = _http_get_retry(
                    client, DATA_RESOLUTIONS_URL, params={"condition": ",".join(batch)}
                )
                if rr.status_code != 200:
                    print(f"[Step 1] Warning: v2/resolutions HTTP {rr.status_code}: {rr.text[:160]}")
                    continue
                payload = rr.json().get("data") or []
                for item in payload:
                    cid = str(item.get("condition_id") or "").lower().strip()
                    if cid not in rows_by_cid:
                        continue
                    row = rows_by_cid[cid]
                    status = str(item.get("status") or "").lower()
                    payouts = item.get("payouts") or []
                    if status == "resolved" and len(payouts) == 2:
                        p_up = float(payouts[row["up_idx"]])
                        p_dn = float(payouts[row["dn_idx"]])
                        if p_up > p_dn:
                            row["official_winner"] = "Up"
                        elif p_dn > p_up:
                            row["official_winner"] = "Down"
                        rep = item.get("reporter") or item.get("resolution_source") or "resolved"
                        row["resolution_source"] = f"data_api_{rep}"
            except Exception as exc:
                print(f"[Step 1] Warning: v2/resolutions batch failed: {exc}")

    for row in rows_by_cid.values():
        if not row["official_winner"]:
            if row["gamma_winner"]:
                row["official_winner"] = row["gamma_winner"]
                row["resolution_source"] = "gamma_api"
            else:
                row["resolution_source"] = "unresolved"
        row.pop("up_idx", None)
        row.pop("dn_idx", None)

    df = pd.DataFrame(rows_by_cid.values()).sort_values(
        ["window_start_sec", "interval_mins", "condition_id"]
    ).reset_index(drop=True)
    _df_to_parquet(df, cat_path)
    print(
        f"[Step 1] Saved {cat_path}: {len(df)} markets "
        f"(15m={(df['interval_mins']==15).sum()}, 1h={(df['interval_mins']==60).sum()}, "
        f"resolved={df['official_winner'].isin(['Up','Down']).sum()})"
    )
    return df


# ---------------------------------------------------------------------------
# Step 3: Free Historical Spot & Market Intel Enrichment
# ---------------------------------------------------------------------------


def _parse_binance_zip_bytes(raw_bytes: bytes) -> list[list[Any]]:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        fname = zf.namelist()[0]
        rows: list[list[Any]] = []
        with zf.open(fname) as f:
            text_stream = io.TextIOWrapper(f, encoding="utf-8")
            reader = csv.reader(text_stream)
            for r in reader:
                if not r or not r[0][0].isdigit():
                    continue
                open_ts = int(r[0])
                if open_ts > 100_000_000_000_000:  # microseconds -> ms
                    open_ts //= 1000
                rows.append([
                    open_ts,
                    float(r[1]),
                    float(r[2]),
                    float(r[3]),
                    float(r[4]),
                    float(r[5]),
                    float(r[9]),  # taker_buy_base_vol
                ])
        return rows


def _fetch_binance_vision_or_rest(
    client: httpx.Client,
    market: str,  # "spot" or "futures/um"
    symbol: str,
    interval: str,
    d: date,
) -> pd.DataFrame:
    ds = d.strftime("%Y-%m-%d")
    url = f"{BINANCE_VISION_BASE}/{market}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{ds}.zip"
    r = _http_get_retry(client, url)
    if r.status_code == 200:
        rows = _parse_binance_zip_bytes(r.content)
        return pd.DataFrame(
            rows, columns=["open_ms", "open", "high", "low", "close", "volume", "taker_buy_base"]
        )

    # REST fallback (mostly for most-recent day if zip not yet uploaded)
    rest_url = BINANCE_SPOT_REST if market == "spot" else BINANCE_PERP_REST
    day_start_ms = int(datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    day_end_ms = day_start_ms + 86_400_000 - 1
    cur = day_start_ms
    out_rows: list[list[Any]] = []
    step_ms = 1000 if interval == "1s" else 60_000
    while cur <= day_end_ms:
        rr = _http_get_retry(
            client,
            rest_url,
            params={
                "symbol": symbol,
                "interval": interval,
                "startTime": cur,
                "endTime": day_end_ms,
                "limit": 1000,
            },
        )
        if rr.status_code != 200:
            break
        batch = rr.json()
        if not batch:
            break
        for k in batch:
            oms = int(k[0])
            if oms > 100_000_000_000_000:
                oms //= 1000
            out_rows.append([
                oms,
                float(k[1]),
                float(k[2]),
                float(k[3]),
                float(k[4]),
                float(k[5]),
                float(k[9]),
            ])
        last_oms = int(batch[-1][0])
        if last_oms > 100_000_000_000_000:
            last_oms //= 1000
        if len(batch) < 1000 or last_oms >= day_end_ms:
            break
        cur = last_oms + step_ms
    return pd.DataFrame(
        out_rows, columns=["open_ms", "open", "high", "low", "close", "volume", "taker_buy_base"]
    )


def build_spot_and_intel(
    start_d: date,
    end_d: date,
    out_dir: Path,
    *,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spot1s_path = out_dir / "spot_1s.parquet"
    spot1m_path = out_dir / "spot_1m.parquet"
    intel_path = out_dir / "intel.parquet"

    if spot1s_path.exists() and spot1m_path.exists() and intel_path.exists() and not force:
        print(f"[Step 3] Using cached {spot1s_path}, {spot1m_path}, {intel_path}")
        return (
            read_parquet_df(spot1s_path),
            read_parquet_df(spot1m_path),
            read_parquet_df(intel_path),
        )

    days_main: list[date] = []
    cur = start_d
    while cur <= end_d:
        days_main.append(cur)
        cur += timedelta(days=1)

    warmup_d = start_d - timedelta(days=1)
    days_with_warmup = [warmup_d] + days_main

    with httpx.Client(timeout=45.0, headers={"User-Agent": "poly-mm-etl/1.0"}) as client:
        # 1) 1s Binance Spot (BTCUSDT + ETHUSDT)
        if not spot1s_path.exists() or force:
            print(f"[Step 3a] Downloading 1s spot klines for {len(days_main)} days...")
            btc_1s_parts = []
            eth_1s_parts = []
            for d in days_main:
                dfb = _fetch_binance_vision_or_rest(client, "spot", "BTCUSDT", "1s", d)
                dfe = _fetch_binance_vision_or_rest(client, "spot", "ETHUSDT", "1s", d)
                if not dfb.empty:
                    btc_1s_parts.append(dfb[["open_ms", "close"]].assign(ts_ms=lambda x: x["open_ms"] + 999))
                if not dfe.empty:
                    eth_1s_parts.append(dfe[["open_ms", "close"]].assign(ts_ms=lambda x: x["open_ms"] + 999))
            btc_1s = pd.concat(btc_1s_parts, ignore_index=True).drop_duplicates("ts_ms").rename(
                columns={"close": "btc_mid"}
            )[["ts_ms", "btc_mid"]]
            eth_1s = pd.concat(eth_1s_parts, ignore_index=True).drop_duplicates("ts_ms").rename(
                columns={"close": "eth_mid"}
            )[["ts_ms", "eth_mid"]]
            spot_1s_df = pd.merge(btc_1s, eth_1s, on="ts_ms", how="outer").sort_values("ts_ms").reset_index(drop=True)
            _df_to_parquet(spot_1s_df, spot1s_path)
            print(f"[Step 3a] Saved {spot1s_path}: {len(spot_1s_df):,} rows")
        else:
            spot_1s_df = read_parquet_df(spot1s_path)

        # 2) 1m Spot (BTCUSDT + ETHUSDT) including warmup day
        if not spot1m_path.exists() or force:
            print(f"[Step 3b] Downloading 1m spot klines ({warmup_d}..{end_d})...")
            s1m_parts = []
            for sym_pair, sym in [("BTCUSDT", "BTC"), ("ETHUSDT", "ETH")]:
                for d in days_with_warmup:
                    dfm = _fetch_binance_vision_or_rest(client, "spot", sym_pair, "1m", d)
                    if not dfm.empty:
                        dfm = dfm.copy()
                        dfm["symbol"] = sym
                        dfm["close_ms"] = dfm["open_ms"] + _MS_PER_MIN
                        s1m_parts.append(dfm[[
                            "symbol", "open_ms", "close_ms", "open", "high", "low", "close", "volume", "taker_buy_base"
                        ]])
            spot_1m_df = (
                pd.concat(s1m_parts, ignore_index=True)
                .drop_duplicates(["symbol", "open_ms"])
                .sort_values(["symbol", "open_ms"])
                .reset_index(drop=True)
            )
            _df_to_parquet(spot_1m_df, spot1m_path)
            print(f"[Step 3b] Saved {spot1m_path}: {len(spot_1m_df):,} rows")
        else:
            spot_1m_df = read_parquet_df(spot1m_path)

        # 3) Intel 1m reconstruction (Binance Spot/Perp + Deribit DVOL + Coinbase)
        if not intel_path.exists() or force:
            print(f"[Step 3c] Fetching Perp 1m, Deribit DVOL, Coinbase BTC-USD ({warmup_d}..{end_d})...")
            perp_parts = []
            for d in days_with_warmup:
                dfp = _fetch_binance_vision_or_rest(client, "futures/um", "BTCUSDT", "1m", d)
                if not dfp.empty:
                    perp_parts.append(dfp)
            perp_df = (
                pd.concat(perp_parts, ignore_index=True)
                .drop_duplicates("open_ms")
                .sort_values("open_ms")
                .reset_index(drop=True)
                if perp_parts
                else pd.DataFrame(columns=["open_ms", "close", "volume", "taker_buy_base"])
            )

            w_start_ms = int(datetime(warmup_d.year, warmup_d.month, warmup_d.day, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
            w_end_ms = int(datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=UTC).timestamp() * 1000) + 60_000

            # Deribit DVOL (12h chunks)
            dvol_map: dict[int, float] = {}
            cur_ms = w_start_ms
            while cur_ms < w_end_ms:
                nxt_ms = min(w_end_ms, cur_ms + 12 * 3_600_000)
                try:
                    rd = _http_get_retry(
                        client,
                        DERIBIT_DVOL_URL,
                        params={
                            "currency": "BTC",
                            "resolution": "60",
                            "start_timestamp": str(cur_ms),
                            "end_timestamp": str(nxt_ms),
                        },
                    )
                    if rd.status_code == 200:
                        for row in (rd.json().get("result") or {}).get("data") or []:
                            dvol_map[int(row[0])] = float(row[4])
                except Exception as exc:
                    print(f"[Step 3c] Deribit warning at {cur_ms}: {exc}")
                cur_ms = nxt_ms

            # Coinbase BTC-USD 1m (4h chunks = 240 bars <= 300 limit)
            cb_map: dict[int, float] = {}
            cur_sec = w_start_ms // 1000
            end_sec_cb = w_end_ms // 1000
            while cur_sec < end_sec_cb:
                nxt_sec = min(end_sec_cb, cur_sec + 4 * 3600)
                try:
                    rc = _http_get_retry(
                        client,
                        COINBASE_CANDLES_URL,
                        params={
                            "granularity": "60",
                            "start": datetime.fromtimestamp(cur_sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "end": datetime.fromtimestamp(nxt_sec, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    )
                    if rc.status_code == 200:
                        rows_cb = rc.json()
                        if isinstance(rows_cb, list):
                            for row in rows_cb:
                                if isinstance(row, list) and len(row) >= 5:
                                    cb_map[int(row[0]) * 1000] = float(row[4])
                    time.sleep(0.12)
                except Exception as exc:
                    print(f"[Step 3c] Coinbase warning at {cur_sec}: {exc}")
                cur_sec = nxt_sec

            btc_1m = spot_1m_df[spot_1m_df["symbol"] == "BTC"].sort_values("open_ms").reset_index(drop=True)
            spot_map = {
                int(r.open_ms): (float(r.close), float(r.volume), float(r.taker_buy_base))
                for r in btc_1m.itertuples(index=False)
            }
            perp_map = {
                int(r.open_ms): (float(r.close), float(r.volume), float(r.taker_buy_base))
                for r in perp_df.itertuples(index=False)
            }

            main_start_ms = int(
                datetime(start_d.year, start_d.month, start_d.day, 0, 0, 0, tzinfo=UTC).timestamp() * 1000
            )
            main_end_ms = int(
                datetime(end_d.year, end_d.month, end_d.day, 23, 59, 0, tzinfo=UTC).timestamp() * 1000
            )

            # Build causal 1m intel snapshots matching src/poly_mm/intel.py
            intel_rows: list[dict[str, Any]] = []
            # Pre-collect sorted keys for fast sliding slices
            all_open_ms = sorted(spot_map.keys())
            dvol_ts_sorted = sorted(dvol_map.keys())
            dvol_ptr = 0

            # Precompute spot arrays aligned on 1m timeline
            for ts_ms in range(main_start_ms, main_end_ms + _MS_PER_MIN, _MS_PER_MIN):
                # Latest strictly closed 1m bar has open_ms <= ts_ms - 60_000
                latest_open = ts_ms - _MS_PER_MIN
                # Gather closed spot bars in last 240 mins
                sp_keys = [k for k in range(latest_open - 239 * _MS_PER_MIN, latest_open + 1, _MS_PER_MIN) if k in spot_map]
                if not sp_keys:
                    continue
                sp_bars = [spot_map[k] for k in sp_keys]
                sp_closes = [b[0] for b in sp_bars]
                spot_close = sp_closes[-1]

                # spot_rv_60m_bps (last 61 closes -> 60 log returns)
                rv60 = None
                c61 = sp_closes[-61:]
                if len(c61) >= 6:
                    lr2 = [math.log(c61[i] / c61[i - 1]) ** 2 for i in range(1, len(c61)) if c61[i - 1] > 0 and c61[i] > 0]
                    if len(lr2) >= 5:
                        rv60 = math.sqrt(sum(lr2) / len(lr2)) * 1e4

                # btc_ret_5m_bps
                ret5m = None
                if len(sp_closes) >= 6 and sp_closes[-6] > 0 and sp_closes[-1] > 0:
                    ret5m = math.log(sp_closes[-1] / sp_closes[-6]) * 1e4

                def _ofi(bars_list: list[tuple[float, float, float]], w: int) -> float | None:
                    sl = bars_list[-w:] if len(bars_list) >= w else bars_list
                    if not sl:
                        return None
                    v = sum(x[1] for x in sl)
                    if v <= 1e-12:
                        return None
                    tb = sum(x[2] for x in sl)
                    return max(-0.5, min(0.5, (tb / v) - 0.5))

                spot_ofi_5m = _ofi(sp_bars, 5)
                spot_ofi_15m = _ofi(sp_bars, 15)
                spot_ofi_1h = _ofi(sp_bars, 60)

                # Perp features (strictly closed open_ms <= latest_open)
                pp_keys = [k for k in range(latest_open - 59 * _MS_PER_MIN, latest_open + 1, _MS_PER_MIN) if k in perp_map]
                # Require perp to be fresh within 3 mins of ts_ms (matching intel_ttl_sec=180)
                perp_fresh = bool(pp_keys and (ts_ms - (pp_keys[-1] + _MS_PER_MIN)) <= 180_000)
                perp_close = perp_map[pp_keys[-1]][0] if perp_fresh else None
                perp_ofi_5m = _ofi([perp_map[k] for k in pp_keys], 5) if perp_fresh else None
                perp_ofi_15m = _ofi([perp_map[k] for k in pp_keys], 15) if perp_fresh else None

                basis_bps = None
                dbasis_5m_bps = None
                if perp_fresh:
                    common_sp = [k for k in sp_keys[-60:] if k in perp_map]
                    if common_sp:
                        lk = common_sp[-1]
                        basis_bps = ((perp_map[lk][0] / spot_map[lk][0]) - 1.0) * 1e4
                        if len(common_sp) >= 6:
                            pk = common_sp[-6]
                            dbasis_5m_bps = basis_bps - (((perp_map[pk][0] / spot_map[pk][0]) - 1.0) * 1e4)

                # Deribit DVOL (strictly causal: latest bar timestamp <= ts_ms - 60_000 or ts_ms)
                while dvol_ptr + 1 < len(dvol_ts_sorted) and dvol_ts_sorted[dvol_ptr + 1] <= ts_ms - _MS_PER_MIN:
                    dvol_ptr += 1
                dvol_pct = None
                dvol_1m_bps = None
                iv_rv60_ratio = None
                if dvol_ts_sorted and dvol_ts_sorted[dvol_ptr] <= ts_ms - _MS_PER_MIN and (ts_ms - dvol_ts_sorted[dvol_ptr]) <= 360_000:
                    dvol_pct = dvol_map[dvol_ts_sorted[dvol_ptr]]
                    if dvol_pct > 0:
                        dvol_1m_bps = (dvol_pct / 100.0) / _SQRT_MIN_PER_YEAR * 1e4
                        if rv60 is not None and rv60 > 0.5:
                            iv_rv60_ratio = dvol_1m_bps / rv60

                eff_vol_bps = None
                if rv60 is not None and dvol_1m_bps is not None:
                    eff_vol_bps = 0.65 * rv60 + 0.35 * dvol_1m_bps
                elif rv60 is not None:
                    eff_vol_bps = rv60
                elif dvol_1m_bps is not None:
                    eff_vol_bps = dvol_1m_bps

                er_30m = None
                c31 = sp_closes[-31:]
                if len(c31) == 31 and c31[0] > 0 and c31[-1] > 0:
                    path = sum(abs(math.log(c31[i] / c31[i - 1])) for i in range(1, 31) if c31[i - 1] > 0 and c31[i] > 0)
                    if path > 1e-12:
                        er_30m = max(0.0, min(1.0, abs(math.log(c31[-1] / c31[0])) / path))
                    else:
                        er_30m = 0.0

                # Coinbase 4h premium z-score
                cb_close = None
                cb_prem_bps = None
                cb_prem_z_4h = None
                common_cb = [k for k in sp_keys if k in cb_map]
                if common_cb and (ts_ms - (common_cb[-1] + _MS_PER_MIN)) <= 300_000:
                    prems = [((cb_map[k] / spot_map[k][0]) - 1.0) * 1e4 for k in common_cb if spot_map[k][0] > 0 and cb_map[k] > 0]
                    if prems:
                        cb_close = cb_map[common_cb[-1]]
                        cb_prem_bps = prems[-1]
                        if len(prems) >= 30:
                            mean_p = sum(prems) / len(prems)
                            var_p = sum((v - mean_p) ** 2 for v in prems) / len(prems)
                            std_p = math.sqrt(max(var_p, 1e-12))
                            if std_p > 0.05:
                                cb_prem_z_4h = (cb_prem_bps - mean_p) / std_p

                intel_rows.append({
                    "ts_ms": ts_ms,
                    "symbol": "BTC",
                    "spot_close": spot_close,
                    "perp_close": perp_close,
                    "coinbase_close": cb_close,
                    "spot_rv_60m_bps": rv60,
                    "btc_ret_5m_bps": ret5m,
                    "spot_ofi_5m": spot_ofi_5m,
                    "spot_ofi_15m": spot_ofi_15m,
                    "spot_ofi_1h": spot_ofi_1h,
                    "perp_ofi_5m": perp_ofi_5m,
                    "perp_ofi_15m": perp_ofi_15m,
                    "perp_spot_basis_bps": basis_bps,
                    "dbasis_5m_bps": dbasis_5m_bps,
                    "dvol_pct": dvol_pct,
                    "dvol_1m_bps": dvol_1m_bps,
                    "iv_rv60_ratio": iv_rv60_ratio,
                    "coinbase_prem_bps": cb_prem_bps,
                    "cb_prem_z_4h": cb_prem_z_4h,
                    "eff_vol_bps": eff_vol_bps,
                    "er_30m": er_30m,
                })

            intel_df = pd.DataFrame(intel_rows)
            _df_to_parquet(intel_df, intel_path)
            print(
                f"[Step 3c] Saved {intel_path}: {len(intel_df):,} rows "
                f"(perp_nonnull={intel_df['perp_close'].notna().sum():,}, "
                f"dvol_nonnull={intel_df['dvol_pct'].notna().sum():,}, "
                f"cb_nonnull={intel_df['coinbase_close'].notna().sum():,})"
            )
        else:
            intel_df = read_parquet_df(intel_path)

    return spot_1s_df, spot_1m_df, intel_df


# ---------------------------------------------------------------------------
# Step 2: Polymarket L2 -> 1Hz L1 Tape Reconstruction
# ---------------------------------------------------------------------------


def _list_available_hours(d: date) -> set[int]:
    ds = d.strftime("%Y-%m-%d")
    with httpx.Client(timeout=20.0, headers={"User-Agent": "poly-mm-etl/1.0"}) as client:
        r = _http_get_retry(client, f"{HF_TREE_URL}/{ds}")
        if r.status_code != 200:
            return set()
        hrs: set[int] = set()
        for item in r.json():
            if item.get("type") == "directory":
                try:
                    hrs.add(int(str(item["path"]).rsplit("/", 1)[-1]))
                except ValueError:
                    pass
        return hrs


def _curl_download(url: str, dest: Path) -> tuple[bool, str]:
    """Download one file with curl; resume (-C -) on retries. Returns (ok, http_code).

    Success requires curl exit 0 AND http 200 AND the Parquet PAR1 footer
    magic — ``-w %{http_code}`` prints 200 even when HF closes a throttled
    transfer early, leaving a truncated file that must be resumed, not kept.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    code = "000"
    for attempt in range(4):
        cmd = ["curl", "-sL", "--retry", "3", "--retry-delay", "2", "-o", str(dest)]
        if attempt > 0 and dest.exists() and dest.stat().st_size > 0:
            cmd += ["-C", "-"]
        cmd += ["-w", "%{http_code}", url]
        res = subprocess.run(cmd, capture_output=True, text=True)
        code = (res.stdout or "").strip()[-3:]
        if code == "404":
            dest.unlink(missing_ok=True)
            return False, code
        if res.returncode == 0 and code == "200" and dest.exists() and dest.stat().st_size > 8:
            with open(dest, "rb") as fh:
                fh.seek(-4, 2)
                if fh.read() == b"PAR1":
                    return True, code
        time.sleep(min(8.0, 1.0 * (2**attempt)))
    return False, code


def _download_hour(ds: str, hh: int, raw_day_dir: Path) -> tuple[int, Path | None]:
    """Download one hourly file (primary crypto.bitcoin, fallback crypto)."""
    hh_s = f"{hh:02d}"
    primary = raw_day_dir / f"{ds}T{hh_s}.crypto.bitcoin.parquet"
    ok, _ = _curl_download(
        f"{HF_BASE_URL}/{ds}/{hh_s}/{ds}T{hh_s}.crypto.bitcoin.parquet", primary
    )
    if ok:
        return hh, primary
    fallback = raw_day_dir / f"{ds}T{hh_s}.crypto.parquet"
    ok, _ = _curl_download(
        f"{HF_BASE_URL}/{ds}/{hh_s}/{ds}T{hh_s}.crypto.parquet", fallback
    )
    if ok:
        return hh, fallback
    return hh, None


def _download_day(
    ds: str, out_dir: Path, *, workers: int = 12
) -> tuple[dict[int, Path], float, float]:
    """Parallel whole-file download of a day's 24 hourly files into _raw/{ds}/.

    Returns (hour -> local path, wall_seconds, aggregate_MB_per_s).
    """
    raw_day_dir = (out_dir / "_raw" / ds).resolve()
    raw_day_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    found: dict[int, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for hh, path in ex.map(lambda h: _download_hour(ds, h, raw_day_dir), range(24)):
            if path is not None:
                found[hh] = path
    # Completeness guard: the HF tree is authoritative for which hours exist.
    # A throttled/truncated download must never silently produce a partial
    # day file (that bit 2026-10-20/22 during the first 90d run). Retry any
    # missing tree hour once, then fail loudly instead of saving a stub.
    tree_hours = _list_available_hours(date.fromisoformat(ds))
    missing = sorted(tree_hours - set(found))
    if missing:
        print(f"[DL] {ds}: retrying missing hours {missing} (tree has {len(tree_hours)} hours)")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for hh, path in ex.map(lambda h: _download_hour(ds, h, raw_day_dir), missing):
                if path is not None:
                    found[hh] = path
        still = sorted(tree_hours - set(found))
        if still:
            raise RuntimeError(
                f"Download incomplete for {ds}: hours {still} unavailable after retry "
                f"(kept in _raw/{ds} for resume; day NOT saved)"
            )
    wall = time.time() - t0
    total_mb = sum(p.stat().st_size for p in found.values()) / (1024 * 1024)
    mbps = total_mb / wall if wall > 0 else 0.0
    print(
        f"[DL] {ds}: downloaded {len(found)}/24 hours, {total_mb:.0f} MB "
        f"in {wall:.1f}s ({mbps:.1f} MB/s aggregate, workers={workers})"
    )
    return found, wall, mbps


def _duckdb_export_hour(url: str, sql_select: str, out_csv: Path, max_retries: int = 4) -> bool:
    """Stream filtered events from remote HuggingFace Parquet to a local CSV via DuckDB."""
    sql = f"COPY ({sql_select}) TO '{out_csv}' (HEADER, DELIMITER ',');"
    for attempt in range(max_retries):
        res = subprocess.run(["duckdb", "-c", sql], capture_output=True, text=True)
        if res.returncode == 0:
            return True
        err = res.stderr or ""
        if "404" in err or "HTTP Error 404" in err:
            return False
        time.sleep(min(10.0, 1.0 * (2**attempt)))
    raise RuntimeError(f"DuckDB failed after {max_retries} attempts for {url}: {res.stderr}")


def _reconstruct_hour(
    ds: str,
    hh: int,
    markets: list[dict[str, Any]],
    local_tick_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Download & reconstruct 1Hz L1 snapshots for all markets starting in hour (ds, hh).

    When ``local_tick_path`` is given (download-first mode), the identical
    export query runs against the local file and opening_state is skipped
    (first in-hour book/best_bid_ask initializes state).
    """
    if not markets:
        return []

    hh_s = f"{hh:02d}"
    cids_sql = ", ".join(f"'{m['condition_id']}'" for m in markets)
    open_url = f"{HF_BASE_URL}/{ds}/{hh_s}/{ds}T{hh_s}.opening_state.parquet"
    tick_url = f"{HF_BASE_URL}/{ds}/{hh_s}/{ds}T{hh_s}.crypto.bitcoin.parquet"

    tmp_dir = Path(
        os.environ.get("OPENCODE_TMP", "/private/var/folders/pd/31n_28yj5n53j5yrz2y2khm40000gn/T/opencode")
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)
    open_csv = tmp_dir / f"pf_open_{ds}_{hh_s}_{os.getpid()}.csv"
    tick_csv = tmp_dir / f"pf_tick_{ds}_{hh_s}_{os.getpid()}.csv"

    try:
        open_sql = (
            "SELECT lower('0x' || hex(market)) AS cid, "
            "lower('0x' || hex(asset_id)) AS aid, "
            "'opening_state' AS event_type, "
            "epoch_ms(book_as_of) AS ts_ms, "
            "0 AS row_ordinal, "
            "false AS mirror_dropped, "
            "CAST(best_bid AS DOUBLE) AS best_bid, "
            "CAST(best_ask AS DOUBLE) AS best_ask, "
            "NULL::DOUBLE AS price, "
            "NULL::DOUBLE AS size, "
            "NULL::VARCHAR AS side, "
            "to_json(bids) AS bids_json, "
            "to_json(asks) AS asks_json "
            f"FROM read_parquet('{open_url}') "
            f"WHERE lower('0x' || hex(market)) IN ({cids_sql})"
        )
        def _tick_sql(url: str) -> str:
            return (
                "SELECT lower('0x' || hex(market)) AS cid, "
                "lower('0x' || hex(asset_id)) AS aid, "
                "event_type, "
                "epoch_ms(timestamp) AS ts_ms, "
                "row_ordinal, "
                "mirror_dropped, "
                "CAST(best_bid AS DOUBLE) AS best_bid, "
                "CAST(best_ask AS DOUBLE) AS best_ask, "
                "CAST(price AS DOUBLE) AS price, "
                "CAST(size AS DOUBLE) AS size, "
                "side, "
                "CASE WHEN event_type = 'book' THEN to_json(bids) ELSE NULL END AS bids_json, "
                "CASE WHEN event_type = 'book' THEN to_json(asks) ELSE NULL END AS asks_json "
                f"FROM read_parquet('{url}') "
                f"WHERE lower('0x' || hex(market)) IN ({cids_sql}) "
                "AND event_type IN ('book', 'price_change', 'best_bid_ask', 'market_resolved') "
                "ORDER BY timestamp, row_ordinal"
            )

        if local_tick_path is not None:
            # Download-first: identical tick query against the LOCAL file;
            # opening_state skipped (first in-hour event initializes state).
            has_open = False
            local_src = str(Path(local_tick_path).resolve())
            has_tick = _duckdb_export_hour(local_src, _tick_sql(local_src), tick_csv)
        else:
            # Opening-state and tick exports are independent; run concurrently
            # (concurrency only — identical queries/outputs as sequential).
            _ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            _f_open = _ex.submit(_duckdb_export_hour, open_url, open_sql, open_csv)
            _f_tick = _ex.submit(_duckdb_export_hour, tick_url, _tick_sql(tick_url), tick_csv)
            has_open = _f_open.result()
            has_tick = _f_tick.result()
            _ex.shutdown(wait=True)
        if not has_tick:
            if local_tick_path is not None:
                return []
            # Archive hours before ~2026-11-22 have no crypto.bitcoin
            # split file; BTC markets live in crypto.parquet (same schema).
            fallback_url = f"{HF_BASE_URL}/{ds}/{hh_s}/{ds}T{hh_s}.crypto.parquet"
            has_tick = _duckdb_export_hour(fallback_url, _tick_sql(fallback_url), tick_csv)
            if not has_tick:
                return []

        # Per-market L2 state
        state: dict[str, dict[str, Any]] = {}
        aid_to_cid: dict[str, str] = {}
        for m in markets:
            cid = m["condition_id"]
            up_h = m["up_token_hex"]
            dn_h = m["dn_token_hex"]
            ws_ms = int(m["window_start_sec"]) * 1000
            we_ms = int(m["window_end_sec"]) * 1000
            aid_to_cid[up_h] = cid
            aid_to_cid[dn_h] = cid
            state[cid] = {
                "meta": m,
                "up": up_h,
                "dn": dn_h,
                "other": {up_h: dn_h, dn_h: up_h},
                "books": {
                    up_h: {"bids": {}, "asks": {}, "l1_bb": None, "l1_ba": None},
                    dn_h: {"bids": {}, "asks": {}, "l1_bb": None, "l1_ba": None},
                },
                "ws_ms": ws_ms,
                "we_ms": we_ms,
                "next_sample_ms": ws_ms,
                "last_l1": None,
                "last_book_change_ms": 0,
                "rows": [],
            }

        def _prune_and_set_l1(bk: dict[str, Any], rbb: float | None, rba: float | None) -> None:
            if rbb is not None:
                if rbb > 0.0:
                    b = bk["bids"]
                    for p in [k for k in b if k > rbb]:
                        del b[p]
                    bk["l1_bb"] = rbb
                else:
                    bk["bids"].clear()
                    bk["l1_bb"] = None
            if rba is not None:
                if rba < 1.0:
                    a = bk["asks"]
                    for p in [k for k in a if k < rba]:
                        del a[p]
                    bk["l1_ba"] = rba
                else:
                    bk["asks"].clear()
                    bk["l1_ba"] = None

        def _l1_tuple(st: dict[str, Any]) -> tuple[float, float, float, float, float, float, float, float]:
            out_vals: list[float] = []
            for aid in (st["up"], st["dn"]):
                bk = st["books"][aid]
                b = bk["bids"]
                a = bk["asks"]
                bb = bk["l1_bb"] if bk["l1_bb"] is not None else (max(b) if b else math.nan)
                ba = bk["l1_ba"] if bk["l1_ba"] is not None else (min(a) if a else math.nan)
                bbs = b.get(bb, math.nan) if (bb is not None and math.isfinite(bb)) else math.nan
                bas = a.get(ba, math.nan) if (ba is not None and math.isfinite(ba)) else math.nan
                out_vals.extend([bb if bb is not None else math.nan, ba if ba is not None else math.nan, bbs, bas])
            return (
                out_vals[0], out_vals[1], out_vals[4], out_vals[5],
                out_vals[2], out_vals[3], out_vals[6], out_vals[7],
            )

        def _emit_sample(st: dict[str, Any], sample_ms: int) -> None:
            m = st["meta"]
            ub, ua, db, da, ubs, uas, dbs, das = _l1_tuple(st)
            st["rows"].append({
                "ts_ms": sample_ms,
                "condition_id": m["condition_id"],
                "symbol": "BTC",
                "interval_mins": int(m["interval_mins"]),
                "window_start_sec": int(m["window_start_sec"]),
                "window_end_sec": int(m["window_end_sec"]),
                "t_rel": float((sample_ms - st["ws_ms"]) / 1000.0),
                "up_bid": ub,
                "up_ask": ua,
                "up_bid_sz": ubs,
                "up_ask_sz": uas,
                "dn_bid": db,
                "dn_ask": da,
                "dn_bid_sz": dbs,
                "dn_ask_sz": das,
                "last_book_change_ms": int(st["last_book_change_ms"]),
                "source": "pendulumflow_v31",
            })

        def _apply_row(r: dict[str, Any]) -> None:
            cid = r["cid"]
            aid = r["aid"]
            st = state.get(cid)
            if st is None or aid not in st["books"]:
                return
            et = r["event_type"]
            ts_ms = int(r["ts_ms"]) if r["ts_ms"] else 0
            md = str(r["mirror_dropped"]).lower() == "true"
            rbb = round(float(r["best_bid"]), 4) if r["best_bid"] else None
            rba = round(float(r["best_ask"]), 4) if r["best_ask"] else None
            books = st["books"]
            other = st["other"]

            if et in ("opening_state", "book"):
                bids_raw = json.loads(r["bids_json"]) if r["bids_json"] else []
                asks_raw = json.loads(r["asks_json"]) if r["asks_json"] else []
                b = {round(float(x["price"]), 4): float(x["size"]) for x in bids_raw if float(x["size"]) > 0.0}
                a = {round(float(x["price"]), 4): float(x["size"]) for x in asks_raw if float(x["size"]) > 0.0}
                books[aid]["bids"] = b
                books[aid]["asks"] = a
                books[aid]["l1_bb"] = max(b) if b else (rbb if (rbb and rbb > 0.0) else None)
                books[aid]["l1_ba"] = min(a) if a else (rba if (rba and rba < 1.0) else None)
                if md:
                    o = other[aid]
                    ob = {round(1.0 - p, 4): sz for p, sz in a.items()}
                    oa = {round(1.0 - p, 4): sz for p, sz in b.items()}
                    books[o]["bids"] = ob
                    books[o]["asks"] = oa
                    books[o]["l1_bb"] = max(ob) if ob else None
                    books[o]["l1_ba"] = min(oa) if oa else None
            elif et == "price_change":
                if not r["price"] or not r["size"]:
                    return
                px = round(float(r["price"]), 4)
                sz = float(r["size"])
                side = r["side"]
                if side == "BUY":
                    if sz > 0.0:
                        books[aid]["bids"][px] = sz
                    else:
                        books[aid]["bids"].pop(px, None)
                    if md:
                        o = other[aid]
                        opx = round(1.0 - px, 4)
                        if sz > 0.0:
                            books[o]["asks"][opx] = sz
                        else:
                            books[o]["asks"].pop(opx, None)
                elif side == "SELL":
                    if sz > 0.0:
                        books[aid]["asks"][px] = sz
                    else:
                        books[aid]["asks"].pop(px, None)
                    if md:
                        o = other[aid]
                        opx = round(1.0 - px, 4)
                        if sz > 0.0:
                            books[o]["bids"][opx] = sz
                        else:
                            books[o]["bids"].pop(opx, None)
                _prune_and_set_l1(books[aid], rbb, rba)
                if md:
                    o_rbb = (round(1.0 - rba, 4) if rba < 1.0 else 0.0) if rba is not None else None
                    o_rba = (round(1.0 - rbb, 4) if rbb > 0.0 else 1.0) if rbb is not None else None
                    _prune_and_set_l1(books[other[aid]], o_rbb, o_rba)
            elif et == "best_bid_ask":
                _prune_and_set_l1(books[aid], rbb, rba)
                if md:
                    o_rbb = (round(1.0 - rba, 4) if rba < 1.0 else 0.0) if rba is not None else None
                    o_rba = (round(1.0 - rbb, 4) if rbb > 0.0 else 1.0) if rbb is not None else None
                    _prune_and_set_l1(books[other[aid]], o_rbb, o_rba)

            cur_l1 = _l1_tuple(st)
            if cur_l1 != st["last_l1"] and ts_ms > 0:
                st["last_l1"] = cur_l1
                st["last_book_change_ms"] = ts_ms

        if has_open and open_csv.exists():
            with open(open_csv, newline="") as f:
                for r in csv.DictReader(f):
                    _apply_row(r)

        with open(tick_csv, newline="") as f:
            for r in csv.DictReader(f):
                st = state.get(r["cid"])
                if st is None:
                    continue
                ts_ms = int(r["ts_ms"])
                while st["next_sample_ms"] < ts_ms and st["next_sample_ms"] <= st["we_ms"]:
                    _emit_sample(st, st["next_sample_ms"])
                    st["next_sample_ms"] += 1000
                _apply_row(r)

        out_rows: list[dict[str, Any]] = []
        for st in state.values():
            # Only flush remainder if at least one book event arrived for this market
            if st["last_book_change_ms"] > 0:
                while st["next_sample_ms"] <= st["we_ms"]:
                    _emit_sample(st, st["next_sample_ms"])
                    st["next_sample_ms"] += 1000
            out_rows.extend(st["rows"])
        return out_rows
    finally:
        open_csv.unlink(missing_ok=True)
        tick_csv.unlink(missing_ok=True)


def build_daily_tapes(
    start_d: date,
    end_d: date,
    out_dir: Path,
    catalog_df: pd.DataFrame,
    spot_1s_df: pd.DataFrame,
    *,
    workers: int = 5,
    force: bool = False,
    download_first: bool = False,
    download_workers: int = 12,
    keep_raw: bool = False,
    force_tape: bool = False,
) -> None:
    tape_dir = out_dir / "tape"
    tape_dir.mkdir(parents=True, exist_ok=True)

    # Prepare spot arrays for fast causal backward join
    btc_sub = spot_1s_df[spot_1s_df["btc_mid"].notna()].sort_values("ts_ms")
    eth_sub = spot_1s_df[spot_1s_df["eth_mid"].notna()].sort_values("ts_ms")
    btc_ts = btc_sub["ts_ms"].to_numpy(dtype=np.int64)
    btc_px = btc_sub["btc_mid"].to_numpy(dtype=np.float64)
    eth_ts = eth_sub["ts_ms"].to_numpy(dtype=np.int64)
    eth_px = eth_sub["eth_mid"].to_numpy(dtype=np.float64)

    def _causal_join(ts_arr: np.ndarray, ref_ts: np.ndarray, ref_px: np.ndarray) -> np.ndarray:
        if len(ref_ts) == 0 or len(ts_arr) == 0:
            return np.full(len(ts_arr), np.nan, dtype=np.float64)
        idx = np.searchsorted(ref_ts, ts_arr, side="right") - 1
        safe = np.maximum(idx, 0)
        ok = (idx >= 0) & ((ts_arr - ref_ts[safe]) <= 10_000)
        return np.where(ok, ref_px[safe], np.nan)

    col_order = [
        "ts_ms", "condition_id", "symbol", "interval_mins", "window_start_sec", "window_end_sec",
        "t_rel", "up_bid", "up_ask", "up_bid_sz", "up_ask_sz", "dn_bid", "dn_ask",
        "dn_bid_sz", "dn_ask_sz", "btc_mid", "eth_mid", "last_book_change_ms", "source",
    ]

    cur = start_d
    while cur <= end_d:
        ds = cur.strftime("%Y-%m-%d")
        day_path = tape_dir / f"dt={ds}.parquet"
        if day_path.exists() and not force and not force_tape:
            print(f"[Step 2] Skipping cached {day_path}")
            cur += timedelta(days=1)
            continue

        t0 = time.time()
        local_map: dict[int, Path] = {}
        dl_wall = 0.0
        if download_first:
            # Download probing is authoritative (handles partial archive days).
            local_map, dl_wall, _mbps = _download_day(
                ds, out_dir, workers=download_workers
            )
            avail_hours = set(local_map.keys())
        else:
            avail_hours = _list_available_hours(cur)
        day_start_sec = int(datetime(cur.year, cur.month, cur.day, 0, 0, 0, tzinfo=UTC).timestamp())
        day_end_sec = day_start_sec + 86_400

        day_cat = catalog_df[
            (catalog_df["window_start_sec"] >= day_start_sec)
            & (catalog_df["window_start_sec"] < day_end_sec)
        ]

        # Group markets by UTC hour
        by_hour: dict[int, list[dict[str, Any]]] = {}
        for row in day_cat.to_dict("records"):
            hh = int((int(row["window_start_sec"]) - day_start_sec) // 3600)
            if hh in avail_hours:
                by_hour.setdefault(hh, []).append(row)

        print(f"[Step 2] Ingesting {ds} ({len(by_hour)} hours available, {len(day_cat)} catalog markets)...")
        t_proc0 = time.time()
        all_rows: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _reconstruct_hour, ds, hh, mkts, local_map.get(hh)
                ): hh
                for hh, mkts in sorted(by_hour.items())
            }
            for fut in concurrent.futures.as_completed(futs):
                hh = futs[fut]
                try:
                    hrs_rows = fut.result()
                    all_rows.extend(hrs_rows)
                except Exception as exc:
                    raise RuntimeError(f"Hour {ds} {hh:02d} failed: {exc}") from exc

        if not all_rows:
            print(f"[Step 2] Warning: 0 rows reconstructed for {ds}")
            if download_first and not keep_raw:
                shutil.rmtree(out_dir / "_raw" / ds, ignore_errors=True)
            cur += timedelta(days=1)
            continue

        df = pd.DataFrame(all_rows).sort_values(
            ["window_start_sec", "interval_mins", "condition_id", "ts_ms"]
        ).reset_index(drop=True)
        ts_arr = df["ts_ms"].to_numpy(dtype=np.int64)
        df["btc_mid"] = _causal_join(ts_arr, btc_ts, btc_px)
        df["eth_mid"] = _causal_join(ts_arr, eth_ts, eth_px)
        df = df[col_order]
        _df_to_parquet(df, day_path)
        dt_s = time.time() - t0
        print(
            f"[Step 2] Saved {day_path}: {len(df):,} ticks, "
            f"{df['condition_id'].nunique()} markets in {dt_s:.1f}s"
        )
        if download_first:
            print(
                f"[Step 2] {ds} timing: download={dl_wall:.1f}s "
                f"processing={time.time() - t_proc0:.1f}s total={dt_s:.1f}s"
            )
            if not keep_raw:
                shutil.rmtree(out_dir / "_raw" / ds, ignore_errors=True)
                print(f"[Step 2] Cleaned _raw/{ds} (bounded peak disk)")
        cur += timedelta(days=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="7-Day Historical Polymarket L2 -> 1Hz L1 ETL")
    parser.add_argument("--start-date", default="2026-12-04", help="Start UTC date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default="2026-12-10", help="End UTC date (YYYY-MM-DD)")
    parser.add_argument("--out-dir", default="data/research/historical_tape_7d", help="Output directory")
    parser.add_argument("--workers", type=int, default=5, help="Parallel hourly DuckDB workers")
    parser.add_argument("--force", action="store_true", help="Rebuild existing Parquet files")
    parser.add_argument(
        "--download-first", action="store_true",
        help="Download-first mode: parallel curl of hourly files to _raw/, local DuckDB export, per-day cleanup (default off; remote mode preserved for 7d reproducibility)",
    )
    parser.add_argument("--download-workers", type=int, default=12, help="Parallel curl workers in download-first mode")
    parser.add_argument("--keep-raw", action="store_true", help="Keep _raw/{day}/ files after processing (default: delete)")
    parser.add_argument("--force-tape", action="store_true", help="Rebuild tape dt=*.parquet even if present, without forcing catalog/spot/intel rebuild (for repairing partial days)")
    args = parser.parse_args()

    start_d = date.fromisoformat(args.start_date)
    end_d = date.fromisoformat(args.end_date)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    catalog_df = build_catalog(start_d, end_d, out_dir, force=args.force)
    spot_1s_df, _spot_1m_df, _intel_df = build_spot_and_intel(
        start_d, end_d, out_dir, force=args.force
    )
    build_daily_tapes(
        start_d,
        end_d,
        out_dir,
        catalog_df,
        spot_1s_df,
        workers=max(1, args.workers),
        force=args.force,
        download_first=args.download_first,
        download_workers=max(1, args.download_workers),
        keep_raw=args.keep_raw,
        force_tape=args.force_tape,
    )
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*.parquet"))
    print(
        f"[Done] 7-day ETL completed in {time.time() - t_start:.1f}s | "
        f"Total disk size: {total_bytes / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
