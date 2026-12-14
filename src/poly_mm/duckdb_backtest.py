"""Tier-1 DuckDB-direct backtest on raw PendulumFlow hourly L2 files (no ETL tape).

Downloads raw ``*.crypto.bitcoin.parquet`` hour files (parallel curl), extracts
1-second L1 features with DuckDB SQL (ASOF carry-forward of the ``best_bid`` /
``best_ask`` fields already present on every ``price_change``/``best_bid_ask``
event — empirically byte-identical to the reconstructed ETL tape, MAE=0), then
applies MultiHorizon-15m execution semantics in Python (entry gates, EV-capped
FAK slip, rejection backoff, tranche-2 scaling, optional Calibrated Kelly).

This is a screening engine: L1 sizes come from sparse `book` snapshots and the
fair-value CDF is a normal approximation (vs production Student-t12). Finalists
must be confirmed with the production state-machine replay
(``poly-mm history backtest`` / ``--engine state-machine``).
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from poly_mm.intel import compute_calibrated_kelly_shares
from poly_mm.pricing import compute_ev_capped_taker_limit, effective_taker_price

HF_BASE = "https://huggingface.co/datasets/chitoyuuri/polymarket-l2-v3-1-archive/resolve/main/v3.1"
GAMMA_EVENTS = "https://gamma-api.polymarket.com/events"
BINANCE_VISION = "https://data.binance.vision/data"
DERIBIT_DVOL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
SERIES_INTERVAL = {10192: 15, 10114: 60}
_SQRT_525600 = math.sqrt(525_600.0)
TAKER_THETA = 0.05

PRESETS: dict[str, dict[str, Any]] = {
    "v1_c1": dict(
        max_entries=1, early_fav_cutoff_sec=0.0, early_fav_max_price=0.65, scale_min_drop=0.14
    ),
    "v2_c1": dict(
        max_entries=1, early_fav_cutoff_sec=180.0, early_fav_max_price=0.65, scale_min_drop=0.16
    ),
    "v1_d2": dict(
        max_entries=2, early_fav_cutoff_sec=0.0, early_fav_max_price=0.65, scale_min_drop=0.14
    ),
    "v2_d2": dict(
        max_entries=2, early_fav_cutoff_sec=180.0, early_fav_max_price=0.65, scale_min_drop=0.16
    ),
}


@dataclass
class EngineConfig:
    start_date: str
    end_date: str
    etl_dir: Path = Path("data/research/historical_tape_90d")
    presets: tuple[str, ...] = ("v2_c1",)
    latencies_ms: tuple[int, ...] = (500, 1500, 3000)
    stake: float = 10.0
    kelly: bool = False
    bankroll: float = 100.0
    workers: int = 12
    keep_raw: bool = False
    entry_min_price: float = 0.45
    entry_max_price: float = 0.84
    min_taker_ev: float = 0.05
    taker_slip_cap: float = 0.03
    slip_ev_fraction: float = 0.45
    min_post_slip_ev: float = 0.03
    scale_min_price: float = 0.25
    scale_max_price: float = 0.78
    scale_min_impulse_bps: float = 1.5
    scale_min_ev: float = 0.07
    tilt_eth: float = 0.012
    tilt_basis: float = 0.012
    tilt_1h: float = 0.010

    @property
    def cache_dir(self) -> Path:
        return self.etl_dir / "duckdb_cache"

    @property
    def raw_dir(self) -> Path:
        return self.etl_dir / "_raw_duckdb"


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "poly-mm-history/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed public hosts)
        return r.read()


def _curl(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        return True
    proc = subprocess.run(
        ["curl", "-sL", "--retry", "3", "-o", str(dest), url],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 100_000


def _duckdb(sql: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["duckdb", "-c", sql], cwd=str(cwd), capture_output=True, text=True, check=False
    )


# --------------------------------------------------------------------------
# Catalog (Gamma only; winner from outcomePrices — 100% agreement vs Data-API
# on 15m in the 90d audit)
# --------------------------------------------------------------------------


def _token_hex(token_id: str) -> str:
    return "0x" + format(int(token_id), "064x")


def build_catalog(cfg: EngineConfig) -> Path:
    cache = cfg.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    cat_path = cache / "catalog.csv"
    # Reuse ETL catalog if present (same Gamma source, already merged for Dec11)
    etl_cat = cfg.etl_dir / "catalog.parquet"
    if cat_path.exists():
        return cat_path
    start = date.fromisoformat(cfg.start_date)
    end = date.fromisoformat(cfg.end_date)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sid, iv in SERIES_INTERVAL.items():
        chunk = start
        while chunk <= end:
            chunk_end = min(chunk + timedelta(days=6), end)
            offset = 0
            while True:
                url = (
                    f"{GAMMA_EVENTS}?series_id={sid}&closed=true&limit=100"
                    f"&offset={offset}&order=endDate&ascending=false"
                    f"&end_date_min={chunk.isoformat()}T00:00:00Z"
                    f"&end_date_max={chunk_end.isoformat()}T23:59:59Z"
                )
                try:
                    events = json.loads(_http_get(url))
                except Exception:
                    break
                if not events:
                    break
                for ev in events:
                    for m in ev.get("markets") or []:
                        cid = str(m.get("conditionId") or "").lower()
                        if not cid or cid in seen:
                            continue
                        prices = json.loads(m.get("outcomePrices") or '["0","0"]')
                        outcomes = json.loads(m.get("outcomes") or '["Up","Down"]')
                        win_i = 0 if str(prices[0]) not in ("0", "0.0") else 1
                        toks = json.loads(m.get("clobTokenIds") or "[]")
                        if len(toks) != 2:
                            continue
                        up_tok = (
                            str(toks[outcomes.index("Up")]) if "Up" in outcomes else str(toks[0])
                        )
                        dn_tok = (
                            str(toks[outcomes.index("Down")])
                            if "Down" in outcomes
                            else str(toks[1])
                        )
                        ws = int(
                            ev.get("startDate")
                            and datetime.fromisoformat(
                                str(ev["startDate"]).replace("Z", "+00:00")
                            ).timestamp()
                        )
                        rows.append(
                            dict(
                                condition_id=cid,
                                interval_mins=iv,
                                window_start_sec=ws,
                                window_end_sec=ws + iv * 60,
                                up_token_hex=_token_hex(up_tok),
                                dn_token_hex=_token_hex(dn_tok),
                                winner=str(outcomes[win_i]),
                            )
                        )
                        seen.add(cid)
                if len(events) < 100:
                    break
                offset += 100
            chunk = chunk_end + timedelta(days=1)
    rows.sort(key=lambda r: (r["window_start_sec"], r["condition_id"]))
    with cat_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
            if rows
            else [
                "condition_id",
                "interval_mins",
                "window_start_sec",
                "window_end_sec",
                "up_token_hex",
                "dn_token_hex",
                "winner",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    _ = etl_cat  # catalog source documented; Gamma rebuild keeps Tier-1 self-contained
    return cat_path


# --------------------------------------------------------------------------
# Spot / intel downloads (Binance Vision + Deribit), cached as CSVs
# --------------------------------------------------------------------------


def _vision_zip_csv(
    kind_path: str, symbol: str, interval: str, day: str, cache: Path
) -> Path | None:
    prefix = kind_path.replace("/", "_")
    dest = cache / f"{prefix}_{symbol}-{interval}-{day}.csv"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = (
        f"{BINANCE_VISION}/{kind_path}/daily/klines/{symbol}/{interval}/"
        f"{symbol}-{interval}-{day}.zip"
    )
    try:
        data = _http_get(url, timeout=60)
    except Exception:
        return None
    import io

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        member = zf.namelist()[0]
        dest.write_bytes(zf.read(member))
    return dest


def ensure_spot_tables(cfg: EngineConfig) -> dict[str, Path]:
    cache = cfg.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    start = date.fromisoformat(cfg.start_date) - timedelta(days=2)  # warmup
    end = date.fromisoformat(cfg.end_date)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    jobs: list[tuple[str, str, str, str]] = []
    for d in days:
        ds = d.isoformat()
        jobs.append(("spot", "BTCUSDT", "1s", ds))
        jobs.append(("spot", "ETHUSDT", "1s", ds))
        jobs.append(("spot", "BTCUSDT", "1m", ds))
        jobs.append(("spot", "ETHUSDT", "1m", ds))
        jobs.append(("futures/um", "BTCUSDT", "1m", ds))

    def fetch(job: tuple[str, str, str, str]) -> Path | None:
        kind, sym, iv, ds = job
        return _vision_zip_csv(kind, sym, iv, ds, cache)

    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        list(ex.map(fetch, jobs))

    def gather(pattern: str) -> list[Path]:
        return sorted(cache.glob(pattern))

    return {
        "spot1s_btc": gather("spot_BTCUSDT-1s-*.csv"),
        "spot1s_eth": gather("spot_ETHUSDT-1s-*.csv"),
        "spot1m_btc": gather("spot_BTCUSDT-1m-*.csv"),
        "spot1m_eth": gather("spot_ETHUSDT-1m-*.csv"),
        "perp1m_btc": gather("futures_um_BTCUSDT-1m-*.csv"),
    }


def _read_csvs(files: list[Path]) -> str:
    return "[" + ",".join(f"'{f.resolve()}'" for f in files) + "]"


def build_feature_tables(cfg: EngineConfig, spotdir: dict[str, Path]) -> Path:
    """Precompute rv60/basis/hour-open/dvol tables as CSVs via DuckDB SQL."""
    cache = cfg.cache_dir
    out = cache / "features.csv"
    if out.exists():
        return out
    btc1m = _read_csvs(spotdir["spot1m_btc"])
    # spot_1m csvs from Binance Vision may or may not have a header row; duckdb auto-detects.
    sql = f"""
    WITH bars AS (
      SELECT CAST(open_time AS BIGINT) AS open_ms,
             CAST(close AS DOUBLE) AS close
      FROM read_csv({btc1m}, header=true, columns={{
        'open_time':'BIGINT','open':'DOUBLE','high':'DOUBLE','low':'DOUBLE',
        'close':'DOUBLE','volume':'DOUBLE','close_time':'BIGINT',
        'quote_volume':'DOUBLE','count':'BIGINT','taker_buy_base':'DOUBLE',
        'taker_buy_quote':'DOUBLE','ignore':'VARCHAR'}})
    ), lr AS (
      SELECT open_ms, close,
             ln(close / lag(close) OVER (ORDER BY open_ms)) AS lr
      FROM bars
    ), rv AS (
      SELECT open_ms,
             CASE WHEN count(lr) OVER w >= 6
                  THEN sqrt(avg(lr*lr) OVER w) * 10000.0
             END AS rv60_bps
      FROM lr
      WINDOW w AS (ORDER BY open_ms ROWS BETWEEN 59 PRECEDING AND CURRENT ROW)
    )
    SELECT * FROM rv
    """
    proc = _duckdb(f"COPY ({sql}) TO '{out.resolve()}' (HEADER, DELIMITER ',');", cache)
    if proc.returncode != 0:
        # Headerless older Vision CSVs would fail here; fail loudly with snippet.
        raise RuntimeError(f"rv60 feature build failed: {proc.stderr[:500]}")
    return out


def fetch_dvol(cfg: EngineConfig) -> Path | None:
    cache = cfg.cache_dir
    out = cache / "dvol.csv"
    if out.exists():
        return out
    start_ms = int(datetime.fromisoformat(cfg.start_date).replace(tzinfo=UTC).timestamp() * 1000)
    end_ms = int(
        (datetime.fromisoformat(cfg.end_date) + timedelta(days=1)).replace(tzinfo=UTC).timestamp()
        * 1000
    )
    rows: list[tuple[int, float]] = []
    cur = start_ms
    try:
        while cur < end_ms:
            nxt = min(cur + 30 * 86_400_000, end_ms)
            url = (
                f"{DERIBIT_DVOL}?currency=BTC&resolution=3600"
                f"&start_timestamp={cur}&end_timestamp={nxt}"
            )
            payload = json.loads(_http_get(url, timeout=30))
            for r in payload.get("result") or []:
                ts_ms, _o, _h, _l, close_v = int(r[0]), r[1], r[2], r[3], float(r[4])
                rows.append((ts_ms, (close_v / 100.0) / _SQRT_525600 * 1e4))
            cur = nxt
    except Exception:
        return None
    if not rows:
        return None
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts_ms", "dvol_1m_bps"])
        w.writerows(sorted(rows))
    return out


# --------------------------------------------------------------------------
# Raw hour download + per-day SQL extraction
# --------------------------------------------------------------------------


def download_day_raw(cfg: EngineConfig, day: str) -> list[Path]:
    dest_dir = cfg.raw_dir / day
    dest_dir.mkdir(parents=True, exist_ok=True)
    urls: list[tuple[int, Path, str]] = []
    for hh in range(24):
        hh_s = f"{hh:02d}"
        primary = f"{HF_BASE}/{day}/{hh_s}/{day}T{hh_s}.crypto.bitcoin.parquet"
        fallback = f"{HF_BASE}/{day}/{hh_s}/{day}T{hh_s}.crypto.parquet"
        dest = dest_dir / f"{day}T{hh_s}.parquet"
        urls.append((hh, dest, primary))
        urls.append((hh, dest, fallback))

    def fetch(item: tuple[int, Path, str]) -> tuple[int, Path, bool]:
        hh, dest, url = item
        if dest.exists() and dest.stat().st_size > 100_000:
            return hh, dest, True
        return hh, dest, _curl(url, dest)

    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        results = list(ex.map(fetch, urls))
    got = sorted({d for _h, d, ok in results if ok})
    return got


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun erf approximation -> Phi(z) (Tier-1; production uses t12)."""
    x = z / math.sqrt(2.0)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (
        0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf_x = np.sign(x) * (1.0 - poly * np.exp(-ax * ax))
    return np.clip(0.5 * (1.0 + erf_x), 0.001, 0.999)


@dataclass
class MarketResult:
    condition_id: str
    interval_mins: int
    ws_sec: int
    winner: str
    fills: list[dict[str, Any]] = field(default_factory=list)


def extract_day_features(
    cfg: EngineConfig,
    day: str,
    raw_files: list[Path],
    catalog_csv: Path,
    rv_csv: Path,
    dvol_csv: Path | None,
    spot1s_btc: list[Path],
    spot1s_eth: list[Path],
    spot1m_btc: list[Path],
    perp1m_btc: list[Path],
) -> Path:
    """One DuckDB query/day -> per-market 1Hz feature CSV (grid + ASOF joins)."""
    cache = cfg.cache_dir
    out_csv = cache / f"features_{day}.csv"
    if out_csv.exists():
        return out_csv
    files_sql = _read_csvs(raw_files)
    d0 = date.fromisoformat(day)
    ws_lo = int(datetime(d0.year, d0.month, d0.day, tzinfo=UTC).timestamp())
    ws_hi = ws_lo + 86_400
    dvol_sql = (
        f"SELECT ts_ms, dvol_1m_bps FROM read_csv('{dvol_csv.resolve()}', header=true)"
        if dvol_csv
        else "SELECT NULL AS ts_ms, NULL AS dvol_1m_bps WHERE false"
    )
    perp_sql = ""
    if perp1m_btc:
        perp_sql = f"""
        , perp AS (
          SELECT CAST(open_time AS BIGINT) AS open_ms, CAST(close AS DOUBLE) AS perp_close
          FROM read_csv({_read_csvs(perp1m_btc)}, header=true, columns={{
            'open_time':'BIGINT','open':'DOUBLE','high':'DOUBLE','low':'DOUBLE','close':'DOUBLE','volume':'DOUBLE','close_time':'BIGINT','quote_volume':'DOUBLE','count':'BIGINT','taker_buy_base':'DOUBLE','taker_buy_quote':'DOUBLE','ignore':'VARCHAR'}})
        )"""
        perp_join = "ASOF LEFT JOIN perp pp ON g.ts_ms >= pp.open_ms"
    else:
        perp_sql = (
            ", perp AS (SELECT NULL::BIGINT AS open_ms, NULL::DOUBLE AS perp_close WHERE false)"
        )
        perp_join = "ASOF LEFT JOIN perp pp ON g.ts_ms >= pp.open_ms"
    spot1m_sql = f"""
    , s1m AS (
      SELECT CAST(open_time AS BIGINT) AS open_ms, CAST(open AS DOUBLE) AS bar_open,
             CAST(close AS DOUBLE) AS bar_close
      FROM read_csv({_read_csvs(spot1m_btc)}, header=true, columns={{
        'open_time':'BIGINT','open':'DOUBLE','high':'DOUBLE','low':'DOUBLE','close':'DOUBLE','volume':'DOUBLE','close_time':'BIGINT','quote_volume':'DOUBLE','count':'BIGINT','taker_buy_base':'DOUBLE','taker_buy_quote':'DOUBLE','ignore':'VARCHAR'}})
    )"""
    sql = f"""
    WITH cat AS (
      SELECT * FROM read_csv('{catalog_csv.resolve()}', header=true)
      WHERE window_start_sec >= {ws_lo} AND window_start_sec < {ws_hi}
    ), ev AS (
      SELECT lower(hex(market)) AS mkt_hex,
             lower('0x' || hex(asset_id)) AS aid,
             epoch_ms(timestamp) AS ts_ms,
             CAST(best_bid AS DOUBLE) AS bb,
             CAST(best_ask AS DOUBLE) AS ba,
             CASE WHEN event_type='book' AND len(asks) > 0
                  THEN CAST(asks[1].size AS DOUBLE) END AS ask_sz,
             CASE WHEN event_type='book' AND len(bids) > 0
                  THEN CAST(bids[1].size AS DOUBLE) END AS bid_sz
      FROM read_parquet({files_sql})
      WHERE event_type IN ('price_change','best_bid_ask','book')
    ), grid AS (
      SELECT condition_id, interval_mins, window_start_sec, window_end_sec,
             up_token_hex, dn_token_hex, winner,
             unnest(range(window_start_sec*1000, window_end_sec*1000+1, 1000)) AS ts_ms
      FROM cat
    ), sb AS (
      SELECT CAST(open_time AS BIGINT) AS ts_ms,
             (CAST(high AS DOUBLE)+CAST(low AS DOUBLE))/2 AS btc_mid
      FROM read_csv({_read_csvs(spot1s_btc)}, header=true, columns={{
        'open_time':'BIGINT','open':'DOUBLE','high':'DOUBLE','low':'DOUBLE','close':'DOUBLE','volume':'DOUBLE','close_time':'BIGINT','quote_volume':'DOUBLE','count':'BIGINT','taker_buy_base':'DOUBLE','taker_buy_quote':'DOUBLE','ignore':'VARCHAR'}})
    ), se AS (
      SELECT CAST(open_time AS BIGINT) AS ts_ms,
             (CAST(high AS DOUBLE)+CAST(low AS DOUBLE))/2 AS eth_mid
      FROM read_csv({_read_csvs(spot1s_eth)}, header=true, columns={{
        'open_time':'BIGINT','open':'DOUBLE','high':'DOUBLE','low':'DOUBLE','close':'DOUBLE','volume':'DOUBLE','close_time':'BIGINT','quote_volume':'DOUBLE','count':'BIGINT','taker_buy_base':'DOUBLE','taker_buy_quote':'DOUBLE','ignore':'VARCHAR'}})
    ), rv AS (
      SELECT open_ms AS ts_ms, rv60_bps FROM read_csv('{rv_csv.resolve()}', header=true)
    ), dv AS ({dvol_sql})
    {spot1m_sql}
    {perp_sql}
    SELECT g.condition_id, g.interval_mins, g.window_start_sec, g.winner,
           g.ts_ms, (g.ts_ms - g.window_start_sec*1000)/1000.0 AS t_rel,
           eu.bb AS up_bid, eu.ba AS up_ask,
           COALESCE(ed.bb, 1 - eu.ba) AS dn_bid,
           COALESCE(ed.ba, 1 - eu.bb) AS dn_ask,
           eu.ask_sz AS up_ask_sz, COALESCE(ed.ask_sz, eu.bid_sz) AS dn_ask_sz,
           sb.btc_mid, se.eth_mid, rvv.rv60_bps, dv.dvol_1m_bps,
           CASE WHEN pp.perp_close IS NOT NULL AND s1.bar_close > 0
                THEN (pp.perp_close / s1.bar_close - 1.0) * 10000.0 END AS perp_spot_basis_bps,
           ho.bar_open AS hour_open
    FROM grid g
    ASOF LEFT JOIN ev eu ON eu.aid = g.up_token_hex AND g.ts_ms >= eu.ts_ms
    ASOF LEFT JOIN ev ed ON ed.aid = g.dn_token_hex AND g.ts_ms >= ed.ts_ms
    ASOF LEFT JOIN sb ON g.ts_ms >= sb.ts_ms
    ASOF LEFT JOIN se ON g.ts_ms >= se.ts_ms
    ASOF LEFT JOIN rv rvv ON g.ts_ms >= rvv.ts_ms
    ASOF LEFT JOIN dv ON g.ts_ms >= dv.ts_ms
    ASOF LEFT JOIN s1m s1 ON g.ts_ms >= s1.open_ms
    LEFT JOIN s1m ho ON ho.open_ms = (g.ts_ms // 3600000) * 3600000
    {perp_join}
    ORDER BY g.condition_id, g.ts_ms;
    """
    proc = _duckdb(f"COPY ({sql}) TO '{out_csv.resolve()}' (HEADER, DELIMITER ',');", cache)
    if proc.returncode != 0:
        raise RuntimeError(f"feature extraction failed for {day}: {proc.stderr[:800]}")
    return out_csv


def simulate_market(
    rows: list[dict[str, Any]],
    preset: dict[str, Any],
    cfg: EngineConfig,
    latency_ms: int,
    bankroll_state: dict[str, float] | None,
) -> list[dict[str, Any]]:
    """Python execution semantics over extracted 1Hz feature rows (one market)."""
    if not rows:
        return []
    n = len(rows)
    ts = np.array([r["ts_ms"] for r in rows], dtype=np.int64)
    t_rel = np.array([r["t_rel"] for r in rows], dtype=np.float64)
    up_bid = np.array([r["up_bid"] or np.nan for r in rows], dtype=np.float64)
    up_ask = np.array([r["up_ask"] or np.nan for r in rows], dtype=np.float64)
    dn_bid = np.array([r["dn_bid"] or np.nan for r in rows], dtype=np.float64)
    dn_ask = np.array([r["dn_ask"] or np.nan for r in rows], dtype=np.float64)
    up_sz = np.array([r["up_ask_sz"] or 0.0 for r in rows], dtype=np.float64)
    dn_sz = np.array([r["dn_ask_sz"] or 0.0 for r in rows], dtype=np.float64)
    spot = np.array([r["btc_mid"] or np.nan for r in rows], dtype=np.float64)
    eth = np.array([r["eth_mid"] or np.nan for r in rows], dtype=np.float64)
    rv60 = np.array([r["rv60_bps"] or np.nan for r in rows], dtype=np.float64)
    dvol = np.array([r["dvol_1m_bps"] or np.nan for r in rows], dtype=np.float64)
    basis = np.array([r["perp_spot_basis_bps"] or 0.0 for r in rows], dtype=np.float64)
    hour_open = np.array([r["hour_open"] or np.nan for r in rows], dtype=np.float64)
    winner = str(rows[0]["winner"])
    duration = float(t_rel[-1] + 1.0) if n else 900.0

    spot_open = spot[0] if n and np.isfinite(spot[0]) and spot[0] > 0 else np.nan
    if not np.isfinite(spot_open):
        return []
    tau_min = np.maximum(1e-4, (duration - t_rel) / 60.0)
    sigma = np.where(
        np.isfinite(rv60) & np.isfinite(dvol),
        0.65 * rv60 + 0.35 * dvol,
        np.where(np.isfinite(rv60), rv60, np.where(np.isfinite(dvol), dvol, 8.0)),
    )
    sigma = np.clip(sigma, 4.0, 45.0)
    sig_tau = (sigma / 1e4) * np.sqrt(tau_min)
    z = (np.log(np.where(spot > 0, spot, spot_open) / spot_open) - 0.5 * sig_tau**2) / np.maximum(
        sig_tau, 1e-9
    )
    pf_up = _norm_cdf(z)

    def ret30(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        out[30:] = np.where(
            (arr[30:] > 0) & (arr[:-30] > 0), (arr[30:] / arr[:-30] - 1.0) * 1e4, 0.0
        )
        return out

    lead = ret30(eth) - ret30(spot)
    r1h = np.where(
        np.isfinite(hour_open) & (hour_open > 0) & (spot > 0), np.log(spot / hour_open) * 1e4, 0.0
    )
    fills: list[dict[str, Any]] = []
    entries = 0
    first_side: str | None = None
    first_ask: float | None = None
    skip_until_idx = -1
    backoff_ticks = 1
    lag_ticks = max(1, math.ceil(latency_ms / 1000.0))
    # frozen-book tracking on rounded L1 tuple
    last_tuple: tuple[float, ...] | None = None
    last_change_idx = 0
    change_count = 0

    def impulse10(i: int, sgn: float) -> float:
        j = max(0, i - 10)
        if spot[i] > 0 and spot[j] > 0:
            return sgn * math.log(spot[i] / spot[j]) * 1e4
        return 0.0

    for i in range(n):
        tup = (
            round(float(up_bid[i]), 4) if np.isfinite(up_bid[i]) else -1,
            round(float(up_ask[i]), 4) if np.isfinite(up_ask[i]) else -1,
            round(float(dn_bid[i]), 4) if np.isfinite(dn_bid[i]) else -1,
            round(float(dn_ask[i]), 4) if np.isfinite(dn_ask[i]) else -1,
        )
        if tup != last_tuple:
            last_tuple = tup
            last_change_idx = i
            change_count += 1
        if i < skip_until_idx or entries >= int(preset["max_entries"]):
            continue
        if not (20.0 <= t_rel[i] <= duration - 120.0):
            continue
        if change_count < 2 or (i - last_change_idx) > 20:
            continue
        ua, da, ub, db = up_ask[i], dn_ask[i], up_bid[i], dn_bid[i]
        if not all(np.isfinite([ua, da, ub, db])):
            continue
        if (ua - ub) > 0.045 or (da - db) > 0.045 or not (0.94 <= ua + da <= 1.08):
            continue

        cands: list[tuple[str, float, float, float]] = []  # side, edge, p_model, ask
        if entries == 0:
            for side, ask, pf in (("Up", ua, pf_up[i]), ("Down", da, 1.0 - pf_up[i])):
                if not (cfg.entry_min_price <= ask <= cfg.entry_max_price):
                    continue
                if (
                    preset["early_fav_cutoff_sec"] > 0
                    and t_rel[i] < preset["early_fav_cutoff_sec"]
                    and ask > preset["early_fav_max_price"]
                ):
                    continue
                sgn = 1.0 if side == "Up" else -1.0
                adj = (
                    cfg.tilt_eth * float(np.clip(sgn * lead[i] / 15.0, -1, 1))
                    + cfg.tilt_basis * float(np.clip(sgn * basis[i] / 6.0, -1, 1))
                    + cfg.tilt_1h * float(np.clip(sgn * r1h[i] / 30.0, -1, 1))
                )
                p_model = float(np.clip(pf + adj, 0.01, 0.99))
                edge = p_model - effective_taker_price(float(ask), TAKER_THETA)
                if edge >= cfg.min_taker_ev:
                    cands.append((side, edge, p_model, float(ask)))
        else:
            side = str(first_side)
            ask = float(ua if side == "Up" else da)
            pf = float(pf_up[i] if side == "Up" else 1.0 - pf_up[i])
            if (
                cfg.scale_min_price
                <= ask
                <= min(cfg.scale_max_price, float(first_ask) - float(preset["scale_min_drop"]))
                and impulse10(i, 1.0 if side == "Up" else -1.0) >= cfg.scale_min_impulse_bps
            ):
                edge = pf - effective_taker_price(ask, TAKER_THETA)
                if edge >= cfg.scale_min_ev:
                    cands.append((side, edge, pf, ask))
        if not cands:
            continue
        side, edge, p_model, sig_ask = max(cands, key=lambda c: c[1])
        j = i + lag_ticks
        if j >= n:
            break
        fill_ask = float(up_ask[j] if side == "Up" else dn_ask[j])
        slip = min(cfg.taker_slip_cap, cfg.slip_ev_fraction * max(0.0, edge))
        lim = compute_ev_capped_taker_limit(
            best_ask=sig_ask,
            fair_prob=p_model,
            min_ev=cfg.min_post_slip_ev,
            slip_cap=slip,
            max_price=0.94,
            taker_fee_theta=TAKER_THETA,
        )
        if lim <= 0 or not (0.14 <= fill_ask <= 0.94) or fill_ask > lim + 1e-9:
            skip_until_idx = j + backoff_ticks
            backoff_ticks = min(backoff_ticks * 2, 4)
            continue
        c_eff = effective_taker_price(fill_ask, TAKER_THETA)
        if cfg.kelly and bankroll_state is not None:
            sz_cap = float(up_sz[j] if side == "Up" else dn_sz[j]) or None
            shares = compute_calibrated_kelly_shares(
                equity_usdc=bankroll_state["eq"],
                free_usdc=bankroll_state["free"],
                peak_equity_usdc=bankroll_state["peak"],
                ask=fill_ask,
                ask_size=sz_cap if (sz_cap and sz_cap > 0) else None,
                p_model=p_model,
                taker_fee_theta=TAKER_THETA,
                kelly_fraction=0.30,
                edge_shrink=0.65,
                edge_cap=0.09,
                max_single_risk_pct=0.12,
                free_reserve_pct=0.05,
                min_order_shares=5.0,
                max_order_shares=40.0,
                cppi_enabled=True,
            )
            if shares < 5.0 - 1e-9:
                skip_until_idx = j + 1
                continue
        else:
            shares = cfg.stake / c_eff
            sz_cap = float(up_sz[j] if side == "Up" else dn_sz[j])
            if sz_cap > 0:
                shares = min(shares, sz_cap)
            if bankroll_state is not None:
                shares = min(shares, math.floor(bankroll_state["free"] / max(c_eff, 1e-9)))
            if shares * c_eff < 1.0:
                skip_until_idx = j + 1
                continue
        fee = shares * TAKER_THETA * fill_ask * (1.0 - fill_ask)
        cost = shares * fill_ask + fee
        won = side == winner
        pnl = (shares if won else 0.0) - cost
        fills.append(
            dict(
                side=side,
                won=won,
                ask=fill_ask,
                shares=shares,
                cost=cost,
                pnl=pnl,
                ts_ms=int(ts[j]),
                tranche=entries + 1,
            )
        )
        entries += 1
        if entries == 1:
            first_side, first_ask = side, fill_ask
        backoff_ticks = 1
        if bankroll_state is not None:
            bankroll_state["free"] -= cost
            bankroll_state["pending"] = bankroll_state.get("pending", 0.0) + (
                shares if won else 0.0
            )
    return fills


def summarize(
    window_pnls: list[tuple[str, float, float]], n_windows: int, wall_days: float
) -> dict[str, Any]:
    if not window_pnls:
        return dict(
            trd=0,
            trd_pct=0.0,
            wr=0.0,
            pnl=0.0,
            cost=0.0,
            roi=0.0,
            max_dd=0.0,
            sharpe=0.0,
            usd_day=0.0,
        )
    wp = np.array([p for _c, p, _cost in window_pnls], dtype=np.float64)
    cost = float(sum(c for _cid, _p, c in window_pnls))
    pnl = float(wp.sum())
    cum = np.cumsum(wp)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peak - cum))) if len(cum) else 0.0
    sharpe = 0.0
    if len(wp) > 2 and float(np.std(wp)) > 1e-9:
        sharpe = float(
            np.mean(wp) / np.std(wp) * math.sqrt((len(wp) / max(wall_days, 1e-6)) * 365.0)
        )
    return dict(
        trd=len(wp),
        trd_pct=len(wp) / max(n_windows, 1),
        wr=float(np.mean(wp > 0)),
        pnl=pnl,
        cost=cost,
        roi=pnl / max(cost, 1e-9),
        max_dd=max_dd,
        sharpe=sharpe,
        usd_day=pnl / max(wall_days, 1e-6),
    )


def run_duckdb_backtest(cfg: EngineConfig) -> dict[str, Any]:
    """Download raw days, extract features, simulate presets x latencies. Returns summary dict."""
    catalog_csv = build_catalog(cfg)
    with catalog_csv.open() as f:
        catalog = list(csv.DictReader(f))
    start = date.fromisoformat(cfg.start_date)
    end = date.fromisoformat(cfg.end_date)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    wall_days = max(1.0, (end - start).days + 1)
    n_windows = sum(
        1
        for r in catalog
        if start.isoformat()
        <= date.fromtimestamp(int(r["window_start_sec"]), tz=UTC).isoformat()[:10]
        <= end.isoformat()
    )

    spot = ensure_spot_tables(cfg)
    rv_csv = build_feature_tables(cfg, spot)
    dvol_csv = fetch_dvol(cfg)

    results: dict[str, Any] = {}
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    for preset_name in cfg.presets:
        preset = PRESETS[preset_name]
        for lat in cfg.latencies_ms:
            results[f"{preset_name}|L{lat}"] = []
            trades_by_key[f"{preset_name}|L{lat}"] = []
    win_pnl: dict[str, dict[str, dict[str, float]]] = {k: {} for k in results}

    bankroll: dict[str, float] | None = None
    if cfg.kelly:
        bankroll = dict(eq=cfg.bankroll, free=cfg.bankroll, peak=cfg.bankroll, pending=0.0)

    for d in days:
        ds = d.isoformat()
        raw_files = download_day_raw(cfg, ds)
        if not raw_files:
            continue
        feat_csv = extract_day_features(
            cfg,
            ds,
            raw_files,
            catalog_csv,
            rv_csv,
            dvol_csv,
            spot["spot1s_btc"],
            spot["spot1s_eth"],
            spot["spot1m_btc"],
            spot["perp1m_btc"],
        )
        day_rows: dict[str, list[dict[str, Any]]] = {}
        with feat_csv.open() as f:
            for row in csv.DictReader(f):
                row["ts_ms"] = int(float(row["ts_ms"]))
                row["t_rel"] = float(row["t_rel"])
                for col in (
                    "up_bid",
                    "up_ask",
                    "dn_bid",
                    "dn_ask",
                    "up_ask_sz",
                    "dn_ask_sz",
                    "btc_mid",
                    "eth_mid",
                    "rv60_bps",
                    "dvol_1m_bps",
                    "perp_spot_basis_bps",
                    "hour_open",
                ):
                    v = row.get(col)
                    row[col] = float(v) if v not in (None, "", "NULL") else None
                day_rows.setdefault(row["condition_id"], []).append(row)
        for cid in sorted(day_rows, key=lambda c: int(day_rows[c][0]["window_start_sec"])):
            rows = day_rows[cid]
            for preset_name in cfg.presets:
                preset = PRESETS[preset_name]
                for lat in cfg.latencies_ms:
                    key = f"{preset_name}|L{lat}"
                    # Kelly bankroll is shared-sequential; screening kelly
                    # mode is intended for a single preset+latency combo.
                    fills = simulate_market(rows, preset, cfg, lat, bankroll)
                    if fills:
                        pnl = sum(x["pnl"] for x in fills)
                        cost = sum(x["cost"] for x in fills)
                        win_pnl[key][cid] = (
                            int(rows[0]["window_start_sec"]),
                            float(pnl),
                            float(cost),
                        )
                        for x in fills:
                            x2 = dict(x)
                            x2.update(
                                condition_id=cid,
                                preset=preset_name,
                                latency_ms=lat,
                                window_start_sec=int(rows[0]["window_start_sec"]),
                                interval_mins=int(rows[0]["interval_mins"]),
                            )
                            trades_by_key[key].append(x2)
            if bankroll is not None:
                bankroll["free"] += float(bankroll.pop("pending", 0.0))
                bankroll["eq"] = bankroll["free"]
                bankroll["peak"] = max(bankroll["peak"], bankroll["eq"])
        if not cfg.keep_raw:
            import shutil as _sh

            _sh.rmtree(cfg.raw_dir / ds, ignore_errors=True)

    summary: dict[str, Any] = {}
    for key, wpmap in win_pnl.items():
        ordered = sorted(wpmap.items(), key=lambda kv: kv[1][0])
        lst = [(cid, p, c) for cid, (_ws, p, c) in ordered]
        s = summarize(lst, n_windows, wall_days)
        s["fills"] = len(trades_by_key[key])
        summary[key] = s
    return dict(summary=summary, trades=trades_by_key, n_windows=n_windows, wall_days=wall_days)


__all__ = ["EngineConfig", "PRESETS", "run_duckdb_backtest", "build_catalog"]
