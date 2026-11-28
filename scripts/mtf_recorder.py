#!/usr/bin/env python3
"""Read-only multi-timeframe (5m / 15m / 1h) Polymarket CLOB + Binance recorder.

Strictly read-only (zero wallet/auth/order placement). Captures synchronized
snapshots of ETH & BTC 5m/15m/1h current + next Polymarket orderbooks and
Binance spot/perp prices at regular cadence plus dense pre-open marks
(T-30s, T-15s, T-5s, T-2s before every 5-minute boundary), and automatically
backfills resolved outcomes (`up_won`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import signal
import sqlite3
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOG = logging.getLogger("mtf_recorder")

SYMBOLS = ("ETH", "BTC")
HORIZONS = (("5m", 300), ("15m", 900), ("1h", 3600))
# Seconds offset inside each 300s (5m) cycle:
# regular 60s cadence + dense pre-open marks at T-30s, T-15s, T-5s, T-2s
SCHEDULE_OFFSETS_300S = (2, 60, 120, 180, 240, 270, 285, 295, 298)
USER_AGENT = "predict-mtf-recorder/1.0"


def _http_json(url: str, timeout: float = 4.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS mtf_windows (
            slug TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            horizon TEXT NOT NULL,
            start_epoch INTEGER NOT NULL,
            end_epoch INTEGER NOT NULL,
            yes_token_id TEXT,
            no_token_id TEXT,
            taker_fee_bps INTEGER,
            up_won INTEGER,
            resolved_at TEXT,
            first_seen_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_mtf_win_unresolved
            ON mtf_windows(up_won, end_epoch);

        CREATE TABLE IF NOT EXISTS mtf_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            captured_ts REAL NOT NULL,
            captured_at TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon TEXT NOT NULL,
            slot_type TEXT NOT NULL,
            slug TEXT NOT NULL,
            start_epoch INTEGER NOT NULL,
            end_epoch INTEGER NOT NULL,
            secs_to_start REAL NOT NULL,
            secs_to_end REAL NOT NULL,
            yes_bid REAL,
            yes_ask REAL,
            no_bid REAL,
            no_ask REAL,
            mid_yes REAL,
            spread_yes REAL,
            yes_bid_sz1 REAL,
            yes_ask_sz1 REAL,
            yes_bid_sz3 REAL,
            yes_ask_sz3 REAL,
            ofi_top3 REAL,
            liquidity REAL,
            spot_price REAL,
            perp_price REAL,
            perp_basis_bps REAL
        );
        CREATE INDEX IF NOT EXISTS idx_mtf_snap_lookup
            ON mtf_snapshots(symbol, horizon, start_epoch, captured_ts);
        CREATE INDEX IF NOT EXISTS idx_mtf_snap_slug
            ON mtf_snapshots(slug, secs_to_start);
        """
    )
    con.commit()
    return con


def _parse_book(book: dict[str, Any]) -> dict[str, float | None]:
    bids_raw = book.get("bids") or []
    asks_raw = book.get("asks") or []
    bids = sorted(
        ((float(x["price"]), float(x["size"])) for x in bids_raw if "price" in x and "size" in x),
        key=lambda t: t[0],
        reverse=True,
    )
    asks = sorted(
        ((float(x["price"]), float(x["size"])) for x in asks_raw if "price" in x and "size" in x),
        key=lambda t: t[0],
    )
    best_bid = bids[0][0] if bids else None
    best_ask = asks[0][0] if asks else None
    bid_sz1 = bids[0][1] if bids else 0.0
    ask_sz1 = asks[0][1] if asks else 0.0
    bid_sz3 = sum(s for _, s in bids[:3])
    ask_sz3 = sum(s for _, s in asks[:3])
    denom = bid_sz3 + ask_sz3
    ofi3 = ((bid_sz3 - ask_sz3) / denom) if denom > 0 else 0.0
    return {
        "bid": best_bid,
        "ask": best_ask,
        "bid_sz1": bid_sz1,
        "ask_sz1": ask_sz1,
        "bid_sz3": bid_sz3,
        "ask_sz3": ask_sz3,
        "ofi3": ofi3,
    }


def _fetch_binance_prices() -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {
        s: {"spot": None, "perp": None, "basis_bps": None} for s in SYMBOLS
    }
    try:
        sp = _http_json(
            'https://api.binance.com/api/v3/ticker/price?symbols=["ETHUSDT","BTCUSDT"]',
            timeout=3.0,
        )
        for row in sp:
            sym = row.get("symbol", "")[:3]
            if sym in out:
                out[sym]["spot"] = float(row["price"])
    except Exception as exc:
        LOG.debug("Binance spot fetch failed: %s", exc)

    try:
        fp = _http_json("https://fapi.binance.com/fapi/v1/premiumIndex", timeout=3.0)
        for row in fp:
            sym = row.get("symbol", "")
            if sym in ("ETHUSDT", "BTCUSDT"):
                key = sym[:3]
                out[key]["perp"] = float(row["markPrice"])
    except Exception as exc:
        LOG.debug("Binance perp fetch failed: %s", exc)

    for d in out.values():
        if d["spot"] and d["perp"] and d["spot"] > 0:
            d["basis_bps"] = (d["perp"] / d["spot"] - 1.0) * 10000.0
    return out


def _fetch_market_meta(
    slug: str,
    sym: str,
    horizon: str,
    start_ep: int,
    end_ep: int,
) -> dict[str, Any] | None:
    try:
        url = f"https://gamma-api.polymarket.com/events?slug={slug}"
        data = _http_json(url, timeout=4.0)
        if not data:
            return None
        ev = data[0]
        mkts = ev.get("markets") or []
        if not mkts:
            return None
        m = mkts[0]
        tokens = json.loads(m.get("clobTokenIds") or "[]")
        if len(tokens) < 2:
            return None
        fee_raw = m.get("takerBaseFee")
        liq_raw = ev.get("liquidity")
        return {
            "slug": slug,
            "symbol": sym,
            "horizon": horizon,
            "start_epoch": start_ep,
            "end_epoch": end_ep,
            "yes_token_id": str(tokens[0]),
            "no_token_id": str(tokens[1]),
            "taker_fee_bps": int(fee_raw) if fee_raw is not None else None,
            "liquidity": float(liq_raw) if liq_raw is not None else None,
        }
    except Exception as exc:
        LOG.debug("Meta fetch failed for %s: %s", slug, exc)
        return None


def _fetch_book_pair(
    meta: dict[str, Any],
) -> tuple[dict[str, float | None], dict[str, float | None]] | None:
    try:
        yes_url = f"https://clob.polymarket.com/book?token_id={meta['yes_token_id']}"
        no_url = f"https://clob.polymarket.com/book?token_id={meta['no_token_id']}"
        return _parse_book(_http_json(yes_url, timeout=3.5)), _parse_book(
            _http_json(no_url, timeout=3.5)
        )
    except Exception as exc:
        LOG.debug("Book fetch failed for %s: %s", meta["slug"], exc)
        return None


class MtfRecorder:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.con = _init_db(db_path)
        self.meta_cache: dict[str, dict[str, Any]] = {}
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=12)
        self.stop_requested = False

    def _register_meta(self, meta: dict[str, Any], now_iso: str) -> None:
        self.meta_cache[meta["slug"]] = meta
        self.con.execute(
            """
            INSERT OR IGNORE INTO mtf_windows (
                slug, symbol, horizon, start_epoch, end_epoch,
                yes_token_id, no_token_id, taker_fee_bps, first_seen_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["slug"],
                meta["symbol"],
                meta["horizon"],
                meta["start_epoch"],
                meta["end_epoch"],
                meta["yes_token_id"],
                meta["no_token_id"],
                meta["taker_fee_bps"],
                now_iso,
            ),
        )

    def capture_once(self) -> int:
        now_ts = time.time()
        now_int = int(now_ts)
        now_iso = datetime.fromtimestamp(now_ts, tz=UTC).isoformat()

        targets: list[tuple[str, str, str, int, int, str]] = []
        for sym in SYMBOLS:
            sym_l = sym.lower()
            for h_lbl, h_sec in HORIZONS:
                base = (now_int // h_sec) * h_sec
                for slot_type, ep in (("curr", base), ("next", base + h_sec)):
                    slug = f"{sym_l}-updown-{h_lbl}-{ep}"
                    targets.append((sym, h_lbl, slot_type, ep, ep + h_sec, slug))

        fut_px = self.pool.submit(_fetch_binance_prices)

        missing = [t for t in targets if t[5] not in self.meta_cache]
        if missing:
            meta_futs = [
                self.pool.submit(_fetch_market_meta, t[5], t[0], t[1], t[3], t[4]) for t in missing
            ]
            for f in concurrent.futures.as_completed(meta_futs):
                meta = f.result()
                if meta is not None:
                    self._register_meta(meta, now_iso)

        metas = [(t, self.meta_cache[t[5]]) for t in targets if t[5] in self.meta_cache]
        book_futs = {self.pool.submit(_fetch_book_pair, m): (t, m) for t, m in metas}
        prices = fut_px.result()

        rows = []
        for f in concurrent.futures.as_completed(book_futs):
            t, m = book_futs[f]
            res = f.result()
            if res is None:
                continue
            yb, nb = res
            sym, h_lbl, slot_type, start_ep, end_ep, slug = t
            y_bid, y_ask = yb["bid"], yb["ask"]
            n_bid, n_ask = nb["bid"], nb["ask"]
            mid_yes = None
            spread_yes = None
            if y_bid is not None and y_ask is not None:
                mid_yes = 0.5 * (y_bid + y_ask)
                spread_yes = y_ask - y_bid
            px = prices.get(sym, {})
            rows.append(
                (
                    now_ts,
                    now_iso,
                    sym,
                    h_lbl,
                    slot_type,
                    slug,
                    start_ep,
                    end_ep,
                    float(start_ep) - now_ts,
                    float(end_ep) - now_ts,
                    y_bid,
                    y_ask,
                    n_bid,
                    n_ask,
                    mid_yes,
                    spread_yes,
                    yb["bid_sz1"],
                    yb["ask_sz1"],
                    yb["bid_sz3"],
                    yb["ask_sz3"],
                    yb["ofi3"],
                    m.get("liquidity"),
                    px.get("spot"),
                    px.get("perp"),
                    px.get("basis_bps"),
                )
            )

        if rows:
            self.con.executemany(
                """
                INSERT INTO mtf_snapshots (
                    captured_ts, captured_at, symbol, horizon, slot_type, slug,
                    start_epoch, end_epoch, secs_to_start, secs_to_end,
                    yes_bid, yes_ask, no_bid, no_ask, mid_yes, spread_yes,
                    yes_bid_sz1, yes_ask_sz1, yes_bid_sz3, yes_ask_sz3, ofi_top3,
                    liquidity, spot_price, perp_price, perp_basis_bps
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                rows,
            )
            self.con.commit()

        if len(self.meta_cache) > 100:
            cutoff = now_int - 7200
            self.meta_cache = {k: v for k, v in self.meta_cache.items() if v["end_epoch"] >= cutoff}
        return len(rows)

    def backfill_resolutions(self, limit: int = 20) -> int:
        now_int = int(time.time())
        cur = self.con.execute(
            """
            SELECT slug FROM mtf_windows
            WHERE up_won IS NULL AND end_epoch <= ?
            ORDER BY end_epoch ASC LIMIT ?
            """,
            (now_int - 60, limit),
        )
        slugs = [r[0] for r in cur.fetchall()]
        resolved = 0
        now_iso = datetime.now(UTC).isoformat()
        for slug in slugs:
            try:
                url = f"https://gamma-api.polymarket.com/events?slug={slug}"
                data = _http_json(url, timeout=4.0)
                if not data:
                    continue
                mkts = data[0].get("markets") or []
                if not mkts:
                    continue
                m = mkts[0]
                if not m.get("closed"):
                    continue
                op = json.loads(m.get("outcomePrices") or "[]")
                if len(op) >= 2:
                    p0, p1 = float(op[0]), float(op[1])
                    if p0 >= 0.99 and p1 <= 0.01:
                        up_won = 1
                    elif p0 <= 0.01 and p1 >= 0.99:
                        up_won = 0
                    else:
                        continue
                    self.con.execute(
                        "UPDATE mtf_windows SET up_won = ?, resolved_at = ? WHERE slug = ?",
                        (up_won, now_iso, slug),
                    )
                    resolved += 1
            except Exception as exc:
                LOG.debug("Resolve check failed for %s: %s", slug, exc)
        if resolved:
            self.con.commit()
        return resolved

    def _next_wake_ts(self, now_ts: float) -> float:
        base = (int(now_ts) // 300) * 300
        for off in SCHEDULE_OFFSETS_300S:
            cand = float(base + off)
            if cand > now_ts + 0.25:
                return cand
        return float(base + 300 + SCHEDULE_OFFSETS_300S[0])

    def run_forever(self) -> None:
        LOG.info(
            "Starting MTF recorder -> %s (symbols=%s, horizons=5m/15m/1h)",
            self.db_path,
            SYMBOLS,
        )
        last_backfill = 0.0
        n0 = self.capture_once()
        LOG.info("Startup capture stored %d market snapshots", n0)

        while not self.stop_requested:
            now_ts = time.time()
            wake_ts = self._next_wake_ts(now_ts)
            while not self.stop_requested and time.time() < wake_ts:
                time.sleep(min(0.5, max(0.05, wake_ts - time.time())))
            if self.stop_requested:
                break
            t_start = time.time()
            try:
                n = self.capture_once()
                elapsed = time.time() - t_start
                off = int(t_start) % 300
                if off in (2, 270, 295, 298):
                    LOG.info("Captured %d snapshots at cycle+%03ds (%.2fs)", n, off, elapsed)
            except Exception as exc:
                LOG.warning("Capture cycle error: %s", exc)

            if time.time() - last_backfill >= 120.0:
                try:
                    res = self.backfill_resolutions()
                    if res:
                        LOG.info("Backfilled %d resolved windows", res)
                except Exception as exc:
                    LOG.warning("Backfill error: %s", exc)
                last_backfill = time.time()

        self.pool.shutdown(wait=False)
        self.con.close()
        LOG.info("MTF recorder stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only multi-timeframe Polymarket CLOB recorder"
    )
    parser.add_argument("--db", type=Path, required=True, help="SQLite output path")
    parser.add_argument("--once", action="store_true", help="Capture one cycle and exit")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )
    rec = MtfRecorder(args.db)
    if args.once:
        n = rec.capture_once()
        r = rec.backfill_resolutions()
        LOG.info("One-shot complete: snapshots=%d resolved=%d", n, r)
        rec.pool.shutdown(wait=False)
        rec.con.close()
        return

    def _handle_sig(_signum, _frame):
        rec.stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    rec.run_forever()


if __name__ == "__main__":
    main()
