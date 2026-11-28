#!/usr/bin/env python3
"""Zero-risk live Shadow Service for HTF K-Line GRU strategies (`btc-5m-gru`, `eth-15m-gru`).

STRICTLY READ-ONLY: zero wallet keys, zero Polymarket authentication, zero real orders.
- Runs pure-NumPy `HtfGruEnsemble` inference (<3ms on CPU, zero PyTorch runtime dependency).
- Evaluates at `T-15s` and `T-3s` before each target boundary (`5m` for BTC, `15m` for ETH).
- Logs every window's `p_prior`, `gru_tilt`, `p_model` for exact real-CLOB LogLoss auditing.
- Tracks real-time tick-level passive Maker fills (`best_ask <= limit` strict fill + touch)
  by polling live Polymarket CLOB every 2s through `T+15s` (5m) / `T+30s` (15m), measuring
  true fill rate and real adverse selection (filled WR vs unfilled WR).
- Automatically backfills resolved outcomes (`up_won`) and net PnL from Gamma API.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import signal
import sqlite3
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from predict.strategies.preopen_alpha.htf_gru import HtfGruEnsemble, build_live_htf_inputs

LOG = logging.getLogger("gru_shadow")
USER_AGENT = "predict-gru-shadow/1.0"


@dataclass(frozen=True)
class ShadowStrategySpec:
    strategy_id: str
    symbol: str
    horizon: str
    period_secs: int
    default_fee_rate: float
    monitor_after_open_secs: float
    model_json: Path


def _http_json(url: str, timeout: float = 5.0) -> Any:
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
        CREATE TABLE IF NOT EXISTS shadow_evals (
            eval_key TEXT PRIMARY KEY,
            strategy_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon TEXT NOT NULL,
            slug TEXT NOT NULL,
            start_epoch INTEGER NOT NULL,
            end_epoch INTEGER NOT NULL,
            eval_mark TEXT NOT NULL,
            evaluated_at TEXT NOT NULL,
            secs_to_start REAL NOT NULL,
            yes_token_id TEXT NOT NULL,
            no_token_id TEXT NOT NULL,
            taker_fee_rate REAL NOT NULL,
            up_bid REAL,
            up_ask REAL,
            down_bid REAL,
            down_ask REAL,
            spread_yes REAL,
            p_prior REAL,
            gru_tilt REAL,
            p_model REAL,
            spot_price REAL,
            up_won INTEGER,
            resolved_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_se_unresolved
            ON shadow_evals(up_won, end_epoch);

        CREATE TABLE IF NOT EXISTS shadow_orders (
            order_key TEXT PRIMARY KEY,
            eval_key TEXT NOT NULL,
            strategy_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon TEXT NOT NULL,
            slug TEXT NOT NULL,
            start_epoch INTEGER NOT NULL,
            end_epoch INTEGER NOT NULL,
            eval_mark TEXT NOT NULL,
            lane TEXT NOT NULL,
            exec_kind TEXT NOT NULL,
            placed_at TEXT NOT NULL,
            placed_ts REAL NOT NULL,
            monitor_until_ts REAL NOT NULL,
            token_id TEXT NOT NULL,
            side TEXT NOT NULL,
            p_prior REAL NOT NULL,
            p_fair REAL NOT NULL,
            limit_price REAL NOT NULL,
            eff_cost REAL NOT NULL,
            expected_ev REAL NOT NULL,
            stake_usdc REAL NOT NULL,
            touched INTEGER NOT NULL DEFAULT 0,
            strict_filled INTEGER NOT NULL DEFAULT 0,
            filled_at TEXT,
            fill_secs_rel_open REAL,
            min_seen_ask REAL,
            polls_count INTEGER NOT NULL DEFAULT 0,
            monitoring_done INTEGER NOT NULL DEFAULT 0,
            up_won INTEGER,
            won INTEGER,
            pnl_strict_usdc REAL,
            pnl_touch_usdc REAL,
            pnl_static_usdc REAL,
            resolved_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_so_active
            ON shadow_orders(monitoring_done, monitor_until_ts);
        CREATE INDEX IF NOT EXISTS idx_so_unresolved
            ON shadow_orders(up_won, end_epoch);
        """
    )
    con.commit()
    return con


def _fetch_binance_klines(
    symbol: str, interval: str, limit: int, start_ms: int | None = None
) -> pd.DataFrame:
    pair = f"{symbol.upper()}USDT"
    url = f"https://api.binance.com/api/v3/klines?symbol={pair}&interval={interval}&limit={limit}"
    if start_ms is not None:
        url += f"&startTime={start_ms}"
    data = _http_json(url, timeout=6.0)
    rows = [
        {
            "open_time": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
            "quote_volume": float(k[7]),
            "trades": int(k[8]),
            "taker_buy_base": float(k[9]),
            "taker_buy_quote": float(k[10]),
        }
        for k in data
    ]
    return pd.DataFrame(rows)


def _fetch_mtf_klines(
    pool: concurrent.futures.ThreadPoolExecutor, symbol: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    f1_rec = pool.submit(_fetch_binance_klines, symbol, "1m", 1000)
    f5 = pool.submit(_fetch_binance_klines, symbol, "5m", 350)
    f15 = pool.submit(_fetch_binance_klines, symbol, "15m", 350)
    f1h = pool.submit(_fetch_binance_klines, symbol, "1h", 300)
    f4h = pool.submit(_fetch_binance_klines, symbol, "4h", 300)
    k1_rec = f1_rec.result()
    older_start = int(k1_rec["open_time"].min().timestamp() * 1000) - 600 * 60_000
    k1_old = _fetch_binance_klines(symbol, "1m", 600, start_ms=older_start)
    k1m = (
        pd.concat([k1_old, k1_rec], ignore_index=True)
        .drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )
    return k1m, f5.result(), f15.result(), f1h.result(), f4h.result()


def _parse_top_of_book(book: dict[str, Any]) -> tuple[float | None, float | None]:
    bids = [float(x["price"]) for x in (book.get("bids") or []) if "price" in x]
    asks = [float(x["price"]) for x in (book.get("asks") or []) if "price" in x]
    return (max(bids) if bids else None, min(asks) if asks else None)


def _fetch_market_meta(slug: str, default_fee: float) -> dict[str, Any] | None:
    arr = _http_json(f"https://gamma-api.polymarket.com/markets?slug={slug}", timeout=5.0)
    if not arr:
        return None
    m = arr[0]
    raw_tids = m.get("clobTokenIds")
    tids = json.loads(raw_tids) if isinstance(raw_tids, str) else raw_tids
    if not tids or len(tids) < 2:
        return None
    sched = m.get("feeSchedule")
    fee_rate = default_fee
    if isinstance(sched, dict) and "rate" in sched:
        try:
            fee_rate = float(sched["rate"])
        except (TypeError, ValueError):
            fee_rate = default_fee
    return {
        "yes_token_id": str(tids[0]),
        "no_token_id": str(tids[1]),
        "taker_fee_rate": fee_rate,
    }


def _fetch_book_quotes(
    pool: concurrent.futures.ThreadPoolExecutor, yes_tid: str, no_tid: str
) -> tuple[float | None, float | None, float | None, float | None]:
    fy = pool.submit(_http_json, f"https://clob.polymarket.com/book?token_id={yes_tid}", 4.0)
    fn = pool.submit(_http_json, f"https://clob.polymarket.com/book?token_id={no_tid}", 4.0)
    yb, ya = _parse_top_of_book(fy.result())
    nb, na = _parse_top_of_book(fn.result())
    return yb, ya, nb, na


def _spawn_shadow_orders(
    *,
    eval_key: str,
    spec: ShadowStrategySpec,
    slug: str,
    start_epoch: int,
    end_epoch: int,
    eval_mark: str,
    now_ts: float,
    now_iso: str,
    yes_tid: str,
    no_tid: str,
    fee: float,
    ub: float,
    ua: float,
    db: float,
    da: float,
    p_prior: float,
    p_model: float,
    stake: float = 10.0,
) -> list[tuple[Any, ...]]:
    """Generate virtual Taker + Maker shadow orders across standard acceptance lanes."""
    lanes = (
        # (lane_name, exec_kind, allow_contrarian, min_ev)
        ("taker_follow_ev15", "taker", False, 0.015),
        ("taker_follow_ev25", "taker", False, 0.025),
        ("maker_imp1c_follow_ev15", "maker_imp1c", False, 0.015),
        ("maker_imp1c_follow_ev25", "maker_imp1c", False, 0.025),
        ("maker_imp1c_contr_ev15", "maker_imp1c", True, 0.015),
        ("maker_bid_follow_ev15", "maker_bid", False, 0.015),
    )
    rows: list[tuple[Any, ...]] = []
    mon_until = float(start_epoch) + spec.monitor_after_open_secs

    for lane_name, kind, allow_contr, min_ev in lanes:
        if kind == "taker":
            c_u = ua + fee * ua * (1.0 - ua)
            c_d = da + fee * da * (1.0 - da)
            ev_u = p_model - (c_u + 0.01)
            ev_d = (1.0 - p_model) - (c_d + 0.01)
            px_u, px_d = ua, da
        elif kind == "maker_imp1c":
            px_u = round(min(ub + 0.01, ua - 0.01), 4)
            px_d = round(min(db + 0.01, da - 0.01), 4)
            c_u, c_d = px_u, px_d
            ev_u = p_model - c_u
            ev_d = (1.0 - p_model) - c_d
        elif kind == "maker_bid":
            px_u, px_d = round(ub, 4), round(db, 4)
            c_u, c_d = px_u, px_d
            ev_u = p_model - c_u
            ev_d = (1.0 - p_model) - c_d
        else:
            continue

        side = "YES" if ev_u >= ev_d else "NO"
        ev = ev_u if side == "YES" else ev_d
        lim = px_u if side == "YES" else px_d
        eff = c_u if side == "YES" else c_d
        p_fair = p_model if side == "YES" else (1.0 - p_model)
        tid = yes_tid if side == "YES" else no_tid

        if not allow_contr:
            if side == "YES" and p_prior < 0.49:
                continue
            if side == "NO" and p_prior > 0.51:
                continue
        if ev < min_ev or lim < 0.32 or lim > 0.68:
            continue

        is_taker = kind == "taker"
        order_key = f"{eval_key}|{lane_name}"
        rows.append(
            (
                order_key,
                eval_key,
                spec.strategy_id,
                spec.symbol,
                spec.horizon,
                slug,
                start_epoch,
                end_epoch,
                eval_mark,
                lane_name,
                kind,
                now_iso,
                now_ts,
                mon_until,
                tid,
                side,
                p_prior,
                p_fair,
                lim,
                eff,
                ev,
                stake,
                1 if is_taker else 0,  # touched
                1 if is_taker else 0,  # strict_filled
                now_iso if is_taker else None,
                (now_ts - float(start_epoch)) if is_taker else None,
                lim if is_taker else (ua if side == "YES" else da),
                0,  # polls_count
                1 if is_taker else 0,  # monitoring_done
            )
        )
    return rows


class GruShadowRunner:
    def __init__(self, db_path: Path, specs: list[ShadowStrategySpec]) -> None:
        self.db_path = db_path
        self.specs = specs
        self.con = _init_db(db_path)
        self.models: dict[str, HtfGruEnsemble] = {}
        for sp in specs:
            self.models[sp.strategy_id] = HtfGruEnsemble.load(sp.model_json)
            LOG.info(
                "Loaded pure-NumPy %s (%d seeds, cal_a=%.3f, train_end=%s)",
                sp.strategy_id,
                len(self.models[sp.strategy_id].seed_weights),
                self.models[sp.strategy_id].cal_a,
                self.models[sp.strategy_id].metadata.get("train_end"),
            )
        self.meta_cache: dict[str, dict[str, Any]] = {}
        self.evaluated_keys: set[str] = {
            r[0] for r in self.con.execute("SELECT eval_key FROM shadow_evals").fetchall()
        }
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
        self._last_poll_ts = 0.0
        self._last_resolve_ts = 0.0

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        self.con.close()

    def _get_meta(self, slug: str, default_fee: float) -> dict[str, Any] | None:
        if slug in self.meta_cache:
            return self.meta_cache[slug]
        meta = _fetch_market_meta(slug, default_fee)
        if meta is not None:
            self.meta_cache[slug] = meta
            if len(self.meta_cache) > 128:
                oldest = next(iter(self.meta_cache))
                self.meta_cache.pop(oldest, None)
        return meta

    def evaluate_window(
        self, spec: ShadowStrategySpec, start_epoch: int, eval_mark: str, now_ts: float
    ) -> None:
        slug = f"{spec.symbol.lower()}-updown-{spec.horizon}-{start_epoch}"
        eval_key = f"{spec.strategy_id}|{slug}|{eval_mark}"
        if eval_key in self.evaluated_keys:
            return

        t0 = time.monotonic()
        meta = self._get_meta(slug, spec.default_fee_rate)
        if meta is None:
            LOG.warning("Market metadata unavailable for %s", slug)
            return

        k1m, k5m, k15m, k1h, k4h = _fetch_mtf_klines(self.pool, spec.symbol)
        target_ts = pd.Timestamp(start_epoch, unit="s", tz="UTC")
        model = self.models[spec.strategy_id]
        s5, s15, ctx_raw = build_live_htf_inputs(
            k1m, k5m, k15m, k1h, k4h, target_ts, ctx_cols=model.ctx_cols
        )
        tilt = model.predict_one(s5, s15, ctx_raw)

        yb, ya, nb, na = _fetch_book_quotes(self.pool, meta["yes_token_id"], meta["no_token_id"])
        if any(x is None for x in (yb, ya, nb, na)):
            LOG.warning("Incomplete orderbook for %s", slug)
            return
        assert yb is not None and ya is not None and nb is not None and na is not None

        quote_ts = time.time()
        p_prior = min(max(0.5 * (yb + ya), 1e-4), 1.0 - 1e-4)
        z_prior = math.log(p_prior / (1.0 - p_prior))
        p_model = 1.0 / (1.0 + math.exp(-(z_prior + tilt)))
        spread_yes = ya - yb
        spot_px = float(k1m["close"].iloc[-1])
        end_epoch = start_epoch + spec.period_secs
        now_iso = datetime.now(UTC).isoformat()
        secs_to_start = float(start_epoch) - quote_ts

        self.con.execute(
            """
            INSERT OR IGNORE INTO shadow_evals (
                eval_key, strategy_id, symbol, horizon, slug, start_epoch, end_epoch,
                eval_mark, evaluated_at, secs_to_start, yes_token_id, no_token_id,
                taker_fee_rate, up_bid, up_ask, down_bid, down_ask, spread_yes,
                p_prior, gru_tilt, p_model, spot_price
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_key,
                spec.strategy_id,
                spec.symbol,
                spec.horizon,
                slug,
                start_epoch,
                end_epoch,
                eval_mark,
                now_iso,
                secs_to_start,
                meta["yes_token_id"],
                meta["no_token_id"],
                meta["taker_fee_rate"],
                yb,
                ya,
                nb,
                na,
                spread_yes,
                p_prior,
                tilt,
                p_model,
                spot_px,
            ),
        )

        orders = _spawn_shadow_orders(
            eval_key=eval_key,
            spec=spec,
            slug=slug,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            eval_mark=eval_mark,
            now_ts=now_ts,
            now_iso=now_iso,
            yes_tid=meta["yes_token_id"],
            no_tid=meta["no_token_id"],
            fee=meta["taker_fee_rate"],
            ub=yb,
            ua=ya,
            db=nb,
            da=na,
            p_prior=p_prior,
            p_model=p_model,
        )
        if orders:
            self.con.executemany(
                """
                INSERT OR IGNORE INTO shadow_orders (
                    order_key, eval_key, strategy_id, symbol, horizon, slug,
                    start_epoch, end_epoch, eval_mark, lane, exec_kind, placed_at,
                    placed_ts, monitor_until_ts, token_id, side, p_prior, p_fair,
                    limit_price, eff_cost, expected_ev, stake_usdc, touched,
                    strict_filled, filled_at, fill_secs_rel_open, min_seen_ask,
                    polls_count, monitoring_done
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                orders,
            )
        self.con.commit()
        self.evaluated_keys.add(eval_key)
        LOG.info(
            "[%s %s] %s | prior=%.3f tilt=%+.4f model=%.3f sp=%.1fc | spawned=%d (%.2fs)",
            spec.strategy_id,
            eval_mark,
            slug,
            p_prior,
            tilt,
            p_model,
            spread_yes * 100.0,
            len(orders),
            time.monotonic() - t0,
        )

    def poll_active_maker_orders(self, now_ts: float) -> None:
        rows = self.con.execute(
            """
            SELECT order_key, token_id, limit_price, start_epoch, monitor_until_ts,
                   touched, strict_filled, min_seen_ask, polls_count
            FROM shadow_orders
            WHERE monitoring_done = 0
            """
        ).fetchall()
        if not rows:
            return

        # Deduplicate token_ids so we only fetch each live CLOB book once per tick
        tids = sorted({r[1] for r in rows})
        futs = {
            tid: self.pool.submit(
                _http_json, f"https://clob.polymarket.com/book?token_id={tid}", 3.5
            )
            for tid in tids
        }
        quotes: dict[str, tuple[float | None, float | None]] = {}
        for tid, fut in futs.items():
            try:
                quotes[tid] = _parse_top_of_book(fut.result())
            except Exception as exc:
                LOG.debug("Book poll failed for %s: %s", tid, exc)

        now_iso = datetime.now(UTC).isoformat()
        for (
            okey,
            tid,
            lim,
            st_ep,
            mon_until,
            touched,
            strict_filled,
            min_ask,
            polls,
        ) in rows:
            bid, ask = quotes.get(tid, (None, None))
            new_min_ask = min_ask
            new_touched = touched
            new_strict = strict_filled
            filled_at_upd = None
            fill_secs_upd = None

            if ask is not None:
                if new_min_ask is None or ask < new_min_ask:
                    new_min_ask = ask
                if ask <= lim + 1e-9:
                    new_touched = 1
                    if new_strict == 0:
                        new_strict = 1
                        filled_at_upd = now_iso
                        fill_secs_upd = now_ts - float(st_ep)
            if bid is not None and bid < lim - 1e-9:
                new_touched = 1

            done = 1 if (new_strict == 1 or now_ts >= mon_until) else 0
            if filled_at_upd is not None:
                self.con.execute(
                    """
                    UPDATE shadow_orders
                    SET touched=?, strict_filled=?, filled_at=?, fill_secs_rel_open=?,
                        min_seen_ask=?, polls_count=?, monitoring_done=?
                    WHERE order_key=?
                    """,
                    (
                        new_touched,
                        new_strict,
                        filled_at_upd,
                        fill_secs_upd,
                        new_min_ask,
                        polls + 1,
                        done,
                        okey,
                    ),
                )
            else:
                self.con.execute(
                    """
                    UPDATE shadow_orders
                    SET touched=?, strict_filled=?, min_seen_ask=?, polls_count=?, monitoring_done=?
                    WHERE order_key=?
                    """,
                    (new_touched, new_strict, new_min_ask, polls + 1, done, okey),
                )
        self.con.commit()

    def backfill_settlements(self, now_ts: float) -> None:
        cutoff = int(now_ts) - 45
        slugs = [
            r[0]
            for r in self.con.execute(
                """
                SELECT DISTINCT slug FROM shadow_evals
                WHERE up_won IS NULL AND end_epoch <= ?
                ORDER BY end_epoch ASC LIMIT 24
                """,
                (cutoff,),
            ).fetchall()
        ]
        if not slugs:
            return

        now_iso = datetime.now(UTC).isoformat()
        resolved_cnt = 0
        for slug in slugs:
            try:
                arr = _http_json(
                    f"https://gamma-api.polymarket.com/markets?slug={slug}", timeout=5.0
                )
                if not arr:
                    continue
                m = arr[0]
                raw_op = m.get("outcomePrices")
                prices = json.loads(raw_op) if isinstance(raw_op, str) else raw_op
                if not prices or len(prices) < 2:
                    continue
                p_yes, p_no = float(prices[0]), float(prices[1])
                if p_yes >= 0.99 and p_no <= 0.01:
                    up_won = 1
                elif p_no >= 0.99 and p_yes <= 0.01:
                    up_won = 0
                else:
                    continue
            except Exception as exc:
                LOG.debug("Settlement check failed for %s: %s", slug, exc)
                continue

            self.con.execute(
                "UPDATE shadow_evals SET up_won=?, resolved_at=? WHERE slug=? AND up_won IS NULL",
                (up_won, now_iso, slug),
            )
            ord_rows = self.con.execute(
                """
                SELECT order_key, side, eff_cost, stake_usdc, touched, strict_filled
                FROM shadow_orders WHERE slug=? AND up_won IS NULL
                """,
                (slug,),
            ).fetchall()
            for okey, side, eff_cost, stake, touched, strict_filled in ord_rows:
                won = 1 if ((up_won == 1) if side == "YES" else (up_won == 0)) else 0
                raw_pnl = stake * (1.0 / eff_cost - 1.0) if won else -stake
                pnl_strict = raw_pnl if strict_filled else 0.0
                pnl_touch = raw_pnl if touched else 0.0
                self.con.execute(
                    """
                    UPDATE shadow_orders
                    SET up_won=?, won=?, pnl_strict_usdc=?, pnl_touch_usdc=?,
                        pnl_static_usdc=?, resolved_at=?, monitoring_done=1
                    WHERE order_key=?
                    """,
                    (up_won, won, pnl_strict, pnl_touch, raw_pnl, now_iso, okey),
                )
            resolved_cnt += 1

        if resolved_cnt:
            self.con.commit()
            LOG.info("Settled %d shadow windows", resolved_cnt)

    def step(self) -> None:
        now_ts = time.time()
        for spec in self.specs:
            next_start = (int(now_ts) // spec.period_secs + 1) * spec.period_secs
            secs_to_start = float(next_start) - now_ts
            for mark, lo, hi in (("T-15s", 11.0, 19.0), ("T-3s", 1.0, 6.5)):
                if lo <= secs_to_start <= hi:
                    try:
                        self.evaluate_window(spec, next_start, mark, now_ts)
                    except Exception:
                        LOG.exception("Evaluation failed for %s %s", spec.strategy_id, mark)

        if now_ts - self._last_poll_ts >= 2.0:
            self._last_poll_ts = now_ts
            try:
                self.poll_active_maker_orders(now_ts)
            except Exception:
                LOG.exception("Active maker poll failed")

        if now_ts - self._last_resolve_ts >= 60.0:
            self._last_resolve_ts = now_ts
            try:
                self.backfill_settlements(now_ts)
            except Exception:
                LOG.exception("Settlement backfill failed")

    def run_once_smoke(self) -> None:
        now_ts = time.time()
        for spec in self.specs:
            next_start = (int(now_ts) // spec.period_secs + 1) * spec.period_secs
            self.evaluate_window(spec, next_start, "SMOKE", now_ts)
        self.poll_active_maker_orders(time.time())
        self.backfill_settlements(time.time())


def default_specs(model_dir: Path) -> list[ShadowStrategySpec]:
    return [
        ShadowStrategySpec(
            strategy_id="btc-5m-gru",
            symbol="BTC",
            horizon="5m",
            period_secs=300,
            default_fee_rate=0.05,
            monitor_after_open_secs=15.0,
            model_json=model_dir / "htf_gru_btc_5m.json",
        ),
        ShadowStrategySpec(
            strategy_id="eth-15m-gru",
            symbol="ETH",
            horizon="15m",
            period_secs=900,
            default_fee_rate=0.01,
            monitor_after_open_secs=30.0,
            model_json=model_dir / "htf_gru_eth_15m.json",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-risk HTF GRU live Shadow Service.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/shadow/gru_shadow.sqlite3"),
        help="Path to SQLite shadow DB",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing htf_gru_*.{json,npz}",
    )
    parser.add_argument("--once", action="store_true", help="Run a single smoke pass and exit")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )
    runner = GruShadowRunner(args.db, default_specs(args.model_dir))
    if args.once:
        runner.run_once_smoke()
        runner.close()
        return

    stop = False

    def _sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    LOG.info("Starting HTF GRU Shadow Service (read-only, zero real orders) -> %s", args.db)

    try:
        while not stop:
            runner.step()
            time.sleep(0.5)
    finally:
        runner.close()
        LOG.info("Stopped HTF GRU Shadow Service cleanly.")


if __name__ == "__main__":
    main()
