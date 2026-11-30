"""Almach 只读实时纸盘运行器（不加载私钥、不下实盘单）。

通过公开的 Binance 现货行情 + Polymarket Gamma/CLOB 订单簿每秒轮询驱动
``AlmachWindowEngine``，并在本地 SQLite 记录逐笔模拟成交、盘中 Merge 与窗口结算。
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AlmachConfig
from .engine import AlmachTick, AlmachWindowEngine, FillEvent, MergeEvent, WindowSummary
from .replay import _check_maker_fill, _walk_asks

GAMMA_EVENT_URL = "https://gamma-api.polymarket.com/events/slug/{slug}"
CLOB_BOOK_URL = "https://clob.polymarket.com/book?token_id={token_id}"
BINANCE_TICKER_URL = "https://api.binance.com/api/v3/ticker/price?symbol={pair}"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines?symbol={pair}&interval=1m&limit=30"

_PAIR_MAP = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
}
_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _fetch_json(url: str, timeout: float = 6.0) -> Any:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class _LiveWindowMeta:
    slug: str
    symbol: str
    horizon_min: int
    start_epoch: int
    end_epoch: int
    up_token: str
    down_token: str
    spot_open: float
    fee_rate: float


class AlmachPaperLedger:
    """Almach 纸盘独立 SQLite 账本。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(db_path))
        self.con.executescript(
            """
            CREATE TABLE IF NOT EXISTS fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                side TEXT NOT NULL,
                role TEXT NOT NULL,
                tag TEXT NOT NULL,
                price REAL NOT NULL,
                shares REAL NOT NULL,
                usdc_cost REAL NOT NULL,
                fee_usdc REAL NOT NULL,
                rebate_usdc REAL NOT NULL,
                fair_prob REAL NOT NULL,
                ev REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS merges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                slug TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                elapsed_sec REAL NOT NULL,
                matched_shares REAL NOT NULL,
                pair_cost REAL NOT NULL,
                released_usdc REAL NOT NULL,
                realized_pnl_usdc REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settlements (
                slug TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                horizon_min INTEGER NOT NULL,
                settled_ts REAL NOT NULL,
                up_won INTEGER NOT NULL,
                fills_count INTEGER NOT NULL,
                maker_fills INTEGER NOT NULL,
                taker_fills INTEGER NOT NULL,
                merges_count INTEGER NOT NULL,
                total_usdc_spent REAL NOT NULL,
                recycled_usdc REAL NOT NULL,
                total_fees_usdc REAL NOT NULL,
                net_pnl_usdc REAL NOT NULL
            );
            """
        )
        self.con.commit()

    def record_fill(self, f: FillEvent) -> None:
        self.con.execute(
            """
            INSERT INTO fills(
                ts, slug, symbol, horizon_min, elapsed_sec, side, role, tag,
                price, shares, usdc_cost, fee_usdc, rebate_usdc, fair_prob, ev
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                f.ts,
                f.slug,
                f.symbol,
                f.horizon_min,
                f.elapsed_sec,
                f.side,
                f.role,
                f.tag,
                f.price,
                f.shares,
                f.usdc_cost,
                f.fee_usdc,
                f.rebate_usdc,
                f.fair_prob,
                f.ev,
            ),
        )
        self.con.commit()

    def record_merge(self, m: MergeEvent) -> None:
        self.con.execute(
            """
            INSERT INTO merges(
                ts, slug, symbol, horizon_min, elapsed_sec,
                matched_shares, pair_cost, released_usdc, realized_pnl_usdc
            ) VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                m.ts,
                m.slug,
                m.symbol,
                m.horizon_min,
                m.elapsed_sec,
                m.matched_shares,
                m.pair_cost,
                m.released_usdc,
                m.realized_pnl_usdc,
            ),
        )
        self.con.commit()

    def record_settlement(self, s: WindowSummary, settled_ts: float) -> None:
        self.con.execute(
            """
            INSERT OR REPLACE INTO settlements(
                slug, symbol, horizon_min, settled_ts, up_won, fills_count,
                maker_fills, taker_fills, merges_count, total_usdc_spent,
                recycled_usdc, total_fees_usdc, net_pnl_usdc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                s.slug,
                s.symbol,
                s.horizon_min,
                settled_ts,
                1 if s.up_won else 0,
                s.fills_count,
                s.maker_fills,
                s.taker_fills,
                s.merges_count,
                s.total_usdc_spent,
                s.recycled_usdc,
                s.total_fees_usdc,
                s.net_pnl_usdc,
            ),
        )
        self.con.commit()

    def close(self) -> None:
        self.con.close()


def _parse_book(
    book: dict[str, Any],
) -> tuple[float | None, float | None, tuple[tuple[float, float], ...]]:
    bids_raw = book.get("bids") or []
    asks_raw = book.get("asks") or []
    bids = [(float(x["price"]), float(x["size"])) for x in bids_raw if float(x["size"]) > 0]
    asks = [(float(x["price"]), float(x["size"])) for x in asks_raw if float(x["size"]) > 0]
    best_bid = max((p for p, _ in bids), default=None)
    best_ask = min((p for p, _ in asks), default=None)
    return best_bid, best_ask, tuple(sorted(asks, key=lambda x: x[0]))


class AlmachPaperRunner:
    """只读实时纸盘运行器（每秒轮询 Binance + Polymarket CLOB）。"""

    def __init__(
        self,
        *,
        symbols: list[str],
        horizons: list[int],
        config: AlmachConfig,
        db_path: Path,
        poll_interval_sec: float = 1.5,
    ) -> None:
        self.symbols = [s.upper() for s in symbols]
        self.horizons = sorted(set(horizons))
        self.cfg = config
        self.ledger = AlmachPaperLedger(db_path)
        self.poll_interval_sec = poll_interval_sec
        self._spot_hist: dict[str, deque[tuple[float, float]]] = {
            s: deque(maxlen=120) for s in self.symbols
        }
        self._sigma_1s: dict[str, float] = {s: 0.00008 for s in self.symbols}
        self._active: dict[str, tuple[_LiveWindowMeta, AlmachWindowEngine]] = {}

    def _seed_sigma(self, symbol: str) -> None:
        pair = _PAIR_MAP.get(symbol)
        if not pair:
            return
        try:
            bars = _fetch_json(BINANCE_KLINES_URL.format(pair=pair))
            closes = [float(b[4]) for b in bars]
            if len(closes) >= 10:
                rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
                mean = sum(rets) / len(rets)
                var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
                self._sigma_1s[symbol] = max(1e-5, math.sqrt(var) / math.sqrt(60.0))
        except Exception:
            pass

    def _discover_window(
        self, symbol: str, horizon_min: int, now: float, spot: float
    ) -> _LiveWindowMeta | None:
        dur = horizon_min * 60
        start_epoch = (int(now) // dur) * dur
        slug = f"{symbol.lower()}-updown-{horizon_min}m-{start_epoch}"
        if slug in self._active:
            return self._active[slug][0]
        try:
            ev = _fetch_json(GAMMA_EVENT_URL.format(slug=slug))
            mkts = ev.get("markets") or []
            if not mkts:
                return None
            m = mkts[0]
            tokens = (
                json.loads(m["clobTokenIds"])
                if isinstance(m["clobTokenIds"], str)
                else m["clobTokenIds"]
            )
            outcomes = (
                json.loads(m["outcomes"]) if isinstance(m["outcomes"], str) else m["outcomes"]
            )
            up_idx = 0 if str(outcomes[0]).lower() == "up" else 1
            dn_idx = 1 - up_idx
            fee_rate = (
                float(m.get("takerBaseFee", 500)) / 10_000.0
                if m.get("takerBaseFee") is not None
                else 0.05
            )
            return _LiveWindowMeta(
                slug=slug,
                symbol=symbol,
                horizon_min=horizon_min,
                start_epoch=start_epoch,
                end_epoch=start_epoch + dur,
                up_token=str(tokens[up_idx]),
                down_token=str(tokens[dn_idx]),
                spot_open=spot,
                fee_rate=fee_rate,
            )
        except Exception:
            return None

    def _ret_bps(self, symbol: str, now: float, lookback_sec: float) -> float:
        hist = self._spot_hist[symbol]
        if len(hist) < 2:
            return 0.0
        cur_px = hist[-1][1]
        ref_px = hist[0][1]
        for ts, px in reversed(hist):
            if now - ts >= lookback_sec:
                ref_px = px
                break
        return math.log(cur_px / ref_px) * 10_000.0 if ref_px > 0 else 0.0

    def run(self, *, duration_minutes: float = 15.0, on_log: Any = None) -> list[WindowSummary]:
        for sym in self.symbols:
            self._seed_sigma(sym)
        deadline = time.time() + duration_minutes * 60.0
        settled: list[WindowSummary] = []

        try:
            while time.time() < deadline:
                loop_start = time.time()
                spots: dict[str, float] = {}
                for sym in self.symbols:
                    pair = _PAIR_MAP.get(sym)
                    if not pair:
                        continue
                    try:
                        data = _fetch_json(BINANCE_TICKER_URL.format(pair=pair), timeout=4.0)
                        px = float(data["price"])
                        spots[sym] = px
                        self._spot_hist[sym].append((loop_start, px))
                    except Exception:
                        continue

                # 结算已到期窗口
                for slug in list(self._active.keys()):
                    meta, eng = self._active[slug]
                    if loop_start >= meta.end_epoch and meta.symbol in spots:
                        up_won = spots[meta.symbol] >= meta.spot_open
                        summary = eng.settle(up_won)
                        self.ledger.record_settlement(summary, loop_start)
                        settled.append(summary)
                        del self._active[slug]
                        if on_log:
                            on_log(
                                f"[结算] {slug} {'UP' if up_won else 'DOWN'} | "
                                f"fills={summary.fills_count} merges={summary.merges_count} "
                                f"net_pnl=${summary.net_pnl_usdc:+.2f}"
                            )

                # 发现并评估当前活跃窗口
                for sym, spot in spots.items():
                    ret3 = self._ret_bps(sym, loop_start, 3.0)
                    ret5 = self._ret_bps(sym, loop_start, 5.0)
                    ret60 = self._ret_bps(sym, loop_start, 60.0)
                    slope5 = ret5 / 5.0
                    sig = self._sigma_1s[sym]
                    for hor in self.horizons:
                        meta = self._discover_window(sym, hor, loop_start, spot)
                        if meta is None:
                            continue
                        if meta.slug not in self._active:
                            self._active[meta.slug] = (
                                meta,
                                AlmachWindowEngine(
                                    slug=meta.slug,
                                    symbol=sym,
                                    horizon_min=hor,
                                    cfg=self.cfg,
                                ),
                            )
                        meta, eng = self._active[meta.slug]
                        secs_left = max(1.0, meta.end_epoch - loop_start)
                        try:
                            up_book = _fetch_json(
                                CLOB_BOOK_URL.format(token_id=meta.up_token), timeout=4.0
                            )
                            dn_book = _fetch_json(
                                CLOB_BOOK_URL.format(token_id=meta.down_token), timeout=4.0
                            )
                        except Exception:
                            continue
                        y_bid, y_ask, y_asks = _parse_book(up_book)
                        n_bid, n_ask, n_asks = _parse_book(dn_book)
                        z = math.log(spot / meta.spot_open) / max(1e-9, sig * math.sqrt(secs_left))
                        p_bs = _norm_cdf(z)
                        tick = AlmachTick(
                            ts=loop_start,
                            slug=meta.slug,
                            symbol=sym,
                            horizon_min=hor,
                            secs_left=secs_left,
                            spot_now=spot,
                            spot_open=meta.spot_open,
                            p_bs_up=p_bs,
                            p_model_up=p_bs,
                            yes_bid=y_bid,
                            yes_ask=y_ask,
                            no_bid=n_bid,
                            no_ask=n_ask,
                            ret3_bps=ret3,
                            slope_5s=slope5,
                            fee_rate=meta.fee_rate,
                            yes_asks=y_asks,
                            no_asks=n_asks,
                            ret5_bps=ret5,
                            ret60_bps=ret60,
                        )
                        # 检查被动挂单成交
                        for side in list(eng.active_quotes.keys()):
                            q = eng.active_quotes[side]
                            if _check_maker_fill(
                                tick=tick,
                                side=side,
                                limit_px=q.limit_px,
                                posted_ts=q.posted_ts,
                                eligible_ts=q.eligible_ts,
                                fill_mode="strict",
                            ):
                                fe = eng.apply_fill(
                                    ts=tick.ts,
                                    elapsed_sec=tick.elapsed_sec,
                                    side=side,
                                    role="MAKER",
                                    tag=q.tag,
                                    price=q.limit_px,
                                    shares=q.shares,
                                    fee_rate=tick.fee_rate,
                                    fair_prob=q.fair_prob,
                                    ev=q.edge,
                                )
                                self.ledger.record_fill(fe)
                                if on_log:
                                    on_log(
                                        f"[MAKER成交] {meta.slug} {side} {q.tag} "
                                        f"{q.shares:.1f}@{q.limit_px:.2f}"
                                    )

                        # 执行策略决策
                        for act in eng.on_tick(tick):
                            if act.kind == "MERGE":
                                me = eng.apply_merge(ts=tick.ts, elapsed_sec=tick.elapsed_sec)
                                if me:
                                    self.ledger.record_merge(me)
                                    if on_log:
                                        on_log(
                                            f"[MERGE] {meta.slug} {me.matched_shares:.1f}对 "
                                            f"pair={me.pair_cost:.3f} "
                                            f"pnl=${me.realized_pnl_usdc:+.2f}"
                                        )
                            elif (
                                act.kind == "TAKER_BUY"
                                and act.side
                                and act.tag in ("mom_taker", "flip_taker")
                            ):
                                ladder = tick.yes_asks if act.side == "UP" else tick.no_asks
                                walk = _walk_asks(
                                    ladder, act.price, act.shares, min(0.99, act.price + 0.02)
                                )
                                if walk:
                                    fill_px, fill_sh = walk
                                    fe = eng.apply_fill(
                                        ts=tick.ts,
                                        elapsed_sec=tick.elapsed_sec,
                                        side=act.side,
                                        role="TAKER",
                                        tag=act.tag,
                                        price=fill_px,
                                        shares=fill_sh,
                                        fee_rate=tick.fee_rate,
                                        fair_prob=act.fair_prob,
                                        ev=act.ev,
                                    )
                                    self.ledger.record_fill(fe)
                                    if on_log:
                                        on_log(
                                            f"[TAKER成交] {meta.slug} {act.side} {act.tag} "
                                            f"{fill_sh:.1f}@{fill_px:.2f}"
                                        )

                sleep_s = max(0.2, self.poll_interval_sec - (time.time() - loop_start))
                time.sleep(sleep_s)
        finally:
            self.ledger.close()
        return settled
