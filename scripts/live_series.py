"""Causal clock for the Mac mini reactive paper service.

Live decisions may only see events already received. Backtests walk that same
received series in ``recv_ts`` order. Downloaded exchange history is not an
input: a bar that was not in the process at decision time is a look-ahead.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FEED_KINDS = (
    "kline_seed",
    "spot_1s",
    "perp_1s",
    "perp_px",
    "trade",
    "chainlink",
    "window_open",
    "resolve",
)

DECISION_FIELDS = (
    "ts",
    "slug",
    "symbol",
    "horizon_min",
    "secs_to_end",
    "spot_now",
    "spot_open",
    "open_source",
    "spot_eval",
    "secs_eval",
    "p_bs",
    "p_mm",
    "p_model",
    "p_entry",
    "taker_mm",
    "taker_p",
    "yes_bid",
    "yes_ask",
    "no_bid",
    "no_ask",
    "yes_bids",
    "yes_asks",
    "no_bids",
    "no_asks",
    "ret3_bps",
    "d_slope_5s",
    "eth_d_slope_5s",
    "btc_tbi_15s",
    "fee_rate",
)

_JSON_FIELDS = frozenset({"yes_bids", "yes_asks", "no_bids", "no_asks"})
_BOOK_DEPTH = 16
_MAX_BUFFER = 8000
_FILL_DELAY = 1.2
_FILL_MAX_LAG = 2.5

_INSERT_EVENT = "INSERT INTO feed_events(recv_ts, kind, symbol, payload) VALUES(?,?,?,?)"
_INSERT_DECISION = (
    "INSERT INTO decision_tape("
    + ",".join(DECISION_FIELDS)
    + ",extra_json) VALUES("
    + ",".join("?" for _ in DECISION_FIELDS)
    + ",?)"
)


def ensure_series_schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS feed_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recv_ts REAL NOT NULL,
            kind TEXT NOT NULL,
            symbol TEXT,
            payload TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_feed_recv ON feed_events(recv_ts, id);

        CREATE TABLE IF NOT EXISTS decision_tape (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            slug TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            secs_to_end REAL NOT NULL,
            spot_now REAL NOT NULL,
            spot_open REAL NOT NULL,
            open_source TEXT,
            spot_eval REAL NOT NULL,
            secs_eval REAL NOT NULL,
            p_bs REAL NOT NULL,
            p_mm REAL NOT NULL,
            p_model REAL NOT NULL,
            p_entry REAL NOT NULL,
            taker_mm REAL,
            taker_p REAL,
            yes_bid REAL,
            yes_ask REAL,
            no_bid REAL,
            no_ask REAL,
            yes_bids TEXT,
            yes_asks TEXT,
            no_bids TEXT,
            no_asks TEXT,
            ret3_bps REAL NOT NULL,
            d_slope_5s REAL NOT NULL,
            eth_d_slope_5s REAL NOT NULL,
            btc_tbi_15s REAL NOT NULL,
            fee_rate REAL NOT NULL,
            extra_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_tape_ts ON decision_tape(ts, id);
        CREATE INDEX IF NOT EXISTS idx_tape_slug ON decision_tape(slug, ts);
        """
    )
    tape_cols = {row[1] for row in con.execute("PRAGMA table_info(decision_tape)")}
    if "extra_json" not in tape_cols:
        con.execute("ALTER TABLE decision_tape ADD COLUMN extra_json TEXT")
    con.commit()


def book_levels(
    levels: list[tuple[float, float]] | list[list[float]],
    depth: int = _BOOK_DEPTH,
) -> list[list[float]]:
    out = []
    for level in levels[:depth]:
        price, size = level[0], level[1]
        out.append([float(price), float(size)])
    return out


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


class SeriesRecorder:
    """Append-only buffer. Flush on the asyncio thread that owns the connection."""

    def __init__(self) -> None:
        self._buf: list[tuple[str, tuple[Any, ...]]] = []
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._buf)

    def _add(self, sql: str, args: tuple[Any, ...]) -> None:
        self._buf.append((sql, args))
        if len(self._buf) > _MAX_BUFFER:
            overflow = len(self._buf) - _MAX_BUFFER
            del self._buf[:overflow]
            self.dropped += overflow

    def record_event(
        self,
        kind: str,
        symbol: str | None,
        payload: dict[str, Any],
        recv_ts: float | None = None,
    ) -> None:
        if kind not in FEED_KINDS:
            raise ValueError(f"Unknown feed event: {kind}")
        self._add(
            _INSERT_EVENT,
            (
                time.time() if recv_ts is None else float(recv_ts),
                kind,
                symbol,
                json.dumps(payload, separators=(",", ":")),
            ),
        )

    def record_kline_seed(
        self, sym: str, is_perp: bool, rows: list[Any], recv_ts: float | None = None
    ) -> None:
        self.record_event(
            "kline_seed",
            sym,
            {"sym": sym, "is_perp": bool(is_perp), "rows": rows},
            recv_ts,
        )

    def record_kline(
        self, sym: str, is_perp: bool, kline: dict[str, Any], recv_ts: float | None = None
    ) -> None:
        kind = "perp_1s" if is_perp else "spot_1s"
        self.record_event(
            kind,
            sym,
            {
                "sym": sym,
                "is_perp": bool(is_perp),
                "t": int(kline["t"]),
                "o": float(kline["o"]),
                "h": float(kline["h"]),
                "l": float(kline["l"]),
                "c": float(kline["c"]),
                "v": float(kline["v"]),
                "V": float(kline.get("V") or 0.0),
                "x": bool(kline.get("x")),
            },
            recv_ts,
        )

    def record_trade(
        self,
        sym: str,
        is_perp: bool,
        trade_ms: int,
        price: float,
        qty: float,
        is_buyer_maker: bool,
        recv_ts: float | None = None,
    ) -> None:
        self.record_event(
            "trade",
            sym,
            {
                "sym": sym,
                "is_perp": bool(is_perp),
                "trade_ms": int(trade_ms),
                "price": float(price),
                "qty": float(qty),
                "is_buyer_maker": bool(is_buyer_maker),
            },
            recv_ts,
        )

    def record_perp(self, sym: str, price: float, ts_ms: int, recv_ts: float | None = None) -> None:
        self.record_event(
            "perp_px",
            sym,
            {"sym": sym, "price": float(price), "ts_ms": int(ts_ms)},
            recv_ts,
        )

    def record_chainlink(self, sym: str, feed_ms: int, value: float, recv_ts: float) -> None:
        self.record_event(
            "chainlink",
            sym,
            {"sym": sym, "feed_ms": int(feed_ms), "value": float(value), "recv_ts": float(recv_ts)},
            recv_ts,
        )

    def record_window_open(
        self,
        *,
        slug: str,
        symbol: str,
        horizon_min: int,
        start_epoch: int,
        end_epoch: int,
        spot_open: float | None,
        open_source: str,
        recv_ts: float | None = None,
    ) -> None:
        if spot_open is None:
            return
        self.record_event(
            "window_open",
            symbol,
            {
                "slug": slug,
                "symbol": symbol,
                "horizon_min": int(horizon_min),
                "start_epoch": int(start_epoch),
                "end_epoch": int(end_epoch),
                "spot_open": float(spot_open),
                "open_source": open_source,
            },
            recv_ts,
        )

    def record_resolve(
        self, slug: str, up_won: int, spot_end: float | None, recv_ts: float | None = None
    ) -> None:
        self.record_event(
            "resolve",
            None,
            {
                "slug": slug,
                "up_won": int(up_won),
                "spot_end": None if spot_end is None else float(spot_end),
            },
            recv_ts,
        )

    def record_decision(self, **fields: Any) -> None:
        missing = [name for name in DECISION_FIELDS if name not in fields]
        if missing:
            raise ValueError(f"decision tape missing {missing}")
        values: list[Any] = []
        for name in DECISION_FIELDS:
            raw = fields[name]
            if name in _JSON_FIELDS:
                values.append(json.dumps(raw or [], separators=(",", ":")))
            elif name in ("slug", "symbol", "open_source"):
                values.append(raw)
            elif name == "horizon_min":
                values.append(int(raw))
            else:
                values.append(_finite(raw))
        if values[DECISION_FIELDS.index("ret3_bps")] is None:
            raise ValueError("decision tape requires the ret3 value used by the live gate")
        extra = fields.get("extra")
        if extra:
            values.append(json.dumps(extra, ensure_ascii=False, separators=(",", ":"), default=str))
        else:
            values.append(None)
        self._add(_INSERT_DECISION, tuple(values))

    def flush(self, con: sqlite3.Connection, max_rows: int | None = None) -> int:
        if not self._buf:
            return 0
        if max_rows is not None and max_rows > 0 and len(self._buf) > max_rows:
            batch = self._buf[:max_rows]
            self._buf = self._buf[max_rows:]
        else:
            batch = self._buf
            self._buf = []
        try:
            con.execute("BEGIN")
            i = 0
            n = len(batch)
            while i < n:
                sql = batch[i][0]
                j = i + 1
                while j < n and batch[j][0] == sql:
                    j += 1
                if j - i == 1:
                    con.execute(sql, batch[i][1])
                else:
                    con.executemany(sql, [item[1] for item in batch[i:j]])
                i = j
            con.commit()
        except Exception:
            try:
                if con.in_transaction:
                    con.rollback()
            except sqlite3.Error:
                pass
            self._buf = batch + self._buf
            raise
        return len(batch)

    def flush_quiet(self, con: sqlite3.Connection, max_rows: int | None = None) -> int:
        try:
            return self.flush(con, max_rows=max_rows)
        except sqlite3.Error:
            return 0


@dataclass(frozen=True)
class FeedEvent:
    id: int
    recv_ts: float
    kind: str
    symbol: str | None
    payload: dict[str, Any]


@dataclass(frozen=True)
class TapeRow:
    id: int
    ts: float
    slug: str
    symbol: str
    horizon_min: int
    secs_to_end: float
    spot_now: float
    spot_open: float | None
    open_source: str | None
    p_model: float
    p_entry: float | None
    taker_p: float | None
    yes_bid: float | None
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    yes_bids: tuple[tuple[float, float], ...]
    yes_asks: tuple[tuple[float, float], ...]
    no_bids: tuple[tuple[float, float], ...]
    no_asks: tuple[tuple[float, float], ...]
    ret3_bps: float | None
    d_slope_5s: float | None
    eth_d_slope_5s: float | None
    btc_tbi_15s: float | None
    fee_rate: float | None

    def book(self, side: str) -> tuple[tuple[float, float], ...]:
        if side == "UP":
            return self.yes_asks
        if side == "DOWN":
            return self.no_asks
        raise ValueError(side)


@dataclass(frozen=True)
class ClockView:
    """One decision instant. The fill book is the later snapshot inside the live delay window."""

    row: TapeRow
    fill: TapeRow | None

    @property
    def ts(self) -> float:
        return self.row.ts


@dataclass(frozen=True)
class SeriesInfo:
    kind: str
    rows: int
    t_min: float | None
    t_max: float | None
    median_gap: float | None
    age_s: float | None
    can_replay_fills: bool
    missing: tuple[str, ...]


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _levels(raw: str | None) -> tuple[tuple[float, float], ...]:
    if not raw:
        return ()
    parsed = json.loads(raw)
    return tuple((float(price), float(size)) for price, size in parsed)


def load_feed(con: sqlite3.Connection) -> list[FeedEvent]:
    if not _table_exists(con, "feed_events"):
        return []
    rows = []
    for ident, recv_ts, kind, symbol, payload in con.execute(
        "SELECT id, recv_ts, kind, symbol, payload FROM feed_events ORDER BY recv_ts, id"
    ):
        rows.append(FeedEvent(int(ident), float(recv_ts), str(kind), symbol, json.loads(payload)))
    return rows


def load_tape(con: sqlite3.Connection) -> list[TapeRow]:
    if not _table_exists(con, "decision_tape"):
        return []
    rows = []
    columns = ["id", *DECISION_FIELDS]
    query = "SELECT " + ",".join(columns) + " FROM decision_tape ORDER BY ts, id"
    for raw in con.execute(query):
        item = dict(zip(columns, raw, strict=True))
        rows.append(
            TapeRow(
                id=int(item["id"]),
                ts=float(item["ts"]),
                slug=str(item["slug"]),
                symbol=str(item["symbol"]),
                horizon_min=int(item["horizon_min"]),
                secs_to_end=float(item["secs_to_end"]),
                spot_now=float(item["spot_now"]),
                spot_open=None if item["spot_open"] is None else float(item["spot_open"]),
                open_source=item["open_source"],
                p_model=float(item["p_model"]),
                p_entry=None if item["p_entry"] is None else float(item["p_entry"]),
                taker_p=None if item["taker_p"] is None else float(item["taker_p"]),
                yes_bid=item["yes_bid"],
                yes_ask=item["yes_ask"],
                no_bid=item["no_bid"],
                no_ask=item["no_ask"],
                yes_bids=_levels(item["yes_bids"]),
                yes_asks=_levels(item["yes_asks"]),
                no_bids=_levels(item["no_bids"]),
                no_asks=_levels(item["no_asks"]),
                ret3_bps=None if item["ret3_bps"] is None else float(item["ret3_bps"]),
                d_slope_5s=None if item["d_slope_5s"] is None else float(item["d_slope_5s"]),
                eth_d_slope_5s=(
                    None if item["eth_d_slope_5s"] is None else float(item["eth_d_slope_5s"])
                ),
                btc_tbi_15s=None if item["btc_tbi_15s"] is None else float(item["btc_tbi_15s"]),
                fee_rate=None if item["fee_rate"] is None else float(item["fee_rate"]),
            )
        )
    return rows


def load_market_ticks(con: sqlite3.Connection) -> list[TapeRow]:
    """10s journal already on disk. It has no ret3 and no depth, so fills stay unavailable."""
    if not _table_exists(con, "market_ticks"):
        return []
    rows = []
    query = """
        SELECT id, ts, slug, symbol, horizon_min, secs_to_end, spot_now, p_model,
               yes_bid, yes_ask, no_bid, no_ask, eth_d_slope_5s, btc_tbi_15s
        FROM market_ticks ORDER BY ts, id
    """
    for raw in con.execute(query):
        (
            ident,
            ts,
            slug,
            symbol,
            horizon,
            secs,
            spot,
            p_model,
            yes_bid,
            yes_ask,
            no_bid,
            no_ask,
            eth_slope,
            btc_tbi,
        ) = raw
        rows.append(
            TapeRow(
                id=int(ident),
                ts=float(ts),
                slug=str(slug),
                symbol=str(symbol),
                horizon_min=int(horizon),
                secs_to_end=float(secs),
                spot_now=float(spot),
                spot_open=None,
                open_source=None,
                p_model=float(p_model),
                p_entry=None,
                taker_p=None,
                yes_bid=yes_bid,
                yes_ask=yes_ask,
                no_bid=no_bid,
                no_ask=no_ask,
                yes_bids=(),
                yes_asks=(),
                no_bids=(),
                no_asks=(),
                ret3_bps=None,
                d_slope_5s=None,
                eth_d_slope_5s=None if eth_slope is None else float(eth_slope),
                btc_tbi_15s=None if btc_tbi is None else float(btc_tbi),
                fee_rate=None,
            )
        )
    return rows


def _median_gap(rows: list[TapeRow]) -> float | None:
    by_slug: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_slug[row.slug].append(row.ts)
    gaps = []
    for stamps in by_slug.values():
        stamps.sort()
        gaps.extend(b - a for a, b in zip(stamps, stamps[1:], strict=False) if b > a)
    if not gaps:
        return None
    return float(statistics.median(gaps))


def inspect_series(
    con: sqlite3.Connection, now: float | None = None
) -> tuple[SeriesInfo, list[TapeRow]]:
    tape = load_tape(con)
    if tape:
        gap = _median_gap(tape)
        has_depth = any(row.yes_asks or row.no_asks for row in tape[-50:])
        has_ret3 = all(row.ret3_bps is not None for row in tape)
        missing = []
        if not has_ret3:
            missing.append("ret3_bps")
        if not has_depth:
            missing.append("depth")
        info = SeriesInfo(
            kind="decision_tape",
            rows=len(tape),
            t_min=tape[0].ts,
            t_max=tape[-1].ts,
            median_gap=gap,
            age_s=None if now is None else now - tape[-1].ts,
            can_replay_fills=has_ret3 and has_depth and gap is not None and gap <= 1.5,
            missing=tuple(missing),
        )
        return info, tape
    ticks = load_market_ticks(con)
    if not ticks:
        return SeriesInfo("empty", 0, None, None, None, None, False, ("series",)), []
    gap = _median_gap(ticks)
    return (
        SeriesInfo(
            kind="market_ticks",
            rows=len(ticks),
            t_min=ticks[0].ts,
            t_max=ticks[-1].ts,
            median_gap=gap,
            age_s=None if now is None else now - ticks[-1].ts,
            can_replay_fills=False,
            missing=("ret3_bps", "depth", "spot_open_asof", "one_second_clock"),
        ),
        ticks,
    )


def fill_snapshot(
    rows: list[TapeRow],
    signal: TapeRow,
    delay: float = _FILL_DELAY,
    max_lag: float = _FILL_MAX_LAG,
) -> TapeRow | None:
    """Book received after the live 1.2s wait. A 10s sample is not that book."""
    target = signal.ts + delay
    latest = signal.ts + max_lag
    for row in rows:
        if row.slug != signal.slug or row.id == signal.id:
            continue
        if row.ts + 1e-9 < target:
            continue
        if row.ts > latest:
            return None
        return row
    return None


def replay(
    rows: list[TapeRow], strategy: Callable[[ClockView], str | None]
) -> list[tuple[TapeRow, str | None, TapeRow | None]]:
    """Walk decisions in time. The strategy sees this row and the delayed fill book."""
    ordered = sorted(rows, key=lambda row: (row.ts, row.id))
    by_slug: dict[str, list[TapeRow]] = defaultdict(list)
    for row in ordered:
        by_slug[row.slug].append(row)
    actions = []
    for row in ordered:
        view = ClockView(row, fill_snapshot(by_slug[row.slug], row))
        actions.append((row, strategy(view), view.fill))
    return actions


def anchor_asof(events: list[FeedEvent], slug: str, ts: float) -> float | None:
    price = None
    for event in events:
        if event.recv_ts > ts:
            break
        if event.kind == "window_open" and event.payload.get("slug") == slug:
            price = float(event.payload["spot_open"])
    return price


def label_asof(events: list[FeedEvent], slug: str, ts: float) -> int | None:
    """Settlement is visible only at or after the receive time recorded on the mini."""
    label = None
    for event in events:
        if event.recv_ts > ts:
            break
        if event.kind == "resolve" and event.payload.get("slug") == slug:
            label = int(event.payload["up_won"])
    return label


def apply_feed_event(feed: Any, event: FeedEvent) -> None:
    payload = event.payload
    kind = event.kind
    if kind == "kline_seed":
        feed.ingest_kline_rows(payload["sym"], bool(payload["is_perp"]), payload["rows"])
    elif kind in ("spot_1s", "perp_1s"):
        feed.ingest_kline_1s(payload["sym"], bool(payload["is_perp"]), payload)
    elif kind == "perp_px":
        feed.ingest_last_price(payload["sym"], True, float(payload["price"]), int(payload["ts_ms"]))
    elif kind == "trade":
        feed.ingest_trade(
            payload["sym"],
            bool(payload["is_perp"]),
            int(payload["trade_ms"]),
            float(payload["price"]),
            float(payload["qty"]),
            bool(payload["is_buyer_maker"]),
        )
    elif kind == "chainlink":
        feed.ingest_chainlink(
            payload["sym"],
            int(payload["feed_ms"]),
            float(payload["value"]),
            float(payload["recv_ts"]),
        )


def replay_feed_until(feed: Any, events: list[FeedEvent], ts: float) -> None:
    for event in sorted(events, key=lambda item: (item.recv_ts, item.id)):
        if event.recv_ts > ts:
            break
        apply_feed_event(feed, event)


def describe_series(info: SeriesInfo) -> str:
    if info.kind == "empty":
        return "库里没有可回放的时序。"
    span = ""
    if info.t_min is not None and info.t_max is not None:
        span = f"，跨度 {(info.t_max - info.t_min) / 3600:.2f} 小时"
    age = "未知" if info.age_s is None else f"{info.age_s:.1f} 秒"
    gap = "未知" if info.median_gap is None else f"{info.median_gap:.2f} 秒"
    lines = [
        f"序列 {info.kind}: {info.rows} 行{span}，最新一条距现在 {age}，同盘中位间隔 {gap}。",
    ]
    if info.can_replay_fills:
        lines.append("成交回放使用决策后 1.2 秒到 2.5 秒内收到的下一张盘口，特征只用当时这一行。")
    else:
        missing = "、".join(info.missing)
        lines.append(
            f"不能用这套序列模拟 1.2 秒成交。缺 {missing}。"
            "不从交易所事后 K 线补这些字段，否则决策会看到当时还没收到的价格。"
        )
    if info.kind == "market_ticks":
        lines.append("当前文件是运行中的 10 秒采样。一秒决策带要等纸盘进程加载记录器之后才会出现。")
    return "\n".join(lines)


def backup_remote_sqlite(host: str, remote_path: str, local_dst: Path) -> Path:
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    remote_tmp = "/tmp/reactive_series_backup.sqlite3"
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f'sqlite3 "{remote_path}" ".backup {remote_tmp}"'],
        check=True,
    )
    subprocess.run(["scp", "-q", f"{host}:{remote_tmp}", str(local_dst)], check=True)
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -f {remote_tmp}"], check=False)
    return local_dst


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Replay the Mac mini received series. No historical klines."
    )
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--sync-ssh", default=None, help="SSH host, usually macmini")
    parser.add_argument(
        "--remote-db",
        default="/Users/elysioneins/preopen-live/data/reactive_paper/reactive_paper.sqlite3",
    )
    args = parser.parse_args()
    db = args.db
    if args.sync_ssh:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        db = Path("data/live_series") / f"reactive-paper-{stamp}.sqlite3"
        backup_remote_sqlite(args.sync_ssh, args.remote_db, db)
        print(f"已从 {args.sync_ssh} 做一致性备份: {db}")
    if db is None:
        raise SystemExit("需要 --db 或 --sync-ssh")
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        info, rows = inspect_series(con, time.time())
        feed_n = len(load_feed(con))
    print(describe_series(info))
    print(f"feed_events {feed_n} 行。")
    if rows:
        last = rows[-1]
        print(
            f"最后一条 {last.symbol} {last.horizon_min}m {last.slug} "
            f"p_model={last.p_model:.4f} bid={last.yes_bid} ask={last.yes_ask}"
        )


if __name__ == "__main__":
    main()
