"""Iso-frequency Pareto replay on the series the Mac mini process stored.

Thresholds are frozen by matching the train-set fill count of the live v3.6
gate. Test PnL does not choose the threshold. Settlement labels are applied
only after the entry exists, when a fill is marked to a win or a loss.

The 10s journal has no book 1.2s later, so that clock fills at the decision
ask plus the train-period median slippage and holds to settlement. The 1s
decision tape, once it covers enough settled windows, walks the first book
received inside the live delay window.
"""

from __future__ import annotations

import argparse
import bisect
import math
import random
import sqlite3
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from predict.strategies.reactive_inplay import polymarket_fee
from scripts.live_series import TapeRow, backup_remote_sqlite, fill_snapshot, load_tape
from scripts.reactive_paper_service import (
    BLACKOUT_HOURS_UTC,
    MAX_EV_THRESHOLD,
    P_MODEL_MIN,
    _calibrate_live_prob,
    taker_threshold,
    walk_asks_usd,
)

BJT = timezone(timedelta(hours=8))
STAKE = 10.0
ASK_LO = 0.25
ASK_HI = 0.75
FILL_LO = 0.22
FILL_HI = 0.78
SLIP_CAP = 1.05
REALIZED_EV_MIN = 0.008
MIN_FILL_USD = 5.0
TARGET_SYMBOLS = ("BTC", "ETH")
KINDS = ("ev", "confidence", "zone", "flow", "micro", "micro_hard", "aligned", "tight")
LABELS = {
    "v36": "v3.6",
    "ev": "边际",
    "confidence": "置信",
    "zone": "贵侧",
    "flow": "订单流",
    "micro": "边际+流",
    "micro_hard": "顺流才做",
    "aligned": "置信且顺流",
    "tight": "窄价差",
}

# The tick query reads only columns written on that row. Settlement and the
# final anchor live on `windows` and must not be joined in here.
MARKET_TICK_SQL = """
SELECT id, ts, slug, symbol, horizon_min, secs_to_end, p_model,
       yes_ask, no_ask, eth_d_slope_5s, btc_tbi_15s, spread_c
FROM market_ticks
WHERE horizon_min = 15 AND symbol IN ('BTC', 'ETH')
ORDER BY ts, id
"""


@dataclass(frozen=True)
class Tick:
    id: int
    ts: float
    slug: str
    symbol: str
    horizon: int
    secs: float
    p_raw: float
    p_gate: float | None
    ask_up: float | None
    ask_down: float | None
    slope: float
    tbi: float
    spread: float
    ret3: float | None
    fee: float
    depth: bool = False
    fill_up: tuple[float, float] | None = None
    fill_down: tuple[float, float] | None = None


@dataclass(frozen=True)
class Entry:
    ts: float
    tick_id: int
    slug: str
    symbol: str
    side: str
    ask: float
    p_side: float
    score: float
    fee: float
    depth: bool
    walk: tuple[float, float] | None


@dataclass(frozen=True)
class Scored:
    name: str
    threshold: float
    signals: int
    n: int
    wins: int
    pnl: float
    capital: float
    stress: float
    hours: float
    by_slug: dict[str, float]
    by_symbol: dict[str, tuple[int, int, float]]

    @property
    def win_rate(self) -> float:
        return self.wins / self.n if self.n else 0.0

    @property
    def roi(self) -> float:
        return self.pnl / self.capital if self.capital else 0.0

    @property
    def stress_roi(self) -> float:
        return self.stress / self.capital if self.capital else 0.0

    @property
    def per_hour(self) -> float:
        return self.n / self.hours if self.hours else 0.0


@dataclass
class WindowTicks:
    slug: str
    symbol: str
    fee: float
    start: float
    ticks: list[Tick]


def _hour(ts: float) -> int:
    return datetime.fromtimestamp(ts, UTC).hour


def _p_up(tick: Tick) -> float | None:
    """Gate probability. `p_gate` is the taker probability the process stored."""
    if tick.p_gate is not None:
        p = float(tick.p_gate)
    else:
        p = float(_calibrate_live_prob(tick.p_raw, tick.horizon))
    if not math.isfinite(p):
        return None
    return p


def _micro(tick: Tick, side: str) -> float:
    sign = 1.0 if side == "UP" else -1.0
    tbi = max(-1.0, min(1.0, tick.tbi))
    slope = max(-1.0, min(1.0, tick.slope / 6.0))
    if tick.symbol == "BTC":
        return sign * tbi
    return sign * (0.5 * slope + 0.5 * tbi)


def score_of(
    kind: str,
    edge: float,
    p_side: float,
    micro: float,
    spread: float,
    ask: float,
) -> float:
    """Fixed scores. Coefficients are not fit on this sample."""
    if kind == "ev":
        return edge
    if kind == "confidence":
        return p_side
    if kind == "zone":
        cheap = max(0.50 - ask, 0.0)
        rich_ev = max(edge - 0.03, 0.0)
        return p_side - cheap - 2.0 * rich_ev
    if kind == "flow":
        return micro
    if kind == "micro":
        return edge + 0.03 * micro
    if kind == "micro_hard":
        return edge
    if kind == "aligned":
        return p_side
    if kind == "tight":
        return edge - max(spread - 0.01, 0.0)
    raise ValueError(kind)


def _in_window(tick: Tick) -> bool:
    inside = 60.0 <= tick.secs <= tick.horizon * 60 - 30.0
    return inside and _hour(tick.ts) not in BLACKOUT_HOURS_UTC


def _v36_choice(tick: Tick) -> tuple[str, float, float, float, tuple[float, float] | None] | None:
    """Live side preference. The preferred side does not fall through."""
    if tick.ask_up is None or tick.ask_down is None:
        return None
    p_up = _p_up(tick)
    if p_up is None:
        return None
    minimum = taker_threshold(tick.symbol, False, 0.012)
    up_ev = p_up - tick.ask_up - float(polymarket_fee(tick.ask_up, tick.fee))
    down_p = 1.0 - p_up
    down_ev = down_p - tick.ask_down - float(polymarket_fee(tick.ask_down, tick.fee))

    def ok(side: str, ev: float, p_side: float, ask: float) -> bool:
        if tick.ret3 is not None:
            if side == "UP" and tick.ret3 < -8.0:
                return False
            if side == "DOWN" and tick.ret3 > 8.0:
                return False
        in_band = ASK_LO <= ask <= ASK_HI
        return minimum <= ev <= MAX_EV_THRESHOLD and p_side >= P_MODEL_MIN and in_band

    if up_ev >= down_ev:
        if not ok("UP", up_ev, p_up, tick.ask_up):
            return None
        return ("UP", tick.ask_up, p_up, up_ev, tick.fill_up)
    if not ok("DOWN", down_ev, down_p, tick.ask_down):
        return None
    return ("DOWN", tick.ask_down, down_p, down_ev, tick.fill_down)


def _score_choice(
    tick: Tick, kind: str, threshold: float
) -> tuple[str, float, float, float, tuple[float, float] | None] | None:
    p_up = _p_up(tick)
    if p_up is None:
        return None
    best: tuple[float, str, float, float, tuple[float, float] | None] | None = None
    for side, ask in (("UP", tick.ask_up), ("DOWN", tick.ask_down)):
        if ask is None or not ASK_LO <= ask <= ASK_HI:
            continue
        p_side = p_up if side == "UP" else 1.0 - p_up
        edge = p_side - ask - float(polymarket_fee(ask, tick.fee))
        micro = _micro(tick, side)
        if kind in {"micro_hard", "aligned"} and micro <= 0.0:
            continue
        score = score_of(kind, edge, p_side, micro, tick.spread, ask)
        if score < threshold:
            continue
        walk = tick.fill_up if side == "UP" else tick.fill_down
        if best is None or score > best[0] or (score == best[0] and side == "UP"):
            best = (score, side, ask, p_side, walk)
    if best is None:
        return None
    score, side, ask, p_side, walk = best
    return side, ask, p_side, score, walk


def first_entry(
    ticks: list[Tick],
    kind: str,
    threshold: float,
    confirm: int = 1,
    max_gap: float = 5.0,
) -> Entry | None:
    """First tick that clears the rule. Later ticks are not consulted."""
    streak_side: str | None = None
    streak = 0
    prev_ts: float | None = None
    for tick in ticks:
        if not _in_window(tick):
            streak_side = None
            streak = 0
            prev_ts = None
            continue
        if kind == "v36":
            choice = _v36_choice(tick)
        else:
            choice = _score_choice(tick, kind, threshold)
        if choice is None:
            streak_side = None
            streak = 0
            prev_ts = None
            continue
        side, ask, p_side, score, walk = choice
        if confirm <= 1:
            return _entry(tick, side, ask, p_side, score, walk)
        if prev_ts is not None and tick.ts - prev_ts > max_gap:
            streak_side = None
            streak = 0
        if side == streak_side:
            streak += 1
        else:
            streak_side = side
            streak = 1
        prev_ts = tick.ts
        if streak >= confirm:
            return _entry(tick, side, ask, p_side, score, walk)
    return None


def _entry(
    tick: Tick,
    side: str,
    ask: float,
    p_side: float,
    score: float,
    walk: tuple[float, float] | None,
) -> Entry:
    return Entry(
        tick.ts,
        tick.id,
        tick.slug,
        tick.symbol,
        side,
        ask,
        p_side,
        score,
        tick.fee,
        tick.depth,
        walk,
    )


def _accept_walk(book: TapeRow, side: str, ask: float, fee: float) -> tuple[float, float] | None:
    """Live fill guards: depth, band, +1.05c slip cap, realized EV >= 0.8c."""
    vwap, _shares, spent = walk_asks_usd(list(book.book(side)), STAKE)
    if vwap is None or spent < MIN_FILL_USD or not FILL_LO <= vwap <= FILL_HI:
        return None
    if (vwap - ask) * 100.0 > SLIP_CAP:
        return None
    if book.taker_p is not None and math.isfinite(book.taker_p):
        p_up = float(book.taker_p)
    else:
        p_up = float(_calibrate_live_prob(book.p_model, book.horizon_min))
    if not math.isfinite(p_up):
        return None
    p_side = p_up if side == "UP" else 1.0 - p_up
    cost_px = vwap + float(polymarket_fee(vwap, fee))
    if p_side - cost_px < REALIZED_EV_MIN:
        return None
    return float(vwap), float(spent)


def delayed_walk(rows: list[TapeRow], tick: Tick, side: str) -> tuple[float, float] | None:
    """Walk the first same-slug book inside the live 1.2s–2.5s window."""
    signal = next((row for row in rows if row.id == tick.id), None)
    if signal is None:
        return None
    ask = tick.ask_up if side == "UP" else tick.ask_down
    if ask is None:
        return None
    start = bisect.bisect_left(rows, signal.ts, key=lambda row: row.ts)
    book = fill_snapshot(rows[start:], signal)
    if book is None:
        return None
    return _accept_walk(book, side, ask, tick.fee)


def with_walks(ticks: list[Tick], rows: list[TapeRow]) -> list[Tick]:
    by_id = {row.id: row for row in rows}
    out = []
    for tick in ticks:
        signal = by_id.get(tick.id)
        if signal is None:
            out.append(replace(tick, depth=True, fill_up=None, fill_down=None))
            continue
        start = bisect.bisect_left(rows, signal.ts, key=lambda row: row.ts)
        book = fill_snapshot(rows[start:], signal)
        fill_up = None
        fill_down = None
        if book is not None and tick.ask_up is not None:
            fill_up = _accept_walk(book, "UP", tick.ask_up, tick.fee)
        if book is not None and tick.ask_down is not None:
            fill_down = _accept_walk(book, "DOWN", tick.ask_down, tick.fee)
        out.append(replace(tick, depth=True, fill_up=fill_up, fill_down=fill_down))
    return out


def execution(entry: Entry, slip: float, extra: float = 0.0) -> tuple[float, float] | None:
    """Fill price and dollars spent. A missing depth book is not replaced by the ask."""
    if entry.depth:
        if entry.walk is None:
            return None
        px = entry.walk[0] + extra
        spent = entry.walk[1]
    else:
        px = entry.ask + slip + extra
        spent = STAKE
    if spent <= 0.0 or not FILL_LO <= px <= FILL_HI:
        return None
    return px, spent


def hold_pnl(px: float, spent: float, fee: float, side: str, up_won: int) -> float | None:
    cost_px = px + float(polymarket_fee(px, fee))
    if cost_px <= 0.0:
        return None
    shares = spent / cost_px
    won = (side == "UP") == bool(up_won)
    return shares * float(won) - spent


def _hours(windows: list[WindowTicks]) -> float:
    if len(windows) < 2:
        return 0.0
    starts = [window.start for window in windows]
    return max((max(starts) - min(starts)) / 3600.0, 1e-6)


def evaluate(
    name: str,
    threshold: float,
    windows: list[WindowTicks],
    chosen: list[tuple[str, Entry | None]],
    labels: dict[str, int],
    slip: float,
    hours: float,
) -> Scored:
    picked = dict(chosen)
    by_slug: dict[str, float] = {}
    by_symbol: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    signals = wins = n = 0
    pnl = capital = stress = 0.0
    for window in windows:
        entry = picked.get(window.slug)
        if entry is None:
            by_slug[window.slug] = 0.0
            continue
        signals += 1
        quote = execution(entry, slip)
        label = labels.get(window.slug)
        if quote is None or label is None:
            by_slug[window.slug] = 0.0
            continue
        px, spent = quote
        net = hold_pnl(px, spent, entry.fee, entry.side, label)
        if net is None:
            by_slug[window.slug] = 0.0
            continue
        worse = execution(entry, slip, 0.01)
        stress_net = None
        if worse is not None:
            stress_net = hold_pnl(worse[0], worse[1], entry.fee, entry.side, label)
        by_slug[window.slug] = net
        pnl += net
        capital += spent
        stress += 0.0 if stress_net is None else stress_net
        wins += int(net > 0.0)
        n += 1
        bucket = by_symbol[window.symbol]
        bucket[0] += 1
        bucket[1] += int(net > 0.0)
        bucket[2] += net
    packed = {sym: (int(vals[0]), int(vals[1]), vals[2]) for sym, vals in by_symbol.items()}
    return Scored(name, threshold, signals, n, wins, pnl, capital, stress, hours, by_slug, packed)


def entries_for(
    windows: list[WindowTicks],
    kind: str,
    threshold: float,
    confirm: int,
) -> list[tuple[str, Entry | None]]:
    out = []
    for window in windows:
        out.append((window.slug, first_entry(window.ticks, kind, threshold, confirm)))
    return out


def _grid(kind: str) -> list[float]:
    if kind in {"confidence", "aligned"}:
        return [i / 100 for i in range(40, 91)]
    if kind == "zone":
        return [i / 100 for i in range(20, 91)]
    if kind == "flow":
        return [i / 50 for i in range(-10, 51)]
    return [i / 200 for i in range(-10, 41)]


def match_threshold(
    windows: list[WindowTicks],
    kind: str,
    target: int,
    slip: float,
    confirm: int,
) -> tuple[float, int]:
    """Closest fill count to `target`. Ties keep the higher threshold."""
    best_th = _grid(kind)[0]
    best_n = 0
    best_gap = 10**9
    for threshold in _grid(kind):
        count = 0
        for window in windows:
            entry = first_entry(window.ticks, kind, threshold, confirm)
            if entry is not None and execution(entry, slip) is not None:
                count += 1
        gap = abs(count - target)
        if gap < best_gap or (gap == best_gap and threshold > best_th):
            best_gap = gap
            best_th = threshold
            best_n = count
    return best_th, best_n


def boot_diff(
    base: dict[str, float],
    alt: dict[str, float],
    slugs: list[str],
    draws: int = 2000,
) -> tuple[float, float]:
    """95% interval of the mean per-window PnL difference. Windows are resampled."""
    if not slugs:
        return 0.0, 0.0
    rng = random.Random(20261128)
    means = []
    n = len(slugs)
    for _ in range(draws):
        total = 0.0
        for _i in range(n):
            slug = slugs[rng.randrange(n)]
            total += alt.get(slug, 0.0) - base.get(slug, 0.0)
        means.append(total / n)
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def _nondominated(rows: list[Scored]) -> list[Scored]:
    keep = []
    for row in rows:
        beaten = False
        for other in rows:
            if other is row:
                continue
            if other.win_rate >= row.win_rate and other.roi >= row.roi and (
                other.win_rate > row.win_rate or other.roi > row.roi
            ):
                beaten = True
                break
        if not beaten:
            keep.append(row)
    return keep


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _settled_meta(con: sqlite3.Connection) -> dict[str, tuple[str, float, float, int]]:
    meta: dict[str, tuple[str, float, float, int]] = {}
    if not _has_table(con, "windows"):
        return meta
    for slug, symbol, start, fee, up_won in con.execute(
        """
        SELECT slug, symbol, start_epoch, taker_fee_rate, up_won
        FROM windows
        WHERE up_won IS NOT NULL AND horizon_min = 15 AND symbol IN ('BTC', 'ETH')
        """
    ):
        meta[str(slug)] = (str(symbol), float(start), float(fee or 0.0), int(up_won))
    return meta


def _tick_from_market(row: tuple, fee: float) -> Tick:
    return Tick(
        id=int(row[0]),
        ts=float(row[1]),
        slug=str(row[2]),
        symbol=str(row[3]),
        horizon=int(row[4]),
        secs=float(row[5]),
        p_raw=float(row[6]),
        p_gate=None,
        ask_up=None if row[7] is None else float(row[7]),
        ask_down=None if row[8] is None else float(row[8]),
        slope=float(row[9] or 0.0),
        tbi=float(row[10] or 0.0),
        spread=float(row[11] or 0.0) / 100.0,
        ret3=None,
        fee=fee,
    )


def _tick_from_tape(row: TapeRow, fee: float) -> Tick:
    spread = 0.0
    if row.yes_bid is not None and row.yes_ask is not None:
        spread = float(row.yes_ask) - float(row.yes_bid)
    return Tick(
        id=row.id,
        ts=row.ts,
        slug=row.slug,
        symbol=row.symbol,
        horizon=row.horizon_min,
        secs=row.secs_to_end,
        p_raw=row.p_model,
        p_gate=row.taker_p,
        ask_up=None if row.yes_ask is None else float(row.yes_ask),
        ask_down=None if row.no_ask is None else float(row.no_ask),
        slope=float(row.eth_d_slope_5s or 0.0),
        tbi=float(row.btc_tbi_15s or 0.0),
        spread=spread,
        ret3=row.ret3_bps,
        fee=float(row.fee_rate if row.fee_rate is not None else fee),
    )


def _windows_from(
    grouped: dict[str, list[Tick]],
    meta: dict[str, tuple[str, float, float, int]],
) -> tuple[list[WindowTicks], dict[str, int]]:
    labels = {slug: item[3] for slug, item in meta.items()}
    windows = []
    for slug, ticks in grouped.items():
        if slug not in meta or not ticks:
            continue
        symbol, start, fee, _up = meta[slug]
        ticks.sort(key=lambda tick: (tick.ts, tick.id))
        windows.append(WindowTicks(slug, symbol, fee, start, ticks))
    windows.sort(key=lambda window: (window.start, window.slug))
    return windows, labels


def load_market_windows(con: sqlite3.Connection) -> tuple[list[WindowTicks], dict[str, int]]:
    meta = _settled_meta(con)
    grouped: dict[str, list[Tick]] = defaultdict(list)
    if meta and _has_table(con, "market_ticks"):
        for row in con.execute(MARKET_TICK_SQL):
            slug = str(row[2])
            if slug not in meta:
                continue
            grouped[slug].append(_tick_from_market(row, meta[slug][2]))
    return _windows_from(grouped, meta)


def load_tape_windows(con: sqlite3.Connection) -> tuple[list[WindowTicks], str]:
    if not _has_table(con, "decision_tape"):
        return [], "这个库还没有一秒决策带。"
    meta = _settled_meta(con)
    rows = [
        row
        for row in load_tape(con)
        if row.horizon_min == 15 and row.symbol in TARGET_SYMBOLS and row.slug in meta
    ]
    if not rows:
        return [], "一秒决策带里没有已结算的 15 分钟窗口。"
    gaps = []
    by_slug_ts: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_slug_ts[row.slug].append(row.ts)
    for stamps in by_slug_ts.values():
        stamps.sort()
        gaps.extend(b - a for a, b in zip(stamps, stamps[1:], strict=False) if b > a)
    gap = statistics.median(gaps) if gaps else None
    span_h = (rows[-1].ts - rows[0].ts) / 3600.0
    has_depth = any(row.yes_asks or row.no_asks for row in rows)
    note = (
        f"一秒决策带 {len(rows)} 行，跨度 {span_h:.2f} 小时，"
        f"中位间隔 {gap if gap is not None else float('nan'):.2f} 秒，"
        f"已结算 15 分钟窗口 {len(by_slug_ts)} 个。"
    )
    if len(by_slug_ts) < 20 or gap is None or gap > 1.5 or not has_depth:
        return [], note + " 还不能做 1.2 秒深度成交的前沿。"
    grouped: dict[str, list[TapeRow]] = defaultdict(list)
    for row in rows:
        grouped[row.slug].append(row)
    tick_groups: dict[str, list[Tick]] = {}
    for slug, slug_rows in grouped.items():
        fee = meta[slug][2]
        ticks = with_walks([_tick_from_tape(row, fee) for row in slug_rows], slug_rows)
        tick_groups[slug] = ticks
    windows, _labels = _windows_from(tick_groups, meta)
    return windows, note


def train_slip(con: sqlite3.Connection, split_ts: float) -> float:
    if not _has_table(con, "taker_trades"):
        return 0.0
    rows = con.execute(
        """
        SELECT fill_px_1200ms - ask_t0
        FROM taker_trades
        WHERE settled = 1 AND trigger_ts < ?
          AND fill_px_1200ms IS NOT NULL AND ask_t0 IS NOT NULL
        """,
        (split_ts,),
    ).fetchall()
    if not rows:
        return 0.0
    values = sorted(float(row[0]) for row in rows)
    return values[len(values) // 2]


def live_reference(
    con: sqlite3.Connection, slugs: set[str]
) -> tuple[int, int, float, float, float]:
    if not _has_table(con, "taker_trades") or not slugs:
        return 0, 0, 0.0, 0.0, 0.0
    n = wins = 0
    dyn = hold = 0.0
    seen: set[str] = set()
    for slug, hold_pnl_usd, exit_pnl in con.execute(
        "SELECT slug, hold_pnl_usd, exit_pnl_usd FROM taker_trades WHERE settled = 1"
    ):
        if str(slug) not in slugs:
            continue
        net = exit_pnl if exit_pnl is not None else hold_pnl_usd
        if net is None:
            continue
        n += 1
        seen.add(str(slug))
        dyn += float(net)
        hold += float(hold_pnl_usd or 0.0)
        wins += int(float(net) > 0.0)
    return n, len(seen), (wins / n if n else 0.0), dyn, hold


def split_windows(windows: list[WindowTicks]) -> tuple[list[WindowTicks], list[WindowTicks], float]:
    split_ts = windows[len(windows) // 2].start
    train = [window for window in windows if window.start < split_ts]
    test = [window for window in windows if window.start >= split_ts]
    return train, test, split_ts


def _coverage(windows: list[WindowTicks]) -> str:
    rows = [tick for window in windows for tick in window.ticks if _in_window(tick)]
    if not rows:
        return "进场窗里没有行情行。"
    n = len(rows)
    tbi = sum(abs(tick.tbi) > 1e-12 for tick in rows) / n
    slope = sum(abs(tick.slope) > 1e-12 for tick in rows) / n
    wide = sum(tick.spread > 0.01 for tick in rows) / n
    ret3 = sum(tick.ret3 is not None for tick in rows) / n
    return (
        f"进场窗 {n} 行：tbi 非零 {tbi:.0%}，斜率非零 {slope:.0%}，"
        f"价差大于 1 美分 {wide:.0%}，ret3 有值 {ret3:.0%}。"
    )


def _fmt(row: Scored, band: bool) -> str:
    gate = "p≥0.62" if row.name == "v36" else f"{row.threshold:.3f}"
    count = f"{row.n}笔" if row.signals == row.n else f"{row.n}笔/{row.signals}信号"
    parts = []
    for sym in TARGET_SYMBOLS:
        n, wins, pnl = row.by_symbol.get(sym, (0, 0, 0.0))
        if n:
            parts.append(f"{sym} {n}笔 {wins / n:.0%} {pnl:+.1f}")
    mark = "  出手率贴近" if band and row.name != "v36" else ""
    joined = "  ".join(parts)
    return (
        f"{LABELS[row.name]}  门槛 {gate}  {count}  {row.per_hour:.2f}/时  "
        f"胜率 {row.win_rate:.1%}  收益率 {row.roi:+.1%}  收益 {row.pnl:+.2f}  "
        f"滑+1分 {row.stress_roi:+.1%}  {joined}{mark}"
    )


def _when(ts: float) -> str:
    return datetime.fromtimestamp(ts, BJT).strftime("%m-%d %H:%M")


def render_clock(
    heading: str,
    premise: list[str],
    train: list[WindowTicks],
    test: list[WindowTicks],
    labels: dict[str, int],
    slip: float,
    confirm: int,
    live_line: str,
) -> list[str]:
    train_hours = _hours(train)
    test_hours = _hours(test)
    base_train = entries_for(train, "v36", 0.0, confirm)
    target = sum(
        entry is not None and execution(entry, slip) is not None for _, entry in base_train
    )
    frozen: dict[str, float] = {}
    matched: dict[str, int] = {}
    if target > 0:
        for kind in KINDS:
            frozen[kind], matched[kind] = match_threshold(train, kind, target, slip, confirm)

    def pack(kind: str, threshold: float, subset: list[WindowTicks], hours: float) -> Scored:
        chosen = entries_for(subset, kind, threshold, confirm)
        return evaluate(kind, threshold, subset, chosen, labels, slip, hours)

    lines = [heading, *premise, _coverage(train + test), live_line, ""]
    if target <= 0:
        lines.append("训练段 v3.6 没有成交，不能在保持出手率的前提下对齐其他规则。")
        row = pack("v36", P_MODEL_MIN, test, test_hours)
        lines.append("检验段 " + _fmt(row, False))
        return lines

    train_rows = [pack("v36", P_MODEL_MIN, train, train_hours)]
    test_rows = [pack("v36", P_MODEL_MIN, test, test_hours)]
    for kind in KINDS:
        train_rows.append(pack(kind, frozen[kind], train, train_hours))
        test_rows.append(pack(kind, frozen[kind], test, test_hours))
    base_test = test_rows[0]
    slugs = [window.slug for window in test]

    def on_band(row: Scored, base_n: int) -> bool:
        if base_n <= 0:
            return False
        return 0.8 <= row.n / base_n <= 1.2

    lines.append(
        f"训练段 v3.6 成交 {target} 笔。其他规则的门槛只贴近这个次数，"
        "同一差距取更高的门槛。下面检验段的收益不参与选择。"
    )
    lines.append("")
    lines.append("检验段")
    band_rows = []
    for row in test_rows:
        near = on_band(row, base_test.n)
        lines.append(_fmt(row, near))
        if near:
            band_rows.append(row)
    frontier = _nondominated(band_rows)
    lines.append("")
    lines.append(
        "检验段帕累托点：出手率在 v3.6 的 80%–120%，胜率和收益率没有被带内另一点同时超过。"
    )
    lines.append("这是这一段样本的描述。区间不含 0 也不作为上线依据。")
    if not frontier:
        lines.append("  没有同时贴近出手率的点。")
    late_cut = test[len(test) // 2].start if len(test) >= 4 else None
    late = [window for window in test if late_cut is not None and window.start >= late_cut]
    late_hours = _hours(late)
    for row in frontier:
        late_txt = ""
        if late:
            late_row = pack(row.name, row.threshold, late, late_hours)
            late_txt = (
                f"  检验后半({_when(late_cut if late_cut is not None else 0)}起) {late_row.n}笔 "
                f"胜率 {late_row.win_rate:.1%} 收益率 {late_row.roi:+.1%} 收益 {late_row.pnl:+.2f}"
            )
        if row.name == "v36":
            lines.append(f"  {_fmt(row, False)}{late_txt}")
            continue
        low, high = boot_diff(base_test.by_slug, row.by_slug, slugs)
        lines.append(
            f"  {_fmt(row, False)}  相对 v3.6 每窗收益差 [{low:+.3f}, {high:+.3f}]{late_txt}"
        )
    lines.append("")
    lines.append("训练段对照，只用于对齐出手率。星号是训练段带内不被同时超过的点。")
    train_band = [row for row in train_rows if on_band(row, target)]
    train_front = {row.name for row in _nondominated(train_band)}
    for row in train_rows:
        gap = ""
        if row.name != "v36":
            got = matched[row.name]
            if target and abs(got - target) / target > 0.15:
                gap = f"  出手率没对齐（训练成交 {got}，目标 {target}）"
        star = "  *" if row.name in train_front else ""
        lines.append(f"  {_fmt(row, on_band(row, target))}{star}{gap}")
    lines.append("")
    lines.append("边际规则在检验段的曲线。星号是离冻结门槛最近的一档，不是另选的最优点。")
    lines.append(f"{'门槛':>8}{'笔数':>6}{'笔/时':>8}{'胜率':>8}{'收益率':>9}{'收益':>9}")
    curve = [i / 100 for i in range(-2, 9)]
    nearest = min(curve, key=lambda threshold: (abs(threshold - frozen["ev"]), -threshold))
    for threshold in curve:
        row = pack("ev", threshold, test, test_hours)
        mark = " *" if threshold == nearest else ""
        lines.append(
            f"{threshold:8.2f}{row.n:6d}{row.per_hour:8.2f}{row.win_rate:8.1%}"
            f"{row.roi:9.1%}{row.pnl:+9.2f}{mark}"
        )
    return lines


def run_split(con: sqlite3.Connection) -> str:
    market, labels = load_market_windows(con)
    tape, tape_note = load_tape_windows(con)
    blocks: list[str] = []
    if tape:
        train, test, _split_ts = split_windows(tape)
        if not train or not test:
            blocks.append(tape_note + " 切分后训练或检验为空。")
        else:
            live_n, live_slugs, live_wr, live_dyn, live_hold = live_reference(
                con, {window.slug for window in test}
            )
            live_line = (
                f"同一检验窗口的真实纸盘 {live_n} 笔 / {live_slugs} 个窗口，"
                f"动态胜率 {live_wr:.1%}，动态收益 {live_dyn:+.2f}，持有收益 {live_hold:+.2f}。"
            )
            premise = [
                tape_note,
                (
                    f"切分 {_when(test[0].start)} 北京时间。"
                    f"训练 {len(train)} 窗 / {_hours(train):.1f} 小时"
                    f"（{_when(train[0].start)}–{_when(train[-1].start)}），"
                    f"检验 {len(test)} 窗 / {_hours(test):.1f} 小时"
                    f"（{_when(test[0].start)}–{_when(test[-1].start)}）。"
                ),
                "成交走信号后 1.2 到 2.5 秒内的第一张同盘深度，持有到结算。",
                "套用实盘 +1.05 美分滑点上限和 0.8 美分实现边际。没有深度的信号不成交。",
                "v3.6 使用这一行写下的 ret3。所有规则都要连续两拍同一方向，间隔不超过 5 秒。",
                "不在这根时钟上模拟动态平仓。动态平仓要用当时的买盘逐拍判断，这里只评进场。",
            ]
            blocks.append(
                "\n".join(
                    render_clock(
                        "主回放：一秒决策带，1.2 秒深度成交",
                        premise,
                        train,
                        test,
                        labels,
                        0.0,
                        2,
                        live_line,
                    )
                )
            )
    market_heading = "长样本：10 秒采样，决策卖价加训练段滑点" if tape else "主回放：10 秒采样"
    if len(market) < 20:
        blocks.append(f"已结算且有行情的 15 分钟窗口只有 {len(market)} 个，不够做走步前沿。")
    else:
        train, test, split_ts = split_windows(market)
        if not train or not test:
            blocks.append("10 秒采样切分后训练或检验为空。")
            if not tape:
                blocks.append(tape_note)
            return "\n\n".join(blocks)
        slip = train_slip(con, split_ts)
        live_n, live_slugs, live_wr, live_dyn, live_hold = live_reference(
            con, {window.slug for window in test}
        )
        live_line = (
            f"同一检验窗口的真实纸盘 {live_n} 笔 / {live_slugs} 个窗口，"
            f"动态胜率 {live_wr:.1%}，动态收益 {live_dyn:+.2f}，持有收益 {live_hold:+.2f}。"
            "纸盘含动态平仓和再进场，和下面的持有到结算不是同一成交。"
        )
        premise = [
            (
                f"{len(market)} 个已结算 15 分钟窗口。切分 {_when(split_ts)} 北京时间。"
                f"训练 {len(train)} 窗 / {_hours(train):.1f} 小时"
                f"（{_when(train[0].start)}–{_when(train[-1].start)}），"
                f"检验 {len(test)} 窗 / {_hours(test):.1f} 小时"
                f"（{_when(test[0].start)}–{_when(test[-1].start)}）。"
            ),
            (
                f"成交价 = 决策瞬间的卖价 + 训练段纸盘中位滑点 {slip * 100:+.2f} 美分，持有到结算。"
                "不用 10 秒后的下一笔当 1.2 秒盘口。"
            ),
            "这根时钟没有 ret3，也没有连续两拍确认，所以 v3.6 比实盘松。每个窗口只记第一笔。",
            "规则共用进场窗、0.25–0.75 卖价和 UTC 2–3 点黑名单。差别只在排序。",
            "贵侧 = 方向概率 − 低于 0.50 的卖价 − 2×超出 3 美分的边际。",
            "订单流 = 当时的 tbi / ETH 斜率。",
            "系数事先固定。门槛只按训练段出手次数对齐。",
        ]
        blocks.append(
            "\n".join(
                render_clock(
                    market_heading,
                    premise,
                    train,
                    test,
                    labels,
                    slip,
                    1,
                    live_line,
                )
            )
        )
    if not tape:
        blocks.append(tape_note)
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Iso-frequency replay of the Mac mini received series"
    )
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--sync-ssh", default=None)
    parser.add_argument(
        "--remote-db",
        default="/Users/elysioneins/preopen-live/data/reactive_paper/reactive_paper.sqlite3",
    )
    args = parser.parse_args()
    db = args.db
    if args.sync_ssh:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        db = Path("data/live_series") / f"pareto-{stamp}.sqlite3"
        backup_remote_sqlite(args.sync_ssh, args.remote_db, db)
        print(f"一致性备份 {db}")
    if db is None:
        raise SystemExit("需要 --db 或 --sync-ssh")
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        print(run_split(con))


if __name__ == "__main__":
    main()
