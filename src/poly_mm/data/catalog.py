"""Native NautilusTrader 2.0 Parquet data catalog wrapper for Polymarket windows & tape."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from nautilus_trader.config import DataCatalogConfig
from nautilus_trader.model import (
    BinaryOption,
    CurrencyPair,
    NautilusDataType,
    QuoteTick,
)
from nautilus_trader.persistence import ParquetDataCatalog

from poly_mm.backtest import (
    NS_PER_MS,
    NS_PER_SEC,
    MarketRegime,
    MarketWindow,
    _make_binary_option,
    _make_spot_instrument,
    _poly_quote,
    _spot_quote,
)
from poly_mm.db import connect as pg_connect

_OUTCOME_SUFFIX_RE = re.compile(r"[-_](?:up|dn|down|yes|no)$", re.IGNORECASE)
_DEFAULT_L1_SIZE: float = 100.0
_MAX_CAUSAL_OPEN_LAG_MS: int = 5_000


@dataclass(frozen=True, slots=True)
class CatalogWriteStats:
    """Summary of a batch write into :class:`PolymarketParquetCatalog`."""

    catalog_path: str
    windows_written: int
    instruments_written: int
    quotes_written: int
    instrument_ids: tuple[str, ...]
    files_written: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CatalogIngestSummary:
    """Summary of ingesting PG ``market_tape`` rows into :class:`PolymarketParquetCatalog`."""

    pg_dsn: str
    catalog_path: str
    symbol: str
    interval_mins: int
    rows_read: int
    windows_ingested: int
    instruments_written: int
    quotes_written: int
    condition_ids: tuple[str, ...]
    instrument_ids: tuple[str, ...]


def _dedupe_and_sort_quotes(ticks: Sequence[QuoteTick]) -> list[QuoteTick]:
    """Deduplicate quotes by ``ts_init`` (keeping last seen) and sort ascending by ``ts_init``."""
    by_ts: dict[int, QuoteTick] = {}
    for tick in ticks:
        by_ts[tick.ts_init] = tick
    return [by_ts[ts] for ts in sorted(by_ts)]


def _normalize_winner(raw: Any) -> str | None:
    """Normalize PG / metadata winner string to ``'Up'``, ``'Down'``, ``'Tie'``, or ``None``."""
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in {"up", "yes"}:
        return "Up"
    if val in {"down", "dn", "no"}:
        return "Down"
    if val == "tie":
        return "Tie"
    return None


def _positive_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f > 0.0 else None


def _extract_spot_mid(row: Any, clean_symbol: str) -> float | None:
    """Extract the best available positive spot mid price for ``clean_symbol``."""
    if clean_symbol == "ETH":
        eth_mid = _positive_float(row["eth_mid"])
        if eth_mid is not None:
            return eth_mid
    return _positive_float(row["btc_mid"])


def _build_poly_quote_from_pair(
    inst_id: Any,
    bid: float | None,
    ask: float | None,
    ts_ns: int,
    *,
    bid_size: float | None = None,
    ask_size: float | None = None,
    default_size: float = _DEFAULT_L1_SIZE,
) -> QuoteTick | None:
    """Convert nullable PG bid/ask prices & L1 sizes into a Polymarket :class:`QuoteTick`."""
    valid_bid = _positive_float(bid)
    valid_ask = _positive_float(ask)
    if valid_bid is None and valid_ask is None:
        return None
    if valid_bid is None and valid_ask is not None:
        valid_bid = max(0.01, round(valid_ask - 0.01, 4))
    elif valid_ask is None and valid_bid is not None:
        valid_ask = min(0.99, round(valid_bid + 0.01, 4))
    assert valid_bid is not None and valid_ask is not None
    eff_bid_sz = _positive_float(bid_size)
    eff_ask_sz = _positive_float(ask_size)
    return _poly_quote(
        inst_id,
        valid_bid,
        valid_ask,
        ts_ns,
        size=default_size,
        bid_size=eff_bid_sz,
        ask_size=eff_ask_sz,
    )


def _with_window_metadata(inst: BinaryOption, window: MarketWindow) -> BinaryOption:
    """Return a BinaryOption preserving ``inst`` identity plus window metadata in ``info``."""
    merged_info: dict[str, Any] = dict(inst.info or {})
    merged_info.setdefault("condition_id", window.condition_id)
    if window.winner is not None:
        merged_info["winner"] = window.winner
    if window.spot_open > 0.0:
        merged_info["spot_open"] = float(window.spot_open)
    if window.spot_close > 0.0:
        merged_info["spot_close"] = float(window.spot_close)
    if window.regime:
        merged_info["regime"] = window.regime

    if merged_info == dict(inst.info or {}):
        return inst

    return BinaryOption(
        instrument_id=inst.id,
        raw_symbol=inst.raw_symbol,
        asset_class=inst.asset_class,
        currency=inst.quote_currency,
        activation_ns=int(inst.activation_ns),
        expiration_ns=int(inst.expiration_ns),
        price_precision=int(inst.price_precision),
        size_precision=int(inst.size_precision),
        price_increment=inst.price_increment,
        size_increment=inst.size_increment,
        ts_event=int(inst.ts_event),
        ts_init=int(inst.ts_init),
        outcome=inst.outcome,
        description=inst.description,
        info=merged_info,
    )


def _condition_key_from_binary(inst: BinaryOption) -> str:
    """Extract a canonical condition identifier from a BinaryOption instrument."""
    info = inst.info or {}
    cid = info.get("condition_id")
    if isinstance(cid, str) and cid.strip():
        return cid.strip()
    raw = str(inst.raw_symbol)
    stripped = _OUTCOME_SUFFIX_RE.sub("", raw)
    if stripped:
        return stripped
    return f"cat-{inst.activation_ns}-{inst.expiration_ns}"


def _is_up_outcome(inst: BinaryOption) -> bool:
    outcome = (getattr(inst, "outcome", None) or "").strip().lower()
    if outcome in {"up", "yes"}:
        return True
    if outcome in {"down", "dn", "no"}:
        return False
    raw = str(inst.raw_symbol).lower()
    return raw.endswith("-up") or raw.endswith("_up")


def _load_window_results_map(
    conn: psycopg.Connection,
    *,
    clean_symbol: str,
    interval_mins: int,
    strategy_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load best available ``window_results`` metadata keyed by ``condition_id``."""
    rows = conn.execute(
        """
        SELECT condition_id, winner, spot_open, spot_close, strategy_id, mode
        FROM window_results
        WHERE UPPER(symbol) = %s AND interval_mins = %s
        """,
        (clean_symbol, int(interval_mins)),
    ).fetchall()

    best: dict[str, tuple[tuple[int, int, int, int], dict[str, Any]]] = {}
    for row in rows:
        row_map = row if isinstance(row, dict) else dict(row)
        cid = str(row_map["condition_id"])
        winner = _normalize_winner(row_map["winner"])
        spot_open = _positive_float(row_map["spot_open"])
        spot_close = _positive_float(row_map["spot_close"])
        row_sid = str(row_map["strategy_id"] or "")
        row_mode = str(row_map["mode"] or "").upper()

        score = (
            1 if (strategy_id is not None and row_sid == strategy_id) else 0,
            1 if winner is not None else 0,
            1 if row_mode == "LIVE" else 0,
            (1 if spot_open is not None else 0) + (1 if spot_close is not None else 0),
        )
        prev = best.get(cid)
        if prev is None or score >= prev[0]:
            best[cid] = (
                score,
                {
                    "winner": winner,
                    "spot_open": spot_open,
                    "spot_close": spot_close,
                },
            )
    return {cid: payload for cid, (_, payload) in best.items()}


def _load_pg_tape_windows_with_stats(
    dsn: str | None = None,
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
    strategy_id: str | None = None,
    limit_windows: int | None = None,
    condition_ids: Sequence[str] | None = None,
    default_l1_size: float = _DEFAULT_L1_SIZE,
    anchor_spot_open_tick: bool = False,
) -> tuple[list[MarketWindow], int]:
    """Load deduplicated ``MarketWindow`` objects and raw rows-used count from the PG tape."""
    clean_symbol = symbol.strip().upper().removesuffix("USDT")
    if limit_windows is not None and limit_windows <= 0:
        return [], 0

    conn = pg_connect(dsn)
    conn.row_factory = psycopg.rows.dict_row
    try:
        select_cols = [
            "ts_ms",
            "strategy_id",
            "symbol",
            "interval_mins",
            "condition_id",
            "window_start_sec",
            "window_end_sec",
            "btc_mid",
            "eth_mid",
            "spot_open",
            "up_bid",
            "up_ask",
            "dn_bid",
            "dn_ask",
            "up_bid_sz",
            "up_ask_sz",
            "dn_bid_sz",
            "dn_ask_sz",
        ]
        query = (
            f"SELECT {', '.join(select_cols)} FROM market_tape "
            "WHERE UPPER(symbol) = %s AND interval_mins = %s"
        )
        params: list[Any] = [clean_symbol, int(interval_mins)]
        if strategy_id is not None:
            query += " AND strategy_id = %s"
            params.append(strategy_id)
        if condition_ids is not None:
            cid_list = [str(c) for c in condition_ids if str(c)]
            if not cid_list:
                return [], 0
            query += " AND condition_id = ANY(%s)"
            params.append(cid_list)
        query += " ORDER BY window_start_sec ASC, condition_id ASC, ts_ms ASC, id ASC"

        rows = conn.execute(query, params).fetchall()
        wr_map = _load_window_results_map(
            conn,
            clean_symbol=clean_symbol,
            interval_mins=int(interval_mins),
            strategy_id=strategy_id,
        )
    finally:
        conn.close()

    if not rows:
        return [], 0

    # Group by (condition_id) -> (stream_strategy_id) so duplicate multi-strategy recordings
    # are deduplicated cleanly by picking the richest stream for each condition_id.
    by_cond_stream: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cid = str(row["condition_id"])
        sid = str(row["strategy_id"] or "")
        by_cond_stream[cid][sid].append(row)

    selected_windows: list[tuple[int, str, int, list[Any]]] = []
    for cid, stream_map in by_cond_stream.items():
        best_sid: str | None = None
        best_score: tuple[int, int, int, int, str] | None = None
        best_rows: list[Any] = []

        for sid, s_rows in stream_map.items():
            # Deduplicate identical ts_ms within one stream (keep latest row at ts_ms)
            dedup_by_ts: dict[int, Any] = {}
            for r in s_rows:
                dedup_by_ts[int(r["ts_ms"])] = r
            ordered_rows = [dedup_by_ts[ts] for ts in sorted(dedup_by_ts)]

            both_books_cnt = sum(
                1
                for r in ordered_rows
                if (_positive_float(r["up_bid"]) or _positive_float(r["up_ask"]))
                and (_positive_float(r["dn_bid"]) or _positive_float(r["dn_ask"]))
            )
            spot_cnt = sum(
                1 for r in ordered_rows if _extract_spot_mid(r, clean_symbol) is not None
            )
            size_cnt = sum(
                1
                for r in ordered_rows
                if _positive_float(r["up_ask_sz"]) is not None
                or _positive_float(r["dn_ask_sz"]) is not None
            )
            score = (
                both_books_cnt,
                len(ordered_rows),
                spot_cnt,
                size_cnt,
                sid,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_sid = sid
                best_rows = ordered_rows

        if not best_rows or best_sid is None:
            continue
        start_sec = int(best_rows[0]["window_start_sec"])
        end_sec = int(best_rows[0]["window_end_sec"])
        selected_windows.append((start_sec, cid, end_sec, best_rows))

    selected_windows.sort(key=lambda item: (item[0], item[1]))
    if limit_windows is not None:
        selected_windows = selected_windows[:limit_windows]

    spot_inst = _make_spot_instrument(clean_symbol)
    windows: list[MarketWindow] = []
    rows_used = 0

    for idx, (start_sec, condition_id, end_sec, win_rows) in enumerate(selected_windows):
        rows_used += len(win_rows)
        start_ns = start_sec * NS_PER_SEC
        end_ns = end_sec * NS_PER_SEC
        start_ms = start_sec * 1_000
        end_ms = end_sec * 1_000

        wr_meta = wr_map.get(condition_id, {})
        resolved_winner: str | None = wr_meta.get("winner")

        # Causal spot_open resolution (NEVER leak a late mid-window spot tick into spot_open!):
        # 1. Explicit causal spot_open recorded in market_tape (populated from Binance candle open).
        # 2. Explicit spot_open recorded in window_results.
        # 3. Last spot tick <= start_ms, or earliest spot tick within [start_ms, start_ms + 5s].
        explicit_spot_open: float | None = None
        pre_or_at_open_spot: float | None = None
        near_open_spot: float | None = None
        last_in_window_spot: float | None = None
        earliest_spot_ts_ns: int | None = None

        for row in win_rows:
            ts_ms = int(row["ts_ms"])
            if explicit_spot_open is None:
                explicit_spot_open = _positive_float(row["spot_open"])
            spot_mid = _extract_spot_mid(row, clean_symbol)
            if spot_mid is not None:
                ts_ns_candidate = ts_ms * NS_PER_MS
                if earliest_spot_ts_ns is None:
                    earliest_spot_ts_ns = ts_ns_candidate
                if ts_ms <= start_ms:
                    pre_or_at_open_spot = spot_mid
                elif near_open_spot is None and ts_ms <= start_ms + _MAX_CAUSAL_OPEN_LAG_MS:
                    near_open_spot = spot_mid
                if ts_ms <= end_ms:
                    last_in_window_spot = spot_mid

        wr_spot_open = _positive_float(wr_meta.get("spot_open"))
        wr_spot_close = _positive_float(wr_meta.get("spot_close"))

        causal_spot_open = (
            explicit_spot_open
            or wr_spot_open
            or pre_or_at_open_spot
            or near_open_spot
            or 0.0
        )
        spot_close = wr_spot_close or last_in_window_spot or 0.0

        extra_info: dict[str, Any] = {
            "regime": "pg_market_tape",
        }
        if resolved_winner is not None:
            extra_info["winner"] = resolved_winner
        if causal_spot_open > 0.0:
            extra_info["spot_open"] = causal_spot_open
        if spot_close > 0.0:
            extra_info["spot_close"] = spot_close

        up_inst = _make_binary_option(
            condition_id,
            "up",
            "Up",
            start_ns,
            end_ns,
            symbol=clean_symbol,
            interval_mins=int(interval_mins),
            extra_info=extra_info,
        )
        dn_inst = _make_binary_option(
            condition_id,
            "dn",
            "Down",
            start_ns,
            end_ns,
            symbol=clean_symbol,
            interval_mins=int(interval_mins),
            extra_info=extra_info,
        )

        ticks: list[QuoteTick] = []
        # If live tape started late mid-window (>5s after open) AND we have an explicit causal
        # spot_open AND the window has spot ticks, optionally anchor start_ns with spot_open.
        if (
            anchor_spot_open_tick
            and earliest_spot_ts_ns is not None
            and earliest_spot_ts_ns > start_ns + _MAX_CAUSAL_OPEN_LAG_MS * NS_PER_MS
            and (explicit_spot_open is not None or wr_spot_open is not None)
            and causal_spot_open > 0.0
        ):
            ticks.append(_spot_quote(spot_inst.id, causal_spot_open, start_ns))

        for row in win_rows:
            ts_ns = int(row["ts_ms"]) * NS_PER_MS
            spot_mid = _extract_spot_mid(row, clean_symbol)
            if spot_mid is not None:
                ticks.append(_spot_quote(spot_inst.id, spot_mid, ts_ns))

            up_tick = _build_poly_quote_from_pair(
                up_inst.id,
                row["up_bid"],
                row["up_ask"],
                ts_ns,
                bid_size=row["up_bid_sz"],
                ask_size=row["up_ask_sz"],
                default_size=default_l1_size,
            )
            if up_tick is not None:
                ticks.append(up_tick)

            dn_tick = _build_poly_quote_from_pair(
                dn_inst.id,
                row["dn_bid"],
                row["dn_ask"],
                ts_ns,
                bid_size=row["dn_bid_sz"],
                ask_size=row["dn_ask_sz"],
                default_size=default_l1_size,
            )
            if dn_tick is not None:
                ticks.append(dn_tick)

        windows.append(
            MarketWindow(
                window_idx=idx,
                condition_id=condition_id,
                regime="pg_market_tape",
                start_ns=start_ns,
                end_ns=end_ns,
                spot_open=causal_spot_open,
                spot_close=spot_close,
                spot_instrument=spot_inst,
                up_instrument=up_inst,
                down_instrument=dn_inst,
                ticks=ticks,
                winner=resolved_winner,
            )
        )

    return windows, rows_used


def load_windows_from_pg_tape(
    dsn: str | None = None,
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
    strategy_id: str | None = None,
    limit_windows: int | None = None,
    condition_ids: Sequence[str] | None = None,
    default_l1_size: float = _DEFAULT_L1_SIZE,
    anchor_spot_open_tick: bool = True,
) -> list[MarketWindow]:
    """Load recorded PG ``market_tape`` + ``window_results`` into ``MarketWindow``s.

    - Deduplicates by ``condition_id``, selecting the richest recorded tick stream when
      ``strategy_id`` is omitted.
    - Preserves real L1 ``up_bid_sz``/``up_ask_sz``/``dn_bid_sz``/``dn_ask_sz`` (falling
      back cleanly to ``default_l1_size`` if columns are null/zero).
    - Preserves exact causal ``spot_open`` (never leaking late mid-window ticks into
      ``spot_open``) and authoritative ``window_results.winner``.
    """
    windows, _ = _load_pg_tape_windows_with_stats(
        dsn,
        symbol=symbol,
        interval_mins=interval_mins,
        strategy_id=strategy_id,
        limit_windows=limit_windows,
        condition_ids=condition_ids,
        default_l1_size=default_l1_size,
        anchor_spot_open_tick=anchor_spot_open_tick,
    )
    return windows


def load_windows_from_catalog(
    catalog_path: str | Path,
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
) -> list[MarketWindow]:
    """Load ``MarketWindow`` objects from a NautilusTrader ``ParquetDataCatalog``.

    Preserves exact L1 quote sizes, timestamps, causal ``spot_open``/``spot_close``,
    and exchange-resolved ``winner`` stored in ``BinaryOption.info``.
    """
    target = Path(catalog_path)
    if not target.exists():
        raise FileNotFoundError(f"ParquetDataCatalog directory does not exist: {target}")

    catalog = ParquetDataCatalog(str(target))
    instruments = list(catalog.instruments())

    spot_candidates: list[CurrencyPair] = [
        inst for inst in instruments if isinstance(inst, CurrencyPair)
    ]
    spot_instrument: CurrencyPair | None = None
    upper_sym = symbol.strip().upper().removesuffix("USDT")
    for candidate in spot_candidates:
        if upper_sym in str(candidate.id).upper():
            spot_instrument = candidate
            break
    if spot_instrument is None:
        spot_instrument = spot_candidates[0] if spot_candidates else _make_spot_instrument(symbol)

    binaries: list[BinaryOption] = [
        inst for inst in instruments if isinstance(inst, BinaryOption)
    ]
    grouped: dict[tuple[int, int, str], dict[str, BinaryOption]] = defaultdict(dict)
    for inst in binaries:
        info = inst.info or {}
        inst_sym = info.get("symbol")
        inst_iv = info.get("interval_mins")
        if isinstance(inst_sym, str) and inst_sym.strip().upper() != upper_sym:
            continue
        if inst_iv is not None:
            try:
                if int(inst_iv) != int(interval_mins):
                    continue
            except (TypeError, ValueError):
                pass
        key = (int(inst.activation_ns), int(inst.expiration_ns), _condition_key_from_binary(inst))
        side = "up" if _is_up_outcome(inst) else "down"
        grouped[key][side] = inst

    all_quotes: list[QuoteTick] = list(catalog.query_quotes())
    quotes_by_inst: dict[str, list[QuoteTick]] = defaultdict(list)
    for tick in all_quotes:
        quotes_by_inst[str(tick.instrument_id)].append(tick)
    for ticks in quotes_by_inst.values():
        ticks.sort(key=lambda q: q.ts_event)

    spot_quotes = quotes_by_inst.get(str(spot_instrument.id), [])
    windows: list[MarketWindow] = []

    for window_idx, ((start_ns, end_ns, cond_id), pair) in enumerate(sorted(grouped.items())):
        up_inst = pair.get("up")
        dn_inst = pair.get("down")
        if up_inst is None or dn_inst is None:
            continue

        win_spot = [q for q in spot_quotes if start_ns <= q.ts_event <= end_ns]
        up_all = quotes_by_inst.get(str(up_inst.id), [])
        dn_all = quotes_by_inst.get(str(dn_inst.id), [])
        # Include any pre-open Polymarket quotes (e.g. -120s for preopen_mr) up to end_ns
        win_up = [q for q in up_all if q.ts_event <= end_ns]
        win_dn = [q for q in dn_all if q.ts_event <= end_ns]

        merged_ticks = sorted([*win_spot, *win_up, *win_dn], key=lambda q: q.ts_event)
        if not merged_ticks:
            continue

        info = dict(up_inst.info or {})
        dn_info = dict(dn_inst.info or {})
        meta_winner = _normalize_winner(info.get("winner") or dn_info.get("winner"))
        meta_spot_open = _positive_float(info.get("spot_open") or dn_info.get("spot_open"))
        meta_spot_close = _positive_float(info.get("spot_close") or dn_info.get("spot_close"))
        meta_regime = str(
            info.get("regime") or dn_info.get("regime") or MarketRegime.HISTORICAL_SPOT.value
        )

        if meta_spot_open is not None:
            spot_open = meta_spot_open
        elif win_spot and (win_spot[0].ts_event - start_ns) <= _MAX_CAUSAL_OPEN_LAG_MS * NS_PER_MS:
            spot_open = 0.5 * (
                win_spot[0].bid_price.as_double() + win_spot[0].ask_price.as_double()
            )
        else:
            spot_open = 0.0

        if meta_spot_close is not None:
            spot_close = meta_spot_close
        elif win_spot:
            spot_close = 0.5 * (
                win_spot[-1].bid_price.as_double() + win_spot[-1].ask_price.as_double()
            )
        else:
            spot_close = 0.0

        windows.append(
            MarketWindow(
                window_idx=window_idx,
                condition_id=cond_id,
                regime=meta_regime,
                start_ns=start_ns,
                end_ns=end_ns,
                spot_open=spot_open,
                spot_close=spot_close,
                spot_instrument=spot_instrument,
                up_instrument=up_inst,
                down_instrument=dn_inst,
                ticks=merged_ticks,
                winner=meta_winner,
            )
        )

    if not windows:
        raise ValueError(
            f"No complete Up/Down BinaryOption market windows with QuoteTicks found in {target} "
            f"(symbol={symbol}, interval_mins={interval_mins})."
        )
    return windows


def ingest_pg_tape_to_catalog(
    dsn: str | None,
    catalog_path: str | Path,
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
    limit_windows: int | None = None,
    strategy_id: str | None = None,
    default_l1_size: float = _DEFAULT_L1_SIZE,
) -> CatalogIngestSummary:
    """Ingest PG ``market_tape`` + ``window_results`` into a Parquet catalog."""
    catalog = PolymarketParquetCatalog(catalog_path)
    return catalog.ingest_pg_market_tape(
        dsn,
        symbol=symbol,
        interval_mins=interval_mins,
        limit_windows=limit_windows,
        strategy_id=strategy_id,
        default_l1_size=default_l1_size,
    )


class PolymarketParquetCatalog:
    """High-level wrapper around NautilusTrader 2.0 :class:`ParquetDataCatalog`.

    Manages Binance spot :class:`CurrencyPair` and Polymarket :class:`BinaryOption`
    instruments alongside aligned :class:`QuoteTick` datasets, including direct
    ingestion from ``poly_mm.storage.TradeStore`` PG ``market_tape`` tables.
    """

    def __init__(
        self,
        catalog_path: str | Path,
        *,
        batch_size: int | None = None,
        max_row_group_size: int | None = None,
    ) -> None:
        self._path = Path(catalog_path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._catalog = ParquetDataCatalog(
            str(self._path),
            batch_size=batch_size,
            max_row_group_size=max_row_group_size,
        )

    @property
    def path(self) -> Path:
        """Filesystem root directory of the underlying Parquet catalog."""
        return self._path

    @property
    def catalog(self) -> ParquetDataCatalog:
        """Underlying native NautilusTrader 2.0 :class:`ParquetDataCatalog`."""
        return self._catalog

    def to_catalog_config(
        self,
        *,
        read_only: bool = False,
        name: str | None = None,
    ) -> DataCatalogConfig:
        """Return a native :class:`DataCatalogConfig` pointing at this catalog."""
        return DataCatalogConfig(path=str(self._path), name=name, read_only=read_only)

    def _write_instrument_quotes(
        self,
        inst_id: str,
        ticks: list[QuoteTick],
    ) -> tuple[int, str]:
        """Write sorted, deduplicated quotes for a single instrument without interval overlap."""
        ordered = _dedupe_and_sort_quotes(ticks)
        min_ts = ordered[0].ts_init
        max_ts = ordered[-1].ts_init

        existing_intervals = self._catalog.get_intervals(NautilusDataType.QuoteTick, inst_id)
        overlapping = [
            (iv_start, iv_end)
            for iv_start, iv_end in existing_intervals
            if not (iv_end < min_ts or iv_start > max_ts)
        ]

        if overlapping:
            ov_start = min(iv[0] for iv in overlapping)
            ov_end = max(iv[1] for iv in overlapping)
            prior_ticks = self._catalog.query_quotes(
                identifiers=[inst_id],
                start=ov_start,
                end=ov_end,
            )
            merged_by_ts: dict[int, QuoteTick] = {q.ts_init: q for q in prior_ticks}
            for q in ordered:
                merged_by_ts[q.ts_init] = q
            merged = [merged_by_ts[ts] for ts in sorted(merged_by_ts)]
            self._catalog.delete_data_range(
                NautilusDataType.QuoteTick,
                identifier=inst_id,
                start=ov_start,
                end=ov_end,
            )
            written_file = self._catalog.write_quotes(merged)
            return len(ordered), written_file

        written_file = self._catalog.write_quotes(ordered)
        return len(ordered), written_file

    def write_window_dataset(self, windows: Sequence[MarketWindow]) -> CatalogWriteStats:
        """Write instruments and quote ticks from ``MarketWindow`` objects into Parquet."""
        if not windows:
            return CatalogWriteStats(
                catalog_path=str(self._path),
                windows_written=0,
                instruments_written=0,
                quotes_written=0,
                instrument_ids=(),
                files_written=(),
            )

        unique_instruments: dict[str, Any] = {}
        ticks_by_inst: dict[str, list[QuoteTick]] = defaultdict(list)

        for win in windows:
            up_inst = _with_window_metadata(win.up_instrument, win)
            dn_inst = _with_window_metadata(win.down_instrument, win)
            for inst in (win.spot_instrument, up_inst, dn_inst):
                unique_instruments[str(inst.id)] = inst
            for tick in win.ticks:
                ticks_by_inst[str(tick.instrument_id)].append(tick)

        files_written: list[str] = []
        if unique_instruments:
            inst_files = self._catalog.write_instruments(list(unique_instruments.values()))
            files_written.extend(inst_files)

        total_quotes = 0
        for inst_id in sorted(ticks_by_inst):
            count, quote_file = self._write_instrument_quotes(inst_id, ticks_by_inst[inst_id])
            total_quotes += count
            files_written.append(quote_file)

        return CatalogWriteStats(
            catalog_path=str(self._path),
            windows_written=len(windows),
            instruments_written=len(unique_instruments),
            quotes_written=total_quotes,
            instrument_ids=tuple(sorted(unique_instruments)),
            files_written=tuple(files_written),
        )

    def ingest_pg_market_tape(
        self,
        dsn: str | None = None,
        *,
        symbol: str = "BTC",
        interval_mins: int = 5,
        limit_windows: int | None = None,
        strategy_id: str | None = None,
        default_l1_size: float = _DEFAULT_L1_SIZE,
    ) -> CatalogIngestSummary:
        """Ingest ``market_tape`` rows from the PG ``TradeStore`` ledger into Parquet."""
        clean_symbol = symbol.strip().upper().removesuffix("USDT")
        windows, rows_used = _load_pg_tape_windows_with_stats(
            dsn,
            symbol=clean_symbol,
            interval_mins=int(interval_mins),
            strategy_id=strategy_id,
            limit_windows=limit_windows,
            default_l1_size=default_l1_size,
            anchor_spot_open_tick=False,
        )
        if not windows:
            return CatalogIngestSummary(
                pg_dsn=str(dsn or ""),
                catalog_path=str(self._path),
                symbol=clean_symbol,
                interval_mins=int(interval_mins),
                rows_read=0,
                windows_ingested=0,
                instruments_written=0,
                quotes_written=0,
                condition_ids=(),
                instrument_ids=(),
            )

        stats = self.write_window_dataset(windows)
        return CatalogIngestSummary(
            pg_dsn=str(dsn or ""),
            catalog_path=str(self._path),
            symbol=clean_symbol,
            interval_mins=int(interval_mins),
            rows_read=rows_used,
            windows_ingested=stats.windows_written,
            instruments_written=stats.instruments_written,
            quotes_written=stats.quotes_written,
            condition_ids=tuple(w.condition_id for w in windows),
            instrument_ids=stats.instrument_ids,
        )

    def load_windows(
        self,
        *,
        symbol: str = "BTC",
        interval_mins: int = 5,
    ) -> list[MarketWindow]:
        """Load ``MarketWindow`` objects from this catalog."""
        return load_windows_from_catalog(
            self._path,
            symbol=symbol,
            interval_mins=interval_mins,
        )

    def query_quotes(
        self,
        instrument_ids: Sequence[str] | None = None,
        start: int | None = None,
        end: int | None = None,
        where_clause: str | None = None,
    ) -> list[QuoteTick]:
        """Query :class:`QuoteTick` records from the Parquet catalog."""
        identifiers = list(instrument_ids) if instrument_ids is not None else None
        return self._catalog.query_quotes(
            identifiers=identifiers,
            start=start,
            end=end,
            where_clause=where_clause,
        )

    def list_instruments(self, instrument_ids: Sequence[str] | None = None) -> list[Any]:
        """Return all stored NautilusTrader instruments (optionally filtered by IDs)."""
        ids = list(instrument_ids) if instrument_ids is not None else None
        return self._catalog.instruments(instrument_ids=ids)

    def summary(self) -> dict[str, Any]:
        """Return catalog metadata: instrument counts, data types, parquet file count, and path."""
        instruments = self.list_instruments()
        counts_by_type = Counter(type(inst).__name__ for inst in instruments)
        parquet_files = sorted(self._path.rglob("*.parquet"))
        data_types = [str(dt) for dt in self._catalog.list_data_types()]
        return {
            "catalog_path": str(self._path),
            "instrument_count": len(instruments),
            "instrument_counts_by_type": dict(sorted(counts_by_type.items())),
            "instrument_ids": sorted(str(inst.id) for inst in instruments),
            "data_types": data_types,
            "parquet_file_count": len(parquet_files),
        }

    def consolidate(
        self,
        *,
        start: int | None = None,
        end: int | None = None,
        ensure_contiguous_files: bool | None = None,
        deduplicate: bool | None = None,
    ) -> None:
        """Consolidate fragmented Parquet files across the entire catalog."""
        self._catalog.consolidate_catalog(
            start=start,
            end=end,
            ensure_contiguous_files=ensure_contiguous_files,
            deduplicate=deduplicate,
        )


__all__ = [
    "CatalogIngestSummary",
    "CatalogWriteStats",
    "PolymarketParquetCatalog",
    "ingest_pg_tape_to_catalog",
    "load_windows_from_catalog",
    "load_windows_from_pg_tape",
]
