"""Native NautilusTrader 2.0 Parquet data catalog wrapper for Polymarket windows & tape."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nautilus_trader.config import DataCatalogConfig
from nautilus_trader.model import NautilusDataType, QuoteTick
from nautilus_trader.persistence import ParquetDataCatalog

from poly_mm.backtest import (
    NS_PER_MS,
    NS_PER_SEC,
    MarketWindow,
    _make_binary_option,
    _make_spot_instrument,
    _poly_quote,
    _spot_quote,
)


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
    """Summary of ingesting SQLite ``market_tape`` rows into :class:`PolymarketParquetCatalog`."""

    db_path: str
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


def _extract_spot_mid(row: sqlite3.Row, clean_symbol: str) -> float | None:
    """Extract the best available positive spot mid price for ``clean_symbol``."""
    if clean_symbol == "ETH":
        eth_mid = row["eth_mid"]
        if eth_mid is not None and float(eth_mid) > 0.0:
            return float(eth_mid)
    btc_mid = row["btc_mid"]
    if btc_mid is not None and float(btc_mid) > 0.0:
        return float(btc_mid)
    return None


def _build_poly_quote_from_pair(
    inst_id: Any,
    bid: float | None,
    ask: float | None,
    ts_ns: int,
) -> QuoteTick | None:
    """Convert nullable SQLite bid/ask prices into a valid Polymarket :class:`QuoteTick`."""
    valid_bid = float(bid) if bid is not None and float(bid) > 0.0 else None
    valid_ask = float(ask) if ask is not None and float(ask) > 0.0 else None
    if valid_bid is None and valid_ask is None:
        return None
    if valid_bid is None and valid_ask is not None:
        valid_bid = max(0.01, round(valid_ask - 0.01, 4))
    elif valid_ask is None and valid_bid is not None:
        valid_ask = min(0.99, round(valid_bid + 0.01, 4))
    assert valid_bid is not None and valid_ask is not None
    return _poly_quote(inst_id, valid_bid, valid_ask, ts_ns)


class PolymarketParquetCatalog:
    """High-level wrapper around NautilusTrader 2.0 :class:`ParquetDataCatalog`.

    Manages Binance spot :class:`CurrencyPair` and Polymarket :class:`BinaryOption`
    instruments alongside aligned :class:`QuoteTick` datasets, including direct
    ingestion from ``poly_mm.storage.TradeStore`` SQLite ``market_tape`` tables.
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
            for inst in (win.spot_instrument, win.up_instrument, win.down_instrument):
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

    def ingest_sqlite_market_tape(
        self,
        db_path: str | Path,
        *,
        symbol: str = "BTC",
        interval_mins: int = 5,
        limit_windows: int | None = None,
        strategy_id: str | None = None,
    ) -> CatalogIngestSummary:
        """Ingest ``market_tape`` rows from a ``TradeStore`` SQLite DB into Parquet."""
        source_path = Path(db_path)
        if not source_path.exists():
            raise FileNotFoundError(f"SQLite market_tape database not found: {source_path}")

        clean_symbol = symbol.strip().upper().removesuffix("USDT")
        if limit_windows is not None and limit_windows <= 0:
            return CatalogIngestSummary(
                db_path=str(source_path),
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

        query = """
            SELECT
                ts_ms,
                symbol,
                interval_mins,
                condition_id,
                window_start_sec,
                window_end_sec,
                btc_mid,
                eth_mid,
                spot_open,
                up_bid,
                up_ask,
                dn_bid,
                dn_ask
            FROM market_tape
            WHERE UPPER(symbol) = ?
              AND interval_mins = ?
        """
        params: list[Any] = [clean_symbol, int(interval_mins)]
        if strategy_id is not None:
            query += " AND strategy_id = ?"
            params.append(strategy_id)
        query += " ORDER BY window_start_sec ASC, condition_id ASC, ts_ms ASC, id ASC"

        conn = sqlite3.connect(str(source_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(query, params).fetchall()
        finally:
            conn.close()

        if not rows:
            return CatalogIngestSummary(
                db_path=str(source_path),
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

        grouped: dict[tuple[str, int, int], list[sqlite3.Row]] = defaultdict(list)
        for row in rows:
            key = (
                str(row["condition_id"]),
                int(row["window_start_sec"]),
                int(row["window_end_sec"]),
            )
            grouped[key].append(row)

        ordered_keys = sorted(grouped, key=lambda k: (k[1], k[0]))
        if limit_windows is not None:
            ordered_keys = ordered_keys[:limit_windows]

        spot_inst = _make_spot_instrument(clean_symbol)
        windows: list[MarketWindow] = []
        rows_used = 0
        condition_ids: list[str] = []

        for idx, key in enumerate(ordered_keys):
            condition_id, start_sec, end_sec = key
            win_rows = grouped[key]
            rows_used += len(win_rows)
            condition_ids.append(condition_id)

            start_ns = start_sec * NS_PER_SEC
            end_ns = end_sec * NS_PER_SEC
            up_inst = _make_binary_option(
                condition_id,
                "up",
                "Up",
                start_ns,
                end_ns,
                symbol=clean_symbol,
                interval_mins=int(interval_mins),
            )
            dn_inst = _make_binary_option(
                condition_id,
                "dn",
                "Down",
                start_ns,
                end_ns,
                symbol=clean_symbol,
                interval_mins=int(interval_mins),
            )

            ticks: list[QuoteTick] = []
            spot_open: float | None = None
            spot_close: float | None = None

            for row in win_rows:
                ts_ns = int(row["ts_ms"]) * NS_PER_MS
                row_spot_open = row["spot_open"]
                if spot_open is None and row_spot_open is not None and float(row_spot_open) > 0.0:
                    spot_open = float(row_spot_open)

                spot_mid = _extract_spot_mid(row, clean_symbol)
                if spot_mid is not None:
                    if spot_open is None:
                        spot_open = spot_mid
                    spot_close = spot_mid
                    ticks.append(_spot_quote(spot_inst.id, spot_mid, ts_ns))

                up_tick = _build_poly_quote_from_pair(
                    up_inst.id,
                    row["up_bid"],
                    row["up_ask"],
                    ts_ns,
                )
                if up_tick is not None:
                    ticks.append(up_tick)

                dn_tick = _build_poly_quote_from_pair(
                    dn_inst.id,
                    row["dn_bid"],
                    row["dn_ask"],
                    ts_ns,
                )
                if dn_tick is not None:
                    ticks.append(dn_tick)

            windows.append(
                MarketWindow(
                    window_idx=idx,
                    condition_id=condition_id,
                    regime="sqlite_market_tape",
                    start_ns=start_ns,
                    end_ns=end_ns,
                    spot_open=spot_open if spot_open is not None else 0.0,
                    spot_close=spot_close if spot_close is not None else (spot_open or 0.0),
                    spot_instrument=spot_inst,
                    up_instrument=up_inst,
                    down_instrument=dn_inst,
                    ticks=ticks,
                )
            )

        stats = self.write_window_dataset(windows)
        return CatalogIngestSummary(
            db_path=str(source_path),
            catalog_path=str(self._path),
            symbol=clean_symbol,
            interval_mins=int(interval_mins),
            rows_read=rows_used,
            windows_ingested=stats.windows_written,
            instruments_written=stats.instruments_written,
            quotes_written=stats.quotes_written,
            condition_ids=tuple(condition_ids),
            instrument_ids=stats.instrument_ids,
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
