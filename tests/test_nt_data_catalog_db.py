"""Comprehensive tests for NautilusTrader 2.0 data catalog, streaming, and database backend."""

from __future__ import annotations

from pathlib import Path

import pytest
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import (
    CacheConfig,
    DataCatalogConfig,
    FileWriterConfig,
    LiveNodeConfig,
    StreamingConfig,
)
from nautilus_trader.infrastructure import (
    PostgresCacheConfig,
    RedisCacheConfig,
    RedisMessageBusConfig,
)
from nautilus_trader.model import BinaryOption, CurrencyPair, QuoteTick
from pydantic import ValidationError

from poly_mm.backtest import (
    NS_PER_MS,
    NS_PER_SEC,
    MarketWindow,
    _make_binary_option,
    _make_spot_instrument,
    _poly_quote,
    _spot_quote,
    generate_multi_regime_windows,
)
from poly_mm.data import (
    CatalogWriteStats,
    DatabaseBackendConfig,
    NautilusPersistenceBundle,
    PolymarketParquetCatalog,
    StreamingRecordConfig,
    build_file_writer_config,
    build_persistence_bundle,
)


class TestDatabaseAndStreamingConfigs:
    """Validate native NautilusTrader 2.0 cache, DB backend, and streaming configs."""

    def test_memory_backend_defaults_and_cache_config(self) -> None:
        cfg = DatabaseBackendConfig()
        assert cfg.backend == "memory"
        assert cfg.host == "127.0.0.1"
        assert cfg.port is None
        assert cfg.database == "nautilus"
        assert cfg.ssl is False
        assert cfg.save_market_data is True
        assert cfg.persist_account_events is True
        assert cfg.flush_on_start is False

        cache_cfg = cfg.build_cache_config()
        assert isinstance(cache_cfg, CacheConfig)
        assert cache_cfg.save_market_data is True
        assert cache_cfg.persist_account_events is True
        assert cache_cfg.flush_on_start is False
        assert cfg.build_backend_config() is None
        assert cfg.build_message_bus_config() is None

    def test_postgres_backend_defaults_and_config(self) -> None:
        cfg = DatabaseBackendConfig(
            backend="postgres",
            host="db.internal",
            username="nautilus_user",
            password="secret",
            database="poly_mm",
            flush_on_start=True,
            save_market_data=False,
        )
        assert cfg.port == 5432

        cache_cfg = cfg.build_cache_config()
        assert isinstance(cache_cfg, CacheConfig)
        assert cache_cfg.flush_on_start is True
        assert cache_cfg.save_market_data is False

        pg_cfg = cfg.build_backend_config()
        assert isinstance(pg_cfg, PostgresCacheConfig)
        assert pg_cfg.host == "db.internal"
        assert pg_cfg.port == 5432
        assert pg_cfg.username == "nautilus_user"
        assert pg_cfg.password == "secret"
        assert pg_cfg.database == "poly_mm"
        assert cfg.build_message_bus_config() is None

    def test_redis_backend_defaults_and_config(self) -> None:
        cfg = DatabaseBackendConfig(
            backend="redis",
            host="redis.internal",
            username="default",
            password="rpw",
            ssl=True,
        )
        assert cfg.port == 6379

        redis_cfg = cfg.build_backend_config()
        assert isinstance(redis_cfg, RedisCacheConfig)
        assert redis_cfg.host == "redis.internal"
        assert redis_cfg.port == 6379
        assert redis_cfg.username == "default"
        assert redis_cfg.password == "rpw"
        assert redis_cfg.ssl is True

        msgbus_cfg = cfg.build_message_bus_config()
        assert isinstance(msgbus_cfg, RedisMessageBusConfig)
        assert msgbus_cfg.host == "redis.internal"
        assert msgbus_cfg.port == 6379
        assert msgbus_cfg.ssl is True

    def test_extra_forbid_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            DatabaseBackendConfig(unknown_option="nope")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            StreamingRecordConfig(extra_field=True)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            StreamingRecordConfig(flush_interval_ms=50)

    def test_from_env_parses_all_nautilus_db_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NAUTILUS_CACHE_BACKEND", "postgres")
        monkeypatch.setenv("NAUTILUS_DB_HOST", "10.0.0.5")
        monkeypatch.setenv("NAUTILUS_DB_PORT", "15432")
        monkeypatch.setenv("NAUTILUS_DB_USER", "trader")
        monkeypatch.setenv("NAUTILUS_DB_PASSWORD", "pw123")
        monkeypatch.setenv("NAUTILUS_DB_NAME", "polymarket_live")
        monkeypatch.setenv("NAUTILUS_DB_SSL", "true")

        cfg = DatabaseBackendConfig.from_env()
        assert cfg.backend == "postgres"
        assert cfg.host == "10.0.0.5"
        assert cfg.port == 15432
        assert cfg.username == "trader"
        assert cfg.password == "pw123"
        assert cfg.database == "polymarket_live"
        assert cfg.ssl is True

        # Also verify redis env parsing with default port resolution
        redis_cfg = DatabaseBackendConfig.from_env(
            {
                "NAUTILUS_CACHE_BACKEND": "redis",
                "NAUTILUS_DB_HOST": "cache.local",
                "NAUTILUS_DB_SSL": "1",
            }
        )
        assert redis_cfg.backend == "redis"
        assert redis_cfg.port == 6379
        assert redis_cfg.ssl is True

    def test_streaming_record_config_and_file_writer(self, tmp_path: Path) -> None:
        disabled = StreamingRecordConfig(
            enabled=False,
            writer_path=str(tmp_path / "streams_disabled"),
            catalog_path=str(tmp_path / "catalog_disabled"),
        )
        assert disabled.build_streaming_config() is None
        assert not (tmp_path / "streams_disabled").exists()

        cat_cfg = disabled.build_catalog_config()
        assert isinstance(cat_cfg, DataCatalogConfig)
        assert Path(cat_cfg.path) == tmp_path / "catalog_disabled"
        assert (tmp_path / "catalog_disabled").is_dir()

        enabled = StreamingRecordConfig(
            enabled=True,
            writer_path=str(tmp_path / "streams_live"),
            catalog_path=str(tmp_path / "catalog_live"),
            flush_interval_ms=500,
            replace_existing=True,
            promote_on_close=True,
            delete_feather_after_promotion=True,
        )
        s_cfg = enabled.build_streaming_config()
        assert isinstance(s_cfg, StreamingConfig)
        assert Path(s_cfg.writer_path) == tmp_path / "streams_live"
        assert s_cfg.catalog is not None
        assert Path(s_cfg.catalog.path) == tmp_path / "catalog_live"
        assert s_cfg.flush_interval_ms == 500
        assert s_cfg.replace_existing is True
        assert s_cfg.promote_on_close is True
        assert s_cfg.delete_feather_after_promotion is True
        assert (tmp_path / "streams_live").is_dir()
        assert (tmp_path / "catalog_live").is_dir()

        fw_cfg = build_file_writer_config(
            tmp_path / "logs",
            file_name="poly_mm",
            file_format="json",
        )
        assert isinstance(fw_cfg, FileWriterConfig)
        assert (tmp_path / "logs").is_dir()

    def test_build_persistence_bundle_accepted_by_backtest_and_live_configs(
        self, tmp_path: Path
    ) -> None:
        db_cfg = DatabaseBackendConfig(
            backend="postgres",
            host="127.0.0.1",
            username="nt",
            password="pw",
            database="poly",
        )
        stream_cfg = StreamingRecordConfig(
            enabled=True,
            writer_path=str(tmp_path / "streams"),
            catalog_path=str(tmp_path / "catalog"),
            flush_interval_ms=250,
        )

        bundle = build_persistence_bundle(db_cfg, stream_cfg)
        assert isinstance(bundle, NautilusPersistenceBundle)
        assert isinstance(bundle.cache, CacheConfig)
        assert isinstance(bundle.streaming, StreamingConfig)
        assert len(bundle.catalogs) == 1
        assert isinstance(bundle.catalogs[0], DataCatalogConfig)
        assert isinstance(bundle.db_backend_config, PostgresCacheConfig)

        as_dict = bundle.as_dict()
        assert set(as_dict) == {"cache", "streaming", "catalogs", "db_backend_config"}

        bt_cfg = BacktestEngineConfig(
            bypass_logging=True,
            **bundle.node_config_kwargs(),
        )
        assert bt_cfg.cache is not None
        assert bt_cfg.streaming is not None
        assert len(bt_cfg.catalogs) == 1

        # Verify actual NautilusTrader BacktestEngine initializes cleanly with the bundle
        engine = BacktestEngine(config=bt_cfg)
        try:
            assert engine is not None
        finally:
            engine.dispose()

        # Also verify LiveNodeConfig accepts the exact same kwargs
        live_cfg = LiveNodeConfig(**bundle.node_config_kwargs())
        assert live_cfg.cache is not None
        assert live_cfg.streaming is not None
        assert len(live_cfg.catalogs) == 1

    def test_defaults_env_validation_and_catalog_without_streaming(self, tmp_path: Path) -> None:
        default_bundle = build_persistence_bundle()
        assert default_bundle.backend == "memory"
        assert default_bundle.streaming is None
        assert default_bundle.catalogs == []
        assert default_bundle.db_backend_config is None
        assert default_bundle.redis_msgbus_config is None

        stream_disabled = StreamingRecordConfig(
            enabled=False,
            writer_path=str(tmp_path / "s_off"),
            catalog_path=str(tmp_path / "c_only"),
        )
        cat_only = build_persistence_bundle(
            DatabaseBackendConfig(backend="redis"),
            stream_disabled,
            include_catalog=True,
        )
        assert cat_only.streaming is None
        assert len(cat_only.catalogs) == 1
        assert isinstance(cat_only.db_backend_config, RedisCacheConfig)
        assert isinstance(cat_only.redis_msgbus_config, RedisMessageBusConfig)

        s_env = StreamingRecordConfig.from_env(
            {
                "NAUTILUS_STREAMING_ENABLED": "yes",
                "NAUTILUS_STREAM_WRITER_PATH": str(tmp_path / "env_s"),
                "NAUTILUS_CATALOG_PATH": str(tmp_path / "env_c"),
                "NAUTILUS_STREAM_FLUSH_INTERVAL_MS": "750",
            }
        )
        assert s_env.enabled is True
        assert s_env.flush_interval_ms == 750

        with pytest.raises(ValidationError):
            DatabaseBackendConfig(backend="postgres", port=70000)
        with pytest.raises(ValueError, match="NAUTILUS_DB_SSL"):
            DatabaseBackendConfig.from_env({"NAUTILUS_DB_SSL": "maybe"})
        with pytest.raises(ValueError, match="NAUTILUS_DB_PORT"):
            DatabaseBackendConfig.from_env({"NAUTILUS_DB_PORT": "abc"})


class TestPolymarketParquetCatalog:
    """Roundtrip tests for PolymarketParquetCatalog with MarketWindow and SQLite tape."""

    def test_write_window_dataset_roundtrip_and_summary(self, tmp_path: Path) -> None:
        catalog_dir = tmp_path / "nt_catalog"
        catalog = PolymarketParquetCatalog(catalog_dir)

        windows = generate_multi_regime_windows(n_windows=2, seed=7, interval_mins=5, symbol="BTC")
        assert len(windows) == 2

        # Compute expected unique quotes per (instrument_id, ts_init) across all windows
        expected_unique: set[tuple[str, int]] = set()
        expected_inst_ids: set[str] = set()
        for win in windows:
            expected_inst_ids.update(
                [
                    str(win.spot_instrument.id),
                    str(win.up_instrument.id),
                    str(win.down_instrument.id),
                ]
            )
            for tick in win.ticks:
                expected_unique.add((str(tick.instrument_id), tick.ts_init))

        stats = catalog.write_window_dataset(windows)
        assert isinstance(stats, CatalogWriteStats)
        assert stats.windows_written == 2
        assert stats.instruments_written == 5  # 1 CurrencyPair + 4 BinaryOption (2 windows x Up/Dn)
        assert stats.quotes_written == len(expected_unique)
        assert set(stats.instrument_ids) == expected_inst_ids
        assert len(stats.files_written) >= 5

        instruments = catalog.list_instruments()
        assert len(instruments) == 5
        assert {str(i.id) for i in instruments} == expected_inst_ids
        assert sum(isinstance(i, CurrencyPair) for i in instruments) == 1
        assert sum(isinstance(i, BinaryOption) for i in instruments) == 4

        all_quotes = catalog.query_quotes()
        assert len(all_quotes) == len(expected_unique)
        assert all(isinstance(q, QuoteTick) for q in all_quotes)

        # Filtered query by instrument ID and time range
        up0_id = str(windows[0].up_instrument.id)
        up0_quotes = catalog.query_quotes(instrument_ids=[up0_id])
        expected_up0 = len({t.ts_init for t in windows[0].ticks if str(t.instrument_id) == up0_id})
        assert len(up0_quotes) == expected_up0
        assert all(str(q.instrument_id) == up0_id for q in up0_quotes)
        assert [q.ts_init for q in up0_quotes] == sorted(q.ts_init for q in up0_quotes)

        mid_ts = up0_quotes[len(up0_quotes) // 2].ts_init
        ranged = catalog.query_quotes(
            instrument_ids=[up0_id],
            start=up0_quotes[0].ts_init,
            end=mid_ts,
        )
        assert 1 <= len(ranged) <= len(up0_quotes)
        assert all(q.ts_init <= mid_ts for q in ranged)

        # Summary & consolidation
        summary = catalog.summary()
        assert summary["catalog_path"] == str(catalog_dir)
        assert summary["instrument_count"] == 5
        assert summary["instrument_counts_by_type"] == {
            "BinaryOption": 4,
            "CurrencyPair": 1,
        }
        assert summary["parquet_file_count"] >= 5
        assert any("QuoteTick" in dt for dt in summary["data_types"])

        catalog.consolidate()
        assert len(catalog.query_quotes()) == len(expected_unique)

    def test_write_window_dataset_handles_unsorted_duplicates_and_reingest(
        self, tmp_path: Path
    ) -> None:
        catalog = PolymarketParquetCatalog(tmp_path / "dedupe_cat")
        spot = _make_spot_instrument("BTC")
        t0 = 1_750_000_000 * NS_PER_SEC
        t1 = t0 + 300 * NS_PER_SEC
        up = _make_binary_option("0xdedupe01", "up", "Up", t0, t1, symbol="BTC", interval_mins=5)
        dn = _make_binary_option("0xdedupe01", "dn", "Down", t0, t1, symbol="BTC", interval_mins=5)

        # Intentionally unsorted with duplicate ts_init
        ticks = [
            _spot_quote(spot.id, 95_010.0, t0 + 2 * NS_PER_SEC),
            _spot_quote(spot.id, 95_000.0, t0),
            _spot_quote(spot.id, 95_001.0, t0),  # duplicate ts_init -> should keep 95_001.0
            _poly_quote(up.id, 0.50, 0.52, t0 + 10 * NS_PER_MS),
            _poly_quote(dn.id, 0.48, 0.50, t0 + 20 * NS_PER_MS),
        ]
        win = MarketWindow(
            window_idx=0,
            condition_id="0xdedupe01",
            regime="unit_test",
            start_ns=t0,
            end_ns=t1,
            spot_open=95_000.0,
            spot_close=95_010.0,
            spot_instrument=spot,
            up_instrument=up,
            down_instrument=dn,
            ticks=ticks,
        )

        stats1 = catalog.write_window_dataset([win])
        assert stats1.quotes_written == 4

        spot_quotes = catalog.query_quotes(instrument_ids=[str(spot.id)])
        assert len(spot_quotes) == 2
        assert spot_quotes[0].ts_init == t0
        assert spot_quotes[1].ts_init == t0 + 2 * NS_PER_SEC

        # Overlapping re-write with an additional timestamp merges cleanly without disjoint errors
        win2 = MarketWindow(
            window_idx=1,
            condition_id="0xdedupe01",
            regime="unit_test",
            start_ns=t0,
            end_ns=t1,
            spot_open=95_000.0,
            spot_close=95_020.0,
            spot_instrument=spot,
            up_instrument=up,
            down_instrument=dn,
            ticks=[
                _spot_quote(spot.id, 95_010.0, t0 + 2 * NS_PER_SEC),
                _spot_quote(spot.id, 95_020.0, t0 + 4 * NS_PER_SEC),
            ],
        )
        catalog.write_window_dataset([win2])
        merged_spot = catalog.query_quotes(instrument_ids=[str(spot.id)])
        assert len(merged_spot) == 3
        assert [q.ts_init for q in merged_spot] == [
            t0,
            t0 + 2 * NS_PER_SEC,
            t0 + 4 * NS_PER_SEC,
        ]
        catalog.consolidate()

    def test_ingest_pg_market_tape_roundtrip(self, pg_dsn: str, tmp_path: Path) -> None:
        """PG market_tape rows ingest into a ParquetDataCatalog and roundtrip back."""
        from poly_mm.db import connect as pg_connect
        from poly_mm.db import ensure_schema

        ws = 1_765_152_000
        we = ws + 300
        conn = pg_connect(pg_dsn)
        try:
            ensure_schema(conn)
            for sec in (0, 60, 120):
                ts_ms = (ws + sec) * 1000
                spot = 90_000.0 + sec
                conn.execute(
                    """
                    INSERT INTO market_tape (
                        ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
                        window_start_sec, window_end_sec, t_rel, btc_mid, spot_open,
                        up_bid, up_ask, dn_bid, dn_ask
                    ) VALUES (to_timestamp(%s / 1000.0), %s, '2026-12-08 00:00:00',
                              'POLY-TEST-BTC5M', 'BTC', 5, '0xing1', %s, %s, %s, %s, %s,
                              0.55, 0.56, 0.44, 0.45)
                    """,
                    (ts_ms, ts_ms, ws, we, float(sec), spot, spot),
                )
            conn.execute(
                """
                INSERT INTO window_results (
                    settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins,
                    condition_id, winner, resolution_source, side_traded, spot_open, spot_close,
                    up_shares, dn_shares, merged_shares, total_cost, total_fees, payout,
                    net_pnl, cumulative_pnl, maker_fills, taker_fills, flips
                ) VALUES ('2026-12-08T00:05:00+00:00', '2026-12-08 08:05:00', 'LIVE',
                          'POLY-TEST-BTC5M', 'BTC', 5, '0xing1', 'Up', 'polymarket_clob', 'Up',
                          90000.0, 90120.0, 5.0, 0.0, 0.0, 3.0, 0.0, 5.0, 2.0, 2.0, 1, 0, 0)
                """,
            )
        finally:
            conn.close()

        catalog = PolymarketParquetCatalog(tmp_path / "tape_cat")
        summary = catalog.ingest_pg_market_tape(pg_dsn, symbol="BTC", interval_mins=5)
        assert summary.rows_read == 3
        assert summary.windows_ingested == 1
        assert summary.instruments_written >= 3
        assert summary.quotes_written > 0
        assert "0xing1" in summary.condition_ids

        windows = catalog.load_windows(symbol="BTC", interval_mins=5)
        assert len(windows) == 1
        assert windows[0].condition_id == "0xing1"
        assert windows[0].winner == "Up"
        assert len(windows[0].ticks) == 9  # 3 timestamps x (spot, up, dn)

    def test_empty_catalog_and_missing_sqlite_edge_cases(self, tmp_path: Path) -> None:
        empty_cat = PolymarketParquetCatalog(tmp_path / "empty_cat")
        assert empty_cat.list_instruments() == []
        assert empty_cat.query_quotes() == []
        empty_stats = empty_cat.write_window_dataset([])
        assert empty_stats.windows_written == 0
        assert empty_stats.quotes_written == 0
        summary = empty_cat.summary()
        assert summary["instrument_count"] == 0
        assert summary["parquet_file_count"] == 0
        empty_cat.consolidate()

        import psycopg

        with pytest.raises(psycopg.Error):
            empty_cat.ingest_pg_market_tape(
                "postgresql://postgres:poly_mm@127.0.0.1:59999/poly_mm_unreachable"
            )
