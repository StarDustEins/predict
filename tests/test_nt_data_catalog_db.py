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
    CatalogIngestSummary,
    CatalogWriteStats,
    DatabaseBackendConfig,
    NautilusPersistenceBundle,
    PolymarketParquetCatalog,
    StreamingRecordConfig,
    build_file_writer_config,
    build_persistence_bundle,
)
from poly_mm.storage import TradeStore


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

    def test_ingest_sqlite_market_tape_roundtrip(self, tmp_path: Path) -> None:
        db_path = tmp_path / "trades.db"
        store = TradeStore(db_path)
        try:
            base_sec = 1_760_000_000
            windows_spec = [
                ("0xtape_win_0", base_sec, base_sec + 300, 96_000.0),
                ("0xtape_win_1", base_sec + 300, base_sec + 600, 96_200.0),
            ]
            for cond_id, w_start, w_end, open_px in windows_spec:
                for step in range(4):
                    ts_ms = (w_start + step * 10) * 1000
                    ok = store.record_market_tape(
                        ts_ms=ts_ms,
                        symbol="BTC",
                        interval_mins=5,
                        condition_id=cond_id,
                        window_start_sec=w_start,
                        window_end_sec=w_end,
                        t_rel=float(step * 10),
                        btc_mid=open_px + step * 5.0,
                        eth_mid=3_200.0 + step * 0.5,
                        spot_open=open_px,
                        up_bid=0.50 + step * 0.01,
                        up_ask=0.52 + step * 0.01,
                        dn_bid=0.47 - step * 0.01,
                        dn_ask=0.49 - step * 0.01,
                        sigma_1m_bps=18.5,
                        p_fair_up=0.52 + step * 0.01,
                        phase="ACTIVE",
                        strategy_id="btc_5m_core",
                    )
                    assert ok is True

            # Add an unrelated symbol/interval row to confirm filtering
            store.record_market_tape(
                ts_ms=(base_sec + 5) * 1000,
                symbol="ETH",
                interval_mins=15,
                condition_id="0xeth_other",
                window_start_sec=base_sec,
                window_end_sec=base_sec + 900,
                t_rel=5.0,
                btc_mid=96_000.0,
                eth_mid=3_205.0,
                spot_open=3_200.0,
                up_bid=0.49,
                up_ask=0.51,
                dn_bid=0.49,
                dn_ask=0.51,
            )
            store.flush(timeout_sec=5.0)
        finally:
            store.close()

        catalog = PolymarketParquetCatalog(tmp_path / "tape_catalog")
        summary = catalog.ingest_sqlite_market_tape(db_path, symbol="BTC", interval_mins=5)
        assert isinstance(summary, CatalogIngestSummary)
        assert summary.symbol == "BTC"
        assert summary.interval_mins == 5
        assert summary.rows_read == 8
        assert summary.windows_ingested == 2
        assert summary.instruments_written == 5  # BTCUSDT.BINANCE + 2x (Up, Down)
        assert summary.quotes_written == 24  # 8 rows x 3 quotes (spot + up + dn)
        assert summary.condition_ids == ("0xtape_win_0", "0xtape_win_1")

        instruments = catalog.list_instruments()
        assert len(instruments) == 5
        assert any(
            isinstance(i, CurrencyPair) and str(i.id) == "BTCUSDT.BINANCE"
            for i in instruments
        )
        binary_opts = [i for i in instruments if isinstance(i, BinaryOption)]
        assert len(binary_opts) == 4
        assert {str(i.id) for i in binary_opts} == {
            "0xtape_win_0-up.POLYMARKET",
            "0xtape_win_0-dn.POLYMARKET",
            "0xtape_win_1-up.POLYMARKET",
            "0xtape_win_1-dn.POLYMARKET",
        }

        all_quotes = catalog.query_quotes()
        assert len(all_quotes) == 24
        spot_quotes = catalog.query_quotes(instrument_ids=["BTCUSDT.BINANCE"])
        assert len(spot_quotes) == 8
        up0_quotes = catalog.query_quotes(instrument_ids=["0xtape_win_0-up.POLYMARKET"])
        assert len(up0_quotes) == 4
        assert float(up0_quotes[0].bid_price) == pytest.approx(0.50)
        assert float(up0_quotes[0].ask_price) == pytest.approx(0.52)

        # Verify limit_windows works cleanly on a fresh catalog
        limited_catalog = PolymarketParquetCatalog(tmp_path / "tape_catalog_limited")
        limited = limited_catalog.ingest_sqlite_market_tape(
            db_path,
            symbol="BTC",
            interval_mins=5,
            limit_windows=1,
        )
        assert limited.windows_ingested == 1
        assert limited.rows_read == 4
        assert limited.condition_ids == ("0xtape_win_0",)
        assert limited.instruments_written == 3
        assert limited.quotes_written == 12

        # Verify ETH ingestion picks eth_mid and creates ETHUSDT.BINANCE
        eth_catalog = PolymarketParquetCatalog(tmp_path / "tape_catalog_eth")
        eth_summary = eth_catalog.ingest_sqlite_market_tape(db_path, symbol="ETH", interval_mins=15)
        assert eth_summary.windows_ingested == 1
        assert "ETHUSDT.BINANCE" in eth_summary.instrument_ids
        eth_spot_quotes = eth_catalog.query_quotes(instrument_ids=["ETHUSDT.BINANCE"])
        assert len(eth_spot_quotes) == 1
        assert float(eth_spot_quotes[0].bid_price) == pytest.approx(3_204.99, abs=0.05)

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

        with pytest.raises(FileNotFoundError):
            empty_cat.ingest_sqlite_market_tape(tmp_path / "does_not_exist.db")
