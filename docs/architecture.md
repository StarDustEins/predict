# Poly-MM NautilusTrader 2.0 Architecture

`poly-mm` is structured around **NautilusTrader 2.0** (`nautilus-trader[visualization]>=2.0.0rc10`) so every strategy, dataset, persistence backend, backtest run, portfolio metric, and visual tearsheet is managed through the framework.

## Package Layout (`src/poly_mm/`)

```text
src/poly_mm/
├── core/                         # Shared domain config, 60s TWAP pricing, sizing & regimes
│   ├── __init__.py               # StrategyParams, BuyOnlyMMConfig, binary_fair_prob_up, SpotTwapTracker
│   └── regimes/__init__.py       # MultiTimeframeMAEngine, MtfTrendEngine, ChopRegimeMonitor, CrossAsset, Session
├── strategies/                   # Per-strategy NautilusTrader Strategy hierarchy & registry
│   ├── base.py                   # BasePolymarketStrategy(nautilus_trader.trading.Strategy)
│   ├── registry.py               # StrategyRegistry, default_registry(), ImportableStrategyConfig builder
│   ├── shadow.py                 # Generic ShadowPaper wrapper for any registered strategy
│   ├── favorite_mm/              # FavoriteMMStrategy
│   ├── pure_poly/                # PurePolyStrategy (Zero-Binance FLB + Two-Tranche L1+L0)
│   ├── mtf_sniper/               # MtfSniperStrategy
│   ├── har_mr_1h/                # HarMr1hStrategy (BTC 1h HAR-Parkinson + Pre-Open MR)
│   ├── preopen_mr_5m/            # PreOpenMr5mStrategy (-70s..-65s MR + Module B TWAP probes)
│   └── twap_endgame/             # TwapEndgameStrategy (15m/1h/4h 60s TWAP variance-collapse)
├── data/                         # Native NautilusTrader ParquetDataCatalog, Streaming & DB backends
│   ├── catalog.py                # PolymarketParquetCatalog (SQLite market_tape <-> ParquetDataCatalog)
│   ├── database.py               # DatabaseBackendConfig (memory/postgres/redis), StreamingRecordConfig
│   └── __init__.py               # Re-exports PolymarketParquetCatalog, DB configs, TradeStore
├── analytics/                    # Native PortfolioAnalyzer metrics & nautilus_trader[visualization]
│   ├── metrics.py                # NautilusMetricsReport, analyze_backtest_engine, PortfolioAnalyzer stats
│   ├── visualization.py          # Default Plotly HTML / Kaleido PNG tearsheets (create_tearsheet)
│   └── catalog_backtest.py       # run_framework_backtest (BacktestEngine + Catalog + Metrics + Tearsheet)
├── live/                         # LiveNode, Multi-Strategy ServiceManifest, Relayer & Telegram
│   └── __init__.py               # LiveNode, ServiceManifest, BatchMergeRedeemWorker, TelegramNotifier
└── cli.py                        # Typer CLI: service, backtest, visualize, strategies, catalog-ingest
```

> Backward-compatible top-level modules (`config.py`, `strategy.py`, `backtest.py`, `paper.py`, `service.py`, `node.py`, `storage.py`, etc.) remain intact so existing scripts, tests, and systemd units continue to work without breaking imports.

## Key Workflows

### 1. Registering & Managing Strategies (`StrategyRegistry`)
```bash
poly-mm strategies
```
Every strategy is a concrete `nautilus_trader.trading.Strategy` subclass under `src/poly_mm/strategies/<name>/strategy.py` registered in `default_registry()`. Adding a new strategy requires only a new subclass implementing `_build_window_state_machine(...)` + `register_strategy(...)` — usable automatically in live mode, shadow paper mode, `ImportableStrategyConfig` (`LiveNode` / `BacktestNode`), and backtests.

### 2. Data Recording, ParquetDataCatalog & Database Backends
- **ParquetDataCatalog**: Ingest recorded Polymarket SQLite `market_tape` directly into native NautilusTrader Parquet files (`BinaryOption` + `CurrencyPair` + `QuoteTick`):
  ```bash
  poly-mm catalog-ingest --db /var/lib/poly-mm/trades.db --catalog data/catalog --symbol BTC --interval-mins 5
  ```
- **Database & Streaming Config**: Configure via `ServiceManifest` (`database` / `streaming` blocks) or environment variables (`NAUTILUS_CACHE_BACKEND=memory|postgres|redis`, `NAUTILUS_DB_HOST`, `NAUTILUS_DB_PORT`, `NAUTILUS_DB_USER`, `NAUTILUS_DB_PASSWORD`, `NAUTILUS_DB_NAME`) using native `CacheConfig`, `PostgresCacheConfig`, `RedisCacheConfig`, `StreamingConfig`, and `DataCatalogConfig`.

### 3. Framework Backtests, PortfolioAnalyzer Metrics & Default Visualization
```bash
# Run native BacktestEngine + PortfolioAnalyzer metrics + interactive Plotly HTML tearsheet
poly-mm visualize --config config/research/btc_5m_pure_taker_canary.json --windows 16 --output data/reports/pure5m.html

# Or via backtest with optional --catalog and --tearsheet flags
poly-mm backtest --config config/research/btc_15m_twap_endgame_live.json --catalog data/catalog --tearsheet data/reports/twap15m.html
```
