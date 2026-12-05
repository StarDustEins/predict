# poly-mm

Production Polymarket Buy-Only Favorite-Side Market Making system built on **NautilusTrader 2.0** (`nautilus-trader==2.0.0rc10`), **Python 3.15**, and **`uv`**.

Implements an upgraded, low-latency version of the reverse-engineered `mo-money` / `almach` / `bosona` Buy-Only Favorite-Side MM architecture—combining Rust-core event-driven execution, sub-50ms Cancel-on-Move protection, FIFO-preserving lazy requoting, dynamic 2026 taker-fee math, and non-blocking gasless batch CTF Merge & Redeem recycling.

---

## Architecture Overview

```
Binance Spot WS (Json public bookTicker) ──┐
                                           ├──▶ NautilusTrader 2.0 LiveNode / BacktestEngine
Polymarket CLOB WS (Rolling Up/Down)     ──┘              │
                                                          ▼
                                            BuyOnlyFavoriteMMStrategy
                                              ├─ EwmaVolEstimator (causal 1s EWMA σ)
                                              ├─ SpotShockMonitor (500ms/1500ms + Dual-EMA chop)
                                              └─ WindowStateMachine (100% Buy-Only, zero-IO)
                                                          │
                                       RequestMerge ──────┴────── on_merge_confirmed
                                                          ▼
                                              BatchMergeRedeemWorker (async, non-blocking)
                                              ├─ PolymarketClientBackend (merge_multiple_positions)
                                              ├─ NautilusPositionBackend (PolymarketPositionClient)
                                              └─ DryRunRelayerBackend (paper/shadow)
```

- **NautilusTrader 2.0 Core**: Uses the flattened PyO3 Rust core (`LiveNode.builder(...)`, `BacktestEngine`, `StaticLatencyModel`, `ProbabilityPriceFeeModel`, `PolymarketDataClientFactory`, `PolymarketExecutionClientFactory` with `heartbeat_enabled=True`, and `BinanceDataClientFactory` with `BinanceSpotMarketDataMode.Json`).
- **Strict Separation of Concerns**: `WindowStateMachine` is pure, deterministic, and zero-IO; `BuyOnlyFavoriteMMStrategy` bridges NautilusTrader callbacks; `BatchMergeRedeemWorker` isolates all RPC/Relayer calls off the hot quoting loop.

---

## Repository Layout

```
.
├── config/
│   ├── btc_5m_small.json       # BTC 5m conservative sizing (25 / 100 sh, Θ=0.05)
│   ├── btc_5m_full.json        # BTC 5m full sizing (500 / 2000 sh, Θ=0.05)
│   ├── btc_15m.json            # BTC 15m horizon config (100 / 500 sh, Θ=0.05)
│   └── btc_1h.json             # BTC 1h horizon config (100 / 800 sh, Θ=0.01)
├── docs/
│   ├── mo_money_almach_bosona_research.md  # On-chain reverse-engineering, latency study & yecaoyun benchmark
│   └── nautilus_2_api_surface.md           # Verified NautilusTrader 2.0.0rc10 API reference
├── src/poly_mm/
│   ├── __init__.py             # Public package exports
│   ├── config.py               # Strict Pydantic v2 StrategyParams & PyO3 BuyOnlyMMConfig
│   ├── pricing.py              # Black-Scholes binary fair prob, Θ fee math, EWMA vol, shock/chop monitor
│   ├── state_machine.py        # Pure Buy-Only Favorite-Side MM WindowStateMachine
│   ├── strategy.py             # NautilusTrader 2.0 BuyOnlyFavoriteMMStrategy
│   ├── merge_worker.py         # Non-blocking gasless BatchMergeRedeemWorker + Relayer backends
│   ├── node.py                 # LiveNode builder, credential loader, doctor readiness checks
│   ├── backtest.py             # Real BacktestEngine multi-regime harness & 4-scenario latency ablation
│   └── cli.py                  # Typer + Rich `poly-mm` CLI
├── tests/
│   ├── test_strategy_core.py       # Pricing, state machine & Nautilus 2.0 strategy unit/integration tests
│   ├── test_execution_and_merge.py # BatchMergeRedeemWorker, LiveNode offline & config invariant tests
│   └── test_backtest_e2e.py        # End-to-end BacktestEngine, ablation, spot-file & CLI tests
└── archive/
    ├── legacy_v1/              # Archived pre-NautilusTrader v1 research & execution code
    └── twap-exec/              # Archived legacy TWAP execution subproject
```

---

## Strategy & Latency Architecture

1. **Cancel-on-Move (`<50ms` Fast Path)**:
   Every Binance Spot quote immediately runs an $O(1)$ shock check (500ms / 1500ms adverse spot moves + fair-value edge breach) on resting `BUILD` bids before any heavier book logic, firing an urgent `cancel_order(ClientOrderId)` plus a configurable post-shock cooldown to beat toxic takers sweeping stale Polymarket books 150–400ms later.
2. **Lazy Requote FIFO Protection**:
   Single-level best-bid pegging (`post_only=True`, at most one active maker bid per window) skips cancel/replace when price drift is within `lazy_requote_max_ticks` and age is under `lazy_requote_max_age_sec`, preserving exchange queue priority.
3. **100% Buy-Only + Gasless Batch Merge**:
   The strategy **never submits `SELL` orders**. Profit-taking (`TP_LOCK`) and stop-losses buy the opposite binary outcome token; once `min(up_shares, dn_shares) >= min_merge_shares`, `BatchMergeRedeemWorker` merges complete sets back into `$1.00` USDC in batched gasless Relayer transactions (12s merge cadence, 300s redeem cadence with `$1.50` dust filtering).
4. **Two-Stage Synthetic Stop-Loss with Dynamic $\Theta$ Fee**:
   - **Stage 1 Soft SL (Maker)**: Posts a post-only opposite-side bid at `1.00x` net inventory when drawdown breaches `soft_sl_loss_cents`.
   - **Stage 2 Hard SL (Taker IOC)**: Crosses with a slippage-capped IOC `BUY` on the opposite token only when all-in effective loss—incorporating the exact 2026 dynamic taker fee $\text{Fee} = \text{Shares} \cdot \Theta \cdot p \cdot (1 - p)$ ($\Theta = 0.05$ on 5m/15m, $\Theta = 0.01$ on 1h)—and opposite fair probability confirm reversal.
5. **Chop, Pyramid & MaxFlips Guards**:
   - **Zero Pre-Open**: No quoting before `min_open_sec` or after `entry_cutoff_sec` / `entry_cutoff_pct`.
   - **Pyramid Guard**: Blocks negative-EV `add_higher` chasing above `dominant_vwap + max_pyramid_cents`.
   - **Whipsaw Halting**: Stops new entries once `flips >= max_flips` (default `1`), `open_crosses >= max_open_crosses`, or causal dual-EMA crossover chop triggers.
6. **Production Deployment Latency (AWS `eu-west-1` Dublin)**:
   Deploy in **AWS `eu-west-1` (Dublin)** for **< 5ms RTT** to Polymarket's `eu-west-2` (London) matching engine (avoiding `eu-west-2` London geoblock restrictions while keeping total cancel RTT well under 50ms).

---

## Quickstart & CLI

### Installation

```bash
uv sync --dev
```

Copy `.env.example` to `.env` and populate your Polymarket CLOB + gasless Relayer credentials for live trading (`POLYMARKET_PRIVATE_KEY`, `POLYMARKET_API_KEY`, `POLYMARKET_API_SECRET`, `POLYMARKET_PASSPHRASE`, `POLYMARKET_RELAYER_API_KEY`, `POLYMARKET_RELAYER_API_KEY_ADDRESS`, `DEPLOY_REGION=eu-west-1`).

### CLI Commands

```bash
# 1. Inspect runtime versions (poly-mm, Python 3.15, NautilusTrader 2.0, polymarket-client)
uv run poly-mm version

# 2. Run live-readiness diagnostics, validate all config/*.json, and verify AWS eu-west-1 guidance
uv run poly-mm doctor

# 3. Run single-config NautilusTrader 2.0 BacktestEngine simulation
uv run poly-mm backtest --config config/btc_5m_small.json --windows 24 --cancel-latency-ms 50

# 4. Run 4-scenario latency & risk-guard ablation (2000ms baseline vs 50ms upgraded vs ablations)
uv run poly-mm backtest --config config/btc_5m_small.json --ablation --windows 16

# 5. Replay historical Binance 1s JSON spot bars ({ts: [o, h, l, c, v]})
uv run poly-mm backtest --config config/btc_5m_small.json --spot-file path/to/btc_1s.json --windows 12

# 6. Test gasless batch merge worker (dry-run by default; pass --no-dry-run for live Relayer)
uv run poly-mm test-merge --condition-id 0xabc --shares 10 --dry-run

# 7. Validate full LiveNode + BuyOnlyFavoriteMMStrategy + BatchMergeRedeemWorker wiring offline
uv run poly-mm live --config config/btc_5m_small.json --dry-run

# 8. Launch live trading (requires live credentials in .env / environment)
uv run poly-mm live --config config/btc_5m_small.json --backend auto
```

### Verification & Testing

```bash
uv run ruff check src/ tests/
uv run pytest -v
```
