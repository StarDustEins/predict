# btc5m-buyonly

Standalone, SQLite-backed Polymarket **BTC 5m Buy-Only Favorite-Side Market Making** application built on NautilusTrader 2.0.

Preserves the exact December 6, 2026 profit-period strategy core (`pricing`, `sizing`, `ma_regime`, `state_machine`, `merge_worker`) with zero main-repository coupling, no PostgreSQL/FastAPI dependencies, and hardened SQLite WAL persistence.

## Included Strategy Configs

- `configs/btc_5m_dec6_segment1.json`: Exact 1:1 copy of `segment1/config/btc_5m_compounding_ma_merge.json` (C7 Buffett-Kelly compounding + Multi-Timeframe MA regime + fast Merge/Redeem).
- `configs/btc_5m_dec6am_v42.json`: Exact Dec 6 morning `v4.2` parameters (fixed `5/10` shares, `entry_max_price=0.92`, `max_fair_overpay=-0.02`, `ma_enabled=false`, `dynamic_sizing_enabled=false`, `tp_max_opp_price=0.08`, `max_flips=0`).

## Installation

```bash
uv sync
```

Or run directly with `PYTHONPATH=src`:

```bash
cp .env.example .env
btc5m-buyonly doctor
```

## CLI Commands

Only 4 focused commands are provided (default SQLite path: `./data/trades.db`):

1. **Diagnostics**:
   ```bash
   btc5m-buyonly doctor
   ```
2. **Real-Time Paper Trading** (live Binance + Polymarket feeds, Nautilus `SandboxExecutionClient`, zero real orders):
   ```bash
   btc5m-buyonly paper --config configs/btc_5m_dec6am_v42.json --dry-run
   btc5m-buyonly paper --config configs/btc_5m_dec6_segment1.json --db-path data/trades.db
   ```
3. **Live Trading**:
   ```bash
   btc5m-buyonly live --config configs/btc_5m_dec6am_v42.json --dry-run
   btc5m-buyonly live --config configs/btc_5m_dec6_segment1.json --backend auto --db-path data/trades.db
   ```
4. **SQLite Trade Ledger Stats** (safe read-only query while bot is running):
   ```bash
   btc5m-buyonly stats --db-path data/trades.db
   ```

## SQLite Persistence (`TradeStore`)

- Backward-compatible `fills`, `window_results`, and `capital_events` tables (reads existing `trades.db` directly).
- `window_results` uses `ON CONFLICT(mode, condition_id) DO UPDATE SET ...` to preserve primary key `id` ordering.
- `runtime_state` table persists `peak_equity_usdc` (HWM) asynchronously on updates and automatically restores `initial_peak_equity_usdc` across restarts.
- Background writer drains micro-batches and executes `PRAGMA wal_checkpoint(TRUNCATE)` on `close(wait_sec=5.0)`.

## December 12 execution review

Start with the [session and latency audit](research/SESSIONS.md). It separates
the existing AB3 blackouts and rolling RTT pause from the experimental IOC
timeouts, and compares Maker functions within the same hours.

See the [BTC 5m latency audit and paper runbook](research/AB4.md) for the
[AB4 paper experiment](configs/btc_5m_ab4_paper.json). Its default route buys once
with a capped IOC and holds to settlement without TP or SL. Guarded entries are
blocked in live mode. The historical results do not establish a durable edge.

[AB5 paper configuration](configs/btc_5m_ab5_paper.json) keeps the single capped
entry and allows one opposite IOC after a sustained loss. Read the
[AB5 replay results and paper runbook](research/AB5.md) before testing.
The 100 ms book replay was profitable at 500 ms simulated execution, with most
gains concentrated in four days. Both samples lost money at 2 s execution.
Use an isolated paper database and check final results with `research/paper_score.py`.

The [single-order trial audit](research/AB5_LIVE.md) covers the isolated
BTC 5m pilot and real order acknowledgements, fills and cancellation timing.
The pilot is separate from the normal CLI. Its order reservations must survive
restarts. Never delete them to retry a missed or rejected order.

[Original LIVE versus AB5](research/ORIGINAL_VS_AB5.md) reconciles the
December 6 fills with the venue, tests the archived production engine against
the same markets as AB5 and measures missed fills against actual orders.
Run `research/compare_report.py` after replay for an interactive offline chart.

[AB6 replay and paired paper diagnostics](research/AB6.md) tests the
[AB6 paper configuration](configs/btc_5m_ab6_paper.json) against both baselines.
The report separates additional fills from displaced trades, tests delaying
the cutoff alone and records feed freshness before submission. No live trial
is enabled by this configuration.

[Almach BTC 5m review and offline experiments](research/ALMACH_1212.md) covers the December 6–12 wallet refresh, paired live windows and four replay candidates.

[Almach inventory and fill analysis](research/ALMACH_MICRO.md) extends attribution to November 23, tests matched passive prints and records the isolated IOC replay.

[Almach execution timing and original exit comparison](research/ALMACH_CLOCK.md) reconstructs wallet fills, tests late high-price trades and compares exits after identical original entries. It includes a finite public market capture with no order submission.

[BTC 5m net returns and execution sensitivity](research/PROFIT_CHECK.md) compares 420 previously unused windows in eligible hours, with the original strategy, the capped momentum IOC and a no-position baseline.

[December 12 minimum-notional execution test](research/MOMENTUM_ONCE.md) records the expired one-shot trial, account position checks and the zero-order result.

[Minimum-notional follow-up](research/MOMENTUM_FOLLOW.md) compares 900 historical markets, the refreshed public wallet and a timestamped filter on the original strategy.

[Almach order sizes and queue replay](research/ALMACH_SIZE.md) links public fills to submitted quantities, evaluates passive execution and describes the finite public paper trial.
