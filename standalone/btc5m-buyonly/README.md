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
