# BTC 15m Convex ask-cap replication audit

The reported +$23.28 cell could not be independently reproduced. `alpha_convex_reversal_report.md` sections 2, 4.2 and 6.2 publish a 0.45 baseline of 38 entries across 84 windows, 39.5% hit rate (15 wins and 23 losses implied), +$14.01 net PnL, +10.3% ROI and $24.20 max drawdown. The 0.495 row publishes +$23.28 net and +13.6% ROI, a reported change of +$9.27 and +3.3 percentage points. The baseline's gate-eligible count, gross PnL, costs and fees were unpublished. The candidate's eligible and entered counts, wins and losses, hit rate, gross PnL, costs, fees, drawdown and per-condition pairing were unpublished. Rounded ROI alone cannot recover those fields.

The original report specifies `live_trades_20261209.db`, `BTCUSDT_1m.jsonl`, causal BTC spot enrichment and HAR warm-up, with 240 ms insert and 100 ms update/cancel latency, fill model parameter 0.35, fee parameter 0.05 and L1 liquidity consumption. The named inputs and original sweep runner were not found in the project, sibling workspaces, local crypto project tree, temporary files or named Git history. The filtered Dec 9 snapshot has 84 Pure book conditions in the same calendar span. All Pure rows lack BTC spot. Across strategy sources there are 51,466 non-null BTC mid rows and 83 conditions with positive spot. This establishes coverage on the filtered snapshot. Exact condition and enriched event stream identity remain unverified.

The local paper config uses a 0.02 taker slip cap. `src/poly_mm/convex_reversal.py:883` tests the observed ask against `entry_max_price`. Lines 948–972 compute an EV-constrained FAK limit after that test. With the engine's cent tick, 0.495 adds asks 0.46 through 0.49, and the maximum possible submitted limit moves from 0.47 to 0.51 on cent-grid quotes. The actual EV cap can lower the submitted limit, and the arrival book determines execution. A wider band may also change the first entry on a shared window. Exact replication needs the original inputs and runner, with gate eligibility, limits and fills recorded by condition for each cap.

Run the coverage check in `sqlite3 -readonly /tmp/predict-horizon-dec09-remote.sqlite3`. Expected result is `84|0|51466|83`.

```sql
WITH tape AS (
  SELECT * FROM market_tape WHERE interval_mins=15
    AND window_start_sec>=unixepoch('2026-12-07 19:00:00')
    AND window_start_sec<unixepoch('2026-12-08 19:30:00')
), pure AS (
  SELECT DISTINCT condition_id FROM tape WHERE strategy_id='POLY-PURE-BTC15M'
)
SELECT count(DISTINCT tape.condition_id),
       count(CASE WHEN strategy_id='POLY-PURE-BTC15M' THEN btc_mid END),
       count(btc_mid), count(DISTINCT CASE WHEN btc_mid>0 THEN tape.condition_id END)
FROM tape JOIN pure USING(condition_id);
```
