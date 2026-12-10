# BTC 1h matched entry-clock replay

**Run date:** 2026-12-09. Inputs are read-only `/tmp/predict-horizon-dec09-remote.sqlite3` and official outcome labels `/tmp/predict-horizon-dec09-official.csv`.

The label file contains 65 resolved 1h IDs. HAR-owned tape covers 54 unique IDs, of which 52 have official labels and are replayed. Thirteen official IDs have no HAR-owned tape, and two HAR tape IDs have no matching official label. Replay requires both valid binary books, complement desync below 1.5¢, picked-side spread at most 3¢, visible ask depth of at least 5 shares, and one first qualifying entry per market.

## Paired clock and cost results

| Case | Trades / 52 HAR-labeled markets | Wins | Win rate | Mean entry minute | ROI | Net PnL at 5 shares |
|---|---:|---:|---:|---:|---:|---:|
| 24m baseline | 6 | 5 | 83.3% | 37.2 | +23.36% | $+4.73 |
| 30m baseline | 6 | 5 | 83.3% | 37.2 | +23.36% | $+4.73 |
| 35m published-clock reference | 6 | 5 | 83.3% | 40.0 | +20.98% | $+4.34 |
| 24m +1c slippage | 5 | 4 | 80.0% | 38.2 | +14.27% | $+2.50 |
| 30m +1c slippage | 5 | 4 | 80.0% | 38.2 | +14.27% | $+2.50 |
| 35m +1c slippage | 5 | 4 | 80.0% | 40.2 | +13.95% | $+2.45 |
| 24m RV60 sensitivity | 2 | 2 | 100.0% | 41.6 | +48.76% | $+3.28 |
| 30m RV60 sensitivity | 2 | 2 | 100.0% | 41.6 | +48.76% | $+3.28 |
| 35m RV60 sensitivity | 2 | 2 | 100.0% | 41.6 | +48.76% | $+3.28 |

Baseline paired-market overlap is 6/6 24m trades and 6/6 30m trades. In those pairs, both clocks selected the same winning/losing outcome in 6/6 markets. Mean 30m-minus-24m entry delay on paired markets is 0.0 minutes.

| Paired market | 24m entry minute / side / result | 30m entry minute / side / result |
|---|---|---|
| `0x01491476f3…` | 39.8m / Up / win | 39.8m / Up / win |
| `0x016ea65bd5…` | 31.0m / Down / loss | 31.0m / Down / loss |
| `0x0175990763…` | 45.4m / Down / win | 45.4m / Down / win |
| `0x01c19db259…` | 39.1m / Up / win | 39.1m / Up / win |
| `0x01cf147d80…` | 35.5m / Down / win | 35.5m / Down / win |
| `0x01dee3f5b7…` | 32.3m / Down / win | 32.3m / Down / win |

Fee is `0.01 × price × (1-price)`. Slippage cases rerun first-qualifying selection after adding 1¢ to asks and rechecking EV and price ceiling. Dollar PnL assumes a 5-share fill. This replay uses sampled quotes and visible top-level ask sizes, so it does not establish order-arrival latency or full market impact.

## Configuration and parity

The exact configuration key is `skip_settlement_utc_hours`, alongside `skip_utc_hours`. The deployed file sets both to `[0,8,16]`; settlement-hour gating applies to `window_end`, making the combined excluded start hours `{0,7,8,15,16,23}`. There is no `skip_settlement_hours_utc` key.

The replay uses the configured entry band `[0.66,0.94]`, probability-floor ramp from 0.72 at `entry_start_sec=1800` to 0.66 at `ramp_end_sec=2700`, 2¢ minimum EV, 3¢ max spread, complement threshold, theta=0.01, and one-entry rule. The 35m reference is the published backtest clock, while the deployed entry start is 30m. The published 24m and 35m backtest rows in the parent report use a different replay population and PnL metric, so their statistics do not provide quote-level parity. Additional gaps are consequential: tape is sampled rather than every state-machine update; this replay cannot re-evaluate fresh-spot age, live DVOL blend, IV/RV veto, 5m exhaustion, perp OFI chase, OBI veto, inflight timing, FAK slippage cap/order fill, odds sizing, or outer balance/session-risk gates. Results estimate qualified quote outcomes, not the live system’s actual participation or realized PnL. `p_fair_up` is read from the same tape row as its book timestamp. Source-input as-of timestamps are not archived in this table, so upstream feature non-leakage cannot be independently proven from this snapshot.

## Volatility sensitivity

RV60 sensitivity rescales the logged HAR-owned Student-t fair-value z using the last preceding BTC intel snapshot no more than 30 seconds old. It is a sensitivity on already-RV60-floor/IV-mixed logged fair values, not a deployed-config delta. The tape does not retain all HAR inputs needed to reconstruct a clean no-floor counterfactual. Small sample sizes make the apparent higher ROI inconclusive.

## Reproduction

```sh
uv run --with scipy python scripts/research_1h_entry_verified.py --db /tmp/predict-horizon-dec09-remote.sqlite3 --labels /tmp/predict-horizon-dec09-official.csv --report /tmp/entry_1h_verified_recheck.md
```
