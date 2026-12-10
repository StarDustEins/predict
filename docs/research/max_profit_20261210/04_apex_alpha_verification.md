# 04 — ApexAlpha Production State-Machine Replay Verification

- **Verified Engine**: Actual production [`ApexAlphaStateMachine`](../../../src/poly_mm/apex_alpha.py) + [`compute_calibrated_kelly_shares`](../../../src/poly_mm/intel.py)
- **Verified Configs**: `btc_15m_apex_alpha_paper.json`, `btc_1h_apex_alpha_paper.json`, `eth_5m_apex_alpha_paper.json`, `btc_4h_apex_alpha_paper.json`
- **Frozen Snapshot**: `data/research/pg_snapshot_20261210/` + `data/research/convex495_20261209/official.csv`
- **Reproducible Script**: [`scripts/verify_apex_alpha_replay.py`](../../../scripts/verify_apex_alpha_replay.py) (`uv run python scripts/verify_apex_alpha_replay.py`)
- **Zero Lookahead & Realism**: Strictly causal `HarMr1hTracker` closed 1m bars, backward `MarketIntelSnapshot` join (`<= 180s`), dynamic FAK limit prices checked against future L1 `market_tape` asks + L1 `ask_sz` caps, and exact Polymarket taker fees (`theta=0.05` on 5m/15m, `0.01` on 1h/4h).

---

## 1. Dataset & Sleeve Configuration Summary

| Sleeve | Config File | Live+GT Windows | Frozen Excluded | Train (60%) | OOS (40%) | Taker `theta` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `BTC_15M` (`convex_dislocation`) | `btc_15m_apex_alpha_paper.json` | 282 | 9 | 169 | 113 | `0.05` |
| `BTC_1H` (`calibrated_har_fav`) | `btc_1h_apex_alpha_paper.json` | 74 | 0 | 44 | 30 | `0.01` |
| `ETH_5M` (`open_fav_momentum`) | `eth_5m_apex_alpha_paper.json` | 592 | 68 | 355 | 237 | `0.05` |
| `BTC_4H` (`calibrated_har_fav`) | `btc_4h_apex_alpha_paper.json` | 14 | 1 | 8 | 6 | `0.01` |

---

## 2. Per-Sleeve & Combined Latency Stress Matrix (`$100` Equity Reference)

| Sleeve | Latency | Train (`N / WR / PnL / ROI`) | OOS (`N / WR / PnL / ROI`) | Full (`N / WR / PnL / ROI`) | Full `$/day` | OOS `$/day` | FAK Fill% |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: |
| `BTC_15M` | `L500` | 104 / 39.4% / `$+53.89` / `+25.2%` | 76 / 43.4% / `$+56.72` / `+37.2%` | 180 / 41.1% / `$+110.60` / `+30.2%` | `$+34.47` | `$+48.18` | 75.6% |
| `BTC_15M` | `L1500` | 103 / 35.9% / `$+34.78` / `+16.4%` | 77 / 45.5% / `$+76.37` / `+49.7%` | 180 / 40.0% / `$+111.15` / `+30.4%` | `$+34.64` | `$+64.88` | 70.9% |
| `BTC_15M` | `L3000` | 104 / 36.5% / `$+52.41` / `+25.0%` | 74 / 47.3% / `$+78.52` / `+53.6%` | 178 / 41.0% / `$+130.93` / `+36.8%` | `$+40.81` | `$+66.71` | 70.1% |
| `BTC_1H` | `L500` | 19 / 78.9% / `$+12.05` / `+15.5%` | 7 / 71.4% / `$+2.12` / `+8.2%` | 26 / 76.9% / `$+14.17` / `+13.6%` | `$+4.60` | `$+1.82` | 81.2% |
| `BTC_1H` | `L1500` | 19 / 78.9% / `$+12.33` / `+15.1%` | 7 / 71.4% / `$+2.12` / `+8.2%` | 26 / 76.9% / `$+14.46` / `+13.4%` | `$+4.69` | `$+1.82` | 78.8% |
| `BTC_1H` | `L3000` | 19 / 78.9% / `$+12.83` / `+15.4%` | 7 / 71.4% / `$+2.12` / `+8.2%` | 26 / 76.9% / `$+14.95` / `+13.7%` | `$+4.85` | `$+1.82` | 78.8% |
| `ETH_5M` | `L500` | 53 / 49.1% / `$-23.06` / `-15.1%` | 184 / 62.5% / `$+37.91` / `+7.1%` | 237 / 59.5% / `$+14.86` / `+2.2%` | `$+7.95` | `$+33.09` | 65.7% |
| `ETH_5M` | `L1500` | 53 / 49.1% / `$-23.06` / `-15.1%` | 184 / 62.5% / `$+37.91` / `+7.1%` | 237 / 59.5% / `$+14.86` / `+2.2%` | `$+7.95` | `$+33.09` | 65.7% |
| `ETH_5M` | `L3000` | 53 / 49.1% / `$-23.06` / `-15.1%` | 179 / 61.5% / `$+32.40` / `+6.3%` | 232 / 58.6% / `$+9.34` / `+1.4%` | `$+5.00` | `$+28.28` | 66.1% |
| `BTC_4H` | `L500` | 3 / 100.0% / `$+4.28` / `+36.5%` | 2 / 50.0% / `$-4.01` / `-44.5%` | 5 / 80.0% / `$+0.27` / `+1.3%` | `$+0.14` | `$-6.01` | 83.3% |
| `BTC_4H` | `L1500` | 3 / 100.0% / `$+4.28` / `+36.5%` | 2 / 50.0% / `$-4.01` / `-44.5%` | 5 / 80.0% / `$+0.27` / `+1.3%` | `$+0.14` | `$-6.01` | 83.3% |
| `BTC_4H` | `L3000` | 3 / 100.0% / `$+4.28` / `+36.5%` | 2 / 50.0% / `$-4.01` / `-44.5%` | 5 / 80.0% / `$+0.27` / `+1.3%` | `$+0.14` | `$-6.01` | 83.3% |
| **COMBINED (4 Sleeves)** | **`L500`** | **179 / 47.5% / `$+47.16` / `+10.3%`** | **269 / 57.2% / `$+92.75` / `+12.8%`** | **448 / 53.3% / `$+139.90` / `+11.8%`** | **`$+43.37`** | **`$+76.32`** | **70.3%** |
| **COMBINED (4 Sleeves)** | **`L1500`** | **178 / 45.5% / `$+28.34` / `+6.2%`** | **270 / 57.8% / `$+112.39` / `+15.5%`** | **448 / 52.9% / `$+140.73` / `+11.9%`** | **`$+43.63`** | **`$+92.48`** | **68.5%** |
| **COMBINED (4 Sleeves)** | **`L3000`** | **179 / 45.8% / `$+46.46` / `+10.2%`** | **262 / 57.6% / `$+109.04` / `+15.6%`** | **441 / 52.8% / `$+155.50` / `+13.4%`** | **`$+48.21`** | **`$+89.72`** | **68.5%** |

---

## 3. Cash-Locked Multi-Sleeve Kelly + CPPI Compounding Replay (`$100` & `$200`)

All 4 sleeves share a single real-time bankroll with exact chronological cash locking while windows are open and live HWM CPPI drawdown braking injected via `set_bankroll_context` on every tick:

| Split | Start Bankroll | Latency | Trades | Win Rate | End Equity | Net PnL | Bankroll Ret% | Cost ROI% | `$/day` | Max DD% |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FULL` | `$100` | `L500` | 417 | 53.2% | **`$240.74`** | **`$+140.74`** | `+140.7%` | `+9.8%` | **`$+43.49`** | `23.7%` |
| `FULL` | `$100` | `L1500` | 433 | 53.3% | **`$245.91`** | **`$+145.91`** | `+145.9%` | `+9.7%` | **`$+45.09`** | `23.8%` |
| `FULL` | `$100` | `L3000` | 436 | 53.7% | **`$273.40`** | **`$+173.40`** | `+173.4%` | `+11.3%` | **`$+53.58`** | `23.6%` |
| `FULL` | `$200` | `L500` | 458 | 54.4% | **`$440.57`** | **`$+240.57`** | `+120.3%` | `+10.4%` | **`$+74.34`** | `24.3%` |
| `FULL` | `$200` | `L1500` | 463 | 54.4% | **`$553.24`** | **`$+353.24`** | `+176.6%` | `+14.5%` | **`$+109.16`** | `23.4%` |
| `FULL` | `$200` | `L3000` | 454 | 54.0% | **`$553.63`** | **`$+353.63`** | `+176.8%` | `+15.0%` | **`$+109.28`** | `24.3%` |
| `OOS` | `$100` | `L500` | 251 | 57.8% | **`$188.36`** | **`$+88.36`** | `+88.4%` | `+11.7%` | **`$+72.70`** | `24.5%` |
| `OOS` | `$100` | `L1500` | 242 | 57.0% | **`$175.26`** | **`$+75.26`** | `+75.3%` | `+10.5%` | **`$+61.93`** | `24.4%` |
| `OOS` | `$100` | `L3000` | 240 | 57.1% | **`$176.15`** | **`$+76.15`** | `+76.2%` | `+10.7%` | **`$+62.66`** | `23.9%` |
| `OOS` | `$200` | `L500` | 235 | 56.6% | **`$282.42`** | **`$+82.42`** | `+41.2%` | `+9.3%` | **`$+67.82`** | `23.8%` |
| `OOS` | `$200` | `L1500` | 260 | 57.3% | **`$355.97`** | **`$+155.97`** | `+78.0%` | `+12.9%` | **`$+128.34`** | `24.5%` |
| `OOS` | `$200` | `L3000` | 274 | 58.8% | **`$427.11`** | **`$+227.11`** | `+113.6%` | `+17.4%` | **`$+186.88`** | `19.8%` |

---

## 4. Per-UTC-Day Breakdown (`FULL`, `$100` Cash-Locked Kelly, `L1500`)

| UTC Date | Trades | WR% | `BTC_15M` PnL | `BTC_1H` PnL | `ETH_5M` PnL | `BTC_4H` PnL | **Total PnL** | Cost ROI% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2026-12-06` | 9 | 33.3% | `$-3.42` | `$-1.92` | `$+0.00` | `$+0.00` | **`$-5.35`** | `-26.3%` |
| `2026-12-07` | 82 | 50.0% | `$+63.39` | `$+10.06` | `$+0.00` | `$+0.00` | **`$+73.44`** | `+33.6%` |
| `2026-12-08` | 119 | 55.5% | `$+62.05` | `$+7.47` | `$+16.55` | `$+5.03` | **`$+91.11`** | `+19.2%` |
| `2026-12-09` | 212 | 53.8% | `$+1.92` | `$+3.46` | `$-8.04` | `$-10.83` | **`$-13.50`** | `-1.8%` |
| `2026-12-10` | 11 | 63.6% | `$-5.54` | `$+0.00` | `$+5.75` | `$+0.00` | **`$+0.21`** | `+0.4%` |

### Per-Sleeve Contribution (`FULL`, `$100` Cash-Locked Kelly, `L1500`)

| Sleeve | Trades | Tranche-2 Fills | WR% | Avg Fill Px | Avg Shares | Total Cost | Cost Share% | Net PnL | Cost ROI% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BTC_15M` | 176 | 45 | 39.8% | 0.292 | 10.2 | `$513.60` | 34.0% | **`$+118.40`** | `+23.1%` |
| `BTC_1H` | 29 | 0 | 72.4% | 0.683 | 7.2 | `$148.94` | 9.9% | **`$+19.06`** | `+12.8%` |
| `ETH_5M` | 224 | 0 | 61.2% | 0.580 | 6.2 | `$818.74` | 54.2% | **`$+14.26`** | `+1.7%` |
| `BTC_4H` | 4 | 0 | 75.0% | 0.765 | 9.8 | `$29.80` | 2.0% | **`$-5.80`** | `-19.5%` |

> **CPPI Drawdown Brake Note**: When portfolio drawdown exceeds `22%` (`dd_mult = 0.40x`), low-edge `ETH_5M` (`kelly_fraction = 0.15`) naturally throttles below the `5`-share minimum order size (`kelly_risk_pct < 0.015`), pausing ETH 5m turnover while preserving capital for higher-EV `BTC_15M` (`+30%` ROI) and `BTC_1H` (`+13%` ROI) recovery trades.

---

## 5. Built-In 20s Frozen-Book Guard Self-Protection Check (`L1500`)

Comparing clean (frozen-excluded) replay against raw unfiltered tape (including Dec 8–9 WS feed stalls) to verify `ApexAlphaStateMachine`'s internal 20s frozen-book guard:

| Sleeve | Unfiltered Windows | Clean Replay (`N / PnL`) | Unfiltered Replay (`N / PnL`) | Delta Trades |
| :--- | ---: | :--- | :--- | ---: |
| `BTC_15M` | 291 | 180 (`+111.15`) | 180 (`+111.15`) | +0 |
| `BTC_1H` | 74 | 26 (`+14.46`) | 26 (`+14.46`) | +0 |
| `ETH_5M` | 660 | 237 (`+14.86`) | 238 (`+17.09`) | +1 |
| `BTC_4H` | 15 | 5 (`+0.27`) | 5 (`+0.27`) | +0 |
