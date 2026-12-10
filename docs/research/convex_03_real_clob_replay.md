# Research Task 3: Real Polymarket CLOB Underdog Microstructure, Live-Tape BTC/ETH MA-Bounce Replay & Almach Whale Forensics

**Date:** 2026-12-08  
**Reproducible Script:** [`scripts/research_convex_real_clob.py`](../../scripts/research_convex_real_clob.py) (`uv run python scripts/research_convex_real_clob.py`)  
**Dataset:** 100% real Polymarket L1 CLOB tick-by-tick orderbooks (`up_bid`, `up_ask`, `dn_bid`, `dn_ask`) across **1,747 deduplicated resolved windows** (Nov 28–30 SQLite live series + Dec 6–7 `gcp_live_snapshot.db`), strictly causal Binance `1m`/`1s` spot klines (`close_time <= tick_ts`), and **175,757 `almach` closed positions + 113,512 on-chain activity/trade events**.

---

## Executive Verdict

Testing convex low-probability underdog & BTC/ETH MA-bounce strategies directly on **100% real Polymarket L1 CLOB orderbooks** (exact dynamic fees, `(0s, 0s) -> (2s, 2s) -> (5s, 5s)` latency sweeps, and both `strict` and `touch` maker fill models) alongside an exhaustive forensic audit of the profitable whale `almach` produces an unambiguous, four-part verdict:

1. **Polymarket CLOB Exhibits Strong Favorite-Longshot Bias — Underdogs Are Systematically Overpriced, NOT Underpriced:** Across `BTC 5m` (`569w`), `BTC 15m` (`273w`), `BTC 1h` (`20w`), `ETH 5m` (`686w`), and `ETH 15m` (`198w`), **every single price bin in `[0.03, 0.35]` has negative gross calibration (`WR - Ask`)**. On `BTC 5m`, `[0.03, 0.08)` wins `4.0%` vs `6.38c` avg ask (`-2.41c`, `z = -2.37`, `-39.3%` Hold ROI) and `[0.15, 0.25)` wins `17.6%` vs `22.64c` (`-5.04c`, `z = -3.13`, `-25.0%` Hold ROI). Contrary to the "early over-panic" hypothesis, mispricing is **worst in the first 0–20% of the window** (`-6.2c` to `-10.2c`).
2. **Real L1 Microstructure & Repricing Lag Kill `0s` MA-Bounce Paper Alpha:** Although median L1 spread is a tight `1.00c` with exact `1.0000` complement parity (`up_bid + dn_ask`), a `1c` spread plus `5%` dynamic taker fees (`theta * p * (1 - p)`) creates a brutal **18.6%–33.4% round-trip crossing cost** on `[0.03, 0.15)` underdogs. Worse, on sharp `>= 12 bps` BTC rebounds, Polymarket `5m` asks reprice **`+4.49c` within 2 seconds** (`+6.82c` by 10s). Consequently, **`BTC 5m` HTF MA-Rejection (`S1c`) collapses from `+15.64%` ROI at `(0s, 0s)` to `-6.81%` at `(2s, 2s)` and `-8.69%` at `(5s, 5s)`** — a `22.4 pp` latency cliff!
3. **Passive Maker-In Suffers Catastrophic Adverse Selection, and Fixed Swing-TP (`2x/2.5x/3x`) Hurts EV vs Hold:** Posting passive maker bids on MA bounces **destroys performance** (`S1b` `5m` Hold: `-15.1%` Taker vs `-36.6%` Maker-Strict; `Deep_[0.05,0.15)` Maker-Strict WR collapses to `3.5%`, `-73.6%` ROI) because true bounces jump away unfilled while falling knives fill 100%. Meanwhile, selling into `2.0x`–`3.0x` Swing TP (both Taker and Maker Limit TP) generally **underperforms Hold** by truncating `5x–23x` convex right-tail winners while absorbing full `-100%` losers and extra friction (`Free-Roll 50% @ 2x` trims MaxDD but does not turn negative-EV setups positive). The sole positive candidate (`S3_ETH_Lead_Bounce` on `BTC 5m`: `+11.2%` Taker Hold / `+7.0%` Taker TP 2x at `2s`) is **statistically insignificant (`t = +0.26` / `+0.44`)** and driven by a single `23.75x` outlier trade (`+$228.55` in `S6_Dec7_AM`; `4/6` sessions negative on Hold).
4. **Almach Whale Forensics Debunks the Underdog & Swing-Sell Myth to the Penny:** Across **113,512 observed trades** (`activity_recent`, `activity_monthly_samples`, `trades_recent`), `almach` executed **100.00% `BUY` and ZERO `SELL` orders (`0 SELL`, `4,349 MERGE`, `14,775 REDEEM`)**. On **standalone `< 0.35` underdog positions (`N = 13,464`)**, even `almach` loses **`-$210,979` (`-50.54% ROI`)**, losing in every price bucket and every BTC/ETH horizon — while earning **`+$621,482` (`+17.61% ROI`)** on standalone favorites (`>= 0.50`). The illusion of `+$636k` (`+111.7%` API ROI) on `< 0.35` legs in `closed_positions.jsonl` is a **Polymarket `$0.50`-per-leg MERGE accounting artifact**: `almach` buys `< 0.35` shares primarily **after** entering a winning favorite (`N = 15,241`, median `+146s` later, `medSumPx = 0.7796`, TRUE pair PnL **`+$905,138`, `+23.48% ROI`**) to **synthetically lock profit via `BUY opposite + MERGE`** with `$0` maker fees and zero bid-crossing slippage.

**Actionable Recommendation:** **Do NOT deploy standalone `< 0.35` underdog buying or bid-crossing Swing-TP bots** on Polymarket `5m/15m/1h`. Instead:
- Retain and refine **favorite-side (`>= 0.50`) + complementary `BUY + MERGE` TP_LOCK** architectures (proven both by real CLOB calibration and `almach`'s `+$1.53M` combined favorite + merge-lock PnL).
- If convex upside is ever researched further, restrict observation exclusively to **ETH-lead cross-asset repricing (`S3`)** and **4h HTF structural MAs (`240m`)**, and execute exits via **synthetic opposite-side `BUY + MERGE`** once the underdog crosses `$0.70+` rather than selling into thin `2x` bids.

---

## 1. Data Hygiene, Deduplication & Strict Causality Audit

### 1.1 Deduplicated Real Polymarket CLOB Tape Inventory

All overlapping windows across the 8 Nov 28–30 SQLite live archives (`pareto`, `look`, `macmini-1218Z`, `macmini-v41-inc`, `macmini-tonight`, `macmini-overnight`, `reactive_paper_slim`, `fresh_audit`) and Dec 6–7 `gcp_live_snapshot.db` (strictly excluding corrupted `gcp_live_latest.db`) were deduplicated by `(symbol, horizon_min, start_epoch)`, retaining the single richest tick stream (`>= 20` valid L1 ticks, verified resolution in `windows.up_won` or `window_results.winner`).

| Market | Dedup Resolved Windows | Binance 1m JSONL Covered | Total Valid L1 Ticks | BTC Spot Coverage | ETH Spot Coverage | Realized Up WR | Chronological Session Breakdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **BTC 5m** | **569** | 540 | 144,466 | 100.0% | 96.0% | 49.4% | `S2_Nov29_AM`: 99, `S3_Nov29_PM`: 96, `S4_Nov30`: 129, `S5_Dec6_PM`: 79, `S6_Dec7_AM`: 75, `S7_Dec7_PM`: 91 |
| **BTC 15m** | **273** | 264 | 218,056 | 100.0% | 97.1% | 52.0% | `S1_Nov28`: 60, `S2_Nov29_AM`: 63, `S3_Nov29_PM`: 32, `S4_Nov30`: 43, `S5_Dec6_PM`: 17, `S6_Dec7_AM`: 28, `S7_Dec7_PM`: 30 |
| **BTC 1h (60m)** | **20** | 18 | 20,341 | 100.0% | 87.2% | 45.0% | `S5_Dec6_PM`: 5, `S6_Dec7_AM`: 8, `S7_Dec7_PM`: 7 |
| **BTC 4h (240m)** | **1** | 1 | 1,315 | 100.0% | 100.0% | 0.0% | `S7_Dec7_PM`: 1 (insufficient N for standalone stats) |
| **ETH 5m** *(ctrl)* | **686** | 658 | 180,461 | 99.1% | 97.0% | 50.1% | `S1_Nov28`: 180, `S2_Nov29_AM`: 185, `S3_Nov29_PM`: 96, `S4_Nov30`: 129, `S6_Dec7_AM`: 6, `S7_Dec7_PM`: 90 |
| **ETH 15m** *(ctrl)* | **198** | 198 | 172,301 | 99.4% | 100.0% | 51.0% | `S1_Nov28`: 60, `S2_Nov29_AM`: 63, `S3_Nov29_PM`: 32, `S4_Nov30`: 43 |
| **Total** | **1,747** | **1,679** | **736,940** | — | — | — | 7 chronological sessions spanning **Nov 28 – Dec 7, 2026** |

### 1.2 Strictly Causal Spot & Multi-Timeframe MA Alignment

- **Zero-Lookahead Warmup:** `BTCUSDT_1m.jsonl` and `ETHUSDT_1m.jsonl` provide **20,221 continuous 1-minute candles with 0 gaps** from `2026-11-23 12:22:00 UTC` through `2026-12-07 13:23:00 UTC`. For the final 2h22m of `gcp_live_snapshot.db` (`13:23–15:45 UTC`), 145 strictly causal BTC 1m tail bars are stitched from `market_tape.btc_mid`.
- **Closed-Bar Causality Invariant:** Every resampled `K`-minute bar (`5m`, `15m`, `60m`, `240m`) covering `[b_start, b_start + 60*K)` becomes visible strictly at `tick_ts >= b_start + 60*K`.
  - `5m` MAs: **4,072 closed bars** — all 7/7 MAs (`EMA20/50/100/200`, `SMA50/100/200`) fully warmed up.
  - `15m` MAs: **1,357 closed bars** — all 7/7 MAs fully warmed up.
  - `60m` (1h) MAs: **338 closed bars** — all 7/7 MAs warmed up (full 200-bar warmup by Dec 6–7; 95–139 bars on Nov 28–30 so `EMA20/50/100` & `SMA50/100` are active on Nov tapes).
  - `240m` (4h) MAs: **83 closed bars** — `EMA20`, `EMA50`, `SMA50` (3/7) are fully warmed up; `4h` 100/200-bar MAs are left `NaN` rather than fabricated (because `pyarrow` is not installed in the Python 3.15 `.venv` to read pre-Nov-23 parquet history).
- **1-Second Spot & USDT/USD Basis Hygiene:** On Dec 6–7, `BTCUSDT_1s_24h.jsonl` & `ETHUSDT_1s_24h.jsonl` match `gcp_live_snapshot.db` `btc_mid` to `0.42 bps` median diff. On Nov 28–30, `decision_tape.spot_now` (Chainlink/USD feed) sat systematically **~9.2 bps below Binance USDT** (median basis `+53.44 USD` on BTC, `+1.51 USD` on ETH). We apply a **strictly causal trailing 15-minute closed-bar median basis adjustment** so Nov 1-second spot is aligned to Binance USDT MA levels with zero lookahead.
- **Exact Polymarket Fees:** Taker fee `shares * theta * p * (1 - p)` on BOTH entry (`ask`) and taker exit (`bid`), with `theta = 0.05` on `5m/15m` and `theta = 0.01` on `1h/4h`. Maker entry/exit fee = `$0.00`.

---

## 2. Experiment 1: Real Polymarket Underdog Microstructure Audit (`ask in [0.03, 0.35]`)

### 2.1 Spread, Complement Parity, Round-Trip Friction & Window-Deduplicated Calibration

To prevent tick-autocorrelation inflation (a window sitting at `$0.10` for 100 seconds is 1 independent outcome, not 100), calibration is computed on **first-touch per `(window, side, price_bin)`** (`Win1st`), while microstructure metrics (`MedSpr`, `Spr%`, `RT%`, `CompSum`) are computed across all valid L1 ticks (`Ticks`).

#### BTC 5m (`N = 569` resolved windows, `theta = 0.05`)

| Price Bin | Valid Ticks | Win 1st-Touch | Med Spread | Gross Spr / Ask | Med RT Cross Cost (%) | Med `bid+opp_ask` | Avg Ask | Realized WR | Gross Calib (`WR-Ask`) | Net Taker EV | Maker Calib (`WR-Bid`) | Taker Hold ROI | Binomial `z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`[0.03, 0.08)`** | 14,720 | 579 | 1.00c | 25.0% | **33.4%** | 1.0000 | 0.0638 | 4.0% | **-2.41c** | -2.71c | -1.15c | **-39.3%** | -2.37 |
| **`[0.08, 0.15)`** | 15,310 | 606 | 1.00c | 10.0% | **18.6%** | 1.0000 | 0.1287 | 10.1% | **-2.81c** | -3.37c | -1.15c | **-26.5%** | -2.06 |
| **`[0.15, 0.25)`** | 19,867 | 676 | 1.00c | 5.6% | **13.6%** | 1.0000 | 0.2264 | 17.6% | **-5.04c** | -5.91c | -3.09c | **-25.0%** | **-3.13** |
| **`[0.25, 0.35]`** | 24,981 | 793 | 1.00c | 3.6% | **10.7%** | 1.0000 | 0.3336 | 29.9% | **-3.48c** | -4.59c | -1.38c | **-13.9%** | -2.08 |

#### BTC 15m (`N = 273` resolved windows, `theta = 0.05`)

| Price Bin | Valid Ticks | Win 1st-Touch | Med Spread | Gross Spr / Ask | Med RT Cross Cost (%) | Med `bid+opp_ask` | Avg Ask | Realized WR | Gross Calib (`WR-Ask`) | Net Taker EV | Maker Calib (`WR-Bid`) | Taker Hold ROI | Binomial `z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`[0.03, 0.08)`** | 18,196 | 276 | 1.00c | 20.0% | **28.6%** | 1.0000 | 0.0660 | 3.6% | **-2.97c** | -3.28c | -1.93c | **-49.7%** | -1.99 |
| **`[0.08, 0.15)`** | 21,404 | 295 | 1.00c | 9.1% | **17.6%** | 1.0000 | 0.1329 | 9.5% | **-3.80c** | -4.37c | -2.66c | **-31.7%** | -1.92 |
| **`[0.15, 0.25)`** | 32,514 | 337 | 1.00c | 5.3% | **13.2%** | 1.0000 | 0.2306 | 20.8% | **-2.29c** | -3.17c | -0.90c | **-14.1%** | -1.00 |
| **`[0.25, 0.35]`** | 40,122 | 404 | 1.00c | 3.3% | **10.3%** | 1.0000 | 0.3399 | 33.2% | **-0.82c** | -1.94c | +0.52c | **-6.0%** | -0.35 |

#### BTC 1h (`N = 20` resolved windows, `theta = 0.01`) & ETH Cross-Asset Control (`5m: 686w`, `15m: 198w`)

| Market / Bin | Win 1st-Touch | Med Spr | Med RT Cost (%) | Avg Ask | Realized WR | Gross Calib | Net Taker EV | Maker Calib | Taker Hold ROI | `z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC 1h** `[0.03, 0.08)` | 19 | 1.00c | 26.7% | 0.0658 | 5.3% | -1.32c | -1.38c | +0.42c | -25.5% | -0.23 |
| **BTC 1h** `[0.08, 0.15)` | 21 | 1.00c | 12.8% | 0.1343 | 9.5% | -3.90c | -4.02c | -2.14c | -26.9% | -0.52 |
| **BTC 1h** `[0.15, 0.25)` | 22 | 1.00c | 7.5% | 0.2245 | 13.6% | -8.82c | -8.99c | -7.50c | -41.9% | -0.99 |
| **BTC 1h** `[0.25, 0.35]` | 25 | 1.00c | 5.1% | 0.3376 | 24.0% | -9.76c | -9.98c | -8.56c | -28.7% | -1.03 |
| **ETH 5m** `[0.03, 0.08)` | 687 | 1.00c | 33.4% | 0.0635 | 3.8% | -2.56c | -2.86c | -1.36c | -46.7% | -2.75 |
| **ETH 5m** `[0.08, 0.15)` | 734 | 1.00c | 18.6% | 0.1296 | 10.9% | -2.06c | -2.62c | -0.71c | -20.2% | -1.66 |
| **ETH 5m** `[0.15, 0.25)` | 829 | 1.00c | 13.6% | 0.2228 | 19.9% | -2.38c | -3.24c | -0.90c | -14.5% | -1.65 |
| **ETH 5m** `[0.25, 0.35]` | 937 | 1.00c | 10.7% | 0.3262 | 30.1% | -2.52c | -3.62c | -0.96c | -11.0% | -1.65 |
| **ETH 15m** `[0.03, 0.08)` | 197 | 1.00c | 33.4% | 0.0653 | 2.5% | -3.99c | -4.30c | -2.80c | -64.2% | -2.27 |
| **ETH 15m** `[0.25, 0.35]` | 287 | 1.00c | 10.7% | 0.3381 | 31.4% | -2.45c | -3.57c | -1.13c | -9.5% | -0.88 |

### 2.2 2D Calibration Surface (`Price Bin x t_rel Phase`) — Where Does Polymarket Misprice Underdogs?

Each cell reports `Gross Ask Calib (WR - Ask) / Maker Bid Calib (WR - Bid)` in cents and window-entry count `n`.

#### BTC 5m (`0-60s`, `60-120s`, `120-180s`, `180-240s`, `240-300s`)

| Price Bin | `0–20%` (`0–60s`) | `20–40%` (`60–120s`) | `40–60%` (`120–180s`) | `60–80%` (`180–240s`) | `80–100%` (`240–300s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`[0.03, 0.08)`** | **-6.4c** / -5.4c `(n=18)` | **-5.5c** / -4.3c `(n=111)` | -2.7c / -1.6c `(n=260)` | -1.9c / -0.7c `(n=342)` | -0.8c / +0.6c `(n=251)` |
| **`[0.08, 0.15)`** | **-6.2c** / -4.6c `(n=83)` | -2.8c / -1.5c `(n=239)` | -2.8c / -1.4c `(n=325)` | -3.2c / -1.6c `(n=316)` | -1.4c / +1.1c `(n=183)` |
| **`[0.15, 0.25)`** | **-7.1c** / -5.5c `(n=221)` | -3.2c / -1.7c `(n=349)` | -1.8c / +0.1c `(n=363)` | -3.2c / -0.9c `(n=318)` | -3.7c / -0.0c `(n=156)` |
| **`[0.25, 0.35]`** | -3.2c / -1.4c `(n=468)` | **+0.8c / +2.6c** `(n=450)` | -2.3c / -0.1c `(n=366)` | -4.4c / -1.7c `(n=320)` | -2.6c / +1.4c `(n=142)` |

#### BTC 15m (`0–180s`, `180–360s`, `360–540s`, `540–720s`, `720–900s`)

| Price Bin | `0–20%` (`0–3m`) | `20–40%` (`3–6m`) | `40–60%` (`6–9m`) | `60–80%` (`9–12m`) | `80–100%` (`12–15m`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`[0.03, 0.08)`** | **-6.8c** / -5.6c `(n=8)` | -3.2c / -2.2c `(n=27)` | -5.0c / -4.0c `(n=75)` | -2.4c / -1.4c `(n=132)` | -0.9c / +0.1c `(n=209)` |
| **`[0.08, 0.15)`** | **-10.2c** / -9.1c `(n=31)` | -4.4c / -3.4c `(n=82)` | -6.2c / -5.2c `(n=112)` | -2.8c / -1.7c `(n=151)` | -2.6c / -1.3c `(n=172)` |
| **`[0.15, 0.25)`** | **-4.3c** / -3.1c `(n=85)` | -3.0c / -1.8c `(n=157)` | -1.8c / -0.6c `(n=166)` | -1.8c / -0.5c `(n=182)` | **-6.1c** / -4.5c `(n=151)` |
| **`[0.25, 0.35]`** | -0.0c / +1.2c `(n=213)` | -1.4c / -0.1c `(n=227)` | **+0.6c / +1.9c** `(n=206)` | -1.5c / -0.1c `(n=201)` | -4.9c / -2.9c `(n=137)` |

### 2.3 Key Microstructure Findings: MFE Excursion & Real CLOB Repricing Lag

1. **No "Early Over-Panic" Mispricing:** An underdog reaching `$0.03–$0.25` in the first `0–20%` of a window is the **worst** longshot trap (`-6.2c` to `-10.2c` overpriced!). Early sharp spot impulses exhibit persistence/drift, while retail lottery buyers bid up cheap `$0.05–$0.20` asks above fair value.
2. **Fractional Friction Explosion Below `$0.15`:** Exact complement parity (`up_bid + dn_ask = 1.0000`) and a tight `1c` tick look benign in cents, but at `$0.05–$0.10`, a `1c` spread is `10%–25%` of principal and `5%` dynamic taker fees add another `~4.5%` **per leg** (`18.6%–33.4%` round-trip crossing friction!). Even on `1h` (`theta = 0.01`), `[0.03, 0.08)` suffers `26.7%` RT crossing cost due to the `1c` tick floor.
3. **Intra-Window MFE Excursion (`ask in [0.05, 0.35]`, `t_rel in [10%, 70%]`):**
   - **BTC 5m** (`n=738`, `avgAsk=0.311`, `HoldWR=27.9%`): Median peak bid = `1.53x`; **`38.6%` hit `>= 2.0x`**, `31.8%` hit `>= 2.5x`, `11.7%` hit `>= 3.0x`. Of those hitting `>= 2.0x`, **`29.5%` subsequently lose at expiry**.
   - **BTC 15m** (`n=362`, `avgAsk=0.321`, `HoldWR=34.0%`): Median peak bid = `1.79x`; **`46.4%` hit `>= 2.0x`**, `39.0%` hit `>= 2.5x`, `11.3%` hit `>= 3.0x`. Of those hitting `>= 2.0x`, **`28.0%` subsequently lose at expiry**.
   - **BTC 1h** (`n=20`, `avgAsk=0.333`, `HoldWR=20.0%`): `30.0%` hit `>= 2.0x`, `33.3%` of which lose at expiry.
4. **Sharp Spot Bounce Repricing Lag (`>= 12 bps` 10s BTC move while underdog `ask in [0.05, 0.35]`):**
   - **BTC 5m (`n=84`):** Mean `dAsk` = **`+2.01c` at `+1s`**, **`+4.49c` at `+2s`** (median `+1.5c`), **`+5.14c` at `+5s`**, **`+6.82c` at `+10s`**. Two-thirds of the entire 10-second repricing occurs inside the first **2 seconds**, explaining the catastrophic `0s -> 2s` latency decay in Experiment 2.
   - **BTC 15m (`n=102`):** Slower repricing (`+1.11c` at `+1s`, `+1.27c` at `+2s`, `+1.47c` at `+5s`, `+1.93c` at `+10s`, `+2.32c` at `+30s`) because 15m gamma per 12 bps spot move is lower.

---

## 3. Experiment 2: Direct Live-Tape Replay of BTC + ETH MA Bounce + Swing TP (`5m`, `15m`, `1h`)

Every trade risks a fixed **$10.00 principal** (`shares = 10 / eff_entry_px`) on `ask in [0.05, 0.35]` during `t_rel in [8%, 72%]` of window duration, max 1 trade per window. Signals tested:
- **`S0_Unfiltered`:** Control baseline (first qualifying underdog tick without MA filter).
- **`S1a_BTC_MA_Touch`:** BTC touches within `15 bps` of any causal `5m/15m/1h/4h` MA.
- **`S1b_BTC_MA_Reject`:** Touch `<= 15 bps` + causal `>= 4 bps` rebound off trailing 30s extreme.
- **`S1c_BTC_HTF_Reject`:** Rejection restricted strictly to `15m/1h/4h` structural MAs.
- **`S1d_BTC_MA_Confl2+`:** Rejection at a `>= 2` MA confluence cluster (`<= 18 bps`).
- **`S2_BTC_ETH_DualMA`:** Simultaneous BTC + ETH MA touch & `>= 3 bps` dual rebound.
- **`S3_ETH_Lead_Bounce`:** ETH bounces `>= 8 bps` (20s) off an ETH causal MA while leading BTC by `>= 4 bps` (`eth_ret20 - btc_ret20 >= 4 bps`).

### 3.1 Master Strategy Comparison at Realistic `(2s, 2s)` Latency

#### BTC 5m (`N = 569` windows, `theta = 0.05`, Latency = `2s` Entry / `2s` Exit)

| Signal | Entry Mode | Exit Mode | N | WR% | Avg Px | Peak Mult | Cost ($) | Fees ($) | Net PnL ($) | **ROI%** | Sharpe | MaxDD ($) | TPs |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S0_Unfiltered`** | Taker | Hold | 560 | 28.2% | 0.305 | 1.90x | 5,600 | 188.1 | -871.17 | **-15.56%** | -0.114 | 871.2 | 0 |
| `S0_Unfiltered` | Taker | Taker TP 2.0x | 560 | 41.1% | 0.305 | 1.90x | 5,600 | 262.1 | -958.79 | -17.12% | -0.170 | 969.2 | 228 |
| `S0_Unfiltered` | Taker | Free-Roll 50%@2x | 560 | 32.9% | 0.305 | 1.90x | 5,600 | 225.1 | -914.98 | -16.34% | -0.147 | 915.0 | 228 |
| `S0_Unfiltered` | Taker | Maker TP 2.0x (strict) | 560 | 40.0% | 0.305 | 1.90x | 5,600 | 188.1 | -1,236.70 | -22.08% | -0.231 | 1,236.7 | 221 |
| `S0_Unfiltered` | Maker (strict) | Hold | 457 | 24.3% | 0.296 | 1.77x | 4,570 | 0.0 | -1,081.61 | -23.67% | -0.174 | 1,081.6 | 0 |
| `S0_Unfiltered` | Maker (touch) | Hold | 477 | 25.2% | 0.296 | 1.81x | 4,770 | 0.0 | -985.01 | -20.65% | -0.150 | 1,000.9 | 0 |
| **`S1a_BTC_MA_Touch`** | Taker | Hold | 421 | 27.1% | 0.295 | 1.90x | 4,210 | 143.3 | -734.94 | **-17.46%** | -0.126 | 735.8 | 0 |
| **`S1b_BTC_MA_Reject`** | Taker | Hold | 289 | 22.8% | 0.242 | 2.09x | 2,890 | 105.4 | -437.48 | **-15.14%** | -0.086 | 559.6 | 0 |
| `S1b_BTC_MA_Reject` | Taker | Taker TP 2.0x | 289 | 38.4% | 0.242 | 2.09x | 2,890 | 158.1 | -583.00 | -20.17% | -0.194 | 603.3 | 112 |
| `S1b_BTC_MA_Reject` | Taker | Taker TP 2.5x | 289 | 32.2% | 0.242 | 2.09x | 2,890 | 143.2 | -539.83 | -18.68% | -0.155 | 590.7 | 89 |
| `S1b_BTC_MA_Reject` | Taker | Taker TP 3.0x | 289 | 29.4% | 0.242 | 2.09x | 2,890 | 135.0 | -441.84 | -15.29% | -0.114 | 492.2 | 80 |
| `S1b_BTC_MA_Reject` | Taker | Free-Roll 50%@2x (Tkr) | 289 | 30.4% | 0.242 | 2.09x | 2,890 | 131.7 | -510.24 | -17.66% | -0.141 | 522.2 | 112 |
| `S1b_BTC_MA_Reject` | Taker | Maker TP 2.0x (strict) | 289 | 38.4% | 0.242 | 2.09x | 2,890 | 105.4 | -722.02 | -24.98% | -0.260 | 738.3 | 109 |
| `S1b_BTC_MA_Reject` | Maker (strict) | Hold | 177 | 17.5% | 0.226 | 1.73x | 1,770 | 0.0 | -648.71 | **-36.65%** | -0.257 | 741.0 | 0 |
| `S1b_BTC_MA_Reject` | Maker (touch) | Hold | 203 | 18.7% | 0.220 | 1.85x | 2,030 | 0.0 | -664.33 | **-32.73%** | -0.226 | 745.1 | 0 |
| **`S1c_BTC_HTF_Reject`** | Taker | Hold | 233 | 24.5% | 0.241 | 2.17x | 2,330 | 85.2 | -158.58 | **-6.81%** | -0.037 | 341.4 | 0 |
| `S1c_BTC_HTF_Reject` | Taker | Taker TP 2.0x | 233 | 40.3% | 0.241 | 2.17x | 2,330 | 131.0 | -363.13 | -15.59% | -0.147 | 387.3 | 95 |
| `S1c_BTC_HTF_Reject` | Taker | Free-Roll 50%@2x (Tkr) | 233 | 31.8% | 0.241 | 2.17x | 2,330 | 108.1 | -260.86 | -11.20% | -0.086 | 322.2 | 95 |
| `S1c_BTC_HTF_Reject` | Maker (strict) | Hold | 139 | 17.3% | 0.228 | 1.73x | 1,390 | 0.0 | -527.42 | -37.94% | -0.268 | 561.9 | 0 |
| **`S1d_BTC_MA_Confl2+`** | Taker | Hold | 219 | 23.3% | 0.244 | 2.09x | 2,190 | 79.7 | -251.79 | **-11.50%** | -0.063 | 443.2 | 0 |
| **`S2_BTC_ETH_DualMA`** | Taker | Hold | 266 | 21.4% | 0.244 | 2.01x | 2,660 | 96.8 | -556.40 | **-20.92%** | -0.123 | 630.2 | 0 |
| `S2_BTC_ETH_DualMA` | Taker | Taker TP 2.0x | 266 | 37.6% | 0.244 | 2.01x | 2,660 | 144.2 | -677.71 | -25.48% | -0.263 | 714.6 | 102 |
| `S2_BTC_ETH_DualMA` | Maker (strict) | Hold | 175 | 16.0% | 0.215 | 1.76x | 1,750 | 0.0 | -678.11 | -38.75% | -0.264 | 769.0 | 0 |
| **`S3_ETH_Lead_Bounce`** | Taker | Hold | 61 | 21.3% | 0.215 | 2.50x | 610 | 23.0 | **+68.50** | **+11.23%** | +0.034 | 156.1 | 0 |
| `S3_ETH_Lead_Bounce` | Taker | Taker TP 2.0x | 61 | 47.5% | 0.215 | 2.50x | 610 | 40.1 | **+42.99** | **+7.05%** | +0.057 | 88.8 | 29 |
| `S3_ETH_Lead_Bounce` | Taker | Free-Roll 50%@2x (Tkr) | 61 | 34.4% | 0.215 | 2.50x | 610 | 31.6 | **+55.74** | **+9.14%** | +0.044 | 115.0 | 29 |
| `S3_ETH_Lead_Bounce` | Taker | Maker TP 2.0x (strict) | 61 | 47.5% | 0.215 | 2.50x | 610 | 23.0 | -51.59 | -8.46% | -0.087 | 113.2 | 29 |
| `S3_ETH_Lead_Bounce` | Maker (strict) | Hold | 46 | 17.4% | 0.192 | 2.60x | 460 | 0.0 | **+95.22** | **+20.70%** | +0.052 | 176.7 | 0 |

#### BTC 15m (`N = 273` windows, `theta = 0.05`, Latency = `2s` / `2s`) & BTC 1h (`N = 20` windows, `theta = 0.01`)

| Horizon / Signal | Entry Mode | Exit Mode | N | WR% | Avg Px | Peak Mult | Fees ($) | Net PnL ($) | **ROI%** | Sharpe | MaxDD ($) | TPs |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **15m `S0_Unfiltered`** | Taker | Hold | 271 | 33.9% | 0.318 | 2.07x | 89.4 | +13.86 | **+0.51%** | +0.004 | 324.0 | 0 |
| 15m `S0_Unfiltered` | Taker | Taker TP 2.0x | 271 | 48.3% | 0.318 | 2.07x | 132.6 | -118.70 | -4.38% | -0.044 | 255.6 | 130 |
| 15m `S0_Unfiltered` | Maker (strict) | Hold | 190 | 31.6% | 0.314 | 1.99x | 0.0 | -51.12 | -2.69% | -0.019 | 230.0 | 0 |
| **15m `S1b_BTC_MA_Reject`** | Taker | Hold | 167 | 24.0% | 0.270 | 2.05x | 58.8 | -389.41 | **-23.32%** | -0.165 | 492.5 | 0 |
| 15m `S1b_BTC_MA_Reject` | Taker | Taker TP 2.0x | 167 | 36.5% | 0.270 | 2.05x | 83.9 | -438.37 | -26.25% | -0.265 | 490.7 | 61 |
| 15m `S1b_BTC_MA_Reject` | Maker (strict) | Hold | 93 | 18.3% | 0.259 | 1.88x | 0.0 | -315.35 | -33.91% | -0.235 | 315.4 | 0 |
| **15m `S1c_BTC_HTF_Reject`** | Taker | Hold | 129 | 24.0% | 0.268 | 2.08x | 45.5 | -286.70 | **-22.22%** | -0.156 | 375.8 | 0 |
| **15m `S2_BTC_ETH_DualMA`** | Taker | Hold | 165 | 25.5% | 0.265 | 2.10x | 58.5 | -308.08 | **-18.67%** | -0.130 | 432.2 | 0 |
| 15m `S2_BTC_ETH_DualMA` | Taker | Taker TP 3.0x | 165 | 31.5% | 0.265 | 2.10x | 71.4 | -148.80 | -9.02% | -0.067 | 269.7 | 52 |
| **15m `S3_ETH_Lead_Bounce`** | Taker | Hold | 59 | 23.7% | 0.224 | 2.11x | 22.0 | -148.24 | **-25.13%** | -0.180 | 233.7 | 0 |
| 15m `S3_ETH_Lead_Bounce` | Taker | Taker TP 2.5x | 59 | 35.6% | 0.224 | 2.11x | 29.3 | -27.46 | -4.65% | -0.035 | 105.3 | 20 |
| 15m `S3_ETH_Lead_Bounce` | Maker (strict) | Taker TP 2.0x | 34 | 55.9% | 0.222 | 2.24x | 9.4 | **+63.06** | **+18.55%** | +0.151 | 51.6 | 18 |
| 15m `S3_ETH_Lead_Bounce` | Maker (touch) | Maker TP 2.0x | 40 | 50.0% | 0.212 | 2.21x | 0.0 | +32.63 | +8.16% | +0.068 | 60.0 | 19 |
| **1h `S0_Unfiltered`** | Taker | Hold | 19 | 21.1% | 0.340 | 1.64x | 1.3 | -76.81 | **-40.42%** | -0.340 | 80.8 | 0 |
| **1h `S1b_BTC_MA_Reject`** | Taker | Hold | 13 | 15.4% | 0.308 | 1.61x | 0.9 | -61.44 | **-47.26%** | -0.367 | 64.5 | 0 |
| **1h `S1c_BTC_HTF_Reject`** | Taker | Hold | 12 | 16.7% | 0.292 | 1.65x | 0.8 | -51.44 | **-42.87%** | -0.321 | 54.5 | 0 |
| **1h `S2_BTC_ETH_DualMA`** | Taker | Hold | 11 | 18.2% | 0.276 | 1.84x | 0.8 | -50.74 | **-46.13%** | -0.382 | 53.9 | 0 |
| **1h `S3_ETH_Lead_Bounce`** | Taker | Hold | 13 | 15.4% | 0.257 | 1.71x | 1.0 | -64.72 | **-49.79%** | -0.406 | 65.8 | 0 |

### 3.2 Full Latency Sweep `(0s, 0s)` -> `(2s, 2s)` -> `(5s, 5s)` (ROI% Across Entry & Fill Models)

| Horizon / Signal | Mode | `(0s, 0s)` Hold / TkrTP2x / MkrTP2x / FR | `(2s, 2s)` Hold / TkrTP2x / MkrTP2x / FR | `(5s, 5s)` Hold / TkrTP2x / MkrTP2x / FR |
| :--- | :--- | :---: | :---: | :---: |
| **5m `S0_Unfiltered`** | Taker | `-14.1% / -17.8% / -20.2% / -16.0%` | `-15.6% / -17.1% / -22.1% / -16.3%` | `-15.7% / -20.3% / -24.1% / -18.0%` |
| **5m `S1b_BTC_MA_Reject`** | Taker | **`+4.8%`** `/ -3.6% / -10.3% / +0.6%` | **`-15.1%`** `/ -20.2% / -25.0% / -17.7%` | **`-17.0%`** `/ -22.1% / -25.8% / -19.6%` |
| 5m `S1b_BTC_MA_Reject` | Maker-Strict | `-34.6% / -27.3% / -31.3% / -31.0%` | `-36.6% / -30.4% / -33.6% / -33.5%` | `-40.5% / -33.5% / -34.7% / -37.0%` |
| 5m `S1b_BTC_MA_Reject` | Maker-Touch | `-32.7% / -21.4% / -25.8% / -27.1%` | `-32.7% / -23.2% / -26.8% / -28.0%` | `-38.8% / -29.5% / -30.1% / -34.1%` |
| **5m `S1c_BTC_HTF_Reject`** | Taker | **`+15.6%`** `/ -1.3% / -7.6% / +7.2%` | **`-6.8%`** `/ -15.6% / -21.0% / -11.2%` | **`-8.7%`** `/ -21.3% / -22.9% / -15.0%` |
| 5m `S1c_BTC_HTF_Reject` | Maker-Strict | `-35.4% / -29.2% / -32.7% / -32.3%` | `-37.9% / -31.4% / -34.1% / -34.7%` | `-42.7% / -34.8% / -35.5% / -38.8%` |
| **5m `S2_BTC_ETH_DualMA`** | Taker | `-3.4% / -11.2% / -18.4% / -7.3%` | `-20.9% / -25.5% / -29.3% / -23.2%` | `-23.5% / -33.7% / -33.5% / -28.6%` |
| **5m `S3_ETH_Lead_Bounce`** | Taker | **`+17.8%`** `/ +8.8% / -3.9% / +13.3%` | **`+11.2%`** `/ +7.0% / -8.5% / +9.1%` | **`+11.0%`** `/ +0.3% / -21.0% / +5.7%` |
| 5m `S3_ETH_Lead_Bounce` | Maker-Strict | `+20.7% / -7.8% / -21.7% / +6.4%` | `+20.7% / -4.0% / -21.7% / +8.4%` | `+23.4% / +0.9% / -24.4% / +12.2%` |
| **15m `S0_Unfiltered`** | Taker | `-0.6% / -5.3% / -8.3% / -2.9%` | `+0.5% / -4.4% / -8.4% / -1.9%` | `-0.8% / -6.8% / -8.9% / -3.8%` |
| **15m `S1b_BTC_MA_Reject`** | Taker | `-15.7% / -15.4% / -20.8% / -15.5%` | `-23.3% / -26.2% / -30.6% / -24.8%` | `-22.1% / -23.8% / -27.4% / -23.0%` |
| **15m `S1c_BTC_HTF_Reject`** | Taker | `-15.1% / -12.8% / -17.9% / -13.9%` | `-22.2% / -23.2% / -26.6% / -22.7%` | `-19.0% / -17.7% / -23.0% / -18.3%` |
| **15m `S3_ETH_Lead_Bounce`** | Taker | `-16.3% / -4.2% / -17.6% / -10.3%` | `-25.1% / -12.0% / -17.0% / -18.6%` | `-21.6% / -12.7% / -13.9% / -17.7%` |
| 15m `S3_ETH_Lead_Bounce` | Maker-Strict | `-5.6% / +25.6% / +10.2% / +10.0%` | `-11.2% / +18.6% / +9.6% / +3.7%` | `-18.4% / +0.7% / -4.7% / -8.9%` |
| **1h `S1c_BTC_HTF_Reject`** | Taker | `-42.9% / -47.6% / — / -45.3%` | `-42.9% / -47.2% / — / -45.0%` | `-42.9% / -43.4% / — / -43.1%` |

### 3.3 MA-Timeframe Ablation, Price-Tier Ablation & Session Stability (`2s` Latency)

1. **Higher-Timeframe MAs Consistently Beat Noisy `5m` MAs (Monotonic Structure):**
   - `BTC 5m` Taker Hold (`2s`): `5m MAs` **`-30.9%`** (`N=197`) -> `15m MAs` **`-17.1%`** (`N=153`) -> `60m MAs` **`-10.4%`** (`N=158`) -> `240m MAs` **`-14.4%`** (`N=44`, TkrTP2x `-8.5%`).
   - `BTC 15m` Taker Hold (`2s`): `5m MAs` **`-32.9%`** (`N=126`) -> `15m MAs` **`-34.0%`** (`N=93`) -> `60m MAs` **`-22.6%`** (`N=80`) -> `240m MAs` **`+47.4%`** (`N=28`, `WR=42.9%` — interesting structural hint, but tiny `N=28`!).
2. **Deep Underdogs `[0.05, 0.15)` Are Value Destroyers — Especially for Passive Makers:**
   - `BTC 5m` (`S1b`, `2s`): `Deep_[0.05,0.15)` Taker Hold **`-31.4%`** (`WR=9.3%`), Maker-Strict Hold **`-73.6%`** (`WR=3.5%`, `N=115`!) vs `Near_[0.25,0.35]` Taker Hold **`-1.3%`** (`WR=31.7%`).
   - `BTC 15m` (`S1b`, `2s`): `Deep_[0.05,0.15)` Taker Hold **`-63.8%`** (`WR=4.2%`), Maker-Strict Hold **`-77.5%`** (`WR=2.7%`, `N=37`!) vs `Near_[0.25,0.35]` Taker Hold **`-8.1%`** (`WR=30.6%`).
3. **Session Stability Check (Exposing Outlier Fragility in `S3_ETH_Lead_Bounce`):**
   - `BTC 5m S3_ETH_Lead_Bounce` Taker Hold (`2s`, `N=61`, `+$68.50`, `+11.23%`, **`t = +0.26`**):
     - `S2_Nov29_AM`: `-38.2%` (`n=6`) | `S3_Nov29_PM`: `+78.6%` (`n=7`) | `S4_Nov30`: `-100.0%` (`n=5`) | `S5_Dec6_PM`: `-13.8%` (`n=13`) | `S6_Dec7_AM`: **`+116.8%`** (`n=15`, `+$175.22`) | `S7_Dec7_PM`: `-47.3%` (`n=15`).
     - **4 of 6 sessions lose money.** Removing the single `23.75x` lottery win in `S6_Dec7_AM` (`+$228.55`) turns total PnL from `+$68.50` into **`-$160.05` (`-26.7% ROI`)**!
   - `BTC 5m S3` Taker TP 2x (`2s`, `N=61`, `+$42.99`, `+7.05%`, **`t = +0.44`**): `3/6` positive sessions (`+54.5%`, `+46.1%`, `+1.0%`, `-0.5%`, `-9.8%`, `-100%`) — much cleaner variance (`MaxDD = $88.84`), still far below statistical significance.
   - `BTC 5m S1c_BTC_HTF_Reject` Taker Hold (`2s`, `N=233`, `-6.81%`, `t = -0.56`): only `2/6` positive sessions (`S3_Nov29_PM +56.1%`, `S6_Dec7_AM +13.8%`; losses in `S2 -17.6%`, `S4 -54.9%`, `S5 -3.4%`, `S7 -12.2%`).

### 3.4 Concrete Real-Tape Trade Case Studies (`2s` Execution Latency, `$10` Fixed Risk)

| Case Type | Window (`Session`) | UTC Signal Time (`t_rel`) | Side (`Win`) | BTC / ETH Spot | Causal MA Touched (`Dist`) | Sig -> Fill Ask (`2s`) | Peak Bid (`Mult @ t`) | Hold PnL | Tkr TP 2x | Mkr TP 2x | Free-Roll 50%@2x |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Convex 24x Win (5m)** | `btc-5m-1796604600` (`S6_Dec7_AM`) | `2026-12-07 00:53:18` (`198.3s`) | Down (`Down`) | `46,585` / `1,439.1` | `ETH_LEAD:15m_SMA50 @ 1439.36` (`1.8 bps`) | `0.05 -> 0.04` | `0.95` (`23.75x @ 273s`) | **+$228.55** | +$35.80 | +$9.08 | +$132.18 |
| **Convex 12.5x Win (5m)** | `btc-updown-5m-1795973700` (`S3_Nov29_PM`) | `2026-11-29 17:37:51` (`171.3s`) | Down (`Down`) | `59,959` / `1,654.8` | `5m_EMA20(+2) @ 59,981.04` (`1.1 bps`) | `0.06 -> 0.08` | `0.999` (`12.49x @ 281s`) | **+$109.50** | +$7.16 | +$9.12 | +$58.33 |
| **Dual-MA 7.6x Win (5m)** | `btc-updown-5m-1796025000` (`S4_Nov30`) | `2026-11-30 07:51:47` (`107.4s`) | Down (`Down`) | `59,698` / `1,665.2` | `BTC:15m_SMA100 + ETH:4h_EMA20 @ 59,748` (`5.2 bps`) | `0.16 -> 0.13` | `0.99` (`7.62x @ 273s`) | **+$63.72** | +$16.42 | +$9.17 | +$40.07 |
| **HTF 6.2x Win (15m)** | `btc-updown-15m-1796025600` (`S4_Nov30`) | `2026-11-30 08:03:10` (`190.0s`) | Down (`Down`) | `59,810` / `1,666.7` | `60m_EMA50(+7) @ 59,842.02` (`2.1 bps`) | `0.21 -> 0.16` | `0.99` (`6.19x @ 833s`) | **+$49.98** | +$4.43 | +$9.19 | +$27.21 |
| **HTF 3.6x Win (1h)** | `btc-60m-1796626800` (`S6_Dec7_AM`) | `2026-12-07 07:06:00` (`360.5s`) | Down (`Down`) | `48,342` / `1,497.3` | `60m_EMA100 @ 48,445.31` (`13.2 bps`) | `0.29 -> 0.28` | `0.993` (`3.55x @ 3444s`) | **+$25.46** | +$9.41 | +$9.86 | +$17.44 |
| **Swing-TP Rescue (5m)** | `btc-5m-1796589000` (`S5_Dec6_PM`) | `2026-12-06 20:33:11` (`191.1s`) | Down (`Up`) | `46,747` / `1,456.0` | `ETH_LEAD:4h_EMA20 @ 1455.71` (`2.0 bps`) | `0.05 -> 0.05` | `0.23` (`4.60x @ 198s`) | -$10.00 | **+$32.22** | +$9.09 | +$11.11 |
| **Swing-TP Rescue (5m)** | `btc-updown-5m-1796027100` (`S4_Nov30`) | `2026-11-30 08:28:24` (`204.2s`) | Down (`Up`) | `59,499` / `1,660.0` | `15m_SMA200(+1) @ 59,572.62` (`8.2 bps`) | `0.12 -> 0.07` | `0.43` (`6.14x @ 234s`) | -$10.00 | **+$32.20** | +$9.11 | +$11.10 |
| **Swing-TP Rescue (15m)** | `btc-15m-1796589900` (`S5_Dec6_PM`) | `2026-12-06 20:53:20` (`501.0s`) | Up (`Down`) | `46,638` / `1,450.7` | `BTC:5m_EMA20 + ETH:5m_EMA20 @ 46,576` (`7.5 bps`) | `0.05 -> 0.05` | `0.49` (`9.80x @ 836s`) | -$10.00 | **+$21.11** | +$9.09 | +$5.56 |
| **Failed Knife Catch (5m)** | `btc-updown-5m-1795984500` (`S3_Nov29_PM`) | `2026-11-29 20:38:31` (`211.3s`) | Up (`Down`) | `60,287` / `1,664.9` | `BTC:5m_SMA50 + ETH:4h_EMA20 @ 60,291` (`0.6 bps`) | `0.05 -> 0.03` | `0.02` (`0.67x @ 213s`) | -$10.00 | -$10.00 | -$10.00 | -$10.00 |
| **Failed Knife Catch (5m)** | `btc-5m-1796650800` (`S7_Dec7_PM`) | `2026-12-07 13:41:28` (`88.2s`) | Down (`Up`) | `46,698` / `—` | `15m_EMA200(+1) @ 46,694.04` (`0.9 bps`) | `0.05 -> 0.04` | `0.03` (`0.75x @ 90s`) | -$10.00 | -$10.00 | -$10.00 | -$10.00 |

*Notice the structural lesson visible right inside the case studies:* On `btc-5m-1796589000` (`ask=0.05 -> peakBid=0.23`), a `2x` Maker Limit TP caps exit at `$0.10` (`+$9.09`), while Taker TP 2x (triggered at `>= 0.10`, filled 2s later at `$0.22`) captured overshoot (`+$32.22`) — yet on the true `23.75x` winner (`btc-5m-1796604600`), capping at `2x` gave away `+$193` to `+$219` of right-tail convex payoff!

---

## 4. Experiment 3: Almach Whale Underdog & Swing-Exit Forensics

We streamed **175,757 `closed_positions.jsonl` records** (`123,622` BTC/ETH Up/Down legs across `81,074` unique `condition_id` windows) plus **113,512 on-chain trade events** across `activity_recent.jsonl`, `activity_monthly_samples.jsonl`, and `trades_recent.jsonl`.

### 4.1 Zero Mid-Window `SELL` Orders — 100.00% `BUY` + `MERGE` + `REDEEM`

| Almach On-Chain Archive | `TRADE` Events | **`BUY` Side** | **`SELL` Side** | `MERGE` Events | `REDEEM` Events | Rebates (`Maker`/`Taker`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `activity_recent.jsonl` (67 MB) | 78,761 | **78,761 (100.00%)** | **0 (0.00%)** | 2,837 | 9,541 | 14 / 5 |
| `activity_monthly_samples.jsonl` (29 MB) | 32,875 | **32,875 (100.00%)** | **0 (0.00%)** | 1,512 | 5,234 | 7 / 5 |
| `trades_recent.jsonl` (1.3 MB) | 1,876 | **1,876 (100.00%)** | **0 (0.00%)** | — | — | — |
| **Combined Verified Total** | **113,512** | **113,512 (100.00%)** | **0 (0.00%)** | **4,349** | **14,775** | **21 / 10** |

**Unambiguous finding:** `almach` **NEVER** places a `SELL` order on Polymarket to exit a position early. Every mid-window profit lock is executed synthetically via **`BUY opposite outcome` + `MERGE` for `$1.00`** — eliminating bid-crossing slippage and capturing `$0` maker fees.

### 4.2 Debunking the Polymarket `$0.50` Merge-Accounting Illusion

A naive aggregation of raw `closed_positions.jsonl` legs by `avg_price` produces a **deceptive artifact**:
- Raw API `[0.00, 0.05)` (`N = 7,603`, `SettleWR = 1.4%`, Cost `$60,967`): reports **`+$473,800` API PnL (`+777.14% API ROI`)**!
- Raw API `[0.05, 0.10)` (`N = 7,325`, `SettleWR = 4.5%`, Cost `$136,951`): reports **`+$194,966` API PnL (`+142.36% API ROI`)**!
- Raw API `[0.85, 1.00]` (`N = 17,714`, `SettleWR = 96.3%`, Cost `$4,891,744`): reports **`-$510,077` API PnL (`-10.43% API ROI`)**!

**Why?** Verified to the penny on concrete pairs (e.g., `btc-updown-5m-1779930900`: `Down` bought at `t=31s`, `avg_px=0.7703`, `1,171.62 sh`; `Up` bought at `t=220s`, `avg_px=0.0274`, `1,054.62 sh`): Polymarket's API credits **`$0.50` per merged share to EACH leg** (`0.50 * 1054.62 - 0.0274 * 1054.62 = +$498.41` vs API `+$498.38` on the losing `Up` leg; `0.50 * 1054.62 + 117.0 * 1.0 - 0.7703 * 1171.62 = -$258.19` exact match on the winning `Down` leg). True combined economic PnL = `+$498.38 - $258.19 = +$240.19`!

### 4.3 True Economic Decomposition: Standalone Underdogs vs Paired Merge-Lock Windows

#### A. Standalone (Unhedged 1-Side) Positions in `closed_positions.jsonl` (`N = 38,525` BTC/ETH Windows)

| Price Bucket | Windows (`N`) | Avg Entry Px | Settle WR% | Calib (`WR-Px`) | Total Cost ($) | True Realized PnL ($) | **True ROI%** | Med Shares | P90 Shares |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`[0.00, 0.05)`** | 1,583 | 0.0298 | 2.0% | -1.02c | $7,753 | -$3,389 | **-43.71%** | 100.0 | 500.0 |
| **`[0.05, 0.10)`** | 2,512 | 0.0722 | 3.9% | -3.32c | $28,140 | -$18,359 | **-65.24%** | 70.5 | 432.3 |
| **`[0.10, 0.15)`** | 2,353 | 0.1220 | 6.7% | -5.52c | $50,605 | -$29,603 | **-58.50%** | 73.7 | 482.2 |
| **`[0.15, 0.25)`** | 4,011 | 0.1955 | 12.2% | -7.34c | $155,516 | -$84,150 | **-54.11%** | 100.0 | 506.1 |
| **`[0.25, 0.35)`** | 3,005 | 0.2950 | 20.3% | -9.24c | $175,402 | -$75,478 | **-43.03%** | 100.0 | 504.1 |
| *Subtotal `< 0.35`* | ***13,464*** | — | *10.3%* | — | ***$417,416*** | ***-$210,979*** | ***-50.54%*** | — | — |
| `[0.35, 0.50)` | 4,490 | 0.4281 | 40.5% | -2.37c | $322,367 | -$35,813 | -11.11% | 79.3 | 435.2 |
| **`[0.50, 0.70)`** | 7,168 | 0.6051 | 72.2% | **+11.71c** | $939,201 | **+$211,808** | **+22.55%** | 100.0 | 554.3 |
| **`[0.70, 0.85)`** | 7,873 | 0.7743 | 91.1% | **+13.71c** | $1,551,912 | **+$319,395** | **+20.58%** | 122.0 | 652.9 |
| **`[0.85, 1.00]`** | 5,530 | 0.9057 | 97.5% | **+6.97c** | $1,038,953 | **+$90,279** | **+8.69%** | 100.0 | 501.6 |
| *Subtotal `>= 0.50`* | ***20,571*** | — | *86.2%* | — | ***$3,530,066*** | ***+$621,482*** | ***+17.61%*** | — | — |

Standalone `< 0.35` loses money in **8 out of 8 BTC/ETH markets**: `BTC 5m` (`N=6,281`, `-$153,540`, `-54.39%`), `BTC 15m` (`N=2,214`, `-$46,589`, `-51.06%`), `BTC 1h` (`N=420`, `-$6,891`, `-63.07%`), `BTC 4h` (`N=37`, `-$1,331`, `-84.53%`), `ETH 5m` (`N=2,613`, `-$1,130`, `-4.99%`), `ETH 15m` (`N=1,675`, `-$629`, `-8.91%`), `ETH 1h` (`N=197`, `-$602`, `-43.24%`), `ETH 4h` (`N=27`, `-$268`, `-98.73%`).

#### B. Paired (2-Side) Windows Containing an `avg_price < 0.35` Leg (`N = 27,468` Windows, `$7.32M` Cost)

| Paired Execution Pattern (`first_entry_at` order) | Windows (`N`) | Med `dt` (Under - Opp) | Med `Sum AvgPx` (`% < 1.00`) | Misleading Leg API PnL (`ROI%`) | **TRUE Pair Win%** | **TRUE Pair Cost ($)** | **TRUE Combined PnL ($)** | **TRUE Pair ROI%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fav_first_then_under35_tplock`** *(TP_LOCK / Merge)* | **15,241** | **`+146s`** *(late hedge)* | **0.7796** (`88.1%`) | +$636,449 (`+111.7%`) | **80.6%** | $3,854,734 | **+$905,138** | **+23.48%** |
| **`simultaneous_15s`** *(2-sided spread/bundle)* | 2,611 | `0s` | 0.8997 (`73.2%`) | +$47,391 (`+29.6%`) | 60.7% | $775,085 | **+$63,456** | **+8.19%** |
| **`under35_first_then_opp`** *(early dip / flip rescue)* | 9,616 | `-128s` | 0.9916 (`51.5%`) | +$185,098 (`+33.4%`) | 39.9% | $2,692,356 | +$36,834 | **+1.37%** |
| **Total Paired `< 0.35`** | **27,468** | — | — | +$868,938 | — | **$7,322,175** | **+$1,005,428** | **+13.73%** |

Paired `< 0.35` windows are profitable in **8 out of 8 BTC/ETH markets**: `BTC 5m` (`+$674,397`, `+14.16%`), `BTC 15m` (`+$200,899`, `+14.60%`), `BTC 1h` (`+$65,550`, `+18.39%`), `BTC 4h` (`+$28,480`, `+8.16%`), `ETH 5m` (`+$19,239`, `+25.82%`), `ETH 15m` (`+$6,815`, `+17.47%`), `ETH 1h` (`+$7,158`, `+2.98%`), `ETH 4h` (`+$2,892`, `+2.36%`).

### 4.4 Tick-by-Tick Intra-Window Fill Sequencing (`activity_recent.jsonl`)

Analyzing all `5,889` recent `5m`/`15m` windows in `activity_recent.jsonl`:
- **When does `almach` buy `< 0.35`?** Primarily **mid-to-late window** — NOT early panic!
  - On `5m` (`13,826` fills `< 0.35`): median `t_rel = 166.0s` (`IQR 117s–211s`); **`81.8%` occur after `t = 100s`** (`51.8%` in `100–200s`, `30.0%` in `200–300s`).
  - On `15m` (`5,713` fills `< 0.35`): median `t_rel = 583.0s` (`IQR 310s–733s`); **`76.0%` occur after `t = 300s`** (`48.5%` in final 5 minutes!).
- **Favorite-First -> `< 0.35` TP_LOCK (`N = 1,115` recent windows):** Median favorite first fill at **`t = 50.0s`**, median `< 0.35` opposite leg at **`t = 181.0s`**, `med_sum_vwap = 0.8643`, `44.7%` explicitly merged on-chain, closed PnL **`+$65,449.93`**.
  - *Example (`btc-updown-5m-1795464900`):* Bought favorite at `t = 14s` (`vwap = 0.6121`), bought opposite underdog at `t = 112s` (`vwap = 0.1779`, `sum_vwap = 0.7900`), merged for **`+$827.93`**.
- **True First-Fill `< 0.35` (`N = 1,104` recent windows):** Overall closed PnL across ALL `1,104` windows is **negative (`-$720.83`)**, confirming that even `almach` has **no standalone directional alpha starting from `< 0.35`** (`-$2,965.78` when left unhedged). Only on the **`20.7%`** where the underdog rallies hard enough to let `almach` buy the opposite side at `sum_vwap < 1.00` (synthetic swing TP via `MERGE`) does it generate `+$14,303.96` — e.g.:
  - *Example (`btc-updown-15m-1795694400`):* Bought `Down` at `t = 85s` (`first_px = 0.12`, `vwap = 0.144`, `657 sh`); after BTC dumped, bought `Up` at `t = 826s` (`vwap = 0.03`, `sum_vwap = 0.174`), merged for **`+$547.38`**!
  - *Example (`btc-updown-15m-1796508900`):* Bought `Up` at `t = 720s` (`first_px = 0.22`, `vwap = 0.2943`, `808 sh`), bought `Down` at `t = 849s` (`vwap = 0.0337`, `sum_vwap = 0.3279`), merged for **`+$543.02`**!

---

## 5. Strategic Synthesis & Engineering Implications

| Hypothesis Tested | Real-CLOB / Whale Evidence | Verdict |
| :--- | :--- | :---: |
| Polymarket CLOB over-panics and underprices `< 0.35` underdogs | **Refuted.** Negative calibration (`-2.4c` to `-5.0c` on BTC 5m; worst `-6.2c` to `-10.2c` in `0-20%` phase) across BTC & ETH. | **REJECT** |
| BTC / Dual-MA rejection bounce (`5m/15m/1h`) unlocks positive real-CLOB underdog alpha | **Refuted at realistic latency.** `0s` paper edge (`+15.6%` on `S1c` 5m) collapses to `-6.8%` at `2s` due to `+4.49c` CLOB repricing in 2s. | **REJECT** |
| Passive Maker-In saves fees on underdog bounces | **Strongly Refuted.** Severe adverse selection (`-32%` to `-77%` ROI; winners jump away unfilled, knives fill 100%). | **REJECT** |
| Fixed `2x–3x` Swing-TP / Maker Limit TP beats Hold on real CLOB | **Refuted overall.** Caps convex right-tail winners (`5x–23x`) while adding spread/fee drag (`18.6–33.4%` RT cost below `$0.15`). | **REJECT** |
| ETH-Lead cross-asset bounce (`S3`) or `4h` HTF MA (`240m`) | **Inconclusive / Watch-only.** `S3` 5m is `+11.2%` at `2s` (`t = +0.26`, 1 outlier drives entire PnL; 4/6 sessions negative); `240m` MA on 15m is `+47.4%` on only `N=28`. | **SHADOW / DO NOT DEPLOY** |
| Profitable whales (`almach`) harvest `< 0.35` via `BUY opposite + MERGE` | **Confirmed (`100%` of `113,512` trades are `BUY`, `0 SELL`).** Favorite-first -> `< 0.35` merge-lock earns `+$905k` (`+23.48% ROI`), while standalone `< 0.35` loses `-$211k` (`-50.54% ROI`). | **VALIDATE & RETAIN** |
