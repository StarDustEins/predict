# Deep 15m & 1h Data, Live/Paper Forensics & Tape Microstructure Audit

- **Reproducible Script**: [`scripts/research_15m_1h_tape_audit.py`](../../../scripts/research_15m_1h_tape_audit.py) (`uv run python scripts/research_15m_1h_tape_audit.py`)
- **Primary Snapshot**: `data/research/pg_snapshot_20261210_1330/` (up to `2026-12-10 13:24 UTC`)
- **Ground-Truth & Replay Bundle**: `data/research/convex495_20261209/` (`official.csv`, `convex_tape.sqlite3`, `BTCUSDT_1m.json`)
- **Scope**: Every figure in this document is produced directly by executing `scripts/research_15m_1h_tape_audit.py`.

---

## Executive Summary

1. **Dataset Hygiene & Ground Truth (`917,806` tape rows, `6,206` window results)**:
   - `pg_snapshot_20261210_1330` spans `2026-12-06 03:45 UTC` to `2026-12-10 13:24 UTC` and contains **347 unique BTC 15m** (`329,043` ticks), **88 BTC 60m** (`95,021` ticks), and **78 ETH 15m** (`10,365` ticks) markets in `market_tape`.
   - **Dead Books vs Quiet-Endgame Gaps**: Excluding truly frozen/dead orderbooks (`n_uniq_ask < 3` or `ask_range < 0.04`) removes **10 BTC 15m**, **1 BTC 60m**, and **8 ETH 15m** windows, leaving **335 BTC 15m** (`334` canonically resolved), **87 BTC 60m** (`86` resolved), and **68 ETH 15m** (`68` resolved) valid markets. Filtering entire windows on `max_gap > 20s` removes 93 additional BTC 15m windows (primarily late-window `0.99+` quiet books), introducing outcome-correlated censoring; instead, tick-level `quote_age <= 20s` at fixed clocks eliminates stale ticks without censoring valid windows.
   - **Canonical Ground Truth**: Across high-authority labels, `official.csv` (`40` BTC 15m), `onchain_position_closed`, `book_bid_override`, and `terminal_clob (>=0.85/<=0.15)` have **100.0% mutual agreement (0 disagreements)**. Across 15m & 1h `window_results` (`1,334` rows), **47 rows (3.52%)** were misgraded (including 7 traded rows inflating reported PnL by `+$36.15` total: `+$11.15` LIVE on `POLY-HAR-BTC60M` and `+$25.00` PAPER across `PO2BTC15M`, `CREV15M`, and `ALMBTC1H`).

2. **Why ALL Existing 15m Strategies Fail the Trilemma (`High PnL + Good Win Rate + Good Trade Frequency`)**:
   - **Underdog Convexity (`CREV15M`, `CONVEX-15M-ASK495`, `APEX15M`, `APEX-BTC15M`)**: Live `POLY-LIVE-CREV15M` earned `+$11.08` (`+14.39%` ROI, `40.0%` WR across `35/82` windows) before getting **auto-demoted on Dec 10 06:30 UTC** after a 4-loss streak (`Dec 10 LIVE`: `4W/9L`, `-8.4%` ROI; `Dec 10 PAPER CONVEX-ASK495`: `9W/20L`, `-17.9%` ROI; `APEX15M + APEX-BTC15M`: `3W/14L = 17.6%` WR, `-$17.73`). Two root causes: (a) **48.5% FAK rejection rate** on `CREV15M` where the **33 REJECTED** orders had **54.5% WR (`+20.2 pp` edge)** and jumped **`+8.76c` in 0.5s**, vs **40.0% WR (`+7.5 pp` edge)** on the **35 FILLED** orders; (b) **51% of trades occurred when parent 1h trend was Neutral (`|1h| <= 15bp`)**, losing `-$11.98` (`30.9%` WR), whereas `With 1h (>+15bp)` live `CREV15M` hit `62.5%` WR (`+$12.08`, `+60.9%` ROI).
   - **Late Favorite Grinding (`PURE-BTC15M`, `C1FLB15M`)**: High win rate (**86.5%–93.1%**) but structurally thin post-fee edge (`avg_entry = 0.869–0.939`, breakeven ~93% in `0.90–0.96`), low trade rate (**14.6%–36.3%**), and **79.2% FAK rejection rate** (`118/149` rejected on `PURE-BTC15M`). One single loss (`-88c` to `-94c`) wipes out 10–14 wins (`+$4.92` LIVE / `+$1.30%` ROI; `-$6.00` PAPER; `+$9.02` / `+3.10%` ROI on `C1FLB15M`).
   - **Legacy / Mid-Band / Market-Making (`RGMM15M`, `ALMBTC15M`, `SNIPER-BTC15M`, `TWAP-END-15M`, `PO2BTC15M`)**: All negative in canonical PnL (`-$5.70`, `-$6.83`, `+$0.61` on 4 trades, `$0.00` on 0 trades, `-$10.40`).

3. **BTC 15m & 1h Tape Calibration — Where the Real Edge Lives**:
   - **Raw Unconditional Surface**: Unconditionally on BTC 15m (`theta=0.05`), only underdogs `0.20–0.40` have positive post-fee EV (`+1.80c` to `+1.93c/sh`, positive in both Train and OOS), while `0.45–0.96` is **unconditionally negative** (`-0.48c` to `-5.53c/sh`). On BTC 1h (`theta=0.01`, 5× lower fee), underdogs `0.10–0.50` earn `+1.01c` to `+4.04c/sh` and `0.90–0.96` breaks even (`+0.01c/sh`).
   - **Side Skew**: On BTC 15m (`49.40%` base Up WR), `Down` outperforms `Up` across almost every band (`-0.30c` overall vs `-2.87c` for `Up`; in Underdogs `<0.45`: `Down = +2.50c/sh` vs `Up = -1.02c/sh`).
   - **Capacity & Latency**: BTC 15m median spread is **1c (`0.01`) at p90** across every band, with median L1 depth of **296–860 shares (`$85–$808` USD)** — 2×–4× deeper than BTC 1h (`$32–$278` USD below `0.92`). Unconditional post-signal ask drift over `+0.5s/+1.5s/+3.0s` is near zero (`±0.1c`), proving 15m is **not inherently latency-toxic**; latency toxicity concentrates specifically when chasing fast `<= -2c` dips in `0.60–0.96` (`+0.15c` to `+0.22c` adverse bounce) or fading rapid snaps (`CREV15M` `REJECTED` orders jumping `+8.76c` in `0.5s`).

4. **Cross-Horizon Breakthrough (`1h <-> 15m` + `15m Fair Value`) — Breaking the Trilemma**:
   - **Parent 1h Trend Alignment is the #1 Regime Filter on 15m**: Because 15m binary markets reset to `0.50/0.50` every 15 minutes, they systematically underprice hourly drift persistence in the `0.45–0.60` Mid band and `0.18–0.45` Underdog dips:
     - **`Mid (0.45–0.60)` + `With 1h (>+15 bps)`**: `n=1,154` across `190` windows — **`61.79%` Win Rate, `+8.72c/sh` Post-Fee EV (`+16.44%` ROI; Train `+11.06c`, OOS `+4.19c`)**! Adding mild 15m BS value (`pf15_disloc >= -0.02`) lifts this to **`66.34%` WR, `+13.53c/sh` EV (`+25.62%` ROI; Train `+17.52c`, OOS `+4.82c`)** across `183/334` windows! Contrast with `Counter 1h (<-15 bps)`: **`39.62%` WR, `-13.04c/sh` EV (`-24.77%` ROI)**.
     - **`Underdog (0.18–0.45)` + `With 1h (>+15 bps)` + `pf15_disloc >= +0.02`**: `n=497` across `104` windows — **`50.10%` Win Rate at `0.339` avg ask -> `+15.07c/sh` Post-Fee EV (`+43.03%` ROI; Train `+16.64c`, OOS `+11.91c`)**!
     - **`Fav (0.60–0.80)` + `pf15_disloc >= +0.03`**: `n=416` across `156` windows — **`75.72%` Win Rate at `0.685` avg ask -> `+6.18c/sh` Post-Fee EV (`+8.88%` ROI; Train `+5.01c`, OOS `+8.54c`)**!
   - **5m <-> 15m Checkpoints**: At `t=615s` (after 2nd 5m sub-candle), `5m_CLOB_mid - 15m_Ask >= +0.10` (`n=168`) yields `35.71%` WR at `0.266` (`+8.21c/sh` EV, `+29.87%` ROI; Train `+11.52c`, OOS `+4.01c`), and `pf15_disloc >= +0.05` yields `+18.62c/sh` EV (`+54.18%` ROI).

---

## 1. Complete Dataset Inventory, Hygiene & Canonical Ground Truth

### 1.1 Snapshot & Auxiliary File Inventory

| Artifact / Table | Rows | Unique `condition_id` | UTC Time Span | Notes |
| :--- | ---: | ---: | :--- | :--- |
| `pg_snapshot_20261210_1330/window_results.csv.gz` | 6,206 | 2,869+ | `2026-12-06 03:45` -> `2026-12-10 13:20` | LIVE + PAPER across 5m/15m/60m/240m |
| `pg_snapshot_20261210_1330/fills.csv.gz` | 2,818 | — | `2026-12-06 03:45` -> `2026-12-10 13:23` | Actual & paper fills with fees & notional |
| `pg_snapshot_20261210_1330/order_events.csv.gz` | 4,191 | — | `2026-12-06 17:11` -> `2026-12-10 09:53` | Live CLOB submit/ack/fill/reject/cancel |
| `pg_snapshot_20261210_1330/intel_snapshots.csv.gz` | 6,469 | — | `2026-12-08 00:45` -> `2026-12-10 13:24` | Spot/perp OFI, basis, DVOL, CB premium |
| `pg_snapshot_20261210_1330/market_tape.csv.gz` | 917,806 | 2,649 | `2026-12-06 17:10` -> `2026-12-10 13:24` | Tick-level CLOB + spot + L1 sizes |
| `pg_snapshot_20261210_1330/strategy_config_deployments.csv.gz` | 12 | — | `2026-12-08 06:48` -> `2026-12-09 06:57` | Config fingerprints & changes |
| `pg_snapshot_20261210_1330/strategy_risk_state.csv.gz` | 8 | — | up to `2026-12-10 13:24` | Shows `CREV15M` demoted at `12-10 06:30 UTC` |
| `convex495_20261209/official.csv` | 40 | 40 | `2026-12-09 02:45` -> `2026-12-09 12:30` | Polymarket Data API official 15m BTC payouts |
| `convex495_20261209/convex_tape.sqlite3` | 28,797 | 41 | `2026-12-09 02:30` -> `2026-12-09 12:42` | 100% subset of `pg_snapshot` (`66` OE, `40` WR) |
| `convex495_20261209/BTCUSDT_1m.json` | 2,100 | — | `2026-12-08 01:30` -> `2026-12-09 12:29` | 1m Binance spot klines |

### 1.2 `market_tape` Orderbook Hygiene by Horizon

To prevent double-counting when multiple strategies log the same `condition_id`, we evaluate each `(condition_id, strategy_id)` stream within `0 <= t_rel <= interval_sec` and select the best stream per unique market (`not dead_book > not gap>20s > has L1 size > has btc_mid > tick count`).

| Market | Raw Ticks | In-Window Ticks | Raw `cid`s | In-Win `cid`s | Span (UTC) | `not_dead_book` | `dead_book` (`uniq<3` \| `rng<0.04`) | `uniq<3` | `rng<0.04` | `max_gap>20s` | `clean_strict` (All 3 Pass) | `L1_sz` `cid`s |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC 15m** | 329,043 | 328,129 | 347 | 345 | `12-06 19:42 -> 12-10 13:24` | **335** | **10** | 9 | 10 | 103 | **242** | 179 |
| **BTC 60m** | 95,021 | 95,021 | 88 | 88 | `12-06 19:42 -> 12-10 13:23` | **87** | **1** | 1 | 1 | 47 | **41** | 46 |
| **ETH 15m** | 10,365 | 9,478 | 78 | 76 | `12-08 04:15 -> 12-09 02:30` | **68** | **8** | 8 | 8 | 44 | **32** | 39 |
| *BTC 5m* | 270,713 | 261,506 | 1,049 | 1,047 | `12-06 17:10 -> 12-10 13:23` | 965 | 82 | 75 | 82 | 165 | 874 | 529 |
| *ETH 5m* | 113,121 | 98,546 | 820 | 811 | `12-07 07:30 -> 12-10 13:24` | 747 | 64 | 54 | 64 | 161 | 649 | 455 |
| *BTC 240m* | 46,248 | 46,248 | 20 | 20 | `12-07 09:00 -> 12-10 13:24` | 19 | 1 | 0 | 1 | 19 | 1 | 13 |
| *SOL 5m* | 50,657 | 50,657 | 245 | 245 | `12-07 07:30 -> 12-08 03:53` | 245 | 0 | 0 | 0 | 26 | 219 | 0 |
| *BTC 1440m* | 2,638 | 2,638 | 2 | 2 | `12-08 06:12 -> 12-09 02:30` | 2 | 0 | 0 | 0 | 2 | 0 | 2 |

**Critical Methodological Finding on `max_gap > 20s` Window Exclusion**:
- True dead orderbooks (`n_uniq_ask < 3` or `ask_range < 0.04`) occurred during the Dec 8 CLOB feed stall (`10` BTC 15m, `1` BTC 60m, `8` ETH 15m).
- By contrast, `max_gap > 20s` at the *window* level triggers on **93 additional BTC 15m windows** (e.g. `25/54` `ALMBTC15M` windows and `36/138` `CREV15M` windows where `median(max_fav_bid) = 0.997` and ticks stopped changing once the market settled near `0.99/0.01`, plus sparse 5s sampling on `PO2ETH15M`). Excluding whole windows on `max_gap > 20s` creates outcome-correlated censoring (artificially lifting `0.20–0.40` underdog EV from `+1.9c` to `+6.6–7.0c`). Therefore, Section 3 excludes `dead_book` windows (`334` resolved BTC 15m, `86` BTC 60m) and enforces **tick-level `quote_age <= 20s`** at every fixed clock.

### 1.3 Canonical Ground-Truth Resolution Table & Misgraded Window Audit

Applying the strict hierarchy `official.csv > onchain_position_closed > book_bid_override > terminal_clob (>=0.85/<=0.15) > twap_close > book_bid > book_mid`:

- **Cross-Source Agreement**:
  - `official.csv` vs `terminal_clob`: **33 / 33 (100.0%)**
  - `official.csv` vs `onchain_position_closed`: **9 / 9 (100.0%)**
  - `onchain_position_closed` vs `terminal_clob`: **55 / 55 (100.0%)**
  - `book_bid_override` vs `terminal_clob`: **59 / 59 (100.0%)**
  - `book_bid_override` vs `onchain_position_closed`: **6 / 6 (100.0%)**

- **Canonical Resolution Source Breakdown**:

| Market | Total `cid`s (`tape \| wr`) | `terminal_clob` | `official_csv` | `onchain` | `override` | `twap_close` (incl. tie-break) | `book_bid` | `book_mid` | `unresolved` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC 15m** (tape only: 347) | 364 | 236 | 40 | 21 | 6 | 53 | 3 | 2 | 3 |
| **BTC 60m** (tape only: 88) | 92 | 69 | 0 | 8 | 1 | 12 | 0 | 0 | 2 |
| **ETH 15m** (tape only: 78) | 78 | 47 | 0 | 0 | 0 | 0 | 25 | 4 | 2 |

- **Misgraded 15m & 1h Windows (`47 / 1,334` = `3.52%` of rows; `7` traded rows, `+$36.15` total PnL inflation)**:
  - **Untraded misgradings (`40` rows)**: `31` `book_bid` rows (Dec 8 frozen book vs `official_csv`/`twap_close`), `2` `book_mid` rows, `7` `twap_close` rows (`spot_open` divergence across strategies or Chainlink vs 60s TWAP).
  - **All 7 Traded Misgraded Rows (15m & 1h)**:

| Settled (UTC) | Iv | Strategy | Mode | Side | Rep Winner (`source`) | Canon Winner (`canon_source`) | Cost ($) | Rep PnL ($) | Canon PnL ($) | Inflation ($) |
| :--- | :---: | :--- | :---: | :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `12-07 21:00` | 60m | `POLY-HAR-BTC60M` | **LIVE** | Up | Up (`twap_close`) | **Down** (`terminal_clob`) | 3.79 | +2.21 | **-3.79** | **+6.00** |
| `12-07 23:00` | 60m | `POLY-HAR-BTC60M` | **LIVE** | Up | Up (`twap_close`) | **Down** (`terminal_clob`) | 3.36 | +1.79 | **-3.36** | **+5.15** |
| `12-08 09:45` | 15m | `POLY-PAPER-PO2BTC15M` | PAPER | Down | Down (`book_bid`) | **Up** (`twap_close`) | 2.61 | +2.39 | **-2.61** | **+5.00** |
| `12-08 10:00` | 60m | `POLY-PAPER-ALMBTC1H` | PAPER | Down | Down (`twap_close`) | **Up** (`twap_tie_clob_lean`) | 2.05 | +2.95 | **-2.05** | **+5.00** |
| `12-08 15:00` | 15m | `POLY-PAPER-PO2BTC15M` | PAPER | Up | Up (`book_bid`) | **Down** (`twap_close`) | 2.61 | +2.39 | **-2.61** | **+5.00** |
| `12-08 15:15` | 15m | `POLY-PAPER-PO2BTC15M` | PAPER | Up | Up (`book_bid`) | **Down** (`twap_close`) | 2.56 | +2.44 | **-2.56** | **+5.00** |
| `12-08 23:00` | 15m | `POLY-PAPER-CREV15M` | PAPER | Up | Up (`twap_close`) | **Down** (`terminal_clob`) | 4.32 | +5.68 | **-4.32** | **+10.00** |

*Note*: On `12-08 10:00` (60m `0x0124fdef30`), `POLY-PAPER-ALMBTC1H` started mid-window at `t_rel = 288.6s`, latching a corrupted `spot_open = 47,857.59` vs `POLY-HAR-BTC60M`'s true open `47,803.27` while terminal CLOB at `t_rel = 3595s` was `up_bid = 0.60, dn_bid = 0.39`. Thus `HAR-BTC60M` (`Up`) was correct and `ALMBTC1H` (`Down`) was a phantom win.

---

## 2. Full Performance Audit of All Existing 15m & 1h Strategies (up to Dec 10 13:23 UTC)

### 2.1 Complete 15m & 1h Strategy Leaderboard (Canonical Outcomes)

| Iv | Sym | Mode | Strategy ID | Family | Obs | Trd | Trd% | W/L | WR% | Avg Entry | Cost ($) | Fees ($) | Rep PnL ($) | Canon PnL ($) | Canon ROI% | $/day | MaxDD ($) | PF | Span (UTC) |
| :---: | :---: | :---: | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **15m** | BTC | **LIVE** | `POLY-LIVE-CREV15M` | `convex_reversal` | 82 | 35 | 42.7% | 14/21 | 40.0% | 0.338 | 76.99 | 2.39 | +11.08 | **+11.08** | **+14.39%** | +9.50 | 13.04 | 1.25 | `12-09 02:45 -> 12-10 06:30` |
| **15m** | BTC | **LIVE** | `POLY-PURE-BTC15M` | `pure_poly` | 123 | 37 | 30.1% | 32/5 | 86.5% | 0.869 | 377.42 | 1.63 | +4.92 | **+4.92** | +1.30% | +3.38 | 20.09 | 1.18 | `12-07 01:45 -> 12-08 12:30` |
| **15m** | BTC | **LIVE** | `POLY-SNIPER-BTC15M` | `mtf_sniper` | 33 | 4 | 12.1% | 3/1 | 75.0% | 0.705 | 14.39 | 0.09 | +0.61 | **+0.61** | +4.23% | +1.72 | 2.05 | 1.30 | `12-06 17:15 -> 12-07 01:30` |
| **15m** | BTC | **LIVE** | `POLY-TWAP-END-15M` | `twap_endgame` | 33 | 0 | 0.0% | 0/0 | — | — | 0.00 | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | `12-07 09:00 -> 12-07 17:00` |
| **15m** | BTC | **LIVE** | `(empty)` | `classic/favorite_mm` | 5 | 2 | 40.0% | 1/1 | 50.0% | 0.640 | 6.40 | 0.00 | -1.40 | **-1.40** | -21.87% | -26.88 | 2.75 | 0.49 | `12-06 16:00 -> 12-06 17:00` |
| **15m** | BTC | PAPER | `POLY-PAPER-C1FLB15M` | `pure_poly_c1flb` | 91 | 33 | 36.3% | 30/3 | 90.9% | 0.877 | 290.98 | 1.78 | +9.02 | **+9.02** | +3.10% | +9.52 | 10.72 | 1.35 | `12-09 14:45 -> 12-10 13:15` |
| **15m** | BTC | PAPER | `POLY-LIVE-CREV15M` | `convex_reversal` | 57 | 30 | 52.6% | 11/19 | 36.7% | 0.326 | 60.58 | 1.90 | +5.42 | **+5.42** | +8.94% | +6.19 | 14.17 | 1.14 | `12-09 16:30 -> 12-10 13:15` |
| **15m** | BTC | PAPER | `POLY-PAPER-CREV15M` | `convex_reversal` | 26 | 5 | 19.2% | 2/3 | 40.0% | 0.358 | 18.47 | 0.57 | +11.53 | **+1.53** | +8.29% | +5.65 | 7.73 | 1.14 | `12-08 20:15 -> 12-09 02:30` |
| **15m** | BTC | PAPER | `POLY-TWAP-END-15M` (+`PAPER-TWAP`) | `twap_endgame` | 44 | 0 | 0.0% | 0/0 | — | — | 0.00 | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | `12-07 08:45 -> 12-08 03:45` |
| **15m** | ETH | PAPER | `POLY-PAPER-PO2ETH15M` | `preopen_mr_5m` | 76 | 2 | 2.6% | 1/1 | 50.0% | 0.530 | 5.47 | 0.12 | -0.47 | **-0.47** | -8.67% | -0.51 | 2.76 | 0.83 | `12-08 04:30 -> 12-09 02:30` |
| **15m** | BTC | PAPER | `CONVEX-15M-ASK495` (`(empty)`) | `convex_ask495` | 76 | 41 | 53.9% | 15/26 | 36.6% | 0.347 | 140.68 | 4.28 | -1.04 | **-1.04** | -0.74% | -1.31 | 40.73 | 0.99 | `12-09 18:30 -> 12-10 13:15` |
| **15m** | BTC | PAPER | `POLY-PAPER-APEX15M` | `apex_alpha` | 30 | 12 | 40.0% | 3/9 | 25.0% | 0.278 | 18.81 | 0.64 | -3.81 | **-3.81** | -20.25% | -12.19 | 6.51 | 0.72 | `12-10 06:00 -> 12-10 13:15` |
| **15m** | BTC | PAPER | `POLY-PAPER-RGMM15M` | `regime_mm` | 165 | 24 | 14.5% | 15/9 | 62.5% | 0.666 | 80.70 | 1.30 | -5.70 | **-5.70** | -7.06% | -3.31 | 18.29 | 0.82 | `12-08 20:15 -> 12-10 13:15` |
| **15m** | BTC | PAPER | `POLY-PURE-BTC15M` | `pure_poly` | 199 | 29 | 14.6% | 27/2 | 93.1% | 0.939 | 256.00 | 0.87 | -6.00 | **-6.00** | -2.35% | -2.24 | 12.66 | 0.73 | `12-07 21:15 -> 12-10 13:15` |
| **15m** | BTC | PAPER | `POLY-PAPER-ALMBTC15M` | `almach` | 69 | 29 | 42.0% | 17/12 | 58.6% | 0.469 | 196.83 | 0.03 | -6.83 | **-6.83** | -3.47% | -8.00 | 11.43 | 0.70 | `12-08 06:15 -> 12-09 02:30` |
| **15m** | BTC | PAPER | `POLY-PAPER-PO2BTC15M` | `preopen_mr_5m` | 76 | 4 | 5.3% | 0/4 | 0.0% | 0.508 | 10.40 | 0.25 | +4.60 | **-10.40** | -100.0% | -11.22 | 10.40 | 0.00 | `12-08 04:30 -> 12-09 02:30` |
| **15m** | BTC | PAPER | `POLY-PAPER-APEX-BTC15M` | `apex_alpha` | 13 | 5 | 38.5% | 0/5 | 0.0% | 0.321 | 13.92 | 0.46 | -13.92 | **-13.92** | -100.0% | -102.78 | 13.92 | 0.00 | `12-10 02:45 -> 12-10 05:45` |
| **60m** | BTC | **LIVE** | `POLY-HAR-BTC60M` | `har_mr_1h` | 77 | 37 | 48.1% | 28/9 | 75.7% | 0.704 | 169.08 | 0.48 | +16.10 | **+4.95** | +2.93% | +1.47 | 18.19 | 1.11 | `12-07 05:00 -> 12-10 13:00` |
| **60m** | BTC | **LIVE** | `POLY-PURE-BTC60M` | `pure_poly` | 3 | 3 | 100.0% | 3/0 | 100.0% | 0.847 | 13.30 | 0.00 | +1.70 | **+1.70** | +12.78% | +13.60 | 0.00 | inf | `12-07 02:00 -> 12-07 04:00` |
| **60m** | BTC | **LIVE** | `(empty)` | `classic/favorite_mm` | 2 | 1 | 50.0% | 1/0 | 100.0% | 0.670 | 3.35 | 0.00 | +1.65 | **+1.65** | +49.25% | +19.80 | 0.00 | inf | `12-06 16:00 -> 12-06 17:00` |
| **60m** | BTC | **LIVE** | `POLY-TWAP-END-1H` | `twap_endgame` | 8 | 0 | 0.0% | 0/0 | — | — | 0.00 | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | `12-07 09:00 -> 12-07 16:00` |
| **60m** | BTC | **LIVE** | `POLY-SNIPER-BTC60M` | `mtf_sniper` | 8 | 1 | 12.5% | 0/1 | 0.0% | 0.360 | 1.80 | 0.00 | -1.80 | **-1.80** | -100.0% | -5.40 | 1.80 | 0.00 | `12-06 18:00 -> 12-07 01:00` |
| **60m** | BTC | PAPER | `POLY-TWAP-END-1H` | `twap_endgame` | 11 | 0 | 0.0% | 0/0 | — | — | 0.00 | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | `12-07 17:00 -> 12-08 03:00` |
| **60m** | BTC | PAPER | `POLY-PAPER-ALMBTC1H` | `almach` | 16 | 6 | 37.5% | 3/3 | 50.0% | 0.665 | 65.23 | 0.03 | +4.77 | **-0.23** | -0.35% | -0.28 | 5.88 | 0.97 | `12-08 07:00 -> 12-09 02:00` |
| **60m** | BTC | PAPER | `POLY-PAPER-APEX1H` | `apex_alpha` | 8 | 1 | 12.5% | 0/1 | 0.0% | 0.635 | 2.96 | 0.01 | -2.96 | **-2.96** | -100.0% | -8.89 | 2.96 | 0.00 | `12-10 06:00 -> 12-10 13:00` |
| **60m** | BTC | PAPER | `POLY-PAPER-APEX-BTC1H` | `apex_alpha` | 3 | 3 | 100.0% | 1/2 | 33.3% | 0.723 | 11.14 | 0.14 | -6.14 | **-6.14** | -55.12% | -49.12 | 7.15 | 0.14 | `12-10 03:00 -> 12-10 05:00` |

*(Auxiliary context: BTC 240m `POLY-HAR-BTC4H` LIVE `15` obs, `6` trd, `6/0 (100%)`, `+$8.39`, `+36.47%` ROI; BTC 5m LIVE `classic/favorite_mm` `+$36.38`, while LIVE `regime_mm` `-$24.04`, `almach` `-$19.50`, `pure_poly` `-$8.92`, `convex_reversal` `-$5.42`.)*

### 2.2 Execution Funnel, FAK Rejection Rate & Missed Alpha (`order_events` + `market_tape`)

| Iv | Strategy ID | `SUBMIT_M` | `SUBMIT_T` | `ACCEPTED` | `FILLED` | `REJECTED` | `CANCELED` | FAK Rej% | `acc_p50` (ms) | `fld_p50` (ms) | `rej_p50` (ms) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15m | `POLY-LIVE-CREV15M` | 0 | 68 | 35 | 35 | **33** | 1 | **48.5%** | 272.0 | 292.0 | 501.0 |
| 15m | `POLY-PURE-BTC15M` | 49 | 149 | 80 | 81 | **118** | 13 | **79.2%** | 212.5 | 1,108.0 | 198.5 |
| 15m | `POLY-SNIPER-BTC15M` | 11 | 0 | 11 | 0 | 0 | 11 | — | 55.0 | — | — |
| 15m | `POLY-TWAP-END-15M` | 11 | 0 | 10 | 0 | 1 | 10 | — | 59.0 | — | 50.0 |
| 60m | `POLY-HAR-BTC60M` | 0 | 113 | 37 | 37 | **76** | 1 | **67.3%** | 234.0 | 241.0 | 204.0 |
| 60m | `POLY-PURE-BTC60M` | 33 | 0 | 33 | 6 | 0 | 27 | — | 50.0 | 16,401.5 | — |

**Canonical `SUBMIT_TAKER (BUILD)` FILLED vs. REJECTED Comparison**:

| Iv | Strategy ID | Status | Orders | Unique `cid`s | Canon WR% | Avg Sub Ask | Avg Limit | Edge (`WR - Ask`) | Drift `+0.5s` | Drift `+1.5s` | Drift `+3.0s` | Drift `+5.0s` |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15m | `POLY-LIVE-CREV15M` | **FILLED** | 35 | 35 | **40.0%** | 0.325 | 0.357 | +7.5 pp | +$0.0134 | +$0.0134 | +$0.0151 | +$0.0134 |
| 15m | `POLY-LIVE-CREV15M` | **REJECTED** | 33 | 24 | **54.5%** | 0.343 | 0.374 | **+20.2 pp** | **+$0.0876** | **+$0.1118** | **+$0.1245** | **+$0.1194** |
| 15m | `POLY-PURE-BTC15M` | **FILLED** | 31 | 30 | 90.3% | 0.897 | 0.928 | +0.6 pp | -$0.0009 | -$0.0001 | +$0.0039 | +$0.0015 |
| 15m | `POLY-PURE-BTC15M` | **REJECTED** | 118 | 2 | **100.0%** | 0.942 | 0.957 | +5.8 pp | +$0.0002 | +$0.0008 | +$0.0014 | +$0.0014 |
| 60m | `POLY-HAR-BTC60M` | **FILLED** | 37 | 37 | **75.7%** | 0.716 | 0.730 | +4.1 pp | +$0.0098 | +$0.0095 | +$0.0100 | +$0.0153 |
| 60m | `POLY-HAR-BTC60M` | **REJECTED** | 76 | 18 | 60.5% | 0.733 | 0.736 | -12.8 pp | +$0.0264 | +$0.0269 | +$0.0336 | +$0.0380 |

### 2.3 Why Existing 15m Strategies Fail the Trilemma (PnL × Win Rate × Trade Frequency)

| Strategy Class | Regime Split / Evidence (`pg_snapshot_20261210_1330`) | Exact Failure Mode |
| :--- | :--- | :--- |
| **`convex_reversal` & `convex_ask495`** (`CREV15M`, `ASK495`) | `CREV15M LIVE` Dec 9: `10W/12L (45.5%), +$13.38 (+27.1%)` -> **Dec 10 (`00:00-06:30`): `4W/9L (30.8%), -$2.30 (-8.4%)` -> Demoted**. `ASK495 PAPER` Dec 9: `6W/6L (50.0%), +$17.41 (+46.3%)` -> **Dec 10: `9W/20L (31.0%), -$18.44 (-17.9%)`**. | **1) Low WR (36–40%) & 4-loss demotions**; **2) 48.5% FAK adverse selection**: best signals (`54.5% WR, +8.76c/+0.5s`) get killed while slower fills (`40.0% WR`) fill; **3) No 1h trend filter**: `51%` of fills fired in `Neutral 1h` chop (`30.9%` WR, `-$11.98`), vs `62.5%` WR (`+$12.08`) when `CREV15M LIVE` aligned `With 1h (>+15bp)`. |
| **`apex_alpha`** (`APEX-BTC15M`, `APEX15M`) | `APEX-BTC15M`: `0W/5L (0.0%), -$13.92 (-100%)`; `APEX15M`: `3W/9L (25.0%), -$3.81 (-20.3%)`. Combined: `3W/14L (17.6% WR), -$17.73 (-54.2% ROI)`. | Deployed solely into Dec 10 morning's trending/choppy regime with `entry_max_price = 0.495` (`avg_entry = 0.278–0.321`) and `min_impulse_bps = 3.5`; multi-fill averaging-down + mid-window flips (`0x018a48b630` bought `Down @ 0.44 & 0.34`, then flipped `Up @ 0.49` and lost) crushed WR. |
| **`pure_poly` & `C1FLB15M`** (`PURE-BTC15M`, `C1FLB15M`) | `PURE LIVE`: `32W/5L (86.5%), +$4.92 (+1.3% ROI, $20.09 MaxDD)`; `PURE PAPER`: `27W/2L (93.1%), -$6.00 (-2.4%)`; `C1FLB15M PAPER`: `30W/3L (90.9%), +$9.02 (+3.1%)`. | **High WR (87–93%), but negative/tiny EV + low trade rate (15–36%)**: `0.90–0.96` ask pays ~7c net vs ~93c risk (`1` loss = `13` wins). `79.2%` FAK rejection (`118/149`) on `PURE-BTC15M` + uncalibrated `0.90–0.96` negative tape EV (`-1.06c/sh` post-fee). |
| **`regime_mm`, `almach`, `mtf_sniper`, `twap_endgame`** | `RGMM15M`: `-$5.70` (`14.5%` trd); `ALMBTC15M`: `-$6.83` (`42%` trd); `SNIPER`: `4/33` trd (`+$0.61`); `TWAP-END-15M`: `0/77` trd (`$0`). | Either starved of fills (`0–14.5%` trade rate from unreachable caps/vol floors) or entering overpriced `0.55–0.80` favorites (`-4.5c` to `-5.5c/sh` EV on 15m tape). |

---

## 3. BTC 15m & BTC 1h Full Tape Calibration & Microstructure Atlas

- **Clean Resolved Window Pool**: **334 BTC 15m** windows (Train first 60% = `200` [`12-06 19:30 -> 12-09 03:30`], OOS last 40% = `134` [`12-09 03:45 -> 12-10 13:00`]) and **86 BTC 60m** windows (Train = `52`, OOS = `34`).
- **Base Window `Up` Win Rate**: `49.40%` on BTC 15m (`48.50%` Train / `50.75%` OOS); `52.33%` on BTC 60m.
- **Sampling Protocol**: Leak-free uniform fixed-clock sampling (`t_rel = 15, 45, ..., 885s` for 15m; `60, 180, ..., 3540s` for 1h), requiring `quote_age <= 20s`, valid two-sided book, evaluating `Up` and `Down` symmetrically with exact Polymarket taker fee (`theta = 0.05` on 15m, `theta = 0.01` on 1h).

### 3.1 Ask Price Bucket Calibration (BTC 15m vs. BTC 1h)

| Ask Bucket | 15m `N` | 15m Win% | 15m Avg Ask | 15m EV (`theta=0.05`) | 15m Train EV | 15m OOS EV | 1h `N` | 1h Win% | 1h Avg Ask | 1h EV (`theta=0.01`) | 1h Train EV | 1h OOS EV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.10–0.20` | 1,132 | 14.84% | 0.1470 | -0.0049 | -0.0134 | +0.0073 | 274 | 16.79% | 0.1452 | **+0.0215** | +0.0248 | +0.0153 |
| `0.20–0.30` | 1,332 | **27.48%** | 0.2475 | **+0.0180** | +0.0200 | **+0.0153** | 355 | 29.01% | 0.2478 | **+0.0404** | +0.0087 | +0.0982 |
| `0.30–0.40` | 1,879 | **37.68%** | 0.3462 | **+0.0193** | +0.0237 | **+0.0134** | 497 | 38.43% | 0.3465 | **+0.0356** | +0.0072 | +0.0785 |
| `0.40–0.50` | 2,482 | 45.41% | 0.4466 | -0.0048 | +0.0063 | -0.0200 | 679 | 46.10% | 0.4484 | +0.0101 | +0.0420 | -0.0339 |
| `0.50–0.60` | 2,969 | 52.98% | 0.5377 | -0.0203 | -0.0278 | -0.0068 | 768 | 52.47% | 0.5419 | -0.0196 | -0.0586 | +0.0266 |
| `0.60–0.70` | 2,001 | 59.82% | 0.6421 | -0.0553 | -0.0560 | -0.0545 | 514 | 59.73% | 0.6427 | -0.0477 | -0.0106 | -0.1064 |
| `0.70–0.80` | 1,475 | 70.64% | 0.7416 | -0.0446 | -0.0488 | -0.0390 | 392 | 69.90% | 0.7412 | -0.0441 | -0.0171 | -0.0892 |
| `0.80–0.90` | 1,168 | 82.53% | 0.8441 | -0.0253 | -0.0273 | -0.0225 | 288 | 76.04% | 0.8433 | -0.0842 | -0.0772 | -0.0992 |
| `0.90–0.96` | 695 | 91.94% | 0.9266 | -0.0106 | +0.0162 | -0.0505 | 182 | 92.86% | 0.9278 | +0.0001 | -0.0313 | +0.0367 |

**Takeaway**: Unconditionally, BTC 15m exhibits **Reverse-FLB** in `0.20–0.40` (`+1.80c` to `+1.93c/sh`, stable in Train and OOS) and persistent overpricing across the entire `0.50–0.90` favorite zone (`-2.03c` to `-5.53c/sh`). Without conditioning on fair value or higher-timeframe trend, **NO unconditional bucket in `0.40–0.96` has positive EV on 15m**.

### 3.2 BTC 15m Time-in-Window (`t_rel`) × Ask Price Band Surface

| `t_rel` Bucket | Band | `N` | Win% | Avg Ask | Post-Fee EV | Maker EV | ROI% | Train EV | OOS EV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0–60s` | Underdog (`<0.45`) | 284 | 41.20% | 0.3877 | **+0.0125** | +0.0243 | +3.14% | +0.0483 | -0.0286 |
| `0–60s` | Mid (`0.45–0.60`) | 794 | 50.63% | 0.5146 | -0.0207 | -0.0083 | -3.92% | -0.0264 | -0.0120 |
| `0–60s` | Fav (`0.60–0.80`) | 183 | 60.11% | 0.6426 | -0.0529 | -0.0415 | -8.09% | -0.0853 | -0.0195 |
| `60–180s` | Underdog (`<0.45`) | 844 | 36.14% | 0.3413 | **+0.0091** | +0.0200 | +2.59% | +0.0332 | -0.0225 |
| `60–180s` | Mid (`0.45–0.60`) | 1,006 | 51.49% | 0.5168 | -0.0143 | -0.0019 | -2.70% | -0.0280 | +0.0056 |
| `60–180s` | Fav (`0.60–0.80`) | 621 | 62.32% | 0.6720 | -0.0597 | -0.0488 | -8.74% | -0.0652 | -0.0524 |
| `60–180s` | **HvyFav (`0.80–0.92`)** | **62** | **85.48%** | **0.8365** | **+0.0116** | **+0.0184** | **+1.37%** | -0.0317 | **+0.0756** |
| `180–360s` | Underdog (`<0.45`) | 1,470 | 31.09% | 0.3045 | -0.0037 | +0.0064 | -1.19% | -0.0117 | +0.0070 |
| `180–360s` | Mid (`0.45–0.60`) | 1,076 | 51.86% | 0.5182 | -0.0121 | +0.0003 | -2.27% | -0.0093 | -0.0166 |
| `180–360s` | Fav (`0.60–0.80`) | 998 | 65.23% | 0.6850 | -0.0433 | -0.0327 | -6.23% | -0.0391 | -0.0486 |
| `180–360s` | HvyFav (`0.80–0.92`) | 253 | 84.58% | 0.8466 | -0.0072 | -0.0007 | -0.84% | +0.0027 | -0.0281 |
| `360–540s` | Underdog (`<0.45`) | 1,538 | 28.02% | 0.2633 | **+0.0079** | +0.0169 | +2.89% | -0.0037 | **+0.0235** |
| `360–540s` | Mid (`0.45–0.60`) | 728 | 50.82% | 0.5198 | -0.0239 | -0.0115 | -4.50% | -0.0269 | -0.0179 |
| `360–540s` | Fav (`0.60–0.80`) | 845 | 65.33% | 0.6900 | -0.0473 | -0.0368 | -6.76% | -0.0316 | -0.0680 |
| `360–540s` | HvyFav (`0.80–0.92`) | 406 | 82.27% | 0.8515 | -0.0351 | -0.0288 | -4.09% | -0.0252 | -0.0470 |
| `540–720s` | **Underdog (`<0.45`)** | **1,331** | **25.85%** | **0.2229** | **+0.0276** | **+0.0355** | **+11.94%** | **+0.0393** | **+0.0111** |
| `540–720s` | Mid (`0.45–0.60`) | 472 | 49.79% | 0.5174 | -0.0319 | -0.0195 | -6.02% | -0.0300 | -0.0359 |
| `540–720s` | Fav (`0.60–0.80`) | 576 | 63.72% | 0.6938 | -0.0671 | -0.0566 | -9.53% | -0.1017 | -0.0135 |
| `540–720s` | HvyFav (`0.80–0.92`) | 430 | 81.16% | 0.8607 | -0.0550 | -0.0491 | -6.35% | -0.0673 | -0.0403 |
| `720–840s` | Underdog (`<0.45`) | 551 | 20.33% | 0.2048 | -0.0090 | -0.0016 | -4.26% | -0.0147 | -0.0006 |
| `720–840s` | Mid (`0.45–0.60`) | 172 | 51.16% | 0.5154 | -0.0162 | -0.0037 | -3.06% | -0.0175 | -0.0128 |
| `720–840s` | Fav (`0.60–0.80`) | 211 | 67.77% | 0.7013 | -0.0339 | -0.0236 | -4.76% | -0.0098 | -0.0645 |
| `720–840s` | HvyFav (`0.80–0.92`) | 192 | 83.85% | 0.8553 | -0.0229 | -0.0168 | -2.66% | -0.0243 | -0.0205 |
| `840–900s` | **HvyFav (`0.80–0.92`)** | **29** | **96.55%** | **0.8538** | **+0.1056** | **+0.1117** | **+12.27%** | **+0.1432** | **+0.0219** |

**Key Structural Finding**: On the raw unconditional `t_rel × Ask` grid:
- The **only high-volume unconditional positive-EV pocket** is `540–720s Underdog (<0.45)` (`n=1,331, +2.76c/sh, Train +3.93c, OOS +1.11c`), plus `0–360s` early favorites `0.90–0.96` (`n=70, 95.71% WR, +3.39c/sh, Train +3.02c, OOS +4.01c`) and final-60s `840–900s` `0.80–0.90` (`n=25, 100% WR, +14.83c/sh`).
- **Critically, NO mid-window `55–80%` WR unconditional pocket exists without conditioning on spot/1h signals** (in `180–720s`, `Fav 0.60–0.80` loses `-4.33c` to `-6.71c/sh`). Achieving `55–80%` WR + high EV + high frequency **requires conditioning on `1h_ret` / `pf15_disloc`** (Section 4).

### 3.3 `Up` vs `Down` Side Skew (BTC 15m & BTC 1h)

| Market | Price Band | `Up` N | `Up` Win% | `Up` Avg Ask | `Up` EV | `Up` OOS EV | `Down` N | `Down` Win% | `Down` Avg Ask | `Down` EV | `Down` OOS EV | `Up - Down` EV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC 15m** | `ALL (0.05–0.96)` | 7,869 | 48.02% | 0.4989 | -0.0287 | -0.0274 | 7,857 | 51.29% | 0.5060 | -0.0030 | -0.0044 | **-0.0257** |
| **BTC 15m** | `Udog (<0.45)` | 3,079 | 27.12% | 0.2722 | -0.0102 | -0.0164 | 3,031 | **31.24%** | 0.2780 | **+0.0250** | **+0.0257** | **-0.0352** |
| **BTC 15m** | `Mid (0.45–0.60)` | 2,155 | 51.04% | 0.5171 | -0.0191 | +0.0071 | 2,122 | 51.13% | 0.5174 | -0.0185 | -0.0318 | -0.0006 |
| **BTC 15m** | `Fav (0.60–0.80)` | 1,724 | 62.65% | 0.6843 | -0.0685 | -0.0609 | 1,752 | 66.15% | 0.6843 | -0.0334 | -0.0348 | **-0.0351** |
| **BTC 15m** | `Hvy (0.80–0.92)` | 693 | 80.66% | 0.8515 | -0.0511 | -0.0717 | 682 | 85.48% | 0.8551 | -0.0064 | **+0.0175** | **-0.0447** |
| **BTC 1h** | `ALL (0.05–0.96)` | 2,052 | 49.17% | 0.5160 | -0.0263 | +0.0551 | 2,062 | 49.90% | 0.4877 | +0.0093 | -0.0738 | **-0.0356** |
| **BTC 1h** | `Udog (<0.45)` | 745 | 29.26% | 0.2799 | +0.0109 | +0.1158 | 850 | 31.65% | 0.2716 | +0.0431 | -0.0156 | -0.0322 |

**Takeaway**: Even though BTC rallied ~+5% across Dec 6–10 (`Up` won `49.40%` of 15m windows, `50.75%` OOS), **`Up` contracts were systematically overpriced relative to `Down` by `2.6c–4.5c/sh`** on BTC 15m (and `3.6c/sh` overall on BTC 1h) — classic retail bullishness bias paying up for `Up` exposure!

### 3.4 L1 Depth & Spread Distribution (`up_ask_sz`, `dn_ask_sz`, `ask - bid`)

| Market | Price Band | Ticks (`sz>0`) | Spread `p50 / p75 / p90` | L1 Shares `p25 / p50 / p75` | L1 Depth USD `p25 / p50 / p75` |
| :--- | :--- | ---: | :---: | :---: | :---: |
| **BTC 15m** | `0.10–0.25` | 868 | `0.01 / 0.01 / 0.01` | `122.3 / 540.3 / 1,071.5` | `$20.7 / $84.9 / $171.7` |
| **BTC 15m** | `0.25–0.45` | 1,967 | `0.01 / 0.01 / 0.01` | `75.0 / 345.3 / 934.1` | `$25.4 / $121.0 / $327.4` |
| **BTC 15m** | `0.45–0.60` | 2,134 | `0.01 / 0.01 / 0.01` | `70.0 / 296.5 / 752.8` | `$36.0 / $154.8 / $388.2` |
| **BTC 15m** | `0.60–0.80` | 1,810 | `0.01 / 0.01 / 0.01` | `121.2 / 505.0 / 1,255.1` | `$82.1 / $343.5 / $853.9` |
| **BTC 15m** | `0.80–0.92` | 674 | `0.01 / 0.01 / 0.01` | `141.3 / 575.4 / 1,164.6` | `$124.0 / $496.4 / $1,007.2` |
| **BTC 15m** | `0.92–0.96` | 233 | `0.01 / 0.01 / 0.01` | `431.7 / 860.2 / 1,667.5` | `$405.8 / $808.4 / $1,548.1` |
| **BTC 1h** | `0.10–0.25` | 189 | `0.01 / 0.02 / 0.02` | `76.8 / 190.0 / 451.5` | `$12.5 / $32.2 / $73.3` |
| **BTC 1h** | `0.25–0.45` | 503 | `0.01 / 0.01 / 0.02` | `30.0 / 145.0 / 273.4` | `$9.6 / $51.5 / $99.3` |
| **BTC 1h** | `0.45–0.60` | 620 | `0.01 / 0.02 / 0.02` | `48.7 / 181.7 / 372.2` | `$25.4 / $91.6 / $192.0` |
| **BTC 1h** | `0.60–0.80` | 432 | `0.01 / 0.01 / 0.02` | `58.1 / 212.0 / 1,000.0` | `$41.5 / $141.9 / $630.0` |
| **BTC 1h** | `0.80–0.92` | 135 | `0.01 / 0.02 / 0.02` | `107.0 / 332.0 / 1,113.0` | `$91.3 / $278.4 / $991.1` |
| **BTC 1h** | `0.92–0.96` | 60 | `0.01 / 0.02 / 0.02` | `254.5 / 960.5 / 1,293.2` | `$240.5 / $898.1 / $1,209.0` |

**Capacity Implication**: BTC 15m has **`$121–$496` median L1 depth (`$25–$124` at p25)** across `0.25–0.92`, easily supporting `$10–$50` per clip with zero multi-level slippage, and **2.4×–3.8× more USD depth** than BTC 1h in `0.25–0.80`.

### 3.5 Post-Signal Ask Drift (`+0.5s, +1.5s, +3.0s`) — Where Latency Hurts vs. Latency Immunity

| Slice / Regime | Band | `t_rel` | `N` | Mean `+0.5s` (c) | Mean `+1.5s` (c) | Mean `+3.0s` (c) | `P(+1.5s >= +2c)` | `EV(t0)` | `EV(+3s)` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unconditional** | `Udog (<0.45)` | `0–180s` | 1,122 | -0.025 | -0.004 | -0.047 | 12.0% | +0.0094 | +0.0099 |
| **Unconditional** | `Udog (<0.45)` | `180–540s` | 2,999 | +0.019 | +0.002 | +0.001 | 12.6% | +0.0028 | +0.0028 |
| **Unconditional** | `Udog (<0.45)` | `540–900s` | 1,959 | 0.000 | -0.028 | -0.017 | 15.8% | +0.0138 | +0.0141 |
| **Unconditional** | `Mid (0.45–0.60)` | `0–180s` | 1,681 | -0.015 | -0.015 | -0.022 | 13.3% | -0.0167 | -0.0165 |
| **Unconditional** | `Mid (0.45–0.60)` | `180–540s` | 1,617 | -0.028 | +0.007 | +0.021 | 16.9% | -0.0170 | -0.0172 |
| **Unconditional** | `Fav (0.60–0.80)` | `0–180s` | 799 | +0.013 | +0.050 | +0.090 | 15.6% | -0.0581 | -0.0589 |
| **Unconditional** | `Fav (0.60–0.80)` | `540–900s` | 821 | +0.021 | +0.061 | +0.114 | **28.8%** | -0.0560 | -0.0570 |
| **Prior 10s Dip (`<=-2c`)** | `Fav (0.60–0.80)` | All | 954 | +0.082 | **+0.153** | **+0.216** | **23.4%** | -0.0770 | -0.0790 |
| **Prior 10s Dip (`<=-2c`)** | `Hvy (0.80–0.96)` | All | 305 | +0.050 | **+0.209** | **+0.198** | 17.4% | -0.0388 | -0.0406 |
| **Prior 10s Surge (`>=+2c`)** | `Udog (<0.45)` | All | 1,361 | -0.039 | **-0.111** | **-0.138** | 15.1% | **+0.0329** | **+0.0344** |
| **Prior 10s Flat (`|chg|<2c`)** | `Hvy (0.80–0.96)` | All | 778 | -0.075 | -0.057 | -0.126 | **7.5%** | +0.0007 | +0.0019 |

**Key Latency Takeaway**:
- Steady / non-impulse states (`Flat` or `Mid 0.45–0.60`) and `Udog` after a `+2c` snap-back surge are **latency-immune** (`EV(+3s) >= EV(t0)`, with `<15%` probability of a `>=2c` jump in `1.5s`).
- Conversely, **two zones suffer real latency/adverse-selection decay**: (1) rapid `CREV15M`-style snapback triggers (`order_events` proved `REJECTED` orders jumped `+8.76c` in `0.5s` vs `+1.34c` on fills), and (2) `Late (540–900s)` `Fav (0.60–0.80)` (`28.8%` chance of `>= +2c` jump in `1.5s`) and `Dip (<= -2c)` favorites (`+0.21c` rebound in `1.5s–3.0s`).

---

## 4. Cross-Horizon `1h <-> 15m` & `5m <-> 15m` Structural Analysis + ETH 15m Context

### 4.1 Parent 1h & Prior-Window Feature Correlations with 15m Residual (`y_up - up_ask_15m`)

| Slice | Feature | `N` obs (`win`) | `corr(y_up)` | `corr(y_up - up_ask)` | `t`-stat (cluster-cons) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **At Open (`t=15s`)** | `pf_15_disloc` (`p_fair_15 - mid_15`) | 304 (304) | +0.0326 | **+0.0926** | +1.62 |
| **At Open (`t=15s`)** | `ret_1h_bps` (1h spot ret from hour-open) | 302 (302) | +0.0765 | **+0.0771** | +1.34 |
| **At Open (`t=15s`)** | `clob_1h_mid` (parent 1h CLOB mid) | 307 (307) | +0.0725 | +0.0631 | +1.10 |
| **At Open (`t=15s`)** | `clob_5m_mid` (concurrent 5m CLOB mid) | 309 (309) | +0.0740 | **-0.0619** | -1.09 |
| **All Clocks (`15..885s`)** | `pf_15_disloc` (`p_fair_15 - mid_15`) | 8,692 (322) | -0.1300 | **+0.1432** | **+2.59** |
| **All Clocks (`15..885s`)** | `ret_1h_bps` (1h spot ret from hour-open) | 8,643 (320) | +0.2794 | **+0.0672** | +1.20 |
| **All Clocks (`15..885s`)** | `clob_1h_mid` | 8,445 (329) | +0.2659 | +0.0368 | +0.67 |
| **All Clocks (`15..885s`)** | `prior_60s_bps` | 8,709 (324) | +0.1607 | +0.0301 | +0.54 |

### 4.2 Parent 1h Quarter Breakdown (`Q1`–`Q4`)

| Quarter | `N` win | `Up` Win% | `Udog (<0.45)` EV (WR%) | `Mid (0.45–0.60)` EV | `Fav (0.60–0.85)` EV (WR%) | `r(ret_1h, res)` | `r(prior_15m, res)` |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| **Q1 (`00–15m`)** | 85 | 49.4% | +0.0136 (25.6%) | -0.0213 | -0.0678 (65.0%) | +0.016 | **-0.163** |
| **Q2 (`15–30m`)** | 82 | 42.7% | **+0.0276 (28.3%)** | -0.0230 | -0.0837 (63.2%) | **+0.098** | +0.093 |
| **Q3 (`30–45m`)** | 83 | 61.4% | +0.0198 (26.5%) | -0.0064 | -0.0734 (63.7%) | -0.055 | -0.128 |
| **Q4 (`45–60m`)** | 84 | 44.0% | **-0.0422 (19.2%)** | -0.0243 | **+0.0239 (73.8%)** | **+0.155** | +0.079 |

**Quarter Physics**:
- In **Q1–Q3**, 15m underdogs (`<0.45`) have positive EV (`+1.36c` to `+2.76c/sh`) while favorites (`0.60–0.85`) bleed (`-6.78c` to `-8.37c/sh`).
- In **Q4 (`45–60m`)**, the regime **flips**: underdogs collapse (`19.2% WR, -4.22c/sh`) while `0.60–0.85` favorites turn positive (`73.8% WR, +2.39c/sh`) and `ret_1h_bps` residual correlation peaks at `+0.155`!

### 4.3 Combined `1h Trend Alignment × 15m BS Fair-Value` Matrix (Side-Aligned, Post-Fee `theta=0.05`)

| 15m Ask Band | Filter Condition (Side-Aligned) | Win Cov (`N` win) | `N` ticks | Win% | Avg Ask | Post-Fee EV | Maker EV | ROI% | Train EV | OOS EV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.18–0.45` (Udog) | Baseline (all ticks) | 332 | 4,628 | 35.33% | 0.3280 | +0.0146 | +0.0253 | +4.31% | +0.0211 | +0.0059 |
| `0.18–0.45` (Udog) | `1h_ret > +15bps (With 1h)` | 116 | 793 | **42.88%** | 0.3472 | **+0.0705** | +0.0816 | +19.68% | +0.0558 | **+0.1021** |
| `0.18–0.45` (Udog) | `1h_ret < -15bps (Counter 1h)` | 254 | 1,876 | 29.37% | 0.3059 | **-0.0225** | -0.0122 | -7.11% | -0.0271 | -0.0167 |
| `0.18–0.45` (Udog) | `pf15_disloc >= +0.03` | 288 | 2,063 | 40.38% | 0.3184 | **+0.0748** | +0.0854 | +22.74% | +0.0792 | **+0.0694** |
| `0.18–0.45` (Udog) | **`With 1h (>+15bp) & pf15 >= +0.02`** | **104** | **497** | **50.10%** | **0.3393** | **+0.1507** | **+0.1617** | **+43.03%** | **+0.1664** | **+0.1191** |
| `0.18–0.45` (Udog) | `Not-Counter-1h (>=-15bp) & pf15 >= +0.04` | 233 | 1,130 | **44.42%** | 0.3269 | **+0.1066** | +0.1173 | +31.57% | +0.1228 | **+0.0829** |
| `0.45–0.60` (Mid) | Baseline (all ticks) | 319 | 4,277 | 51.09% | 0.5172 | -0.0188 | -0.0064 | -3.54% | -0.0226 | -0.0122 |
| `0.45–0.60` (Mid) | **`1h_ret > +15bps (With 1h)`** | **190** | **1,154** | **61.79%** | **0.5182** | **+0.0872** | **+0.0996** | **+16.44%** | **+0.1106** | **+0.0419** |
| `0.45–0.60` (Mid) | `1h_ret < -15bps (Counter 1h)` | 177 | 1,118 | 39.62% | 0.5143 | **-0.1304** | -0.1180 | -24.77% | -0.1549 | -0.0776 |
| `0.45–0.60` (Mid) | `pf15_disloc >= +0.03` | 247 | 861 | **64.81%** | 0.5077 | **+0.1280** | +0.1404 | +24.60% | +0.1806 | +0.0259 |
| `0.45–0.60` (Mid) | **`With 1h (>+15bp) & pf15 >= -0.02`** | **183** | **924** | **66.34%** | **0.5157** | **+0.1353** | **+0.1477** | **+25.62%** | **+0.1752** | **+0.0482** |
| `0.45–0.60` (Mid) | `With 1h (>+15bp) & pf15 >= +0.02` | 150 | 490 | **70.20%** | 0.5102 | **+0.1794** | +0.1918 | +34.32% | +0.2374 | +0.0187 |
| `0.60–0.80` (Fav) | Baseline (all ticks) | 330 | 3,476 | 64.41% | 0.6843 | -0.0508 | -0.0402 | -7.31% | -0.0529 | -0.0480 |
| `0.60–0.80` (Fav) | `1h_ret > +15bps (With 1h)` | 236 | 1,406 | 70.34% | 0.6981 | -0.0051 | +0.0053 | -0.72% | +0.0051 | -0.0180 |
| `0.60–0.80` (Fav) | `1h_ret < -15bps (Counter 1h)` | 99 | 606 | 58.42% | 0.6728 | -0.0995 | -0.0886 | -14.55% | -0.0821 | -0.1389 |
| `0.60–0.80` (Fav) | **`pf15_disloc >= +0.03`** | **156** | **416** | **75.72%** | **0.6848** | **+0.0618** | **+0.0724** | **+8.88%** | **+0.0501** | **+0.0854** |
| `0.60–0.80` (Fav) | `With 1h (>+15bp) & pf15 >= -0.02` | 187 | 808 | **72.40%** | 0.6937 | **+0.0199** | +0.0303 | +2.82% | +0.0091 | **+0.0368** |
| `0.80–0.92` (HvyFav) | `pf15_disloc >= +0.03` | 69 | 141 | **86.52%** | 0.8467 | **+0.0121** | +0.0186 | +1.42% | +0.0116 | +0.0133 |

**Direct Validation on Actual 15m Convex/Apex Fills (`n=133` fills)**:
- `Neutral (|1h| <= 15bp)` (`68` fills): `21W/47L` = **`30.9%` WR**, **`-$11.98` (`-7.0%` ROI)**
- `With 1h (> +15bp)` (`22` fills): `10W/12L` = **`45.5%` WR**, **`+$3.73` (`+5.8%` ROI)** (and on `POLY-LIVE-CREV15M` LIVE: `5W/3L = 62.5% WR, +$12.08, +60.9% ROI`)
- `Counter 1h (< -15bp)` (`43` fills): `16W/27L` = **`37.2%` WR**, `+$9.79` (`+9.7%` ROI, carried purely by Dec 9 `ASK495` & `CREV15M PAPER`; `CREV15M LIVE` lost `-$0.78`, `APEX` lost `-$5.36`).

### 4.4 `5m <-> 15m` Sub-Window Dynamics & ETH 15m Feasibility

- **5m <-> 15m Sub-Window Checkpoints (`t=315s` & `t=615s`)**:
  - Simply following or fading a cumulative 5m spot move (`> +15bp` or `< -15bp`) without fair-value dislocation does **not** generate consistent positive EV (`-0.01c` to `-2.88c` at `t=315s`; `+3.36c` Train-only / `-4.42c` OOS at `t=615s`).
  - However, **cross-book dislocation at `t=615s` (`5m_CLOB_mid - 15m_Ask >= +0.10`, `n=168`)** yields **`35.71%` WR at `0.2661` avg ask (`+8.21c/sh` EV, `+29.87%` ROI, Train `+11.52c`, OOS `+4.01c`)**, and `15m BS value (pf15_disloc >= +0.05)` at `t=315s` / `t=615s` yields **`+9.06c` (`+20.0%` ROI)** and **`+18.62c` (`+54.2%` ROI)** respectively (positive in both Train and OOS).
- **ETH 15m Context (`78` windows, `68` non-dead & resolved)**:
  - **Resolution quality is weak**: `47` `terminal_clob`, `20` `book_bid`, `1` `book_mid` (`0` `onchain`, `0` `official_csv`).
  - **Liquidity is 5× thinner than BTC 15m**: median L1 size is only **`55.5–92.5` shares** (`$20–$40` USD in `0.30–0.60`), vs `296–540` shares on BTC 15m.
  - **Calibration**: Only deep underdogs `0.10–0.30` (`25.49%` WR at `0.203`, `+4.38c/sh` EV, Train `+1.22c`, OOS `+9.10c`) were positive; `0.30–0.96` were negative overall (`-1.06c` to `-8.07c/sh`). Verdict: **ETH 15m is secondary/low-capacity; focus primary R&D on BTC 15m.**

---

## 5. Concrete Structural Hypotheses for Designing a New BTC 15m Strategy

To simultaneously solve **PnL (`$/day`)**, **Win Rate (`55%–75%`)**, and **Trade Frequency (`>= 45–65%` of windows)** while surviving real live latency (`~250–500ms`) and FAK execution:

1. **Hypothesis H1 — Two-Regime Unified BTC 15m Architecture (`1h-Aligned Trend Core` + `BS-Dislocation Value`)**:
   - **Core Engine (`Mid 0.45–0.60` & `Fav 0.60–0.80` when `With 1h > +15 bps` & `pf15_disloc >= -0.02`)**: Targets the exact **62%–76% Win Rate** zone (`+13.5c/sh` EV in `0.45–0.60`, `+2.0c–6.2c/sh` EV in `0.60–0.80` with `pf15_disloc >= +0.03`), covers **`55%–60%` of windows**, enjoys **`$155–$344` median L1 depth**, and is **latency-immune** (`+0.5s/+1.5s` drift is near zero, avoiding the `48%–79%` FAK rejection wall).
   - **Value Booster (`Udog 0.22–0.45` when `Not-Counter-1h >= -15 bps` & `pf15_disloc >= +0.04`)**: Captures `44%–50%` WR at `0.33` avg ask (`+10.7c–15.1c/sh` EV, `+32%–43%` ROI) while **explicitly blocking** the toxic `Neutral 1h` chop (`30.9%` WR live/paper) and `Counter 1h` knife-catching (`29.4%` WR, `-2.25c/sh`) that killed `CREV15M` and `APEX15M`.
2. **Hypothesis H2 — Quarter-Aware (`Q4` Favoritism vs `Q1–Q3` Mean-Reversion) & Side-Skew Awareness**:
   - In `Q4 (min 45–60)`, shift weight away from `<0.45` underdogs (`19.2%` WR, `-4.22c/sh`) toward `1h`-aligned `0.45–0.80` continuation (`73.8%` WR in `0.60–0.85`).
   - Account for systematic **`Up` overpricing (`~2.6c–3.5c/sh`)** by requiring slightly stricter `min_ev` on `Up` entries (`+1c–2c` higher threshold than `Down`) or favoring `Down` when `1h_ret < -15 bps`.
3. **Hypothesis H3 — Passive/Hybrid Execution Outside Fast Snapbacks**:
   - Avoid `CREV15M`'s `10s` snapback trigger (where `REJECTED` orders jump `+8.76c` in `0.5s`) and avoid `PURE-BTC15M`'s `0.90–0.96` endgame trap (`79.2%` FAK rejection, `-1.06c/sh` EV). In `0.45–0.75` steady `1h`-aligned / BS-dislocation states, `1c` spread + sub-`100ms` 15m CLOB cancel/ack speed allows either **tight-capped FAK (`+1c–2c` slip cap, `EV`-preserving)** or **0%-fee Maker quoting** without adverse-selection decay.
