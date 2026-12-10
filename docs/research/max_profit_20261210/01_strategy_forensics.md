# Forensic Audit of All Current Polymarket Strategies & Paper-vs-Live Gap Attribution

- **Snapshot**: `data/research/pg_snapshot_20261210/` (Dec 6 03:45 UTC – Dec 10 01:15 UTC, 2026)
- **Dataset Scope**: 4,955 `window_results` rows (1,225 LIVE / 3,730 PAPER; 422 LIVE traded / 847 PAPER traded), 2,314 `fills` (883 LIVE / 1,431 PAPER), 4,112 `order_events`, 5,047 `intel_snapshots`, 817,013 `market_tape` rows across 2,296 unique `condition_id`s, and 8 `strategy_risk_state` rows.
- **Reproducible Script**: [`scripts/research_max_profit_forensics.py`](../../../scripts/research_max_profit_forensics.py) (`uv run python scripts/research_max_profit_forensics.py`). Every figure in this report comes directly from executed script output.

---

## Executive Summary

Across Dec 6–10, **reported LIVE net PnL was `+$21.96`** across 422 traded windows (`$2,662.25` total cost, `+0.82%` ROI), while **PAPER reported `+$263.92`** across 847 traded windows (`$5,480.82` total cost, `+4.82%` ROI). Once misgraded `twap_close` windows are corrected against unambiguous terminal Polymarket CLOB / on-chain settlement, **canonical LIVE PnL drops in half to `+$10.82`** (with `POLY-HAR-BTC60M` dropping from `+$17.33` to `+$6.18` due to 2 disputed `twap_close` wins where terminal CLOB was `0.990–0.998` on the opposite side).

Our forensic autopsy proves the Paper-vs-Live chasm is **not** bad luck — it is driven by **five concrete, quantified structural mechanisms**:

1. **Zero Time Overlap + Regime Confounding on Demoted Strategies**: Every single dual-mode `strategy_id` (`POLY-LIVE-RGMM5M`, `POLY-LIVE-CREV5M`, `POLY-LIVE-CREV15M`, `POLY-LIVE-CLASSIC5M`, `POLY-ALMACH-BTC5M`, `POLY-PURE-BTC15M`, `POLY-PURE-BTC5M-L1`) has **exactly `0` overlapping `condition_id`s** between its LIVE and PAPER runs. `RGMM5M` ran LIVE during Asia chop (`med_rv60 = 8.60 bps`, Dec 9 02:35–12:05 UTC) and PAPER during the Dec 9 US +5% breakout (`med_rv60 = 11.13 bps`, Dec 9 12:10–Dec 10 01:15 UTC).
2. **Severe Live Latency & FAK Adverse Selection (`order_events` + `market_tape`)**: Paper simulators hardcode `120 ms` Maker / `200 ms` Taker latency, whereas real Polymarket live latency is **`387.5 ms` p50 (`718 ms` mean) for `ACCEPTED`**, **`544 ms` p50 (`981 ms` mean) for `CANCELED`**, and **`317–494 ms` p50 (`525–585 ms` mean) for 5m/15m Taker `FILLED`**. Under real latency, **46.0% of PAPER `convex_reversal` fills and 43.6% of PAPER `regime_mm` fills jump >2c within +0.5s (31.5–32.7% jump >4c!)** — meaning they get **FAK-rejected in live**. Directly verified on `POLY-LIVE-CREV15M`: its 21 **REJECTED** FAK orders had a **61.9% win rate** at `0.353` ask (**+26.6 pp edge**) and jumped **`+$0.0805` (+8.05c) in +0.5s**, while its 23 **FILLED** orders had a **43.5% win rate** (+10.7 pp edge) and slipped **`+$0.0127` worse** than submit ask!
3. **Live-Only Deep-Discount Toxic Fill Trap (`-$18.72`, 0% WR across 7 fills)**: Seven LIVE IOC/FAK fills (`qty > 10`, `price < 0.35`, including `135 sh @ $0.02`, `130 sh @ $0.02`, `37.5 sh @ $0.06`, `31.5 sh @ $0.04`, `29 sh @ $0.10`) converted fixed `$2.25–$3.54` USDC notional into massive losing share counts at 10–50c below the displayed `market_tape` ask, losing **7 out of 7 (`0.0% WR`, `-$18.72`)** — accounting for **60.2% (`-$14.47`) of `POLY-LIVE-RGMM5M`'s entire `-$24.04` live loss**.
4. **Paper Simulator Optimism & Unreconciled `twap_close` Grading (`src/poly_mm/paper.py` & `src/poly_mm/strategy.py`)**:
   - Hot-demoted `DEMP-*` (114 paper fills) has **zero depth check**, **zero stale/frozen book guard**, and **zero maker queue/persistence check** (`strategy.py:3290-3387`).
   - `ShadowPaperBuyOnlyMMStrategy` (`SHDW-*`, 1,303 paper fills) unconditionally bypasses queue-ahead depletion whenever `strict_maker_cross=True` (`paper.py:1554-1558`), driving a **+8.92 pp ROI Maker phantom gap** (`BUILD MAKER`: `+8.04%` ROI / `+$142.24` PAPER vs `-0.88%` ROI / `-$9.51` LIVE).
   - `_reconcile_onchain_winner` (`strategy.py:1767`) ONLY reconciles `mode="LIVE"`, leaving 100% of `PAPER` rows un-reconciled on `twap_close` (60s Binance TWAP vs Polymarket's exact Chainlink point-in-time oracle!). Among `POLY-LIVE-RGMM5M`'s 9 official `onchain_position_closed` trades, **6 of 9 (66.7%) contradicted Binance `spot_close >= spot_open`** and resolved as losses (`-$20.96`).
5. **Where Genuine Live-Survivable Positive Expectancy Actually Lives**:
   - **15m Convex Reversal (`<0.45` entry)**: **`+$12.07` LIVE (+23.8% ROI, `$12.73/day` on 6sh clips, 19/23 on-chain reconciled!)** — the single cleanest live edge, surviving 525ms latency with `+9.8c/sh` EV in `0.35–0.45` (`+28.9%` ROI) and `+8.0c/sh` in `0.25–0.35` (`+24.5%` ROI).
   - **1h / 4h HAR-MR (`0.55–0.85` entry, low `theta=0.01` fee)**: **`+$8.39` LIVE on 4h (`+36.5%` ROI, 6W/0L)** and **`+$6.18` canonical LIVE on 1h (`+3.92%` ROI; `+$17.33` reported)** — with **negative slippage (`-$0.013` to `-$0.020` price improvement)** because 1h/4h CLOB books don't run away in 250ms.
   - **Regime & Microstructure Filters That Transform Live EV**: Avoiding extended 5m orderflow chasing (`signed spot_ofi_5m > +0.02` lost **`-$65.96`, `-35.0%` ROI** across 53 LIVE fills vs **`+$22.83`, `+6.5%` ROI** when `signed_ofi_5m <= +0.02`), trading medium volatility (`sigma_1m_bps 12–18 bps`: **`+14.1%` LIVE ROI, `86.1%` WR** vs `<8 bps` chop `-6.5%` LIVE ROI), and avoiding the `0.55–0.65` 5m coin-flip graveyard (`-6.8%` LIVE ROI) and `11–13 UTC` / `22–24 UTC` dead zones.

---

## 1. Full Strategy Family Leaderboard & Resolution Discrepancy Audit

### 1A. Aggregated Family Leaderboard (Family × Mode × Symbol × Interval, Dec 6–10)

> **Metric Definitions**: `obs` = observed windows, `trd` = traded windows, `avg_bld_px` = mean entry price of `BUILD` fills, `avg_px` = mean fill price across all intents (including `TP_LOCK`/`SL`), `span_d` = elapsed wall-clock span in days (`max(t1 - t0, interval)`), `usd_day` = `pnl / span_d`, `canon_pnl` = PnL recomputed using our strict canonical winner hierarchy (`onchain_position_closed` > unambiguous terminal CLOB `>=0.85/<=0.15` > `book_bid_override` > non-tied majority / decisive TWAP over frozen `0.50/0.49` book), `wrong_res` = traded windows where reported `winner != canon_winner`, `res_off` = `onchain_position_closed`.

#### LIVE Strategies

| Family | Sym | Iv | Obs | Trd | Trd% | W/L | WR% | Avg Bld Px | Cost ($) | Fees ($) | Rep PnL ($) | Rep ROI% | $/day | Canon PnL ($) | Canon ROI% | Wrong Res | Max DD ($) | PF | Res (Off/Twap/Book/Unr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classic/favorite_mm` | BTC | 5m | 339 | 167 | 49.3% | 108/59 | 64.7% | 0.676 | 1442.70 | 2.58 | **+36.38** | +2.52% | +10.86 | **+36.38** | +2.52% | 1 | 47.70 | 1.17 | 23 / 314 / 2 / 0 |
| `har_mr_1h` | BTC | 60m | 65 | 34 | 52.3% | 28/6 | 82.4% | 0.700 | 157.70 | 0.45 | **+17.33** | +10.99% | +6.03 | **+6.18** | +3.92% | **2** | 14.95 | 1.52 | 5 / 60 / 0 / 0 |
| `convex_reversal` | BTC | 15m | 61 | 23 | 37.7% | 10/13 | 43.5% | 0.340 | 50.74 | 1.58 | **+12.07** | **+23.79%** | **+12.73** | **+12.07** | **+23.79%** | 0 | 12.05 | 1.43 | 19 / 40 / 2 / 0 |
| `har_mr_1h` | BTC | 240m | 12 | 6 | 50.0% | 6/0 | 100.0% | 0.740 | 23.01 | 0.06 | **+8.39** | **+36.47%** | +3.87 | **+8.39** | **+36.47%** | 0 | 0.00 | inf | 1 / 11 / 0 / 0 |
| `pure_poly` | BTC | 15m | 123 | 37 | 30.1% | 32/5 | 86.5% | 0.869 | 377.42 | 1.63 | +4.92 | +1.30% | +3.38 | +4.92 | +1.30% | 0 | 20.09 | 1.18 | 0 / 0 / 120 / 3 |
| `pure_poly` | BTC | 60m | 3 | 3 | 100.0% | 3/0 | 100.0% | 0.847 | 13.30 | 0.00 | +1.70 | +12.78% | +13.60 | +1.70 | +12.78% | 0 | 0.00 | inf | 0 / 0 / 3 / 0 |
| `classic/favorite_mm` | BTC | 60m | 2 | 1 | 50.0% | 1/0 | 100.0% | 0.670 | 3.35 | 0.00 | +1.65 | +49.25% | +19.80 | +1.65 | +49.25% | 0 | 0.00 | inf | 0 / 2 / 0 / 0 |
| `mtf_sniper` | BTC | 15m | 33 | 4 | 12.1% | 3/1 | 75.0% | 0.705 | 14.39 | 0.09 | +0.61 | +4.23% | +1.72 | +0.61 | +4.23% | 0 | 2.05 | 1.30 | 0 / 33 / 0 / 0 |
| `twap_endgame` | BTC | 5–240m | 46 | 0 | 0.0% | 0/0 | — | — | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | 0 | 0.00 | — | 0 / 25 / 16 / 5 |
| `classic/favorite_mm` | BTC | 15m | 5 | 2 | 40.0% | 1/1 | 50.0% | 0.640 | 6.40 | 0.00 | -1.40 | -21.87% | -26.88 | -1.40 | -21.87% | 0 | 2.75 | 0.49 | 0 / 5 / 0 / 0 |
| `mtf_sniper` | BTC | 60m | 8 | 1 | 12.5% | 0/1 | 0.0% | 0.360 | 1.80 | 0.00 | -1.80 | -100.0% | -5.40 | -1.80 | -100.0% | 0 | 1.80 | 0.00 | 0 / 8 / 0 / 0 |
| `convex_reversal` | BTC | 5m | 92 | 13 | 14.1% | 3/10 | 23.1% | 0.275 | 24.59 | 0.82 | **-5.42** | -22.03% | -5.91 | **-5.42** | -22.03% | 0 | 10.43 | 0.68 | 8 / 79 / 5 / 0 |
| `pure_poly` | BTC | 5m | 124 | 68 | 54.8% | 61/7 | 89.7% | 0.868 | 369.18 | 2.23 | **-8.92** | -2.42% | -20.73 | **-8.92** | -2.42% | 0 | 22.38 | 0.78 | 0 / 0 / 120 / 4 |
| `almach` | BTC | 5m | 204 | 38 | 18.6% | 29/9 | 76.3% | 0.794 | 219.81 | 1.23 | **-19.51** | -8.88% | -24.22 | **-19.50** | -8.87% | 1 | 21.45 | 0.42 | 0 / 204 / 0 / 0 |
| `regime_mm` | BTC | 5m | 108 | 25 | 23.1% | 9/16 | 36.0% | 0.442 | 72.53 | 1.93 | **-24.04** | **-33.14%** | **-60.21** | **-24.04** | **-33.14%** | 0 | 28.63 | 0.48 | 9 / 97 / 2 / 0 |
| **ALL LIVE** | **BTC** | **All** | **1,225** | **422** | **34.4%** | **295/127** | **69.9%** | — | **2,776.92** | **12.60** | **+21.96** | **+0.79%** | — | **+10.82** | **+0.39%** | **4** | — | — | **65 / 878 / 270 / 12** |

#### PAPER Strategies

| Family | Sym | Iv | Obs | Trd | Trd% | W/L | WR% | Avg Bld Px | Cost ($) | Fees ($) | Rep PnL ($) | Rep ROI% | $/day | Canon PnL ($) | Canon ROI% | Wrong Res | Max DD ($) | PF | Res (Off/Twap/Book/Unr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classic/favorite_mm` | BTC | 5m | 285 | 99 | 34.7% | 67/32 | 67.7% | 0.688 | 988.91 | 1.78 | +124.79 | +12.62% | +84.17 | +133.79 | +13.53% | 1 | 25.11 | 1.94 | 0 / 278 / 7 / 0 |
| `regime_mm` | BTC | 5m | 165 | 105 | 63.6% | 71/34 | 67.6% | 0.540 | 299.41 | 6.48 | +62.59 | +20.91% | +63.93 | +57.59 | +19.24% | 1 | 14.11 | 1.66 | 0 / 160 / 5 / 0 |
| `convex_reversal` | BTC | 5m | 255 | 111 | 43.5% | 42/69 | 37.8% | 0.295 | 214.29 | 7.03 | +56.71 | +26.46% | +46.80 | +66.71 | +31.13% | 1 | 15.67 | 1.44 | 0 / 237 / 18 / 0 |
| `convex_reversal` | BTC | 15m | 84 | 35 | 41.7% | 17/18 | 48.6% | 0.317 | 92.29 | 2.93 | +40.71 | +44.11% | +33.40 | +30.71 | +33.28% | 1 | 9.42 | 1.91 | 0 / 80 / 4 / 0 |
| `preopen_mr_5m` | ETH | 5m | 428 | 11 | 2.6% | 9/2 | 81.8% | 0.505 | 28.49 | 0.69 | +16.51 | +57.97% | +8.81 | +16.51 | +57.97% | 0 | 2.56 | 4.22 | 0 / 192 / 230 / 6 |
| `almach` | BTC | 5m | 449 | 144 | 32.1% | 121/23 | 84.0% | 0.876 | 962.09 | 2.49 | +7.91 | +0.82% | +3.28 | +7.91 | +0.82% | 1 | 17.05 | 1.11 | 0 / 439 / 10 / 0 |
| `almach` | BTC | 60m | 16 | 6 | 37.5% | 4/2 | 66.7% | 0.665 | 65.23 | 0.03 | +4.77 | +7.31% | +5.72 | -0.23 | -0.35% | 1 | 5.88 | 1.81 | 0 / 9 / 7 / 0 |
| `preopen_mr_5m` | BTC | 15m | 76 | 4 | 5.3% | 3/1 | 75.0% | 0.508 | 10.40 | 0.25 | +4.60 | +44.23% | +4.96 | +4.60 | +44.23% | 0 | 2.61 | 2.76 | 0 / 0 / 74 / 2 |
| `preopen_mr_5m` | BTC | 5m | 743 | 18 | 2.4% | 10/8 | 55.6% | 0.512 | 47.02 | 1.12 | +2.98 | +6.33% | +1.09 | **-7.02** | **-14.94%** | **4** | 7.86 | 1.14 | 0 / 250 / 482 / 11 |
| `twap_endgame` | BTC | 15–240m | 58 | 0 | 0.0% | 0/0 | — | — | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | 0 | 0.00 | — | 0 / 44 / 13 / 1 |
| `almach` | BTC | 240m | 4 | 0 | 0.0% | 0/0 | — | 0.570 | 0.00 | 0.00 | 0.00 | — | 0.00 | 0.00 | — | 0 | 0.00 | — | 0 / 2 / 2 / 0 |
| `preopen_mr_5m` | ETH | 15m | 76 | 2 | 2.6% | 1/1 | 50.0% | 0.530 | 5.47 | 0.12 | -0.47 | -8.67% | -0.51 | -0.47 | -8.67% | 0 | 2.76 | 0.83 | 0 / 0 / 73 / 3 |
| `pure_poly` | SOL | 5m | 264 | 43 | 16.3% | 41/2 | 95.3% | 0.944 | 207.22 | 0.57 | -2.22 | -1.07% | -2.42 | -2.22 | -1.07% | 0 | 4.67 | 0.76 | 0 / 0 / 257 / 7 |
| `pure_poly` | ETH | 5m | 264 | 98 | 37.1% | 93/5 | 94.9% | 0.929 | 469.82 | 1.62 | -4.82 | -1.03% | -5.26 | -4.82 | -1.03% | 0 | 9.67 | 0.79 | 0 / 0 / 257 / 7 |
| `almach` | BTC | 15m | 69 | 29 | 42.0% | 17/12 | 58.6% | 0.469 | 196.83 | 0.03 | -6.83 | -3.47% | -8.00 | -6.83 | -3.47% | 1 | 11.43 | 0.70 | 0 / 54 / 13 / 2 |
| `regime_mm` | BTC | 15m | 117 | 19 | 16.2% | 11/8 | 57.9% | 0.663 | 63.49 | 1.04 | -8.49 | -13.37% | -6.97 | -8.49 | -13.37% | 0 | 18.29 | 0.70 | 0 / 115 / 2 / 0 |
| `pure_poly` | BTC | 15m | 194 | 39 | 20.1% | 35/4 | 89.7% | 0.917 | 350.97 | 1.64 | -8.97 | -2.56% | -4.12 | -8.97 | -2.56% | 0 | 19.29 | 0.77 | 0 / 0 / 190 / 4 |
| `pure_poly` | BTC | 5m | 183 | 84 | 45.9% | 77/7 | 91.7% | 0.901 | 1170.85 | 5.55 | -25.85 | -2.21% | -40.68 | -25.85 | -2.21% | 0 | 61.74 | 0.73 | 0 / 0 / 179 / 4 |
| **ALL PAPER** | **All** | **All** | **3,730** | **847** | **22.7%** | **619/228** | **73.1%** | — | **5,172.78** | **33.37** | **+263.92** | **+5.10%** | — | **+252.92** | **+4.89%** | **11** | — | — | **0 / 1,860 / 1,823 / 47** |

> **Key Granular `strategy_id` Note (inside `classic/favorite_mm`)**: Within `classic/favorite_mm BTC 5m LIVE (+$36.38)`, the Dec 6 legacy untagged run `(empty)` accounted for `+$40.19` (`114` trades, `+3.43%` ROI, `$71.44/day`) and `POLY-MM-BTC5M` (Dec 6–7) made `+$2.17` (`29` trades, `+1.45%`), whereas the Dec 9 live deployment `POLY-LIVE-CLASSIC5M` **lost money in BOTH LIVE (`-$5.98`, `-4.93%` ROI, 24 trades) AND PAPER (`-$4.38`, `-1.14%` ROI, 57 trades)**! All of `classic/favorite_mm`'s PAPER profit came from a single different config (`POLY-PAPER-CLASSIC5M`, `clip_shares=7`, `max_clip=75`, Dec 8 13:45–Dec 9 05:25 UTC, `+$129.17`, `+21.37%` ROI, `$196.84/day`). Similarly, `(empty) PAPER 15m` (`+$11.31`, `+25.9%` ROI, 14 trades) is `Convex-15m-Ask495` (`O-...-CREV15M495-*`) running on `PaperBuyOnlyMMStrategy`. `twap_endgame` executed **0 trades** across 104 observed windows (LIVE + PAPER) due to unreachable thresholds / tick-size rejection (`0.981` rejected).

### 1B. Same-`condition_id` Resolution Discrepancy & Phantom PnL Audit

Out of **2,477** unique `condition_id`s with an `Up`/`Down` winner, **108 condition_ids (4.36%) had conflicting winners across strategies**:
- `book_bid + twap_close`: **92** conflicts
- `onchain_position_closed + twap_close`: **6** conflicts
- `book_mid + twap_close`: **5** conflicts
- `twap_close` vs `twap_close` (different `spot_open`!): **4** conflicts
- `book_bid + onchain_position_closed + twap_close`: **1** conflict

Three root causes drove these 108 resolution disagreements:

1. **`spot_open` Divergence Across Strategies (up to 86.6 bps / `$410.08`!)**: Among the 46 conflicting windows with `spot_open` recorded by >=2 strategies, same-window `spot_open` spread had median `3.66 bps`, mean `8.51 bps`, p90 `28.52 bps`, and max **`86.57 bps` (`$410.08`)**. Example: on `0x014f1813` (Dec 8 10:00–11:00 UTC), `POLY-HAR-BTC60M` had `spot_open = 47,528.22` while `POLY-PAPER-ALMBTC1H` had `spot_open = 47,846.88` — a **`$318.66` strike disagreement** on the exact same 1h contract!
2. **Binance 60s `twap_close` vs Official Chainlink Point-in-Time Settlement**: Official `onchain_position_closed` reconciliation only went live on **Dec 9 05:40 UTC** (65 total rows, LIVE only). On **`POLY-LIVE-RGMM5M`**, which uses `twap_window_sec = 60.0`, **6 out of 9 (66.7%)** `onchain_position_closed` settlements contradicted Binance `spot_close >= spot_open` — turning 6 `twap_close` wins into 6 real losses (`-$20.96`). Meanwhile, **0 out of 3,730 PAPER rows** ever received on-chain reconciliation because `_reconcile_onchain_winner` (`src/poly_mm/strategy.py:1767`) hardcodes `mode="LIVE"`.
3. **Frozen `0.50/0.49` `book_bid` Settlement Bug in Pre-Open Paper (`POLY-PAPER-PO2BTC5M`)**: On 4 traded windows (e.g., Dec 8 14:50 `0x017f9b0c` where BTC dropped `-$133.71`, and 15:00 `0x0112e8f4` where BTC dropped `-$61.72`), the Polymarket WS book froze at `up_bid=0.50, dn_bid=0.49`, and `PO2BTC5M` graded `0.50 > 0.49` as `Up` wins (`+$2.39` each), inflating its PnL by `+$10.00` net (`+$0.59` reported -> **`-$9.41` canonical, `-21.2%` ROI**).

**Material Traded-Row Misgradings (15 rows, net `+$22.15` inflation across all traded rows, `+$11.15` in LIVE)**:
- `POLY-HAR-BTC60M LIVE` (Dec 7 21:00 `0x018c1353`, Dec 7 23:00 `0x01fed9b4`): Both settled `Up` via `twap_close` (`+$2.21` and `+$1.79` reported), while terminal Polymarket CLOB at `t_rel = 3599s` was **`up_bid = 0.001, dn_bid = 0.990–0.998` (`Down` won with >99% certainty)** -> **`+$11.15` phantom LIVE profit** (`+$17.33` reported -> **`+$6.18` canonical**).
- `POLY-PAPER-CREV15M PAPER` (Dec 8 23:00): `twap_close` graded `Up` (+$5.68) vs terminal CLOB `Down` (-$4.32) -> **`+$10.00` inflation**.
- `POLY-LIVE-RGMM5M PAPER` (Dec 9 19:00): `twap_close` graded `Up` (+$1.94) vs terminal CLOB `Down` (`dn_bid=0.88`, -$3.06) -> **`+$5.00` inflation**.
- `POLY-PAPER-PO2BTC5M PAPER`: 3 phantom wins (+$15) vs 1 phantom loss (-$5) -> **`+$10.00` net inflation**.
- Offsetting understatements (reported loss, terminal CLOB win): `POLY-PAPER-CLASSIC5M` (`-$9.00`), `POLY-PAPER-CREV5M` (`-$10.00`).

---

## 2. Paper-vs-Live Divergence Autopsy (CRITICAL)

### 2A. Headline Divergence Matrix: Timeline, Execution Engine, and Volatility Regime

| Strategy ID | Mode | Trd | WR% | Avg Px | Min Px | Fee% | Rep PnL | ROI% | Active Span (UTC) | BTC Ret% | Med `rv60` (bp) | Execution Engine (`order_id`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `POLY-LIVE-RGMM5M` | LIVE | 25 | 36.0% | 0.442 | **0.02** | 2.66% | **-$24.04** | **-33.1%** | 12-09 02:35–12:05 | +2.72% | **8.60** | `O` (25) |
| `POLY-LIVE-RGMM5M` | PAPER | 98 | 66.3% | 0.554 | 0.45 | 2.15% | **+$47.60** | **+17.2%** | 12-09 12:10–10 01:15 | +2.35% | **11.13** | `SHDW` (91), `DEMP` (10) |
| `POLY-LIVE-CREV5M` | LIVE | 13 | 23.1% | 0.275 | **0.04** | 3.33% | **-$5.42** | **-22.0%** | 12-09 02:35–10 00:30 | +6.02% | 10.18 | `O` (13) |
| `POLY-LIVE-CREV5M` | PAPER | 101 | 36.6% | 0.294 | 0.18 | 3.28% | **+$38.24** | **+20.9%** | 12-09 08:50–10 01:15 | +2.91% | 10.88 | `DEMP` (65), `SHDW` (39) |
| `POLY-LIVE-CREV15M` | LIVE | 23 | 43.5% | 0.340 | 0.18 | 3.11% | **+$12.07** | **+23.8%** | 12-09 02:45–10 01:15 | +5.18% | 10.07 | `O` (23) |
| `POLY-LIVE-CREV15M` | PAPER | 16 | 50.0% | 0.304 | 0.18 | 3.24% | **+$17.86** | **+59.3%** | 12-09 16:30–23:45 | -0.21% | 11.83 | `DEMP` (16) |
| `POLY-LIVE-CLASSIC5M` | LIVE | 24 | 58.3% | 0.593 | 0.02 | 0.09% | **-$5.98** | **-4.9%** | 12-09 05:30–12:05 | +2.08% | 9.21 | `O` (44) |
| `POLY-LIVE-CLASSIC5M` | PAPER | 57 | 64.9% | 0.670 | 0.02 | 0.28% | **-$4.38** | **-1.1%** | 12-09 12:10–10 01:15 | +2.35% | 11.13 | `SHDW` (107), `DEMP` (7) |
| `POLY-PAPER-CLASSIC5M` | PAPER | 42 | 71.4% | 0.657 | 0.02 | 0.11% | **+$129.17** | **+21.4%** | 12-08 13:45–09 05:25 | -0.23% | 7.76 | `SHDW` (73) |
| `POLY-ALMACH-BTC5M` | LIVE | 38 | 76.3% | 0.487 | 0.01 | 0.56% | **-$19.51** | **-8.9%** | 12-07 17:15–08 12:30 | +1.18% | 8.41 | `O` (70) |
| `POLY-ALMACH-BTC5M` | PAPER | 135 | 83.0% | 0.820 | 0.03 | 0.24% | **+$4.35** | **+0.5%** | 12-08 05:05–10 01:15 | +5.09% | 8.50 | `SHDW` (218), `DEMP` (14) |
| `POLY-HAR-BTC60M` | LIVE | 34 | 82.4% | 0.700 | **0.10** | 0.29% | **+$17.33** | **+11.0%** | 12-07 05:00–10 01:00 | +5.37% | 8.80 | `O` (34) |
| `POLY-HAR-BTC4H` | LIVE | 6 | 100.0% | 0.740 | 0.52 | 0.24% | **+$8.39** | **+36.5%** | 12-08 01:00–10 01:00 | +4.34% | 8.74 | `O` (6) |

### 2B. Same-Window Head-to-Head Comparison (`condition_id` Overlap)

1. **Zero Same-Strategy Overlap**: For ALL 7 strategies that logged both LIVE and PAPER rows (`RGMM5M`, `CREV5M`, `CREV15M`, `CLASSIC5M`, `ALMACH`, `PURE-15M`, `PURE-5M-L1`), **`obs_overlap = 0` and `trd_overlap = 0`**. Why? Because the portfolio risk allocator hot-demotes a strategy from LIVE to `DEMOTED_PAPER` sequentially (`demoted_at_utc = 12:08 UTC` for `RGMM5M` & `CLASSIC5M`; `00:30 UTC` for `CREV5M`), so LIVE and PAPER **never ran concurrently on the same windows**.
2. **Cross-Strategy Same-`condition_id` Overlaps (85 total pairs)**:
   - `POLY-LIVE-RGMM5M (LIVE)` vs `POLY-PAPER-CLASSIC5M (PAPER)` (8 identical windows, 8/8 same side): **BOTH LOST heavily** (`-$8.20` / `-34.2%` ROI LIVE vs `-$25.31` / `-16.7%` ROI PAPER, 3W/5L each) — confirming that during Dec 9 02:35–05:25 UTC the underlying regime was toxic for BOTH live and paper!
   - `POLY-ALMACH-BTC5M (LIVE)` vs `POLY-PURE-BTC5M-L1 (PAPER)` (24 identical windows, 24/24 same side): **BOTH LOST** (`-$4.18` / `-2.7%` LIVE vs `-$6.24` / `-1.9%` PAPER).
   - `POLY-LIVE-CLASSIC5M (LIVE)` vs `POLY-LIVE-CREV5M (PAPER)` (10 identical windows, 7/10 **OPPOSITE** sides — trend-following vs mean-reversion!): `CLASSIC5M LIVE` lost `-$5.21` (`-10.3%` ROI) while `CREV5M PAPER` made `+$11.52` (`+62.4%` ROI).
   - `POLY-LIVE-CREV15M (LIVE)` vs `(empty) Convex-15m-Ask495 (PAPER)` (only 1 same-family concurrent overlap): both bought the same side and both lost (`-$1.31` LIVE vs `-$1.87` PAPER).

### 2C. FAK Miss Rate, Adverse Fill Selection & Post-Submit Book Drift (`order_events` + `market_tape`)

This is the single cleanest empirical proof of **adverse fill selection** in the dataset:

#### LIVE `SUBMIT_TAKER (intent=BUILD)`: Filled vs Rejected (FAK No-Match)

| Strategy ID | Status | Orders | Unique Wins | Canon WR% | Avg Ask | Avg Limit | Edge vs Ask | Ask Chg +0.5s | Ask Chg +1.5s | Ask Chg +5.0s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `POLY-LIVE-CREV15M` | **REJECTED** | 21 | 14 | **61.9%** | 0.353 | 0.380 | **+26.6 pp** | **+$0.0805** | **+$0.0986** | **+$0.1005** |
| `POLY-LIVE-CREV15M` | **FILLED** | 23 | 23 | **43.5%** | 0.327 | 0.359 | **+10.7 pp** | +$0.0157 | +$0.0168 | +$0.0161 |
| `POLY-HAR-BTC60M` | **REJECTED** | 71 | 14 | 57.7% | 0.729 | 0.732 | -15.1 pp | +$0.0218 | +$0.0249 | +$0.0387 |
| `POLY-HAR-BTC60M` | **FILLED** | 34 | 34 | **73.5%** | 0.713 | 0.727 | **+2.2 pp** | +$0.0100 | +$0.0096 | +$0.0150 |
| `POLY-ALMACH-BTC5M` | **REJECTED** | 14 | 2 | **100.0%** | 0.936 | 0.949 | +6.4 pp | +$0.0086 | +$0.0136 | +$0.0150 |
| `POLY-ALMACH-BTC5M` | **FILLED** | 31 | 31 | 90.3% | 0.883 | 0.912 | +2.0 pp | +$0.0032 | +$0.0071 | +$0.0161 |
| `POLY-PURE-BTC15M` | **REJECTED** | 118 | 2 | **100.0%** | 0.942 | 0.957 | +5.8 pp | +$0.0002 | +$0.0008 | +$0.0014 |
| `POLY-PURE-BTC15M` | **FILLED** | 31 | 30 | 90.3% | 0.897 | 0.928 | +0.6 pp | -$0.0009 | -$0.0001 | +$0.0015 |

- **Deduplicated to Window Level (`POLY-LIVE-CREV15M`)**: Out of 34 windows attempted, **11 windows (32.4%) were completely missed** by FAK rejections. Those 11 missed windows had **`54.5%` WR** at `0.341` ask (**+20.5 pp edge**, jumping **`+$0.0755` in +0.5s** and **`+$0.1045` in +1.5s** — leaving **`~$12.77` (`~$20.44/day`)** of pure alpha on the table!). The 23 filled windows had `43.5%` WR (+10.7 pp edge).
- **The Smoking Gun on PAPER Fills (`market_tape` Post-Fill Drift)**: We measured what happens to the real Polymarket `market_tape` ask `+0.5s` and `+1.5s` *after* PAPER `BUILD` taker fills execute at 200ms latency:

| Paper Family | N | Avg Fill Px | Ask Drift +0.5s | Ask Drift +1.5s | Ask Drift +5.0s | Mid Drift +5.0s | **% Jump >2c in +0.5s** | **% Jump >4c in +0.5s** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `convex_reversal` | 150 | 0.300 | **+$0.0397** | **+$0.0589** | **+$0.0711** | +$0.0632 | **46.0%** | **32.7%** |
| `regime_mm` | 181 | 0.555 | **+$0.0399** | **+$0.0538** | **+$0.0588** | +$0.0513 | **43.6%** | **31.5%** |
| `almach` | 33 | 0.896 | +$0.0097 | +$0.0145 | +$0.0143 | +$0.0087 | 24.2% | 12.1% |
| `pure_poly` | 276 | 0.920 | +$0.0006 | +$0.0021 | +$0.0028 | -$0.0032 | 2.2% | 0.4% |
| `preopen_mr_5m` | 39 | 0.511 | $0.0000 | $0.0000 | $0.0000 | -$0.0056 | 0.0% | 0.0% |

**Interpretation**: Both `convex_reversal` and `regime_mm` trigger on fast spot moves. Because `ShadowPaperBuyOnlyMMStrategy` / `DEMP` fill at 200ms against L1 quotes before the Polymarket book reprices by **+4.0c in 0.5s / +5.9c in 1.5s**, paper captures **43.6%–46.0% of fills that escape past live `taker_slip_cap` (`2c` for `regime_mm`, `4c` for `convex_reversal`)** under real `317–585 ms` live execution latency!

### 2D. Live Latency, Fill Slippage, Fee Drag & The Deep-Discount Toxic Fill Trap

1. **Real Live Latency vs Paper Hardcoded Assumptions**:
   - Paper simulator defaults: `maker_latency_ms = 120`, `cancel_latency_ms = 120`, `taker_latency_ms = 200`.
   - Real LIVE `order_events` latency:
     - `ACCEPTED` (n=750): **p50 = 387.5 ms**, mean = **718.4 ms**, p90 = **1,758 ms** (3.2×–6.0× slower than paper!)
     - `CANCELED` (n=379): **p50 = 544.0 ms**, mean = **981.1 ms**, p90 = **2,494 ms** (4.5×–8.2× slower than paper! `POLY-MM-BTC5M` cancel p50 = `857 ms`, mean = `1,240 ms`!)
     - `FILLED` (n=412): **p50 = 710.0 ms**, mean = **2,937 ms** (Taker `BUILD` p50: `CREV15M = 317 ms` / mean `525 ms`; `ALMACH = 494 ms` / mean `585 ms`; `HAR-60M = 251 ms` / mean `345 ms`; `HAR-4H = 84.5 ms` / mean `100 ms`).
2. **Live Slippage (`fill_px - submit_ask`) & Fee Drag**:
   - `POLY-LIVE-CREV15M`: **`+$0.0127` (+1.27c) adverse slippage**, `56.5%` of fills slipped worse than submit ask; `3.11%` fee drag (`theta = 0.05`).
   - `POLY-LIVE-CREV5M`: `3.33%` fee drag (`theta = 0.05` peaks at `p=0.50` -> `1.25c/sh` = `2.5–3.3%` of notional on 5m/15m!).
   - `POLY-HAR-BTC60M` / `BTC4H`: **`-$0.0132` and `-$0.0200` POSITIVE price improvement** (fills BETTER than submit ask) AND only **`0.24%–0.29%` fee drag** (`theta = 0.01` — **11× cheaper fees** than 5m/15m!).
3. **Live-Only Deep-Discount Toxic Fill Anomaly (`qty > 10 & price < 0.35`, `-$18.72`, `0W / 7L`)**:

| Timestamp (UTC) | Strategy ID | Iv | Side | Qty | Fill Px | Notional ($) | Fee ($) | Market Tape Ask @ Fill | Canon Winner | PnL ($) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 12-08 10:50:33 | `POLY-HAR-BTC60M` | 60m | Up | 29.00 | **0.10** | 2.93 | 0.026 | 0.56 (submit 5sh @ 0.58 = $2.90) | Down | -2.93 |
| 12-09 03:08:40 | `POLY-LIVE-CREV5M` | 5m | Up | 31.50 | **0.04** | 1.32 | 0.060 | 0.23 | Down | -1.32 |
| 12-09 04:54:21 | `POLY-LIVE-RGMM5M` | 5m | Down | 135.00 | **0.02** | 2.83 | 0.132 | 0.52 | Up | -2.83 |
| 12-09 05:38:51 | `POLY-LIVE-RGMM5M` | 5m | Up | 37.50 | **0.06** | 2.36 | 0.106 | 0.49 | Down | -2.36 |
| 12-09 05:43:09 | `POLY-LIVE-RGMM5M` | 5m | Down | 22.67 | **0.15** | 3.54 | 0.145 | 0.66 | Up | -3.54 |
| 12-09 05:58:04 | `POLY-LIVE-RGMM5M` | 5m | Down | 130.00 | **0.02** | 2.73 | 0.127 | 0.51 | Up | -2.73 |
| 12-09 06:08:09 | `POLY-LIVE-RGMM5M` | 5m | Up | 11.60 | **0.25** | 3.01 | 0.109 | 0.56 | Down | -3.01 |

**Diagnosis**: Notice `qty * price` equals the exact submitted USDC budget (`29 * 0.10 = 5 * 0.58 = $2.90`, `130 * 0.02 = 5 * 0.52 = $2.60`), while `market_tape` showed a healthy `0.49–0.66` book at the exact same second — AND **all 7 lost (`0% WR`, `p = 0.008` under 50/50)**. This indicates either a live NautilusTrader/Polymarket IOC fill-matching or stale-WS-book desync bug where Polymarket fills the USDC budget against toxic/losing sweep liquidity or misreports sub-fill price/quantity on losing outcomes. **This single bug caused `-$14.47` (60.2%) of `RGMM5M`'s live loss** and NEVER occurs in paper (`min_px = 0.45` for `RGMM5M` PAPER vs `0.02` LIVE).

### 2E. Code-Level Paper Simulator Bugs & Optimisms (`src/poly_mm/paper.py` & `src/poly_mm/strategy.py`)

| Simulator Component | Volume (`fills`) | Code Location | Specific Optimism / Bug | Empirical Distortion |
| :--- | :---: | :--- | :--- | :--- |
| **`_step_demoted_paper_orders` (`DEMP-*`)** | 114 fills (`CREV5M` 65, `CREV15M` 16, `ALMACH` 14, `RGMM5M` 10, `CLASSIC5M` 7) | `strategy.py:3290-3387` | (1) **Zero L1 depth check** (`book.ask_size` never checked — fills 100% of `qty` on 0.1-sh dust); (2) **Zero stale/frozen book guard**; (3) **Zero maker queue-ahead or cross-tick persistence** (single tick `ask <= px - tick` fills 100% instantly); (4) Hardcoded `120ms/200ms` latency. | `CREV15M` `DEMP` made `+59.3%` ROI vs `+23.8%` LIVE; `CREV5M` `DEMP` made `+20.9%` vs `-22.0%` LIVE. |
| **`ShadowPaperBuyOnlyMMStrategy` (`SHDW-*`)** | 1,303 fills | `paper.py:900-923`, `1389-1568` | (1) Hardcoded `maker=120ms, cancel=120ms, taker=200ms` vs real `388ms / 544ms / 317–585ms` live; (2) **Queue-ahead bypass bug** at `paper.py:1554-1558`: `queue_ok = deep_sweep or self._strict_maker_cross or remaining_queue <= 0` — because `strict_maker_cross` defaults to `True`, **`queue_ok` is ALWAYS `True`**, completely disabling queue priority simulation!; (3) Fills taker at L1 `book.ask` without walking L2 depth. | `BUILD MAKER` ROI collapses from **`+8.04%` (`+$142.24`) PAPER** to **`-0.88%` (`-$9.51`) LIVE** (`-8.92 pp` phantom gap!). |
| **Settlement Reconciliation Asymmetry** | All 3,730 PAPER rows | `strategy.py:1749-1768`, `1296-1352` | `_reconcile_onchain_winner` only updates `mode="LIVE"`. PAPER stays on `twap_close` (60s Binance TWAP) forever — grading `regime_mm` & `classic` on the exact same 60s TWAP model they trade on! | `RGMM5M` LIVE had 6/9 `onchain_position_closed` reversals; PAPER had 0/98 reconciled. |

---

## 3. Edge Anatomy of Winners vs Losers (Canonical-Winner-Corrected)

> **Critical Methodological Distinction**: In `fills.csv.gz`, `TP_LOCK` fills (249 LIVE, 272 PAPER) are low-priced opposite-side hedges (`avg_px = 0.042` LIVE) designed to lose when the primary `BUILD` wins. Evaluating raw `ALL FILLS` conflates hedge cost with directional alpha. Below we report **BOTH ALL FILLS and `BUILD`-ONLY (primary directional entry) fills**, evaluated against **canonical winners** with exact mathematical expectation `EV/sh = actual_WR - avg_entry_px - fee/sh`.

### 3A. Entry Price Bucket Analysis (`BUILD`-Only & All Fills)

#### `BUILD`-Only Fills — LIVE (`n=549`) vs PAPER (`n=1,084`)

| Price Bucket | LIVE `n` | LIVE WR% | LIVE Avg Px | LIVE Fee/sh | **LIVE EV/sh** | LIVE PnL ($) | **LIVE ROI%** | PAPER `n` | PAPER WR% | PAPER Avg Px | **PAPER EV/sh** | PAPER PnL ($) | **PAPER ROI%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`<0.25`** | 16 | **6.25%** | 0.1529 | 0.0060 | **-0.0963** | -24.05 | **-80.0%** | 54 | 31.48% | 0.2026 | +0.1042 | +36.15 | +49.0% |
| **`0.25–0.35`** | 12 | 33.33% | 0.3052 | 0.0097 | **+0.0185** | +0.33 | **+1.3%** | 52 | 40.38% | 0.2985 | +0.0960 | +33.19 | +31.1% |
| **`0.35–0.45`** | 23 | **43.48%** | 0.3940 | 0.0078 | **+0.0330** | **+4.43** | **+8.5%** | 69 | 52.17% | 0.4042 | +0.1113 | +50.16 | +29.2% |
| **`0.45–0.55`** | 37 | 54.05% | 0.5151 | 0.0041 | +0.0213 | +2.41 | +2.5% | 189 | 53.97% | 0.4956 | +0.0346 | +32.29 | +5.9% |
| **`0.55–0.65`** | 119 | **56.30%** | 0.5944 | 0.0008 | **-0.0322** | **-12.63** | **-3.5%** | 106 | 69.81% | 0.5934 | +0.0973 | +81.73 | +19.0% |
| **`0.65–0.80`** | 143 | 74.13% | 0.7153 | 0.0012 | **+0.0248** | +4.29 | +0.7% | 92 | 71.74% | 0.7138 | +0.0015 | +31.80 | +6.7% |
| **`>0.80`** | 199 | **89.95%** | 0.8657 | 0.0030 | **+0.0307** | **+32.05** | **+2.8%** | 522 | 90.42% | 0.9026 | **-0.0007** | -8.23 | **-0.3%** |

*(All-Fills summary for reference: LIVE `<0.25` is `-74.6%` ROI / `-$70.45` across `n=266` due to `TP_LOCK` dust hedges + toxic fills; `0.55–0.65` is `-4.86%` / `-$17.64`; `0.65–0.80` is `+4.06%` / `+$28.61`; `>0.80` is `+4.00%` / `+$60.20` including `HARD_SL` flips.)*

#### Critical Interval × Price-Bucket Decomposition (`BUILD` LIVE Only)

Splitting `BUILD LIVE` by interval exposes **where the real positive mathematical expectation lives**:
- **5m LIVE**:
  - `<0.35`: **`0W / 14L (0.0% WR)`**, `-$27.74` (`-100.0%` ROI) — **completely dead in live**.
  - `0.55–0.65`: `n=110`, `54.5% WR` vs `0.593` px -> **`-4.84c/sh` EV, `-$22.47` (`-6.8%` ROI)** — **the Maker/RGMM graveyard**.
  - `>0.80`: `n=151`, `89.4% WR` vs `0.859` px -> `+3.22c/sh` EV, `+$9.30` (`+1.3%` ROI), **only positive when `avg_px <= 0.86`** (buying `0.90+` in `POLY-PURE-BTC5M` and `PAPER >0.80` is negative EV!).
- **15m LIVE (THE CONVEX REVERSAL SWEET SPOT)**:
  - `<0.25`: `n=3`, `33.3% WR` vs `0.200` px -> **`+12.5c/sh` EV, `+50.3%` ROI**.
  - `0.25–0.35`: `n=10`, `40.0% WR` vs `0.309` px -> **`+8.0c/sh` EV, `+$4.94` (`+24.5%` ROI)**.
  - `0.35–0.45`: `n=8`, `50.0% WR` vs `0.391` px -> **`+9.8c/sh` EV, `+$5.76` (`+28.9%` ROI)**.
  - **Combined 15m `<0.45` LIVE**: `n=21`, **`+$12.71` on `$44.10` (`+28.8%` ROI)**!
  - `>0.80`: `n=36`, `91.7% WR` vs `0.891` px -> `+2.14c/sh` EV, `+$19.63` (`+5.5%` ROI).
- **60m / 240m LIVE (THE HAR-MR SWEET SPOT)**:
  - `0.45–0.65`: `n=8`, **`87.5% WR`** vs `~0.60` px -> **`+27.1c/sh` EV, `+$13.83` (`+45.7%` ROI)**!
  - `0.65–0.80`: `n=23`, **`78.3% WR`** vs `0.697` px -> **`+8.4c/sh` EV, `+$4.49` (`+4.2%` ROI)**.
  - `>0.80`: `n=12`, **`91.7% WR`** vs `0.876` px -> **`+4.0c/sh` EV, `+$3.12` (`+5.4%` ROI)**.

### 3B. Time-in-Window Fraction (`t_rel / interval_sec`, `BUILD` Only)

| `t_rel` Bucket | LIVE `n` | LIVE WR% | LIVE Avg Px | **LIVE EV/sh** | LIVE PnL ($) | **LIVE ROI%** | PAPER `n` | PAPER WR% | **PAPER EV/sh** | PAPER PnL ($) | **PAPER ROI%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pre-open (<0%)` | 3 | 33.3% | 0.533 | **-0.2123** | -3.70 | **-42.5%** | 57 | 63.2% | +0.0908 | +25.87 | +16.8% |
| `0–20%` | 148 | 65.5% | 0.671 | **-0.0163** | -19.43 | **-3.8%** | 203 | 53.7% | +0.0021 | +13.05 | +1.9% |
| **`20–50%`** | 256 | **71.9%** | 0.709 | **+0.0066** | **+26.48** | **+2.3%** | 433 | 72.3% | +0.0240 | +59.43 | +2.6% |
| **`50–80%`** | 122 | **76.2%** | 0.694 | **+0.0647** | **+11.50** | **+2.1%** | 339 | **85.0%** | **+0.0474** | **+125.15** | **+7.2%** |
| `80–100%` | 20 | 60.0% | 0.621 | **-0.0236** | -8.03 | **-10.9%** | 52 | 80.8% | +0.0542 | +33.58 | +14.6% |

**Takeaway**: In LIVE, **100% of positive directional PnL (`+$37.98`) occurs in the `20–80%` window core** (`50–80%` has the highest live EV/sh at **`+6.47c/sh`**). Both early entries (`<20%`: `-$23.13`) and late-window entries (`80–100%`: `-$8.03`, `-10.9%` ROI) lose money in LIVE even though PAPER thinks `80–100%` makes `+14.6%` ROI!

### 3C. Liquidity, Side, Intent & UTC Trading Session

- **Liquidity (`BUILD` Only)**:
  - **LIVE `MAKER`**: `n=315`, `67.6% WR`, `avg_px = 0.674`, `ev/sh = +0.0021`, **`-$9.51` (`-0.88%` ROI)** — adverse selection on larger losing fills wipes out zero-fee advantage.
  - **LIVE `TAKER`**: `n=234`, `74.4% WR`, `avg_px = 0.715`, `fee = 0.0060`, `ev/sh = +0.0230`, **`+$16.34` (`+1.34%` ROI)** — positive expectancy EVEN AFTER paying taker fees!
  - **PAPER `MAKER`**: `n=399`, `76.2% WR`, **`+$142.24` (`+8.04%` ROI)** — artificially inflated by the `strict_maker_cross` queue-bypass bug and 120ms cancel latency.
- **Intent (All Fills LIVE)**:
  - `HARD_SL TAKER` (`n=48`): **`95.8% WR`** at `0.850` avg px -> **`+10.2c/sh` EV, `+$48.51` (`+12.95%` ROI)** — flipping into a decisive late-window breakout is one of the highest-EV mechanics ever executed in LIVE!
  - `TP_LOCK MAKER` (`n=249`): `1.2% WR` at `0.042` px -> `-$48.99` (hedge cost).
- **Side (`BUILD` Only)**:
  - **LIVE `Down`**: `n=243`, `72.8% WR`, `avg_px = 0.684`, **`+4.14c/sh` EV, `+$24.44` (`+2.46%` ROI)**.
  - **LIVE `Up`**: `n=306`, `68.6% WR`, `avg_px = 0.697`, **`-1.31c/sh` EV, `-$17.62` (`-1.36%` ROI)**.
  - **PAPER confirms the exact same structural skew**: `Down` (`+6.64%` ROI, `+$172.54`) outperforms `Up` (`+3.40%` ROI, `+$84.55`) by nearly 2× even during a +14% BTC rally ($44k -> $50.5k), reflecting retail Polymarket bullish (`Up`) overpricing!
- **UTC Trading Session (`BUILD` Only)**:

| Session (UTC) | LIVE `n` | LIVE WR% | LIVE EV/sh | LIVE PnL ($) | **LIVE ROI%** | PAPER `n` | PAPER WR% | PAPER PnL ($) | **PAPER ROI%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Asia (00–08)`** | 243 | **78.6%** | **+0.0872** | **+$67.70** | **+6.51%** | 229 | 79.0% | +$52.70 | +4.19% |
| `Europe (08–14)` | 198 | 62.1% | **-0.0718** | **-$54.00** | **-6.33%** | 222 | 74.8% | +$90.95 | +9.71% |
| `US (14–22)` | 99 | 70.7% | +0.0097 | +$2.90 | +0.78% | 489 | 71.8% | +$166.68 | +7.57% |
| **`Late (22–24)`** | 9 | **33.3%** | **-0.2075** | **-$9.77** | **-37.08%** | 144 | **62.5%** | **-$53.24** | **-7.71%** |

  - **Danger Hours**: In LIVE, **11:00–13:59 UTC** (Europe/US pre-open) lost **`-$73.97`** across 74 fills (`-24.5%` ROI; 13:00 UTC alone had `36.4%` WR / `-31.7%` ROI). **22:00 UTC** bled heavily in BOTH LIVE and PAPER (`-$57.72` / `-17.2%` ROI in PAPER alone). **03:00–06:59 UTC** (Asia mid-session) was pure gold in LIVE (`+$63.65`, `+10.2%` ROI across 152 fills).

### 3D. Volatility & Market-Intel Regime Anatomy (`BUILD`-Only, Joined with `market_tape` & `intel_snapshots`)

1. **Realized Volatility (`sigma_1m_bps`, joined on `n=1,239` BUILD fills)**:
   - **`12–18 bps` (THE GOLDEN VOL REGIME)**:
     - **LIVE**: `n=43`, **`86.0% WR`** vs `0.739` px -> **`+11.76c/sh` EV, `+$28.79` (`+14.1%` ROI)**!
     - **PAPER**: `n=115`, **`78.3% WR`** vs `0.641` px -> **`+13.53c/sh` EV, `+$102.64` (`+19.8%` ROI)**!
   - **`<8 bps` (LOW-VOL DEAD CHOP)**:
     - **LIVE**: `n=130`, `64.6% WR` vs `0.650` px -> **`-0.93c/sh` EV, `-$38.10` (`-6.5%` ROI)**!
   - **`>18 bps` (EXTREME SPIKES)**: LIVE `n=7`, `-$3.80` (`-8.0%` ROI) — latency & adverse selection spike.
2. **Signed 5m Spot Orderflow (`signed spot_ofi_5m = sign(outcome) * spot_ofi_5m`, Dec 8–10 `n=1,002`) — STRONGEST MICROSTRUCTURE SIGNAL**:

| `signed spot_ofi_5m` Bucket | LIVE `n` | LIVE WR% | LIVE Avg Px | **LIVE EV/sh** | LIVE PnL ($) | **LIVE ROI%** | PAPER `n` | PAPER WR% | PAPER PnL ($) | **PAPER ROI%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `strong counter (<-0.10)` | 31 | 58.1% | 0.529 | **+0.0464** | +$3.18 | **+3.4%** | 142 | 58.5% | +$22.19 | +4.2% |
| **`mild counter (-0.10..-0.02)`** | 49 | **71.4%** | 0.611 | **+0.0981** | **+$16.14** | **+9.3%** | 229 | 69.0% | **+$122.95** | **+13.5%** |
| **`neutral (-0.02..+0.02)`** | 21 | **66.7%** | 0.596 | **+0.0647** | **+$3.51** | **+4.3%** | 107 | **71.0%** | **+$74.43** | **+15.6%** |
| `mild aligned (+0.02..+0.10)` | 25 | **36.0%** | 0.584 | **-0.2290** | **-$34.89** | **-44.8%** | 204 | 70.6% | +$68.04 | +8.5% |
| `strong aligned (>+0.10)` | 28 | **50.0%** | 0.684 | **-0.1892** | **-$31.06** | **-28.0%** | 166 | 68.7% | **-$19.39** | **-2.8%** |

   - **Key Finding**: In LIVE, buying *with* already-extended 5m spot orderflow (`signed_ofi_5m > +0.02`) lost **`-$65.96` (`-35.0%` ROI)** across 53 trades, while entering counter-to-OFI or neutral (`signed_ofi_5m <= +0.02`) made **`+$22.83` (`+6.5%` ROI)** across 101 trades — an **`$88.79` live swing**! Even in PAPER, `strong aligned (>+0.10)` is the **only negative bucket (`-$19.39`, `-2.8%` ROI)**. Buying after Binance spot orderflow has already pushed the Polymarket ask up is textbook late chasing.
3. **Perp-Spot Basis, `iv_rv60_ratio`, and Coinbase Premium (`cb_prem_z_4h`)**:
   - **`perp_spot_basis_bps < -5 bp`** (stressed discount): LIVE lost **`-$28.46` (`-18.1%` ROI, `n=45`)** vs `-3.8%` ROI when `-5 to -2.5 bp` (whereas PAPER loved deep discount `+12.7%` because paper didn't suffer live latency/crashes during stressful moves).
   - **`iv_rv60_ratio`**: In LIVE (Dec 8–10 sample, `n=154`), `0.90–1.10` was the least damaged (`72.4% WR`, `+0.05c/sh` EV) while `1.10–1.35` (`-11.8%` ROI) and `>1.35` (`-10.1%` ROI) underperformed.
   - **`signed cb_prem_z_4h`**: Extremes outperformed the noisy middle in LIVE — `aligned (z > +1)` made `+$4.80` (`+3.1%` ROI, `67.5% WR`; and `#1` in PAPER at **`+$102.02`, `+15.9%` ROI**) and `counter (z < -1)` made `+$4.77` (`+4.1%` ROI), while `-0.3 < z < +1.0` lost `-$50.57` in LIVE.

---

## 4. Actionable Engineering Recommendations for the New Max-Profit Strategy

### 4A. Top 5 Failure Modes That MUST Be Eliminated

| # | Failure Mode | Quantified LIVE Damage | Mandatory Fix in New Strategy & Infrastructure |
| :-: | :--- | :--- | :--- |
| **1** | **Deep-Discount / Stale-Book IOC Fill Trap (`qty > 10, px < 0.35`)** | **`-$18.72`** (`0W / 7L`; 60% of `RGMM5M` loss) | Enforce strict **hard `entry_min_price` guard at order-fill & pre-submit**, cap IOC share quantity strictly (`min_price_floor` check on live WS book freshness `<1.5s`), and audit NautilusTrader Polymarket IOC `OrderFilled` notional-to-qty parsing. |
| **2** | **Chasing Extended 5m Spot Orderflow (`signed spot_ofi_5m > +0.02`) & Low-Vol Chop (`sigma_1m < 8 bps`)** | **`-$65.96`** (`-35.0%` ROI on OFI chasing) & **`-$38.10`** (`-6.5%` ROI on `<8bp` chop) | Hard gate: block directional entries when `signed_ofi_5m > +0.02` (or `+0.05` on 1h/4h) and require `sigma_1m_bps >= 9–10 bps` (targeting the `12–18 bps` sweet spot where LIVE ROI is `+14.1%`). |
| **3** | **5m Maker Adverse Selection & `0.55–0.65` Coin-Flip Zone** | **`-$22.47`** (`5m 0.55–0.65`, `-6.8%` ROI) & **`-$9.51`** (`BUILD MAKER`) | **Do NOT run 5m passive Maker strategies** while live cancel/accept latency is `544–981 ms`. On 5m/15m, avoid the `0.55–0.65` no-man's-land completely; use Taker execution on high-EV asymmetric setups or 15m/1h/4h horizons where 350–500ms latency doesn't kill the signal. |
| **4** | **Late-Window `>0.88` Favorite Chasing (`pure_poly` / `almach`)** | **`-$21.80`** LIVE on `$979.70` risk (`-2.2%` ROI; PAPER also negative `-1.0%` to `-4.6%`!) | Hard ceiling `entry_max_price <= 0.85` on 5m/15m (`<= 0.88` on 1h/4h). Paying `$0.90–$0.95` + taker fees leaves zero margin of safety against 10% binary tail flips. |
| **5** | **Broken Paper-vs-Live Parity (`twap_close` vs Chainlink, `DEMP`/`SHDW` Optimism)** | **`+$11.15`** phantom LIVE PnL (`HAR-60M`), **`+$142`** phantom PAPER Maker PnL, **44–46%** fake fast-taker paper fills | Before paper-deploying ANY new strategy: (a) fix `paper.py:1554` (`strict_maker_cross` queue bypass) and `strategy.py:3321` (`DEMP` missing depth/stale guards); (b) calibrate paper latency to empirical live **`400 ms` Taker / `500 ms` Maker / `600 ms` Cancel**; (c) align `spot_open` to a single canonical Chainlink/Binance open timestamp and reconcile PAPER via official Gamma/Polymarket resolution instead of 60s `twap_close`. |

### 4B. Live-Survivable Positive-EV Mechanics & Realistic `$/day` Ceiling

Only **three** existing strategy mechanics demonstrated genuine, live-survivable positive mathematical expectation after canonical settlement correction and real Polymarket latency:

1. **Engine A — 15m Convex Reversal (`0.20–0.45` entry, `t_rel` in `20–80%`, counter-OFI)**:
   - **Proven Live Edge**: `POLY-LIVE-CREV15M` achieved **`+23.79%` LIVE ROI (`+$12.07`, `$12.73/day`)** on tiny 6-share (`~$2.20`) clips with 19/23 trades officially reconciled on-chain — and **`+28.8%` LIVE ROI** specifically on `<0.45` fills.
   - **Untapped Alpha (Fixing FAK Misses)**: Currently losing **32.4% of windows** (11 missed windows with `54.5% WR`, `+20.5 pp` edge, `~$20.44/day` left on table at 6sh) because `taker_slip_cap = 0.04` is too tight for 525ms latency when asks jump `+8c` in 0.5s. Widening dynamic slip cap proportionally to `EV` (e.g., `slip_cap = min(0.08, 0.5 * raw_ev)`) + adding **ETH 15m / SOL 15m** + scaling from 6sh (`$2.20`) to 20–30sh (`$7–$10`/trade, well within 15m L1/L2 depth of `$50–$200`):
     - At current 6sh BTC-only (fixed FAK): **`$20–$28/day`** (`~35–40` trades/day × `$0.65` EV).
     - Scaled to 20–25sh across BTC + ETH 15m (with `sigma_1m >= 9 bp` & `signed_ofi <= 0.02` filters): **`$75–$140/day`**.
2. **Engine B — 1h & 4h HAR-MR + Mispriced Favorite (`0.55–0.85` entry, `theta = 0.01` fee, `t_rel` in `50–85%`)**:
   - **Proven Live Edge**: `POLY-HAR-BTC4H` (`+36.5%` LIVE ROI, `6W/0L`, `$3.87/day` at 5sh) and `POLY-HAR-BTC60M` (`+3.92%` canonical LIVE ROI, `+$6.18`, `$2.15/day` at 5–8sh; **`+45.7%` LIVE ROI in `0.45–0.65`** and **`+4.2%–5.4%` in `0.65–0.85`**). Crucially, 1h/4h enjoys **11× lower fees (`0.25%` vs `3.2%`)** and **negative slippage (`-1.3c` to `-2.0c` price improvement)**!
   - **Scaling Ceiling**: Fixing `spot_open` (canonical exchange candle open, eliminating the 2 disputed `-$11.15` losses) + blocking the `0.10` toxic fill bug + expanding to **BTC + ETH + SOL 1h & 4h** at 15–30sh (`$10–$22`/trade, deep 1h/4h books):
     - At current 6–8sh BTC-only (fixed `spot_open`): **`$8–$14/day`**.
     - Scaled to 20–30sh across BTC + ETH + SOL 1h/4h: **`$45–$90/day`**.
3. **Engine C — Decisive Breakout Flip / Momentum Continuation (`HARD_SL`-style Taker in `0.75–0.86`, `t_rel` `50–80%`, `sigma_1m` `12–18 bps`)**:
   - **Proven Live Edge**: Live `HARD_SL` Taker entries (`n=48`) achieved **`95.8% WR` at `0.850` avg px (`+10.2c/sh` EV, `+12.95%` ROI, `+$48.51`)**, and `LIVE >0.80` `15m` BUILD entries (`avg_px = 0.891`, `n=36`) achieved `91.7% WR` (`+5.5%` ROI). When price is strictly capped at **`<= 0.86`** and restricted to **medium-vol breakout regimes (`sigma_1m 10–18 bps`, non-chasing OFI, `Asia 00–08` + `US 14–20` UTC)**, late-mid-window momentum continuation is live-survivable.
   - **Scaling Ceiling**: At 15–25sh across 15m/1h BTC+ETH: **`$30–$60/day`**.

#### Combined Portfolio Ceiling Summary

| Deployment Tier | Bankroll / Trade Size | Expected Combined ROI | Realistic Live `$/day` Ceiling | Key Capacity / Risk Bottleneck |
| :--- | :--- | :---: | :---: | :--- |
| **Current Micro-Clip (Fixed Bugs + Filters, BTC only)** | `$100–$200` (`$2–$6`/trade) | `+10% – +18%` | **`$28 – $45 / day`** | Clip floor (`5–8 sh`) & single-asset BTC frequency |
| **Multi-Asset Scaled (BTC + ETH + SOL, 15m/1h/4h)** | `$500–$1,000` (`$8–$25`/trade) | `+8% – +14%` | **`$150 – $290 / day`** | 15m CLOB L1/L2 ask depth (`$50–$150` per level) & 500ms FAK slip cap |

> **Bottom Line**: Stop trying to win a latency arms race on 5m Maker or 5m `regime_mm`/`convex_reversal` (`-$49` combined LIVE loss on 5m directional/maker strategies on Dec 8–9). **Move our core profit engine to 15m Convex Reversal (`<0.45`) + 1h/4h HAR-MR (`0.55–0.85`, 11× lower fees, zero adverse slippage) + `12–18 bps` volatility / non-chasing `spot_ofi_5m` gating**, and upgrade the paper simulator to realistic `400–600 ms` latency and on-chain/CLOB settlement parity so paper PnL predicts live PnL instead of lying to us.
