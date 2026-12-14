# 04 — Independent Production State-Machine Replay Verification (`multi_horizon_15m`)

- **Verification Script**: [`scripts/verify_multi_horizon_15m_replay.py`](../../../scripts/verify_multi_horizon_15m_replay.py) (`uv run python scripts/verify_multi_horizon_15m_replay.py`)
- **Production Modules Audited**: `MultiHorizon15mStateMachine` (`src/poly_mm/multi_horizon_15m.py`), `MultiHorizon15mStrategy` (`src/poly_mm/strategies/multi_horizon_15m/strategy.py`), `config/research/btc_15m_multi_horizon_paper.json` (`C1`), `config/research/btc_15m_multi_horizon_scale2_paper.json` (`D2`).
- **Dataset**: `data/research/pg_snapshot_20261210_1330/` + `data/research/convex495_20261209/official.csv` (`2026-12-06 19:30 UTC` – `2026-12-10 13:15 UTC`).
- **Window Pool**: `345` raw BTC 15m windows -> `10` frozen excluded, `4` unresolved -> **`331` clean GT windows** (**Train 60% = `198`** [`2.354d`], **OOS 40% = `133`** [`1.385d`], **Full = `3.740d`**); plus **`86` clean BTC 1h windows** (`3.750d`).

---

## Executive Verdict: Production Parity & Audit Findings

1. **Zero-Lookahead Production State-Machine Replay — PASS WITH PARITY DELTA QUANTIFIED**:
   - Actual `MultiHorizon15mStateMachine` (`C1`, `$10`/trade normalized, `L1500`): **Train `127/198` (`64%` Trd%, `68.5%` WR, `+$273.3`, `+21.9%` ROI)** | **OOS `73/133` (`55%` Trd%, `61.6%` WR, `+$105.6`, `+14.8%` ROI, `+$76.2/day`, `MaxDD $45.6`, `Sharpe 22.1`)** | **`5/5` UTC days positive** | **Zero latency cliff** (`L500 +$89.4` -> `L1500 +$105.6` -> `L3000 +$105.8`).
   - Actual `MultiHorizon15mStateMachine` (`D2`, 2-tranche, `$10`/trade normalized, `L1500`): **Train `127/198` (`64%` Trd%, `68.5%` WR, `+$406.6`, `+27.0%` ROI)** | **OOS `73/133` (`55%` Trd%, `100` fills, `61.6%` WR, `+$116.3`, `+11.9%` ROI, `+$83.9/day`)** (`L500 +$153.0` -> `L3000 +$126.7`), **`5/5` UTC days positive**.
   - **Why Production `C1` OOS (`+$105.6`) Differs from Phase 1 Lab `C1` (`+$146.6`) — Four Exact Causal Mechanisms**:
     1. *No `spot_open = nan -> z = 0` Fallback*: Phase 1's vectorized `np.where` silently defaulted `z = 0.0` (`p_fair = 0.50`) on 29 windows (9 OOS) where the gap before `ws` exceeded `15s`, generating phantom trades such as `0x012bbd8d79` (`+$14.88`) and `0x014f50d528` (`+$13.14`). Production `MultiHorizon15mStateMachine` recovers causal `prev_bar.close` from `HarMr1hTracker` or blocks with `spot_open_missing`.
     2. *Pre-Submit L1 Depth Gate (`insufficient_l1_depth`)*: Production blocks signals where `0 < ask_size < min_order_shares (5.0)` before submitting (e.g., `0x01ad2781a0` `da_sz = 0.59`), whereas Phase 1 checked depth only at `t + 1.5s`.
     3. *Strict 5s ETH Staleness (`CrossAssetConfirmMonitor`) & Exact `:00` `HarMr1hTracker.get_hour_open()`*: Production fails open `eth_lead = 0.0` when ETH gaps `> 5s` (Phase 1 carried up to `40s`) and anchors `hour_open` to the actual `:00` bar open instead of looking `<= 60s` backward.
     4. *Exponential FAK Rejection Backoff `(250, 500, 1000, 2000, 4000) ms` + Asynchronous `taker_inflight`*: Prevents signal-tick spam while an order is in flight.
2. **Dominance Over All Production 15m Baselines — PASS**: On the exact same `331` windows (`L1500`, `$10`/trade), `C1` beats `BL_CREV15M_LiveCfg` (`OOS +$31.5, 38.0% WR`), `BL_CREV495_PaperCfg` (`OOS -$0.4, 38.0% WR`), `BL_ApexAlpha_15M` (`OOS +$75.9, 36.7% WR`), and `BL_PurePoly_15M` (`OOS -$45.7, 92.3% WR`) in OOS PnL, Win Rate (among non-90c grinds), Trade Rate, Sharpe, and Daily Consistency (`5/5` vs `1/5–4/5`).
3. **`twap_open_sec = 0.0` vs `60.0` & Strictest GT Subset — PASS (`0.0` Verified Essential)**: Keeping `twap_open_sec = 0.0` (`C1`) achieves **`60.6%` WR and `+14.4%` ROI (`+$138.3`, `n=99`)** on the strictest GT subset (`official_csv` + `onchain` + `override` + `terminal_clob`). Switching `twap_open_sec = 60.0` drops fills (`200 -> 147`) and turns the strictest GT subset **negative (`55.6%` WR, `-$25.5`, `-4.3%` ROI)** because Polymarket CLOB makers already price `60s TWAP[-60s, 0s]` (`87.6%` mid agreement vs `78.3%`), leaving adverse-selection outliers when quoting against TWAP.
4. **Built-In Frozen-Book Guard Self-Protection — PASS (0/10 Frozen Windows Leaked)**: Replaying `MultiHorizon15mStateMachine` on all `345` raw windows blocked **10/10 frozen orderbooks (`0` frozen-book fills)** for both `C1` (`4,185` `stale_frozen_book` blocks; only `3` unresolved-cutoff fills, `delta_pnl = $+0.00`) and `D2` (`5,129` `stale_frozen_book` blocks; `4` unresolved fills, `delta_pnl = $+0.00`), enforced via distinct-quote `_book_update_count >= 2` + `max_book_frozen_sec = 20s` + `min_observed_ask_range = 0.03`.
5. **Cash-Locked Compounding & `15m + 1h` Focused Portfolio — PASS (`0` Cash-Skips)**: At `$100` (`L1500`, `max_order_shares=40`), `Focused 15m+1h (C1 + HAR1h + CREV1h)` grows equity to **`$410.23` (`+$310.23`, `+310.2%`, `+21.1%` Cost ROI, `+$82.50/day`, `MaxDD 19.0%`, `Peak Lock 13.6%`, `0` skips)** vs `Solo C1` (`$292.68`, `MaxDD 17.6%`) and `Solo D2` (`$391.08`, `MaxDD 17.8%`), and achieves **`$147.94` (`+47.9%`, `MaxDD 10.7%`)** on OOS alone.

---

## 1. Strictly Chronological Replay Across `L500 / L1500 / L3000` (`C1` vs `D2`)

All windows are strictly sorted by `window_start_sec` prior to `HarMr1hTracker` seeding, with chronological `CrossAssetConfirmMonitor(30s)`, backward `MarketIntelSnapshot (<=180s)`, real `BookTop` L1 sizes, and async pending-taker resolution.

### 1A. Normalized `$10`/Trade & `$100` Calibrated Kelly Equity Reference (`C1` & `D2`)

| Model | Sizing | Latency | Att / Fld (`Fill%`) | Train `N (Trd% / WR% / PnL / ROI%)` | OOS `N (Trd% / WR% / PnL / ROI% / $/d)` | OOS `MaxDD` | `Sharpe` | `Calmar` | Pos Days (`Dec 06..10`) |
| :--- | :--- | :---: | :---: | :--- | :--- | ---: | ---: | ---: | :--- |
| `C1_MultiHorizon` | `$10`/trd | `L500` | 325/208 (64.0%) | 132 (67% / 68.2% / `$+289.3` / `+22.3%`) | 76w/76f (57% / 61.8% / **`$+89.4`** / `+12.4%` / `$+64.5/d`) | `$54.9` | `18.9` | `428.9` | `5/5` (`+35.4 / +87.9 / +93.9 / +124.9 / +36.5`) |
| `C1_MultiHorizon` | `$10`/trd | **`L1500`** | 344/200 (58.1%) | 127 (64% / 68.5% / `$+273.3` / `+21.9%`) | 73w/73f (55% / 61.6% / **`$+105.6`** / `+14.8%` / `$+76.2/d`) | `$45.6` | `22.1` | `610.8` | `5/5` (`+35.4 / +96.1 / +78.9 / +151.6 / +16.9`) |
| `C1_MultiHorizon` | `$10`/trd | `L3000` | 345/201 (58.3%) | 131 (66% / 67.2% / `$+270.3` / `+21.0%`) | 70w/70f (53% / 62.9% / **`$+105.8`** / `+15.7%` / `$+76.4/d`) | `$39.7` | `22.7` | `702.2` | `5/5` (`+30.1 / +91.1 / +72.4 / +149.0 / +33.5`) |
| `C1_MultiHorizon` | `$100` Kelly | `L500` | 325/208 (64.0%) | 132 (67% / 68.2% / `$+116.8` / `+25.4%`) | 76w/76f (57% / 61.8% / **`$+27.7`** / `+11.8%` / `$+20.0/d`) | `$15.1` | `20.7` | `483.2` | `5/5` (`+13.8 / +31.1 / +36.5 / +50.7 / +12.5`) |
| `C1_MultiHorizon` | `$100` Kelly | **`L1500`** | 344/200 (58.1%) | 127 (64% / 68.5% / `$+98.3` / `+21.9%`) | 73w/73f (55% / 61.6% / **`$+28.9`** / `+12.9%` / `$+20.9/d`) | `$12.2` | `22.1` | `621.6` | `5/5` (`+13.8 / +21.8 / +27.7 / +57.3 / +6.5`) |
| `C1_MultiHorizon` | `$100` Kelly | `L3000` | 345/201 (58.3%) | 131 (66% / 67.2% / `$+90.6` / `+19.3%`) | 70w/70f (53% / 62.9% / **`$+30.9`** / `+14.2%` / `$+22.3/d`) | `$11.6` | `24.1` | `702.9` | `5/5` (`+12.0 / +18.2 / +25.1 / +55.7 / +10.4`) |
| `D2_MultiHorizon_Sc2` | `$10`/trd | `L500` | 406/264 (65.0%) | 132 (67% / 68.2% / `$+412.2` / `+26.1%`) | 76w/103f (57% / 61.8% / **`$+153.0`** / `+15.5%` / `$+110.4/d`) | `$86.9` | `17.6` | `463.6` | `5/5` (`+43.8 / +136.8 / +159.6 / +175.7 / +49.3`) |
| `D2_MultiHorizon_Sc2` | `$10`/trd | **`L1500`** | 427/253 (59.3%) | 127 (64% / 68.5% / `$+406.6` / `+27.0%`) | 73w/100f (55% / 61.6% / **`$+116.3`** / `+11.9%` / `$+83.9/d`) | `$78.0` | `13.8` | `392.5` | `5/5` (`+43.8 / +156.7 / +143.2 / +163.3 / +15.8`) |
| `D2_MultiHorizon_Sc2` | `$10`/trd | `L3000` | 434/255 (58.8%) | 131 (66% / 67.2% / `$+422.9` / `+27.4%`) | 70w/98f (53% / 62.9% / **`$+126.7`** / `+13.3%` / `$+91.5/d`) | `$89.7` | `14.9` | `372.2` | `5/5` (`+39.7 / +173.2 / +133.4 / +157.8 / +45.6`) |
| `D2_MultiHorizon_Sc2` | `$100` Kelly | `L500` | 406/264 (65.0%) | 132 (67% / 68.2% / `$+152.1` / `+28.7%`) | 76w/103f (57% / 61.8% / **`$+48.1`** / `+16.6%` / `$+34.7/d`) | `$18.6` | `22.6` | `681.5` | `5/5` (`+16.1 / +48.8 / +51.7 / +69.9 / +13.7`) |
| `D2_MultiHorizon_Sc2` | `$100` Kelly | **`L1500`** | 427/253 (59.3%) | 127 (64% / 68.5% / `$+137.1` / `+26.8%`) | 73w/100f (55% / 61.6% / **`$+36.2`** / `+12.7%` / `$+26.1/d`) | `$21.6` | `16.8` | `440.2` | `5/5` (`+16.1 / +43.2 / +42.8 / +65.6 / +5.6`) |
| `D2_MultiHorizon_Sc2` | `$100` Kelly | `L3000` | 434/255 (58.8%) | 131 (66% / 67.2% / `$+129.4` / `+24.4%`) | 70w/98f (53% / 62.9% / **`$+38.7`** / `+13.7%` / `$+27.9/d`) | `$23.6` | `17.7` | `432.0` | `5/5` (`+14.4 / +42.5 / +37.2 / +61.0 / +12.9`) |

---

## 2. Head-to-Head Against Production 15m Baselines (`L1500` Primary)

### 2A. Normalized `$10`/Trade Apples-to-Apples Comparison (`331` Clean Windows: `198` Train / `133` OOS)

| Strategy | Att / Fld (`Fill%`) | Train `N (Trd% / WR% / PnL / ROI)` | **OOS `N (Trd% / WR% / PnL / ROI / $/d)`** | `OOS L500` | `OOS L3000` | OOS `DD` | `Sharpe` | `Calmar` | `Days` | `Up` (`N / WR / PnL`) | `Down` (`N / WR / PnL`) |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| **MH15m_C1_1Tr** | 344/200 (58.1%) | 127 (64% / 68.5% / `$+273.3` / `+21.9%`) | 73w/73f (55% / **61.6%** / **`$+105.6`** / `+14.8%` / `$+76.2`) | `$+89.4` | `$+105.8` | `$45.6` | `22.1` | `610.8` | `5/5` | 94 / 64.9% / `$+183.8` | 106 / 67.0% / `$+195.1` |
| **MH15m_D2_Sc2** | 427/253 (59.3%) | 127 (64% / 68.5% / `$+406.6` / `+27.0%`) | 73w/100f (55% / **61.6%** / **`$+116.3`** / `+11.9%` / `$+83.9`) | `$+153.0` | `$+126.7` | `$78.0` | `13.8` | `392.5` | `5/5` | 121 / 64.9% / `$+199.0` | 132 / 67.0% / `$+323.8` |
| **BL_CREV15M_LiveCfg** | 162/105 (64.8%) | 55 (28% / 47.3% / `$+167.9` / `+30.5%`) | 50w/50f (38% / **38.0%** / **`$+31.5`** / `+6.7%` / `$+22.8`) | `$+10.0` | `$+11.0` | `$68.1` | `5.2` | `122.1` | `4/5` | 51 / 41.2% / `$+74.6` | 54 / 44.4% / `$+124.8` |
| **BL_CREV495_PaperCfg** | 227/116 (51.1%) | 66 (33% / 50.0% / `$+204.4` / `+31.5%`) | 50w/50f (38% / **38.0%** / **`$-0.4`** / `-0.1%` / `$-0.3`) | `$+19.3` | `$-11.0` | `$81.6` | `-0.1` | `-1.2` | `4/5` | 60 / 45.0% / `$+83.8` | 56 / 44.6% / `$+120.2` |
| **BL_ApexAlpha_15M** | 107/52 (48.6%) | 22 (11% / 27.3% / `$-32.0` / `-14.9%`) | 30w/30f (23% / **36.7%** / **`$+75.9`** / `+26.8%` / `$+54.8`) | `$+34.7` | `$+11.2` | `$51.7` | `13.7` | `386.9` | `1/5` | 28 / 32.1% / `$+5.7` | 24 / 33.3% / `$+38.2` |
| **BL_PurePoly_15M** | 234/151 (64.5%) | 40 (20% / 90.0% / `$-5.1` / `-0.6%`) | 26w/59f (20% / **92.3%** / **`$-45.7`** / `-7.8%` / `$-33.0`) | `$-41.2` | `$-4.5` | `$73.2` | `-12.7` | `-164.5` | `2/5` | 65 / 89.3% / `$-53.1` | 86 / 92.1% / `$+2.3` |

### 2B. Native Strategy Sizing (`$100` Equity Reference, `L1500`) & Per-UTC-Day PnL (`$10`/trade)

| Strategy (`$100` Equity Ref) | Train `PnL (ROI%)` | OOS `PnL (ROI% / $/d)` | OOS `MaxDD` | `Dec 06 ($10)` | `Dec 07 ($10)` | `Dec 08 ($10)` | `Dec 09 ($10)` | `Dec 10 ($10)` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MH15m_C1_1Tr** | `$+98.27` (`+21.9%`) | **`$+28.89`** (`+12.9%` / `$+20.85/d`) | `$12.24` | `$+35.4` | `$+96.1` | `$+78.9` | `$+151.6` | `$+16.9` |
| **MH15m_D2_Sc2** | `$+137.10` (`+26.8%`) | **`$+36.15`** (`+12.7%` / `$+26.09/d`) | `$21.64` | `$+43.8` | `$+156.7` | `$+143.2` | `$+163.3` | `$+15.8` |
| **BL_CREV15M_LiveCfg** | `$+39.50` (`+33.9%`) | **`$+10.43`** (`+10.2%` / `$+7.53/d`) | `$13.33` | `$+14.5` | `$+99.1` | `$+31.0` | `$+86.6` | `$-31.8` |
| **BL_CREV495_PaperCfg** | `$+71.00` (`+27.4%`) | **`$+4.97`** (`+2.8%` / `$+3.59/d`) | `$27.78` | `$+14.5` | `$+128.4` | `$+22.6` | `$+86.6` | `$-48.0` |
| **BL_ApexAlpha_15M** | `$-4.61` (`-12.3%`) | **`$+18.73`** (`+35.8%` / `$+13.52/d`) | `$9.20` | `$-10.0` | `$-20.6` | `$-0.9` | `$+89.9` | `$-14.4` |
| **BL_PurePoly_15M** | `$-13.83` (`-0.7%`) | **`$-88.89`** (`-7.2%` / `$-64.16/d`) | `$147.15` | `$+9.1` | `$-10.8` | `$-6.8` | `$-57.3` | `$+14.9` |

---

## 3. `twap_open_sec = 0.0` vs `60.0` Anchor & Strictest Ground-Truth Audit (`L1500`)

### 3A. Anchor Mode Comparison (`$10`/trade & `$100` Equity Reference)

| Model | `twap_open_sec` | Sizing | Fills (`Att`) | Train `N (WR% / PnL / ROI)` | OOS `N (WR% / PnL / ROI)` | Full `WR% / PnL / ROI` | **Strictest GT `N / WR% / PnL / ROI`** |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **C1_MultiHorizon** | `0.0s` | `$10`/trd | 200 (344) | 127 (68.5% / `$+273.3` / `+21.9%`) | 73 (61.6% / `$+105.6` / `+14.8%`) | 66.0% / `$+378.9` / `+19.3%` | **99 / 60.6% / `$+138.3` / `+14.4%`** |
| **C1_MultiHorizon** | `0.0s` | `$100` Kelly | 200 (344) | 127 (68.5% / `$+98.3` / `+21.9%`) | 73 (61.6% / `$+28.9` / `+12.9%`) | 66.0% / `$+127.2` / `+18.9%` | **99 / 60.6% / `$+40.9` / `+13.4%`** |
| **C1_MultiHorizon** | `60.0s` | `$10`/trd | 147 (304) | 104 (66.3% / `$+92.5` / `+9.1%`) | 43 (65.1% / `$+24.6` / `+6.2%`) | 66.0% / `$+117.1` / `+8.2%` | **63 / 55.6% / `$-25.5` / `-4.3%`** |
| **C1_MultiHorizon** | `60.0s` | `$100` Kelly | 147 (304) | 104 (66.3% / `$+48.5` / `+11.7%`) | 43 (65.1% / `$+15.8` / `+9.7%`) | 66.0% / `$+64.3` / `+11.2%` | **63 / 55.6% / `$-7.8` / `-3.7%`** |
| **D2_MultiHorizon_Sc2** | `0.0s` | `$10`/trd | 253 (427) | 127 (68.5% / `$+406.6` / `+27.0%`) | 100 (61.6% / `$+116.3` / `+11.9%`) | 66.0% / `$+522.8` / `+21.1%` | **132 / 60.6% / `$+238.7` / `+18.5%`** |
| **D2_MultiHorizon_Sc2** | `0.0s` | `$100` Kelly | 253 (427) | 127 (68.5% / `$+137.1` / `+26.8%`) | 100 (61.6% / `$+36.2` / `+12.7%`) | 66.0% / `$+173.2` / `+21.8%` | **132 / 60.6% / `$+75.9` / `+19.9%`** |
| **D2_MultiHorizon_Sc2** | `60.0s` | `$10`/trd | 163 (335) | 104 (66.3% / `$+123.5` / `+11.0%`) | 49 (65.1% / `$+78.1` / `+17.1%`) | 66.0% / `$+201.6` / `+12.8%` | **73 / 55.6% / `$-20.6` / `-3.0%`** |
| **D2_MultiHorizon_Sc2** | `60.0s` | `$100` Kelly | 163 (335) | 104 (66.3% / `$+55.6` / `+12.7%`) | 49 (65.1% / `$+26.8` / `+15.2%`) | 66.0% / `$+82.5` / `+13.4%` | **73 / 55.6% / `$-6.8` / `-2.9%`** |

### 3B. Per-Ground-Truth-Source Breakdown (`C1` & `D2`, `$10`/trade, `L1500`)

| Model (`twap_open_sec`) | GT Source | Strict? | Fills | Win% | Cost (`$`) | PnL (`$`) | ROI% |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| C1_MultiHorizon (`0s`) | `official_csv` | YES | 18 | 72.2% | `$173.96` | `$+71.48` | `+41.1%` |
| C1_MultiHorizon (`0s`) | `onchain_position_closed` | YES | 14 | 35.7% | `$127.94` | `$-36.81` | `-28.8%` |
| C1_MultiHorizon (`0s`) | `book_bid_override` | YES | 4 | 50.0% | `$40.00` | `$-7.49` | `-18.7%` |
| C1_MultiHorizon (`0s`) | `terminal_clob` | YES | 63 | 63.5% | `$621.74` | `$+111.14` | `+17.9%` |
| C1_MultiHorizon (`0s`) | `twap_close` | no | 78 | 67.9% | `$766.32` | `$+150.41` | `+19.6%` |
| C1_MultiHorizon (`0s`) | `book_bid` | no | 23 | 82.6% | `$230.00` | `$+90.21` | `+39.2%` |
| C1_MultiHorizon (`60s`) | `official_csv` | YES | 10 | 80.0% | `$88.93` | `$+32.06` | `+36.1%` |
| C1_MultiHorizon (`60s`) | `onchain_position_closed` | YES | 5 | 40.0% | `$50.00` | `$-15.64` | `-31.3%` |
| C1_MultiHorizon (`60s`) | `book_bid_override` | YES | 2 | 100.0% | `$20.00` | `$+17.57` | `+87.9%` |
| C1_MultiHorizon (`60s`) | `terminal_clob` | YES | 46 | 50.0% | `$437.08` | `$-59.47` | `-13.6%` |
| C1_MultiHorizon (`60s`) | `twap_close` | no | 63 | 74.6% | `$615.33` | `$+138.94` | `+22.6%` |
| C1_MultiHorizon (`60s`) | `book_bid` | no | 21 | 71.4% | `$210.00` | `$+3.68` | `+1.8%` |
| D2_MultiHorizon_Sc2 (`0s`) | `official_csv` | YES | 22 | 72.2% | `$213.96` | `$+93.90` | `+43.9%` |
| D2_MultiHorizon_Sc2 (`0s`) | `onchain_position_closed` | YES | 23 | 35.7% | `$217.94` | `$-58.02` | `-26.6%` |
| D2_MultiHorizon_Sc2 (`0s`) | `book_bid_override` | YES | 7 | 50.0% | `$70.00` | `$-16.76` | `-23.9%` |
| D2_MultiHorizon_Sc2 (`0s`) | `terminal_clob` | YES | 80 | 63.5% | `$791.74` | `$+219.59` | `+27.7%` |
| D2_MultiHorizon_Sc2 (`0s`) | `twap_close` | no | 93 | 67.9% | `$908.92` | `$+128.77` | `+14.2%` |
| D2_MultiHorizon_Sc2 (`0s`) | `book_bid` | no | 28 | 82.6% | `$280.00` | `$+155.35` | `+55.5%` |
| D2_MultiHorizon_Sc2 (`60s`) | `official_csv` | YES | 12 | 80.0% | `$108.93` | `$+64.90` | `+59.6%` |
| D2_MultiHorizon_Sc2 (`60s`) | `onchain_position_closed` | YES | 5 | 40.0% | `$50.00` | `$-15.64` | `-31.3%` |
| D2_MultiHorizon_Sc2 (`60s`) | `book_bid_override` | YES | 3 | 100.0% | `$30.00` | `$+36.89` | `+123.0%` |
| D2_MultiHorizon_Sc2 (`60s`) | `terminal_clob` | YES | 53 | 50.0% | `$504.24` | `$-106.74` | `-21.2%` |
| D2_MultiHorizon_Sc2 (`60s`) | `twap_close` | no | 67 | 74.6% | `$655.33` | `$+199.20` | `+30.4%` |
| D2_MultiHorizon_Sc2 (`60s`) | `book_bid` | no | 23 | 71.4% | `$230.00` | `$+22.95` | `+10.0%` |

---

## 4. Built-In Frozen-Book Guard Self-Protection Audit (`Clean 331` vs `Unfiltered Raw 345`)

| Model | Dataset | Windows | Fills (`Att`) | Delta Fills | Frozen Leaks | Unresolved Fills | Delta PnL (`$10`/trd) | `stale_frozen_book` Blocks | `wide_spread` Blocks | `complement_desync` Blocks |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **C1_MultiHorizon** | Clean GT (`331`) | 331 | 200 (344) | +0 | 0 | 0 | `$+0.00` | 3,849 | 234 | 3 |
| **C1_MultiHorizon** | Unfiltered Raw (`345`) | 345 | 203 (347) | +3 | 0 | 3 | `$+0.00` | 4,185 | 236 | 3 |
| **D2_MultiHorizon_Sc2** | Clean GT (`331`) | 331 | 253 (427) | +0 | 0 | 0 | `$+0.00` | 4,787 | 545 | 4 |
| **D2_MultiHorizon_Sc2** | Unfiltered Raw (`345`) | 345 | 257 (431) | +4 | 0 | 4 | `$+0.00` | 5,129 | 548 | 4 |

---

## 5. Chronological Cash-Locked Compounding (`$100` & `$200`) + Focused `15m + 1h` Portfolio

Replayed tick-by-tick across all active 15m + 1h windows with real-time `set_bankroll_context(eq_now, free_cash, peak_equity)` and exact collateral locking until `window_end_sec`. Note: `btc_15m_multi_horizon_paper.json` configures `max_order_shares = 40.0` (whereas Phase 1 Section 5.1 allowed `60.0` shares).

| Start | Split | Lat | Portfolio / Strategy | Trades (`Win`) | End Eq | Net PnL | Ret% | Cost ROI% | `$/day` | WR% | MaxDD% | Avg / Peak Lock% | Skips | Per-Sleeve PnL |
| :---: | :---: | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| `$100` | FULL | `L500` | **Solo MultiHorizon15m (C1)** | 208 (208) | `$381.83` | **`$+281.83`** | `+281.8%` | `+20.9%` | `$+75.36` | 65.9% | `16.8%` | `0.0% / 11.4%` | 0 | MH15m_C1: `208f` (`66%`, `$+281.8`) |
| `$100` | FULL | `L500` | **Solo MultiHorizon15m-Sc2 (D2)** | 265 (208) | `$529.01` | **`$+429.01`** | `+429.0%` | `+21.7%` | `$+114.72` | 65.9% | `20.1%` | `1.3% / 11.4%` | 0 | MH15m_D2: `265f` (`66%`, `$+429.0`) |
| `$100` | FULL | `L500` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 256 (256) | `$472.63` | **`$+372.63`** | `+372.6%` | `+21.8%` | `$+99.09` | 66.8% | `16.7%` | `0.9% / 13.6%` | 0 | MH15m_C1: `205f` (`66%`, `$+330.8`); HAR_MR_1h: `31f` (`77%`, `$+6.5`); CREV_1h_495: `20f` (`60%`, `$+35.3`) |
| `$100` | FULL | `L1500` | **Solo MultiHorizon15m (C1)** | 198 (198) | `$292.68` | **`$+192.68`** | `+192.7%` | `+18.0%` | `$+51.53` | 66.2% | `17.6%` | `0.0% / 12.1%` | 0 | MH15m_C1: `198f` (`66%`, `$+192.7`) |
| `$100` | FULL | `L1500` | **Solo MultiHorizon15m-Sc2 (D2)** | 252 (199) | `$391.08` | **`$+291.08`** | `+291.1%` | `+18.4%` | `$+77.84` | 65.8% | `17.8%` | `1.3% / 11.4%` | 0 | MH15m_D2: `252f` (`66%`, `$+291.1`) |
| `$100` | FULL | `L1500` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 247 (247) | `$410.23` | **`$+310.23`** | `+310.2%` | `+21.1%` | `$+82.50` | 67.2% | `19.0%` | `0.9% / 13.6%` | 0 | MH15m_C1: `196f` (`66%`, `$+269.2`); HAR_MR_1h: `31f` (`77%`, `$+6.0`); CREV_1h_495: `20f` (`60%`, `$+35.1`) |
| `$100` | FULL | `L3000` | **Solo MultiHorizon15m (C1)** | 199 (199) | `$284.07` | **`$+184.07`** | `+184.1%` | `+17.5%` | `$+49.22` | 65.8% | `20.0%` | `0.0% / 12.4%` | 0 | MH15m_C1: `199f` (`66%`, `$+184.1`) |
| `$100` | FULL | `L3000` | **Solo MultiHorizon15m-Sc2 (D2)** | 254 (200) | `$357.07` | **`$+257.07`** | `+257.1%` | `+16.8%` | `$+68.74` | 65.5% | `18.8%` | `1.3% / 12.2%` | 0 | MH15m_D2: `254f` (`66%`, `$+257.1`) |
| `$100` | FULL | `L3000` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 249 (249) | `$390.75` | **`$+290.75`** | `+290.7%` | `+20.1%` | `$+77.32` | 67.1% | `21.6%` | `1.0% / 13.5%` | 0 | MH15m_C1: `198f` (`66%`, `$+249.2`); HAR_MR_1h: `31f` (`77%`, `$+6.6`); CREV_1h_495: `20f` (`60%`, `$+35.0`) |
| `$100` | OOS | `L1500` | **Solo MultiHorizon15m (C1)** | 73 (73) | `$130.61` | **`$+30.61`** | `+30.6%` | `+12.7%` | `$+22.10` | 61.6% | `10.2%` | `0.0% / 12.2%` | 0 | MH15m_C1: `73f` (`62%`, `$+30.6`) |
| `$100` | OOS | `L1500` | **Solo MultiHorizon15m-Sc2 (D2)** | 100 (73) | `$140.36` | **`$+40.36`** | `+40.4%` | `+12.9%` | `$+29.13` | 61.6% | `17.6%` | `0.9% / 12.3%` | 0 | MH15m_D2: `100f` (`62%`, `$+40.4`) |
| `$100` | OOS | `L1500` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 87 (87) | `$147.94` | **`$+47.94`** | `+47.9%` | `+15.6%` | `$+32.64` | 62.1% | `10.7%` | `0.7% / 15.7%` | 0 | MH15m_C1: `71f` (`61%`, `$+29.2`); HAR_MR_1h: `7f` (`86%`, `$+5.3`); CREV_1h_495: `9f` (`56%`, `$+13.4`) |
| `$200` | FULL | `L500` | **Solo MultiHorizon15m (C1)** | 208 (208) | `$656.45` | **`$+456.45`** | `+228.2%` | `+19.7%` | `$+122.06` | 65.9% | `16.8%` | `0.0% / 11.9%` | 0 | MH15m_C1: `208f` (`66%`, `$+456.5`) |
| `$200` | FULL | `L500` | **Solo MultiHorizon15m-Sc2 (D2)** | 264 (208) | `$900.55` | **`$+700.55`** | `+350.3%` | `+22.0%` | `$+187.33` | 65.9% | `18.6%` | `1.2% / 11.9%` | 0 | MH15m_D2: `264f` (`66%`, `$+700.5`) |
| `$200` | FULL | `L500` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 256 (256) | `$723.01` | **`$+523.01`** | `+261.5%` | `+20.0%` | `$+139.08` | 66.8% | `16.5%` | `0.8% / 11.4%` | 0 | MH15m_C1: `205f` (`66%`, `$+481.2`); HAR_MR_1h: `31f` (`77%`, `$+6.5`); CREV_1h_495: `20f` (`60%`, `$+35.3`) |
| `$200` | FULL | `L1500` | **Solo MultiHorizon15m (C1)** | 200 (200) | `$565.61` | **`$+365.61`** | `+182.8%` | `+18.7%` | `$+97.77` | 66.0% | `17.6%` | `0.0% / 11.9%` | 0 | MH15m_C1: `200f` (`66%`, `$+365.6`) |
| `$200` | FULL | `L1500` | **Solo MultiHorizon15m-Sc2 (D2)** | 253 (200) | `$725.28` | **`$+525.28`** | `+262.6%` | `+19.0%` | `$+140.46` | 66.0% | `18.1%` | `1.2% / 11.9%` | 0 | MH15m_D2: `253f` (`66%`, `$+525.3`) |
| `$200` | FULL | `L1500` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 248 (248) | `$654.52` | **`$+454.52`** | `+227.3%` | `+20.0%` | `$+120.87` | 66.9% | `17.7%` | `0.8% / 11.1%` | 0 | MH15m_C1: `197f` (`66%`, `$+413.5`); HAR_MR_1h: `31f` (`77%`, `$+6.0`); CREV_1h_495: `20f` (`60%`, `$+35.1`) |
| `$200` | FULL | `L3000` | **Solo MultiHorizon15m (C1)** | 201 (201) | `$542.33` | **`$+342.33`** | `+171.2%` | `+17.7%` | `$+91.54` | 65.7% | `19.5%` | `0.0% / 11.7%` | 0 | MH15m_C1: `201f` (`66%`, `$+342.3`) |
| `$200` | FULL | `L3000` | **Solo MultiHorizon15m-Sc2 (D2)** | 255 (201) | `$657.83` | **`$+457.83`** | `+228.9%` | `+16.8%` | `$+122.43` | 65.7% | `19.6%` | `1.2% / 12.3%` | 0 | MH15m_D2: `255f` (`66%`, `$+457.8`) |
| `$200` | FULL | `L3000` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 250 (250) | `$632.94` | **`$+432.94`** | `+216.5%` | `+19.0%` | `$+115.13` | 66.8% | `19.7%` | `0.8% / 11.2%` | 0 | MH15m_C1: `199f` (`66%`, `$+391.3`); HAR_MR_1h: `31f` (`77%`, `$+6.6`); CREV_1h_495: `20f` (`60%`, `$+35.0`) |
| `$200` | OOS | `L1500` | **Solo MultiHorizon15m (C1)** | 73 (73) | `$249.48` | **`$+49.48`** | `+24.7%` | `+11.3%` | `$+35.71` | 61.6% | `10.0%` | `0.0% / 12.1%` | 0 | MH15m_C1: `73f` (`62%`, `$+49.5`) |
| `$200` | OOS | `L1500` | **Solo MultiHorizon15m-Sc2 (D2)** | 100 (73) | `$244.87` | **`$+44.87`** | `+22.4%` | `+8.4%` | `$+32.39` | 61.6% | `17.1%` | `0.8% / 12.1%` | 0 | MH15m_D2: `100f` (`62%`, `$+44.9`) |
| `$200` | OOS | `L1500` | **Focused 15m+1h (C1 + HAR1h + CREV1h)** | 87 (87) | `$274.47` | **`$+74.47`** | `+37.2%` | `+14.8%` | `$+50.70` | 62.1% | `9.6%` | `0.5% / 14.0%` | 0 | MH15m_C1: `71f` (`61%`, `$+55.8`); HAR_MR_1h: `7f` (`86%`, `$+5.3`); CREV_1h_495: `9f` (`56%`, `$+13.4`) |
