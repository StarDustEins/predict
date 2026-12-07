# Live GCP BTC 15m & 1h Execution Forensics, Microstructure Audit & Wave-2 Architecture Blueprint

**Audit Date:** 2026-12-07  
**Database Audited (Read-Only):** `gcp_live.db` (`window_results=328`, `fills=460`, `order_events=2,070`, `market_tape=44,752`, `capital_events=117`)  
**Reproducible Script:** [`scripts/audit_15m_1h_live_forensics.py`](../../scripts/audit_15m_1h_live_forensics.py) (`uv run python scripts/audit_15m_1h_live_forensics.py`)  
**Codebase Audited (Read-Only):** `src/poly_mm/{pure_mm,strategy,config,service,node,sniper_state_machine,mtf_trend,pricing,sizing,merge_worker}.py` and `config/research/{btc_15m_pure_poly_live,btc_1h_pure_poly_canary,btc_5m_pure_taker_canary,btc_15m_mtf_sniper_live_v2,btc_1h_mtf_sniper_live_v2,live_service_btc_multi}.json`.

---

## Executive Summary

1. **15m and 1h CLOB Latency is 5×–20× Faster than 5m (Even Inside the Same Process!):**
   - **BTC 15m** `ACCEPTED` p50 = **74.0 ms** (min 37 ms, p90 192.4 ms), `CANCELED` p50 = **73.0 ms**; **BTC 1h** `ACCEPTED` p50 = **48.0 ms** (min 36 ms, max 99 ms), `CANCELED` p50 = **45.0 ms**.
   - Contrast with **BTC 5m**: legacy `POLY-MM-BTC5M` `ACCEPTED` p50 = **981.5 ms** (p90 2,544 ms), `CANCELED` p50 = **857.0 ms**; even zero-Binance `POLY-PURE-BTC5M` running **concurrently in the exact same Python process (`>= 09:35 BJ`)** had `ACCEPTED` p50 = **413.0 ms** vs **99.0 ms** on `Pure-15m` and **48.0 ms** on `Pure-1h`.
   - **0.0% Post-Only rejections**, **0.0% FAK rejections**, **0.0% `CANCEL_QUEUED` races**, and **0.0% `adverse_inflight` fills** across ALL live `Pure-15m` (11 fills) and `Pure-1h` (4 fills) executions! Passive Maker quoting on 15m/1h does **not** suffer the 5m adverse-in-flight death spiral (`67.6%` on `POLY-MM-BTC5M`).

2. **Live `Pure-15m` & `Pure-1h` Production Results vs `Sniper`:**
   - **`POLY-PURE-BTC15M`:** **7 settled windows — 5 traded, 2 flat, 5W/0L (100% WR), `+$6.70` net PnL, `$0.00` fees** (4 `TP_LOCK`, 1 hold-to-expiry). Both flat windows (`0x0142d4804c`, `0x0178ce3282`) were violent whipsaws where `min_lead_hold_sec=15.0` directly prevented a loss.
   - **`POLY-PURE-BTC60M`:** **2 settled windows — 2 traded, 0 flat, 2W/0L (100% WR), `+$1.45` net PnL, `$0.00` fees** (2/2 `TP_LOCK`).
   - **`POLY-SNIPER-BTC15M`:** **33 windows — 4 traded, 29 flat (87.9% flat), 3W/1L, `+$0.61` net PnL**. Went 28 consecutive flat windows after 02:15 BJ; all 11 late-window Maker orders (`06:27–09:14 BJ`) were unfillable fantasy bids capped at `0.88–0.90` into `0.97–0.994` books.
   - **`POLY-SNIPER-BTC60M`:** **8 windows — 1 traded, 7 flat (87.5% flat), 0W/1L, `-$1.80` net PnL**. Paralyzed by `min_sigma_1m_bps=18.0` (vs `11.4–11.9 bp` market-implied vol), crushing `p_fair` toward 0.50 on `92.9%` of ticks.

3. **Live Microstructure & Counterfactual Alpha Findings (30 settled 15m tape windows, 8 settled 1h tape windows):**
   - **Tight 15m/1h books, rare desync:** Median spread is **1¢** across all `tau` and odds bands (`>4¢` spread occurs in `<0.4%` of ticks during `tau >= 120s` on 15m and `<0.6%` during `tau >= 600s` on 1h). Complement desync `|up_bid + dn_ask - 1| >= 0.015` occurs on only **0.36%** (15m) and **0.49%** (1h) of ticks.
   - **Strike physics differ between 15m and 1h:** Live `t_rel < 1s` tape proves BTC 15m prices a **60s TWAP open** (e.g. `0x01ff0c06ab`: `+15.1 bp` above 60s TWAP at `t=0.007s` → `mid_up=0.660`), whereas BTC 1h prices **exact spot-at-open** (e.g. `0x01b60adc67`: `+7.3 bp` above 60s TWAP at `t=0.106s` → `mid_up=0.505`). Setting `twap_window_sec=60.0` on 1h introduced a systematic strike bias.
   - **Calibrated Binance-vs-Polymarket mispricing (clean-anchor 15m, 22w):** True `|TWAP-BS(11.1bp) - mid_up|` median is **2.1–2.2¢** (not the 6–14¢ artifact from Sniper's inflated vol), with Brier score `0.1173` vs market `0.1235` and realized edge `+10.4¢/window` (`11/20` windows positive) when `|diff| >= 3¢`; episodes persist `p50=2.0s`, `p90=28.1s`. **However, mid-window restarts corrupt in-memory `spot_open`** (`+36.2 bp` jump on 1h `0x01f96c2723`, `+34.7 bp` jump on 15m `0x01c30ba381`).
   - **Where `Pure-15m` & `Pure-1h` leave money on the table:** On 30 settled 15m tape windows, extending `entry_cutoff_sec` from `120s → 60s` lifts PnL **+46.4%** (`+$8.27 → +$12.11`, `21W/3L`, `87.5% WR`), while **Hybrid Maker (`[0.70, 0.86]`) + Capped-FAK Taker (`[0.86, 0.96]`, `cutoff=60s`)** reaches **93.3% coverage (`28/30`)**, `25W/3L (89.3%)`, `+$11.37` (and pure `taker_fak [0.85, 0.96]` hit `22W/0L = 100% WR, +$11.37`). On 1h (where `taker_fee_theta=0.01`, 5× cheaper than 15m!), `off=1` missed 2 clean winners (`-$1.60` vs `off=0: -$0.35` and Hybrid `-$0.02`).

4. **Seven Production Bugs & Safety Risks Discovered (2 P0, 3 P1, 2 P2):**
   - **P0 #1 (`config/research/*pure*.json`):** Missing `min_merge_shares` (defaults to `10.0` vs 5–8 share clips) caused **0% merge rate (`merged_shares=0`) across all 6 live `Pure-15m`/`Pure-1h` `TP_LOCK` wins**, stranding capital until 300s redeem polling.
   - **P0 #2 (`pure_mm.py:313, 323, 436`):** Partial fill on `0x011d0df93e` (6/8 shares) set `last_add_ns`, triggering `add_cooldown` **6 ms later** and canceling the remaining 2.0 shares into an unfillable sub-5-share stub.
   - **P1 #3 (`pure_mm.py:274-286`):** Zero-hysteresis `TP_LOCK` `hedge_condition_cleared` caused **9 cancel-replace cycles in seconds** on `Pure-1h` (`0x01b14f9ac7`) and 3 on `Pure-15m` when opposite bid flickered `0.04 ↔ 0.05`.
   - **P1 #4 (`strategy.py:2324, 2457`):** `on_order_rejected()` never invokes `ctx.sm.on_order_rejected()`, making `PurePolyStateMachine` backoff dead code and imposing a flat 2,000 ms backoff on `BUILD` FAK `no_match`.
   - **P1 #5 (`sizing.py:202`, `strategy.py:669`):** `compute_dynamic_sizing` ignores `pure_poly` SL overrides (over-reserves hedge cash even when `sl_enabled=False`) and uses frozen `default_sigma_1m_bps=22.0` on zero-Binance runs.

---

## 1. Horizon-Specific Live CLOB Latency & Execution Quality (`order_events` & `fills`)

### 1.1 Latency Percentiles by Horizon (BTC 5m vs 15m vs 1h)

| Horizon | Event Type | `n` | Min (ms) | p50 (ms) | p90 (ms) | p95 (ms) | Max (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTC 5m** | `ACCEPTED` | 334 | 59.0 | **960.0** | 2,493.5 | 3,378.9 | 5,958.0 |
| **BTC 5m** | `CANCELED` | 287 | 44.0 | **845.0** | 3,159.2 | 3,566.4 | 5,971.0 |
| **BTC 5m** | `FILLED` | 58 | 219.0 | 1,268.0 | 4,889.0 | 5,877.2 | 9,656.0 |
| **BTC 5m** | `REJECTED` | 224 | 45.0 | 237.5 | 501.1 | 1,201.8 | 4,067.0 |
| **BTC 15m** | `ACCEPTED` | 27 | 37.0 | **74.0** | 192.4 | 365.9 | 569.0 |
| **BTC 15m** | `CANCELED` | 19 | 42.0 | **73.0** | 953.2 | 1,141.3 | 1,999.0 |
| **BTC 15m** | `FILLED` | 11 | 685.0 | 3,508.0 | 10,390.0 | 13,930.0 | 17,470.0 |
| **BTC 15m** | `REJECTED` | 0 | — | — | — | — | — |
| **BTC 1h** | `ACCEPTED` | 13 | 36.0 | **48.0** | 89.0 | 95.4 | 99.0 |
| **BTC 1h** | `CANCELED` | 9 | 39.0 | **45.0** | 314.6 | 621.8 | 929.0 |
| **BTC 1h** | `FILLED` | 4 | 3,016.0 | 12,568.5 | 35,990.7 | 39,187.4 | 42,384.0 |
| **BTC 1h** | `REJECTED` | 0 | — | — | — | — | — |

### 1.2 Strategy Breakdown & Same-Process Concurrent Natural Experiment (`>= 09:35 BJ`)

From `09:35` to `11:17 BJ`, `POLY-PURE-BTC5M`, `POLY-PURE-BTC15M`, and `POLY-PURE-BTC60M` ran **simultaneously inside the exact same zero-Binance `MultiStrategyRuntime` process on the same GCP VM** — eliminating event-loop congestion and Binance feed overhead as confounders:

| Strategy (Horizon) | Period | Event | `n` | Min | p50 (ms) | p90 (ms) | p95 (ms) | Max (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `POLY-MM-BTC5M` (5m) | 01:11–09:35 | `ACCEPTED` | 320 | 59.0 | **981.5** | 2,544.2 | 3,468.7 | 5,958.0 |
| `POLY-MM-BTC5M` (5m) | 01:11–09:35 | `CANCELED` | 285 | 44.0 | **857.0** | 3,162.8 | 3,568.6 | 5,971.0 |
| `POLY-PURE-BTC5M` (5m) | **10:22–11:17** | `ACCEPTED` (all) | 14 | 89.0 | **413.0** | 780.2 | 887.3 | 1,005.0 |
| `POLY-PURE-BTC5M` (5m) | **10:22–11:17** | `ACCEPTED` (`BUILD` FAK) | 7 | 275.0 | **422.0** | 808.8 | — | 1,005.0 |
| `POLY-PURE-BTC5M` (5m) | **10:22–11:17** | `CANCELED` | 2 | 268.0 | **313.5** | 349.9 | 354.4 | 359.0 |
| `POLY-PURE-BTC15M` (15m) | **09:37–11:10** | `ACCEPTED` | 16 | 37.0 | **99.0** | 203.0 | 295.2 | 413.0 |
| `POLY-PURE-BTC15M` (15m) | **09:37–11:10** | `CANCELED` | 8 | 42.0 | **102.0** | 185.4 | 191.7 | 198.0 |
| `POLY-SNIPER-BTC15M` (15m) | 06:27–09:14 | `ACCEPTED` | 11 | 43.0 | **55.0** | 141.0 | 355.0 | 569.0 |
| `POLY-SNIPER-BTC15M` (15m) | 06:27–09:14 | `CANCELED` | 11 | 43.0 | **47.0** | 1,046.0 | 1,522.5 | 1,999.0 |
| `POLY-PURE-BTC60M` (1h) | **09:51–10:44** | `ACCEPTED` | 13 | 36.0 | **48.0** | 89.0 | 95.4 | 99.0 |
| `POLY-PURE-BTC60M` (1h) | **09:51–10:44** | `CANCELED` | 9 | 39.0 | **45.0** | 314.6 | 621.8 | 929.0 |

**Key Latency Takeaway:** Polymarket's CLOB matching engine / per-market order queue is **4×–8.6× faster on 15m/1h (`45–102 ms` p50)** than on 5m (`313–422 ms` p50 even without Binance, and `857–982 ms` under Binance-coupled order churn). The 5m adverse-selection law ("passive Maker cannot survive 1,000 ms cancel RTT") does **not** generalize to 15m or 1h, where cancel RTT is sub-100 ms and passive queue fill latency is `3.5s` (15m) / `12.6s` (1h).

### 1.3 Execution Quality: Rejections, `adverse_inflight`, and Taker Slippage

| Horizon | Strategy | `SUBMIT_M` | `SUBMIT_T` | Post-Only Rej (%) | FAK Rej (%) | `CANCEL_QUEUED` | Fills (M/T) | `adverse_inflight` (All / `BUILD`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5m | `<legacy>` | — | — | — | — | — | 376 (340/36) | 122 (**32.5%** / **48.2%**) |
| 5m | `POLY-MM-BTC5M` | 335 | 210 | 21 (**6.27%**) | 203 (**96.67%**) | 146 | 46 (39/7) | 25 (**54.4%** / **67.6%**) |
| 5m | `POLY-PURE-BTC5M` | 7 | 7 | 0 (**0.0%**) | 0 (**0.0%**) | 2 | 13 (6/7) | 2 (15.4% TP / **0.0%** BUILD) |
| **15m** | **`POLY-PURE-BTC15M`** | **16** | **0** | **0 (0.0%)** | **0 (0.0%)** | **0** | **11 (11/0)** | **0 (0.0% / 0.0%)** |
| **15m** | **`POLY-SNIPER-BTC15M`** | **11** | **0** | **0 (0.0%)** | **0 (0.0%)** | **0** | **6 (4/2)** | **1 (16.7% TP / 0.0% BUILD)** |
| **15m** | `<legacy>` | — | — | — | — | — | 2 (2/0) | 0 (0.0% / 0.0%) |
| **1h** | **`POLY-PURE-BTC60M`** | **13** | **0** | **0 (0.0%)** | **0 (0.0%)** | **0** | **4 (4/0)** | **0 (0.0% / 0.0%)** |
| **1h** | **`POLY-SNIPER-BTC60M`** | **0** | **0** | **0 (0.0%)** | **0 (0.0%)** | **0** | **1 (1/0)** | **0 (0.0% / 0.0%)** |
| **1h** | `<legacy>` | — | — | — | — | — | 1 (1/0) | 0 (0.0% / 0.0%) |

- **FAK Taker Slippage Audit:** Across all 14 live FAK fills logged in `order_events` (7 `HARD_SL` on `POLY-MM-BTC5M`, 7 `BUILD` on `POLY-PURE-BTC5M`), **11/14 filled at exact L1 ask (`0.00¢` slip)**, **2/14 received price improvement (`-0.28¢`, `-0.96¢`)**, and only **1/14 slipped `+1.00¢`** (`0.92` vs `0.91` ask). The 2 `POLY-SNIPER-BTC15M` Taker `BUILD` fills (`01:12`, `02:12 BJ`, pre-`order_events` logging) filled cleanly at `0.64` (fee `$0.0576`) and `0.84` (fee `$0.0336`) and both won.

---

## 2. Window-by-Window Autopsy of Live BTC 15m (`n=45`) & 1h (`n=12`) Settlements

### 2.1 Strategy Rollup

| Horizon | Strategy | Windows | Traded | Flat (%) | W/L | Win Rate | `TP_LOCK` | Hold Exp | Merged (`>0`) | Net PnL | Fees |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **15m** | `POLY-PURE-BTC15M` | 7 | 5 | 2 (28.6%) | **5 / 0** | **100.0%** | 4 | 1 | **0** ⚠️ | **`+$6.70`** | `$0.0000` |
| **15m** | `POLY-SNIPER-BTC15M` | 33 | 4 | 29 (87.9%) | 3 / 1 | 75.0% | 2 | 2 | 2 | `+$0.61` | `$0.0912` |
| **15m** | `<legacy>` (00:00–01:00) | 5 | 2 | 3 (60.0%) | 1 / 1 | 50.0% | 0 | 2 | 0 | `-$1.40` | `$0.0000` |
| **15m** | **All 15m Total** | **45** | **11** | **34 (75.6%)** | **9 / 2** | **81.8%** | **6** | **5** | **2** | **`+$5.91`** | `$0.0912` |
| **1h** | `POLY-PURE-BTC60M` | 2 | 2 | 0 (0.0%) | **2 / 0** | **100.0%** | 2 | 0 | **0** ⚠️ | **`+$1.45`** | `$0.0000` |
| **1h** | `POLY-SNIPER-BTC60M` | 8 | 1 | 7 (87.5%) | 0 / 1 | 0.0% | 0 | 1 | 0 | `-$1.80` | `$0.0000` |
| **1h** | `<legacy>` (00:00–01:00) | 2 | 1 | 1 (50.0%) | 1 / 0 | 100.0% | 0 | 1 | 0 | `+$1.65` | `$0.0000` |
| **1h** | **All 1h Total** | **12** | **4** | **8 (66.7%)** | **3 / 1** | **75.0%** | **2** | **2** | **0** | **`+$1.30`** | `$0.0000` |

### 2.2 Complete Autopsy: `POLY-PURE-BTC15M` (7 Windows, 09:30–11:15 BJ)

| Settled (BJ) | Window CID | Winner | Side | Entry Px | Liq | `t_rel` / `tau` | Shares (Up/Dn) | Exit | Merged | Net PnL | Forensic Diagnosis |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :--- |
| 09:45:09 | `0x01613be334` | Up | Up | `0.85` | M | `473.4s / 426.6s` | 6.997 / 0.0 | HOLD | 0 | `+$1.05` | **Passive chase:** `off=1` bid `0.74`→`0.79`→`0.85` (+10¢ chase cost `-$0.70`); partial fills `6.16+0.837`. |
| 10:00:09 | `0x01100cf051` | Up | Up | `0.73` | M | `394.6s / 505.4s` | 7.0 / 6.992 | `TP_LOCK` (`0.04`) | **0** | `+$1.61` | Clean dip fill at `0.73` (17.5s rest); 1 `TP_LOCK` flicker cancel; **unmerged (`7 < 10`)**. |
| 10:15:09 | `0x01773ef6f8` | Up | Up | `0.76` | M | `365.8s / 534.2s` | 8.0 / 8.0 | `TP_LOCK` (`0.04`) | **0** | `+$1.60` | Immediate open fill at `t=366s`; 1 `TP_LOCK` flicker cancel; **unmerged (`8 < 10`)**. |
| 10:30:09 | `0x0142d4804c` | Up | — | — | — | — | 0 / 0 | FLAT | 0 | `$0.00` | **Chop saved by `hold=15s`:** `up` hit `0.74` for 9.2s, `dn` hit `0.72` for 6.1s; broke Up only at `t=850s`. |
| 10:45:09 | `0x0178ce3282` | Down | — | — | — | — | 0 / 0 | FLAT | 0 | `$0.00` | **Trap saved + late miss:** `up` spiked `0.78` for 7.1s (saved by `hold=15s`!); `dn` broke `0.84` at `t=839s` (cut off by `cutoff=120s`). |
| 11:00:09 | `0x015fc585cb` | Up | Up | `0.76` | M | `363.5s / 536.5s` | 8.0 / 8.0 | `TP_LOCK` (`0.04`) | **0** | `+$1.60` | Textbook 0-cancel execution: BUILD `0.76` (3.5s), `TP_LOCK` `0.04` (3.3s); **unmerged (`8 < 10`)**. |
| 11:15:09 | `0x011d0df93e` | Down | Down | `0.82` | M | `455.6s / 444.4s` | 6.0 / 6.0 | `TP_LOCK` (`0.04`) | **0** | `+$0.84` | **Double bug:** `off=1` chased `0.69`→`0.77`→`0.82` (+13¢), then 6/8 partial fill triggered **`add_cooldown` self-cancel 6 ms later** (lost 2 shares = `-$0.28`) + 1 `TP_LOCK` flicker cancel. |

### 2.3 Complete Autopsy: `POLY-PURE-BTC60M` (2 Windows, 09:00–11:00 BJ)

| Settled (BJ) | Window CID | Winner | Side | Entry Px | Liq | `t_rel` / `tau` | Shares (Up/Dn) | Exit | Merged | Net PnL | Forensic Diagnosis |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :--- |
| 10:00:09 | `0x01b60adc67` | Up | Up | `0.80` | M | `3092.5s / 507.5s` | 5.0 / 5.0 | `TP_LOCK` (`0.04`) | **0** | `+$0.80` | Clean 0-cancel execution (4.1s BUILD, 3.0s `TP_LOCK`); **unmerged (`5 < 10`)**. |
| 11:00:09 | `0x01b14f9ac7` | Up | Up | `0.83` | M | `1461.4s / 2138.6s` | 5.0 / 5.0 | `TP_LOCK` (`0.04`) | **0** | `+$0.65` | Clean BUILD (21.1s rest), then **9 `TP_LOCK` `hedge_condition_cleared` cancel-replace cycles** on `0.04 ↔ 0.05` flicker; **unmerged (`5 < 10`)**. |

### 2.4 Autopsy of `POLY-SNIPER-BTC15M` (33w), `POLY-SNIPER-BTC60M` (8w), and Legacy `''` (7w)

| Settled (BJ) | Horizon | Strategy | CID | Winner | Side | Entry Px | Liq | Exit | Spot Ret | Net PnL | Forensic Diagnosis |
| :--- | :---: | :--- | :--- | :---: | :---: | ---: | :---: | :---: | ---: | ---: | :--- |
| 00:45:08 | 15m | `<legacy>` | `0x01c1fe45a8` | Down | Up | `0.55` | M | HOLD | `-9.7 bp` | `-$2.75` | Coin-flip 0.55 entry without conviction gate; held to zero. |
| 01:00:08 | 15m | `<legacy>` | `0x01a69249e4` | Down | Down | `0.73` | M | HOLD | `-3.8 bp` | `+$1.35` | Held Down `0.73` to expiry. |
| 01:15:07 | 15m | `SNIPER-15M` | `0x0166d8b71e` | Down | Down | `0.64` | T | HOLD | `-11.9 bp` | `+$1.74` | Taker fill (`fee=$0.0576`), redeemed (`+$5.00`). |
| 01:30:07 | 15m | `SNIPER-15M` | `0x01fde61255` | Down | Down | `0.93` | M | `TP_LOCK` (`0.02`) | `-14.6 bp` | `+$0.25` | Merged `5.0` sh (`min_merge_shares=1.0` worked here!). |
| 01:45:07 | 15m | `SNIPER-15M` | `0x0183f43d28` | Down | Up | `0.41` | M | HOLD | `-37.7 bp` | `-$2.05` | **Track-A dip knife-catch** at `0.41` into a `-37.7 bp` selloff; no SL (`sniper_enable_stop_loss=false`). |
| 02:15:07 | 15m | `SNIPER-15M` | `0x011ab16265` | Down | Down | `0.84` | T | `TP_LOCK` (`0.02`) | `-16.6 bp` | `+$0.67` | Taker (`fee=$0.0336`) + Maker `TP_LOCK`, merged `5.0` sh. |
| 02:30–09:30 | 15m | `SNIPER-15M` | *(28 windows)* | 13U/15D | — | — | — | **28 FLAT** | up to `±101 bp` | `$0.00` | **Massive missed alpha:** 13 flat windows moved `>=25 bp` (8 moved `>=40 bp`: `0x01ff0c06ab +101.3bp`, `0x013917bcf9 -101.3bp`, `0x016c703a14 +91.0bp`, `0x01788be3ac -80.7bp`). On 5 windows (`06:30, 06:45, 07:00, 08:30, 09:15`), Sniper submitted 11 Maker bids capped at `0.88–0.90` into `0.97–0.994` books and canceled 11/11 via `spot_shock_com` / `requote`! |
| 01:00:08 | 1h | `<legacy>` | `0x013ecde134` | Up | Up | `0.67` | M | HOLD | `+71.4 bp` | `+$1.65` | Clean trend winner. |
| 02:00:07 | 1h | `SNIPER-60M` | `0x01e9b0ce2a` | Down | Up | `0.36` | M | HOLD | `-77.7 bp` | `-$1.80` | **Track-A dip knife-catch** at `0.36` into `-77.7 bp` crash, no SL. |
| 03:00–09:00 | 1h | `SNIPER-60M` | *(7 windows)* | 4U/3D | — | — | — | **7 FLAT** | up to `-151.9 bp` | `$0.00` | **Total paralysis (0 orders submitted):** `min_sigma_1m_bps=18.0` crushed `p_fair` below market mid on `92.9%` of ticks, missing `-151.9 bp`, `+135.0 bp`, `+118.6 bp`, `-53.8 bp` clean hourly trends. |

---

## 3. Live `market_tape` Microstructure: BTC 15m (`32w`, `13,654` rows) & BTC 1h (`9w`, `7,754` rows)

### 3.1 Spread Distribution by Remaining Time (`tau`) and Favorite Odds

**BTC 15m (`13,654` rows across `32` distinct windows):**

| By `tau` | `n` | p50 | p90 | p95 | `> 4¢` | By Favorite Odds | `n` | p50 | p90 | p95 | `> 4¢` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `600–900s` | 5,206 | `0.010` | `0.010` | `0.020` | 0.12% | `0.50–0.60` | 3,321 | `0.010` | `0.020` | `0.020` | 0.84% |
| `300–600s` | 5,139 | `0.010` | `0.010` | `0.020` | 0.27% | `0.60–0.70` | 2,559 | `0.010` | `0.020` | `0.020` | 0.74% |
| `120–300s` | 2,589 | `0.010` | `0.020` | `0.020` | 0.39% | `0.70–0.80` | 2,293 | `0.010` | `0.020` | `0.020` | 0.31% |
| `60–120s` | 596 | `0.010` | `0.030` | `0.040` | 4.19% | `0.80–0.90` | 2,611 | `0.010` | `0.010` | `0.020` | 0.23% |
| `0–60s` | 124 | `0.010` | `0.020` | `0.040` | 4.03% | `0.90–0.95` | 1,071 | `0.010` | `0.010` | `0.010` | **0.00%** |
| — | — | — | — | — | — | `0.95–1.00` | 1,799 | `0.010` | `0.010` | `0.010` | **0.00%** |

**BTC 1h (`7,754` rows across `9` distinct windows):**

| By `tau` | `n` | p50 | p90 | p95 | `> 4¢` | By Favorite Odds | `n` | p50 | p90 | p95 | `> 4¢` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `2400–3600s` | 3,169 | `0.010` | `0.020` | `0.020` | 0.03% | `0.50–0.60` | 1,727 | `0.020` | `0.030` | `0.030` | 0.81% |
| `1200–2400s` | 2,428 | `0.010` | `0.020` | `0.020` | 0.08% | `0.60–0.70` | 1,628 | `0.010` | `0.020` | `0.030` | 0.43% |
| `600–1200s` | 1,464 | `0.010` | `0.030` | `0.030` | 0.61% | `0.70–0.80` | 1,475 | `0.010` | `0.020` | `0.020` | 0.27% |
| `300–600s` | 530 | `0.010` | `0.030` | `0.030` | 2.08% | `0.80–0.90` | 1,513 | `0.010` | `0.020` | `0.020` | 0.07% |
| `0–300s` | 163 | `0.010` | `0.030` | `0.039` | 1.84% | `0.90–0.95` | 722 | `0.010` | `0.020` | `0.020` | **0.00%** |
| — | — | — | — | — | — | `0.95–1.00` | 689 | `0.010` | `0.010` | `0.020` | **0.00%** |

- **Complement Desync `|up_bid + dn_ask - 1|`:**
  - **BTC 15m:** `>= 1.5¢` on **49 / 13,654 (0.36%)**, p95 = `0.000`, p99 = `0.010`, max = `0.050`.
  - **BTC 1h:** `>= 1.5¢` on **38 / 7,754 (0.49%)**, p95 = `0.010`, p99 = `0.010`, max = `0.050`.
  - Enabling `reject_complement_desync=True` on 15m/1h costs `<0.5%` of ticks while blocking stale-book anomalies.
- **High-Confidence Tail Liquidity (`[0.90, 0.96]`):** Spread is **1¢ at p95** on 15m (`0.00% > 4¢`) and **1–2¢** on 1h (`0.00% > 4¢`), confirming that Capped-FAK Taker entries in `[0.86, 0.96]` face near-zero spread cost.

### 3.2 Live Polymarket-vs-Binance Lag, Volatility Calibration & Strike-Mechanics Discovery

Auditing the `btc_mid` + `spot_open` + `p_fair_up` tape (`8,834` 15m rows / `3,519` 1h rows) uncovered **three critical model/operational distortions** that must be separated from genuine market lag:

1. **Vol Inflation Artifact in Logged `p_fair_up`:**
   - On **15m**, `Sniper`'s logged `p_fair_up` used an effective sigma **1.238×** higher than recorded `sigma_1m_bps` (`p50=11.64 bp` vs market-implied **`11.10 bp`**), compressing `p_fair_up` toward 0.50 on **93.4%** of ticks (`Brier=0.1336`, worse than market `0.1235`).
   - On **1h**, `min_sigma_1m_bps=18.0` floored `sigma_1m_bps` at **`18.00 bp`** vs market-implied **`11.92 bp`** (+51% inflated!), compressing `p_fair_up` toward 0.50 on **92.9%** of ticks (`Brier=0.1687` vs market `0.1489`).
2. **Mid-Window Restart Anchor Corruption:**
   - In-memory `spot_open` jumped mid-window whenever the service restarted: **1h `0x01f96c2723`** had **3 distinct `spot_open` values** (`46666.2 → 46835.0`, `+36.2 bp`); **15m `0x01c30ba381`** jumped `46672.9 → 46835.0` (`+34.7 bp`); **15m `0x01423a8659`** jumped `46661.3 → 46666.2`; and `0x015e6a0d31` / `0x01e4b36404` registered `738s` / `2,538s` late.
3. **15m vs 1h Settlement Strike Physics (`t_rel < 1s` Proof):**
   - **15m** settles on 60s TWAP: at `t=0.007s` (`0x01ff0c06ab`), spot was `+15.1 bp` above 60s pre-open TWAP and Polymarket opened at `mid_up=0.660` (similarly `0x014b1d3fb5`: `+8.9 bp → 0.600`, `0x011091d6eb`: `+12.3 bp → 0.578`).
   - **1h** settles on exact candle open (`t=0` spot): at `t=0.106s` (`0x01b60adc67`), spot was `+7.3 bp` above 60s TWAP yet Polymarket opened at `mid_up=0.505` (`0x01f96c2723`: `+3.6 bp → 0.497`; `0x012ad6f2d4`: `-3.0 bp → 0.510`).

**Calibrated Mispricing (`p_bs_cal - mid_up`) on Clean-Anchor Windows Only (`15m`: 22w, `TWAP-BS @ 11.1bp`; `1h`: 5w, `Spot-BS @ 11.4bp`):**

| Horizon | Bucket (`tau` or `|ret_bps|`) | `n` | Mean | `|diff|` p50 | `|diff|` p90 | `|diff|` p95 | `>= 3¢` | `>= 5¢` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **15m** | `tau 600–900s` | 3,135 | `-0.0047` | `0.0222` | `0.0672` | `0.0832` | 40.1% | 20.0% |
| **15m** | `tau 300–600s` | 2,946 | `-0.0066` | `0.0224` | `0.0671` | `0.0829` | 39.5% | 21.3% |
| **15m** | `tau 120–300s` | 1,543 | `-0.0033` | `0.0207` | `0.0633` | `0.0733` | 39.1% | 19.6% |
| **15m** | `tau 60–120s` | 375 | `+0.0038` | `0.0129` | `0.0875` | `0.1107` | 34.4% | 24.3% |
| **15m** | `tau 0–60s` | 30 | `+0.0479` | `0.0436` | `0.1390` | `0.1638` | 53.3% | 43.3% |
| **15m** | `|ret| 0–5 bp` | 1,000 | `-0.0019` | `0.0169` | `0.0464` | `0.0673` | 24.7% | 9.0% |
| **15m** | `|ret| 15–30 bp` | 2,598 | `-0.0005` | `0.0284` | `0.0616` | `0.0706` | 47.8% | 22.7% |
| **15m** | `|ret| 30–60 bp` | 2,251 | `-0.0093` | `0.0183` | `0.0838` | `0.0951` | 36.5% | 23.1% |
| **1h** | `tau 2400–3600s` | 1,136 | `+0.0186` | `0.0208` | `0.0595` | `0.0666` | 39.1% | 20.4% |
| **1h** | `tau 1200–2400s` | 1,062 | `+0.0280` | `0.0304` | `0.0717` | `0.0797` | 50.6% | 27.9% |
| **1h** | `tau 600–1200s` | 369 | `+0.0334` | `0.0217` | `0.0920` | `0.0980` | 35.0% | 29.3% |
| **1h** | `tau 300–600s` | 114 | `+0.0415` | `0.0491` | `0.0853` | `0.0901` | 60.5% | 50.0% |
| **1h** | `|ret| 30–60 bp` | 1,020 | `+0.0313` | `0.0327` | `0.0853` | `0.0944` | 53.4% | 31.2% |

- **Mispricing Persistence & Realized Edge (Clean-Anchor):**
  - **BTC 15m (22w clean, 20 settled):** `TWAP-BS(11.1bp)` **beats Polymarket mid on Brier score (`0.1173` vs `0.1235`)**. When `|diff| >= 3¢`, realized directional edge `sign(p_bs - mid) * (y - mid)` is **`+13.76¢/tick`** (`n=3,045`) and **`+10.40¢/window`** (`11/20` windows positive). Mispricing episodes persist **`p50=2.0s` / `p90=28.1s`** (`>=3¢`, 442 episodes) and **`p50=2.0s` / `p90=18.8s`** (`>=5¢`, 317 episodes) — long enough to be traded with **zero sub-second HFT latency race** on 15m's 74 ms CLOB!
  - **BTC 1h (5w clean, 4 settled):** Sample is too small (`n=4` settled) and includes a sharp reversal (`0x01808986a6`, Up `0.92` → Down `0.98`); `market_mid` Brier `0.1489` beats `spot_bs` `0.1622` (`mean +2.5¢` residual strike bias from 60s TWAP open). Do **not** deploy a Binance spot gate on 1h unless Wave-1 proves significance on official Binance 1h candle opens.

### 3.3 Counterfactual Replay of `Pure-15m` & `Pure-1h` on Settled Live Tape

Replaying the exact production `PurePolyStateMachine` across all **30 settled live 15m tape windows** (8 sh/clip, strict Maker fill `ask <= bid`, `taker_fee_theta=0.05`) and **8 settled live 1h tape windows** (5 sh/clip, `taker_fee_theta=0.01`):

**BTC 15m Live-Tape Parameter & Mode Ablation (`n=30` settled windows):**

| Variant | Traded | W / L | WR | Net PnL | PnL/Tr | `TP_LOCK` | SL | M / T | Avg Entry | Finding |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| **`LIVE_BASE` (`off=1, 360..780, 0.70–0.92, h=15s`)** | 22/30 | 19 / 3 | 86.4% | `+$8.27` | `+$0.376` | 18 | 3 | 22 / 0 | `0.818` | Strong baseline; leaves 8 windows flat. |
| `off=0` (join best bid) | 22/30 | 19 / 3 | 86.4% | `+$7.55` | `+$0.343` | 18 | 3 | 22 / 0 | `0.822` | Slightly worse entry (`+0.4¢`), no extra fills on touch model. |
| `off=2` (deeper passive) | 22/30 | 19 / 3 | 86.4% | `+$10.03` | `+$0.456` | 18 | 3 | 22 / 0 | `0.808` | Better fill price (`-1.0¢`) when dips happen, but live queue misses runaway trends (see `0x01613be334`, `0x011d0df93e`). |
| `start=240s` (earlier) | 25/30 | 20 / 5 | 80.0% | `+$8.43` | `+$0.337` | 19 | 5 | 25 / 0 | `0.784` | +2 extra SLs; flat total PnL, worse Sharpe. |
| `start=180s` (very early) | 28/30 | 22 / 6 | 78.6% | `+$6.83` | `+$0.244` | 21 | 6 | 28 / 0 | `0.787` | Early noise doubles SL (`3 → 6`), hurts PnL `-17%`. |
| `start=450s` (later) | 21/30 | 18 / 3 | 85.7% | `+$6.19` | `+$0.295` | 16 | 3 | 21 / 0 | `0.825` | Too late; misses cheap `360–450s` fills. |
| **`cutoff=60s` (`entry_cutoff_sec 120→60s`)** | **24/30** | **21 / 3** | **87.5%** | **`+$12.11`** | **`+$0.505`** | 18 | **3** | 24 / 0 | `0.813` | **+46.4% PnL, 0 extra SL!** Captures late clean breakouts (like `0x0178ce3282`). |
| `max_px=0.96` (unlock `[0.92, 0.96]`) | 23/30 | 20 / 3 | 87.0% | `+$8.59` | `+$0.374` | 19 | 3 | 23 / 0 | `0.824` | Modest gain for pure Maker (needs Taker to capture fast tails). |
| `hold=0s` (disable `min_lead_hold_sec`) | 25/30 | 19 / 6 | 76.0% | `+$3.24` | `+$0.129` | 18 | **6** | 25 / 0 | `0.783` | **Catastrophic (`-61%` PnL, 2× SL):** `hold=15s` is load-bearing. |
| `taker_fak 0.70–0.92` | 27/30 | 24 / 3 | 88.9% | `+$10.53` | `+$0.390` | 22 | 3 | 0 / 27 | `0.829` | Captures **5 runaway trend winners** missed by passive Maker, beating `BASE` even net of 5% theta! |
| **`taker_fak 0.85–0.96` (no SL)** | **22/30** | **22 / 0** | **100.0%** | **`+$11.37`** | **`+$0.517`** | 19 | **0** | 0 / 22 | `0.899` | **Zero losses across all 30 live windows**; tiny fee (`0.45¢` @ 0.90). |
| `taker_fak 0.88–0.96 cut=60` (no SL) | 24/30 | 24 / 0 | 100.0% | `+$10.13` | `+$0.422` | 14 | 0 | 0 / 24 | `0.924` | 100% WR; lower profit/share at `0.924` avg entry. |
| **`HYBRID Maker 0.70–0.86 + FAK 0.86–0.96 cut=60`** | **28/30** | **25 / 3** | **89.3%** | **`+$11.37`** | **`+$0.406`** | **20** | **3** | **13 / 15** | `0.838` | **Best coverage (`93.3%`) + high PnL (`+37.5%` vs BASE)**, capturing both passive dips and runaway tails! |

**BTC 1h Live-Tape Ablation (`n=8` settled windows, 5 sh/clip, `taker_fee_theta=0.01`):**

| Variant | Traded | W / L | WR | Net PnL | PnL/Tr | `TP_LOCK` | SL | M / T | Avg Entry | Finding |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| `LIVE_BASE` (`off=1, 1440..3300, 0.70–0.92, h=30s`) | 5/8 | 3 / 2 | 60.0% | `-$1.60` | `-$0.320` | 2 | 2 | 5 / 0 | `0.778` | `off=1` missed 2 clean hourly winners on thinner 1h book. |
| `off=0` (join best bid) | 7/8 | 5 / 2 | 71.4% | `-$0.35` | `-$0.050` | 3 | 2 | 7 / 0 | `0.800` | **+$1.25 vs `off=1`:** joining best bid captures both missed winners. |
| `start=900s` (15m in) | 7/8 | 4 / 3 | 57.1% | `-$2.95` | `-$0.421` | 3 | 3 | 7 / 0 | `0.781` | Too early; adds an extra mid-hour reversal SL. |
| `max_px=0.96` | 6/8 | 4 / 2 | 66.7% | `-$1.25` | `-$0.208` | 2 | 2 | 6 / 0 | `0.803` | Unlocks 1 extra tail win. |
| `taker_fak 0.80–0.96` (`1%` fee, no SL) | 8/8 | 7 / 1 | **87.5%** | `-$0.05` | `-$0.006` | 4 | 0 | 0 / 8 | `0.856` | `1%` theta = just `0.12¢` fee @ 0.85; only loss was `0x01808986a6` (`0.92→0.02` reversal). |
| **`HYBRID Maker 0.70–0.86 (off=0) + FAK 0.86–0.96`** | **8/8** | **6 / 2** | **75.0%** | **`-$0.02`** | **`-$0.002`** | **4** | **2** | **5 / 3** | `0.812` | **+$1.58 vs `LIVE_BASE`**; eliminates missed 1h winners cleanly. |

**Answer to Question 3d (`Pure-15m` Opportunity Audit):**
- `entry_start_sec=360s` is **well-calibrated** (moving earlier to `240s`/`180s` adds 2–3 SLs without improving Sharpe; moving later to `450s` loses PnL).
- `entry_cutoff_sec=120s` is **too early** (tightening to `60s` adds `+$3.84` / `+46.4%` with zero added SLs).
- `entry_max_price=0.92` + pure Maker **leaves runaway trends (`[0.86, 0.96]`) on the table** — promoting to **Capped-FAK Taker above `0.86`** (or running `taker_fak [0.85, 0.96]`) captures those 5–6 missed winners cleanly.
- On live executions (`0x01613be334`, `0x011d0df93e`), `bid_offset_ticks=1` + `min_order_rest_sec=10s` caused **+10¢ to +13¢ chase slippage** during directional breakouts; Hybrid Maker (`[0.70, 0.86]`, `off=0` on 1h / `off=1` on 15m) + FAK promotion above `0.86` resolves this cleanly.

---

## 4. Architecture Audit, Live Bugs & Wave-2 Integration Blueprint (`src/poly_mm/`)

### 4.1 Live Bugs & Safety Risks Found in Current Codebase & Configs

| Priority | Location | Root Cause | Live Evidence in `gcp_live.db` | Minimal Safe Fix |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | `config/research/btc_15m_pure_poly_live.json`, `btc_1h_pure_poly_canary.json`, `btc_5m_pure_taker_canary.json`; `config.py:134,137` | `min_merge_shares` omitted → defaults to `10.0` (`service.py:1166`); `redeem_poll_sec` defaults to `300.0s`. Clips are 5–8 sh. | **0/6** `Pure-15m`/`Pure-1h` `TP_LOCK` wins merged (`merged_shares=0`); `0` `MERGE`/`REDEEM` `capital_events` since 09:35 BJ! | Explicitly set `"min_merge_shares": 1.0`, `"merge_poll_sec": 3.0`, `"redeem_poll_sec": 60.0`, `"min_redeem_usdc": 1.0` in all 3 Pure-Poly configs (and lower `StrategyParams.min_merge_shares` default or validate `min_merge_shares <= min_order_shares`). |
| **P0** | `src/poly_mm/pure_mm.py:313, 323, 436` | On a partial fill of a resting `BUILD` order, `on_fill` sets `last_add_ns = ts_ns` while `active_order` still has remaining qty. Next tick sees `dom != None` + `add_cd=True` and calls `_block("add_cooldown")`, **canceling the order's own resting remainder**! | `0x011d0df93e` (11:07:35.616): 6/8 fill → `CANCEL_SENT reason=add_cooldown` **6 ms later**, stranding 2.0 sh `< min_order_shares (5.0)`. | Only enforce `add_cooldown` when `ao is None` (or `ao.intent != _OI.BUILD`), i.e. `add_cd = dom and ao is None and self.last_add_ns and ...`, and only update `last_add_ns` when `order_closed` or `ao` becomes `None`. |
| **P1** | `src/poly_mm/pure_mm.py:274-286` | `TP_LOCK` has zero cancel hysteresis: when `opp.bid` flickers `0.04 ↔ 0.05`, `peg > tp_max_opp_price` immediately triggers `_cancel("hedge_condition_cleared")`. | `Pure-1h` `0x01b14f9ac7`: **9 cancel-replace cycles in seconds**; `Pure-15m`: 3 unnecessary cancels, destroying FIFO queue priority. | Keep an existing resting `TP_LOCK` order (`ao.intent == _OI.TP_LOCK`) as long as `ao.price <= min(p.tp_max_opp_price, 1.0 - vwap - p.tp_min_lock_profit)` and `peg <= p.tp_max_opp_price + p.tp_cancel_hyst_cents` (default `0.04`) and SL is not triggered. |
| **P1** | `src/poly_mm/strategy.py:2324, 2388, 2457` | `on_order_rejected()` calls `_clear_order_state()` → `ctx.sm.on_order_canceled()`, **never calling `ctx.sm.on_order_rejected()`** (`pure_mm.py:407-421` is dead code!). Also, `BUILD` FAK `no_match` hits the `else` branch (`2,000 ms` backoff). | Hidden until `HARD_SL` or `BUILD` FAK rejects on 15m/1h; will cause 2s stalls on Hybrid FAK retries. | Pass rejection metadata into `ctx.sm.on_order_rejected(cid, reason, now_ns, rejected_intent)` inside `on_order_rejected()`, and give `BUILD` FAK `no_match` a dedicated short backoff (`150→300→600 ms`). |
| **P1** | `src/poly_mm/sizing.py:202`, `src/poly_mm/strategy.py:669` | `compute_dynamic_sizing` reads top-level `params.soft_sl_opp_price`/`hard_sl_opp_price` instead of `params.pure_poly` (over-reserves ~$1.55/sh even when `sl_enabled=False`), and zero-Binance `Pure-Poly` feeds frozen `default_sigma_1m_bps=22.0`. | `Pure-15m` dynamic sizing works today only because `22 < 28`, but will over-clamp clip size on any `sl_enabled=False` dynamic config. | When `strategy_type == "pure_poly"` and `sl_enabled=False`, compute `affordable_max_shares` using entry cost only (no SL hedge reserve), and pass `sigma_1m_bps=None` when `not self._use_binance_feed`. |
| **P2** | `src/poly_mm/pure_mm.py:188-194, 376` | `_update_mid` tracks `min_lead_hold_sec` using `fav_bid >= entry_min_price`, whereas `taker_fak` gates entry on `sb.ask >= entry_min_price` (1-tick mismatch). | Latent on 15m/1h `taker_fak` or Hybrid promotion when `bid = min_px - 0.01, ask = min_px`. | Track `_hold_side` against `sb.ask` when `entry_mode == "taker_fak"`, or separate `fav_bid` hold from `taker_switch_price` trigger. |
| **P2** | `src/poly_mm/strategy.py:1221-1258` | Mid-window restarts overwrite `spot_open` with current spot/TWAP; `twap_window_sec=60.0` mismatches 1h candle-open settlement. | Live `0x01f96c2723` (+36.2 bp jump, 3 opens) & `0x01c30ba381` (+34.7 bp jump); 1h `t=0` strike offset. | Any Wave-2 spot oracle must fetch the authoritative window open via Binance REST kline (`open_time == window_start_ms`, 1h exact open / 15m 60s TWAP) on registration, with fail-open fallback to Pure-Poly if unavailable. |

---

### 4.2 Per-Strategy Binance Feed vs Slow-Clock Read-Only Spot Entry Oracle

**Current Wiring Audit (`service.py`, `node.py`, `strategy.py`):**
- `ServiceManifest.use_binance_feed: bool = False` (`service.py:186`) is **service-global**: `build_multi_strategy_runtime()` (`service.py:1105, 1210, 1407`) passes one `eff_use_binance_feed` to `build_live_node(include_binance_client=...)` AND to every `BuyOnlyFavoriteMMStrategy(..., use_binance_feed=eff_use_binance_feed)`.
- `BuyOnlyFavoriteMMStrategy.__init__` (`strategy.py:129-130`) **hard-blocks** Binance whenever `strategy_type == "pure_poly"`:
  ```python
  if self.params.strategy_type == "pure_poly":
      self._use_binance_feed: bool = False
  ```
- Therefore, **today** it is impossible to enable Binance for one `pure_poly` slot without editing those two seams.

**Recommended Cleanest & Safest Architecture (If Wave-1 Proves Spot Alpha):**
1. **Per-Slot Opt-In (`StrategySlotSpec.use_binance_feed: bool | None = None`):**
   - In `service.py`: compute `slot_use_binance = slot.use_binance_feed if slot.use_binance_feed is not None else manifest.use_binance_feed` and pass `include_binance_client = any(slot_use_binance_flags)` to `build_live_node()`.
   - Pure-5m (`POLY-PURE-BTC5M`) keeps `use_binance_feed=False` (zero Binance quote subscription, zero hot-path ticks, zero coupling!).
2. **Read-Only Slow-Clock Spot Oracle (ZERO Micro-Cancels, Fail-Open to Pure-Poly):**
   - In `strategy.py:129`: allow `pure_poly` to opt into a read-only spot feed when `params.pure_poly.get("spot_oracle_enabled", False)` is true.
   - **Critical Latency Safety Invariant:** In `strategy.py:1374-1409` (`on_quote` Binance branch), for `pure_poly` strategies:
     - **ONLY** update `self._last_spot_mid` / `self._vol_estimator` / `self._spot_twap` (throttled to `>= 1,000 ms`, never per-trade!).
     - **NEVER** call `sm.on_spot_tick(...)` to emit `CancelOrder`! Keep `PurePolyStateMachine.on_spot_tick` a pure **cache update** (storing `(last_spot, spot_ts_ns, ret_bps, trend_score)`) that **always returns `[]`**!
     - **Graceful Degradation (Fail-Open):** Inside `PurePolyStateMachine.on_book_update`, check `spot_fresh = (ts_ns - self._spot_ts_ns) <= p.spot_oracle_max_stale_sec * 1e9 and self.spot_open is not None`. If Binance drops, stalls, or restarts without a verified REST kline open, the spot gate **automatically degrades cleanly to pure Polymarket-orderbook-only rules** (zero trading halt, zero zombie cancels).

---

### 4.3 Minimal Extension Blueprint for `PurePolyParams` & `PurePolyStateMachine`

All five Wave-2 capabilities fit cleanly inside `PurePolyParams` (`extra="forbid"`, backward-compatible defaults so all existing `test_pure_mm.py` and `test_zero_binance_runtime.py` tests pass unchanged!) and `PurePolyStateMachine` (~80–120 net lines):

#### (a) Time-Dependent Entry Odds Schedule `p_min(tau)` / `p_max(tau)`
- **Params:**
  - `entry_band_schedule: tuple[tuple[float, float, float], ...] = ()` — ordered `(max_tau_sec, p_min, p_max)` knots (e.g., `((180.0, 0.80, 0.96), (480.0, 0.72, 0.92), (900.0, 0.70, 0.88))`); empty tuple falls back to static `(entry_min_price, entry_max_price)`.
- **Hook:** Helper `_entry_band(self, tau: float) -> tuple[float, float]` called in `on_book_update` (line 325 & 337) and `_update_mid` (line 190 for `min_lead_hold_sec`).

#### (b) Book-Native Trend / Momentum / Pullback / Volatility Features
- **State:** Extend `self._ring` (`pure_mm.py:115`) to store `(ts_ns, mid_up, spread)` over `max(60.0, p.book_feature_window_sec)` (still tiny O(60) deque, zero allocations).
- **Computed Features (100% Zero-Binance, O(N) over ≤60 points):**
  - `book_mom_30s` / `book_mom_60s`: signed favorite mid change over 30s / 60s (`>= p.min_book_mom_cents`).
  - `book_pullback_cents`: drawdown of favorite bid from its rolling `p.book_pullback_lookback_sec` high (blocks chasing vertical spikes or gates pullback Maker entries).
  - `book_rv_30s`: RMS of 1s-resampled mid changes in cents (book-native volatility regime throttle replacing dead Binance `sigma_1m_bps`!).
  - `lead_flips` / `whipsaw_crosses`: already tracked (`self.total_lead_flips`, `self._cross`).
- **Params (all opt-in, default `0.0` = disabled):** `book_mom_window_sec: float = 30.0`, `min_book_mom_cents: float = 0.0`, `max_book_spike_cents: float = 0.0`, `max_book_rv_cents: float = 0.0`.

#### (c) Hybrid Maker + Capped-FAK Taker Routing
- **Params:**
  - Extend `entry_mode: Literal["maker", "taker_fak", "hybrid"] = "maker"`.
  - `taker_switch_price: float = Field(default=0.86, ge=0.50, le=0.99)` — when `entry_mode == "hybrid"`, use Post-Only Maker for `p_min <= sb.bid < taker_switch_price`, and promote to **Capped-FAK Taker** when `taker_switch_price <= sb.ask <= upper` (and `sb.ask - sb.bid <= max_book_spread`).
  - `taker_switch_max_tau_sec: float = Field(default=0.0, ge=0.0)` — optional late-window trigger (`0.0` = any `tau > entry_cutoff_sec`, or e.g. `240.0` = promote to Taker only in final 4 minutes).
  - `sl_disable_above_entry_px: float = Field(default=0.0, ge=0.0, le=0.99)` — allows SL on `0.70–0.85` Maker fills while disabling SL on `>= 0.86` high-conviction tail Taker fills (where `taker_fak 0.85–0.96` was `22W/0L` on live 15m tape!).
- **State Machine Flow (`on_book_update`):**
  - If `entry_mode == "hybrid"` and Taker promotion triggers while a Maker `BUILD` order is resting (`ao is not None`), emit `CancelOrder(ao.client_order_id, "hybrid_taker_promote")` first, wait for `on_order_canceled`, then emit `PlaceTakerBuy` on the immediate re-evaluation callback (`strategy.py:2309` already runs `on_book_update` synchronously inside `on_order_canceled` — ~73 ms total cancel+FAK on 15m, ~45 ms on 1h!). **Zero double-fill risk!**

#### (d) Optional Slow-Clock Spot-Return × `tau` × Trend Entry Gate
- **Gated strictly on Wave-1 proof** (incremental OOS Sharpe/PnL over Pure-Poly on 15m/1h).
- **Params (opt-in, default disabled):**
  - `spot_oracle_enabled: bool = False`
  - `spot_oracle_max_stale_sec: float = 5.0`
  - `spot_min_z_score: float = 0.0` (where `z = signed_ret_bps / (sigma_1m_bps * sqrt(eff_tau / 60))`)
  - `spot_min_edge_cents: float = 0.0` (`p_twap_bs_fav - entry_px >= spot_min_edge_cents`)
  - `spot_require_trend_align: bool = False`
- **Method:** `PurePolyStateMachine.update_spot_oracle(spot: float, spot_open: float | None, sigma_1m_bps: float, macro_score: float, ts_ns: int) -> None` — purely updates cached oracle fields, emits **zero actions**.

#### (e) Odds-Aware / Kelly-Scaled Clip Sizing
- **Problem Today:** Fixed `clip_shares` risks `$5.60` at `p=0.70` (reward `$2.40`, 2.3:1) vs `$7.68` at `p=0.96` (reward `$0.32`, 24:1) — identical share count has **10× worse payoff asymmetry** in the tail.
- **Minimal Clean Extension (`PurePolyParams` + `PurePolyStateMachine`):**
  - `odds_kelly_sizing_enabled: bool = False`
  - `odds_kelly_ref_price: float = Field(default=0.80, ge=0.50, le=0.98)`
  - `odds_kelly_min_mult: float = Field(default=0.50, gt=0.0, le=1.0)`
  - `odds_kelly_max_mult: float = Field(default=1.50, ge=1.0, le=3.0)`
  - Compute per-entry clip at submit time: `sz = clamp(base_clip * scale(entry_px), min_order_shares, rem)` quantized to `1.0` share, where `scale(p)` scales inversely with risk-per-unit or proportionally to fractional Kelly `f*(p) = (p_est - p) / (1 - p)` (so `0.75` gets ~1.0–1.2× and `0.94` scales down or matches risk budget without violating `max_net_shares`).
  - **Fix `sizing.py:202`** simultaneously so `Pure-Poly` with `sl_enabled=False` does not over-reserve SL hedge collateral.

---

### 4.4 Recommended Wave-2 Rollout Sequence (Zero-Regression Guardrails)

1. **Immediate Hotfix PR (Zero Alpha Risk, Fixes Live Production Leaks):**
   - Set `min_merge_shares: 1.0`, `merge_poll_sec: 3.0`, `redeem_poll_sec: 60.0` on all 3 Pure-Poly configs.
   - Fix `pure_mm.py` partial-fill `add_cooldown` self-cancel + `TP_LOCK` `0.04` hysteresis + `strategy.py` `on_order_rejected` delegation.
   - Unit-test all 3 fixes in `tests/test_pure_mm.py` and `tests/test_execution_guards_c8.py`.
2. **Wave-2 Pure-Poly Upgrade PR (Zero-Binance Preserved):**
   - Add (a) `entry_band_schedule`, (b) book-native momentum/RV features, (c) `entry_mode="hybrid"` (with cancel-then-FAK double-fill safety), and (e) odds-aware sizing + `sizing.py` `sl_enabled=False` fix.
   - Deploy `Pure-15m` (`cutoff=60s`, Hybrid `0.70–0.86` Maker + `0.86–0.96` FAK) and `Pure-1h` (`off=0` or Hybrid `0.70–0.86` Maker + `0.86–0.96` FAK) after Wave-1 full-dataset backtest confirmation.
3. **Optional Wave-2b Slow-Clock Spot Oracle PR (Strictly Gated on Wave-1 Proof):**
   - Only if Wave-1 proves statistically significant OOS lift over Pure-Poly on 15m/1h; wire per-slot `use_binance_feed` + REST official candle open + read-only fail-open oracle with zero micro-cancels.
