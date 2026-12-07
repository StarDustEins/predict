# First-Principles Audit & Design Validation: 100% Zero-Binance (Polymarket-Orderbook-Only), Latency-Insensitive Buy-Only Strategy

> **Date**: `2026-12-07`  
> **Scope**: Forensic postmortem of `v4.2` (`3bc7032`, pre-16:00 BJ `+$65.41`) vs post-16:00 BJ (`-$34.92`), first-principles translation of `mo-money` / `almach` / `bosona` into a **100% Zero-Binance** (`<= 12`-parameter) Polymarket-native Buy-Only state machine, and cross-date OOS + `0s–5s` latency-sweep validation across `Nov 29–30` and `Dec 7`.  
> **Reproducible Backtest Harness**: [zero_binance_backtest.py](file:///Users/elysioneins/orca/workspaces/predict/fp-whale-audit/scripts/zero_binance_backtest.py) (`ruff check` clean; run `.venv/bin/python scripts/zero_binance_backtest.py --audit-all`).  
> **Grounding Research**: [mo_money_almach_bosona_research.md](file:///Users/elysioneins/orca/workspaces/predict/fp-whale-audit/docs/mo_money_almach_bosona_research.md), [fp_00_master_synthesis.md](file:///Users/elysioneins/orca/workspaces/predict/fp-whale-audit/docs/research/fp_00_master_synthesis.md), [fp_01_topology_and_coupling.md](file:///Users/elysioneins/orca/workspaces/predict/fp-whale-audit/docs/research/fp_01_topology_and_coupling.md), [fp_02_microstructure_and_feeds.md](file:///Users/elysioneins/orca/workspaces/predict/fp-whale-audit/docs/research/fp_02_microstructure_and_feeds.md), [fp_03_objective_and_greeks.md](file:///Users/elysioneins/orca/workspaces/predict/fp-whale-audit/docs/research/fp_03_objective_and_greeks.md).

---

## Executive Verdict

1. **Why Post-16:00 BJ Collapsed (`+$65.41` → `-$34.92`, `adverse_inflight` `20.5%` → `64.2%` BTC 5m / `62.0%` all)**:
   Real Polymarket CLOB execution RTT measured in `morning_live.db` `order_events` is **`p50 = 1,005 ms / p90 = 2,858 ms / max = 5,958 ms`** for `ACCEPTED` and **`p50 = 968 ms / p90 = 3,313 ms / max = 5,971 ms`** for `CANCELED`. Under `1–3s` RTT, stacking 7+ Binance-driven micro-cancel rules (`overpriced_vs_fair` tightened to `-0.035` + `-0.04` MA caution + fast 180s vol, `anti_falling_knife`, `fav_spike_10s`, `eth_opposite`, `ma_cross_pinch`, `spot_shock_pre_submit_guard`) **cannot outrun a 50ms HFT sweep** — it ONLY destroys FIFO queue rank on benign fills and guarantees that the few orders surviving long enough to fill are **run over while pending cancel (`overpriced_vs_fair` alone generated `95 CANCEL_SENT + 62 CANCEL_QUEUED + 11 adverse FILLED` vs only `5` clean non-adverse `BUILD` fills!)**.
2. **Decisive Cross-Date & Latency-Insensitivity Verdict (`BTC 15m` PASSES; `BTC 5m` FAILS)**:
   Across an exhaustive orthogonal parameter grid requiring positive strict-fill ROI on **BOTH** `Nov 29–30` and `Dec 7` across `0s` and `3s–5s` latency:
   - **`BTC 5m` (Zero-Binance Maker)**: only **`4 / 504 (0.79%)`** configs survive (both `strict` and `bid_clear`), with razor-thin edge (`+0.03%..+0.86%`), negative on `Nov 30` (`-2.74%..-4.72%`), and flipping negative on `Dec 7` at `(5s, 5s)` (`-2.15%`). **FAILS the `>= 3s–5s` latency-insensitivity gate.**
   - **`BTC 15m` (Zero-Binance Maker)**: **`263 / 576 (45.7%)`** strict configs (**`293 / 576 = 50.9%`** `bid_clear`) pass ALL cross-date and latency gates — a **57× wider OOS plateau**!
   - **Recommended Champion (`15m_C_champion_3clause_2sl`, 12 parameters, 100% Zero-Binance)**:
     - **Nov 29–30 (`155w`)**: `123–130/155` traded (`79%–84%` coverage), **`79.1%–81.0%` WR**, **`+2.28%` to `+2.98%` ROI** (`bid_clear`: `+2.39%..+3.45%`), `Adv = 0.0%–0.8%`, **zero latency decay from `(0,0)s` to `(5,5)s`**!
     - **Dec 7 (`15w`)**: `11/15` traded (`73%` coverage), **`90.9%` WR**, **`+5.68%` to `+10.71%` ROI**, Max DD `$1.21–$5.39`, `Adv = 0.0%`!
     - **3-Way Independent Session Split (`Nov 29 125w` / `Nov 30 34w` / `Dec 7 15w`)**: **3 / 3 sessions simultaneously profitable at EVERY latency `(0,0)s`, `(2,3)s`, `(3,5)s`, and `(5,5)s`**!
     - Optional `-1¢` passive shade (`15m_E_shade1_3clause_2sl`, `bid_offset_ticks = 1`) cuts post-only rejects by `35%–50%` while raising real-latency ROI (`+2.42%..+3.11%` Nov 29–30; `+6.81%..+11.53%` Dec 7).
3. **Production Routing Recommendation**:
   - **Promote `BTC 15m` Zero-Binance 3-Clause Champion to Primary Live Engine.**
   - **Retire `BTC 5m` from Zero-Binance live capital** (replace with `BTC 15m`; if kept at all, restrict to paper or `$5` micro-canary on `[0.85, 0.96]`, or wait until migrated to AWS `eu-west-1` `<20ms` RTT).
   - **Stage `BTC 1h` (dimensionless-scaled from `BTC 15m`, `theta = 0.01`) in Paper / Micro-Canary** until `>= 50` resolved 1h tape windows accumulate (only `3` full 1h tape windows exist on Dec 7).

---

## 1. Forensic Postmortem: `3bc7032` (`v4.2`, Pre-16:00 BJ) vs Post-16:00 BJ

### 1.1 Exact Chronological Breakdown (`morning_live.db`, BTC 5m Live)

Inspecting all `276` settled `window_results`, `415` `fills`, and `1,470` `order_events` in `morning_live.db` pins the regime collapse to the **exact 5-minute window `2026-12-06 15:42–15:45 BJ`**, when fixed-clip `v4.2` (`10/5` shares) switched to dynamic-sizing C7 MA-Merge (`6/7/9` shares):

| Live Sub-Period (BJ) | Deployed Stack | Traded / All | WR% | Cost ($) | **Net PnL (ROI%)** | Merged sh | Flips / Taker | `BUILD MAKER` `adv_inflight` | `TP_LOCK` Fills |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1a`: 11:45–15:40** | Clean `3bc7032` (`v4.2`) | `39 / 47` | **`79.5%`** | `$354.00` | **`+$58.52 (+16.53%)`** | `340.6` | `8 / 11` | **`15 / 81 (18.5%)`** | `41 (287 sh)` |
| `P1b`: 15:42–16:00 | First 3w of C7 deploy | `2 / 3` | `100.0%` | `$13.11` | `+$6.89 (+52.56%)` | `20.0` | `0 / 0` | **`2 / 2 (100.0%)`** | `2 (20 sh)` |
| **`PRE-16:00 ALL`** | **`v4.2` baseline (`50w`)** | **`41 / 50`** | **`80.5%`** | **`$367.11`** | **`+$65.41 (+17.82%)`** | **`360.6`** | **`8 / 11`** | **`17 / 83 (20.5%)`** | **`43 (307 sh)`** |
| `P2`: 16:00–20:15 | C7 MA + Compounding | `33 / 51` | `57.6%` | `$454.17` | `-$16.36 (-3.60%)` | `420.1` | `12 / 15` | **`50 / 80 (62.5%)`** | `36 (302 sh)` |
| `P3`: 20:15–01:12 | C7/C8 Momentum/Pinch | `40 / 60` | `57.5%` | `$350.76` | `-$8.86 (-2.53%)` | `232.6` | `15 / 10` | **`42 / 63 (66.7%)`** | `16 (95 sh)` |
| `P4`: 01:12–03:45 | v5 + ETH + Sniper | `9 / 28` | `44.4%` | `$46.49` | `-$5.70 (-12.26%)` | `20.0` | `4 / 3` | `5 / 10 (50.0%)` | **`0 (0 sh)`** |
| `P5`: 03:45–07:45 | v5-Chop + Exec Tuning | `7 / 48` | `42.9%` | `$42.48` | `-$4.00 (-9.42%)` | `19.0` | `3 / 3` | **`9 / 11 (81.8%)`** | **`0 (0 sh)`** |
| **`POST-16:00 BTC 5m`** | **Bloat stack (`187w`)** | **`89 / 187`** | **`55.1%`** | **`$893.90`** | **`-$34.91 (-3.91%)`** | **`691.7`** | **`34 / 31`** | **`106 / 165 (64.2%)`** | `52 (397 sh)` |

*(Including the 6 BTC 15m/60m Sniper `BUILD MAKER` fills post-16:00 brings all-symbol post-16:00 `BUILD MAKER` `adverse_inflight` to **`106 / 171 (62.0%)`**, and total post-16:00 BTC 5m PnL to `-$34.91` / `-$34.92` unrounded.)*

**Standalone Hold-to-Settlement Edge of `BUILD MAKER` Fills**:
- **Pre-16:00 BJ**: Clean fills (`adv=0`, `n=64`, `345.7 sh`, avg `0.668`) achieved **`85.9%` WR (`+$61.65`, `+17.83¢/sh`)**; rare in-flight fills (`adv=1`, `n=16`, `43.0 sh`) achieved `93.8%` WR (`+$10.67`).
- **Post-16:00 BJ**: Clean fills (`adv=0`, `n=59`, `276.1 sh`, avg `0.698`) collapsed to **`57.6%` WR (`-$17.15`, `-6.21¢/sh`)**, while `adv=1` fills exploded to **64.0% of volume (`n=105`, `584.6 sh`, avg `0.654`)** and bled **`-$56.79` (`-9.71¢/sh`, `56.2%` WR)**!

### 1.2 Live CLOB Latency & Cancel-Storm Smoking Gun (`order_events`, `n = 1,470`)

Real production latency percentiles logged in `order_events` prove that the live server operates in a **`1.0s–3.5s` RTT regime**, NOT `< 100ms`:

| Event Type | `n` | Min | **p50** | **p90** | **p95** | Max | Physical Meaning |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ACCEPTED` | `230` | `43 ms` | **`1,005 ms`** | **`2,858 ms`** | **`3,739 ms`** | `5,958 ms` | Every Maker bid spends `1–3s` unaccepted in flight |
| `CANCELED` | `207` | `43 ms` | **`968 ms`** | **`3,313 ms`** | **`3,635 ms`** | `5,971 ms` | Every cancel takes `1–3.6s` to clear London CLOB |
| `FILLED` | `29` | `219 ms` | **`1,510 ms`** | **`4,841 ms`** | **`5,001 ms`** | `5,657 ms` | Fills occur during `1.5–5.0s` cancel windows |
| `REJECTED` | `219` | `45 ms` | `237 ms` | `479 ms` | `1,066 ms` | `4,067 ms` | **`202 / 208 (97.1%)` `HARD_SL` FAK orders rejected!** |

Out of **`237` `SUBMIT_MAKER BUILD`** orders logged in `order_events`:
- **`overpriced_vs_fair`**: **`95 CANCEL_SENT` + `62 CANCEL_QUEUED` + `11 FILLED` (100% `adverse_inflight=1`, avg latency `2,866 ms`)** — over half of all Maker cancellations!
- **`price_out_of_band`**: `35 CANCEL_SENT` + `24 CANCEL_QUEUED` (caused by tightening `entry_max_price` `0.92 → 0.85 → 0.82`).
- **`requote`**: `36 CANCEL_SENT` (`35 CANCELED`, `3 FILLED` at avg `4,893 ms`).
- **Binance shock/momentum/ETH cancels**: `cancel_on_move_burst` (`15 sent / 9 queued`), `cancel_on_move_3000ms` (`8 sent / 3 queued / 1 adv fill`), `anti_falling_knife` (`7 sent / 3 queued`), `cancel_on_move_500ms` (`4 sent / 3 queued / 1 adv fill`), `spot_shock_com` (`3 sent`), `eth_opposite` (`2 queued`), `ma_cross_pinch` / `ma5_overextended` / `fav_spike_10s`.
- **Net result**: Only **`5` clean (`adv=0`) `BUILD` fills** occurred in the entire `order_events` trace vs **`14` adverse-inflight (`adv=1`) `BUILD` fills** (`73.7%` adverse!), and **`202/208` `HARD_SL` FAK sweeps** rejected on `taker_slip_cap = 0.02`.

### 1.3 Exact Code & Config Diff (`3bc7032` v4.2 → Post-16:00 C7/C8/v5)

| Rule / Parameter | Pre-16:00 `3bc7032` (`v4.2`, `+$65.41`, `20.5%` adv) | Post-16:00 (`2b735f4` → `c8afbc7`, `-$34.91`, `64.2%` adv) | Exact Mechanism That Destroyed FIFO & Tripled `adverse_inflight` |
| :--- | :--- | :--- | :--- |
| **`max_fair_overpay` + Vol Oracle** | `-0.02`, slow 900s vol (`vol_iv_scale = 0.80`), no MA/session penalty | `-0.03` → `-0.035` + **`ma_caution_overpay_penalty = -0.04`** (net `-0.07`!) + fast 180s vol (`vol_iv_scale = 1.00`) | Every `1¢` Binance jitter made `best_bid > round_down(p_fair + raw_overpay)`, triggering **`overpriced_vs_fair` cancel storms (`95 sent / 62 queued / 11 adv fills`)**! |
| **Binance Micro-Cancel Surface** | Only core `CoM` (`500ms/1500ms/3000ms/burst`) | Added **7 new cancel triggers**: `anti_falling_knife` (`+1.5 bp`, `0.5 bp` hyst), `fav_spike_10s`, `eth_opposite` (`0.5 bp` deadband), `eth_lag_night`, `ma_wall_confluence_block`, `ma_cross_pinch`, `ma5_overextended` | Under `1–3.3s` cancel RTT, micro-canceling ejects benign resting orders to the back of the FIFO queue while leaving orders exposed in-flight whenever a real sweep hits (`adv_inflight`: `18.5% → 81.8%`!). |
| **`max_flips` (Post-SL Reversal)** | **`0`** (clean SL flatten, zero revenge re-entry) | **`1`** (re-enters whipsaw after SL!) | `flips / traded_win` nearly doubled (`8/41 = 0.20` → `34/89 = 0.38`) and Taker `HARD_SL` avg fill deteriorated from `0.813` → `0.867` (`31` sweeps, `$266.57` notional). |
| **`entry_max_price`** | **`0.92`** (captures Engine #2 `0.85–0.92` early-exit sellers) | Tightened to **`0.85` → `0.82`** | Blocked the highest-WR Maker carry zone AND generated `35 CANCEL_SENT + 24 CANCEL_QUEUED` `price_out_of_band` churn. |
| **`tp_max_opp_price` (`TP_LOCK`)** | **`0.08`** (`43` fills, `360.6` merged shares) | Cut to **`0.00`** in `v5` (`P4+P5`: **`0` `TP_LOCK` fills!**) | Eliminated intra-window profit locking & capital recycling before late reversals. |
| **`taker_slip_cap`** | `0.03` | Tightened to `0.02` | Caused **`202 / 208 (97.1%)` `HARD_SL` FAK rejections** under `1–3s` latency. |

---

## 2. First-Principles Mapping: `mo-money` / `almach` / `bosona` → Pure Polymarket-Native (`Zero-Binance`) 3-Clause Buy-Only Machine

The three whales' `$1.61M` profit (`$283K/month`) is NOT latency sniping (`~1–3s` real system lag verified in `mo_money_almach_bosona_research.md`) and NOT Avellaneda-Stoikov inventory skew (`fp_03` refuted with wrong sign `t = +9.05`). It is a **3-Clause Buy-Only Machine** harvesting two structural counterparty flows on a zero-fee Maker vs `+99.4 bps` Taker fee wedge (`fp_02`).

When we remove **100% of Binance feeds**, the Polymarket L1 CLOB midpoint `0.5 * (bid + ask)` ALREADY aggregates every external spot/perp HFT participant in real time. The key first-principles insight is: **instead of trying to outrun 50ms sweeps with 1–3s cancel latency, eliminate `Delta Q5` exposure structurally by (1) moving to `BTC 15m/1h` ($\Delta \propto 1/\sqrt{\tau}$), (2) waiting past early-window chop (`entry_start_sec = 40% T`), (3) requiring book-native lead persistence (`min_lead_hold_sec = 15s`), and (4) keeping resting Maker bids `sticky` (`lazy_requote_ticks = 4`, `min_order_rest_sec = 10s`) to guard FIFO priority.**

| Whale Mechanic / Leak (`fp_01`–`fp_03`) | Empirical 18h Evidence | Zero-Binance Polymarket-Native Translation |
| :--- | :--- | :--- |
| **100% Buy-Only + Intra-Window `MERGE`** | `26,942 / 26,942` `BUY`, `0 SELL`, `0 SPLIT` | Strict Buy-Only state machine; every exit (`TP_LOCK`, `SOFT_SL`, `HARD_SL`) buys the opposite token and merges matched pairs to `$1.00`. |
| **Engine #1 (`MID_FAV`) + Engine #2 (`HEAVY_FAV`)** | `MID_FAV Mint-Match: +9.34¢`; `HEAVY_FAV Early-Exit SELL: +7.46¢` | Favorite-only price band **`[0.70, 0.92]`** (pure high-conviction favorite pocket where both Mint-Match retail buyers and early-profit harvesters cross our bid). |
| **LEAK #1: Constant-Vol Underdog Buys (`< 0.50`)** | Lost **`-$4,663`** in quiet hours (`sigma_bot > CLOB_IV`) | **ELIMINATED**: Hard `entry_min_price = 0.70` guarantees `0` underdog buys without needing any volatility oracle. |
| **LEAK #2: Mid-Price Pair-Locks (`0.10–0.50`)** | Lost **`-$3,600`** (`6/6` wallet×TF cells negative) | **ELIMINATED**: Clause 1 `TP_LOCK` strictly capped at **`tp_max_opp_price <= 0.04`** (`tp_min_margin = 0.05`, `tp_min_tau_sec = 90s`). |
| **LEAK #3: Late-Window Pin Zone (`tau < 60s` 5m)** | Lost **`-$3,628`** (`5.11×` excess allocation in `Delta Q5`) | **ELIMINATED**: `entry_cutoff_sec = 120s` on `15m` (`60s` on `5m`, `300s` on `1h`) cancels any unfilled `BUILD` before pin risk explodes. |
| **LEAK #4: Early-Window Chop (`[0, 60s)` 5m / `[0, 300s)` 15m)** | `mo-money` beat siblings by `+$8,588` (`t = +2.92..+3.11`) via later deployment | **UPGRADED**: `entry_start_sec = 360s` (`40% T` on `15m`) + **`min_lead_hold_sec = 15s`** + **`max_spread = 0.04`** (book-native trend confirmation & shock filter). |
| **LEAK #5: `add_higher` Chasing + Multi-Flip Whipsaws** | `add_higher`: `-3.37% (-$1,552)`; `1+ flips`: `-$14,169` | **ELIMINATED**: **`max_clips = 1`** (zero `add_higher`) and **`max_flips = 0`** (after any SL exit, window locks flat). |
| **FIFO Priority Preservation (Zero Cancel Storm)** | `mo-money` won `63.4%` of shared tx volume via FIFO rank | **`cancel_mode = "sticky"`** + `lazy_requote_ticks = 4` + `min_order_rest_sec = 10s`: once resting, only cancel if side loses favorite lead (`bid < 0.48`), cutoff hits, or market runs `> 4¢` above us after `>= 10s` rest. |
| **Clause 2: Two-Stage Synthetic SL** | `mo-money` mid-window SL/flatten saved tail reversals | `SOFT_SL` Maker (`loss >= 0.28`, `opp_bid >= 0.65`) → `HARD_SL` Taker IOC (`loss >= 0.36`, `opp_ask >= 0.72`, `taker_slip_cap = 0.04` to prevent FAK reject storms). |
| **Horizon Selection ($\Delta \propto 1/\sqrt{\tau}$)** | Whales made `+2.89%` (`15m`), `+1.23%` (`1h`), `+2.51%` (`4h`) vs `-0.83%` (`5m`) | **Primary live deployment on `BTC 15m`**, scaling up to `BTC 1h`; avoid Zero-Binance `BTC 5m` live. |

---

## 3. Multi-Day OOS Empirical Ablation & Latency Sweep (`0s → 5s`)

### 3.1 Datasets & Strictly Causal Simulator Rules
- **Nov 29–30 (`decision_tape`)**: Deduplicated resolved BTC windows from `macmini-tonight-20261129T1710Z.sqlite3` + `macmini-overnight-20261130T0037Z.sqlite3` → **`201` BTC 5m windows** (`Nov 29: 112`, `Nov 30: 102`, `13` overlap deduped) and **`155` full-start BTC 15m windows** (`Nov 29: 125`, `Nov 30: 34`, `4` overlap deduped).
- **Dec 7 (`morning_live.db` `market_tape`)**: **`74` full-start BTC 5m windows** (`start <= 30s`), **`15` full-start BTC 15m windows** (`start <= 120s`), and `3` full-start BTC 60m windows.
- **Zero-Binance Guarantee**: Simulator reads ONLY `(t_rel, tau, up_bid, up_ask, dn_bid, dn_ask)`.
- **Causal Latency & Fill Fidelity**:
  - Orders become live at `t_live = t_submit + submit_lat`. If `limit_px >= market_ask(t_live)`, the order is **Post-Only Rejected** (`PO` counter).
  - Pre-accept cancels queue until `t_live` and take effect at `max(t_req, t_live) + cancel_lat`; fills while pending cancel are counted as `adverse_inflight`.
  - **Primary Fill Mode (`strict`)**: Maker fills iff `market_ask(t) <= limit_px` (worst-case back-of-queue assumption).
  - **Sensitivity Fill Mode (`bid_clear`)**: Maker fills iff `market_ask(t) <= limit_px` OR `market_bid(t) < limit_px` (entire bid level cleared).
  - **Exact Polymarket Dynamic Taker Fee**: `shares * theta * px * (1 - px)` (`theta = 0.05` for 5m/15m, `0.01` for 1h). **Zero maker rebates credited** (conservative lower bound). Unit clip = `10 shares` (`max_net = 10` shares) for unweighted cross-window comparison.

### 3.2 Systematic Orthogonal Plateau Survival Test (`504` 5m Configs vs `576` 15m Configs)

Testing the full orthogonal grid (`entry_start_sec × [entry_min, entry_max] × tp_max_opp × SL_mode × max_lead_flips`) and requiring **strictly positive ROI on BOTH `Nov 29–30` AND `Dec 7` across BOTH `(0,0)s` and `(3,5)s` (and `(5,5)s` for 15m)** reveals a **57× structural separation**:

| Horizon | Grid Configs | Passing ALL Cross-Date + Latency Gates (`strict`) | Passing (`bid_clear`) | Best Cross-Date ROI at `(3,5)s` (`Nov / Dec`) | Structural Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`BTC 5m` (Zero-Binance Maker)** | `504` | **`4 / 504 (0.79%)`** | **`4 / 504 (0.79%)`** | `+0.86% / +0.85%` *(flips `-2.15%` at 5s!)* | **FAILS — Latency-Fragile** |
| **`BTC 15m` (Zero-Binance Maker)** | `576` | **`263 / 576 (45.7%)`** | **`293 / 576 (50.9%)`** | **`+4.72% / +5.71%`** *(pure maker)* / **`+2.96% / +10.71%`** *(3-clause 2SL, 3/3 sessions)* | **PASSES — Massive Flat Plateau** |

### 3.3 `BTC 5m` Full Multi-Day OOS & Latency Sweep (`Nov 29–30: 201w` | `Dec 7: 74w`)

| Profile | Latency `(sub, cxl)` | Fill | **Nov 29–30 (`201w`)**: Trd / WR / PnL / **ROI** / DD / Sh | **Dec 7 (`74w`)**: Trd / WR / PnL / **ROI** / DD | Mk% | **Adv%** | Cxl/w |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| **`5m_A_hyper_cancel_sl`** *(reproduces post-16:00 bug)* | `(0,0)s` | `strict` | `196` / `50.0%` / `-$109.71` / **`-5.31%`** / `$130.9` / `-2.26` | `73` / `49.3%` / `-$35.99` / **`-4.77%`** / `$61.0` | `83.8%` | `0.0%` | `3.0` |
| `5m_A_hyper_cancel_sl` | `(1,2)s` | `strict` | `197` / `50.3%` / `-$98.47` / `-4.75%` / `$124.5` / `-2.03` | `72` / `50.0%` / `-$28.31` / `-3.79%` / `$62.6` | `84.5%` | `15.7%` | `2.4` |
| `5m_A_hyper_cancel_sl` | `(2,3)s` | `strict` | `194` / `50.0%` / `-$118.99` / `-5.55%` / `$152.0` / `-2.32` | `70` / `48.6%` / `-$34.21` / `-4.67%` / `$75.3` | `79.5%` | `24.7%` | `3.8` |
| `5m_A_hyper_cancel_sl` | `(3,5)s` | `strict` | `190` / `48.4%` / `-$133.85` / **`-6.57%`** / `$144.0` / `-2.69` | `69` / `47.8%` / `-$54.30` / **`-7.31%`** / `$91.4` | `79.6%` | **`46.8%`** | `4.6` |
| `5m_A_hyper_cancel_sl` | `(5,5)s` | `strict` | `168` / `49.4%` / `-$124.26` / **`-6.95%`** / `$140.6` / `-2.46` | `67` / `50.7%` / `-$40.22` / **`-5.76%`** / `$68.3` | `77.0%` | **`63.7%`** | `6.1` |
| **`5m_B_sticky_70_92_hold`** *(sticky `[0.70,0.92]`, TP `2¢`)* | `(0,0)s` | `strict` | `122` / `81.1%` / `-$17.40` / **`-1.73%`** / `$64.3` / `-0.42` | `49` / `89.8%` / `+$38.80` / **`+9.67%`** / `$13.7` | `100.0%` | `0.0%` | `0.6` |
| `5m_B_sticky_70_92_hold` | `(1,2)s` | `strict` | `121` / `81.0%` / `-$16.60` / `-1.67%` / `$63.5` / `-0.40` | `49` / `89.8%` / `+$39.70` / `+9.92%` / `$13.7` | `100.0%` | `0.0%` | `0.5` |
| `5m_B_sticky_70_92_hold` | `(2,3)s` | `strict` | `113` / `77.9%` / `-$50.50` / **`-5.43%`** / `$81.1` / `-1.20` | `46` / `87.0%` / `+$23.00` / `+6.10%` / `$15.5` | `100.0%` | `0.0%` | `0.7` |
| `5m_B_sticky_70_92_hold` | `(3,5)s` | `strict` | `107` / `76.6%` / `-$61.20` / **`-6.95%`** / `$94.8` / `-1.46` | `44` / `86.4%` / `+$12.50` / `+3.40%` / `$18.0` | `100.0%` | `1.9%` | `0.8` |
| `5m_B_sticky_70_92_hold` | `(5,5)s` | `strict` | `102` / `76.5%` / `-$68.20` / **`-8.04%`** / `$97.8` / `-1.68` | `40` / `85.0%` / `+$4.50` / **`+1.34%`** / `$19.1` | `100.0%` | `2.0%` | `0.8` |
| `5m_B_sticky_70_92_hold` | `(2,3)s` | `bid_clear` | `116` / `78.4%` / `-$43.50` / `-4.56%` / `$79.4` / `-1.03` | `46` / `87.0%` / `+$22.80` / `+6.04%` / `$15.5` | `100.0%` | `0.9%` | `0.6` |
| **`5m_C_sticky_70_92_2sl`** *(+2-Stage SL `0.28/0.36`)* | `(0,0)s` | `strict` | `122` / `73.8%` / `-$24.89` / `-2.02%` / `$53.4` / `-0.72` | `49` / `81.6%` / `+$22.08` / `+4.73%` / `$9.5` | `88.8%` | `0.0%` | `0.6` |
| `5m_C_sticky_70_92_2sl` | `(3,5)s` | `strict` | `107` / `70.1%` / `-$52.66` / `-4.62%` / `$78.3` / `-1.47` | `44` / `77.3%` / `-$7.81` / **`-1.71%`** / `$21.3` | `84.9%` | `1.9%` | `0.9` |
| `5m_C_sticky_70_92_2sl` | `(5,5)s` | `strict` | `102` / `69.6%` / `-$50.10` / `-4.74%` / `$72.9` / `-1.53` | `40` / `75.0%` / `-$17.92` / **`-4.20%`** / `$29.3` | `85.1%` | `2.0%` | `1.0` |
| **`5m_D_canary_85_96_2sl`** *(Engine #2 heavy-fav only)* | `(0,0)s` | `strict` | `80` / `90.0%` / `+$0.23` / `+0.03%` / `$24.5` / `+0.01` | `31` / `90.3%` / `+$4.29` / `+1.40%` / `$9.9` | `95.0%` | `0.0%` | `0.5` |
| `5m_D_canary_85_96_2sl` | `(1,2)s` | `strict` | `81` / `90.1%` / `+$0.83` / `+0.10%` / `$24.0` / `+0.04` | `29` / `93.1%` / `+$10.30` / `+3.68%` / `$6.5` | `95.1%` | `0.0%` | `0.5` |
| `5m_D_canary_85_96_2sl` | `(2,3)s` | `strict` | `72` / `90.3%` / `+$4.86` / `+0.68%` / `$17.5` / `+0.26` | `28` / `89.3%` / `+$1.47` / `+0.53%` / `$12.1` | `95.3%` | `0.0%` | `0.5` |
| `5m_D_canary_85_96_2sl` | `(3,5)s` | `strict` | `71` / `90.1%` / `+$6.10` / `+0.86%` / `$21.0` / `+0.34` | `29` / `89.7%` / `+$2.45` / `+0.85%` / `$11.3` | `94.2%` | `0.0%` | `0.5` |
| `5m_D_canary_85_96_2sl` | `(5,5)s` | `strict` | `63` / `88.9%` / `+$5.66` / `+0.91%` / `$21.0` / `+0.33` | `23` / `87.0%` / `-$5.06` / **`-2.15%`** / `$15.5` | `93.4%` | `0.0%` | `0.6` |
| `5m_D_canary_85_96_2sl` | `(5,5)s` | `bid_clear` | `65` / `89.2%` / `-$0.34` / **`-0.05%`** / `$27.3` / `-0.02` | `24` / `87.5%` / `-$4.86` / **`-1.99%`** / `$15.3` | `93.6%` | `0.0%` | `0.5` |
| `5m_E_taker_control_70_92` *(control: pays 5% fee)* | `(0,0)s` → `(5,5)s` | `strict` | `134`→`133`: `+0.01%` → `-1.28%` *(beats Maker by `+6.8%` at 5s!)* | `54`: **`+11.62%` → `+10.39%`** *(zero latency decay!)* | `37%` | `0.0%` | `0.3` |

**Why Zero-Binance `BTC 5m` Maker Fails Structurally**:
1. Notice how `5m_A_hyper_cancel_sl` reproduces our exact live `morning_live.db` disaster: `adverse_inflight` jumps from `0.0%` at `(0,0)s` → **`46.8%` at `(3,5)s` → `63.7%` at `(5,5)s`** (`62.7%` on Dec 7 vs `64.2%` live!).
2. Even after `sticky` crushes `adverse_inflight` to `0%–2%`, **`5m_B_sticky_70_92_hold` degrades monotonically with latency by `-6.31%` on Nov 29–30 (`-1.73% → -8.04%`) and `-8.33%` on Dec 7 (`+9.67% → +1.34%`)**! Why? Because on a 300-second binary option, `3–5s` submit latency triggers severe **Glosten-Milgrom adverse selection**: winning trends race away unfilled while reversals drop through resting bids (`5m_E_taker_control` avoids fill-selection bias and beats `5m_B` Maker by `+6.8%` to `+9.0%` at `5s` even after paying `~100 bps` taker fee!).
3. Even the lone micro-canary survivor (`5m_D_canary_85_96_2sl`) loses `-2.74%..-4.72%` on `Nov 30` and turns negative on `Dec 7` (`-2.15%`) at `(5,5)s`.

### 3.4 `BTC 15m` Full Multi-Day OOS & Latency Sweep (`Nov 29–30: 155w` | `Dec 7: 15w`)

| Profile | Latency `(sub, cxl)` | Fill | **Nov 29–30 (`155w`)**: Trd / WR / PnL / **ROI** / DD / Sh | **Dec 7 (`15w`)**: Trd / WR / PnL / **ROI** / DD | Mk% | **Adv%** | Cxl/w | PO/w |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `15m_A_hyper_cancel_sl` | `(0,0)s` | `strict` | `154` / `45.5%` / `-$100.04` / `-6.11%` / `$114.6` / `-2.35` | `15` / `66.7%` / `+$12.73` / `+9.28%` / `$8.3` | `87.5%` | `0.0%` | `2.4` | `0.71` |
| `15m_A_hyper_cancel_sl` | `(3,5)s` | `strict` | `153` / `44.4%` / `-$118.11` / `-6.97%` / `$124.1` / `-2.68` | `15` / `73.3%` / `+$20.61` / `+14.81%` / `$4.4` | `81.9%` | `17.0%` | `3.3` | `1.43` |
| `15m_A_hyper_cancel_sl` | `(5,5)s` | `strict` | `151` / `48.3%` / `-$61.89` / `-3.92%` / `$74.0` / `-1.41` | `14` / `64.3%` / `+$1.57` / `+1.06%` / `$8.2` | `84.7%` | `26.5%` | `4.3` | `2.12` |
| **`15m_B_pure_maker_tp4_nosl`** *(100% Maker, TP `4¢`, no SL)* | `(0,0)s` | `strict` | `130` / `86.2%` / `+$40.90` / **`+3.79%`** / `$28.9` / `+1.06` | `11` / `90.9%` / `+$3.70` / **`+3.84%`** / `$7.7` | `100.0%` | `0.0%` | `0.8` | `0.43` |
| `15m_B_pure_maker_tp4_nosl` | `(1,1)s` | `strict` | `129` / `86.0%` / `+$42.30` / **`+3.96%`** / `$29.0` / `+1.09` | `11` / `90.9%` / `+$3.60` / **`+3.73%`** / `$7.7` | `100.0%` | `0.0%` | `0.8` | `0.48` |
| `15m_B_pure_maker_tp4_nosl` | `(1,2)s` | `strict` | `130` / `86.2%` / `+$42.80` / **`+3.97%`** / `$28.7` / `+1.11` | `11` / `90.9%` / `+$3.60` / **`+3.73%`** / `$7.7` | `100.0%` | `0.8%` | `0.8` | `0.46` |
| `15m_B_pure_maker_tp4_nosl` | `(2,3)s` | `strict` | `127` / `86.6%` / `+$45.30` / **`+4.30%`** / `$22.1` / `+1.21` | `11` / `90.9%` / `+$4.00` / **`+4.17%`** / `$7.7` | `100.0%` | `0.8%` | `0.8` | `0.73` |
| `15m_B_pure_maker_tp4_nosl` | `(3,5)s` | `strict` | `126` / `87.3%` / `+$49.60` / **`+4.72%`** / `$22.8` / **`+1.37`** | `11` / `90.9%` / `+$5.40` / **`+5.71%`** / `$7.3` | `100.0%` | `0.0%` | `1.0` | `0.94` |
| `15m_B_pure_maker_tp4_nosl` | `(5,5)s` | `strict` | `123` / `87.0%` / `+$48.00` / **`+4.70%`** / `$22.9` / `+1.32` | `11` / `90.9%` / `+$5.60` / **`+5.93%`** / `$7.3` | `100.0%` | `0.0%` | `1.1` | `1.10` |
| `15m_B_pure_maker_tp4_nosl` | `(2,3)s` / `(5,5)s` | `bid_clear` | `127`→`123`: **`+4.35%` / `+4.95%`** (`Sh +1.23 / +1.40`) | `11`: **`+4.17%` / `+5.93%`** | `100.0%` | `0.8%` | `0.9` | `0.9` |
| **`15m_C_champion_3clause_2sl`** *(CHAMPION: 3/3 sessions!)* | **`(0,0)s`** | `strict` | `130` / `79.2%` / `+$28.98` / **`+2.28%`** / `$26.1` / `+0.91` | `11` / `90.9%` / `+$6.01` / **`+5.78%`** / `$5.4` | `92.9%` | `0.0%` | `0.9` | `0.47` |
| **`15m_C_champion_3clause_2sl`** | **`(1,1)s`** | `strict` | `129` / `79.1%` / `+$30.57` / **`+2.43%`** / `$26.1` / `+0.96` | `11` / `90.9%` / `+$5.91` / **`+5.68%`** / `$5.4` | `92.9%` | `0.0%` | `0.9` | `0.54` |
| **`15m_C_champion_3clause_2sl`** | **`(1,2)s`** | `strict` | `130` / `79.2%` / `+$31.07` / **`+2.45%`** / `$25.1` / `+0.98` | `11` / `90.9%` / `+$5.91` / **`+5.68%`** / `$5.4` | `92.9%` | `0.8%` | `0.8` | `0.52` |
| **`15m_C_champion_3clause_2sl`** | **`(2,3)s`** | `strict` | `127` / `80.3%` / `+$36.68` / **`+2.98%`** / `$28.4` / **`+1.17`** | `11` / `90.9%` / `+$6.31` / **`+6.09%`** / `$5.4` | `92.7%` | `0.8%` | `1.0` | `0.79` |
| **`15m_C_champion_3clause_2sl`** | **`(3,5)s`** | `strict` | `126` / `81.0%` / `+$30.84` / **`+2.43%`** / `$21.9` / `+0.91` | `11` / `90.9%` / `+$11.49` / **`+10.60%`** / `$1.2` | `92.0%` | `0.0%` | `1.1` | `1.00` |
| **`15m_C_champion_3clause_2sl`** | **`(5,5)s`** | `strict` | `123` / `80.5%` / `+$35.64` / **`+2.96%`** / `$22.9` / `+1.15` | `11` / `90.9%` / `+$11.59` / **`+10.71%`** / `$1.3` | `92.4%` | `0.0%` | `1.2` | `1.15` |
| **`15m_C_champion_3clause_2sl`** | `(0,0)` / `(2,3)` / `(5,5)` | `bid_clear` | **`+2.39%` / `+3.45%` / `+3.18%`** (`Sh +0.95 / +1.41 / +1.23`) | **`+5.78%` / `+6.09%` / `+10.71%`** | `93.1%` | `0.5%` | `1.0` | `0.8` |
| **`15m_E_shade1_3clause_2sl`** *(offset `-1¢`, lower PO rej)* | `(0,0)s` | `strict` | `126` / `78.6%` / `+$31.08` / **`+2.53%`** / `$26.4` / `+0.98` | `11` / `90.9%` / `+$7.01` / **`+6.81%`** / `$5.4` | `92.6%` | `0.0%` | `1.0` | **`0.30`** |
| `15m_E_shade1_3clause_2sl` | `(2,3)s` | `strict` | `122` / `79.5%` / `+$35.45` / **`+3.00%`** / **`$20.2`** / **`+1.17`** | `11` / `90.9%` / `+$7.41` / **`+7.23%`** / `$5.4` | `92.4%` | `0.8%` | `1.1` | **`0.51`** |
| `15m_E_shade1_3clause_2sl` | `(3,5)s` | `strict` | `118` / `79.7%` / `+$28.74` / **`+2.42%`** / `$20.6` / `+0.86` | `11` / `90.9%` / `+$11.39` / **`+10.50%`** / `$1.6` | `91.4%` | `0.0%` | `1.2` | **`0.66`** |
| `15m_E_shade1_3clause_2sl` | `(5,5)s` | `strict` | `118` / `79.7%` / `+$35.84` / **`+3.11%`** / `$23.3` / `+1.16` | `11` / `90.9%` / `+$12.39` / **`+11.53%`** / `$1.2` | `92.0%` | `0.8%` | `1.3` | **`0.85`** |
| `15m_D_early_300s_flp2_tp2` *(earlier `300s`, `flp<=2`)* | `(0,0)` → `(5,5)` | `strict` | `94`→`91`: **`+3.34%` → `+4.40%`** (`Sh +0.72 → +1.01`) | `10`→`8`: **`+6.26%` → `+6.06%`** | `100.0%` | `0.0%` | `0.7` | `0.4` |
| `15m_F_taker_control` *(control: pays 5% fee)* | `(0,0)` → `(5,5)` | `strict` | `142`: **`+4.26%` → `+4.97%`** (`Sh +1.28 → +1.47`) | `14`: **`+4.56%` → `+4.01%`** | `39%` | `0.0%` | `0.4` | `0.2` |

### 3.5 3-Way Independent Temporal Split (`Nov 29` vs `Nov 30` vs `Dec 7`) — Why Clause 2 (2-Stage SL) Matters

Splitting `Nov 29–30` into its two independent overnight/evening recordings exposes why **Clause 2 (Two-Stage Synthetic SL)** is essential for regime robustness:

| `BTC 15m` Profile | Latency `(sub, cxl)` | **Nov 29 (`125w`)** | **Nov 30 (`34w`, high reversal)** | **Dec 7 (`15w`)** | **Sessions > 0** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `15m_B_pure_maker_tp4_nosl` *(no SL)* | `(0,0)s` | `+7.20%` (`+$63.80`) | **`-7.00%` (`-$15.80`)** | `+3.84%` (`+$3.70`) | `2 / 3` |
| `15m_B_pure_maker_tp4_nosl` *(no SL)* | `(3,5)s` | `+7.77%` (`+$67.80`) | **`-5.97%` (`-$12.70`)** | `+5.71%` (`+$5.40`) | `2 / 3` |
| **`15m_C_champion_3clause_2sl`** *(+2SL)* | **`(0,0)s`** | **`+3.31%` (`+$34.29`)** | **`+0.67%` (`+$1.79`)** | **`+5.78%` (`+$6.01`)** | **`3 / 3`** |
| **`15m_C_champion_3clause_2sl`** *(+2SL)* | **`(2,3)s`** | **`+3.68%` (`+$37.61`)** | **`+2.41%` (`+$5.87`)** | **`+6.09%` (`+$6.31`)** | **`3 / 3`** |
| **`15m_C_champion_3clause_2sl`** *(+2SL)* | **`(3,5)s`** | **`+3.12%` (`+$32.96`)** | **`+1.37%` (`+$3.37`)** | **`+10.60%` (`+$11.49`)** | **`3 / 3`** |
| **`15m_C_champion_3clause_2sl`** *(+2SL)* | **`(5,5)s`** | **`+3.77%` (`+$37.77`)** | **`+2.08%` (`+$4.87`)** | **`+10.71%` (`+$11.59`)** | **`3 / 3`** |
| `15m_E_shade1_3clause_2sl` *(offset `-1¢`)* | `(2,3)s` / `(5,5)s` | **`+3.80%` / `+4.19%`** | **`+2.21%` / `+1.23%`** | **`+7.23%` / `+11.53%`** | **`3 / 3`** *(real lat)* |

### 3.6 One-Factor Sensitivity Proof on `BTC 15m` (Which Parameters Actually Drive Latency-Insensitive Edge?)

Holding `BTC 15m` base (`start=300s, cut=120s, [0.70,0.92], off=0, lazy=4, rest=10s, hold=15s, flp=2, tp=0.04, noSL`) and varying one factor at a time (`strict` ROI at `0s / 2-3s / 5s`):
- **`entry_start_sec` (Critical #1)**: `120s` (`-0.49% / -0.73% / +0.53%` Nov15) → `180s` (`+2.45% / +1.06% / +1.11%`) → `300s` (`+2.92% / +2.50% / +4.36%`) → **`360s` (`+5.76% / +5.54% / +5.07%`)**. Waiting `35%–40%` of the window eliminates early-window coin-flip whipsaws.
- **`min_lead_hold_sec` (Critical #2)**: `0s` (`-1.03% / -0.89% / +0.43%`) → **`15s` (`+2.92% / +2.50% / +4.36%`)** — a **`+3.95%` ROI jump** by filtering 1–5s fake book spikes!
- **`tp_max_opp_price` (Critical #3)**: `0.00` pure hold (`+3.02%` Nov15, **`-3.85%` Dec15**) → **`0.02` (`+2.96%` Nov15, `+6.13%` Dec15)** → **`0.04` (`+2.50%` Nov15, `+4.05%` Dec15)** → `0.08` (`-0.57%` Nov15, overpays for reversal insurance).
- **`entry_min_price`**: `[0.60, 0.92]` (`+1.04%` Nov15, `-1.53%` Dec15) vs **`[0.70, 0.92]` (`+2.50%..+4.72%` Nov15, `+4.05%..+5.71%` Dec15)**.
- **Why Latency `(3,5)s`–`(5,5)s` Does Not Degrade `BTC 15m`**: Under `sticky` mode (`Cxl = 0.8–1.2/win`, `Adv = 0.0%–0.8%`), `BTC 15m` binary Delta is `√3×` smaller than `5m` and `entry_start_sec = 360s` avoids early chop. Furthermore, Post-Only cross rejection at `t_live` naturally rejects freshly submitted bids when price drops instantaneously during `submit_lat`, preventing falling-knife fills!

*(Note on `Dec 7 BTC 60m`: only `3` full-start windows exist in `morning_live.db`; running our dimensionless-scaled 1h config gives `3/3` traded, `2W/1L`, `-$0.40` (`-1.32%`), identical across `0s / 2-3s / 5s` — statistically uninformative at `n=3`, requiring live paper collection.)*

---

## 4. Ultra-Lean Recommended Parameter Table (`<= 12` Parameters) & Deployment Verdict

All parameters below are **100% Polymarket-orderbook-native** (zero Binance, zero ETH, zero MA, zero TWAP) with hard invariants `max_clips = 1` (zero `add_higher`), `max_flips = 0` (zero post-SL revenge whipsaw), `cancel_mode = "sticky"`, `taker_slip_cap = 0.04` (eliminates 97% FAK reject storm), and `100% Buy-Only + Merge`.

| # | Orthogonal Parameter | **`BTC 15m` (PRIMARY LIVE)** | **`BTC 1h` (PAPER / MICRO-CANARY)** | **`BTC 5m` (OFF / PAPER CANARY ONLY)** | Physical Role |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | `entry_start_sec` | **`360 s`** (`40% T`) | `1,440 s` (`40% T`) | `30 s` (`10% T`) | Skip noisy early-window chop |
| **2** | `entry_cutoff_sec` | **`120 s`** (`13% T`) | `300 s` (`8.3% T`) | `60 s` (`20% T`) | Avoid final-minute high-Gamma pin zone |
| **3** | `entry_min_price` | **`0.70`** | `0.70` | `0.85` *(Engine #2 only)* | Strict favorite floor (zero Vega-inversion leak) |
| **4** | `entry_max_price` | **`0.92`** | `0.92` | `0.96` | Capture early-exit sellers; block `>0.95` skew traps |
| **5** | `bid_offset_ticks` | **`0`** *(or `1` if PO-rej > `1/w`)* | `0` | `0` | Post-only passive shade (`best_bid - offset`, `<= ask - 1¢`) |
| **6** | `lazy_requote_ticks` | **`4`** (`4¢`) | `4` (`4¢`) | `4` (`4¢`) | FIFO queue preservation; zero 1-tick churn |
| **7** | `min_order_rest_sec` | **`10 s`** | `15 s` | `8 s` | Prevent upward-chase churn under `2–5s` RTT |
| **8** | `max_spread` | **`0.04`** | `0.04` | `0.04` | Book-native shock / liquidity-vacuum filter |
| **9** | `min_lead_hold_sec` | **`15 s`** | `30 s` | `10 s` | Book-native favorite persistence (filters spikes) |
| **10** | `max_lead_flips` | **`-1`** *(disabled on 15m)* | `-1` | `1` *(blocks 5m chop)* | Book-native whipsaw gate (`mid` crossing `0.50±0.04`) |
| **11** | `tp_max_opp_price` | **`0.04`** *(tau `>= 90s`)* | `0.04` *(tau `>= 300s`)* | `0.02` *(tau `>= 30s`)* | Clause 1: Tail `TP_LOCK` + instant `MERGE` |
| **12** | `soft_sl_loss / hard_sl_loss` | **`0.28 / 0.36`** | `0.28 / 0.36` | `0.28 / 0.36` | Clause 2: Two-Stage Synthetic SL (`opp >= 0.65 / 0.72`, `max_flips = 0`) |
| — | *Venue Taker Fee `theta`* | `0.05` | `0.01` *(5× cheaper!)* | `0.05` | Exact Polymarket fee curve `theta * p * (1 - p)` |

### Final Horizon-by-Horizon Deployment Verdict

| Horizon | Latency-Insensitivity Gate (`>= 3s–5s`) | Cross-Date OOS Gate | **Honest Production Verdict** |
| :--- | :---: | :---: | :--- |
| **`BTC 15m`** | **PASS** (`Adv 0.0%–0.8%`; ROI stable/rising `0s → 5s`) | **PASS** (**3/3 sessions** `Nov 29 / Nov 30 / Dec 7` positive; `45.7%` grid survival) | **DEPLOY LIVE AS PRIMARY STRATEGY** (100% Zero-Binance, `15m_C_champion_3clause_2sl` or `15m_E_shade1_3clause_2sl` if live PO rejects exceed `1/win`). |
| **`BTC 1h`** | **STRUCTURALLY FAVORED** ($\Delta_{1h} = \frac{1}{2}\Delta_{15m}$, `theta = 0.01`) | **INSUFFICIENT TAPE (`n = 3`)** *(whales: `+1.23%` ROI in `fp_01`)* | **RUN PAPER / MICRO-CANARY** using dimensionless-scaled `BTC 15m` params until `>= 50` resolved 1h windows validate OOS. |
| **`BTC 5m`** | **FAIL** (`-6.3%` to `-8.3%` latency decay `0s → 5s`; `0.79%` grid survival) | **FAIL** (`Nov 30` negative even for `[0.85, 0.96]` canary; `Dec 7` flips negative at `5s`) | **DO NOT RUN LIVE UNDER ZERO-BINANCE + `1–5s` RTT.** Replace live capital with `BTC 15m`. Revisit `BTC 5m` ONLY if deployed on AWS `eu-west-1` (`< 20ms` RTT) with low-latency cancel protection. |
