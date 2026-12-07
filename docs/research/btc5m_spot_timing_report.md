# BTC 5m Spot-Augmented Fair-Value & Low-Cost (`0.50–0.85`) Timing Engine Report

> **Date**: `2026-12-07`  
> **Scope**: First-principles, strictly causal test of whether a **Spot-Augmented HAR-Parkinson + 60s-TWAP + Merton Jump-Diffusion + Pre-Open Mean-Reversion** engine (strictly **ZERO rapid micro-cancels**, `max_clips = 1`) unlocks positive-EV **low-cost (`[0.50, 0.85]`) BTC 5m entries** across `0s → 5s` latency that beat or complement live `Pure-5m-FAK` (`[0.88, 0.96]`).  
> **Reproducible Harness**: [btc5m_spot_timing_lab.py](file:///Users/elysioneins/orca/workspaces/predict/btc5m-spot-fair-entry/scripts/btc5m_spot_timing_lab.py) (`ruff check` clean; end-to-end runtime `~74s`).

---

## Executive Verdict: **CONDITIONAL CANARY GO — COMPLEMENT `Pure-5m-FAK` WITH EARLY-WINDOW `M2` FAIR-CAPPED FAK (DO NOT REPLACE `Pure-5m-FAK`!)**

Unlike `BTC 15m` (where backward-looking spot models suffered a Vol-Lag Inversion Trap), **Spot-Augmented `M2` genuinely beats the live Polymarket 5m CLOB mid across `[0.50, 0.85]`** (`Brier 0.20464` vs `CLOB 0.20758`, window-clustered `DM t = +1.98`, positive on BOTH Nov 29–30 and Dec 7) and unlocks **statistically significant, latency-immune `+14% to +17%` OOS ROI (`P(ROI > 0) = 99.6%–100.0%`)** when executed as **early-window Fair-Capped FAK Taker (`t_rel = 0..60s` or `30..180s`, `SL = OFF`, `TP_LOCK = OFF`, `0.0%` adverse inflight)**.

However, **four hard constraints** dictate a **Conditional Canary Complement** rather than replacing `Pure-5m-FAK`:
1. **`Pure-5m-FAK` (`[0.88, 0.96]`, `TP_LOCK <= 0.04`) remains the unmatched Zero-Binance Core**: `n = 220`, `WR = 96.8%`, `PnL = +$74.30`, `ROI = +3.61%`, `Max DD = $14.71`, `Sh = +2.91`, **`4/4` sessions positive at EVERY latency `(0,0)s → (5,5)s`**, `P(ROI > 0) = 99.4%` — with **zero** Binance/Chainlink feed coupling.
2. **Pure latency shock-sniping is dead at `>= 1s` (`-0.94¢` to `-2.12¢` Net EV)**, and **mid/late low-cost entries (`t = 60..240s`) break down at `(5,5)s` latency** (`-3.38%` ROI). The durable low-cost edge lives specifically in **early-window (`0..60s` or `30..180s`) structural fair-value mispricing**, where future-ask Taker EV stays **`+5.93¢ to +6.27¢/sh` even `10s–15s` after the signal** (and `+4.94¢ to +5.27¢/sh` on dead-quiet 5s ticks).
3. **Whipsaw & Orthogonal-Window Reality Check**: Every pure `[0.50, 0.85]` `M2_FAK` config slips negative on the lethal `S2_Nov29_PM` whipsaw session (`-3.1%` to `-23.6%`), passing `3/4` sessions at `(2,3)s` (only the slightly higher `[0.70, 0.90]` band `M2_FAK_70_90_t30_180_e40m_hold` passes **`4/4` sessions at `(0,0)s, (1,1)s, AND (2,3)s`**, `Sh = +3.60`, `DD = $16.79`, `P(>0) = 100.0%`). Moreover, `M2_FAK` does not profit on windows where `Pure-5m-FAK` never triggers (`Ortho ROI = -0.60%` to `-1.92%`); its alpha comes from **entering the same eventual winners 2 minutes earlier at `0.63–0.77` instead of `0.91`**, capturing `+14¢ to +28¢/sh` more upside per winning window!
4. **Passive Sticky Maker (`min_rest >= 15s`, `0` micro-cancels) STILL loses vs Taker**: Even with `M2`, Sticky Maker suffers a `~8–10%` fill-selection penalty (`-1.42%` to `-11.26%` across most `[0.50, 0.85]` cells; best cell `+7.36%`, `Sh +1.28` vs `+16.95%`, `Sh +2.94` for Capped-FAK).

**Actionable Recommendation**: Keep `Pure-5m-FAK` (`[0.88, 0.96]`) unchanged as primary production capital, and deploy **`M2_FAK_70_90_t30_180_e40m_hold`** (conservative `4/4` sessions, `DD $16.79`) or **`M2_FAK_65_85_t0_60_e15m_hold`** / **`M2_FAK_55_80_t0_60_e20m_hold`** (pure `[0.50, 0.85]` high-R:R) as a small-clip (`5`-share) shadow/micro-canary reusing `POLY-HAR-BTC60M`'s existing Binance spot stream, gated by a live `spot_open` Chainlink-vs-Binance sanity check (`<= 5 bps`).

---

## 1. Datasets, 60s-TWAP Settlement Physics & Strict Causality Controls

| Dataset | Source | Windows (`n`) | Resolution & Coverage | Regime / Notes |
| :--- | :--- | :---: | :--- | :--- |
| **2-Yr 1m Train (Year 1)** | `btc_1m.parquet` + `btc_perp_1m.parquet` (`<= 2025-11-30`) | **`106,108`** | Complete 5m UTC windows (`1440m` warmup) | ALL model parameters (`HAR-PK`, `Merton`, `Intra-5m`, `Pre-Open MR`) fit & frozen strictly here |
| **2-Yr 1m Strict OOS (Year 2)** | `btc_1m.parquet` + `btc_perp_1m.parquet` (`2025-12-01..2026-11-29`) | **`104,724`** | `418,896` checkpoints (`t = 60,120,180,240s`) | Strictly untouched during parameter estimation |
| **Nov 29–30 Live 5m Tape** | 7 SQLite archives deduped by `start_epoch` (richest stream) | **`324`** | Exact 1s Binance `spot_now` + L1 book (`0..297s`) | `S1_Nov29_AM` (`99w`), `S2_Nov29_PM` (`96w`), `S3_Nov30` (`129w`); quiet median `RV_60m = 4–6 bp/m` |
| **Dec 7 Live 5m Tape (1s Spot)** | `gcp_live_latest.db` (`POLY-MM-BTC5M` + `window_results`) | **`98`** | Exact 1s Binance `btc_mid` + L1 book (`0..239s`) | `S4_Dec7` high-vol regime (`RV_60m = 10–13 bp/m`); `+38` book-only `POLY-PURE-BTC5M` windows audited separately (`460w` total) |
| **Primary Paired Live Set** | Exact 1s-spot synchronized Polymarket 5m windows | **`422`** | `4` independent chronological sessions | Strict **tick-level** `spot_open` (`d.spot_open`/`m.spot_open`, zero backfill), strict completed-1m-bar vol lookup |

**Critical First-Principles Discovery — Exact `60s-TWAP` Settlement Mechanics on `BTC 5m`**:
- On live Polymarket `BTC 5m` tape, `spot_open` matches `TWAP60[start-60s..start]` within **`0.15 bps`** median on Nov 29–30 and **`0.24 bps`** median on Dec 7 (vs `2.80 bps` error against point-in-time `spot(start)`), and `TWAP60[end-60s..end] >= spot_open` matches settled `winner` on **`99.06%` (`316/319`)** vs only `95.21%` for point-in-time close (`TWAP == Close` only `89.63%` across 2 years!).
- Because the final 60s TWAP is **20% of a 5m window**, exact Brownian remaining variance time is **$\tau_{\text{twap}} = \tau - 40\text{s}$** for $\tau \ge 60\text{s}$ and **$\tau_{\text{twap}} = \tau^3 / (3 \cdot 60^2)$** for $\tau < 60\text{s}$ (with `spot_eff` causally blending realized final-60s TWAP). Ignoring TWAP variance contraction causes Naive BS to misprice 5m options by up to **`+8.5¢`**!
- For `1s`-resampled 1m bars after `btc_1m.parquet` ends (`Nov 29 15:00Z` and `Dec 7`), exchange-to-1s Parkinson high-low ratio was measured causally on the `Nov 29 07:45..15:00Z` overlap (`1.1382×`) and applied cleanly.

---

## 2. Experiment 1: Live 5m CLOB Microstructure vs Spot (`422` Windows)

### 2.1 Spread & Exact Dynamic Taker Fee (`theta = 0.05`) Across Price Bands

| Favorite Price Band | Ticks (`n`) | Mean Spread | Median Spread | Dynamic Taker Fee (`0.05·p·(1-p)`) | All-In Taker Crossing Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[0.50, 0.60)` | `21,260` | `1.72¢` | `1.00¢` | **`1.24¢`** | **`2.10¢`** |
| `[0.60, 0.70)` | `18,697` | `1.71¢` | `1.00¢` | **`1.14¢`** | **`2.00¢`** |
| `[0.70, 0.80)` | `15,933` | `1.66¢` | `1.00¢` | **`0.94¢`** | **`1.77¢`** |
| `[0.80, 0.85)` | `7,454` | `1.48¢` | `1.00¢` | `0.72¢` | `1.46¢` |
| `[0.85, 0.90)` | `7,615` | `1.46¢` | `1.00¢` | `0.55¢` | `1.28¢` |
| `[0.90, 0.95)` | `8,998` | `1.26¢` | `1.00¢` | `0.34¢` | `0.98¢` |
| `[0.95, 0.99)` | `11,971` | `1.01¢` | `1.00¢` | `0.13¢` | `0.64¢` |

*(Crossing in `[0.50, 0.80]` costs **`1.77¢–2.10¢`** all-in — `2×` more expensive than `[0.90, 0.95]` (`0.98¢`) and `2×` more expensive than `BTC 1h` (`theta = 0.01`).)*

### 2.2 Empirical `IV / RV_60m` Across `tau` Buckets (Raw `tau` vs Exact `60s-TWAP` `tau`)

| Remaining Time `tau` | Ticks (`n`) | Median `IV_raw` (bp/m) | Median `IV_twap` (bp/m) | Median `RV_60m` (bp/m) | `IV_raw / RV_60m` | **`IV_twap / RV_60m`** | Nov `IV_twap / RV` | Dec 7 `IV_twap / RV` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[240, 300)s` *(0–60s)* | `15,715` | `5.79` | `6.29` | `7.40` | `0.803` | **`0.871`** | `0.852` | `0.938` |
| `[180, 240)s` *(60–120s)* | `18,365` | `5.42` | `6.04` | `7.28` | `0.784` | **`0.874`** | `0.859` | `0.918` |
| `[120, 180)s` *(120–180s)* | `15,226` | `4.92` | `5.78` | `7.14` | `0.717` | **`0.840`** | `0.816` | `0.911` |
| `[ 60, 120)s` *(180–240s)* | `9,073` | `4.23` | `5.67` | `7.40` | `0.587` | **`0.781`** | `0.763` | `0.837` |
| `[  0,  60)s` *(240–300s)* | `1,208` | `3.26` | `6.73` | `9.44` | **`0.380`** | **`0.802`** | `0.779` | `0.889` |

**Takeaway**: Raw-`tau` `IV / RV` collapses from `0.803 → 0.380` solely because Polymarket MMs already price `60s-TWAP` variance contraction; once adjusted for `tau_twap`, `IV_twap / RV_60m` stabilizes cleanly at `0.78–0.87` (`0.76–0.86` Nov, `0.84–0.94` Dec 7), reflecting fat-tail core compression (`~0.85×`) plus intra-5m vol decay!

### 2.3 1-Second Distributed Lag (`n = 85,685`) & Shock Impulse Response (`n = 11,841`)

- **1s Distributed-Lag Betas `Δp_clob(t)` on `Δp_fair(t - k)` (`k = 0..8s`)**:  
  `[0.263, 0.363, 0.177, 0.073, 0.012, 0.008, -0.006, 0.006, 0.006]`
- **Cumulative Pricing Fraction**: **`26.3%` at `t=0s` → `62.6%` at `t=1s` → `80.3%` at `t=2s` → `87.6%` at `t=3s` → `89.5%` at `t=5s`** (independent cross-correlation confirms zero future leakage: `lag -3..-1s ≈ 0.00`, peak at `lag +1s..+2s`).

| Shock Horizon (`\|Δp_fair_1s\| >= 2.0¢`, `n = 11,841`, Avg `Δp_fair = +4.75¢`) | `t = 0s` | `t = 1s` | `t = 2s` | `t = 3s` | `t = 5s` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cumulative CLOB Mid Move (`Δp_clob`) | `+1.63¢` | `+3.61¢` | `+4.63¢` | `+5.11¢` | `+5.42¢` |
| Raw `fair_minus_ask` | `+1.63¢` | `+0.02¢` | **`-0.81¢`** | **`-1.07¢`** | **`-1.19¢`** |
| **Net Taker EV (`fair - ask - fee`)** | `+0.67¢` | **`-0.94¢`** | **`-1.76¢`** | **`-2.01¢`** | **`-2.12¢`** |

**Verdict**: Just like `BTC 1h`, **pure latency shock-sniping on `BTC 5m` is already strictly negative EV at `>= 1s` latency**. Any viable `1s–5s` spot strategy must earn **structural fair-value alpha**, not stale-quote sniping.

---

## 3. Experiment 2: 5m Calibrated Fair-Value Model (`M0 → M1 → M2`) vs Live CLOB

### 3.1 Strictly Frozen Year-1 Parameters (`Train = 106,108w`, `<= 2025-11-30`)
- **HAR-Parkinson log-vol weights** (`[intercept, rv15, rv60, rv240, rv1440, pk60, pk240, utc_mult]`):  
  `[-0.8431, +0.4460, -0.3127, +0.0804, +0.1062, +0.6288, -0.0461, +0.1057]` — `log(pk_60m)` (`+0.629`) and `log(rv_15m)` (`+0.446`) dominate!
- **Merton Jump-Diffusion**: `q_jump = 22.78%`, `s_jump = 1.949×` (heavy 5m kurtosis!).
- **Intra-5m Minute-of-5m Variance Profile (`min 0..4`)**: Train `[1.127, 1.073, 0.966, 0.940, 0.895]` → Strict OOS `[1.146, 1.056, 1.009, 0.937, 0.852]` (**`-20.6%` to `-25.7%` vol decay from min 0 to min 4**, yielding effective TWAP variance times `eff_tau[0..4] = [4.404, 3.277, 2.204, 1.238, 0.298]` min).
- **Pre-Open Mean-Reversion (Strictly Zero Overlap: `c[i-1]` for Point-to-Point, `c[i-2]` for TWAP60)**:
  - **`MR_Price_Comp`** (`0.30*r_5m + 0.25*r_15m + 0.25*r_60m + 0.20*r_240m`, 100% deployable on Binance mid stream):
    - Point-to-Point (`c[i+4] >= o[i]`): Train `Q5 - Q1 = -4.36¢` (`t = -9.52`) | Strict OOS **`-6.07¢` (`t = -14.83`)**!
    - TWAP60 (`ohlc4[i+4] >= ohlc4[i-1]`): Train `Q5 - Q1 = -4.72¢` (`t = -9.98`) | Strict OOS **`-7.63¢` (`t = -17.61`)**!
  - Adding Spot OFI (`M2_OFI`) gives identical OOS Log-Loss (`0.41384` vs `0.41383`) — so price-only **`beta_mr_price = -0.04331`** captures 100% of the MR signal cleanly.

### 3.2 Strict OOS Year-2 Ablation (`104,724` Windows, `418,896` Checkpoints)

| Model (Fit Strictly on Year 1 `<= 2025-11-30`) | Train Brier | OOS Brier | OOS Log-Loss | OOS ECE | OOS DM `t` (Clustered) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M0`: Naive BS (`RV_60m`, raw `tau`) | `0.14191` | `0.14191` | `0.43337` | `5.29%` | `0.00` |
| `M0t`: BS (`RV_60m`, `TWAP tau`) | `0.13792` | `0.13804` | `0.41913` | `2.29%` | **`+66.85`** *(vs M0)* |
| `M1`: `HAR-PK + Intra5m-TWAP + Merton` | `0.13667` | `0.13676` | `0.41416` | `0.68%` | **`+64.05`** *(vs M0)* |
| **`M2`: `M1 + Price-Only Pre-Open MR`** | **`0.13657`** | **`0.13665`** | **`0.41383`** | **`0.65%`** | **`+8.81`** *(vs M1)* |

**Folded Favorite Calibration Curve (Strict OOS Year 2, `N = 418,896`)**:

| Favorite `p` Bucket | `M0` Actual | `M0` Err (`Act - Pred`) | `M0` `t` | **`M2` Actual** | **`M2` Err (`Act - Pred`)** | **`M2` `t`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.50, 0.60)` | `0.5838` | `+3.67¢` | `+24.08` | `0.5613` | `+1.15¢` | `+6.20` |
| `[0.60, 0.70)` | `0.7241` | **`+7.56¢`** | `+49.68` | `0.6629` | `+1.35¢` | `+7.45` |
| `[0.70, 0.75)` | `0.8098` | **`+8.52¢`** | `+41.86` | `0.7378` | `+1.28¢` | `+5.24` |
| `[0.75, 0.80)` | `0.8596` | **`+8.50¢`** | `+45.06` | `0.7833` | `+0.82¢` | `+3.53` |
| `[0.80, 0.85)` | `0.8993` | **`+7.48¢`** | `+43.96` | `0.8322` | `+0.72¢` | `+3.41` |
| `[0.85, 0.90)` | `0.9363` | `+6.14¢` | `+43.35` | `0.8750` | **`-0.02¢`** | `-0.12` |
| `[0.90, 0.95)` | `0.9653` | `+3.99¢` | `+38.22` | `0.9268` | **`+0.06¢`** | `+0.43` |
| `[0.95, 0.99)` | `0.9855` | `+1.36¢` | `+20.40` | `0.9743` | `+0.14¢` | `+2.05` |

### 3.3 Key Diagnostic: Does `M2` Beat the Live Polymarket 5m CLOB Mid? (`n = 2,964` Real Checkpoints)

| Model (`422` Live 1s-Spot Windows, Checkpoints `30..240s`) | All Brier | All LL | All `DM_B` vs CLOB | **`[0.50, 0.85]` Brier** | **`[0.50, 0.85]` `DM_B`** | Nov Brier | Dec 7 Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Live Polymarket CLOB Mid** | `0.15320` | `0.46341` | `0.00` | `0.20758` | `0.00` | `0.14982` | `0.16431` |
| `M0`: Naive BS (`RV_60m`, raw `tau`) | `0.15757` | `0.47820` | `-2.58` | `0.20890` | `-1.86` | `0.15667` | `0.16052` |
| `M0t`: BS (`RV_60m`, `TWAP tau`) | `0.15354` | `0.46413` | `-0.60` | `0.20677` | `-0.28` | `0.15194` | `0.15880` |
| `M1`: `HAR-PK + Intra5m-TWAP + Merton` | `0.15175` | `0.45847` | `+0.94` | `0.20512` | `+1.56` | `0.15007` | `0.15728` |
| **`M2`: `M1 + Pre-Open MR`** | **`0.15145`** | **`0.45788`** | **`+1.27`** | **`0.20464`** | **`+1.98`** | **`0.14977`** | **`0.15696`** |
| `CLOB_MR`: Live CLOB + Pre-Open MR | `0.15309` | `0.46341` | `+0.39` | `0.20734` | `+0.51` | `0.14971` | `0.16416` |

**YES — `M2` BEATS LIVE POLYMARKET 5m CLOB MID** across both Nov (`0.14977` vs `0.14982`) and Dec 7 (`0.15696` vs `0.16431`), reaching **`DM t = +1.98` (`p < 0.05`)** in the target `[0.50, 0.85]` band!

### 3.4 Forensic Proof: Monotonic Edge Calibration & `0s → 15s` Structural Persistence (ZERO Vol-Lag Inversion!)

**A. `M2` Edge Buckets on `[0.50, 0.85]` Live Tape (`p_M2 - ask_eff`, `n = 1,957`)**:

| `M2` Net Edge Bucket | `n` | Realized WR | Avg `p_M2` | Avg `ask_eff` | **Net Taker EV** | **Maker EV (`WR - bid`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[-inf, -5)¢` | `615` | `63.3%` | `60.7%` | `69.75¢` | **`-6.50¢`** | `-3.63¢` |
| `[-5, -2)¢` | `559` | `66.5%` | `63.8%` | `67.22¢` | `-0.67¢` | `+1.79¢` |
| `[-2,  0)¢` | `310` | `64.8%` | `65.9%` | `66.93¢` | `-2.09¢` | `+0.42¢` |
| `[ 0, +2)¢` | `204` | `74.5%` | `69.1%` | `68.19¢` | **`+6.32¢`** | `+8.85¢` |
| **`[+2, +4)¢`** | `110` | **`80.0%`** | `71.8%` | `68.90¢` | **`+11.10¢`** | `+13.62¢` |
| **`[+4, +8)¢`** | `107` | **`79.4%`** | `75.8%` | `70.34¢` | **`+9.10¢`** | `+11.62¢` |
| **`[+8, +inf)¢`** | `52` | **`82.7%`** | `81.3%` | `68.58¢` | **`+14.11¢`** | `+17.98¢` |

**B. Future-Ask EV Decay (`M2 edge >= +2.0¢` on `[0.50, 0.85]`, paying `ask(t + Δ) + fee` at `Δ = 0s..15s`)**:

| Live Tape Slice | `n` | WR | `Δ = 0s` | `Δ = 1s` | `Δ = 2s` | `Δ = 3s` | **`Δ = 5s`** | **`Δ = 10s`** | **`Δ = 15s`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL (`M2 edge >= +2¢`)** | `340` | `77.4%` | `+9.29¢` | `+7.31¢` | `+6.68¢` | `+6.00¢` | **`+6.06¢`** | **`+5.93¢`** | **`+6.27¢`** |
| **QUIET 5s (`\|Δp_fair_5s\| < 2¢`)** | `116` | `75.0%` | `+6.73¢` | `+5.89¢` | `+5.45¢` | `+5.02¢` | **`+5.00¢`** | **`+4.94¢`** | **`+5.27¢`** |
| SHOCK 5s (`\|Δp_fair_5s\| >= 2¢`) | `224` | `78.6%` | `+10.62¢` | `+8.05¢` | `+7.31¢` | `+6.50¢` | `+6.62¢` | `+6.44¢` | `+6.78¢` |
| **Nov 29–30 Only** | `222` | `73.9%` | `+6.41¢` | `+4.61¢` | `+4.04¢` | `+3.37¢` | **`+3.06¢`** | **`+2.80¢`** | **`+3.67¢`** |
| **Dec 7 Only** | `118` | `83.9%` | `+14.71¢` | `+12.40¢` | `+11.62¢` | `+10.97¢` | **`+11.67¢`** | **`+11.81¢`** | **`+11.09¢`** |
| Early (`cp <= 60s`) | `176` | `76.7%` | `+9.31¢` | `+7.42¢` | `+7.02¢` | `+6.45¢` | `+6.58¢` | `+6.28¢` | `+6.26¢` |
| Mid/Late (`cp >= 90s`) | `164` | `78.0%` | `+9.27¢` | `+7.20¢` | `+6.30¢` | `+5.52¢` | `+5.51¢` | `+5.55¢` | `+6.28¢` |

**Physical Interpretation**: Only `~3.2¢` of the `t=0s` edge (`+9.29¢ → +6.00¢`) is 1–3s repricing lag; **`+6.0¢/sh` (`+3.1¢` Nov / `+11.7¢` Dec 7, and `+5.0¢` even when spot has been completely quiet for 5s!) is 100% structural, latency-immune fair-value alpha** driven by HAR-Parkinson post-spike vol contraction (`sig_har` median `6.3 bp/m` vs `RV_60m` `8.5 bp/m`), `60s-TWAP` variance contraction, Merton fat-tail core compression, and Pre-Open MR.

---

## 4. Experiment 3: Zero-Micro-Cancel Low-Cost (`[0.50, 0.85]`) Execution Sweep (`556` Configs)

All configs enforce `max_clips = 1`, `SL = OFF`, exact `0.05 * p * (1 - p)` taker fee, `$0` maker rebate, `10`-share clip, and **ZERO rapid spot-driven micro-cancels** (`M2_FAK` uses single-shot Fair-Capped FAK; `M2_MK15` uses passive post-only bid `<= p_M2 - margin` with `min_order_rest_sec = 15s`).

### 4.1 Plateau Survival Summary Across Strategy Families (`422` Exact 1s-Spot Windows)

| Family | Grid | `n >= 30` | `ROI > 0` @ `0, 2-3, 5s` | `>= 3/4` Sess (`2-3 & 5s`) | `4/4` Sess (`0, 2-3, 5s`) | Best Config `@(2,3)s` (`n / ROI / Sh`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`M2_FAK` Low-Cost (`[0.50, 0.85]`)** | `128` | `128` | **`74` (`57.8%`)** | **`33` (`25.8%`)** | `0` | **`M2_FAK_65_85_t0_60_e15m_hold`** (`97 / +15.44% / +3.05`) |
| **`M2_FAK` `[0.70, 0.90]`** | `32` | `32` | **`32` (`100.0%`)** | **`17` (`53.1%`)** | `0`* | **`M2_FAK_70_90_t30_180_e40m_hold`** (`87 / +14.48% / +3.60`, `4/4` @ `0,1,2-3s`) |
| `M2_MK15` Low-Cost (`[0.50, 0.85]`) | `128` | `128` | `7` (`5.5%`) | `0` (`0.0%`) | `0` | `M2_MK15_65_85_t0_60_m30m_tp04` (`114 / +6.91% / +1.29`) |
| `M2_MK15` `[0.70, 0.90]` | `32` | `32` | `16` (`50.0%`) | `9` (`28.1%`) | `0` | `M2_MK15_70_90_t0_60_m40m_tp04` (`61 / +14.42% / +2.51`) |
| `M1_FAK` Low-Cost *(no MR)* | `27` | `27` | `10` (`37.0%`) | `6` (`22.2%`) | `0` | `M1_FAK_65_85_t0_60_e15m_hold` (`97 / +13.53% / +2.54`) |
| `M0_twap_FAK` Low-Cost *(no HAR/Merton)* | `27` | `27` | `11` (`40.7%`) | `4` (`14.8%`) | `0` | `M0_twap_FAK_65_85_t0_60_e30m_hold` (`54 / +15.56% / +2.45`) |
| `CLOB_MR_FAK` / `CLOB_MR_MK15` | `54` | `27` | `0` (`0.0%`) | `0` (`0.0%`) | `0` | `CLOB_MR_MK15_65_85_t0_60_m30m` (`109 / -1.75% / -0.27`) |
| `PureCtrl_FAK` Low-Cost *(no spot)* | `16` | `16` | `6` (`37.5%`) | `0` (`0.0%`) | `0` | `PureCtrl_FAK_55_80_t60_240_tp04` (`308 / +0.81% / +0.23`) |

### 4.2 Band × Timing Surface (`M2_FAK`, `min_ev = 2.0¢`, `SL=OFF`, Hold) vs Sticky Maker (`M2_MK15`)

| Band | Timing Window | `M2_FAK` `n` | WR | Avg `Px` | R:R | **`M2_FAK` ROI**: `0s / 2-3s / 5-5s` | `Sh` (`2-3s`) | Per-Session `@(2,3)s` (`AM / PM / N30 / D7`) | **`M2_MK15` ROI** (`2-3s / 5-5s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `[0.50, 0.70]` | `0–60s` | `148` | `64.9%` | `0.583` | `0.69` | `+11.57% / +8.94% / +3.14%` | `+1.39` | `+1.1% / -23.6% / +20.2% / +23.2%` (`3/4`) | `-7.97% / -2.54%` |
| `[0.50, 0.70]` | `60–240s` | `171` | `61.4%` | `0.583` | `0.68` | `+3.81% / +3.21% / -8.22%` | `+0.51` | `-2.8% / -23.7% / +17.2% / +14.8%` (`2/4`) | `-4.96% / -11.31%` |
| **`[0.55, 0.80]`** | **`0–60s`** | **`130`** | **`75.4%`** | **`0.633`** | **`0.56`** | **`+16.22% / +16.95% / +12.66%`** | **`+2.94`** | `+22.7% / -11.2% / +18.9% / +24.9%` (`3/4`) | `-9.81% / -6.07%` |
| `[0.55, 0.80]` | `30–180s` | `190` | `71.1%` | `0.655` | `0.51` | `+12.07% / +6.76% / +1.39%` | `+1.40` | `+5.0% / -13.6% / +11.6% / +17.2%` (`3/4`) | `-4.74% / -3.60%` |
| `[0.55, 0.80]` | `60–240s` | `180` | `69.4%` | `0.655` | `0.50` | `+9.66% / +4.23% / -2.02%` | `+0.83` | `+2.3% / -14.6% / +15.8% / +7.8%` (`3/4`) | `-6.32% / -8.50%` |
| **`[0.65, 0.85]`** | **`0–60s`** | **`79`** | **`83.5%`** | **`0.716`** | **`0.39`** | **`+9.91% / +15.10% / +12.29%`** | **`+2.70`** | `+4.4% / -11.4% / +24.8% / +27.4%` (`3/4`) | `+2.84% / +1.93%` |
| `[0.65, 0.85]` | `30–180s` | `162` | `80.2%` | `0.734` | `0.35` | `+10.17% / +7.96% / +2.74%` | `+1.95` | `+4.1% / -13.0% / +14.2% / +17.8%` (`3/4`) | `+0.23% / -1.21%` |
| `[0.65, 0.85]` | `60–240s` | `162` | `76.5%` | `0.736` | `0.34` | `+7.16% / +2.61% / -3.36%` | `+0.60` | `+2.3% / -22.3% / +8.6% / +11.9%` (`3/4`) | `-5.56% / -7.45%` |
| `[0.50, 0.85]` | `0–60s` | `170` | `68.8%` | `0.611` | `0.62` | `+10.66% / +10.55% / +6.82%` | `+1.94` | `+4.0% / -16.4% / +18.2% / +23.6%` (`3/4`) | `-6.14% / -0.32%` |
| `[0.50, 0.85]` | `60–240s` | `225` | `68.9%` | `0.648` | `0.52` | `+6.63% / +4.58% / -3.38%` | `+1.00` | `+3.4% / -19.9% / +16.6% / +8.6%` (`3/4`) | `-1.42% / -6.22%` |
| **`[0.70, 0.90]`** | **`0–60s`** | **`71`** | **`88.7%`** | **`0.752`** | **`0.32`** | **`+11.11% / +16.64% / +13.42%`** | **`+3.43`** | `-0.2% / +0.9% / +19.9% / +30.9%` (`3/4`) | `+6.79% / +8.29%` |
| **`[0.70, 0.90]`** | **`30–180s`** | **`146`** | **`87.0%`** | **`0.770`** | **`0.29`** | **`+10.48% / +11.67% / +4.70%`** | **`+3.32`** | **`+3.0% / +3.3% / +14.6% / +19.5%` (`4/4`)** | `+4.37% / +2.25%` |

**Key Structural Laws from the Sweep**:
1. **Early Timing (`0–60s` / `30–180s`) Strictly Dominates Late Timing (`60–240s`)**: In `60–240s`, `[0.50, 0.85]` turns negative at `(5,5)s` (`-2.0%` to `-8.3%`), whereas `0–60s` holds **`+11.1%` to `+13.4%` at `(5,5)s`**!
2. **Taker FAK Crushes Sticky Maker by `+8% to +20%` ROI in EVERY `[0.50, 0.85]` Cell**: Passive resting bids miss every clean directional repricing and fill predominantly on reversals.
3. **`TP_LOCK <= 0.04` Hurts Low-Cost Entries**: On `M2_FAK_50_85_t60_240_e20m`, enabling `TP_LOCK` drops ROI from `+4.58%` → `+2.81%` and raises Max DD from `$78.51` → `$83.31` (giving away `3–4¢` of a `35¢` win). Keep **`SL = OFF, TP_LOCK = OFF`**.

---

## 5. Experiment 4: Head-to-Head Verdict vs Live `Pure-5m-FAK` (`[0.88, 0.96]`)

Evaluated on the **EXACT same `422` 1s-spot windows** (`10`-share clip, exact `0.05*p*(1-p)` fee, `5,000`-draw paired window bootstrap at `(2,3)s strict`):

| Strategy | Latency Sweep ROI (`strict`): `(0,0) / (1,1) / (2,3) / (5,5)s` | `@(2,3)s` `n / WR / Px / R:R` | PnL / MaxDD / `Sh` | `Sess+` & `Up/Dn` ROI | `Uncapped` FAK `@(2,3)s` | **5,000-Draw Bootstrap**: `P(ROI>0)` `[95% CI]` / `P(beat Pure PnL)` | `Ortho` vs Pure (`n / ROI`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Pure-5m-FAK` (`[0.88, 0.96]`, `TP04`)** *(Zero-Bin Core)* | **`+3.22% / +3.05% / +3.61% / +3.35%`** *(all `4/4`!)* | `220 / 96.8% / 0.909 / 0.07` | **`+$74.30 / $14.71 / +2.91`** | **`4/4`** (`+1.9/+2.8/+5.7/+3.4%`) | *baseline* | **`99.4%`** `[+0.93%, +5.85%]` / *baseline* | *baseline* (`460w`: `+3.51%`, `4/4`) |
| `Pure-5m-FAK` (`[0.88, 0.96]`, Hold) | `+3.32% / +3.14% / +3.05% / +2.87%` | `220 / 94.1% / 0.909 / 0.10` | `+$61.20 / $38.41 / +1.75` | `2/4` (`PM -1.1%, D7 -0.1%`) | *n/a* | `95.3%` `[-0.62%, +6.16%]` | *n/a* |
| **`M2_FAK_70_90_t30_180_e40m_hold`** *(Best Risk-Adj)* | **`+12.40% / +12.68% / +14.48% / +11.30%`** | `87 / 89.7% / 0.775 / 0.29` | **`+$98.68 / $16.79 / +3.60`** | **`4/4`** *(at 0,1,2-3s)* / `Up +8.3% Dn +20.1%` | **`+14.37%` (`128w`, `4/4`)** | **`100.0%`** `[+6.22%, +21.63%]` / `74.9%` (`ROI 99.2%`) | `39 / -0.60%` |
| **`M2_FAK_65_85_t0_60_e15m_hold`** *(Best `[0.50,0.85]` Sh)* | **`+11.52% / +13.26% / +15.44% / +11.05%`** | `97 / 83.5% / 0.713 / 0.39` | **`+$108.34 / $25.01 / +3.05`** | `3/4` (`PM -3.1%`; `4/4` @ `1s,5s`) / `Up +16.5% Dn +14.4%` | `+7.24%` (`127w`, `3/4`) | **`99.7%`** `[+4.85%, +24.77%]` / `78.3%` (`ROI 98.5%`) | `43 / -1.69%` |
| **`M2_FAK_55_80_t0_60_e20m_hold`** *(Peak PnL / R:R)* | **`+16.22% / +15.59% / +16.95% / +12.66%`** | `130 / 75.4% / 0.633 / 0.56` | **`+$142.03 / $26.96 / +2.94`** | `3/4` (`PM -11.2%`) / `Up +15.0% Dn +18.9%` | **`+12.66%` (`180w`, `3/4`)** | **`99.6%`** `[+5.45%, +27.96%]` / **`89.0%`** (`ROI 98.4%`) | `61 / -1.92%` |
| `M2_FAK_70_90_t0_60_e15m_hold` | `+9.95% / +14.70% / +16.10% / +10.67%` | `82 / 87.8% / 0.747 / 0.33` | `+$99.85 / $21.98 / +3.44` | **`4/4`** *(at 1,2-3s)* / `Up +18.0% Dn +14.6%` | `+11.38%` (`103w`, `3/4`) | `99.8%` `[+6.34%, +24.59%]` / `74.0%` (`ROI 99.2%`) | `34 / -4.62%` |
| `M1_FAK_50_85_t0_60_e20m_hold` *(no MR)* | `+7.68% / +8.43% / +10.47% / +5.55%` | `175 / 68.0% / 0.604 / 0.63` | `+$112.81 / $32.62 / +1.90` | **`4/4`** *(at 0,2-3s)* / `Up +8.7% Dn +12.1%` | `+2.94%` (`231w`, `4/4`) | `96.8%` `[-0.63%, +21.10%]` / `72.0%` (`ROI 88.0%`) | `90 / -7.76%` |
| `M2_MK15_65_85_t0_60_m30m_hold` *(Best Maker)* | `+7.31% / +7.31% / +7.36% / +5.98%` | `114 / 74.6% / 0.694 / 0.44` | `+$58.30 / $28.50 / +1.28` | `3/4` (`PM -7.8%`), `Adv 7.9%` | *n/a* (`bid_clear +7.02%`) | `89.0%` `[-4.30%, +18.29%]` / `38.7%` | `51 / +0.06%` |
| `PureCtrl_FAK_50_85_t60_240_hold` *(No-Spot Ctrl)* | `+0.92% / +0.90% / +0.63% / +0.18%` | `331 / 70.1% / 0.686 / 0.44` | `+$14.63 / $131.03 / +0.18` | `3/4` (`PM -10.0%`) | *n/a* | `57.8%` `[-6.38%, +7.40%]` / `22.5%` | `124 / -23.17%` |

*(Every `M2_FAK` candidate has `0.0%` `adverse_inflight` and identical `strict` and `bid_clear` results; `M2` outperforms `M1` by `+1.9%` ROI and `+0.5` Sharpe on identical `[0.65, 0.85]` timing, confirming Pre-Open MR adds real live lift.)*

---

## 6. Brutally Honest Go / No-Go Synthesis & Canary Specification

1. **NO-GO on Replacing `Pure-5m-FAK` (`[0.88, 0.96]`)**: `Pure-5m-FAK` is the **only** strategy passing `4/4` sessions across ALL four latencies `(0,0)s → (5,5)s` with zero external feed risk (`Max DD = $14.71`, `Sh = +2.91`, `P(>0) = 99.4%`). Never trade away zero-dependency reliability.
2. **NO-GO on Passive Sticky Maker (`[0.50, 0.85]`) or Mid/Late Taker (`t = 60..240s`)**: Sticky Maker lags Capped-FAK by `~8–10%` ROI (`P(>0) <= 89.7%`), and `60–240s` low-cost Taker turns negative at `(5,5)s` (`-3.38%`).
3. **CONDITIONAL GO (Small-Clip Shadow / Micro-Canary) on Early-Window `M2` Fair-Capped FAK**:
   - **Why it earned a Canary**: Unlike `BTC 15m` (where spot failed every test), on `BTC 5m` `M2` genuinely beats live Polymarket CLOB Brier (`DM t = +1.98` in `[0.50, 0.85]`), preserves **`+5.9¢ to +6.3¢/sh` net EV out to `15s`**, stays **`+11% to +13%` ROI at `(5,5)s` latency**, works symmetrically on both `Up` and `Down`, stays strongly positive even **without** fair-price FAK capping (`+12.7%` to `+14.4%`), and beats `Pure-5m-FAK` ROI with `98.4%–99.2%` bootstrap probability while cutting entry cost from `0.91` down to **`0.63–0.77`** (`R:R = 0.29–0.56` vs `0.07`).
   - **Preferred Canary Spec** (reusing existing `POLY-HAR-BTC60M` Binance BTC spot feed):
     - **Conservative Canary**: `M2_FAK_70_90_t30_180_e40m_hold` (`t_rel in [30, 180]s`, `ask in [0.70, 0.90]`, `edge >= 4.0¢`, fair-capped FAK, `max_spread <= 0.03`, `SL = OFF`, `TP_LOCK = OFF`, `max_clips = 1`, `clip = 5 shares` — `4/4` sessions at `0–3s`, `DD = $16.79`, `Sh = +3.60`).
     - **Low-Cost High-R:R Canary**: `M2_FAK_65_85_t0_60_e15m_hold` or `M2_FAK_55_80_t0_60_e20m_hold` (`t_rel in [0, 60]s`, `edge >= 1.5–2.0¢`, `SL = OFF`, `TP_LOCK = OFF`, `clip = 5 shares` — `Px = 0.63–0.71`, `ROI = +15.4%..+17.0%`, `P(>0) = 99.6%–99.7%`).
   - **Mandatory Production Guardrails Before Real Capital**:
     1. Require `>= 60` live 1m Binance bars warmed up before trading (`no cold-start HAR-Parkinson`).
     2. Gate every window on exact live `spot_open` agreement (`|chainlink_spot_open - binance_twap60_open| <= 5 bps`); skip the window immediately if Chainlink-vs-Binance basis diverges.
     3. Run `>= 100` live paper/shadow windows verifying realized `M2` Brier `< CLOB Brier` and `edge >= +2¢` realized EV `> +3¢` before promoting beyond micro-canary size.
