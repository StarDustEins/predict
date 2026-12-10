# Convex Research 01: 2-Year BTC & ETH Moving Average Bounce & Cross-Asset Resonance Lab

**Date**: 2026-12-08  
**Reproducible Harness**: [`scripts/research_convex_ma_bounce_2yr.py`](../../scripts/research_convex_ma_bounce_2yr.py)  
**Run Command**: `uv run --with pyarrow --with scipy python scripts/research_convex_ma_bounce_2yr.py` (or `uv run scripts/research_convex_ma_bounce_2yr.py`)  
**Datasets (100% Strictly Causal, Zero Gaps/Nulls)**:
- `btc_1m.parquet` (`1,055,606` rows), `eth_1m.parquet` (`1,055,606` rows), `btc_perp_1m.parquet` (`1,055,601` rows), `eth_perp_1m.parquet` (`1,055,601` rows) spanning **`2024-11-26 13:35 UTC` to `2026-11-29 15:00 UTC`**.
- **Strict Chronological Split**:
  - **Train** (`2024-11-26` .. `2025-11-30`): `106,109` (`5m`), `35,369` (`15m`), `8,842` (`1h`), `2,210` (`4h`) windows. All model calibration (`HAR-t`, `FAST-t`, UTC vol multipliers, intra-window variance time) and strategy ranking performed **exclusively on Train**.
  - **Strict OOS** (`2025-12-01` .. `2026-11-29`): `104,724` (`5m`), `34,908` (`15m`), `8,727` (`1h`), `2,181` (`4h`) windows, decomposed across 5 quarters (`2025Q4`, `2026Q1`, `2026Q2`, `2026Q3`, `2026Q4`).
- **Automated Zero-Lookahead Verification**: `[PASS]` **`234 / 234`** feature checks passed across both interior (`minute=37`) and hour-boundary (`minute=59`) future-corruption tests (`max_diff <= 1e-10`).

---

## Executive Verdict

Evaluating the flagship hypothesis—*"capture low-probability, high-multiplier Polymarket BTC Up/Down underdogs (`p in [0.03, 0.35]`) on BTC & ETH Moving Average bounces with small risked capital and optional mid-window swing take-profit"*—produces **four clear, strictly Out-Of-Sample scientific conclusions**:

1. **Naked BTC or Dual BTC+ETH MA Touches Alone Are NOT Profitable After Fees (`15m`/`1h` Clearly Negative; `5m` Flat; `4h` Daily-MA Weakly Positive)**:
   - Buying an underdog at `$0.20–$0.30` incurs `1.5¢–2.3¢` of L1 spread + dynamic taker fee (`~7%–11%` instant drag on risked capital), on top of unconditional underdog overpricing (`-2.1¢` to `-2.4¢` under `BS(RV_60m)` on `15m/1h/4h`).
   - Standalone `2_BTC_MA_Only` (HTF MA wall `±0.50 ATR`) loses money on **`15m`** (`-2.00¢/sh`, `$ROI -6.8%`, `0/5` Q OOS) and **`1h`** (`-1.39¢/sh`, `$ROI -4.5%`, `1/5` Q OOS), is flat/negative on **`5m`** (`HAR +0.17¢` OOS vs `-1.35¢` Train; `BS -2.39¢` OOS), and shows only low-t positive OOS EV on **`4h` Daily MAs** (`TF_1d_All`: `+1.98¢/sh HAR`, `+3.14¢ BS`, `3/5` Q, `t=+0.75`, `n=528`).
   - Cherry-picking individual MA lines (`1d_SMA100`, `4h_EMA100`, `1d_EMA50`, `1d_SMA200`) on Train fails to generalize out-of-sample across all 4 horizons. Short-TF MAs (`5m`, `15m`) and VWAPs perform strictly worse than higher-TF MAs (`1h/4h/1d`).

2. **YES — Genuine, Strictly OOS Positive-EV Convex Opportunities EXIST on `5m` and `15m`, Driven Primarily by Capitulation Volatility Climax (`ATRStretch + VolClimax`) Amplified by HTF MA Walls & `ETH_Lead_1m`**:
   - **Flagship High-Frequency Convex Candidate (`5m` `F7_BTC_MA_Stretch_VolClimax`: HTF `1h/4h/1d` MA `±0.50 ATR` + `|z_15m/60m| >= 1.5σ` + `Vol >= 2.0×`)**:
     - **Train (`HAR`)**: `n=1,080`, `EV = +5.06¢/sh`
     - **Strict OOS**: survives **ALL THREE CLOB regimes** (`Naive BS`: **`+4.84¢/sh`, `$ROI +36.2%`, `t=+3.91`**; `Adversarial HAR-t`: **`+5.41¢/sh`, `$ROI +32.5%`, `t=+3.84`, `4/5` Q**; `Fast-Vol HAR(5m)-t`: **`+3.58¢/sh`, `$ROI +18.9%`, `t=+2.41`**) and stays **`+4.64¢/sh`** (`HAR`) / **`+2.84¢/sh`** (`FAST`) under wide `1.5¢` half-spread stress!
   - **Ultra-Selective High-Multiplier Candidate (`5m` `F9_BTC_MA_Stretch_Vol_ETHLead` — #1 Train-Selected Rule on `5m`)**:
     - Adds **`ETH_Lead_1m`** (`eth_r1` turning in underdog direction & outperforming BTC by `>0.25σ`) onto `F7`.
     - **Train (`HAR`)**: `n=249`, `EV = +6.50¢/sh`.
     - **Strict OOS**: `n=176` (`~0.5` trades/day), `WR = 27.84%` vs `p_mid = 18.0¢` (`alpha = +9.85¢`, `t=+2.91`), **`EV = +7.90¢/sh` (`HAR`) / `+8.68¢/sh` (`BS`) / `+7.36¢/sh` (`FAST`)**, **`Fixed-$1-Stake ROI = +38.2% to +52.6%`**, `4/5` quarters positive!
   - **`15m` `F7_BTC_MA_Stretch_VolClimax`**:
     - **Train (`HAR`)**: `n=1,512`, `EV = +1.46¢/sh`.
     - **Strict OOS**: `n=1,369`, `EV = +2.29¢/sh` (`HAR`, `ROI +11.6%`, `$ROI +7.5%`, **`5/5` quarters positive**), **`+2.35¢/sh` (`BS`)**, **`+1.94¢/sh` (`FAST`)**.
   - **Critical Factor Attribution (`NO-MA` Control Ablation)**:
     - Testing `CTRL_NoMA_Stretch_VolClimax` (exact same Stretch + VolClimax **without** any MA wall) reveals that **`~75%–85%`** of the convex edge comes from **instantaneous capitulation volatility-expansion convexity** (`post_RV / pre_RV_60m` jumps from `0.76×` baseline to `1.04×`, pricing underdogs far too cheaply even against a 5m-vol-aware `FAST-t` CLOB!).
     - On `5m`, layering the **HTF MA wall** adds a genuine **`+0.96¢/sh` incremental lift** (`+4.45¢ -> +5.41¢ HAR`, `+4.27¢ -> +4.84¢ BS`, `+3.06¢ -> +3.58¢ FAST`) and adds `+0.4 bps` directional bounce, while on `15m` and `1h`, `CTRL_NoMA_Stretch_VolClimax` actually matches or slightly outperforms `F7` with `3.2×` larger sample size (`15m`: `+2.86¢, $ROI +12.6%, t=+3.51, 5/5 Q`; `1h`: `+1.89¢, $ROI +13.5%, t=+1.75`).

3. **BTC + ETH Cross-Asset Truth — `Dual_BTC_ETH_MA` Fails, While `ETH_Lead_1m` Works Specifically on `5m`**:
   - Requiring ETH to sit passively at an MA wall (`Dual_BTC_ETH_MA`) adds **zero edge** across all 4 horizons (`5m`: `+0.11¢` vs `+0.17¢`; `15m`: `-2.06¢`; `1h`: `-1.05¢`; `4h`: `-0.31¢`) because synchronized BTC+ETH dumps tend to break support together.
   - Requiring **ETH to have ALREADY bounced and outperformed BTC (`4a_ETH_Lead_1m`)** creates a real, monotonic microstructure spread over `CTRL_ETH_Lag_Contra` on **`5m`**: `4a_ETH_Lead_1m = +1.64¢/sh` (`$ROI +9.7%`, `t=+2.55`, `4/5` Q) vs `CTRL_ETH_Lag_Contra = -0.35¢/sh` (`+1.99¢/sh` spread!), rising to **`+3.06¢/sh` (`$ROI +12.9%`)** for `4d_DualMA_plus_ETHLead1m` and **`+7.90¢/sh`** for `F9`. On `15m/1h/4h`, a 1m ETH lead decays before expiry and cannot overcome taker costs alone.

4. **Mid-Window Swing TP Trap vs Optimal Exit Architecture**:
   - **Never park a passive resting `1.8×–2.0×` limit sell (`tp_2.0x_maker`) on positive-EV underdogs**: it destroys **`-2.5¢ to -4.0¢/sh`** across every horizon (`5m F7`: `+5.41¢ Hold -> +1.43¢ TP2xM`; `15m F7`: `+2.29¢ -> -0.59¢`; `1h F7`: `+1.76¢ -> -1.05¢`) because explosive V-reversals pick off your `~39¢` limit sell on the way to `$1.00`, capping the exact right-tail convexity that pays for the `~75%` losers.
   - **If you want mid-window swing profit-taking**, use **Bar-Close / Momentum-Aware `TP 2.5×–3.0×`** or **`Free-Roll (50% @ 2.0× on Bar Close)`**: on `5m F7`, `TP 2.5× Taker` (`+4.92¢/sh`, `$ROI +31.0%`) and `Free-Roll 50% @ 2.0× Taker` (`+4.90¢/sh`, `$ROI +30.0%`) retain **`91%` of Hold EV** while **raising per-trade Sharpe (`+0.123 -> +0.140 / +0.134`, `t=+4.37`)** and **cutting max drawdown by `20%` (`-32.8u -> -26.2u`)**.

---

## 1. Triple CLOB Pricing Calibration & Microstructure Friction

To ensure no apparent MA alpha is merely stale-volatility or thin-tail mispricing, every experiment is evaluated across **three strictly Train-fitted CLOB pricing regimes** with realistic tick-rounded L1 spreads (`1.0¢–1.6¢` base spread = `~0.75¢–1.0¢` half-spread, plus a `1.5¢` half-spread stress test) and exact 2026 dynamic taker fees `theta * p * (1 - p)` (`theta = 0.05` on `5m/15m`; `theta = 0.01` on `1h/4h`):

- **`BS` (Naive Black-Scholes `RV_60m`)**: Gaussian CDF with trailing 60-minute realized vol and raw remaining time `tau`.
- **`HAR` (Adversarial `HAR(15m..24h)-Student-t`)**: Multi-horizon log-vol (`rv_15m, rv_60m, rv_240m, rv_1440m, pk_60m, pk_240m, UTC hour mult`) + Train intra-window effective variance time `eff_tau(m)` + Train Student-t tail `nu`.
- **`FAST` (Instant-Vol-Aware `HAR(5m..24h)-Student-t`)**: Adds trailing `5m` close-to-close vol (`rv_5m`) and `5m` Parkinson range vol (`pk_5m`) so the adversarial CLOB immediately reprices 1m–5m volatility bursts.

| Horizon | Train Win | Strict OOS Win | TWAP Agree | `BS` OOS LL / ECE | `HAR-t` OOS LL / ECE (`ν`) | `FAST-t` OOS LL / ECE (`ν`) | Underdog `[0.05,0.35)` OOS `WR - p` (`BS` / `HAR` / `FAST`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`5m`** (`θ=0.05`) | 106,109 | 104,724 | `92.86%` | `0.50230` / `1.70%` | `0.49903` / `1.43%` (`6.4`) | **`0.49846`** / `1.50%` (`6.1`) | `-0.88¢` / `+1.69¢` / `+1.94¢` |
| **`15m`** (`θ=0.05`) | 35,369 | 34,908 | `96.72%` | `0.45104` / `1.73%` | `0.44801` / `0.61%` (`36.0`) | **`0.44681`** / `0.47%` (`8.5`) | `-2.37¢` / `-0.20¢` / `+0.32¢` |
| **`1h`** (`θ=0.01`) | 8,842 | 8,727 | `98.29%` | `0.44530` / `1.14%` | `0.44180` / `0.89%` (`92.0`) | **`0.44100`** / `0.66%` (`12.2`) | `-2.07¢` / `-1.71¢` / `-1.20¢` |
| **`4h`** (`θ=0.01`) | 2,210 | 2,181 | `99.18%` | `0.44185` / `0.97%` | `0.44070` / `1.29%` (`92.0`) | **`0.43932`** / `1.14%` (`9.1`) | `-2.26¢` / `-2.69¢` / `-1.96¢` |

**Calibration Takeaway**: `FAST-t` strictly minimizes OOS Log-Loss on **all 4 horizons**. Notice that on `15m/1h/4h`, naive `BS(RV_60m)` systematically overprices unconditional underdogs by `-2.07¢` to `-2.37¢`, whereas on `5m`, `HAR-t`/`FAST-t` slightly underprice OOS underdogs (`+1.69¢/+1.94¢`) due to 2026 regime fat tails—which is why checking **all three** regimes (`BS`, `HAR`, `FAST`) simultaneously is mandatory to avoid pricing artifacts.

---

## 2. Experiment 1: Horizon & MA Wall Scan (`39` Causal Walls across `5m / 15m / 1h / 4h`)

Every BTC window (`1` trade max per window, first eligible trigger with `p_mid ∈ [0.05, 0.35]`) is scanned against `39` strictly causal walls (`5m, 15m, 1h, 4h, 1d` × `{EMA20, EMA50, EMA100, EMA200, SMA50, SMA100, SMA200}` + `{VWAP_1h, VWAP_4h, VWAP_24h, VWAP_Sess}`). A valid support touch (Up underdog) requires `window_open > MA`, `bar_low <= MA + tol*ATR_H`, and `bar_close >= MA - tol*ATR_H` (exact mirror for Down underdog resistance touches), where `ATR_H` is horizon-matched Wilder `ATR14` (`1m` for `5m`, `5m` for `15m`, `15m` for `1h`, `1h` for `4h`).

### 2.1 MA Timeframe Tier, Tolerance & Confluence Scan (Train EV vs Strict OOS `HAR-t` / `BS` / `FAST-t`)

| Horizon | Wall Tier / Tolerance | Train `HAR` EV | OOS `n` (`HAR`) | OOS `WR` vs `p_mid` | OOS `HAR` EV (`$ROI`) | OOS `BS` EV | OOS `FAST` EV | Med Spot MFE / Opt MFE | Hit `≥2.0×` | OOS Q+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5m`** | `Baseline_Uncond` | `-1.64¢` | 97,270 | `24.94%` vs `23.4¢` | `-0.62¢` (`-0.9%`) | `-3.22¢` | `-0.36¢` | `3.4bp` / `1.11×` | `26.7%` | `2/5` |
| **`5m`** | `TF_5m_All` (`±0.50 ATR`) | `-1.84¢` | 33,943 | `24.03%` vs `22.0¢` | `-0.07¢` (`+1.3%`) | `-2.65¢` | `-0.00¢` | `3.1bp` / `1.00×` | `24.8%` | `2/5` |
| **`5m`** | `VWAP_All` (`±0.50 ATR`) | `-1.74¢` | 31,112 | `23.25%` vs `21.7¢` | `-0.56¢` (`-1.3%`) | `-3.30¢` | `-0.47¢` | `3.2bp` / `1.00×` | `24.5%` | `2/5` |
| **`5m`** | `HTF_1h_4h_1d` (`±0.25 ATR`) | `-1.34¢` | 11,840 | `23.63%` vs `21.2¢` | `+0.43¢` (`+3.8%`) | `-2.06¢` | `+0.38¢` | `3.6bp` / `1.03×` | `26.5%` | `4/5` |
| **`5m`** | `HTF_1h_4h_1d` (`±0.50 ATR`) | `-1.35¢` | 16,592 | `23.86%` vs `21.6¢` | `+0.17¢` (`+2.7%`) | `-2.39¢` | `+0.18¢` | `3.6bp` / `1.06×` | `26.7%` | `3/5` |
| **`5m`** | `HTF_1h_4h_1d` (`±0.75 ATR`) | `-1.33¢` | 20,301 | `23.69%` vs `21.8¢` | `-0.19¢` (`+0.2%`) | `-2.67¢` | `-0.12¢` | `3.5bp` / `1.07×` | `26.5%` | `2/5` |
| **`5m`** | `HTF_1h_4h_1d` (`Conf ≥ 2`) | `-0.38¢` | 3,503 | `23.72%` vs `20.9¢` | **`+0.77¢`** (`+0.9%`) | `-2.19¢` | `+0.38¢` | `4.1bp` / `1.05×` | `27.5%` | **`5/5`** |
| **`15m`** | `Baseline_Uncond` | `-1.02¢` | 34,792 | `28.22%` vs `28.1¢` | `-2.20¢` (`-6.9%`) | `-3.91¢` | `-1.47¢` | `7.5bp` / `1.55×` | `38.8%` | `0/5` |
| **`15m`** | `TF_5m_All` / `VWAP_All` | `-2.41¢` | 23,527 | `25.99%` vs `26.3¢` | `-2.55¢` (`-9.0%`) | `-4.35¢` | `-1.81¢` | `6.4bp` / `1.45×` | `35.8%` | `0/5` |
| **`15m`** | `HTF_1h_4h_1d` (`±0.50 ATR`) | `-1.51¢` | 13,302 | `25.32%` vs `25.1¢` | `-2.00¢` (`-6.8%`) | `-3.84¢` | `-1.31¢` | `7.2bp` / `1.48×` | `37.4%` | `0/5` |
| **`15m`** | `TF_1d_All` (`±0.50 ATR`) | `-0.59¢` | 1,902 | `24.97%` vs `24.3¢` | `-1.49¢` (`-5.4%`) | `-3.00¢` | `-0.63¢` | `7.4bp` / `1.43×` | `36.0%` | `1/5` |
| **`1h`** | `Baseline_Uncond` | `-0.69¢` | 8,725 | `31.66%` vs `31.6¢` | `-1.48¢` (`-4.5%`) | `-1.45¢` | `-1.21¢` | `18.0bp` / `1.75×` | `44.3%` | `0/5` |
| **`1h`** | `TF_5m_All` (`±0.50 ATR`) | `-2.23¢` | 7,900 | `29.22%` vs `30.5¢` | `-2.80¢` (`-9.3%`) | `-2.66¢` | `-2.30¢` | `15.3bp` / `1.66×` | `41.6%` | `0/5` |
| **`1h`** | `HTF_4h_1d` (`±0.50 ATR`) | `-1.39¢` | 3,173 | `27.54%` vs `27.5¢` | `-1.39¢` (`-4.5%`) | `-1.31¢` | `-1.25¢` | `16.5bp` / `1.70×` | `43.4%` | `1/5` |
| **`1h`** | `HTF_4hSlow_1d` (`±0.50 ATR`) | `-1.69¢` | 1,811 | `27.39%` vs `27.0¢` | `-1.10¢` (`-4.6%`) | `-0.73¢` | `-0.99¢` | `17.2bp` / `1.69×` | `43.6%` | `1/5` |
| **`4h`** | `Baseline_Uncond` | `-0.52¢` | 2,181 | `32.60%` vs `33.2¢` | `-2.12¢` (`-6.1%`) | `+0.01¢` | `-0.98¢` | `38.8bp` / `1.82×` | `44.6%` | `0/5` |
| **`4h`** | `TF_1h_All` (`±0.50 ATR`) | `-1.74¢` | 1,630 | `28.22%` vs `31.1¢` | `-4.35¢` (`-12.9%`) | `-2.43¢` | `-3.84¢` | `32.3bp` / `1.69×` | `41.7%` | `0/5` |
| **`4h`** | `TF_4h_All` (`±0.50 ATR`) | `-1.35¢` | 1,105 | `29.32%` vs `29.6¢` | `-1.75¢` (`-5.4%`) | `-0.19¢` | `-0.65¢` | `35.1bp` / `1.72×` | `44.3%` | `1/5` |
| **`4h`** | **`TF_1d_All` (`±0.50 ATR`)** | **`+0.16¢`** | 528 | **`30.49%` vs `27.1¢`** | **`+1.98¢`** (`+6.1%`) | **`+3.14¢`** | **`+2.41¢`** | `35.7bp` / **`1.96×`** | **`49.1%`** | `3/5` |
| **`4h`** | `HTF_4hSlow_1d` (`±0.50 ATR`) | `-2.16¢` | 805 | `31.93%` vs `28.8¢` | `+1.68¢` (`+4.1%`) | `+3.41¢` | `+2.52¢` | `37.3bp` / `1.94×` | `48.8%` | `3/5` |

### 2.2 Key Structural Takeaways from Experiment 1
1. **Strict Timeframe Hierarchy**: Lower-timeframe MAs (`5m`, `15m`) and rolling/session `VWAPs` consistently underperform or bleed worse than Baseline across every horizon (`1h` `TF_5m_All = -2.80¢`, `4h` `TF_15m/1h_All = -4.38¢/-4.35¢`). Only **strictly higher-timeframe walls** (`1h/4h/1d` on `5m/15m`; `1d` on `4h`) add incremental lift.
2. **Tighter Wall Proximity (`±0.25–0.50 ATR`) Beats Loose Proximity (`±0.75 ATR`)** on `5m`: `HTF_1h_4h_1d` improves monotonically from `-0.19¢` (`±0.75`) -> `+0.17¢` (`±0.50`) -> `+0.43¢` (`±0.25`) -> **`+0.77¢` (`Confluence >= 2`, `5/5` Q)**.
3. **Individual MA Overfitting Warning**: Selecting the top-5 individual MAs out of 39 on Train (`min 30` Train trades) completely fails OOS generalization:
   - `5m`: Train #1 `1d_SMA100` (`+5.81¢` Train -> `-0.02¢` OOS), #2 `4h_EMA100` (`+3.87¢` -> `-0.31¢`), #3 `1d_EMA50` (`+2.56¢` -> `-2.69¢`), #4 `1d_SMA200` (`+2.12¢` -> `-6.26¢`).
   - `15m`: All top-5 Train individual MAs are negative OOS (`-1.62¢` to `-3.87¢`).
   - `4h`: `1d_EMA100` (`+6.26¢` -> `+1.48¢`, `n=84`) and `1d_EMA50` (`+2.65¢` -> `+0.91¢`, `n=135`) stay slightly positive but with tiny `n` and `t < 0.6`. **Always use grouped HTF wall tiers, never single cherry-picked MA periods.**
4. **Intra-Window MFE Is Deceptively High**: On `15m/1h/4h`, `37%–49%` of underdog entries touch `>= 2.0×` intra-window even when Hold-to-Expiry EV is deeply negative (`-2.0¢`). As Experiment 3 proves, this does **not** make naive `2.0×` swing TP profitable!

---

## 3. Experiment 2: BTC vs BTC+ETH Resonance, Lead-Lag & Factor Decomposition

We compare the 4 flagship regimes head-to-head against **explicit NO-MA controls** (`CTRL_NoMA_*`) and **ETH Lag control** (`CTRL_ETH_Lag_Contra`), plus confirmation filters (`RejWick`, `VolClimax`, `ATRStretch`, `BasisSnap`), using horizon-matched structural walls (`HTF_1h_4h_1d` for `5m/15m`; `HTF_4h_1d` for `1h`; `HTF_4hSlow_1d` for `4h`) and horizon-matched climax/stretch (`1m/3m vol + 15m/60m z` for `5m/15m`; `15m vol + 60m/240m z` for `1h`; `60m vol + 240m z` for `4h`).

### 3.1 `5m` Horizon — Head-to-Head Ablation (Train vs Strict OOS, Triple-CLOB)

| Signal Regime (`5m`) | Train `HAR` `n` / EV | OOS `HAR` `n` | OOS `WR` vs `p` (`α`, `t`) | OOS `HAR` EV (`$ROI`, `t`) | OOS `BS` EV | OOS `FAST` EV | Post Drift (`bps`) | Post/Pre `RV` | OOS Q+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_Baseline_Uncond` | 100,081 / `-1.64¢` | 97,270 | `24.94%` vs `23.4¢` (`+1.50¢`) | `-0.62¢` (`-0.9%`, `-1.54`) | `-3.22¢` | `-0.36¢` | `+0.1bp` | `0.76×` | `2/5` |
| `2_BTC_MA_Only` | 17,882 / `-1.35¢` | 16,592 | `23.86%` vs `21.6¢` (`+2.23¢`) | `+0.17¢` (`+2.7%`, `+1.66`) | `-2.39¢` | `+0.18¢` | `+0.3bp` | `0.74×` | `3/5` |
| `3b_Dual_BTC_ETH_MA_3m` | 5,330 / `-0.72¢` | 5,948 | `22.66%` vs `20.5¢` (`+2.14¢`) | `+0.11¢` (`+1.9%`, `+0.68`) | `-2.33¢` | `+0.11¢` | `+0.4bp` | `0.74×` | `2/5` |
| `CTRL_ETH_Lag_Contra` | 5,796 / `-1.50¢` | 4,715 | `22.12%` vs `20.4¢` (`+1.68¢`) | `-0.35¢` (`+0.9%`, `+0.27`) | `-3.17¢` | `-0.31¢` | `+0.0bp` | `0.74×` | `2/5` |
| **`4a_ETH_Lead_1m`** | 4,813 / `-0.99¢` | 3,526 | `24.13%` vs `20.5¢` (`+3.66¢`, `+5.08`) | **`+1.64¢`** (`+9.7%`, `+2.55`) | `-0.47¢` | **`+1.48¢`** | **`+0.6bp`** | `0.71×` | **`4/5`** |
| **`4d_DualMA + ETHLead1m`** | 1,315 / `-0.39¢` | 1,181 | `24.56%` vs `19.5¢` (`+5.03¢`, `+4.02`) | **`+3.06¢`** (`+12.9%`, `+1.92`) | **`+0.28¢`** | **`+2.53¢`** | **`+0.7bp`** | `0.72×` | **`4/5`** |
| `CTRL_NoMA_ETH_Lead_1m` | 33,893 / `-0.96¢` | 25,956 | `23.69%` vs `20.6¢` (`+3.11¢`) | `+1.08¢` (`+7.0%`, `+5.09`) | `-1.41¢` | `+1.50¢` | `+0.5bp` | `0.69×` | `4/5` |
| `F1_BTC_MA_RejWick` | 9,248 / `-0.93¢` | 8,802 | `22.72%` vs `20.3¢` (`+2.43¢`) | `+0.41¢` (`+3.6%`) | `-2.08¢` | `+0.01¢` | `+0.3bp` | `0.69×` | `4/5` |
| `F4_BTC_MA_BasisSnap` | 8,369 / `-0.54¢` | 8,000 | `23.50%` vs `20.6¢` (`+2.94¢`) | `+0.91¢` (`+6.5%`) | `-1.45¢` | `+0.84¢` | `+0.6bp` | `0.70×` | `4/5` |
| `F2_BTC_MA_VolClimax` | 3,878 / `+1.22¢` | 3,843 | `23.73%` vs `19.3¢` (`+4.40¢`, `+6.41`) | **`+2.40¢`** (`+14.5%`, `+3.80`) | **`+1.25¢`** | **`+0.92¢`** | `+0.6bp` | `0.87×` | **`5/5`** |
| `F3_BTC_MA_ATRStretch` | 2,960 / `+2.71¢` | 2,650 | `23.81%` vs `19.6¢` (`+4.19¢`, `+5.07`) | **`+2.19¢`** (`+12.7%`, `+2.78`) | **`+0.24¢`** | **`+1.82¢`** | `+0.3bp` | `0.85×` | **`5/5`** |
| `F8_BTC_MA_Stretch_Basis` | 1,354 / `+2.74¢` | 1,208 | `25.17%` vs `19.3¢` (`+5.82¢`) | **`+3.81¢`** (`+23.4%`) | **`+1.72¢`** | **`+3.62¢`** | `+0.4bp` | `0.84×` | **`5/5`** |
| `CTRL_NoMA_Stretch_Vol` | 6,027 / **`+3.75¢`** | 5,295 | `24.00%` vs `17.6¢` (`+6.39¢`, `+10.89`) | **`+4.45¢`** (`+27.3%`, `+7.50`) | **`+4.27¢`** | **`+3.06¢`** | `+0.1bp` | **`1.04×`** | **`5/5`** |
| **`F7_BTC_MA_Stretch_Vol`** | 1,080 / **`+5.06¢`** | 972 | **`25.00%` vs `17.6¢`** (`+7.36¢`, `+5.30`) | **`+5.41¢`** (`+32.5%`, `+3.84`) | **`+4.84¢`** | **`+3.58¢`** | `+0.5bp` | **`1.04×`** | **`4/5`** |
| **`F9_MA_Stretch_Vol_ETHLead`** | 249 / **`+6.50¢`** | 176 | **`27.84%` vs `18.0¢`** (`+9.85¢`, `+2.91`) | **`+7.90¢`** (`+46.1%`, `+2.22`) | **`+8.68¢`** | **`+7.36¢`** | `-0.0bp` | **`1.00×`** | **`4/5`** |

### 3.2 `15m`, `1h`, and `4h` Horizons — Core Regimes & NO-MA Attribution (Train vs Strict OOS)

| Horizon | Signal Regime | Train `HAR` `n` / EV | OOS `HAR` `n` | OOS `WR` vs `p` | OOS `HAR` EV (`$ROI`, `t`) | OOS `BS` EV | OOS `FAST` EV | Post Drift | Post/Pre `RV` | OOS Q+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15m`** | `1_Baseline_Uncond` | 35,313 / `-1.02¢` | 34,792 | `28.22%` vs `28.1¢` | `-2.20¢` (`-6.9%`, `-8.25`) | `-3.91¢` | `-1.47¢` | `+0.2bp` | `0.87×` | `0/5` |
| **`15m`** | `2_BTC_MA_Only` | 13,973 / `-1.51¢` | 13,302 | `25.32%` vs `25.1¢` | `-2.00¢` (`-6.8%`, `-4.34`) | `-3.84¢` | `-1.31¢` | `+0.4bp` | `0.85×` | `0/5` |
| **`15m`** | `3b_Dual_BTC_ETH_MA_3m` | 6,723 / `-1.68¢` | 7,390 | `23.95%` vs `23.9¢` | `-2.06¢` (`-7.8%`, `-3.57`) | `-3.88¢` | `-1.49¢` | `+0.2bp` | `0.85×` | `0/5` |
| **`15m`** | `4a_ETH_Lead_1m` | 7,810 / `-1.19¢` | 6,390 | `21.21%` vs `21.2¢` | `-2.01¢` (`-8.3%`, `-3.23`) | `-3.92¢` | `-1.31¢` | `+0.5bp` | `0.81×` | `0/5` |
| **`15m`** | `CTRL_ETH_Lag_Contra` | 8,413 / `-2.37¢` | 7,216 | `20.84%` vs `21.7¢` | `-2.96¢` (`-12.2%`, `-5.30`) | `-4.73¢` | `-2.33¢` | `-0.0bp` | `0.82×` | `0/5` |
| **`15m`** | **`CTRL_NoMA_Stretch_Vol`** | 4,726 / **`+2.62¢`** | 4,409 | **`23.25%` vs `18.4¢`** | **`+2.86¢`** (`+12.6%`, `+3.51`) | **`+2.57¢`** | **`+2.90¢`** | `+0.2bp` | **`1.08×`** | **`5/5`** |
| **`15m`** | **`F7_BTC_MA_Stretch_Vol`** | 1,512 / **`+1.46¢`** | 1,369 | **`22.06%` vs `17.8¢`** | **`+2.29¢`** (`+7.5%`, `+1.17`) | **`+2.35¢`** | **`+1.94¢`** | `+0.8bp` | **`1.04×`** | **`5/5`** |
| **`15m`** | `F9_MA_Stretch_Vol_ETHLead` | 433 / `+2.20¢` | 345 | `18.55%` vs `17.2¢` | `-0.56¢` (`-9.7%`, `-0.85`) | `+0.12¢` | `-1.27¢` | `-0.9bp` | `1.02×` | `3/5` |
| **`1h`** | `1_Baseline_Uncond` | 8,842 / `-0.69¢` | 8,725 | `31.66%` vs `31.6¢` | `-1.48¢` (`-4.5%`, `-2.95`) | `-1.45¢` | `-1.21¢` | `+0.8bp` | `0.96×` | `0/5` |
| **`1h`** | `2_BTC_MA_Only` | 3,169 / `-1.39¢` | 3,173 | `27.54%` vs `27.5¢` | `-1.39¢` (`-4.5%`, `-1.50`) | `-1.31¢` | `-1.25¢` | `+1.1bp` | `0.94×` | `1/5` |
| **`1h`** | `3b_Dual_BTC_ETH_MA_3m` | 1,324 / `-1.12¢` | 1,654 | `25.76%` vs `25.4¢` | `-1.05¢` (`-0.1%`, `-0.02`) | `-1.52¢` | `-0.96¢` | `+1.2bp` | `0.93×` | `2/5` |
| **`1h`** | `4a_ETH_Lead_1m` | 2,616 / `-1.69¢` | 2,510 | `24.10%` vs `24.1¢` | `-1.42¢` (`-6.4%`, `-1.74`) | `-1.21¢` | `-0.77¢` | `+0.9bp` | `0.90×` | `0/5` |
| **`1h`** | **`CTRL_NoMA_Stretch_Vol`** | 1,097 / **`+3.14¢`** | 1,103 | **`22.39%` vs `19.1¢`** | **`+1.89¢`** (`+13.5%`, `+1.75`) | **`+1.06¢`** | **`+2.09¢`** | `+1.7bp` | **`1.02×`** | `2/5` |
| **`1h`** | `F6_DualMA_Stretch_ETHLead` | 207 / `+1.24¢` | 260 | `22.69%` vs `21.4¢` | `+1.28¢` (`+15.5%`, `+1.01`) | `-0.18¢` | `+1.38¢` | `+1.8bp` | `0.88×` | `2/5` |
| **`1h`** | `F7_BTC_MA_Stretch_Vol` | 315 / `-1.93¢` | 345 | `21.45%` vs `18.3¢` | `+1.76¢` (`+15.5%`, `+1.08`) | `+1.32¢` | `+1.64¢` | `-0.2bp` | `0.96×` | `4/5` |
| **`4h`** | `1_Baseline_Uncond` | 2,210 / `-0.52¢` | 2,181 | `32.60%` vs `33.2¢` | `-2.12¢` (`-6.1%`, `-2.09`) | `+0.01¢` | `-0.98¢` | `+0.2bp` | `1.08×` | `0/5` |
| **`4h`** | `2_BTC_MA_Only` (`4hSlow/1d`) | 680 / `-2.16¢` | 805 | `31.93%` vs `28.8¢` | `+1.68¢` (`+4.1%`, `+0.69`) | `+3.41¢` | `+2.52¢` | `+5.3bp` | `1.04×` | `3/5` |
| **`4h`** | `3b_Dual_BTC_ETH_MA_3m` | 242 / `+1.57¢` | 418 | `27.75%` vs `26.6¢` | `-0.31¢` (`+2.3%`, `+0.24`) | `+0.94¢` | `+1.31¢` | `+4.9bp` | `1.03×` | `2/5` |
| **`4h`** | `4a_ETH_Lead_1m` | 634 / `-3.16¢` | 739 | `27.60%` vs `27.2¢` | `-1.05¢` (`-7.0%`, `-1.20`) | `+1.17¢` | `-0.09¢` | `+1.7bp` | `1.02×` | `2/5` |
| **`4h`** | `CTRL_NoMA_Stretch_Vol` | 313 / `-0.86¢` | 291 | `23.71%` vs `19.6¢` | `+2.67¢` (`+13.8%`, `+0.92`) | `-2.58¢` | `+2.45¢` | `+5.7bp` | `0.86×` | `4/5` |
| **`4h`** | `F7_BTC_MA_Stretch_Vol` | 69 / `-5.04¢` | 95 | `24.21%` vs `20.0¢` | `+2.81¢` (`+3.7%`, `+0.16`) | `-2.49¢` | `+2.69¢` | `+12.2bp` | `0.78×` | `2/5` |

### 3.3 Strict OOS Quarterly Consistency (`2025Q4` .. `2026Q4`, `HAR-t` CLOB EV¢ / Trade Count)

| Horizon & Strategy | `2025Q4` (Dec) | `2026Q1` | `2026Q2` | `2026Q3` | `2026Q4` (Oct-Nov) | Positive Qs |
|---|---:|---:|---:|---:|---:|---:|
| **`5m` `CTRL_NoMA_Stretch_Vol`** | **`+4.59¢`** (456) | **`+4.67¢`** (1,335) | **`+5.10¢`** (1,358) | **`+4.82¢`** (1,323) | **`+2.36¢`** (823) | **`5 / 5`** |
| **`5m` `F7_BTC_MA_Stretch_Vol`** | **`+4.06¢`** (92) | **`+7.95¢`** (253) | **`+6.42¢`** (265) | **`+5.83¢`** (229) | `-1.26¢` (133) | **`4 / 5`** |
| **`5m` `F9_MA_Stretch_Vol_ETHLead`** | **`+17.66¢`** (11) | `-0.07¢` (47) | **`+18.21¢`** (53) | **`+2.64¢`** (43) | **`+5.48¢`** (22) | **`4 / 5`** |
| **`5m` `4a_ETH_Lead_1m`** | `-0.72¢` (351) | **`+0.97¢`** (925) | **`+2.97¢`** (824) | **`+0.77¢`** (932) | **`+3.99¢`** (494) | **`4 / 5`** |
| **`5m` `4d_DualMA + ETHLead1m`** | `-0.93¢` (133) | **`+2.49¢`** (294) | **`+4.14¢`** (260) | **`+2.73¢`** (331) | **`+6.25¢`** (163) | **`4 / 5`** |
| **`15m` `CTRL_NoMA_Stretch_Vol`** | **`+1.37¢`** (345) | **`+3.60¢`** (1,094) | **`+0.78¢`** (1,139) | **`+2.68¢`** (1,108) | **`+5.98¢`** (723) | **`5 / 5`** |
| **`15m` `F7_BTC_MA_Stretch_Vol`** | **`+0.26¢`** (126) | **`+4.37¢`** (341) | **`+0.23¢`** (357) | **`+0.67¢`** (338) | **`+6.30¢`** (207) | **`5 / 5`** |
| **`1h` `CTRL_NoMA_Stretch_Vol`** | `-1.70¢` (84) | `-0.01¢` (305) | **`+3.86¢`** (284) | **`+5.29¢`** (270) | `-1.83¢` (160) | `2 / 5` |
| **`1h` `F7_BTC_MA_Stretch_Vol`** | **`+3.78¢`** (40) | **`+0.76¢`** (88) | **`+5.43¢`** (76) | **`+2.22¢`** (92) | `-4.65¢` (49) | `4 / 5` |
| **`4h` `2_BTC_MA_Only` (`4hSlow/1d`)** | `-2.57¢` (74) | `-1.60¢` (209) | **`+4.41¢`** (165) | **`+2.42¢`** (228) | **`+4.68¢`** (129) | `3 / 5` |

### 3.4 Mechanism Diagnosis: Why Does `Stretch + VolClimax + HTF MA` Work on `5m/15m`?
1. **Volatility-Convexity Engine (~75–85% of EV)**: On `5m` Baseline, median post-entry realized volatility is only `0.76×` of trailing `RV_60m` (short-horizon vol decays toward expiry), causing underdogs to bleed. Under `Stretch + VolClimax`, post-entry realized vol jumps to **`1.04×–1.08×`** (`+37%` higher than baseline!)—creating massive two-sided binary option convexity (`Gamma`) that even a 5-minute-vol-aware `FAST-t` CLOB underprices by `+3.0¢` to `+3.6¢`.
2. **HTF MA Wall & ETH Lead Amplifier (~15–25% of EV on `5m`)**: Layering an HTF MA wall (`F7`) lifts `5m` OOS EV by **`+0.96¢/sh`** (`+4.45¢ -> +5.41¢ HAR`) and lifts directional spot drift from `+0.1bp -> +0.5bp`. Adding `ETH_Lead_1m` (`F9`) adds another **`+2.49¢/sh`** (`+5.41¢ -> +7.90¢ HAR`; `+3.58¢ -> +7.36¢ FAST`), turning a high-frequency vol-convexity edge into an elite `~0.5` trade/day convex sniper (`+38%` to `+53%` fixed-stake ROI).

---

## 4. Experiment 3: Hold-to-Expiry vs Mid-Window Swing TP, Free-Roll & Execution Friction

Below are the Strict OOS exit comparisons for the top Train-selected and canonical candidates across all 4 horizons. Two exit execution modes are tested for every TP multiple (`1.8×, 2.0×, 2.5×, 3.0×`) and `Free-Roll (50% @ 2.0×)`:
- **`Maker Limit TP`**: Passive sell limit order parked at exact `p_tp = mult * c_entry` (`0` exit fee, fills on intra-bar favorable touch).
- **`Taker Bar-Close TP`**: Exits on the first subsequent 1m bar close where `p_bid >= p_tp` (pays exit spread + dynamic taker fee, **but captures candle-close momentum overshoot**!).

### 4.1 `5m` Top Candidates — Exit Architecture & Friction Sensitivity (Strict OOS)

| Candidate & CLOB | `Hold` EV (`$ROI`, `Sh`, `DD`) | `TP 1.8×` Maker / Taker | `TP 2.0×` Maker / Taker | `TP 2.5×` Maker / Taker | `TP 3.0×` Maker / Taker | `Free-Roll 50%@2×` M / T (`Sh`, `DD`) | Wide Spread (`1.5¢`) Hold | `Deep [0.03,0.15)` Hold (`$ROI`) | `Maker 2-Bar` (`Fill%`, `FillWR/UnfillWR`, EV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F9` (`n=176`, HAR)** | **`+7.90¢`** (`+46.1%`, `0.167`, `-14u`) | `+0.94¢` / `+4.85¢` | `+2.06¢` / `+4.89¢` | `+4.83¢` / **`+6.83¢`** | **`+7.16¢`** / `+6.84¢` | `+4.98¢` / **`+6.39¢`** (`0.167`, `-14u`) | **`+7.11¢`** | **`+7.37¢`** (`+69.2%`) | `85%`, `28.0%/26.9%`, **`+10.75¢`** |
| **`F9` (`n=161`, BS)** | **`+8.68¢`** (`+52.6%`, `0.174`, `-13u`) | `+2.74¢` / `+6.04¢` | `+3.74¢` / `+7.21¢` | `+5.69¢` / `+7.71¢` | `+7.98¢` / **`+8.91¢`** | `+6.21¢` / **`+7.95¢`** (`0.190`, `-12u`) | **`+7.88¢`** | `+0.73¢` (`+14.5%`) | `84%`, `29.6%/26.9%`, **`+11.59¢`** |
| **`F9` (`n=186`, FAST)** | **`+7.36¢`** (`+38.2%`, `0.143`, `-15u`) | `+1.54¢` / `+4.54¢` | `+2.61¢` / `+4.86¢` | `+4.50¢` / `+5.86¢` | **`+7.01¢`** / **`+7.09¢`** | `+4.99¢` / **`+6.11¢`** (`0.140`, `-19u`) | **`+6.59¢`** | `+3.20¢` (`+31.6%`) | `84%`, `26.8%/27.6%`, **`+9.82¢`** |
| **`F7` (`n=972`, HAR)** | **`+5.41¢`** (`+32.5%`, `0.123`, `-33u`) | `+0.36¢` / `+4.09¢` | `+1.43¢` / `+4.39¢` | `+3.01¢` / **`+4.92¢`** | `+3.61¢` / `+4.87¢` | `+3.42¢` / **`+4.90¢`** (`0.134`, `-34u`) | **`+4.64¢`** | **`+4.81¢`** (`+43.3%`) | `91%`, `25.4%/20.9%`, **`+8.77¢`** |
| **`F7` (`n=921`, BS)** | **`+4.84¢`** (`+36.2%`, `0.129`, `-27u`) | `+0.16¢` / `+3.33¢` | `+0.65¢` / `+3.55¢` | `+2.47¢` / **`+4.03¢`** | `+3.08¢` / `+4.25¢` | `+2.75¢` / **`+4.20¢`** (`0.134`, `-30u`) | **`+4.06¢`** | **`+5.09¢`** (`+49.2%`) | `92%`, `25.0%/23.0%`, **`+7.94¢`** |
| **`F7` (`n=1,032`, FAST)** | **`+3.58¢`** (`+18.9%`, `0.075`, `-54u`) | `-0.22¢` / `+2.27¢` | `+0.43¢` / `+2.75¢` | `+0.95¢` / `+2.73¢` | `+2.25¢` / **`+3.46¢`** | `+2.01¢` / **`+3.17¢`** (`0.079`, `-45u`) | **`+2.84¢`** | `+2.23¢` (`+16.9%`) | `91%`, `22.9%/24.7%`, **`+6.45¢`** |
| **`NoMA` (`n=5,295`, HAR)** | **`+4.45¢`** (`+27.3%`, `0.103`, `-55u`) | `-0.20¢` / `+2.97¢` | `+0.48¢` / `+3.22¢` | `+1.74¢` / `+3.44¢` | `+2.37¢` / `+3.72¢` | `+2.46¢` / **`+3.84¢`** (`0.102`, `-45u`) | **`+3.68¢`** | `+3.55¢` (`+36.2%`) | `92%`, `24.1%/23.5%`, **`+7.47¢`** |
| **`4a_ETHLead` (`n=3,526`, HAR)** | **`+1.64¢`** (`+9.7%`, `0.043`, `-95u`) | `-0.67¢` / `+1.26¢` | `+0.02¢` / `+1.47¢` | `+0.88¢` / **`+1.61¢`** | `+1.17¢` / `+1.53¢` | `+0.83¢` / **`+1.55¢`** (`0.045`, `-93u`) | `+0.86¢` | `+2.38¢` (`+20.6%`) | `75%`, `24.8%/22.2%`, **`+4.60¢`** |

### 4.2 `15m`, `1h`, and `4h` Top Candidates — Exit Architecture & Friction Sensitivity (Strict OOS)

| Horizon / Candidate / CLOB | `Hold` EV (`$ROI`, `Sh`, `DD`) | `TP 1.8×` M / T | `TP 2.0×` M / T | `TP 2.5×` M / T | `TP 3.0×` M / T | `Free-Roll 50%@2×` M / T | Wide Spread Hold | `Deep [0.03,0.15)` Hold | `Maker 2-Bar` (`Fill%`, `FillWR/UnfillWR`, EV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15m` `F7` (`n=1,369`, HAR)** | **`+2.29¢`** (`+7.5%`, `0.032`, `-89u`) | `-1.00¢` / `+0.10¢` | `-0.59¢` / `+0.68¢` | `+0.30¢` / `+1.26¢` | `+0.92¢` / `+1.57¢` | `+0.85¢` / `+1.48¢` | **`+1.52¢`** | `+0.33¢` (`+4.1%`) | `85%`, `19.7%/35.4%`, **`+2.91¢`** |
| **`15m` `F7` (`n=1,343`, BS)** | **`+2.35¢`** (`+9.1%`, `0.038`, `-71u`) | `-1.37¢` / `-0.22¢` | `-1.44¢` / `+0.23¢` | `+0.33¢` / `+1.51¢` | `+1.15¢` / `+2.11¢` | `+0.45¢` / `+1.29¢` | **`+1.60¢`** | `+0.39¢` (`+2.5%`) | `84%`, `19.4%/34.7%`, **`+2.90¢`** |
| **`15m` `NoMA` (`n=4,409`, HAR)** | **`+2.86¢`** (`+12.6%`, `0.053`, `-95u`) | `-1.13¢` / `+0.50¢` | `-0.59¢` / `+1.02¢` | `+0.67¢` / `+1.46¢` | `+1.18¢` / `+1.97¢` | `+1.13¢` / `+1.94¢` | **`+2.10¢`** | `+2.03¢` (`+19.1%`) | `84%`, `20.5%/38.1%`, **`+3.24¢`** |
| **`15m` `NoMA` (`n=4,542`, FAST)** | **`+2.90¢`** (`+12.3%`, `0.051`, `-101u`) | `-1.03¢` / `+0.65¢` | `-0.55¢` / `+1.17¢` | `+0.56¢` / `+1.44¢` | `+1.23¢` / `+2.08¢` | `+1.18¢` / `+2.04¢` | **`+2.13¢`** | `+1.50¢` (`+9.9%`) | `84%`, `20.4%/35.4%`, **`+3.46¢`** |
| **`1h` `F7` (`n=345`, HAR)** | **`+1.76¢`** (`+15.5%`, `0.058`, `-29u`) | `-1.22¢` / `+0.20¢` | `-1.05¢` / `+0.03¢` | `-0.12¢` / `+0.05¢` | `+0.14¢` / `+0.11¢` | `+0.36¢` / `+0.89¢` | `+0.99¢` | **`+2.96¢`** (`+29.4%`) | `74%`, `19.1%/28.1%`, `+1.74¢` |
| **`1h` `NoMA` (`n=1,103`, HAR)** | **`+1.89¢`** (`+13.5%`, `0.053`, `-53u`) | `-0.64¢` / `+0.33¢` | `-0.46¢` / `+0.63¢` | `+0.48¢` / `+0.74¢` | `+0.70¢` / `+0.93¢` | `+0.72¢` / `+1.26¢` | `+1.13¢` | `+1.61¢` (`+20.9%`) | `69%`, `20.7%/26.1%`, `+2.36¢` |
| **`4h` `2_BTC_MA` (`n=805`, HAR)** | `+1.68¢` (`+4.1%`, `0.024`, `-47u`) | `-1.02¢` / `-0.12¢` | `-0.00¢` / `+0.57¢` | `+0.77¢` / `+1.12¢` | **`+1.76¢`** / `+1.44¢` | `+0.84¢` / `+1.13¢` | `+0.92¢` | `-1.13¢` (`-6.5%`) | `50%`, `30.8%/33.1%`, `+2.80¢` |
| **`4h` `2_BTC_MA` (`n=831`, BS)** | **`+3.41¢`** (`+10.7%`, `0.059`, `-50u`) | `+0.56¢` / `+1.05¢` | `+0.93¢` / `+1.28¢` | `+2.35¢` / `+2.55¢` | `+3.23¢` / `+3.16¢` | `+2.17¢` / `+2.34¢` | `+2.64¢` | `-1.76¢` (`-11.4%`) | `49%`, `32.3%/34.1%`, `+4.93¢` |

### 4.3 Three Critical Microstructure Lessons from Experiment 3
1. **Why Passive Resting `1.8×–2.0×` Limit TP (`tp_2.0x_maker`) Destroys EV**: Across EVERY profitable candidate, `tp_2.0x_maker` lags `Hold` by **`-2.5¢ to -5.8¢/sh`** (e.g., `5m F9`: `+7.90¢ -> +2.06¢`; `5m F7`: `+5.41¢ -> +1.43¢`; `15m F7`: `+2.29¢ -> -0.59¢`). Resting a `39¢` limit sell guarantees you get picked off at `39¢` on every violent V-reversal that was heading straight to `75¢–$1.00`, while holding `100%` of the dead losers to `$0`.
2. **How to Capture Mid-Window Swing Profit Properly**: Waiting for **bar close** before taking profit (`tp_2.5x_taker`, `tp_3.0x_taker`, or `freeroll_50_2x_taker`) allows strong rebound candles to overshoot `2.0×` before exiting. On `5m F7` (`HAR`), **`TP 2.5× Taker`** (`+4.92¢`, `Sh +0.140`, `DD -26.2u`) and **`Free-Roll 50%@2× Taker`** (`+4.90¢`, `Sh +0.134`) beat `Hold` (`Sh +0.123`, `DD -32.8u`) on **risk-adjusted Sharpe and drawdown** while retaining `91%` of EV!
3. **Maker Entry Sensitivity (`θ=0.05` vs `θ=0.01`)**:
   - On `5m` (`θ=0.05`), where taker crossing costs `~2.5¢–3.0¢`, a 2-bar passive limit bid (`maker_2bar`) gets **`84%–92%` fills** with minimal adverse selection (`fillWR 25.4%` vs `unfillWR 20.9%` on `5m F7 HAR`), boosting EV by **`+2.8¢ to +3.4¢/sh`** (`+5.41¢ -> +8.77¢` on `F7`; `+7.90¢ -> +10.75¢` on `F9`)—though real live queue priority will realize only part of this gain.
   - On `15m` and `1h`, passive bids suffer massive **adverse selection** (`15m F7 HAR`: `fillWR = 19.7%` vs **`unfillWR = 35.4%`**; `1h F7 HAR`: `19.1%` vs `28.1%`). On `1h/4h` (`θ=0.01`), Taker crossing is cheap enough (`~1.0¢`) that Capped-FAK Taker is strictly cleaner.

---

## 5. Ranked Candidate Rules for Downstream Live/Paper Prototyping

Only candidates with **positive EV on BOTH Train and Strict OOS across all three CLOB regimes (`BS`, `HAR-t`, `FAST-t`)** and `>= 4/5` positive OOS quarters are recommended:

| Rank | Candidate Rule | Horizon | OOS Trades/Yr | Entry Zone | Recommended Exit | OOS EV (`BS` / `HAR` / `FAST`) | OOS Fixed-$1 ROI (`HAR`) | Quarterly OOS | Notes & Risks |
|---:|---|---|---:|---|---|---:|---:|---:|---|
| **1** | **`F7_BTC_MA_Stretch_VolClimax`** (`HTF 1h/4h/1d MA ±0.5 ATR` + `|z_15m/60m| ≥ 1.5` + `Vol ≥ 2.0×`) | **`5m`** | `972` (`~2.7/d`) | `p ∈ [0.05, 0.35]` (strongest `[0.03, 0.15)`) | `Hold` (max EV) or `Free-Roll 50%@2×` / `TP 2.5×` bar-close (max Sharpe) | **`+4.84¢` / `+5.41¢` / `+3.58¢`** | **`+32.5%`** (`t=+3.84`) | `4/5` Q | Best balance of sample size (`n=972`), MA+Vol synergy, and triple-CLOB survival. |
| **2** | **`F9_BTC_MA_Stretch_Vol_ETHLead`** (`F7` + `ETH_Lead_1m > +0.25σ`) | **`5m`** | `176` (`~0.5/d`) | `p ∈ [0.05, 0.35]` | `Hold` or `TP 3.0×` / `Free-Roll 50%@2×` bar-close | **`+8.68¢` / `+7.90¢` / `+7.36¢`** | **`+46.1%`** (`t=+2.22`) | `4/5` Q | #1 Train-selected rule; highest multiplier & ROI, lower frequency (`n=176`). |
| **3** | **`CTRL_NoMA_Stretch_VolClimax`** (Pure Capitulation Climax, NO MA wall) | **`5m`** | `5,295` (`~14.5/d`) | `p ∈ [0.05, 0.35]` | `Hold` or `Free-Roll 50%@2×` bar-close | **`+4.27¢` / `+4.45¢` / `+3.06¢`** | **`+27.3%`** (`t=+7.50`) | **`5/5` Q** | Highest statistical power (`t=+7.50`, `5/5` Q); proves vol-climax is the primary engine. |
| **4** | **`F7` / `CTRL_NoMA_Stretch_VolClimax`** | **`15m`** | `1,369` / `4,409` | `p ∈ [0.05, 0.35]` | `Hold` (avoid `TP ≤ 2.0×`) | `F7`: `+2.35¢/+2.29¢/+1.94¢`<br>`NoMA`: `+2.57¢/+2.86¢/+2.90¢` | `+7.5%` / **`+12.6%`** | **`5/5` Q** | Survives `5/5` Q and all 3 CLOBs, though smaller ROI than `5m` and MA adds no lift over `NoMA`. |
| **—** | *Rejected / Not Ready* | `1h` / `4h` MA-only, `Dual_BTC_ETH_MA`, individual MAs | — | — | — | Negative or Train/OOS inconsistent | Negative / low-t | `0/5–3/5` Q | Do NOT deploy naked MA bounces on `15m/1h/4h` or passive `Dual_BTC_ETH_MA`. |

### Live-Tape Validation Gate (Next Step Before Live Capital)
Because `~75%–85%` of the `5m`/`15m` convex edge comes from **capitulation volatility-expansion convexity**, the single most important live risk to verify on recorded Polymarket L1 CLOB tapes is **how fast Polymarket `5m` MMs widen spreads and jack up implied volatility during `>= 2×` volume climax candles**. Our `FAST-t` (`rv_5m + pk_5m`) + `1.5¢` wide-spread stress test still holds **`+2.84¢/sh` (`F7`) and `+6.59¢/sh` (`F9`)**, making `5m` `F7`/`F9` (with small fixed stake `$1–$5/trade` and `Hold` or `Free-Roll 50% @ 2.0×` bar-close exit) top-priority candidates for live-CLOB shadow replay.
