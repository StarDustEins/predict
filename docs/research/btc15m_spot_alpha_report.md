# BTC 15m Spot-Return × Remaining-Time × Odds × MTF-Trend Fusion Alpha Lab (Zero Micro-Cancel)

> **Date**: `2026-12-07`  
> **Hypothesis Tested**: On **BTC 15m**, does combining live spot return (`spot_now / spot_open`), remaining time (`tau`), causal realized volatility (`sigma_1m_bps`), Polymarket L1 odds (`up_bid/ask`, `dn_bid/ask`), causal multi-timeframe trend (`15m/1h/4h`), and cross-asset `BTC + ETH` spot agreement unlock statistically significant alpha over **100% Zero-Binance Pure-Poly** when **all rapid Binance micro-cancels are banned (`adverse_inflight ~ 0%`)**?  
> **Reproducible Harness**: [btc15m_spot_alpha_lab.py](file:///Users/elysioneins/orca/workspaces/predict/alpha-15m-spot/scripts/btc15m_spot_alpha_lab.py) (`uv run ruff check` clean; fast audit: `uv run python scripts/btc15m_spot_alpha_lab.py --mode champions`; full audit: `--mode full`).

---

## Executive Verdict

**HONEST RECOMMENDATION: DO NOT RE-INTRODUCE BINANCE SPOT/MTF/ETH FEEDS INTO LIVE `BTC 15m` EXECUTION. KEEP 100% ZERO-BINANCE PURE-POLY AS THE PRIMARY ENGINE.**

Four independent pillars of strictly causal evidence converge on this conclusion:

1. **No Spot-Augmented Archetype (`F1–F5`) Beats Pure-Poly by a Statistically Significant, Physically Grounded Margin (`5,000`-Draw Paired Bootstrap on `n = 218` Full-Spot Windows at `(2,3)s` `strict`)**:
   - **Zero-Binance Pure-Poly Baselines**:
     - `Pure_C_champion_3c_2sl` (`3-clause + 2SL`): `182w`, `PnL = +$27.0`, `ROI = +1.51%` (`+2.02%..+3.02%` across all `225w` from `(2,3)s` to `(5,5)s`, `Adv = 0.5%`, `Max DD = $28.4`).
     - `Pure_E_shade1_3c_2sl` (`-1¢` shade + `2SL`): `177w`, `PnL = +$28.7`, `ROI = +1.65%` (`+2.13%..+3.09%` on `225w`, `Adv = 0.5%`, `Max DD = $23.8`).
     - **`Pure_B_maker_tp4_nosl`** (Sticky Maker `[0.70, 0.92]`, `TP_LOCK <= 0.04`, no SL): `182w`, **`PnL = +$51.0`, `ROI = +3.36%`** (`+3.91%..+4.69%` on `225w`, **`5/5` independent sessions positive**, `Adv = 0.5%`, `Sh = +1.35`).
     - **`Pure_F_taker_ctrl_nosl`** (Capped-FAK Taker `[0.70, 0.92]`, `TP_LOCK <= 0.04`, no SL): `200w`, **`PnL = +$58.7`, `ROI = +3.55%`** (`+4.06%..+4.71%` on `225w`, **`5/5` sessions positive**, **`Adv = 0.0%`**, `Sh = +1.48`).
   - **Spot-Augmented Archetypes (`F1–F5`, Strictly Zero Micro-Cancel)**:
     - **F1 (Spot-Edge Capped-FAK Taker)**: Best Student-t model (`F1_Taker_StudT_e1c_z05`) earns `+$45.8 (+3.78%)` on `218w`, trailing `Pure_F_taker_ctrl` by **`-$12.4` (`P(beat) = 36.7%`)** and blowing up **`-6.12%` on high-vol Dec 7** when backward-looking realized vol lags live CLOB IV spikes.
     - **F2 (Spot-Gated Sticky Maker)**: Gating on `|z_move|`, `|ret_bps|`, or `p_model - bid >= edge` **degrades** ROI (`F2_Mk_z08`: `+$4.6 / +0.33%`, `P(beat Pure_C) = 18.3%`). Path gating (`F2_Shade1_NoDeepPB45`) adds an insignificant `+$7.6` vs `Pure_C` (`P(beat) = 66.6%`, `95% CI [-$24.0, +$42.1]`) and trails `Pure_B_nosl` by `-$16.2` (`P(beat) = 30.0%`).
     - **F3 (Track A Trend-Dip Value Entry)**: **Refuted on BOTH live tape and 2-year history.** On the `[0.45, 0.72]` band it loses **`-15.71%` (`-$20.5`, `P(beat Pure_C) = 16.4%`)**; across `38,719` historical 2-year dips (`[0.30, 0.72]`), buying dips WITH prior MTF trend loses **`-2.79¢/sh`** (`WR = 46.89%` vs `49.68¢`).
     - **F4 (Track B Settlement Countdown / 60s TWAP Lock-In)**: Broad countdown (`tau in [10, 180]s`) loses on Nov 28–30 (`-1.46%` to `-14.03%`) after `0.05*p*(1-p)` taker fees. Only ultra-selective final-60s TWAP lock-in (`F4_Settle_60_10_Tk_TWAP`, `tau in [10, 60]s`) is clean (`11/11 = 100% WR`, `+4.65%` ROI), but fires on just **`5.0%` of windows (`+$4.9` total across 218w)** — far too small to justify Binance WebSocket dependency.
     - **F5 (Cross-Asset `BTC + ETH` Spot Confirmation)**: **Strictly hurts** ROI on both Maker (`F5_Shade1_ETH_gt0`: `+$20.5 / +1.23%`, `P(beat Pure_C) = 30.1%`) and Taker (`F5_Taker_ETH_gt5_z08`: `+$13.0 / +0.90%`, `P(beat Pure_F) = 7.6%`).

2. **Decisive Discovery — The 2-Year MTF Overfitting Trap (`70,353` Windows)**:
   - On live `Nov 28–30` alone, an MTF non-opposing gate (`F2_Mk_MTF_notAg35`) appears to jump from `Pure_C`'s `+1.60%` to **`+5.02%` (`Sh +2.01`, `P(beat Pure_C ROI) = 98.6%`)**, and deep `[0.30, 0.65]` Track A dips appear to earn `+19.7%`.
   - **Cross-checking against all 2 years of `btc_1m.parquet` (`70,353` continuous BTC 15m windows, `358` non-overlapping 2-day blocks) completely refutes this as a `99.2nd percentile` finite-sample fluke:**
     - True 2-year `|MTF| >= 0.35` continuation rate is **`46.64%` (`n = 42,469`, `z = -13.9σ` below 50%)** — `46.90%` in Train (`2024-11..2025-11`) and `46.38%` in OOS (`2025-12..2026-11`). **BTC 15m is structurally mean-reverting against prior 15m/1h/4h trends**, proving `mtf_sniper`'s `+0.22` trend drift has the **exact wrong sign**.
     - `81.0%` of 2-day blocks in 2 years are mean-reverting (`< 50%`); only **`0.8%` (`3 / 358`)** ever reach Nov 28–30's `56.8%` continuation fluke. On 2-year history, `MTF_not_against` **reduces** expected edge by `-0.58¢` to `-0.80¢` vs unconditional entry. Even on live `218w`, `F2_Mk_MTF_notAg35` fails to beat `Pure_F_taker_ctrl` (`P(beat PnL) = 50.7%`) and fails on Dec 7 when SL is disabled (`-0.63%` Maker / `-5.72%` Taker).

3. **Why Polymarket L1 Orderbook Already Beats Spot-BS Models (The Vol-Lag Inversion Trap)**:
   - Polymarket L1 tracks spot instantaneously (`0 / 22` spot-vs-book disagreements on Dec 7; `2 / 920` splitting `50/50` on Nov 28–30) and prices **live implied volatility (`CLOB_IV`)**.
   - Whenever `p_twap_bs - fav_ask_eff >= +3¢`, realized win rate **collapses** (`76.6% / 71.4% / 66.7%`, **`TakerEV = -6.03¢` to `-8.34¢`**) because a backward-looking realized vol oracle (`sigma_bot`) lags sudden live vol spikes (`CLOB_IV > sigma_bot`), making the model think fair value is high right when smart Polymarket HFTs widen IV!

4. **Actionable Pure-Poly Takeaway**:
   - Keep **100% Zero-Binance Pure-Poly** (`0` Binance WS dependency, `0` vol-oracle drift, `0%–0.6%` adverse-inflight fills across `0s–5s` latency).
   - On the expanded `225`-window sample (`196 Nov 28–30 + 29 Dec 7`), **disabling 2-stage SL** (`Pure_B_maker_tp4_nosl`: `+3.91%..+4.69%`, `5/5` sessions) and **Pure-Poly Capped-FAK Taker** (`Pure_F_taker_ctrl_nosl`: `+4.06%..+4.71%`, `5/5` sessions, `0.0%` adverse fills) deliver higher ROI/Sharpe than `Pure_C_champion_3c_2sl` (`+2.02%..+3.02%`), at the cost of higher Max DD (`$34.6–$37.0` vs `$23.8–$28.4` for `Pure_E`/`Pure_C`).

---

## 1. Dataset Inventory & Causal Data Hygiene

| Dataset | Source | Resolved Windows (`ticks>=30`) | Full-Start (`t0<=120s`) | Spot Classification | Regime Profile |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **2-Year Historical `BTC 1m`** | `btc_1m.parquet` (`1,055,606` bars, `0` gaps) | `70,353` continuous 15m | `70,353` | `100%` spot OHLCV | Train (`2024-11..2025-11`): `35,445w` (`49.93%` Up); OOS (`2025-12..2026-11`): `34,908w` (`49.55%` Up); `1m` kurtosis = `70.3` |
| **Nov 28–30 Live Tape** | 7 SQLite DBs deduped by `start_epoch` (richest stream) | `198` | **`196`** (`2` late-start excluded) | **`196 FULL_SPOT`** (`100%`) + causal `ETH 15m` join | Quiet regime: median `sig_rms = 4.0 bp/m`, `sig_mad = 2.9 bp/m`, `CLOB_IV = 4.8 bp/m`; split into 4×`49w` independent ~12h sessions (`N1–N4`) |
| **Dec 7 Live Tape** | `gcp_live.db` (`market_tape` + `window_results`) | `30` (`15` additional rows had `0` ticks) | **`29`** (`1` late-start `0x015e6a0d` excluded) | **`22 FULL_SPOT`** + **`1 PARTIAL_SPOT`** (`0x01613be3`, `168/641` spot ticks) + **`6 BOOK_ONLY`** (`0x01100cf0..0x011d0df9`, post `use_binance_feed=false`) | High-vol regime (`3.1×` Nov): `RMS = 12.3 bp/m`, `MAD = 8.9 bp/m`; `ETH` causally joined from concurrent `POLY-MM-BTC5M` stream |
| **Combined Evaluation Sets** | Identical causal execution engine | `228` | **`218` Full-Spot / `225` All** | Graceful Pure-Poly fallback on the `7` partial/book-only Dec 7 windows | `5` independent chronological sessions (`N1`, `N2`, `N3`, `N4`, `D7s`) |

**Strict Causality Controls**:
- Pre-window `15m/1h/4h` MTF features and `60m` realized vol use strictly closed `1m` bars ending at `<= window_start` (stitching `btc_1m.parquet` up to `2026-11-29 15:00Z` with `decision_tape` `1m` returns afterward so Binance-vs-Chainlink level offsets never inject fake returns; verified `15/15` exact window direction alignment).
- All execution latencies `(submit_lat, cancel_lat)` follow `zero_binance_backtest.py` exactly: `live_t = submit_t + submit_lat`, post-only rejects if `limit_px >= ask(live_t)`, pre-accept cancels queue until `max(req_t, live_t) + cancel_lat`, exact Polymarket taker fee `shares * 0.05 * p * (1 - p)`, zero maker rebates, and both `strict` (`ask <= limit_px`) and `bid_clear` (`ask <= limit_px or bid < limit_px`) fill models.
- **Zero Micro-Cancel Invariant**: For every spot-augmented Maker strategy (`F2`, `F3`, `F4-Maker`, `F5`), spot/MTF/fair-value **only gates new submissions** and **never cancels a resting order** (`lazy_requote_ticks = 4`, `min_order_rest_sec = 10s`, cancel only on `lead_lost` `< 0.48`, `entry_cutoff`, or `SL/TP` override).

---

## 2. Two-Year Historical BTC 15m Physics (`70,353` Windows, Train vs OOS)

### 2.1 Leptokurtic Fat-Tail Calibration (Train `2024-11..2025-11` → OOS `2025-12..2026-11`)

BTC 1m returns have extreme leptokurtosis (`kurtosis = 70.3`, `std = 6.31 bps` vs robust `IQR / 1.349 = 3.66 bps`). Standard Gaussian Black-Scholes using rolling RMS `sigma_1m` therefore understates win probability in the moderate `|z| in [0.4, 1.2]` core by `+2.5%` to `+6.3%` while overstating early tail certainty (`|z| >= 1.8` at `tau >= 540s`) by `-1.8%` to `-4.3%`.

Fitting a parsimonious **3-parameter Student-t model** $P(\text{Up}) = T_\nu\bigl(c \cdot z + d \cdot \text{MTF} \cdot \sqrt{\tau_{\text{eff}}/900}\bigr)$ strictly on Train (`n = 177,225` window-checkpoints) yields **`df = 4.411`, `c_scale = 1.2892`, `d_mtf = -0.1193`** (notice `c = 1.29` closely matches theoretical $\sqrt{\nu/(\nu-2)} = 1.35$, and `d_mtf` is **negative**!):

| Probability Model (Fit on Train `2024-11..2025-11` Only) | OOS Brier (`n = 174,540`) | OOS LogLoss (`n = 174,540`) | Physical Note |
| :--- | :---: | :---: | :--- |
| Gaussian BS (`RMS vol`) | `0.138688` | `0.423161` | Inflated RMS underprices core, overprices tails |
| Gaussian BS (`MAD vol`) | `0.138514` | `0.427819` | Better core, worse tail LogLoss |
| Student-t (`MAD`, no MTF) | `0.138352` | `0.421444` | Captures fat tails (`df = 3.70`) |
| Student-t (`MAD + MTF`) | `0.138132` | `0.420870` | Negative MTF drift (`d = -0.1215`) helps OOS |
| **Student-t (`RMS + MTF`)** | **`0.137858`** | **`0.419402`** | **Best OOS calibration (`-0.00376` LL vs BS)** |

### 2.2 Pre-Window MTF Trend Physics: Structurally Mean-Reverting on BTC 15m

| Pre-Window Signal (Strictly `< window_start`, Verified with 1m Lag) | Train (`35,445w`) Continuation | OOS (`34,908w`) Continuation | Live `Nov 28–30` (`196w`) | Live `Dec 7` (`22w`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `15m` top-quartile (`>= 1.0σ`) | `46.61%` | `45.54%` | — | — | **Mean-reverting** |
| `1h` top-quartile (`>= 1.0σ`) | `46.59%` | `44.43%` | — | — | **Mean-reverting** |
| `4h` top-quartile (`>= 1.0σ`) | `47.79%` | `46.21%` | — | — | **Mean-reverting** |
| Composite `\|MTF\| >= 0.35` | **`46.90%`** | **`46.38%`** | **`56.8%`** (`71/125`) | `50.0%` (`8/16`) | **`Nov 28–30` is a `0.8%` (`3/358` blocks) outlier!** |
| Composite `\|MTF\| >= 0.65` | `46.08%` | `43.59%` | `45.9%` (`>=0.50`) | `55.6%` (`>=0.50`) | Strong mean reversion (`-13.9σ` over 2y) |

**OOS Conditional Win-Rate Table (`n = 34,908` windows, `t = 6m` / `tau = 540s` & `t = 9m` / `tau = 360s`)**:

| Checkpoint & `\|z\|` Bucket | `n` (OOS) | `P_emp` | Gaussian BS | `MTF_with` (`>= +0.40`) | `MTF_against` (`<= -0.40`) | `MTF_with - MTF_against` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `t=6m`, `\|z\| [0.4, 0.8)` | `10,127` | `74.65%` | `71.88%` | `70.36%` | `76.43%` | **`-6.07%`** |
| `t=6m`, `\|z\| [0.8, 1.2)` | `5,588` | `84.65%` | `83.39%` | `81.85%` | `85.72%` | **`-3.88%`** |
| `t=9m`, `\|z\| [0.4, 0.8)` | `8,600` | `76.90%` | `72.10%` | `73.26%` | `78.08%` | **`-4.83%`** |
| `t=9m`, `\|z\| [0.8, 1.2)` | `6,457` | `86.68%` | `83.65%` | `85.55%` | `87.93%` | **`-2.38%`** |
| **Track A Dip** (`t=6m`, `\|MTF\|>=0.55`, dipped `z in [-1.2,-0.3]`) | `3,775` | `21.64%` | `25.94%` | — | — | **`-4.29%` vs BS (`-5.51%` at `t=9m`)** |

---

## 3. Live Tape Mispricing Surface (Nov 28–30 `196w` & Dec 7 `22w`)

Evaluated at fixed window checkpoints (1 observation per window per checkpoint, `n = 1,241` Nov snapshots) with exact Polymarket taker fee `ask_eff = ask + 0.05 * ask * (1 - ask)`:

### 3.1 By Remaining Time `tau` & Polymarket Odds `fav_ask` (Nov 28–30)

| Slice | `n` | `P_emp` | `fav_ask` | `ask_eff` | `fav_bid` | **Taker EV (`P_emp - ask_eff`)** | **Maker EV (`P_emp - bid`)** | `P_twap_bs` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t=180s (tau=720s)` | `192` | `59.4%` | `66.1¢` | `67.1¢` | `65.0¢` | **`-7.73¢`** *(early chop!)* | `-5.59¢` | `65.8%` |
| `t=360s (tau=540s)` | `191` | `78.0%` | `73.1¢` | `74.0¢` | `72.0¢` | `+4.01¢` | `+6.00¢` | `72.4%` |
| `t=480s (tau=420s)` | `189` | `78.3%` | `76.6¢` | `77.4¢` | `75.5¢` | `+0.93¢` | `+2.77¢` | `75.2%` |
| `t=600s (tau=300s)` | `181` | `77.9%` | `78.6¢` | `79.3¢` | `77.6¢` | `-1.44¢` | `+0.32¢` | `75.9%` |
| `t=720s (tau=180s)` | `158` | `82.9%` | `82.9¢` | `83.5¢` | `81.9¢` | `-0.63¢` | `+1.03¢` | `79.2%` |
| `t=810s (tau= 90s)` | `108` | `88.0%` | `86.6¢` | `87.1¢` | `85.5¢` | `+0.91¢` | `+2.46¢` | `81.5%` |
| `t=840s (tau= 60s)` | `63` | `90.5%` | `85.6¢` | `86.1¢` | `84.3¢` | **`+4.34¢`** *(TWAP lock-in)* | `+6.13¢` | `78.9%` |
| `ask [0.50, 0.65)` (`t=360..780s`) | `214` | `60.3%` | `57.3¢` | `58.5¢` | `56.1¢` | `+1.75¢` | `+4.17¢` | `55.9%` |
| `ask [0.65, 0.75)` (`t=360..780s`) | `119` | `72.3%` | `70.0¢` | `71.0¢` | `68.8¢` | `+1.26¢` | `+3.51¢` | `66.2%` |
| `ask [0.75, 0.85)` (`t=360..780s`) | `156` | `81.4%` | `79.7¢` | `80.5¢` | `78.5¢` | `+0.93¢` | `+2.96¢` | `75.8%` |
| `ask [0.85, 0.92)` (`t=360..780s`) | `128` | `86.7%` | `88.4¢` | `88.9¢` | `87.3¢` | `-2.16¢` | `-0.55¢` | `86.0%` |
| `ask [0.92, 0.96)` (`t=360..780s`) | `89` | `95.5%` | `93.8¢` | `94.1¢` | `92.8¢` | `+1.40¢` | `+2.68¢` | `92.2%` |

*(On high-vol Dec 7 `22` full-spot windows: `ask [0.65, 0.75)` lost `-24.18¢` (`n=15`, `46.7%` WR), while `ask [0.75, 0.85)` earned `MakerEV = +2.94¢` and `[0.85, 0.92)` earned `MakerEV = +2.01¢`.)*

### 3.2 The Smoking Gun: TWAP-BS Edge Inversion (`p_twap_bs - fav_ask_eff`, `t = 360..840s`)

| `p_twap_bs - fav_ask_eff` Bucket | `n` | `P_emp` | `ask_eff` | **Taker EV** | **Maker EV** | `P_twap_bs` | Why This Happens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `[-100, -5)¢` (CLOB > BS) | `347` | **`83.3%`** | `79.8¢` | **`+3.47¢`** | **`+5.38¢`** | `70.1%` | Quiet regime (`sig_fast = 3.3bp`): CLOB IV is smarter than stale 60m vol |
| `[-5, 0)¢` | `407` | `76.9%` | `77.8¢` | `-0.85¢` | `+0.98¢` | `75.4%` | Fairly priced |
| `[0, +3)¢` | `201` | `89.6%` | `87.5¢` | `+2.06¢` | `+3.38¢` | `88.7%` | Heavy-favorite lock-in |
| `[+3, +6)¢` (BS says "cheap") | `47` | **`76.6%`** | `82.6¢` | **`-6.03¢`** | **`-4.08¢`** | `87.0%` | **Vol-Lag Trap**: live vol jumped; stale `sigma_bot` overestimates `P` |
| `[+6, +12)¢` (BS says "very cheap") | `21` | **`71.4%`** | `79.8¢` | **`-8.34¢`** | **`-6.24¢`** | `87.5%` | **Severe Vol-Lag Trap**: smart CLOB makers price higher live IV |

### 3.3 By `|z_move|`, `|ret_bps|`, Path, and Cross-Asset ETH (Nov 28–30, `t = 360..780s`)

- **`|z_move|`**: `[0.0, 0.4)` `MakerEV = +5.13¢` (`n=293`); `[0.4, 0.8)` `+1.55¢` (`n=191`); `[0.8, 1.2)` `-1.68¢` (`n=146`); `[1.2, 1.8)` `+1.43¢` (`n=128`); `[1.8, 2.5)` `+2.24¢` (`n=55`); `>= 2.5` `+2.33¢` (`n=42`, `100%` WR).
- **`|ret_bps|`**: `[0, 5)` `MakerEV = +2.72¢`; `[5, 12)` `+1.51¢`; `[12, 25)` `+2.34¢`; `[25, 50)` `+3.56¢` (`98.2%` WR).
- **Intra-Window Path (`ask in [0.65, 0.92]`)**: Steady grind (`pb < 15%`) `MakerEV = +1.00¢`, Mod pullback (`15%–45%`) `+2.20¢`, Deep pullback (`>= 45%`) `+2.47¢`; 30s momentum `WITH (> +2bp)` `+7.12¢`, `FLAT` `-1.60¢`, `REV (< -2bp)` `+7.93¢`.
- **Cross-Asset ETH (`ask in [0.65, 0.92]`)**: `ETH AGREE (> +5bp)` `MakerEV = +2.28¢` (`n=294`), `ETH NEUTRAL` `-0.65¢` (`n=106`), `ETH DISAGREE (< -5bp)` `+13.53¢` (`n=18`) — ETH disagreement does NOT predict BTC favorite failures.

---

## 4. Head-to-Head Matrix & Latency Sweep (`(0,0)s` → `(5,5)s`, Zero Micro-Cancel)

All strategies run on identical windows, `10`-share unit clip, `max_clips = 1`, exact `0.05 * p * (1 - p)` taker fee, zero maker rebates, and graceful Pure-Poly fallback on the `7` partial/book-only Dec 7 windows.

| Strategy (Archetype) | **Nov 28–30 (`196w`)** `(2,3)s strict` | **Dec 7 Spot (`22w`)** `(2,3)s strict` | **Combined `225w` `strict` ROI**: `(0,0) / (1,2) / (2,3) / (3,5) / (5,5)s` | `225w` `(2,3)s` `bid_clear` | **Sess `+`** (`/5`) | `Adv%` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`Pure_C_champion_3c_2sl`** *(Zero-Bin)* | `165w 78.8% +1.60% Sh+0.70` | `17w 82.4% +0.63% $+1.1` | `+1.56% / +1.69% / +2.02% / +2.85% / +3.02%` | `+2.32%` | `3/5` | `0.6%` |
| **`Pure_E_shade1_3c_2sl`** *(Zero-Bin)* | `160w 78.1% +1.67% Sh+0.73` | `17w 82.4% +1.47% $+2.5` | `+1.70% / +1.69% / +2.13% / +2.36% / +3.09%` | `+2.53%` | `3/5` | `0.6%` |
| **`Pure_B_maker_tp4_nosl`** *(Zero-Bin)* | `165w 86.1% +3.39% Sh+1.07` | `17w 88.2% +3.02% $+4.4` | **`+3.58% / +3.71% / +3.91% / +4.89% / +4.69%`** | **`+3.93%`** | **`5/5`** | `0.6%` |
| **`Pure_F_taker_ctrl_nosl`** *(Zero-Bin)* | `179w 86.0% +3.65% Sh+1.20` | `21w 90.5% +2.69% $+4.9` | **`+3.72% / +3.75% / +4.06% / +4.30% / +4.71%`** | **`+4.06%`** | **`5/5`** | **`0.0%`** |
| `F1_Taker_StudT_e1c_z05` *(F1 Taker)* | `136w 86.0% +4.72% Sh+1.31` | `13w 76.9% -6.12% $-6.4` | `+4.32% / +4.32% / +4.33% / +4.33% / +4.88%` | `+4.33%` | `3/5` | `0.0%` |
| `F1_Taker_StudT_e0c_z10` *(F1 Taker)* | `112w 91.1% +0.94% Sh+0.33` | `13w 92.3% +1.64% $+1.9` | `+1.14% / +1.16% / +1.09% / +1.21% / +1.32%` | `+1.09%` | `3/5` | `0.0%` |
| `F1_Taker_TWAPBS_e2c_z08` *(F1 Taker)* | `79w 86.1% -1.71% Sh-0.39` | `11w 81.8% -6.89% $-6.6` | `-0.19% / -0.19% / -1.14% / -0.14% / +0.30%` | `-1.14%` | `2/5` | `0.0%` |
| `F2_Mk_NoDeepPB45` *(F2 Path Mk)* | `151w 80.1% +1.99% Sh+0.84` | `16w 87.5% +2.94% $+4.6` | `+2.01% / +2.12% / +2.62% / +3.38% / +3.57%` | `+2.95%` | `3/5` | `0.0%` |
| `F2_Shade1_NoDeepPB45` *(F2 Path Mk)* | `146w 79.5% +1.99% Sh+0.83` | `16w 87.5% +4.01% $+6.2` | `+2.35% / +2.26% / +2.70% / +3.13% / +3.82%` | `+3.13%` | `3/5` | `0.0%` |
| `F2_Mk_MTF_notAg35` *(F2 MTF — **Overfit Trap!**)* | `120w 83.3% +5.02% Sh+2.01` | `13w 84.6% +1.94% $+2.5` | `+4.44% / +4.54% / +5.33% / +5.23% / +5.41%` | `+5.57%` | `5/5` | `0.8%` |
| `F2_Mk_z08` *(F2 Z-Gate Mk)* | `129w 82.2% -0.43% Sh-0.18` | `15w 93.3% +7.31% $+10.2` | `+1.01% / +0.96% / +0.99% / +1.56% / +1.77%` | `+1.33%` | `3/5` | `0.0%` |
| `F2_Mk_StudT_e2c` *(F2 Edge Mk)* | `116w 76.7% +0.25% Sh+0.09` | `10w 70.0% -5.25% $-5.5` | `+1.23% / +1.02% / +0.56% / +1.25% / +2.02%` | `+0.94%` | `2/5` | `0.9%` |
| `F3_TrackA_Dip_45_72_Mk` *(F3 Spec Dip)* | `24w 37.5% -19.43% Sh-0.90` | `4w 50.0% +6.38% $+1.2` | `-13.74% / -13.74% / -18.52% / -14.99% / +3.68%` | `-18.52%` | `2/5` | `0.0%` |
| `F3_TrackA_Dip_30_65_Mk` *(F3 Deep Dip — **2y-Refuted!**)* | `74w 45.9% +18.26% Sh+1.22` | `10w 50.0% +24.38% $+9.8` | `+16.24% / +16.56% / +19.01% / +20.29% / +27.73%` | `+19.01%` | `4/5` | `0.0%` |
| `F4_Settle_180_10_Tk_e1c` *(F4 180s)* | `52w 88.5% +0.59% Sh+0.13` | `6w 100.0% +11.74% $+6.3` | `+3.40% / +3.38% / +3.12% / +2.52% / +1.11%` | `+3.12%` | `4/5` | `0.0%` |
| `F4_Settle_60_10_Tk_TWAP` *(F4 60s TWAP)* | `10w 100.0% +4.83% Sh+4.43` | `1w 100.0% +2.94% $+0.3` | `+5.25% / +5.25% / +4.96% / +4.73% / +9.24%` | `+4.96%` | `5/5` | `0.0%` |
| `F5_Shade1_ETH_gt0` *(F5 ETH Mk)* | `152w 78.3% +1.33% Sh+0.57` | `16w 81.2% +0.36% $+0.6` | `+1.33% / +1.24% / +1.75% / +1.93% / +2.78%` | `+2.19%` | `3/5` | `0.0%` |
| `F5_Taker_ETH_gt5_z08` *(F5 ETH Tk)* | `144w 90.3% +0.95% Sh+0.36` | `19w 89.5% +0.51% $+0.9` | `+1.32% / +1.34% / +1.21% / +1.23% / +1.77%` | `+1.21%` | `4/5` | `0.0%` |

*(On the `7` Dec 7 partial/book-only windows where `btc_mid=NULL`, graceful Pure-Poly fallback trades `5/7` windows and adds `+$9.3` to `+$10.1` (`+22.9%` to `+25.4%` ROI).)*

---

## 5. Paired 5,000-Draw Bootstrap Head-to-Head (`n = 218` Full-Spot Windows, `(2,3)s strict`)

Resampling the **exact same `218` window indices** (`196 Nov 28–30 + 22 Dec 7`) across `5,000` bootstrap draws:

| Strategy | Trd | PnL | ROI `[95% CI]` | `P(PnL>0)` | **vs `Pure_C` (`+$27.0`)**: `ΔPnL [95% CI]` / `P(beat)` | **vs `Pure_B_nosl` (`+$51.0`)**: `ΔPnL` / `P(beat)` | **vs `Pure_F_taker` (`+$58.7`)**: `ΔPnL` / `P(beat)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Pure_C_champion_3c_2sl`** | `182` | `+$27.0` | `+1.51% [-2.6%, +5.8%]` | `75.7%` | *baseline* | `-$23.8` (`20.5%`) | `-$31.6` (`15.7%`) |
| **`Pure_E_shade1_3c_2sl`** | `177` | `+$28.7` | `+1.65% [-2.6%, +6.0%]` | `77.0%` | `+$1.6 [-18.6, +23.0]` (`55.1%`) | `-$22.2` (`23.7%`) | `-$30.0` (`18.4%`) |
| **`Pure_B_maker_tp4_nosl`** | `182` | **`+$51.0`** | **`+3.36% [-2.7%, +8.9%]`** | `86.4%` | `+$23.8 [-29.9, +80.7]` (`79.5%`) | *baseline* | `-$7.7` (`25.9%`) |
| **`Pure_F_taker_ctrl_nosl`** | `200` | **`+$58.7`** | **`+3.55% [-2.2%, +8.8%]`** | **`89.1%`** | `+$31.6 [-28.5, +93.1]` (`84.3%`) | `+$7.7` (`74.1%`) | *baseline* |
| `F1_Taker_StudT_e1c_z05` | `149` | `+$45.8` | `+3.78% [-3.5%, +10.3%]` | `86.3%` | `+$19.1 [-59.8, +99.5]` (`67.6%`) | `-$4.7` (`44.4%`) | `-$12.4` (`36.7%`) |
| `F2_Shade1_NoDeepPB45` | `162` | `+$34.5` | `+2.18% [-2.1%, +6.6%]` | `83.0%` | `+$7.6 [-24.0, +42.1]` (`66.6%`) | `-$16.2` (`30.0%`) | `-$23.9` (`24.7%`) |
| `F2_Mk_MTF_notAg35` *(2y-refuted!)* | `133` | `+$59.8` | `+4.71% [+0.0%, +9.5%]` | `97.6%` | `+$33.2 [-11.1, +80.7]` (`92.3%`) | `+$9.3` (`59.9%`) | `+$1.6` (`50.7%`) |
| `F3_TrackA_Dip_45_72_Mk` | `28` | `-$20.5` | `-15.71% [-55.1%, +22.8%]` | `21.4%` | `-$46.9 [-136.9, +44.0]` (`16.4%`) | `-$70.7` (`9.5%`) | `-$78.4` (`7.4%`) |
| `F4_Settle_60_10_Tk_TWAP` | `11` | `+$4.9` | `+4.65% [+2.7%, +6.9%]` | `100.0%` | `-$21.8 [-95.2, +53.7]` (`28.5%`) | `-$45.6` (`15.7%`) | `-$53.3` (`12.9%`) |
| `F5_Shade1_ETH_gt0` | `168` | `+$20.5` | `+1.23% [-3.2%, +5.7%]` | `70.0%` | `-$6.7 [-32.7, +21.9]` (`30.1%`) | `-$30.5` (`17.8%`) | `-$38.3` (`14.1%`) |

---

## 6. Archetype-by-Archetype Honest Synthesis & Operational Decision

1. **Why Slow-Clock Spot Fusion Fails to Beat Pure-Poly on BTC 15m**:
   - **No informational edge over the CLOB**: Polymarket L1 orderbook prices already embed real-time Binance/perp spot AND real-time implied volatility (`CLOB_IV`). Under `1–5s` execution latency, any slow spot-derived BS/Student-t model can only disagree with Polymarket when its backward-looking volatility estimate is stale — creating adverse selection during vol regime jumps (`F1` losing `-6.12%` on Dec 7).
   - **MTF Trend Continuation is a Mirage**: Pre-window `15m/1h/4h` trend continuation is **negative** over 2 full years (`46.64%` across `42,469` windows). Relying on Nov 28–30 (`56.8%`, a `99.2nd percentile` 2-day outlier) would deploy a structurally losing filter (`F2k` / `F3`) into live capital.
   - **Track A (`mtf_sniper` Dip Entry) Does NOT Work on Real Tape**: It bleeds `-15.7%..-20.6%` on `[0.45, 0.72]` live tape and `-2.79¢/sh` across `38,719` 2-year historical dips. Retire Track A permanently on BTC 15m.
   - **Track B (`60s` TWAP Lock-In Snipe)** works only in the ultra-narrow `tau in [10, 60]s` lock-in pocket (`11/11`, `+4.65%` ROI, `+$4.9`), too rare (`5%` of windows) to justify re-coupling Binance WebSocket infrastructure.
   - **ETH Cross-Asset Confirmation** adds latency/complexity while reducing ROI across both datasets.

2. **Final Engineering Decision**:
   - **Keep `BTC 15m` 100% Zero-Binance Pure-Poly** (`use_binance_feed = false`). Zero Binance WS outages, zero Chainlink-vs-Binance oracle basis drift, zero vol-oracle staleness, and `0.0%–0.6%` `adverse_inflight` across `(0,0)s` to `(5,5)s`.
   - **Pure-Poly Parameter Finding Worth Tracking**: Across all `225` live BTC 15m windows, `Pure_B_maker_tp4_nosl` (`+3.91%..+4.69%`, `5/5` sessions) and `Pure_F_taker_ctrl_nosl` (`+4.06%..+4.71%`, `5/5` sessions, `0.0%` adverse fills) outperform `Pure_C_champion_3c_2sl` (`+2.02%..+3.02%`) at every latency, trading higher Max DD (`$35–$37` vs `$24–$28`) for `+1.8%` to `+2.0%` higher ROI.
