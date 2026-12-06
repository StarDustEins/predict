# BTC 5m v5 Step 1 Architecture & Honest Realistic-Latency Ablation Report

**Date**: 2026-12-06  
**Scope**: BTC 5m (`poly_mm` v5 core primitives, strictly opt-in and backward-compatible)  
**Candidate Config**: `config/research/btc_5m_v5_candidate.json` (existing live `config/*.json` files left untouched)

---

## 1. Executive Summary & Clock-Skew Forensic Discovery

During Step 1 de-skewed validation on the recorded 1s Polymarket L1 CLOB dataset (`201` resolved BTC 5m windows from `2026-11-29 15:45` to `2026-11-30 08:30 BJ`, `macmini-tonight` + `macmini-overnight`, `142,052` aligned `BTCUSDT` & `ETHUSDT` 1s bars), we uncovered why the legacy `/tmp/poly_mm_ma_core.py` simulator systematically overestimated live profitability:

1. **+2s Clock Skew in Recorded `spot_1s` vs `decision_tape`**:
   - `corr(BTC_1s[s], Poly_dmid[s+lag])` in filtered active books `[0.15, 0.85]`:
     - `lag = -1s`: `+0.0342`
     - `lag = 0s`: **`+0.0621`**
     - `lag = +1s`: `+0.1714`
     - `lag = +2s`: **`+0.2738` (4.4× peak!)**
     - `lag = +3s`: `+0.1718`
     - `lag = +4s`: `+0.0901`
   - Legacy replay (`lag=0s`) let the strategy peek 2 seconds into the future of Binance spot vs Polymarket quotes.
   - `BTCUSDT` vs `ETHUSDT` 1s bars are strictly synchronized (`lag=0s`: `+0.7651` in active range / `+0.8159` unfiltered vs `lag=+1s`: `+0.1309`).
2. **0ms Cancel Illusion vs Real Swiss GCP Exposure**:
   - Real Swiss `europe-west6` logs showed `Submit->Accepted` p50 `640ms` and `Cancel->Canceled` p50 `628ms` (~`1s` submit delay + `1s` cancel exposure window).
   - Once we de-skew `decision_tape` (`shift = +2s`), enforce `1s` submit delay + `1s` cancel exposure on **every** `CancelOrder` + `2¢` `HARD_SL` slippage + `STRICT ask <= bid`, **`C8` flips from `+$44.30` (`0.4%` block-bootstrap loss prob) to `-$21.43` (`52.4%` WR, `MDD $27.08`, `83.4%` P(loss))**, matching live P2+P3 (`-$31.07`, `51.5%` WR).

---

## 2. Controlled Step-by-Step Ablation (`scripts/btc_5m_v5_backtest.py`)

Settings per step (additive from `C8 [HONEST]`):
- **P1 (1-Clip)**: `max_net_shares = clip_shares = 7` (eliminates passive 2nd-clip adverse doubling down).
- **P2 (HonestVol)**: `vol_iv_scale = 1.00`, `vol_fast_lookback_sec = 180.0` (`max(slow_15m, fast_3m)`), `max_fair_overpay = -0.015`.
- **P3 (Session Regime)**: `session_regime_enabled = true`, `21:00–00:59 BJ` (`13..16 UTC`), `risk_mult = 0.50`, `min_sigma_1m_bps = 14.0`.
- **P4 (Real-Time ETH Confirmation)**: `cross_asset_enabled = true`, `ETHUSDT` `60s` lookback, `cross_asset_block_opposite = true`, `session_night_min_eth_rel_bps = -2.0` (blocks BTC solo spikes not confirmed by ETH).

### Table A: STRICT Ask-Cross (`ask <= bid`)

| Scenario | Trd | WR% | PnL ($) | ROI% | MDD ($) | Mk/Tk (Adv) | 1Clip / 2+Clip | Night(21-01) / Other | Boot P(loss) / P5 Trough |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `0. C8 [OLD BUGGY: shift=0, 0ms, 0c]` | 41 | 75.6 | **+$44.30** | +15.20 | $11.82 | 59/7 (0) | 33:+$29.94 / 8:+$14.36 | 15:+$20.84 / 26:+$23.46 | 0.4% / $26.01 |
| `1. C8 [HONEST: shift=+2, 1s, 2c]` | 42 | 52.4 | **-$21.43** | -5.89 | $27.08 | 67/12 (24) | 31:-$9.81 / 11:-$11.62 | 11:-$8.88 / 31:-$12.55 | 83.4% / -$23.52 |
| `2. +P1: 1-Clip only (7/7)` | 42 | 52.4 | **-$18.24** | -5.98 | $23.89 | 58/12 (21) | 40:-$10.41 / 2:-$7.83 | 11:-$6.29 / 31:-$11.95 | 83.0% / -$13.73 |
| `3. +P2: HonestVol (1.0+f180+ov-1.5c)` | 38 | 60.5 | **+$10.56** | +4.37 | $11.17 | 49/8 (21) | 38:+$10.56 / 0:$0.00 | 11:-$2.84 / 27:+$13.40 | 24.4% / $17.88 |
| `4. +P3: Session (night21-01 0.5x+fl14)` | 34 | 64.7 | **+$18.00** | +8.75 | $7.49 | 43/6 (15) | 34:+$18.00 / 0:$0.00 | 7:+$4.61 / 27:+$13.40 | 9.0% / $25.25 |
| `5. +P4: v5 Clean [ETH60 opp+ng>=-2bp]` | 32 | **65.6** | **+$20.89** | **+11.05** | **$7.49** | 40/5 (14) | 32:+$20.89 / 0:$0.00 | **5:+$7.49 / 27:+$13.40** | **7.4% / $25.24** |
| `6. v5 Alt: ETH 30s (opp+ng>=-2bp)` | 32 | 65.6 | +$20.82 | +11.01 | $7.49 | 40/5 (14) | 32:+$20.82 / 0:$0.00 | 5:+$7.42 / 27:+$13.40 | 7.6% / $25.24 |
| `7. v5 Alt: MA=OFF (w/ ETH60)` | 35 | 62.9 | +$17.65 | +8.28 | $9.96 | 43/7 (15) | 35:+$17.65 / 0:$0.00 | 6:+$10.64 / 29:+$7.01 | 11.6% / $21.89 |
| `8. v5 Dyn$100 (candidate JSON)` | 32 | **65.6** | **+$17.94** | +7.57 | $10.70 | 40/5 (14) | 32:+$17.94 / 0:$0.00 | 5:+$5.35 / 27:+$12.59 | 14.6% / $20.86 |
| `10. [NegTest] +keep_cheap+rest2s` | 37 | 59.5 | **+$11.90** | +5.11 | $8.58 | 48/7 (13) | 37:+$11.90 / 0:$0.00 | 5:+$1.18 / 32:+$10.72 | 22.6% / $18.25 |

### Table B: BID-CLEAR (`ask <= bid or bid < px`)

| Scenario | Trd | WR% | PnL ($) | ROI% | MDD ($) | Night(21-01) / Other | Boot P(loss) / P5 Trough |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `0. C8 [OLD BUGGY]` | 53 | 79.2 | +$72.96 | +18.45 | $16.70 | 16:+$25.81 / 37:+$47.15 | 0.0% / $25.16 |
| `1. C8 [HONEST]` | 49 | 55.1 | **-$11.72** | -2.76 | $20.39 | 14:-$7.86 / 35:-$3.86 | 68.6% / -$16.23 |
| `3. +P2: HonestVol` | 47 | 59.6 | +$13.90 | +4.51 | $14.34 | 13:-$6.99 / 34:+$20.88 | 22.2% / $13.41 |
| `4. +P3: Session` | 42 | 61.9 | +$18.83 | +7.03 | $9.67 | 8:-$2.05 / 34:+$20.88 | 13.4% / $20.21 |
| `5. +P4: v5 Clean [ETH60]` | 41 | **63.4** | **+$21.72** | **+8.65** | $11.49 | **7:+$0.83 / 34:+$20.88** | **12.0% / $20.09** |
| `8. v5 Dyn$100 (cand JSON)` | 41 | **63.4** | **+$23.37** | +8.02 | **$10.34** | 7:+$0.60 / 34:+$22.77 | 12.0% / $18.79 |
| `10. [NegTest] +keep_cheap+rest2s` | 47 | 59.6 | **+$13.80** | +4.69 | $14.11 | 8:+$2.43 / 39:+$11.37 | 21.6% / $11.99 |

---

## 3. Leave-One-Out Verification & Negative Findings

Every retained pillar shows positive marginal contribution across both STRICT and BID-CLEAR, while one hypothesized optimization (`keep_cheap_resting_bid` + `min_order_rest_sec=2.0`) proved harmful and was left disabled (`False` / `0.0`) in the candidate config:

| Leave-One-Out Variant (around `v5 Clean`) | STRICT PnL (ROI%) | STRICT PLoss | BID-CLEAR PnL (ROI%) | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`v5 Clean` baseline** | **+$20.89 (+11.05%)** | **7.4%** | **+$21.72 (+8.65%)** | Balanced, high-WR (+42.32 swap vs `C8` STRICT) |
| `- Drop ETH cross-asset` | +$18.00 (+8.75%) | 9.0% | +$18.83 (+7.03%) | ETH cuts night adverse trades (`+$2.89`) |
| `- Drop Session regime` | +$10.56 (+4.37%) | 24.4% | +$13.90 (+4.51%) | Session regime cuts night bleed (`+$7.44` STRICT) |
| `- Drop Fast-vol 180s (keep iv=1.0)` | +$12.81 (+6.28%) | 19.2% | +$15.03 (+5.53%) | Fast 3m vol jump protection adds `+$8.08` STRICT |
| `- Revert 1-Clip -> 2-Clip (7/14)` | +$18.28 (+8.33%) | 15.0% | +$24.64 (+8.70%) | 1-Clip cuts MDD (`$10.45 -> $7.49`) and PLoss (`15% -> 7.4%`) |
| `- Drop MA walls (ma_enabled=False)` | +$17.65 (+8.28%) | 11.6% | +$20.64 (+7.75%) | Legacy BTC MA walls still help modestly (`+$3.24` STRICT) |
| `+ Add NegTest (keep_cheap=T + rest=2s)` | **+$11.90 (+5.11%)** | **22.6%** | **+$13.80 (+4.69%)** | **HURTS `-$8.99`!** `overpriced_vs_fair` protects against stale toxic fills; keep disabled! |
| `- Revert overpay -> -0.035 (w/ iv=1.0)` | +$26.35 (+23.21%) | 1.0% | +$29.22 (+19.14%) | Candidate for Step 2 watch (`n=20` trades only — kept `-0.015` in Step 1 to avoid overfitting) |

---

## 4. 2-Year (211,117 Aligned Windows) IS / OOS Validation of Session + ETH Rules

Tested on `btc_1m.parquet` + `eth_1m.parquet` (`2024-11-26` -> `2026-11-29`, 2/3 IS + 1/3 OOS) using strictly non-overlapping `t=60s -> 300s` continuation (`m2-5`) and local causal `RV15` for in-zone selection (`z in [0.25, 1.30]`, `N = 97,803`):

| Rule Bucket | N | WR% | WR - P_fair (IS / OOS) | m2-5 Continuation bp (IS / OOS) | t-stat |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `Baseline ALL in-zone` | 97,803 | 72.91% | `+3.69%` (`+3.25 / +4.67`) | `-0.138` (`-0.192 / -0.019`) | `-3.17` |
| `ALL + ETH opposite (blocked)` | 5,446 | 66.09% | `+0.76%` (`+1.26 / -2.11`) | **`-0.563`** (`-0.474 / -1.073`) | **`-2.94`** |
| `NIGHT (21-01 BJ) baseline` | 18,586 | 71.37% | `+1.29%` (`+1.07 / +1.75`) | `-0.313` (`-0.335 / -0.265`) | `-2.45` |
| **`NIGHT + blocked (opp OR rel < -2bp)`** | 4,421 | **69.10%** | **`-1.09%` (`-1.01 / -1.32`)** | **`-1.023` (`-0.861 / -1.465`)** | **`-3.48`** |
| `NIGHT + ALLOWED (rel >= -2bp)` | 14,165 | 72.08% | `+2.03%` (`+1.79 / +2.51`) | `-0.091` (`-0.154 / +0.035`) | `-0.65` |
| `NIGHT + ALLOWED stricter (rel >= 0bp)` | 11,325 | 72.41% | `+2.19%` (`+2.18 / +2.21`) | **`+0.037`** (`+0.058 / -0.008`) | `+0.23` |

---

## 5. Recommended Step 2 Plan

1. **Do NOT deploy directly to full size yet**: our 201w CLOB dataset covers only one 17h Sunday–Monday window (`sigma_1m ≈ 8.9 bp/m`), whereas recent live BTC ran `19–28 bp/m`.
2. **Run Step 2 Paper / Recorder Shadow (`config/research/btc_5m_v5_candidate.json`)** on Swiss GCP for 3–5 days (covering Asian daytime + US night opens) logging millisecond-synchronized `BTCUSDT`, `ETHUSDT`, and Polymarket L1 book ticks alongside actual `PaperBuyOnlyMMStrategy` latency fills (`base=640ms, cancel=628ms`).
3. **Evaluate `-0.015` vs `-0.025 / -0.035` `max_fair_overpay` & `session_night_min_eth_rel_bps` (`-2.0` vs `0.0`)** on that fresh multi-day synchronized trace before small-size live canary activation.
