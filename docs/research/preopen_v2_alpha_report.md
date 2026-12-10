# PreOpen-V2 Multi-Asset & Horizon-Matched Predictive Alpha Report (Core-4)

> **2026-12-09 更正：本文核心数值不可作为部署依据。** 原研究在 `ref=idx-2` 计算信号，该 1m bar 到 `T-60s` 才收盘，而生产最晚在 `T-65s` 进场，存在系统性前视。生产应使用 `idx-3`。此外，Binance 1m OHLC4 只是结算代理，在 703 个真实结算窗口中与 winner 的一致率为 96.16%，不是 Chainlink 60s TWAP。本文仅保留作历史复现；修正后的审计、可信基线和新 alpha 验证见 [`preopen_btc_eth_alpha_20261209.md`](preopen_btc_eth_alpha_20261209.md)。

**Date**: 2026-12-08  
**Reproducible Harness**: [`scripts/preopen_v2_alpha_lab.py`](../../scripts/preopen_v2_alpha_lab.py)  
**Production Engine**: [`src/poly_mm/preopen_mr_5m.py`](../../src/poly_mm/preopen_mr_5m.py) + [`src/poly_mm/intel.py`](../../src/poly_mm/intel.py)  
**Data Coverage (Strictly Causal `t_rel = -60s`, Zero Lookahead)**:
- **2-Year Contiguous 1m Binance Spot + Perp (`2024-11-26 .. 2026-11-29`)**: `btc_1m`, `eth_1m`, `sol_1m`, `btc_perp_1m`, `eth_perp_1m`, `sol_perp_1m` (`1,053,260` aligned 1m bars).
- **Train (All Standardization & Cutoff Constants Frozen Here)**: `2024-11-26 .. 2025-11-30`
- **Strict OOS**: `2025-12-01 .. 2026-11-29` (`364` days, `12` months, `9/9` total quarters `2024Q4..2026Q4`).
- **Real Fee Cost Model**: `0.505` ask + `1.25¢` dynamic taker fee (`theta = 0.05`) = **`51.75¢`** (`52.25¢` at `ask = 0.51`).

---

## Executive Summary

Upgrading the single-asset `PreOpen-5m-MR` (`V1_MR4`) into a **Horizon-Matched, Spot+Perp+Cross-Asset Core-4 Pre-Open Portfolio (`BTC 5m`, `ETH 5m`, `BTC 15m`, `ETH 15m`)** delivers **`9/9` positive quarters on EVERY sleeve** and a Strict OOS **Annualized Sharpe of `+15.39`** (`+15.50` even on zero-perp Spot-Only fallback):

| Core-4 Sleeve (`P05/P95`) | Formula | Train WR / EV | OOS WR / EV (`51.75¢`) | OOS EV (`@0.51`) | OOS Exact Spot WR | OOS Sharpe | Max LS | OOS Months | All Quarters | Trades/Day |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC 5m` Full** | `v2_5m` | `55.18%` / `+3.43¢` | **`57.26%` / `+5.51¢`** | `+5.01¢` | `55.43%` | **`+11.09`** | `12` | **`12/12`** | **`9/9`** | `27.2/d` |
| **`ETH 5m` Full** | `v2_5m` | `56.38%` / `+4.63¢` | **`58.29%` / `+6.54¢`** | `+6.04¢` | `56.85%` | **`+12.82`** | `12` | **`12/12`** | **`9/9`** | `28.1/d` |
| **`BTC 15m` Full** | `v2_15m` | `56.76%` / `+5.01¢` | **`59.53%` / `+7.78¢`** | `+7.28¢` | `59.18%` | **`+8.78`** | **`9`** | **`12/12`** | **`9/9`** | `8.8/d` |
| **`ETH 15m` Full** | `v2_15m` | `57.94%` / `+6.19¢` | **`59.52%` / `+7.77¢`** | `+7.27¢` | `58.45%` | **`+8.92`** | `10` | `11/12` | **`9/9`** | `8.7/d` |
| **Core-4 Equal Portfolio (Full)** | 4 Sleeves | — | **`+1,707.2 sh`** | — | — | **`+15.39`** | Daily MDD `29.7sh` | — | **`9/9`** | `~72.8/d` |
| **Core-4 Spot-Only Fallback** | Zero Perp | — | **`+1,548.4 sh`** | — | — | **`+15.50`** | Daily MDD `21.8sh` | — | **`9/9`** | `~67.5/d` |

---

## Core First-Principles Findings

1. **Structural Skewness Arbitrage**: Across all 4 sleeves, linear 5m/15m mean return is only `+0.3–1.4 bps` (un-arbitrageable on linear exchanges after fees), whereas median return is `+1.4–5.0 bps` and binary WR is `57.3%–59.5%`. Even with a full `-300s` (5-minute) extra causal buffer, OOS WR remains `54.3%–57.5%`.
2. **Orthogonal Dual-Engine Alpha**:
   - **Mean-Reversion Exhaustion (`-` sign)**: Multi-horizon returns + 60m/240m **VWAP deviation** + 60m/240m **Range Extremity (`pos_rng`)** + Spot/Perp/Peer **15m OFI**.
   - **Perp-Spot Basis Convergence (`+` sign)**: `basis_chg_5m = Δlog(Perp/Spot)` carries the *opposite* sign — when Perp starts turning ahead of an oversold/overbought Spot market, convergence reinforces the snapback.
3. **Horizon-Matching Law (`v2_5m` vs `v2_15m`)**:
   - **`5m` (`v2_5m`)** includes `r_0_1m` (1m climax shock), lifting BTC 5m OOS Sharpe from `+9.72` (`V1_MR4`) to **`+11.09`** (`9/9` quarters).
   - **`15m` (`v2_15m`)** omits `r_0_1m` (1m noise dilutes 15m reversion) and adds 240m VWAP/Range anchors + Peer 60m VWAP.
4. **Fail-Open Spot-Only Fallback**: If Binance Perp or Peer klines are temporarily unavailable/stale, each sleeve cleanly falls back to its own Train-frozen Spot-Only weights and cutoffs (`Core-4 Spot` OOS Sharpe `+15.50`, `80.2%` positive days).
5. **Execution Invariants (Unchanged)**:
   - Evaluate & execute strictly in `t_rel ∈ [-70s, -65s]` (5s before opening 60s Chainlink TWAP begins).
   - 100% Buy-Only Capped-FAK (`max_ask <= 0.51`, `min_ask >= 0.45`, `max_book_spread <= 0.03`), **Pure Hold to Expiry** (`TP_LOCK = OFF`, `SL = OFF`, `Merge = OFF`).
   - Emit `-90s` and `-65s` CLOB probes (`probe_90s`, `probe_65s`) on every window for live fill-rate and L1 depth auditing across all 4 sleeves.

---

## Paper Deployment Manifest

- **Manifest**: [`config/research/paper_service_preopen_v2_core4.json`](../../config/research/paper_service_preopen_v2_core4.json)
- **Sleeves**:
  - `PREOPEN-V2-BTC5M` → `config/research/btc_5m_preopen_v2_paper.json`
  - `PREOPEN-V2-ETH5M` → `config/research/eth_5m_preopen_v2_paper.json`
  - `PREOPEN-V2-BTC15M` → `config/research/btc_15m_preopen_v2_paper.json`
  - `PREOPEN-V2-ETH15M` → `config/research/eth_15m_preopen_v2_paper.json`
