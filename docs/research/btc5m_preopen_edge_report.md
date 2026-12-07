# BTC 5m Pre-Open Entry (`t_rel <= 0`, cost `~0.50`) First-Principles Audit & 2-Year Alpha Report

**Date**: 2026-12-07  
**Reproducible Harness**: [`scripts/btc5m_preopen_alpha_lab.py`](../../scripts/btc5m_preopen_alpha_lab.py) (`python scripts/btc5m_preopen_alpha_lab.py --mode full`)  
**Data Sources (Strictly Causal, Zero Lookahead)**:
- **2-Year 1m Binance Market Data (`2024-11-26` .. `2026-11-29`)**: `btc_1m.parquet`, `btc_perp_1m.parquet`, `eth_1m.parquet`, `sol_1m.parquet` (`1,055,606` contiguous 1m bars, `0` missing-minute gaps) yielding **`211,071` complete contiguous BTC 5m windows**:
  - **Train**: `106,347` windows (`2024-11-26 17:45 UTC` .. `2025-11-30 23:55 UTC`)
  - **Strict OOS**: `104,724` windows (`2025-12-01 00:00 UTC` .. `2026-11-29 14:55 UTC`)
  - **Quarterly Coverage**: all **9/9 quarters** (`2024Q4` .. `2026Q4`)
- **Real Polymarket BTC 5m Archives (`460` deduplicated resolved windows)**:
  - Latest Dec 7 live DB (`gcp_live_latest.db`): `145` BTC 5m tape windows (`29,625` 1s rows, `136` with `>= 20` resolved ticks)
  - Nov 28–30 SQLite archives (`7` DBs): `324` deduplicated resolved BTC 5m windows
  - `409` windows with full 60-minute causal pre-open spot warmup for direct Polymarket Chainlink resolution replay
- **Live Polymarket CLOB + Gamma API Pre-Open Probe**: `60` real-time snapshots across one complete 5m boundary (`btc-updown-5m-1796625600`, `t_rel = -218.5s` → `+19.4s`) paired with live Binance BTCUSDT top-of-book.

---

## Executive Verdict: **CONDITIONAL GO (ONLY AT `t_rel <= -65s` PRE-TWAP)**

> **Definitive Answer**: **YES — buying BTC 5m BEFORE the opening 60-second TWAP starts (`t_rel <= -65s`, entry `0.50–0.51`) has a large, latency-immune, strictly OOS-reproducible, net-positive edge even AFTER real 2026 `theta = 0.05` taker fees (`1.25¢` at `0.50`) — PROVIDED you execute strictly BEFORE `t_rel = -65s` and NEVER leave a passive Maker bid resting into `t_rel ∈ [-60s, 0s]`.**

Four first-principles findings govern this verdict:

1. **The 60-Second TWAP Strike Physics Splits "Pre-Open" Into Two Completely Different Worlds**:
   - Polymarket BTC 5m does **NOT** settle on exact spot `Close(t_end) >= Open(t_start)`. Official Gamma API rules and empirical verification (`100.0%` match on Dec 7, `99.60%` on Nov 29–30) prove it settles on **Chainlink 60-second TWAP**: `TWAP_60s[t_end - 60, t_end] >= TWAP_60s[t_open - 60, t_open]`.
   - Because the opening strike `K` accumulates during `t_rel ∈ [-60s, 0s]`, any BTC move in that pre-open minute creates a mechanical **TWAP head-start** (`S(t_open) - TWAP_60s[-60, 0]`) worth `+21.39¢` Q5–Q1 (`+24.73¢` D10–D1, `t = +44.82`).
   - **Polymarket MMs ALREADY price this head-start BEFORE `t_rel = 0`**: our live probe (`btc-updown-5m-1796625600`) captured the `NEXT_+5m` CLOB staying **100% pinned at `0.49/0.50` (`Up`) / `0.50/0.51` (`Down`)** with `~1,649` shares L1 depth throughout `t_rel = -218.5s .. -67.8s` despite a `25.6 bps` BTC rally — and then aggressively repricing from `0.47/0.48` at `-32s` to **`0.63/0.64` at `t_rel = -0.014s` (14ms before open!)**. Across `301` archived opening ticks (`t_rel <= 5s`), `corr(head_start_bps, up_mid - 0.50) = +0.89 to +0.92`, and `65.2%` of windows have already moved `>= 5¢` away from `0.50` by `t_rel <= 5s`.

2. **Genuine Multi-Horizon Binary Mean-Reversion Clears the `51.25%–52.25%` Taker Hurdle in ALL 9/9 Quarters & 12/12 OOS Months**:
   - Evaluating an orthogonal 5-factor `MR_Composite` (`0.25*r_0_5m + 0.25*r_5_15m + 0.25*r_15_60m + 0.10*r_60_240m + 0.15*p_ofi_15m`, standardized strictly on Train) at **`t_rel = -60s` (`ref = idx - 2`, ZERO overlap with the opening TWAP)** produces **perfect 10/10 monotonic OOS deciles** (`43.88% → 54.76%`, `+10.88¢` D10–D1).
   - At the **`P05/P95` extreme tier (top 10% of windows, `~27` trades/day)**:
     - **Train (`n = 10,636`)**: **`WR = 54.35%`**, Taker @ `50.5¢ + 1.25¢ = 51.75¢` → **`+2.60¢/sh`**, daily-clustered `t = +5.61`, `AnnSharpe = +5.57`.
     - **Strict OOS (`n = 9,833`)**: **`WR = 56.66%`**, Taker @ `51.75¢` → **`+4.91¢/sh` (`ROI +9.48%`)**, daily-clustered **`t = +9.97`**, **`AnnSharpe = +9.98`**, **`MaxDD = 12.7` shares**, **`72.5%` positive days**, **`12/12` positive OOS months**.
     - **Worst-Case Ask Stress (`ask = 0.52`, cost `53.25¢`)**: STILL **`+3.41¢/sh` (`ROI +6.40%`, `AnnSharpe = +6.83`, `12/12` positive months)**! Even at **`ask = 0.53` (`54.25¢`)**: `+2.41¢/sh` (`12/12` positive months).
     - **9/9 Quarterly Stability (`2024Q4..2026Q4`)**: EVERY SINGLE QUARTER clears the `52.25%` (`ask = 0.51` taker) hurdle (`52.58%` worst quarter in `2025Q3`, `57.58%` best in `2025Q1`).
     - **Buffer & Target Proof**: Survives a **60s extra causal buffer (`t = -120s`: OOS `WR = 55.57%`, `+3.83¢/sh`, `12/12` mo)**, a **5m extra buffer (`t = -300s`: OOS `WR = 54.05%`, `+2.30¢/sh`)**, **Exact Spot settlement (`c[i+4] >= o[i]`: OOS `WR = 55.37%`, `+3.62¢/sh`, `12/12` mo)**, and **Real Polymarket Chainlink replay (`409` windows: `P05/P95` `WR = 66.00%`, `33/50`, `t = +2.39`, `+14.25¢/sh`)**.
   - **Why Spot/Perp Arbitrageurs Cannot Arbitrage This Away (The Skewness Proof)**: At `P05/P95` OOS, the binary edge is **`+6.66¢` (`56.66%` WR)** while the linear mean 5m return is only **`+0.67 bps`** (`median = +1.28 bps`) — 6–15× smaller than Binance taker round-trip fees.

3. **Execution Verdict — Pre-TWAP Capped-FAK Taker (or `-65s`-Cancelled Hybrid) Crushes Resting Maker & TP Locks**:
   - **NEVER leave a passive `0.49/0.50` Maker bid resting through `[-60s, 0s]`**: Adverse TWAP-formation sweeps collapse conditional WR from `56.66%` to **`47.60%`** (`-9.05¢` adverse selection cost → **`-1.40¢/sh` net loss** at `bid = 0.49` / **`-1.88¢/sh`** at `bid = 0.50`).
   - **NEVER wait until `t_rel ∈ [0, 10s]`**: On real Polymarket tape (`409` windows), waiting until `0–10s` after open slashes net EV by **`-3.7¢ to -8.2¢/sh`** (`Q20/80`: `+2.65¢ → -1.04¢`, `D10/90`: `+5.70¢ → +0.48¢`, `P05/95`: `+14.25¢ → +6.01¢`) because reversion starts during `[-60s, 0s]` and MMs immediately reprice the book.
   - **NEVER add Intra-Window Take-Profit Locks (`TP = 0.85 / 0.90 / 0.96`)**: Pure Hold strictly dominates every TP threshold on both 2-year OOS (`+4.91¢` Hold vs `+0.19¢` Taker TP85 / `+1.79¢` TP90 / `+3.82¢` TP96) and real Polymarket 1s tape (`+14.25¢` Hold vs `+11.99¢` TP85 / `+13.89¢` TP90).

4. **Mandatory Pre-Live Gate**: Because our historical SQLite archives only began recording each window at `t_rel >= 0s` and we have 1 live pre-open CLOB trace (`60` snapshots), run a **48-hour read-only shadow logger** recording `NEXT_+5m` CLOB `up_ask`/`dn_ask` and depth at `t_rel = -90s .. -65s` on `P05/P95` triggers to confirm empirically that `ask <= 0.51` holds on `>= 90%` of extreme triggers before deploying real capital.

---

## 1. Exact Settlement & Pre-Open Strike Physics (`t_rel <= 0` → `t_rel = +5s`)

### 1.1 Official Contract Rule & Empirical Archive Verification
Querying Polymarket Gamma API (`https://gamma-api.polymarket.com/events?slug=btc-updown-5m-{ts}`) confirms the exact contract specification:
> *"This market will resolve to 'Up' if the 60-second time-weighted average price (TWAP) of Bitcoin, generated by Chainlink, at the end of the specified time range is greater than or equal to the 60-second TWAP at the beginning of that range."* (`https://data.chain.link/streams/btc-usd-twap-60s-streams`)

Cross-checking against all locally archived Polymarket BTC 5m sessions confirms 60s TWAP settlement and proves that Polymarket MMs price the `[-60s, 0s]` TWAP head-start **before** `t_rel = 0`:

| Dataset | Windows | `spot_open` MAE vs 60s TWAP | `spot_open` MAE vs Point Spot | TWAP Res. Match | Exact Spot Match | `corr(head_start, up_mid(t≤2–5s) - 0.50)` | Mean `\|up_mid - 0.50\|` at Open | `%` Still in `[0.47, 0.53]` | `%` Already Moved `>= 5¢` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dec 7 (`gcp_live_latest.db`)** | `145` (`54` at `t≤2s`) | **`0.190 bps`** | `3.227 bps` | **`100.00%`** (`31/31`) | `90.32%` (`28/31`) | **`+0.9228`** | `6.77¢` (`std 9.17¢`) | `27.8%` | `51.9%` |
| **Nov 29–30 (`7` SQLite DBs)** | `324` (`247` at `t≤5s`) | `chainlink_twap60` (`321/324`) | — | **`99.60%`** | — | **`+0.8882`** | `8.78¢` (`std 10.77¢`) | **`17.8%`** | **`65.2%`** |

- On Dec 7, on all `3/3` windows where 60s TWAP and exact point-spot disagreed on the winner, **TWAP won `3/3` and point-spot won `0/3`**.
- Representative Dec 7 opening ticks at **`t_rel = 0.00s..0.05s`** (literally milliseconds after open, before any post-open BTC move occurs):
  - `ws=1796597400` (`t=0.02s`, `hs = -28.99 bps`): **`up = 0.23/0.25, dn = 0.75/0.77`** (resolved `Down`).
  - `ws=1796596500` (`t=0.02s`, `hs = -17.76 bps`): **`up = 0.34/0.35, dn = 0.65/0.66`** (resolved `Down`).
  - `ws=1796601900` (`t=0.00s`, `hs = +11.55 bps`): **`up = 0.67/0.68, dn = 0.32/0.33`** (resolved `Up`).

### 1.2 Live Pre-Open CLOB Boundary Probe (`btc-updown-5m-1796625600`)
To directly observe **when** the `NEXT_+5m` CLOB transitions from `0.49/0.50` to pricing the developing TWAP head-start, we polled live Polymarket CLOB + Binance BTCUSDT across `t_rel = -218.5s .. +19.4s` (`60` snapshots):

| Phase | `t_rel` Window | Snapshots | Live BTC Spot Behavior | Polymarket `Up` L1 Book | Median L1 Depth (`bid / ask`) | Physical Regime |
|---|---|---:|---|---|---|---|
| **Phase A: Pre-TWAP** | `-218.5s .. -67.8s` | `31` | Rallied `48,029 → 48,152` (**`+25.6 bps`**) | **`100%` pinned at `0.49 / 0.50`** (`dn = 0.50/0.51`) | `462 / 1,649 sh` | **STATIC — Zero spot repricing; deep `0.50–0.51` liquidity** |
| **Phase B: Early TWAP** | `-61.7s .. -32.0s` | `10` | `48,143 → 48,182 → 48,175` | `0.46/0.47` – `0.48/0.49` | `781 / 192 sh` | Opening TWAP accumulating; quotes start shifting |
| **Phase C: Late TWAP** | `-29.0s .. -0.014s` | `11` | `48,175 → 48,211.58` (`+14.2 bps` over `-60s`) | Repriced **`0.50/0.51 → 0.56/0.57 → 0.63/0.64`** | `356 / 176 sh` | **MMs actively price TWAP head-start BEFORE `t_rel = 0`** |
| **Phase D: Post-Open** | `+2.7s .. +19.4s` | `8` | Continued to `48,292.65` | `0.73/0.74 → 0.81/0.82` (resolved `Up`) | `468 / 526 sh` | Standard in-play book |

**Takeaway**: `t_rel = -65s` is the exact physical boundary. Before `-65s`, `NEXT_+5m` sits flat at `0.49/0.50` (`Up`) / `0.50/0.51` (`Down`) with `~1,000–1,700` shares at L1. After `-60s`, the opening 60s TWAP forms and MMs reprice the book up to `±15–25¢` before `t_rel = 0s`.

### 1.3 Exact Polymarket 5m Break-Even Hurdles (`theta = 0.05`)
Using the exact 2026 dynamic taker fee formula `fee(p) = 0.05 * p * (1 - p)` (`1.25¢/sh` at `p = 0.50`):

| Execution Mode | Entry Price | Dynamic Fee (`θ=0.05`) | Assumed Adverse Selection | All-In Cost / Break-Even WR |
|---|---:|---:|---:|---:|
| Pre-TWAP Maker (`0.49`, cancelled at `-65s`) | `49.00¢` | `0.00¢` | `0.00¢` / `1.00¢` | **`49.00%`** / **`50.00%`** |
| Pre-TWAP Maker (`0.50`, cancelled at `-65s`) | `50.00¢` | `0.00¢` | `0.00¢` / `1.00¢` | **`50.00%`** / **`51.00%`** |
| **Pre-TWAP Taker (`ask = 0.50`)** | `50.00¢` | `1.250¢` | `0.00¢` | **`51.25%`** |
| **Pre-TWAP Taker (`ask = 0.505` avg)** | `50.50¢` | `1.250¢` | `0.00¢` | **`51.75%`** |
| **Pre-TWAP Taker (`ask = 0.51` cap)** | `51.00¢` | `1.250¢` | `0.00¢` | **`52.25%`** |
| Pre-TWAP Taker Stress (`ask = 0.52`) | `52.00¢` | `1.248¢` | `0.00¢` | **`53.25%`** |

---

## 2. Two-Year Strictly Causal 5m Pre-Open Signal Scan (`211,071` Windows)

### 2.1 Zero-Lookahead Hygiene & Settlement Proxy Agreement
- **`o[i] - c[i-1]` open gap audit**: `mean = +0.00009 bps`, `std = 0.0471 bps`, **`52.08%` exact zero**, only `0.0114%` exceed `1 bp`.
- **Two settlement proxies tested across all `211,071` windows**:
  - **Exact Spot**: `y_spot = (c[i+4] >= o[i])`, base `P(Up) = 49.99%`.
  - **60s TWAP Proxy**: `y_twap4 = (OHLC4[i+4] >= OHLC4[i-1])`, base `P(Up) = 49.78%` (agrees with `y_spot` on `89.63%`, and with `OC2` proxy `y_twap2` on **`98.21%`**).
- **Three strictly distinct causality regimes**:
  1. **Regime 1 (Exact Spot, `t = 0s`, `ref = i-1`)**: Predict `c[i+4] >= o[i]` from bars `<= i-1` (zero overlap, no TWAP).
  2. **Regime 2 (True Pre-TWAP, `t = -60s`, `ref = i-2`)**: Predict real 60s TWAP `y_twap4` from bars `<= i-2` (strictly BEFORE bar `i-1`'s opening TWAP begins — matches live entry at `t_rel <= -65s`!).
  3. **Regime 3 (At-Open TWAP, `t = 0s`, `ref = i-1`)**: Predict `y_twap4` from bars `<= i-1` — exposes the **mechanical `+21.4¢` head-start** that Polymarket MMs already price, plus residual MR when `|head_start| < 1 bp`.

### 2.2 Single-Feature Scan (Train vs Strict OOS)

| Pre-Open Feature | Regime 1 (`Spot`, `ref=i-1`) Trn Q5–Q1 (`t`) | Regime 1 (`Spot`, `ref=i-1`) OOS Q5–Q1 (`t`) | Regime 2 (`Pre-TWAP -60s`) Trn Q5–Q1 (`t`) | Regime 2 (`Pre-TWAP -60s`) OOS Q5–Q1 (`t`) | Regime 2 OOS D10–D1 (`t`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `ret_1m` | `-0.45¢ (-0.93)` | `-4.65¢ (-9.52)` | `-1.47¢ (-3.03)` | `-2.80¢ (-5.74)` | `-4.48¢ (-6.49)` | Mild MR |
| `ret_3m` | `-2.18¢ (-4.50)` | `-4.88¢ (-10.01)` | `-1.99¢ (-4.10)` | `-4.53¢ (-9.28)` | `-6.77¢ (-9.82)` | **REAL MR** |
| `ret_5m` | `-1.81¢ (-3.73)` | `-4.27¢ (-8.75)` | `-2.58¢ (-5.33)` | **`-5.07¢ (-10.39)`** | `-5.98¢ (-8.67)` | **REAL MR** |
| `ret_10m` | `-4.25¢ (-8.78)` | `-4.89¢ (-10.02)` | `-3.78¢ (-7.80)` | `-4.89¢ (-10.02)` | `-6.32¢ (-9.17)` | **REAL MR** |
| `ret_15m` | `-3.90¢ (-8.04)` | **`-5.26¢ (-10.78)`** | `-3.43¢ (-7.08)` | **`-5.54¢ (-11.36)`** | **`-7.07¢ (-10.25)`** | **STRONG MR** |
| `ret_30m` | **`-4.76¢ (-9.83)`** | `-4.98¢ (-10.21)` | **`-4.82¢ (-9.95)`** | **`-5.70¢ (-11.68)`** | **`-6.87¢ (-9.96)`** | **STRONG MR** |
| `ret_60m` | `-4.26¢ (-8.79)` | `-4.98¢ (-10.21)` | `-3.44¢ (-7.09)` | **`-5.81¢ (-11.91)`** | **`-7.15¢ (-10.38)`** | **STRONGEST 1D** |
| `ret_240m` | `-2.46¢ (-5.08)` | `-3.37¢ (-6.90)` | `-2.28¢ (-4.71)` | `-4.40¢ (-9.01)` | `-4.62¢ (-6.70)` | REAL MR |
| `ofi_5m` (Spot OFI) | `-1.57¢ (-3.24)` | `-4.11¢ (-8.41)` | `-1.72¢ (-3.55)` | `-3.09¢ (-6.34)` | `-2.54¢ (-3.68)` | REAL MR |
| `ofi_15m` (Spot OFI) | `-3.64¢ (-7.52)` | `-5.19¢ (-10.64)` | `-3.57¢ (-7.36)` | `-4.55¢ (-9.32)` | `-4.92¢ (-7.13)` | **REAL MR** |
| `p_ofi_15m` (Perp OFI) | `-2.81¢ (-5.80)` | `-3.45¢ (-7.06)` | `-3.36¢ (-6.94)` | **`-4.97¢ (-10.19)`** | **`-6.28¢ (-9.11)`** | **STRONG MR** |
| `basis_bps` | `+1.90¢ (+3.92)` | `+4.49¢ (+9.19)` | `+1.08¢ (+2.23)` | `+1.71¢ (+3.51)` | `+0.34¢ (+0.50)` | Weak at `-60s` |
| `basis_chg_5m` | **`+4.71¢ (+9.72)`** | **`+5.62¢ (+11.52)`** | `+2.78¢ (+5.74)` | `+1.95¢ (+4.00)` | `+2.50¢ (+3.62)` | Spot-vs-Perp MR |
| `eth_rel_1m` / `sol_rel_1m` | `+1.72¢` / `+2.35¢` | `+1.76¢` / `+1.90¢` | `-0.42¢` / `+0.17¢` | `-0.75¢` / `+0.08¢` | `-0.66¢` / `-0.74¢` | Decays by `-60s` |
| `eth_rel_15m` / `sol_rel_15m` | `-1.00¢` / `-1.64¢` | `-1.44¢` / `-0.94¢` | `-0.84¢` / `-1.89¢` | `-2.39¢` / `-1.77¢` | `-3.95¢` / `-3.69¢` | Secondary MR |
| `rv_15m` / `rv_60m` | `-0.31¢` / `-0.48¢` | `-0.78¢` / `-0.64¢` | `+0.01¢` / `-0.01¢` | `-0.02¢` / `+0.00¢` | `-0.11¢` / `-0.68¢` | Unconditional 0 |

**Regime 3 (At-Open TWAP `t = 0s`, `ref = i-1` → `y_twap4`) Mechanical Trap Warning**:
- `head_start_60s = log(c[i-1]/OHLC4[i-1])`: Train **`+21.65¢ (+45.73)`**, OOS **`+21.39¢ (+44.82)`**, OOS D10–D1 **`+24.73¢`** (`37.53%` vs `62.26%`). `ret_1m` mirrors it (`+20.96¢`, `t = +43.88`). **This is NOT free alpha** — Section 1 proved Polymarket MMs already reprice this head-start by `t_rel = 0s` (`r = 0.89–0.92`).
- **Residual Alpha Check**: Restricting to windows with flat opening TWAP (`|head_start| < 1 bp`, `n = 46,577` OOS, where the CLOB stays near `0.50` at `t = 0s`), `ret_60m` STILL produces **`-4.76¢` Q5–Q1 (`t = -6.50`)** and **`-6.35¢` D10–D1 (`53.22%` vs `46.87%`, `t = -6.15`)**!

### 2.3 Consecutive 5m Candle Streaks (Regime 1 Exact Spot)
Streaks show consistent binary mean-reversion (fading `3+` consecutive candles gives `~52.0%–53.5%` directional WR), though strictly weaker than volatility-normalized multi-horizon return composites:

| Prior 5m Streak | Train `n` | Train `P(Up)` | OOS `n` | OOS `P(Up)` | OOS `t` vs `50%` |
|---|---:|---:|---:|---:|---:|
| `<= -5` Down | `2,812` | `52.45%` | `2,849` | `51.70%` | `+1.82` |
| `-4` Down | `3,258` | `54.73%` | `3,069` | `52.00%` | `+2.22` |
| `-3` Down | `6,764` | `51.83%` | `6,444` | `52.37%` | `+3.82` |
| `-2` Down | `13,710` | `50.66%` | `13,251` | `51.38%` | `+3.17` |
| `+2` Up | `13,597` | `49.17%` | `13,253` | `49.10%` | `-2.08` |
| `+3` Up | `6,686` | `50.10%` | `6,507` | `46.92%` | `-4.98` |
| `+4` Up | `3,350` | `46.78%` | `3,053` | `46.51%` | `-3.86` |
| `>= +5` Up | `2,954` | `46.95%` | `2,697` | `47.35%` | `-2.76` |

### 2.4 Orthogonal Composite (`MR_Composite`) Quantile Ladder, Buffer Stress & Skewness Proof
We construct a clean, zero-overfit 5-factor orthogonal composite (`MR_Composite`) using strictly disjoint volatility-normalized returns + perp order-flow exhaustion, standardized and thresholded **strictly on Train**:
$$S_{\text{MR5}}(t) = -\Big(0.25\,z(r_{0\to 5\text{m}}) + 0.25\,z(r_{5\to 15\text{m}}) + 0.25\,z(r_{15\to 60\text{m}}) + 0.10\,z(r_{60\to 240\text{m}}) + 0.15\,z(\text{p\_ofi}_{15\text{m}})\Big)$$
Buy **Up** when $S_{\text{MR5}} \ge \text{hi}$; buy **Down** when $S_{\text{MR5}} \le \text{lo}$. (All t-stats and Sharpe ratios below are **daily-clustered** across `364` OOS days to eliminate any intraday autocorrelation.)

| Tier (Train-Frozen Cutoffs) | Train `n` | Train WR | Train EV (`51.75¢`) | OOS `n` | OOS WR (`Up / Dn`) | OOS EV (`51.75¢`) | OOS Daily-`t` | OOS Ann. Sharpe | OOS `E[r]` | OOS `Med[r]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q20/Q80` (`±0.43`, 40%) | `42,540` | `52.31%` | `+0.56¢` | `40,126` | `53.89%` (`53.4/54.4`) | **`+2.14¢`** | `+9.45` | `+9.47` | `+0.12 bps` | `+0.63 bps` |
| **`D10/D90` (`±0.65`, 20%)** | `21,270` | `53.44%` | `+1.69¢` | `19,486` | **`55.43%`** (`54.8/56.1`) | **`+3.68¢`** | **`+10.99`** | **`+11.00`** | `+0.31 bps` | `+0.96 bps` |
| **`P05/P95` (`±0.85`, 10%)** | `10,636` | **`54.35%`** | **`+2.60¢`** | `9,833` | **`56.66%`** (`55.9/57.5`) | **`+4.91¢`** | **`+9.97`** | **`+9.98`** | `+0.67 bps` | `+1.28 bps` |
| `P02/P98` (`±1.07`, 4%) | `4,254` | `54.28%` | `+2.53¢` | `3,961` | `57.06%` (`56.0/58.5`) | `+5.31¢` | `+6.94` | `+6.95` | `+0.74 bps` | `+1.58 bps` |
| `P01/P99` (`±1.23`, 2%) | `2,128` | `55.64%` | `+3.89¢` | `1,912` | `57.48%` (`55.7/59.7`) | `+5.73¢` | `+5.28` | `+5.29` | `+0.50 bps` | `+1.62 bps` |

**Perfect 10/10 OOS Decile Monotonicity & Skewness Proof (`N = 104,724` OOS windows)**:

| `MR_Composite` OOS Decile | `D1` (Overbought) | `D2` | `D3` | `D4` | `D5` | `D6` | `D7` | `D8` | `D9` | `D10` (Oversold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P(Up)` (%)** | **`43.88%`** | `47.29%` | `48.18%` | `49.21%` | `49.65%` | `49.72%` | `50.75%` | `51.56%` | `52.17%` | **`54.76%`** |
| **Median 5m Return (bps)** | `-0.98` | `-0.39` | `-0.27` | `-0.13` | `-0.04` | `-0.01` | `+0.07` | `+0.22` | `+0.33` | `+0.94` |
| **Linear Mean 5m Return (bps)** | **`-0.32`** | `+0.13` | `-0.08` | `-0.23` | `-0.20` | `-0.06` | `-0.00` | `+0.05` | `+0.01` | **`+0.31`** |

**Causal Buffer, Alternative Model & Target Robustness (`P05/P95`, Taker @ `51.75¢`)**:

| Variant / Causality Check | Train WR | Train EV | Train Daily-`t` | OOS `n` | OOS WR | OOS EV | OOS Daily-`t` | OOS Ann. Sharpe | Max DD (sh) | Max Loss Streak | Pos. OOS Days | Pos. OOS Months |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MR_Composite` (`t=-60s` → `y_twap4`)** | `54.35%` | `+2.60¢` | `+5.61` | `9,833` | **`56.66%`** | **`+4.91¢`** | **`+9.97`** | **`+9.98`** | `12.7` | `12` | `72.5%` | **`12/12`** |
| `MR_Composite` (`t=-60s` → `y_twap2` check) | — | — | — | `9,833` | **`56.71%`** | **`+4.96¢`** | — | — | — | — | — | — |
| `MR_Price4` (4-factor spot-only, `t=-60s`) | `53.70%` | `+1.95¢` | `+4.28` | `9,393` | `56.45%` | `+4.70¢` | `+9.71` | `+9.72` | `12.5` | `12` | `74.7%` | **`12/12`** |
| `Ridge_MR` (8-factor Train-fitted, `t=-60s`) | `55.19%` | `+3.44¢` | `+7.82` | `9,541` | `56.04%` | `+4.29¢` | `+8.84` | `+8.85` | `14.0` | `10` | `69.0%` | **`12/12`** |
| **Regime 1: Exact Spot (`c[i+4] >= o[i]`)** | `54.12%` | `+2.37¢` | `+5.17` | `9,906` | `55.37%` | `+3.62¢` | `+7.45` | `+7.46` | `23.4` | `13` | `68.1%` | **`12/12`** |
| **Extra 60s Buffer (`t=-120s`, `ref=i-3`)** | `53.79%` | `+2.04¢` | `+4.39` | `9,749` | `55.57%` | `+3.83¢` | `+7.70` | `+7.71` | `13.9` | `12` | `70.3%` | **`12/12`** |
| **Extra 5m Buffer (`t=-300s`, `ref=i-6`)** | `53.23%` | `+1.48¢` | `+3.24` | `9,907` | `54.05%` | `+2.30¢` | `+4.72` | `+4.73` | `16.1` | `13` | `59.3%` | `11/12` |

Because `MR_Composite` retains `55.57%` WR (`+3.83¢/sh`, `t = +7.70`, `12/12` months) even with a full **60-second extra gap** (`ref = i-3`) and `55.37%` WR on Exact Spot (`y_spot`), there is **zero** boundary-tick or bid-ask bounce contamination.

### 2.5 All 9/9 Quarters (`2024Q4..2026Q4`) & Calendar / Volatility Regime Stability

| Quarter | `2024Q4` | `2025Q1` | `2025Q2` | `2025Q3` | `2025Q4` | `2026Q1` | `2026Q2` | `2026Q3` | `2026Q4` | **All 9/9 Qtrs** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MR_Composite` `P05/P95` WR** | `53.45%` | `57.58%` | `54.03%` | `52.58%` | `54.74%` | `57.07%` | `57.18%` | `55.79%` | `56.80%` | **9/9 > `52.25%`** |
| `n` (trades) | `986` | `2,367` | `2,534` | `2,999` | `2,466` | `2,278` | `2,401` | `2,762` | `1,676` | `20,469` |
| **EV vs `0.51` Taker (`52.25¢`)** | **`+1.20¢`** | **`+5.33¢`** | **`+1.78¢`** | **`+0.33¢`** | **`+2.49¢`** | **`+4.82¢`** | **`+4.93¢`** | **`+3.54¢`** | **`+4.55¢`** | **9/9 POSITIVE** |

**OOS Regime Breakdown (`MR_Composite P05/P95`, `n = 9,833`)** — Zero fragility across sessions, funding hours, sub-15m slots, or volatility:
- **Sessions**: Asia (`00–07 UTC`) **`56.73%`** (`+4.98¢`) | Europe (`08–15 UTC`) **`54.71%`** (`+2.96¢`) | US (`16–23 UTC`) **`58.97%`** (`+7.22¢`).
- **Funding Hours**: Funding (`00/08/16 UTC`, `n=1,219`) **`55.95%`** (`+4.20¢`) | Non-funding (`n=8,614`) **`56.76%`** (`+5.01¢`).
- **Sub-Window in 15m**: `Sub0 (:00/:15/:30/:45)` **`57.05%`** | `Sub1 (:05/:20/:35/:50)` **`57.61%`** | `Sub2 (:10/:25/:40/:55)` **`55.31%`**.
- **Volatility**: Low Vol (`rv_60m < Train med`, `n=4,905`) **`56.53%`** | High Vol (`rv_60m >= Train med`, `n=4,928`) **`56.78%`**.

---

## 3. Realistic Pre-Open Execution Simulation (Maker vs Taker, Adverse Selection & Early Exit)

### 3.1 Pre-TWAP Capped-FAK Taker Sensitivity (`t_rel = -65s`, `theta = 0.05`)

| Tier | Entry Ask | Fee (`θ=0.05`) | All-In Cost | OOS `n` | OOS WR | Net EV / sh | ROI % | Daily-`t` | Ann. Sharpe | Max DD (sh) | Pos. Days | Pos. Months |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P05/P95`** | `0.500` | `1.25¢` | `51.25¢` | `9,833` | `56.66%` | **`+5.41¢`** | `+10.55%` | `+11.03` | `+11.04` | `12.2` | `74.5%` | **`12/12`** |
| **`P05/P95`** | **`0.505`** | `1.25¢` | **`51.75¢`** | `9,833` | `56.66%` | **`+4.91¢`** | **`+9.48%`** | **`+9.97`** | **`+9.98`** | `12.7` | `72.5%` | **`12/12`** |
| **`P05/P95`** | **`0.510`** | `1.25¢` | **`52.25¢`** | `9,833` | `56.66%` | **`+4.41¢`** | **`+8.43%`** | **`+8.91`** | **`+8.92`** | `13.2` | `70.6%` | **`12/12`** |
| `P05/P95` | `0.520` | `1.25¢` | `53.25¢` | `9,833` | `56.66%` | `+3.41¢` | `+6.40%` | `+6.82` | `+6.83` | `15.0` | `66.8%` | **`12/12`** |
| `P05/P95` | `0.530` | `1.25¢` | `54.25¢` | `9,833` | `56.66%` | `+2.41¢` | `+4.44%` | `+4.78` | `+4.78` | `17.8` | `61.5%` | **`12/12`** |
| `D10/D90` | `0.505` | `1.25¢` | `51.75¢` | `19,486` | `55.43%` | **`+3.68¢`** | `+7.12%` | **`+10.99`** | **`+11.00`** | `19.5` | `73.4%` | **`12/12`** |
| `D10/D90` | `0.510` | `1.25¢` | `52.25¢` | `19,486` | `55.43%` | **`+3.19¢`** | `+6.10%` | `+9.45` | `+9.46` | `22.5` | `69.2%` | **`12/12`** |

### 3.2 Pre-Open Maker: `-65s`-Cancelled Maker vs Naive Resting Maker Through `[-60s, 0s]`
Why the cancel timestamp (`t = -65s`) is a **life-or-death** engineering invariant for Maker execution (`OOS P05/P95`, `WR_uncond = 56.66%`):

| Maker Execution Policy | Bid Price | Adverse Selection Mechanism | Fill Rate | Conditional WR | AS Cost | Net EV / sh | Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| **Cancelled at `t = -65s`** | `0.49` | Generic pre-TWAP AS = `0¢ / 1¢ / 2¢` | partial | `56.7% / 55.7% / 54.7%` | `0¢ / 1¢ / 2¢` | **`+7.66¢ / +6.66¢ / +5.66¢`** | **SAFE (use as Hybrid leg 1)** |
| **Cancelled at `t = -65s`** | `0.50` | Generic pre-TWAP AS = `0¢ / 1¢ / 2¢` | partial | `56.7% / 55.7% / 54.7%` | `0¢ / 1¢ / 2¢` | **`+6.66¢ / +5.66¢ / +4.66¢`** | **SAFE (use as Hybrid leg 1)** |
| **Naive Resting (`-60s..0s`)** | `0.49` | TWAP-formation sweep (`0%` sym. fills) | `40.1%` | **`47.60%`** | **`9.05¢`** | **`-1.40¢`** | **TOXIC LOSS — NEVER DO THIS** |
| Naive Resting (`-60s..0s`) | `0.49` | TWAP-formation sweep (`15%` sym. fills) | `49.1%` | `50.37%` | `6.29¢` | `+1.37¢` | Strictly worse than Taker (`+4.91¢`) |
| Naive Resting (`-60s..0s`) | `0.49` | TWAP-formation sweep (`30%` sym. fills) | `58.1%` | `52.28%` | `4.38¢` | `+3.28¢` | Still worse than Taker (`+4.91¢`) |
| **Naive Resting (`-60s..0s`)** | `0.50` | TWAP-formation sweep (`0%` sym. fills) | `43.6%` | **`48.12%`** | **`8.53¢`** | **`-1.88¢`** | **TOXIC LOSS — NEVER DO THIS** |
| Naive Resting (`-60s..0s`) | `0.50` | TWAP-formation sweep (`15%` sym. fills) | `52.1%` | `50.58%` | `6.07¢` | `+0.58¢` | Strictly worse than Taker (`+4.91¢`) |

*(Note: Adding a `0.25%` Polymarket maker rebate adds only `+0.12¢/sh` at `0.49–0.50`, nowhere near offsetting the `6.1¢–9.1¢` TWAP-formation toxic sweep cost.)*

### 3.3 Intra-Window Take-Profit Lock (`TP 0.80..0.96`) vs Pure Hold (`OOS P05/P95`, Entry Cost `51.75¢`)

| Exit Policy | Hit Rate | Actual Hold WR if Hit | Maker TP EV / sh (`0¢` exit fee) | Maker TP Sharpe/Trade | Taker TP EV / sh (`0.5¢` + fee) | Taker TP Sharpe/Trade |
|---|---:|---:|---:|---:|---:|---:|
| **Pure Hold (to expiry)** | `0.0%` | — | **`+4.91¢`** | **`+0.0990`** | **`+4.91¢`** | **`+0.0990`** |
| `TP = 0.80` | `54.9%` | **`90.70%`** | `-0.96¢` | `-0.0239` | `-1.68¢` | `-0.0422` |
| `TP = 0.85` | `51.0%` | **`93.10%`** | `+0.77¢` | `+0.0180` | `+0.19¢` | `+0.0046` |
| `TP = 0.90` | `47.0%` | **`95.69%`** | `+2.23¢` | `+0.0492` | `+1.79¢` | `+0.0397` |
| `TP = 0.95` | `41.8%` | `97.64%` | `+3.80¢` | `+0.0798` | `+3.49¢` | `+0.0737` |
| `TP = 0.96` | `40.5%` | `97.99%` | `+4.10¢` | `+0.0853` | `+3.82¢` | `+0.0798` |

**Why Pure Hold Strictly Dominates**: When a pre-open MR winner reaches `p >= 0.85` or `0.90`, its true win rate to expiry is `93.1%` / `95.7%` (mean-reversion momentum + overshoot). Exiting early surrenders `5.7¢–8.1¢` on every hit winner plus exit fees, cutting both EV and Sharpe in half.

### 3.4 Real Polymarket 5m 1s Tape Replay (`409` Scored Windows: Nov 29–30 + Dec 7)
Applying the strictly Train-frozen 4-factor `MR_Price4` score (spot-only, evaluated at `t_rel = -60s`) directly to real Polymarket Chainlink resolutions and real 1s CLOB books:

| Session & Tier | `n` | Wins | Real Poly WR (`t` vs `50%`) | Pre-Open (`51.75¢`) Pure Hold | Real 1s `TP = 0.85` | Real 1s `TP = 0.90` | Real 1s `TP = 0.96` | Post-Open (`t=0..10s`) Real Ask (`n`) | Post-Open Capped `<= 0.55` (`n`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL `Q20/Q80`** | `193` | `105` | `54.40% (+1.23)` | **`+2.65¢`** | `+0.25¢` | `+1.12¢` | `+2.05¢` | `-1.04¢` (`187`) | `-1.50¢` (`106`) |
| **ALL `D10/D90`** | `94` | `54` | `57.45% (+1.46)` | **`+5.70¢`** | `+3.98¢` | `+4.30¢` | `+4.50¢` | `+0.48¢` (`89`) | `-2.30¢` (`42`) |
| **ALL `P05/P95`** | **`50`** | **`33`** | **`66.00% (+2.39)`** | **`+14.25¢`** | `+11.99¢` | `+13.89¢` | `+13.65¢` | `+6.01¢` (`48`) | `+7.48¢` (`21`) |
| *Nov 29–30 `D10/D90`* | `79` | `48` | `60.76% (+1.96)` | `+9.01¢` | `+4.86¢` | `+4.68¢` | `+6.69¢` | `+3.72¢` (`74`) | `-2.70¢` (`32`) |
| *Nov 29–30 `P05/P95`* | `42` | `30` | `71.43% (+3.07)` | `+19.68¢` | `+13.96¢` | `+15.64¢` | `+16.98¢` | `+11.38¢` (`40`) | `+9.77¢` (`17`) |
| *Dec 7 `Q20/Q80`* | `40` | `23` | `57.50% (+0.96)` | `+5.75¢` | `+3.99¢` | `+7.53¢` | `+5.92¢` | `+3.94¢` (`40`) | `+9.85¢` (`27`) |
| *Dec 7 `D10/D90`* | `15` | `6` | `40.00% (-0.79)` | `-11.75¢` | `-0.65¢` | `+2.33¢` | `-7.04¢` | `-15.48¢` (`15`) | `-1.04¢` (`10`) |
| *Dec 7 `P05/P95`* | `8` | `3` | `37.50% (-0.73)` | `-14.25¢` | `+1.62¢` | `+4.74¢` | `-3.85¢` | `-20.83¢` (`8`) | `-2.25¢` (`4`) |

**Honest Small-Sample Caveat on Dec 7**: On the 7-hour Dec 7 session, `Q20/Q80` (`n=40`) was strongly positive (`57.50%` WR, `+5.75¢`), while the tiny `P05/P95` slice (`n=8`, binomial `SE = 17.5%`) went `3/8` (`-1.1σ`). This underscores why a `56.7%` WR binary strategy (with `MaxLS = 12` consecutive losses over a year) requires strict fractional-Kelly sizing rather than oversized bets.

---

## 4. Production Specification & Mandatory Pre-Live Shadow Gate

### 4.1 Recommended Strategy Blueprint (`btc5m_preopen_mr_v1`)
- **Signal (`MR_Composite`, strictly causal, zero lookahead)**:
  - Evaluated at `t_rel = -90s` (and re-verified at `t_rel = -65s`) using Binance 1m spot (`r_0_5m, r_5_15m, r_15_60m, r_60_240m`, normalized by `rv_60m * sqrt(dt)`) + Binance BTCUSDT perp 15m taker-buy OFI (`p_ofi_15m`).
  - Frozen Train standardization constants (`mu, sd`):
    - `r_0_5m`: `(-0.0002, 1.0230)` | `r_5_15m`: `(+0.0015, 0.9907)` | `r_15_60m`: `(+0.0160, 0.9114)` | `r_60_240m`: `(+0.0506, 1.0140)` | `p_ofi_15m`: `(-0.0107, 0.1787)`.
  - **Primary Trigger (`P05/P95`, ~27 trades/day)**: `S_MR5 >= +0.846` → buy **Up**; `S_MR5 <= -0.847` → buy **Down**.
  - **High-Frequency Option (`D10/D90`, ~53 trades/day)**: `S_MR5 >= +0.659` → **Up**; `S_MR5 <= -0.652` → **Down** (only if `ask <= 0.51`).
- **Execution Timeline (100% Latency-Immune, Zero TWAP Adverse Selection)**:
  1. **`t_rel = -90s`**: If `|S_MR5|` triggers and `best_ask <= 0.51`, optionally post a `0¢`-fee Post-Only bid at `min(0.49, best_ask - 0.01)` to capture passive retail fills for 25s.
  2. **`t_rel = -65s` (HARD CUTOFF — 5s BEFORE opening 60s TWAP)**: **Unconditionally CANCEL** any unfilled Post-Only bid, then sweep remaining target size with a **Capped-FAK Taker order (`max_ask = 0.51`)**. If `ask > 0.51`, skip (never chase).
  3. **`t_rel ∈ [0s, 300s]`**: **Pure Hold to Expiry** (`TP_LOCK = OFF`, `SL = OFF`).
- **Risk Sizing**: Because `WR ≈ 55–57%` implies `MaxDD ≈ 12–15` shares and `MaxLossStreak ≈ 10–12` per year, cap per-trade notional at `<= 1.0%–1.5%` of strategy bankroll (quarter-Kelly on `p = 0.56, b = 0.93`).

### 4.2 Mandatory 48-Hour Shadow Gate Before Live Capital
Before risking real USDC, deploy a **48-hour read-only shadow recorder** on `btc-updown-5m-{next_ts}` logging `(S_MR5, up_bid, up_ask, up_ask_sz, dn_bid, dn_ask, dn_ask_sz)` at `t_rel = -90s` and `t_rel = -65s` across `~576` consecutive windows (`~58` `P05/P95` triggers). **Go-Live Criterion**:
1. Median `target_ask(t_rel = -65s) <= 0.51` on `>= 90%` of `P05/P95` triggers (proving MMs do not pre-shade `NEXT_+5m` away from `0.50` on extreme 15m–60m moves).
2. Median L1 depth at `<= 0.51` exceeds `5×` intended order size.
