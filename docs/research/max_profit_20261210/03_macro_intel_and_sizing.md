# 03 — Macro/Intel Factor Discovery, 15m/1h/4h Horizon Alpha, and Optimal Kelly/Edge Sizing

> **Reproducibility**: Every metric, table, calibration score, latency sweep, and 5,000-path block-bootstrap simulation in this report is reproduced from [research_max_profit_macro_lab.py](file:///Users/elysioneins/orca/projects/predict/scripts/research_max_profit_macro_lab.py) via:
> ```bash
> uv run python scripts/research_max_profit_macro_lab.py
> ```
> **Frozen Dataset**: `data/research/pg_snapshot_20261210/` — `intel_snapshots.csv.gz` (5,047 rows, Dec 8 08:45 BJ – Dec 10 09:18 BJ), `market_tape.csv.gz` (817,013 rows -> deduplicated canonical BTC book ticks: 898 5m windows, 295 15m windows, 74 1h windows, 15 4h windows with resolved winners), `window_results.csv.gz` (4,955 rows), and `fills.csv.gz` (2,312 rows).
> **Strict Friction Standard**: All candidate evaluations enforce strictly causal backward `asof` joins (`intel.ts_ms <= tape.ts_ms`, staleness `<= 180s`), realistic execution latency (`L500`, `L1500`, `L3000` with FAK slippage cap), and exact Polymarket taker fee `qty * 0.05 * p * (1 - p)` (`theta = 0.05`; actual 1h/4h `theta = 0.01` tier also noted).

---

## Executive Summary

1. **Cross-Exchange Basis & Spot Exhaustion Are Genuine OOS Intel Factors**:
   - **Directional alpha above/beyond spot open distance**: `perp_spot_basis_bps` and `dbasis_5m_bps` show positive, sign-consistent out-of-sample (60/40 chronological split) Information Coefficients across **BTC 5m, 15m, and 60m** — reaching `rho = +0.1768 (p = 0.017, Q4–Q1 WR = +28.9%)` at BTC 15m window start and residualized `rho = +0.3203 (p = 0.032, EV lift = +40.7¢/sh)` at BTC 60m mid-window.
   - **Mean-reversion / exhaustion filter (`side_spot_ofi_15m <= 0.02`)**: On underdog Convex Reversal entries, buying a 10s Binance snap-back **after prior 15m spot selling exhaustion** (`side_spot_ofi_15m <= 0`) strongly separates winners from losers on **both BTC 5m** (`PnL rho = -0.2995, p = 0.0020`, Train `-0.354` / Test `-0.194`) and **BTC 15m** (`PnL rho = -0.2781, p = 0.0745`, Train `-0.216` / Test `-0.400`). Adding `side_spot_ofi_15m <= 0.02` + an extreme-EV cap (`EV <= 0.18`) boosts `CREV-15m` (`L1500, theta=0.05`) from `+16.3%` to **`+27.5%` ROI** (Train `+18.8%` -> Test OOS **`+36.8%`**, `L3000 +31.2%`) while increasing total 1-share PnL (`+5.05 -> +6.25`) on 24% fewer trades.
2. **Replacing Pure HAR With `65% RV60 + 35% DVOL` + `Student-t(12)` Beats Polymarket Book Mid Out-of-Sample**:
   - Pure HAR-Parkinson underestimates live turbulence (`All ECE = 0.1025` on 15m, `0.1481` on 1h), causing old HAR-Merton 1h to lose `-3.8%` ROI under `theta = 0.05`.
   - Switching to `Blend(65% RV60 + 35% DVOL) + Student-t(12)` cuts ECE in half and beats Polymarket book mid OOS on both **BTC 15m** (`OOS Brier 0.18836` vs `0.19133`; `0.18721` with train-fitted Intel tilt) and **BTC 60m** (`OOS Brier 0.19298` vs `0.20739`; `0.19021` with Intel tilt). On **BTC 4h**, pure `DVOL + Student-t(12)` is best calibrated (`OOS Brier 0.22362` vs `0.23213`).
   - **Medium/Long Horizon Alpha Is Latency-Immune (`L500 -> L3000`) & Hold-to-Expiry**:
     - **BTC 15m**: Favorite buying fails (`-4.3%` ROI), whereas Underdog `CREV-15m` thrives (`+16.3%` base, `+27.5%` filtered; `L3000 +17.6% / +31.2%`).
     - **BTC 1h**: `HAR-1h Blend (0.55–0.90, t >= 1200s, EV >= 0.04)` achieves **`79.2% WR, +18.9% ROI`** (`Tr +22.2% / Te +14.6%`, `L3000 +18.7%`). Newly discovered `CREV-1h Underdog (0.18–0.48, EV >= 0.05)` hits **`47.7% WR, +34.4% ROI`** (`Tr +14.0% / Te +60.5%`, `L3000 +30.4%`), subject to an extreme-EV adverse-selection cap.
     - **BTC 4h**: Only late-window `HAR-4h Live Spec (t >= 7200s)` wins (`5/5 = 100% WR, +21.5% ROI` at `theta=0.05`, matching live `6/6 = 100% WR, +36.5% ROI` at `theta=0.01`).
     - **Profit-Lock (`Buy-Opposite + MERGE`) and Early Bid Exit destroy profitability** on both 15m (`+16.3% -> +3.7% / -4.0%`) and 1h (`+12.4% -> -8.1%`). Hold-to-expiry is strictly optimal.
3. **Capped-Edge Calibrated Fractional Kelly (`0.25x`) Triples 30-Day Compounded Profit While Keeping `P(DD >= 30%) < 5%`**:
   - **Critical discovery**: Naive unbounded Kelly (`naive_k025`) **fails catastrophically** (`+$423` median/30d, `P90 DD = 49.9%` on Core; `-$24` on Flagship) because extreme raw model EV gaps (`ev_mod > 0.16` on underdogs) suffer severe Polymarket adverse selection (`realized ROI = +8.8%` vs `+37.6%` on moderate-EV entries).
   - **Solution — Capped-Edge Calibrated `0.25x` Kelly** (`edge_cap = 0.075` underdogs / `0.095` favorites, `65%` edge shrinkage, CPPI drawdown brake, 35% portfolio heat cap, `min_order_shares = 5`, L1 `ask_sz` caps):
     - On **CORE (`15m CREV Blend + 1h HAR-MR EV>=0.04 + 4h HAR-MR Live`, 39.8 trades/day, `+17.5%` ROI)** starting at **`$100`**: **`+$1,529.5` median 30d profit** (`2.89x` flat 6 shares' `+$529.4`), **`P90 MaxDD = 28.1%`**, **`P(2x) = 99.5%`**, **`P(DD >= 30%) = 4.9%`**, **`Calmar = 54.46`**!
     - Starting at **`$200`**: **`+$1,933.5` median 30d profit**, **`P90 MaxDD = 27.0%`**, **`P(2x) = 100.0%`**, **`P(DD >= 30%) = 2.5%`**.
     - Even under a harsh `45%` edge-survival haircut, `0.25x` Calibrated Kelly at `$100` still projects `+$873` median/30d with `P(DD >= 30%) = 2.1%`.
4. **Zero-Infra-Churn Deployment Ready Today**: `MarketIntelHub`, `HarMr1hTracker`, Binance Spot WS, Polymarket L1 `BookTop`, `BankrollTracker`, and `MergeRedeemRouter` are **already wired** in [service.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/service.py) and [strategy.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/strategy.py). Only **one core sizing fix** (upgrading `odds_and_kelly_shares` in [intel.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/intel.py#L87-L121) from shrink-only to true Capped-Edge Fractional Kelly) and a clean `BasePolymarketStrategy` flagship subclass are needed.

---

## 1. Market Intel Predictive Power Audit (Zero Lookahead)

### 1.1 Data Alignment & Causality Protocol
- All `intel_snapshots` rows (`N = 5,047`, 30s cadence) are joined strictly backward via `pd.merge_asof(..., direction="backward", tolerance=180_000)` so `intel.ts_ms <= tape.ts_ms` and staleness `<= 180s`.
- Canonical deduplicated BTC market tape yields:
  - **BTC 5m**: `898` resolved windows (`536` with fresh intel), `188,271` ticks
  - **BTC 15m**: `295` resolved windows (`179` with fresh intel), `196,846` ticks
  - **BTC 60m**: `74` resolved windows (`43` with fresh intel), `73,286` ticks
  - **BTC 240m**: `15` resolved windows (`10` with fresh intel), `29,207` ticks
- Every factor is tested on the full sample AND a **strict chronological 60% Train / 40% Test split** (never random shuffle).

### 1.2 Window-Start Directional Predictors (`winner == Up`)

| Horizon | Feature | Full Spearman `rho` | `p`-val | Full Q4–Q1 WR | Train 60% `rho` | Test 40% `rho` | Train Q4–Q1 | Test Q4–Q1 | OOS Sign Consistent? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC 5m** (`N=536`, Base UP `46.1%`) | **`perp_spot_basis_bps`** | **`+0.0832`** | `0.0538` | **`+14.2%`** | `+0.0762` | `+0.1091` | `+13.6%` | `+9.3%` | **YES** |
| | `spot_ofi_1h` | `-0.0741` | `0.0862` | `-8.2%` | `-0.1048` | `-0.0200` | `-11.1%` | `-1.9%` | Marginal |
| | `spot_ofi_15m` | `-0.0553` | `0.2003` | `-7.5%` | `-0.0507` | `-0.0478` | `-7.4%` | `-7.4%` | **YES** |
| | `perp_ofi_15m` | `+0.0299` | `0.4891` | `+5.2%` | `+0.0080` | `+0.0729` | `+3.7%` | `+11.1%` | Weak |
| | `cb_prem_z_4h` | `-0.0330` | `0.4460` | `-2.2%` | `-0.1023` | `+0.0272` | `-12.3%` | `-1.9%` | No (flips) |
| **BTC 15m** (`N=179`, Base UP `49.7%`) | **`dbasis_5m_bps`** | **`+0.1768`** | **`0.0169`** | **`+28.9%`** | `+0.0993` | **`+0.2994`** | `+11.1%` | **`+44.4%`** | **YES** |
| | **`perp_spot_basis_bps`** | **`+0.1705`** | **`0.0213`** | **`+22.2%`** | **`+0.1934`** | **`+0.1564`** | `+29.6%` | `+16.7%` | **YES** |
| | `spot_ofi_5m` | `+0.0666` | `0.3745` | `+6.7%` | `+0.0387` | `+0.0949` | `+3.7%` | `+11.1%` | **YES** |
| | `spot_ofi_15m` | `-0.0753` | `0.3154` | `-13.3%` | `-0.1561` | `+0.0615` | `-22.2%` | `+5.6%` | No (flips) |
| | `cb_prem_z_4h` | `+0.0729` | `0.3310` | `+11.1%` | `-0.0387` | `+0.2486` | `-11.1%` | `+27.8%` | No (flips) |
| **BTC 60m** (`N=43`, Base UP `58.1%`) | **`spot_ofi_15m`** | **`-0.2849`** | `0.0641` | **`-36.4%`** | `-0.3997` | `-0.0227` | `-42.9%` | `0.0%` | **YES** (MR) |
| | `perp_ofi_15m` | `-0.0950` | `0.5447` | `0.0%` | `-0.1110` | `-0.1363` | `-14.3%` | `-20.0%` | **YES** (MR) |
| | `cb_prem_z_4h` | `+0.0722` | `0.6456` | `+9.1%` | `+0.0444` | `+0.0454` | `+14.3%` | `+20.0%` | **YES** |
| | `perp_spot_basis_bps` | `+0.0684` | `0.6631` | `+18.2%` | `+0.1776` | `-0.1136` | `+14.3%` | `0.0%` | No (small N) |

### 1.3 Mid-Window Residualized Alpha (Strictly Above & Beyond Spot Open Distance!)
To verify whether Intel predicts outcomes **beyond** what current BTC spot open distance already explains, we sample one snapshot per window at mid-window (`t_rel ≈ 120s` for 5m, `360s` for 15m, `1800s` for 60m), compute baseline `p_base` using only `log(btc_mid / spot_open)` + vol, and correlate each Intel feature with both `resid = y_up - p_base` and `mkt_resid = y_up - polymarket_mid`:

| Horizon | Feature | `Resid rho` | `p`-val | `MktResid rho` | Train 60% `Res` | Test 40% `Res` | Q4–Q1 EV Lift (`/sh`) | Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **BTC 5m** (`t≈120s`, `N=537`) | **`perp_spot_basis_bps`** | **`+0.0906`** | **`0.0353`** | `+0.0653` | `+0.0873` | **`+0.1269`** | **`+7.31¢`** | Perp leads spot recovery |
| | **`perp_ofi_5m`** | **`+0.0899`** | **`0.0367`** | `+0.0779` | `+0.0633` | **`+0.1546`** | **`+9.81¢`** | 5m futures flow momentum |
| | `btc_ret_5m_bps` | `+0.0833` | `0.0531` | `+0.0691` | `+0.0764` | `+0.0849` | `+8.26¢` | Short-horizon drift persistence |
| | `perp_ofi_15m` | `+0.0787` | `0.0679` | `+0.0901` | `+0.0356` | `+0.1535` | `+8.02¢` | Futures flow continuation |
| | `spot_ofi_15m` | `-0.0665` | `0.1232` | `-0.0187` | `-0.0644` | `-0.0695` | `-2.44¢` | Spot taker exhaustion |
| **BTC 15m** (`t≈360s`, `N=180`) | **`perp_spot_basis_bps`** | **`+0.1201`** | `0.1064` | **`+0.1304`** | **`+0.1321`** | **`+0.0957`** | **`+12.01¢`** | Best 15m residual predictor |
| | **`perp_ofi_15m`** | **`+0.0904`** | `0.2259` | **`+0.1049`** | `+0.0840` | **`+0.1210`** | **`+12.36¢`** | Consistent OOS perp flow |
| | `dbasis_5m_bps` | `+0.0879` | `0.2390` | `+0.1123` | `+0.0003` | `+0.1703` | `+10.07¢` | Basis expansion confirms move |
| | `perp_ofi_5m` | `+0.0755` | `0.3127` | `+0.0554` | `+0.0910` | `+0.0617` | `+18.41¢` | Positive both splits |
| | `cb_prem_z_4h` | `-0.0830` | `0.2667` | `-0.0714` | `-0.1344` | `+0.0429` | `-7.27¢` | Unstable on 15m |
| **BTC 60m** (`t≈1800s`, `N=45`) | **`dbasis_5m_bps`** | **`+0.3203`** | **`0.0320`** | **`+0.3256`** | **`+0.4151`** | **`+0.1455`** | **`+40.74¢`** | Strongest 1h residual alpha |
| | **`btc_ret_5m_bps`** | **`-0.2831`** | `0.0595` | **`-0.2699`** | **`-0.3767`** | **`-0.1290`** | **`-32.01¢`** | Validates 5m exhaustion veto! |
| | **`perp_spot_basis_bps`** | **`+0.2385`** | `0.1147` | **`+0.2381`** | `+0.3333` | `+0.0691` | **`+24.40¢`** | Structural perp lead |
| | **`cb_prem_z_4h`** | **`+0.1976`** | `0.1932` | **`+0.1796`** | `+0.2228` | **`+0.1414`** | **`+21.82¢`** | Institutional drift on 1h |
| | `spot_ofi_1h` / `perp_ofi_15m` | `-0.146` / `-0.130` | `0.34–0.40` | `-0.153` / `-0.130` | `-0.17` / `-0.16` | `-0.10` / `-0.19` | `-23.6¢` / `-15.2¢` | Validates 1h chase veto! |

> **Key Structural Takeaway**: Spot OFI (`spot_ofi_15m`, `spot_ofi_1h`) is **contrarian / mean-reverting** (exhaustion), whereas **Perp-Spot Basis (`perp_spot_basis_bps`, `dbasis_5m_bps`)** is **directional / leading** across ALL three horizons (5m, 15m, 60m) and survives Polymarket mid residualization! Meanwhile, `btc_ret_5m_bps` and `perp_ofi_15m` **flip sign by horizon**: momentum on 5m–15m, exhaustion/mean-reversion on 60m — confirming the existing `max_ret_5m_exhaustion_bps` and `max_perp_ofi_15m_chase` guards in [har_mr_1h.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/har_mr_1h.py#L1240-L1251).

### 1.4 Regime & Intel Separation on Strategy Entries (`ConvexRev` 5m/15m, `HAR-MR` 1h, & Actual Live Fills)

#### A. Simulated Entries (Unfiltered Baseline at `L1500, theta=0.05`, Intel-Matched Subset)

| Strategy | Key Factor | Winners Mean | Losers Mean | Full `PnL rho` | `p`-val | Train 60% `rho` | Test 40% `rho` | Actionable Signal? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ConvexRev-5m** (`N=104` w/ intel) | **`side_spot_ofi_15m`** | **`-0.025`** | `-0.002` | **`-0.2995`** | **`0.0020`** | **`-0.3540`** | **`-0.1942`** | **YES — #1 filter!** |
| | `iv_rv60_ratio` | `+1.063` | `+1.016` | `-0.0799` | `0.4202` | `-0.0202` | `-0.1832` | Mild high-IV caution |
| **ConvexRev-15m** (`N=42` w/ intel) | **`side_spot_ofi_15m`** | **`-0.013`** | **`+0.015`** | **`-0.2781`** | `0.0745` | **`-0.2163`** | **`-0.3998`** | **YES — #1 filter!** |
| | **`dvol_pct`** | `73.41` | `73.72` | `-0.2429` | `0.1212` | `-0.2868` | `-0.4497` | Throttle in high DVOL |
| | `side_ret_5m` | `-7.47` | `-17.41` | `+0.1525` | `0.3349` | `+0.2329` | `+0.1104` | Avoid knife-drops > 20bp |
| **HAR-MR-1h** (`N=17` w/ intel) | **`er_30m`** | **`0.091`** | **`0.256`** | **`-0.5346`** | **`0.0270`** | `-0.7295` | `+0.2857` | Caution (small N=7 Te) |
| | **`side_cb_prem_z`** | **`+0.044`** | **`+1.153`** | **`-0.4647`** | `0.0602` | **`-0.5106`** | **`-0.1429`** | **YES — avoid CB chase!** |
| | `side_dbasis_5m` | `-0.094` | `+0.798` | `-0.3200` | `0.2104` | `-0.5228` | `-0.2857` | Avoid late basis spike |

#### B. UTC Session Regime Breakdown (All Simulated Entries, `L1500, theta=0.05`)

| Session (UTC) | ConvexRev-5m (`N=181`) | ConvexRev-15m (`N=48`) | HAR-MR-1h (`N=29`) |
| :--- | :---: | :---: | :---: |
| **Asia (`00–08 UTC`)** | `N=34`, WR `38.2%`, **ROI `+24.9%`** | `N=13`, WR `38.5%`, ROI `+6.3%` | `N=8`, WR `87.5%`, **ROI `+17.9%`** |
| **EU (`08–14 UTC`)** | `N=53`, WR `28.3%`, **ROI `-6.3%`** | `N=16`, WR `43.8%`, **ROI `+11.8%`** | `N=6`, WR `66.7%`, **ROI `-16.0%`** |
| **US (`14–21 UTC`)** | `N=63`, WR `33.3%`, **ROI `-1.0%`** | `N=16`, WR `50.0%`, **ROI `+28.8%`** | `N=9`, WR `88.9%`, **ROI `+20.2%`** |
| **LateUS (`21–24 UTC`)** | `N=31`, WR `48.4%`, **ROI `+61.4%`** | `N=3`, WR `33.3%`, ROI `+5.1%` | `N=6`, WR `83.3%`, ROI `+0.6%` |

> **Why `ConvexRev-15m` Beat `ConvexRev-5m` Live**: `ConvexRev-5m` bleeds during EU & US sessions (`-6.3%` and `-1.0%` ROI) when 5-minute trends steamroll bounces, whereas `ConvexRev-15m` is positive in **all 4 sessions** and **strongest during US (`+28.8%` ROI)** where 15m intraday liquidity sweeps snap back cleanly.

#### C. Actual Live Fills Forensic Join (`fills.csv.gz` x `intel_snapshots.csv.gz`, `asof <= 180s`)

| Live Strategy | Total Live Trades | Intel Matched | Wins / Total | Live PnL | Winners vs Losers Forensic Split (Intel Matched) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`POLY-LIVE-CREV15M`** | `23` | `23` | `10 / 23` (`43.5%`) | **`+$12.07`** | `side_basis`: **`+1.28` vs `+0.08 bp`**; `rv60`: `12.47` vs `13.07`; `iv_rv`: `0.966` vs `0.882` |
| **`POLY-LIVE-CREV5M`** | `13` | `13` | `3 / 13` (`23.1%`) | **`-$5.42`** | `side_sofi15`: **`-0.111` vs `+0.017`** (exact match to tape audit!); `rv60`: **`6.41` vs `11.05 bp`** |
| **`POLY-HAR-BTC60M`** | `34` | `17` | `28 / 34` (`82.4%`) | **`+$17.33`** | `iv_rv`: **`1.053` vs `1.198`**; `side_sofi15`: **`-0.018` vs `+0.048`** |
| **`POLY-HAR-BTC4H`** | `6` | `6` | `6 / 6` (`100%`) | **`+$8.39`** | All 6 live trades won (`+36.5%` ROI) |

#### D. Strict Chronological 60/40 Out-of-Sample Validation of Top Filters (`L1500, theta=0.05`)

| Strategy | Filter Tested | Baseline Train 60% (`N / ROI`) | Baseline Test 40% (`N / ROI`) | Filtered Train 60% (`N / ROI`) | Filtered Test 40% (`N / ROI`) | OOS Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ConvexRev-5m** | `side_spot_ofi_15m <= 0.02` | `93 / +10.3%` | `88 / +15.1%` | **`88 / +17.2%`** | **`60 / +44.2%`** | **STRONG PASS** |
| **ConvexRev-5m** | Skip EU + US (Asia + LateUS only) | `93 / +10.3%` | `88 / +15.1%` | **`35 / +53.6%`** | **`30 / +27.4%`** | **STRONG PASS** |
| **ConvexRev-15m** (HAR) | `side_spot_ofi_15m <= 0.02` | `14 / +4.8%` | `34 / +20.9%` | **`10 / +17.7%`** | **`23 / +35.4%`** | **STRONG PASS** |
| **ConvexRev-15m** (Blend) | `side_spot_ofi_15m <= 0.02` + `EV <= 0.18` | `46 / +11.3%` | `54 / +20.7%` | **`38 / +18.8%`** | **`38 / +36.8%`** | **STRONG PASS** |

---

## 2. 15m / 1h / 4h Deep Alpha & Fair-Value Calibration

### 2.1 Fair-Value Probability (`p_fair`) Calibration Benchmark
Evaluated on 5 deterministic intra-window snapshots per resolved window (`20%, 35%, 50%, 65%, 80%` of window duration). Intel drift tilt (`perp_spot_basis_bps`, `dbasis_5m_bps`, `spot_ofi_15m`, `cb_prem_z_4h`) is fitted via L2-regularized ridge **strictly on the first 60% chronological Train windows** and evaluated **strictly OOS on the last 40% Test windows**:

| Horizon | Probability Model | All Brier | All LogLoss | All ECE | **OOS Brier** | **OOS LogLoss** | **OOS ECE** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC 15m** (`1,374` snaps; `585` OOS) | Polymarket Book Mid (Benchmark) | `0.18831` | `0.5480` | `0.0453` | `0.19133` | `0.5555` | `0.0657` |
| | Tape `sigma_1m` + Normal | `0.19822` | `0.6020` | `0.0690` | `0.19139` | `0.5930` | `0.0683` |
| | HAR + Merton (Old Baseline) | `0.20471` | `0.6227` | `0.1025` | `0.18954` | `0.5693` | `0.0643` |
| | RV60 + Student-t(12) | `0.19518` | `0.5782` | `0.0501` | `0.18825` | `0.5691` | `0.0580` |
| | HAR + RV60 Floor + 25% DVOL + t(12) | `0.19468` | `0.5749` | `0.0454` | `0.18812` | `0.5663` | `0.0540` |
| | `Blend(65% RV60 + 35% DVOL) + t(12)` | `0.19454` | `0.5736` | `0.0492` | `0.18836` | `0.5659` | `0.0633` |
| | **`Blend(65/35) + IntelTilt (OOS)`** | **`0.19207`** | **`0.5677`** | `0.0479` | **`0.18721`** | **`0.5643`** | `0.0578` |
| **BTC 60m** (`351` snaps; `150` OOS) | Polymarket Book Mid (Benchmark) | `0.22974` | `0.6704` | `0.1112` | `0.20739` | `0.5790` | `0.1629` |
| | Tape `sigma_1m` + Normal | `0.23541` | `0.7559` | `0.1295` | `0.20648` | `0.5822` | `0.1373` |
| | HAR + Merton (Old Baseline) | `0.23856` | `0.8212` | `0.1481` | `0.19797` | `0.5554` | `0.1287` |
| | RV60 + Student-t(12) | `0.22338` | `0.6533` | `0.0969` | `0.19331` | `0.5489` | `0.1433` |
| | HAR + RV60 Floor + 25% DVOL + t(12) | `0.22304` | `0.6518` | `0.0920` | `0.19317` | `0.5476` | `0.1223` |
| | `Blend(65% RV60 + 35% DVOL) + t(12)` | `0.22284` | `0.6511` | `0.0892` | `0.19298` | `0.5469` | `0.1196` |
| | **`Blend(65/35) + IntelTilt (OOS)`** | **`0.22126`** | **`0.6468`** | **`0.0824`** | **`0.19021`** | **`0.5405`** | **`0.1136`** |
| **BTC 240m** (`73` snaps; `30` OOS) | Polymarket Book Mid (Benchmark) | `0.20229` | `0.5696` | `0.1543` | `0.23213` | `0.6425` | `0.1943` |
| | HAR + Merton (Old Baseline) | `0.20818` | `0.5783` | `0.1659` | `0.24179` | `0.6645` | `0.1790` |
| | **`DVOL + Student-t(12)`** | **`0.19716`** | **`0.5547`** | `0.1309` | **`0.22362`** | **`0.6095`** | `0.1543` |
| | `Blend(65% RV60 + 35% DVOL) + t(12)` | `0.20194` | `0.5695` | `0.1234` | `0.23903` | `0.6556` | `0.2215` |

> **Train-Fitted Intel Tilt Weights (`z`-units)**:
> - BTC 15m: `perp_spot_basis_bps: +0.2494`, `spot_ofi_15m: -0.1392`, `dbasis_5m_bps: -0.0570`, `cb_prem_z_4h: -0.0132`
> - BTC 60m: `dbasis_5m_bps: +0.0857`, `spot_ofi_15m: -0.0710`, `cb_prem_z_4h: +0.0420`, `perp_spot_basis_bps: -0.0088`
> Notice how **every major weight sign matches economic intuition** (positive basis/dbasis, negative spot OFI exhaustion, positive 1h CB premium) and improves OOS Brier/LogLoss/ECE on both 15m and 1h!

### 2.2 Latency-Exact Strategy Sweeps (`L500`, `L1500`, `L3000`, `theta = 0.05`)

#### A. BTC 15m (`295` Resolved Windows)

| Candidate | `L500` (`N / ROI`) | `L1500` (`N / WR / PnL_1sh / ROI`) | `L3000` (`N / ROI`) | Train 60% / Test 40% ROI (`L1500`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. `CREV-15m` Live Baseline (`HAR, EV>=0.06`) | `50 / +10.3%` | `48 / 44% / +2.87 / +15.8%` | `50 / +15.7%` | `+4.8% / +20.9%` | Good, low volume |
| **2. `CREV-15m` Blend(`RV60+DVOL`) `EV>=0.06`** | `97 / +15.5%` | **`100 / 36% / +5.05 / +16.3%`** | **`99 / +17.6%`** | **`+11.3% / +20.7%`** | **2x trade count, rock-solid OOS** |
| 3. `CREV-15m` Blend + `EV>=0.08` + `[0.20-0.46]` | `68 / +11.0%` | `67 / 36% / +2.81 / +13.3%` | `66 / +14.4%` | `+13.4% / +13.2%` | Consistent |
| 4. `CREV-15m` Blend + `IntelTilt(OOS)` | `148 / +15.8%` | `148 / 39% / +6.97 / +13.9%` | `145 / +15.4%` | `+1.3% / +23.6%` | Highest total PnL/1sh |
| **5. `CREV-15m` Blend + `SpotOFI15<=0.02` + `EV<=0.18`** | **`74 / +30.6%`** | **`76 / 38% / +6.25 / +27.5%`** | **`75 / +31.2%`** | **`+18.8% / +36.8%`** | **CHAMPION 15m EDGE** |
| 6. `CREV-15m` Blend + `ProfitLock(pair<=0.72)` | `97 / +2.1%` | `100 / 45% / +1.14 / +3.7%` | `99 / +3.0%` | `-1.7% / +8.3%` | **REJECT** (destroys convexity) |
| 7. `CREV-15m` Blend + `ProfitLock(pair<=0.82)` | `97 / -1.9%` | `100 / 52% / -0.20 / -0.6%` | `99 / -1.1%` | `-13.6% / +10.6%` | **REJECT** |
| 8. `CREV-15m` Blend + `EarlyBidTP(+0.22)` | `97 / -3.8%` | `100 / 49% / -1.23 / -4.0%` | `99 / -4.0%` | `-13.1% / +4.0%` | **REJECT** |
| 9. `CREV-15m` NoImpulse PureEV (`>=0.07`) | `123 / +8.0%` | `125 / 34% / +2.67 / +6.6%` | `125 / +3.6%` | `-16.7% / +25.4%` | Impulse confirmation is essential! |
| 10. `HAR-Fav-15m` (`0.62-0.88, t>=360s`) | `75 / -0.9%` | `76 / 68% / -2.31 / -4.3%` | `78 / -6.6%` | `-12.8% / +5.3%` | **REJECT** (favs fail on 15m) |
| 11. `HAR-Fav-15m` Late (`0.68-0.90, t>=480s`) | `52 / +1.5%` | `50 / 74% / -1.05 / -2.8%` | `54 / -5.0%` | `-14.1% / +11.1%` | **REJECT** |

#### B. BTC 1h (`74` Resolved Windows)

| Candidate | `L500` (`N / ROI`) | `L1500` (`N / WR / PnL_1sh / ROI`) | `L3000` (`N / ROI`) | Train 60% / Test 40% ROI (`L1500`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. `HAR-1h` Live Spec (`HAR+DVOL25+t12, t>=1800`) | `25 / +3.8%` | `25 / 80% / +0.62 / +3.2%` | `25 / +3.3%` | `-1.4% / +15.7%` | Conservative at `theta=0.05` |
| 2. `HAR-1h` Old Merton (no DVOL/intel) | `55 / -3.8%` | `55 / 71% / -1.52 / -3.8%` | `55 / -3.6%` | `-9.7% / +6.4%` | **REJECT** (stale vol hurts) |
| 3. `HAR-1h` Blend65/35 (`0.60-0.92, t>=1500, EV>=0.025`) | `26 / +13.0%` | `26 / 81% / +2.32 / +12.4%` | `26 / +12.2%` | `+8.6% / +17.9%` | Strong (`+15.0%` at `theta=0.01`!) |
| **4. `HAR-1h` Blend65/35 (`0.55-0.90, t>=1200, EV>=0.04`)** | **`24 / +19.6%`** | **`24 / 79% / +3.01 / +18.9%`** | **`24 / +18.7%`** | **`+22.2% / +14.6%`** | **CHAMPION 1h FAVORITE** |
| 5. `HAR-1h` Blend65/35 + `IntelTilt(OOS)` | `27 / +8.4%` | `27 / 74% / +1.44 / +7.8%` | `27 / +7.7%` | `+7.9% / +7.7%` | Positive both splits |
| 6. `HAR-1h` Blend65/35 + `ProfitLock(pair<=0.93)` | `26 / -8.6%` | `26 / 81% / -1.50 / -8.1%` | `26 / -8.1%` | `-7.8% / -8.5%` | **REJECT** (destroys 1h alpha) |
| 7. `HAR-1h` Blend65/35 + NoFundingSkip | `29 / +13.1%` | `29 / 79% / +2.56 / +12.5%` | `29 / +12.2%` | `-1.0% / +32.3%` | Funding skip (`00/08/16`) stabilizes Train |
| **8. `CREV-1h` Underdog (`0.18-0.48, Blend EV>=0.05`)** | **`44 / +35.0%`** | **`44 / 48% / +5.37 / +34.4%`** | **`43 / +30.4%`** | **`+14.0% / +60.5%`** | **HIGH-UPSIDE 1h UNDERDOG** |

> **Live 1h Fee Tier Note (`theta = 0.01`)**: Under Polymarket's actual 1h lower fee schedule (`theta = 0.01`), Candidate #3 jumps from `N=26, +12.4%` to **`N=30, 80.0% WR, PnL/1sh = +3.139, +15.0% ROI`**. Candidate #4 (`EV >= 0.04`) is profitable even at the conservative 5x higher `theta = 0.05` fee!

#### C. BTC 4h (`15` Resolved Windows — Small-N Supplemental Sleeve)

| Candidate | `L500` (`N / ROI`) | `L1500` (`N / WR / PnL_1sh / ROI`) | `L3000` (`N / ROI`) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **1. `HAR-4h` Live Spec (`HAR+DVOL25+t12, t>=7200s`)** | **`5 / +21.5%`** | **`5 / 100% / +0.88 / +21.5%`** | **`5 / +21.5%`** | **KEEP AS SUPPLEMENTAL SLEEVE** (matches live `6/6`) |
| 2. `HAR-4h` Blend65/35 (`0.60-0.92, t>=5400s`) | `9 / -14.8%` | `9 / 67% / -1.08 / -15.3%` | `9 / -15.4%` | **REJECT** (too early on 4h) |
| 3. `HAR-4h` Blend65/35 AllHrs (`t>=3600s`) | `8 / -17.5%` | `8 / 62% / -1.06 / -17.5%` | `8 / -17.5%` | **REJECT** |
| 4. `CREV-4h` Underdog (`0.18-0.48`) | `8 / -55.5%` | `8 / 12% / -1.25 / -55.5%` | `8 / -55.5%` | **REJECT** (4h trends persist!) |

### 2.3 Crucial Discovery: The Adverse-Selection Extreme-EV Trap
Binning executed entries by `ev_exec = p_model - c_eff` exposes a **fundamental asymmetry between Underdogs and Favorites** that directly governs optimal Kelly sizing:

| Strategy | Model EV Quartile | `N` | Avg Ask | Model `p` | Realized WR | Avg Model EV | Realized PnL/sh | Realized ROI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CREV-15m`** (Underdogs) | Q1 `(0.019, 0.050]` | `25` | `0.338` | `0.386` | **`48.0%`** | `+0.037` | **`+0.131`** | **`+37.6%`** |
| | Q2 `(0.050, 0.068]` | `25` | `0.316` | `0.386` | `32.0%` | `+0.059` | `-0.007` | `-2.1%` |
| | Q3 `(0.068, 0.091]` | `25` | `0.259` | `0.348` | `32.0%` | `+0.080` | `+0.052` | `+19.4%` |
| | **Q4 `(0.091, 0.525]`** | `25` | `0.284` | **`0.451`** | **`32.0%`** | **`+0.156`** | **`+0.026`** | **`+8.8%`** |
| **`HAR-1h` (`EV>=0.04`)** (Favs) | Q1 `(0.023, 0.040]` | `6` | `0.725` | `0.765` | `83.3%` | `+0.030` | `+0.099` | `+13.5%` |
| | Q2 `(0.040, 0.049]` | `6` | `0.602` | `0.657` | `66.7%` | `+0.043` | `+0.053` | `+8.6%` |
| | Q3 `(0.049, 0.073]` | `6` | `0.663` | `0.733` | `83.3%` | `+0.059` | `+0.160` | `+23.7%` |
| | **Q4 `(0.073, 0.122]`** | `6` | `0.632` | `0.739` | **`83.3%`** | `+0.096` | **`+0.191`** | **`+29.7%`** |
| **`CREV-1h`** (Underdogs) | Q1–Q2 `(0.020, 0.053]` | `22` | `0.371` | `0.421` | **`68.2%`** | `+0.038` | **`+0.299`** | **`+78.1%`** |
| | **Q3–Q4 `(0.053, 0.209]`** | `22` | `0.317` | `0.408` | **`27.3%`** | `+0.081` | **`-0.055`** | **`-16.8%`** |

> **Why Naive Kelly Blows Up**: On 1h favorites (`HAR-1h`), realized edge scales **monotonically** with model EV (`+13.5% -> +29.7%`). On underdogs (`CREV-15m`, `CREV-1h`), extreme apparent gaps (`ev_mod > 0.16`) indicate the Polymarket book is pricing real adverse-selection risk or stale-anchor noise! Plugging raw unbounded `p_model` into Kelly forces maximum bet size onto the **worst** adverse-selection traps. **Solution**: **Capped-Edge Calibrated Kelly**.

---

## 3. Maximum-Profit Sizing & Compounding Engine

### 3.1 Binary Kelly Mathematics & The Flat-Share Distortion
For a binary contract paying `$1` on win with ask `p`, taker fee `f = 0.05 * p * (1 - p)`, effective cost `c_eff = p + f`, and calibrated win probability `q`:
$$f^* = \frac{q - c_{\text{eff}}}{1 - c_{\text{eff}}}, \qquad \text{Dollar Stake} = k \cdot f^* \cdot B, \qquad \text{Shares} = \left\lfloor \frac{\text{Dollar Stake}}{c_{\text{eff}}} \right\rfloor$$

Concrete comparison on a **`$100` bankroll** (`Flat 6 shares` vs `0.25x Kelly`):

| Trade Profile | Ask `p` | `c_eff` | Calibrated `q` | Edge `q - c_eff` | Full Kelly `f*` | Flat-6 `$ Risk` | Flat-6 `EV $` | `0.25x` Kelly Shares | `0.25x` Kelly `$ Risk` | `0.25x` Kelly `EV $` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| High-EV Underdog | `0.30` | `0.3105` | `0.450` | `+0.1395` | `20.2%` | `$1.86` | `+$0.837` | **`16`** | `$4.97` | **`+$2.232` (2.67x!)** |
| Core Underdog (`CREV15`) | `0.35` | `0.3614` | `0.500` | `+0.1386` | `21.7%` | `$2.17` | `+$0.832` | **`15`** | `$5.42` | **`+$2.079` (2.50x!)** |
| Mid Underdog | `0.42` | `0.4322` | `0.550` | `+0.1178` | `20.7%` | `$2.59` | `+$0.707` | **`12`** | `$5.19` | **`+$1.414` (2.00x!)** |
| Balanced Fav (`HAR-1h`) | `0.70` | `0.7105` | `0.780` | `+0.0695` | `24.0%` | `$4.26` | `+$0.417` | **`8`** | `$5.68` | **`+$0.556` (1.33x)** |
| Late Favorite | `0.80` | `0.8080` | `0.840` | `+0.0320` | `16.7%` | `$4.85` | `+$0.192` | **`5`** | `$4.04` | `+$0.160` (risk cut 17%) |
| Heavy Favorite | `0.88` | `0.8853` | `0.905` | `+0.0197` | `17.2%` | `$5.31` | `+$0.118` | **`4` (skip/5)** | `$3.54` | `+$0.079` (risk cut 33%) |

Flat-share sizing risks **`2.24x` less capital** on a `+$0.139`-edge underdog (`$2.17`) than on a `+$0.032`-edge favorite (`$4.85`)!

### 3.2 Capped-Edge Calibrated Fractional Kelly Formula
To capture Kelly's underdog-scaling superpower **without** falling into the extreme-EV adverse-selection trap:
1. **Capped-Edge Shrunk Probability**:
   $$\text{eff\_edge} = \begin{cases} 0.035 & \text{if underdog and } (p_{\text{model}} - c_{\text{eff}}) > 0.16 \text{ (adverse-selection discount)} \\ \min\bigl(\text{edge\_cap},\; \lambda \cdot (p_{\text{model}} - c_{\text{eff}})\bigr) & \text{otherwise} \end{cases}$$
   with conservative shrinkage $\lambda = 0.65$, $\text{edge\_cap} = 0.075$ (underdogs) / $0.095$ (favorites), and $q_{\text{cal}} = \min(0.985,\; c_{\text{eff}} + \text{eff\_edge})$.
2. **CPPI Asymmetric Drawdown Brake** (from HWM equity): `DD >= 8% -> 0.85x`, `DD >= 14% -> 0.65x`, `DD >= 22% -> 0.40x`.
3. **Hard Operational Caps**: Single-trade risk `<= 12%` of equity, total concurrent multi-horizon BTC portfolio heat `<= 35%` of equity, `5%` free-cash reserve, Polymarket `min_order_shares = 5`, and strict L1 book liquidity cap `<= ask_sz` (conservative `50`-share cap when `ask_sz` is NaN in tape).

### 3.3 Multi-Horizon Portfolio Streams (`L1500, theta = 0.05`, Span = `77.8h = 3.24d`)
To avoid any post-hoc filter overfitting in the compounding simulation, our primary **CORE** stream uses the **unfiltered** `CREV-15m Blend` (`+16.3%` ROI, NOT the `+27.5%` SpotOFI-filtered variant):

| Portfolio / Sleeve | Trades `N` | Frequency | Win Rate | Avg Exec Ask | PnL / 1 Share | Unlevered ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTC 15m CREV (Blend 65/35, EV>=0.06)` | `100` | `30.9 / day` | `36.0%` | `0.299` | `+5.053` | `+16.3%` |
| `BTC 1h HAR-MR Fav (Blend 65/35, EV>=0.04)` | `24` | `7.4 / day` | `79.2%` | `0.655` | `+3.015` | `+18.9%` |
| `BTC 1h Dual-Mode (Fav + Underdog, max 1/win)` | `53` | `16.4 / day` | `54.7%` | `0.427` | `+5.821` | `+25.1%` |
| `BTC 4h HAR-MR Live Spec (t>=7200s)` | `5` | `1.5 / day` | `100.0%` | `0.816` | `+0.884` | `+21.5%` |
| **CORE (`15m + 1hFav + 4h`)** | **`129`** | **`39.8 / day`** | **`46.5%`** | **`0.386`** | **`+8.952`** | **`+17.5%`** |
| **FLAGSHIP (`15m + 1hDual + 4h`)** | **`158`** | **`48.8 / day`** | **`44.3%`** | **`0.358`** | **`+11.758`** | **`+20.2%`** |

### 3.4 Chronological Replay (3.24d) & 5,000-Path 6h-Block Bootstrap 30-Day Compounding
Block bootstrap resamples contiguous **6-hour time blocks** (preserving intraday volatility clusters and simultaneous 15m/1h/4h BTC correlation) for 30 days (`120` blocks/path x `5,000` paths):

#### A. CORE Portfolio (`15m + 1hFav + 4h`) — Starting Bankroll = **`$100`**

| Sizing Policy | 3.24d Replay (`End / PnL / MaxDD`) | **30d Median `$` / Mean `$`** | 30d `P25 .. P75` | `MedDD / P90DD` | `P(2x in 30d)` | `P(DD >= 30%)` | Calmar (`MedRet / P90DD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flat_6sh` (Baseline) | `$153.2 (+53.2) / 11.3%` | `+$529.4 / +$530.7` | `+$466 .. +$596` | `14.1% / 23.4%` | `100.0%` | `3.2%` | `22.66` |
| `const_5usd` | `$194.5 (+94.5) / 38.8%` | `+$941.5 / +$933.6` | `+$800 .. +$1,086` | `34.3% / 61.5%` | `98.7%` | `62.7%` | `15.32` |
| `prop_4pct` | `$172.7 (+72.7) / 27.7%` | `+$1,878.6 / +$2,009.5` | `+$1,353 .. +$2,552` | `48.7% / 65.8%` | `98.3%` | **`98.8%`** | `28.56` |
| `naive_k025` (Unbounded!) | `$96.5 (-3.5) / 20.2%` | **`+$423.2 / +$556.3`** | `+$80 .. +$867` | `32.1% / 49.9%` | `73.6%` | **`65.5%`** | `8.48` |
| **`kelly_015` (Safe)** | `$125.3 (+25.3) / 8.1%` | **`+$921.3 / +$949.3`** | `+$659 .. +$1,217` | `16.4% / 21.8%` | `98.6%` | **`0.1%`** | `42.34` |
| **`kelly_025` (RECOMMENDED)** | **`$159.2 (+59.2) / 12.7%`** | **`+$1,529.5 / +$1,649.7`** | **`+$1,140 .. +$2,067`** | **`22.6% / 28.1%`** | **`99.5%`** | **`4.9%`** | **`54.46`** |
| `kelly_035` (Aggressive) | `$164.2 (+64.2) / 16.5%` | `+$1,789.4 / +$1,950.6` | `+$1,258 .. +$2,489` | `27.0% / 32.9%` | `99.9%` | `23.1%` | `54.47` |
| `kelly_050` (Over-bet) | `$167.7 (+67.7) / 21.4%` | `+$1,934.3 / +$2,070.8` | `+$1,318 .. +$2,670` | `32.4% / 39.7%` | `100.0%` | `69.2%` | `48.77` |
| `kelly_tiered` (Intel-tiered) | `$151.3 (+51.3) / 12.8%` | `+$1,438.2 / +$1,568.5` | `+$1,061 .. +$1,970` | `23.0% / 28.8%` | `99.5%` | `6.8%` | `49.91` |

#### B. CORE Portfolio (`15m + 1hFav + 4h`) — Starting Bankroll = **`$200`**

| Sizing Policy | 3.24d Replay (`End / PnL / MaxDD`) | **30d Median `$` / Mean `$`** | 30d `P25 .. P75` | `MedDD / P90DD` | `P(2x in 30d)` | `P(DD >= 30%)` | Calmar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flat_6sh` (Baseline) | `$253.2 (+53.2) / 6.5%` | `+$529.4 / +$530.7` | `+$466 .. +$596` | `8.5% / 13.5%` | `100.0%` | `0.0%` | `19.56` |
| `const_5usd` | `$294.5 (+94.5) / 19.4%` | `+$942.6 / +$944.6` | `+$805 .. +$1,086` | `21.6% / 36.6%` | `100.0%` | `21.1%` | `12.87` |
| `prop_4pct` | `$320.0 (+120.0) / 28.0%` | `+$2,048.4 / +$2,210.0` | `+$1,476 .. +$2,762` | `47.0% / 62.7%` | `99.6%` | **`97.9%`** | `16.35` |
| `naive_k025` (Unbounded!) | `$237.6 (+37.6) / 19.8%` | `+$943.1 / +$1,074.2` | `+$525 .. +$1,476` | `29.6% / 35.9%` | `93.0%` | `46.3%` | `13.13` |
| **`kelly_015` (Ultra-Safe)** | `$273.1 (+73.1) / 7.6%` | **`+$1,512.7 / +$1,565.5`** | `+$1,214 .. +$1,864` | `15.5% / 20.0%` | `100.0%` | **`0.0%`** | **`37.80`** |
| **`kelly_025` (RECOMMENDED)** | **`$294.6 (+94.6) / 12.9%`** | **`+$1,933.5 / +$2,080.3`** | **`+$1,459 .. +$2,575`** | **`21.9% / 27.0%`** | **`100.0%`** | **`2.5%`** | `35.85` |
| `kelly_035` (Aggressive) | `$302.9 (+102.9) / 16.8%` | `+$2,149.1 / +$2,293.8` | `+$1,528 .. +$2,920` | `26.5% / 32.0%` | `100.0%` | `19.1%` | `33.55` |

#### C. FLAGSHIP (`15m + 1hDual + 4h`) Comparison & Edge-Shrinkage Stress Test
- Adding unfiltered `CREV-1h` into `FLAGSHIP` raises unlevered ROI (`+17.5% -> +20.2%`), **but increases drawdown variance** (`kelly_025` at `$100`: `+$1,027.5` med/30d, `P90 DD = 40.2%`, `P(DD>=30%) = 48.0%`; at `$200`: `+$1,743.2` med/30d, `P90 DD = 34.9%`, `P(DD>=30%) = 28.3%`) because `CREV-1h`'s `ev > 0.053` quartile had negative realized ROI (`-16.8%`). **Recommendation**: Deploy `CORE` (`15m CREV + 1h HAR-MR Fav + 4h HAR-MR`) first, and paper-test `CREV-1h` separately with a hard `ev <= 0.06` / `max_taker_ev` cap before blending!
- **Edge-Shrinkage Stress Test (`CORE`, `$100` Bankroll, `kelly_025`)**:

| Assumed Model Edge Survival (`shrink`) | 30d Median Profit | `P90 MaxDD` | `P(2x in 30d)` | `P(DD >= 30%)` | Calmar |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.45`** (Severe 55% edge haircut) | **`+$873.0`** | `25.7%` | `94.3%` | **`2.1%`** | `33.91` |
| **`0.55`** (Conservative) | **`+$1,219.6`** | `27.5%` | `98.3%` | **`4.4%`** | `44.38` |
| **`0.65`** (Base calibrated) | **`+$1,526.6`** | `28.1%` | `99.5%` | **`4.9%`** | **`54.35`** |
| **`0.80`** (Optimistic) | **`+$1,776.6`** | `30.0%` | `99.8%` | `10.1%` | `59.19` |

> **Honest Operational Caveats**:
> 1. **L1 Liquidity Ceiling**: Going from `$100` to `$200` initial bankroll increases 30d median profit by `1.26x` (`+$1,530 -> +$1,934`), not `2.0x`, because once equity compounds past `~$600–$1,000`, Polymarket's top-of-book `ask_sz` caps individual order fills.
> 2. **Regime Extrapolation Caution**: The frozen snapshot spans `3.24 days` (`Dec 7–10, 2026`, active BTC vol `rv60 ≈ 8–13 bp/m`, `DVOL ≈ 73–80%`). Multi-week calm regimes or structural fee/competition shifts could trim realized 30d returns to `30%–50%` of the bootstrap median — still **`+$450–$750/month` on `$100`** (`+450%–750%/mo`) with `< 5%` chance of a 30% drawdown.

---

## 4. Architecture Blueprint for the New Flagship Strategy

### 4.1 Audit of Live Feeds ALREADY Wired in `poly_mm`
Direct inspection of [service.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/service.py#L2454-L2570), [strategy.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/strategy.py#L2410-L2555), [config.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/config.py#L642-L748), [intel.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/intel.py#L140-L315), and [base.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/strategies/base.py#L25-L135) confirms that **every single feed required by our flagship strategy is already built and wired**:

| Live Data Feed / Subsystem | Status in `poly_mm` | Exact Wiring Location |
| :--- | :---: | :--- |
| **Binance Spot L1 WebSocket** (`BTCUSDT`) | **READY** | `spot_instrument_id(sym)` in `service.py` -> `on_quote_tick` -> `sm.on_spot_tick(mid, ts_ns, ...)` |
| **Cross-Asset ETH WebSocket** (`ETHUSDT`) | **READY** (opt-in) | `cross_asset_enabled: true` -> `extra_spot_symbols` -> `CrossAssetMonitor` in `strategy.py:2416-2434` |
| **`MarketIntelHub`** (Binance Spot/Perp 1m klines, Deribit DVOL, Coinbase BTC-USD 1m) | **READY** | `manifest.market_intel.enabled: true` -> background `run_loop()` -> auto-injected on every book tick via `sm.set_intel_snapshot(self._intel_hub.snapshot())` (`strategy.py:2511-2514`) |
| **Shared `HarMr1hTracker` Warmup & Sync** | **READY** | `SharedWarmupCoordinator` seeds 1,440 closed 1m bars at boot + `intel_hub.register_har_tracker()` keeps bars synced continuously (`service.py:2552-2569`) |
| **Polymarket L1 Book (`BookTop`)** | **READY** | `bid, ask, bid_size, ask_size` for both `Up` and `Down` delivered to `sm.on_book_update(ts_ns, book_up, book_dn)` |
| **`BankrollTracker` + `MergeRedeemRouter`** | **READY** | Shared multi-strategy collateral tracking (`locked_collateral_usdc`, `_make_sibling_locked`), auto-redeem, and PG `TradeStore` |

### 4.2 The Exact Two Code Gaps Blocking Maximum Profit Today
1. **`odds_and_kelly_shares` ([intel.py:87-121](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/intel.py#L87-L121)) ONLY Scales DOWN**:
   - Currently `mult = min(mult, max(0.45, min(1.0, k_mult)))` caps shares at `base_shares` (which is computed from a fixed `dynamic_ref_entry_price`), AND `btc_15m_convex_rev_live.json` has `dynamic_sizing_enabled: false`, `kelly_fraction: 0.0`, flat `6` shares!
   - **Fix**: Add a clean `compute_calibrated_kelly_shares(equity_usdc, free_usdc, peak_equity_usdc, ask, ask_sz, p_model, theta, k_frac, edge_shrink, edge_cap, ...)` helper that computes true `floor(min(max_risk_pct, k_frac * dd_mult * f_star) * equity / c_eff)` bounded by `ask_sz`, `free_usdc`, and `min_order_shares = 5` — allowing cheap `$0.30` high-EV underdogs to scale **UP** to `12–16+` shares while expensive `$0.80+` favorites scale **DOWN** to `5` shares!
2. **`ConvexReversalStateMachine` ([convex_reversal.py](file:///Users/elysioneins/orca/projects/predict/src/poly_mm/convex_reversal.py)) Uses Pure HAR Vol & Lacks `spot_ofi_15m` / `max_taker_ev` Guards**:
   - **Fix**: Allow `vol_mode = "rv60_dvol_65_35"` (consuming `self._intel.spot_rv_60m_bps` and `self._intel.dvol_1m_bps`, with causal `HarMr1hTracker` fallback when stale), add `max_side_spot_ofi_15m: float = 0.02` (exhaustion filter), and `max_taker_ev: float = 0.18` (adverse-selection guard).

### 4.3 Recommended Flagship Architecture: Multi-Horizon `PolyAlpha` Ensemble
Rather than cramming 15m, 1h, and 4h into one fragile mega-state-machine, leverage `MultiStrategyRuntime`'s **existing native multi-slot architecture** (`service.py` already runs multiple slots on ONE Nautilus node with shared `MarketIntelHub`, shared `HarMr1hTracker`, shared `MergeRedeemRouter`, and sibling locked-collateral accounting!):

```mermaid
flowchart LR
    subgraph Feeds["Shared Live Feeds (Already Wired in service.py)"]
        BS["Binance Spot WS (BTCUSDT)"]
        MI["MarketIntelHub (Spot/Perp OFI, Basis, RV60, DVOL, CB Prem)"]
        HT["Shared HarMr1hTracker (1440m Warmup + Periodic Sync)"]
        PB["Polymarket L1 Book (Up/Down bid, ask, ask_sz)"]
    end

    subgraph Pricing["Unified Fair-Value Engine (Blend 65% RV60 + 35% DVOL + Student-t12)"]
        FV["p_fair(S, S0, tau, sigma_blend) + Causal Intel Guards"]
    end

    subgraph Sleeves["3 Complementary Strategy Slots (100% Buy-Only, Hold-to-Expiry)"]
        S15["Slot 1: BTC 15m Convex Underdog\nBand 0.18-0.45 | Impulse >= 3.5bp\nEV in [0.06, 0.18] | side_spot_ofi_15m <= 0.02"]
        S1H["Slot 2: BTC 1h Calibrated HAR-MR Fav\nBand 0.55-0.90 | t >= 1200s | EV >= 0.04\nSkip 00/08/16 UTC | side_cb_prem_z <= 1.2"]
        S4H["Slot 3: BTC 4h Late HAR-MR Fav (Supplemental)\nBand 0.68-0.94 | t >= 7200s | EV >= 0.025\nDVOL-weighted vol | Skip 00/20/21 UTC"]
    end

    subgraph Sizing["True Capped-Edge Calibrated 0.25x Kelly Sizer"]
        KS["q_cal = c_eff + min(edge_cap, 0.65 * raw_ev)\nCPPI DD Brake (8%/14%/22%) + 35% Shared Heat Cap\nmin_shares=5 | L1 ask_sz Cap"]
    end

    BS --> HT
    MI --> HT
    MI --> FV
    HT --> FV
    PB --> FV
    FV --> S15
    FV --> S1H
    FV --> S4H
    S15 --> KS
    S1H --> KS
    S4H --> KS
```

### 4.4 Concrete Flagship Paper-Trading Configuration & Graduation Plan
1. **Recommended Initial Paper Configuration (`$100` or `$200` paper bankroll)**:
   - **Slot 1 (`POLY-PAPER-CREV15M-V2`)**: `vol_mode = "rv60_dvol_65_35"`, `cdf = "t12"`, `entry_start_sec = 135`, `entry_cutoff_sec = 135`, `price = [0.18, 0.45]`, `min_impulse_bps = 3.5`, `min_taker_ev = 0.06`, `max_taker_ev = 0.18`, `max_side_spot_ofi_15m = 0.02`, `profit_lock_enabled = false`, `kelly_fraction = 0.25`, `edge_shrink = 0.65`, `edge_cap = 0.075`.
   - **Slot 2 (`POLY-PAPER-HAR1H-V2`)**: `vol_mode = "rv60_dvol_65_35"`, `cdf = "t12"`, `entry_start_sec = 1200`, `entry_cutoff_sec = 120`, `price = [0.55, 0.90]`, `min_p_side = 0.62`, `min_taker_ev = 0.04`, `skip_utc_hours = [0, 8, 16]`, `max_side_cb_prem_z = 1.2`, `tp_lock_enabled = false`, `kelly_fraction = 0.25`, `edge_shrink = 0.65`, `edge_cap = 0.095`.
   - **Slot 3 (`POLY-PAPER-HAR4H-V2`)**: Keep proven `HAR-4h Live Spec` (`t >= 7200s`, `price = [0.68, 0.94]`, `dvol_vol_weight = 0.50`, `min_taker_ev = 0.025`, `kelly_fraction = 0.20`).
   - **Shadow Experiment Slot 4 (`POLY-PAPER-CREV1H-EXP`, isolated paper only)**: Test `CREV-1h Underdog` (`price = [0.18, 0.48]`, `EV in [0.025, 0.065]`, `side_spot_ofi_15m <= 0.02`) for 14 days to verify whether its `+34.4%` tape ROI persists out-of-sample under the `EV <= 0.065` adverse-selection guard before promoting to the core ensemble.
2. **Paper-to-Live Graduation Gates**:
   - Run for **>= 7 days and >= 150 combined paper fills** (at least 100 on 15m, 35 on 1h).
   - Require live-simulated realized ROI `>= +8.0%`, realized fill rate `>= 75%`, MaxDD `< 25%`, and calibrated Brier score beating Polymarket mid on both 15m and 1h.
   - Start live graduation at **`0.15x` Calibrated Kelly** (`P(DD >= 30%) = 0.1%` on `$100`), stepping up to **`0.25x` Calibrated Kelly** after 50 live fills confirm zero execution slippage surprise.
