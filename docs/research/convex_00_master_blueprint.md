# Master Synthesis Blueprint: BTC High-Risk High-Reward Low-Probability Convex Strategies on Polymarket

> **Date**: `2026-12-08`  
> **Orchestration Run**: `run_8c881bfa257b` (4 Parallel Independent Research Tracks + Live Real-CLOB Bridge Verification)  
> **Component Reports & Reproducible Harnesses**:
> 1. **Track 1 (2-Year BTC+ETH MA Bounce Lab)**: [convex_01_btc_eth_ma_bounce_2yr.md](convex_01_btc_eth_ma_bounce_2yr.md) | [research_convex_ma_bounce_2yr.py](../../scripts/research_convex_ma_bounce_2yr.py)
> 2. **Track 2 (Mid-Window Swing-TP Exit Physics)**: [convex_02_swing_tp_mechanics.md](convex_02_swing_tp_mechanics.md) | [research_convex_swing_exit.py](../../scripts/research_convex_swing_exit.py)
> 3. **Track 3 (Real CLOB Replay & Almach Whale Audit)**: [convex_03_real_clob_replay.md](convex_03_real_clob_replay.md) | [research_convex_real_clob.py](../../scripts/research_convex_real_clob.py)
> 4. **Track 4 (Alt Convex Triggers, Small-Stake Sizing & Tail-Hedge)**: [convex_04_alt_triggers_and_sizing.md](convex_04_alt_triggers_and_sizing.md) | [research_convex_alt_setups_sizing.py](../../scripts/research_convex_alt_setups_sizing.py)

---

## 1. Executive Verdict: The Unvarnished Scientific Truth

Across **2 full years of 1-minute Binance Spot & Perp data** (`1,055,606` bars, Strict OOS `2025-12-01..2026-11-29` across `5m / 15m / 1h / 4h`), **1,747 deduplicated REAL Polymarket L1 CLOB orderbook windows** (`736,940` live ticks across Nov 28–30 & Dec 6–7), and **175,757 `almach` on-chain closed positions (`113,512` trades)**, all four tracks + our final real-CLOB bridge test converge on **five crystal-clear laws**:

### Law 1 — Naked BTC & ETH Moving Average Bounces Do NOT Produce Live Edge on Polymarket Underdogs (`[0.03, 0.35]`)
- **2-Year Strict OOS (T1 & T4)**: Standalone BTC MA touches and passive Dual BTC+ETH MA walls lose money after spreads + dynamic taker fees across **`15m` (`-6.8%` to `-23.6%`)**, **`1h` (`-4.5%` to `-21.9%`)**, and **`5m` (`-1.0%` to `-7.3%` under `Adv_t5`)**, with only weak/low-t signal on **`4h` Daily MAs (`+1.98¢/sh`, `t=+0.75`)**. Passive `Dual_BTC_ETH_MA` adds zero edge because synchronized BTC+ETH dumps tend to break support together.
- **Real Polymarket L1 CLOB (T3)**: Underdogs in `[0.03, 0.35]` face a persistent **Favorite-Longshot Bias (FLB) tax of `-2.4¢ to -5.0¢`** (`-6.2¢ to -10.2¢` in the first `0–20%` of the window) plus **`18.6%–33.4%` round-trip crossing friction** below `$0.15`. Worse, on sharp `>= 12 bps` BTC bounces, Polymarket `5m` asks reprice **`+4.49¢` within 2 seconds**, collapsing HTF MA-Rejection (`S1c`) from **`+15.6%` at `0s` to `-6.8%` at `2s`**. Passive Maker bids suffer catastrophic **`-33% to -77%` adverse selection** (real bounces jump away unfilled; falling knives fill 100%).
- **Almach Whale Confirmation (T3)**: Across `113,512` verified trades, `almach` placed **100.00% `BUY` / `0` `SELL`**, and **lost `-$210,979` (`-50.54% ROI`)** across `13,464` standalone `< 0.35` underdog positions across all 8 BTC/ETH markets. (Its profitable `< 0.35` buys — `+$905,138` / `+23.48%` true pair ROI — were late complementary opposite-side hedges after entering favorites, locked via `MERGE`.)
- **The One Real MA/ETH Nuance**: Higher-timeframe walls (`1h/4h/1d`) monotonically outperform noisy `5m/15m` MAs, and **active `ETH_Lead_1m`** (ETH bouncing *first* and outperforming BTC) creates a real directional spread (`+1.99¢/sh` over `ETH_Lag` on 2-year OOS `5m`; `+11.2%` at `2s` on real `5m` CLOB, though small-N `n=61, t=+0.26`, driven by 1 `23.75×` outlier — shadow-watch only).

### Law 2 — The Real-CLOB Bridge Discovery: Beware "Simulated Volatility-Climax Alpha" on `5m/15m`
- On 2-year simulated CLOBs (`T1` & `T4`), **Capitulation Volume Climax / Liquidation Wick** strategies looked extraordinary: `5m B1_LiqWick` (`+49.4%` ROI, `Adv_t5`), `5m F7` (`+32.5%` HAR), `5m F9` (`+46.1%` HAR), and `15m B1` (`+36.6%`). Both T1 and T4 honestly warned that **`~75%–85%` of this simulated edge came from instantaneous volatility expansion**, and gated live capital on verifying **live Polymarket MM IV repricing during `>= 2×` volume climax bars**.
- **Our Direct Real-CLOB Bridge Test (`Nov 28–30` + `Dec 6–7`) Exposed the Trap**:
  | Strategy Tested on Real Polymarket L1 CLOB (`@2s` Latency) | Horizon | Real `N` | Real WR% | Avg Ask | Med Spr | `dAsk` (`2s`) | Hold ROI% | Free-Roll `50%@2x` | Fixed `TP 2x` |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `NoMA_Stretch_Vol2x` (T1 `CTRL`) | `5m` | 26 | `7.7%` | `0.128` | `1.0¢` | `+0.12¢` | **`-74.7%`** | `-70.2%` | `-65.6%` |
  | `F7_HTFMA_Stretch_Vol2x` (T1 #1) | `5m` | 12 | `8.3%` | `0.124` | `1.0¢` | `-0.08¢` | **`-74.0%`** | `-70.0%` | `-66.1%` |
  | `NoMA_Stretch_Vol2x` (T1 `CTRL`) | `15m` | 38 | `13.2%` | `0.181` | `1.0¢` | `+0.39¢` | **`-58.2%`** | `-46.0%` | `-33.8%` |
  | `F7_HTFMA_Stretch_Vol2x` (T1) | `15m` | 16 | `6.2%` | `0.163` | `1.0¢` | `+0.88¢` | **`-81.1%`** | `-79.0%` | `-76.8%` |
  | `B1_LiqWick_2.5z_2.5v` (T4 #1) | `15m` | 9 | `11.1%` | `0.154` | `1.0¢` | `+0.22¢` | **`-68.4%`** | `-63.7%` | `-59.1%` |
  | **`E1_4h_LiqSweep_Vol` (T4 #3)** | **`5m`** | **8** | **`12.5%`** | **`0.092`** | **`1.0¢`** | **`+0.27¢`** | **`+32.8%`** | `-2.7%` | `-38.2%` |
  | **`S3_ETH_Lead_Bounce` (T3)** | **`5m`** | **61** | **`21.3%`** | **`0.215`** | **`1.0¢`** | — | **`+11.2%`** | **`+9.1%`** | **`+7.0%`** |
- **Root Cause**: During `>= 2×` volume climax spikes, **real Polymarket `5m/15m` MMs immediately spike live Implied Volatility far above trailing `RV_5m/60m`**. Consequently, any underdog still priced at `ask = 12¢–16¢` on the real CLOB is much deeper OTM than in a `HAR/t5` simulator, dropping real WR from `24%` down to `7%–13%`. **This single bridge check proves why `5m/15m` simulated vol-climax edges CANNOT go straight to live capital without real-CLOB shadow validation.**

### Law 3 — Mid-Window Swing Take-Profit ("允许吃波段止盈") Obeys Four Exact Mathematical Laws (T2)
Swing TP is **NOT** a magic wand that turns a `-20%` negative-EV underdog positive — **BUT** once you have a conditional `+EV` entry (or deep early underdog), it follows four precise rules:
1. **The `p_exit ≈ 0.35` FLB-Sign-Flip Boundary**:
   - **Deep Early Underdogs (`$0.05–$0.15`, `p_exit ≤ 0.35`)**: `20%–36%` of ultimate losers stage **"Zombie Bounces"** to `2.0×` before dying (`P(Win | hit 2x) = 0%–25% < p_exit`). Selling into `p_exit ≤ 0.35` captures **`+1.6¢ to +17.3¢` gross stopping-time alpha** (confirmed even on our real-CLOB bridge test above, where `TP 2x` beat `Hold` on 5/6 sub-`$0.18` climax entries!).
   - **Mid Underdogs (`$0.18–$0.35`, `2.0x` exits at `$0.36–$0.70`)**: Once `bid >= 0.45`, the share is **no longer an underdog — it has flipped into an underpriced favorite (`P(Win | 2x) = 58%–75%`)**. Selling 100% at `2.0x` forfeits `-1.25¢ to -1.81¢` of right-tail FLB value!
2. **Conditional `+EV` Payoff Lift (`1h / 4h`, `θ = 0.01`)**: On `1h/4h` where Polymarket taker fee is **5× cheaper (`0.01`)**, **`E4_Hybrid (TP 2.5x + TimeStop 50%)`** and **`E2_FreeRoll (50% @ 2.0x + 50% runner)`** boost Sharpe **`+12% to +167%`** (`1h MR +0.090 → +0.158`; `4h Overshoot +0.052 → +0.139` and `+0.86¢` higher EV!), slash **MaxDD `-34% to -75%`**, cut **Max Losing Streak `-40% to -70%` (`20 → 6`)**, and speed **Capital Turnover `1.6×–2.7×`**.
3. **ALWAYS Reactive Taker Direct `SELL` — NEVER Pre-Posted Maker Limit `SELL` at `2.0x`**: On real 1s Polymarket CLOBs, underdog rallies jump **`+2.4¢ to +4.9¢`** above `2.0x` in a single tick. Resting Maker Limit SELLs get picked off at exact `2.0x` (`-1.86¢ to -3.75¢/exit` worse than reactive Taker Direct SELL!).
4. **ALWAYS Direct `SELL` — NEVER `TP_LOCK + Merge` for Underdogs**: Real CLOB complement parity is `1.0000`, so dollar PnL is identical, but exiting a `$0.15 → $0.30` underdog via `TP_LOCK` locks **`4.6×–5.6×` extra cash** (`+$71` on a `$15` bet), crushing Peak-Capital ROI (`+85% → +15%`), whereas Direct `SELL` requires **`$0.00` extra cash** and frees capital immediately.

### Law 4 — Small-Stake Convex Sizing ("投入可以很少的这种"): Micro-Stakes (`0.5%–1.0%`) Crush Kelly (T4)
- At `15%–25%` WR, **24 to 49 consecutive losses** in 250 trades is mathematically normal (not a bug!). Full Kelly (`5%–9%`) causes `90%+` drawdowns; even Quarter-Kelly carries `50%–60%` P95 MaxDD.
- **Correct Small-Stake Architecture**:
  - **Fixed `$1 / $2 / $3` on a `$200` ring-fenced micro-bankroll** (or **`0.5%` base / `1.0%` max Tier-3** fractional equity; flat `$1` / `0.5%` on deep-tail `[0.05, 0.15]` `10×+` shots).
  - **Zero Stop-Loss**: Downside is already hard-capped at `$1–$3`.
  - **Strict HWM Isolation**: Ring-fence from Favorite-Core bot HWM so expected `15–35` trade losing streaks never trip main portfolio circuit breakers.

### Law 5 — The True Highest-Value Role for a Convex Underdog Sleeve: Portfolio Tail-Risk Hedge (T4)
- Even if a standalone convex sleeve has modest standalone EV, **allocating `10%–15%` of total risk budget** to a convex underdog sleeve alongside our existing Favorite-Core bots (`L0/L1`, `har_mr_1h`, `twap_endgame`) produces **negative daily correlation (`r = -0.140`, Spearman `-0.178`)**:
  - On the **Worst 10% Days of Favorite-Core bots** (`-5.26%/day`), the Convex Sleeve **earns `+3.12%/day` (`2.7×` its normal-day return)**!
  - Under the strictest zero-subsidy test (`FavCore_BS + ConvexSleeve_Adv_t5`), adding `15%` Convex Sleeve **cuts Portfolio MaxDD from `36.02% → 28.17%` (`-7.9 pts`)**, cuts Worst Week `-17.18% → -13.97%`, and **lifts Sharpe from `+3.19 → +4.52` (`+42%`)**!

---

## 2. Strategic Decision Matrix: What to Reject vs Shadow-Test vs Deploy

| Candidate / Path | Verdict | Evidence Summary | Next Action |
| :--- | :---: | :--- | :--- |
| **1. `5m/15m` Naked BTC or Dual BTC+ETH MA Bounce** | **REJECT** | Negative 2yr OOS (`-6.8%` to `-23.6%`), `0s -> 2s` CLOB repricing cliff (`+15.6% -> -6.8%`), Maker adverse selection `-33%..-77%`, Almach `-50.54%`. | Do NOT build or fund. |
| **2. `5m/15m` Vol-Climax / LiqWick (`F7`, `F9`, `B1`)** | **SHADOW ONLY (Real-CLOB Alert)** | Huge 2yr simulated OOS (`+32%..+56%`), **BUT** failed real-CLOB bridge (`-58%..-81%`, `N=9..38`) due to live MM IV spikes during climax candles. | Log live Polymarket `IV / RV_5m` during `B1/F7/F9` for 2–4 weeks; only consider if a **live-IV-cheapness gate (`IV_clob <= 1.15 * RV_60m`)** filters out MM-repriced spikes. |
| **3. `1h / 4h` Low-Fee (`θ=0.01`) Convex Sleeve**:<br>• `1h C2_USOpen_Whiplash` (`13:30–15:00 UTC`)<br>• `1h/4h MR_Composite` Extreme (`Q1/Q5`)<br>• `4h D3_3WinStreak_Fade` & `4h` Daily-MA (`1d`) | **#1 SHADOW-TO-CANARY PRIORITY** | `θ = 0.01` cuts fees **5×** vs `5m/15m`; `1h C2` hits `+22.3%` (`4/4` Q, `100%` boot); `1h/4h MR` + `E4_Hybrid / E2_FreeRoll` boosts Sharpe `+12%..+167%`, cuts MaxDD `-40%..-75%`, MaxLS `-70%`. Not yet enough live `1h/4h` tape windows (`n=20/1`). | **Priority 1**: Collect 30 days of live `1h/4h` shadow paper tape (`$1–$2` paper tickets) with Reactive Direct `SELL` (`E4_Hybrid` / `E2_FreeRoll`). |
| **4. `5m` Structural Reversal Watchlist**:<br>• `5m E1_4h_LiqSweep_Vol` (Tier `>=2`)<br>• `5m S3_ETH_Lead_Bounce` | **WATCHLIST / SHADOW** | Only two `5m` setups still positive on real CLOB at `2s` latency (`E1`: `+32.8%`, `N=8`; `S3`: `+11.2%`, `N=61`, `t=+0.26`). | Shadow log alongside `1h/4h` sleeve until `N >= 150` real CLOB fills confirm positive net ROI without 1-trade outlier dependence. |
| **5. Favorite-Core + Late Complementary `<0.35` `MERGE` Lock** | **PRODUCTION CORE** | Proven by real CLOB calibration (`+2¢..+6¢` favorite underpricing) and `almach` (`+$1.53M` combined PnL: `+$621k` fav + `+$905k` merge-lock). | Keep as 85%–90% primary capital engine; never cannibalize with unproven standalone `5m` underdogs. |

---

## 3. Recommended Production-Ready Architecture (If Proceeding to Shadow Paper)

If you want to build and shadow-test the **#1 Priority Small-Stake Convex Sleeve (`1h/4h` Low-Fee + `5m` Liquidity Sweep / ETH-Lead Watchlist)** cleanly inside `poly_mm`:

1. **Dedicated Strategy Engine (`convex_underdog_sniper`)**:
   - **Entry Execution**: Capped-FAK Taker (`slip_cap = 0.03`, NEVER passive Maker-In) with a **Mandatory Live-IV Cheapness Gate** (`clob_iv <= 1.20 * rv_60m`, so we NEVER buy when Polymarket MMs have already spiked IV during a climax candle!).
   - **Exit State Machine (Direct `SELL` — requires adding explicit `SELL` support for this strategy, separate from Buy-Only Favorite bots)**:
     - **`p_entry ∈ [0.05, 0.15]` (Early Deep Zone)**: Reactive Taker Direct `SELL` `100%` at `bid >= 2.0×` (5m) / `2.5×` (15m/1h), capped at `p_exit <= 0.35` (harvests Zombie Bounces).
     - **`1h / 4h` Transient / Overshoot (`[0.10, 0.30]`)**: **`E4_Hybrid`** — Reactive Direct `SELL` `100%` at `bid >= 2.5×` OR Time-Stop salvage at `t_elapsed >= 50%` of window duration.
     - **`1h / 4h` Terminal MR (`[0.10, 0.30]`)**: **`E2_FreeRoll`** — Reactive Direct `SELL` `50%` when `bid >= 2.0×` (locks ~100% principal back immediately with `$0` extra margin!), let `50%` ride risk-free to `$1.00`.
     - **`5m` Structural Watchlist (`E1`, `S3`)**: **`Hold`** (max EV) or **`E3_Trail (activate 2.0x, 25% trail)`** (never `100% @ 2.0x`).
2. **Micro-Bankroll Risk Rails (`$200` Ring-Fenced Shadow → Canary)**:
   - Stake: `$1` (`0.5%`) Tier 1 / `$2` (`1.0%`) Tier 2 / `$3` (`1.5%`) Tier 3 (when `ETH_Lead` + `Pre-Open MR` align); flat `$1` (`0.5%`) for `[0.05, 0.15]` deep-tail shots.
   - Promotion Gate from Shadow to `$200` Real Canary: **`>= 100` settled real-CLOB shadow trades**, realized net ROI `> +5%` at `2s` latency, and verified real `ask` slippage `<= 1.5¢` vs signal tick.

> **Venue Note for Pure "BTC/ETH 均线反弹吃波段高赔率"**: Because Polymarket binary options charge a structural `-2.4¢ to -5.0¢` retail lottery tax (FLB) + `18%–33%` friction below `$0.15`, **Polymarket is structurally hostile to standalone `< $0.35` MA-bounce trading**. If your primary goal is specifically **BTC/ETH 均线反弹 + 极小风险博高赔率波段**, Binance/Hyperliquid **Perp with tight ATR stop-loss (`0.25–0.35 ATR` stop for `1.5–3.0 ATR` target = `5:1–10:1` R:R, `~0.04%` fee!)** or **short-dated Deribit OTM options** avoid Polymarket's binary FLB tax and 2-second `+4.5¢` ask jump completely. Inside Polymarket, keep convex underdogs strictly in the **`1h/4h` `θ=0.01` sleeve + live-IV gate + `10%–15%` tail-hedge role**.
