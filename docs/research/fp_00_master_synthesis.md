# First-Principles Master Synthesis: Deconstructing `mo-money` / `almach` / `bosona` Beyond Surface Statistics

> **Date**: `2026-12-05`  
> **Component Reports**:
> 1. [fp_01_topology_and_coupling.md](file:///Users/elysioneins/orca/workspaces/predict/seabass/docs/research/fp_01_topology_and_coupling.md) — Multi-wallet architecture, 27-cell portfolio economics & cross-timeframe/cross-asset coupling (`30,000` events, `666` markets, `406,194` 1s klines across 6 assets, `976` decoded Polygon receipts)
> 2. [fp_02_microstructure_and_feeds.md](file:///Users/elysioneins/orca/workspaces/predict/seabass/docs/research/fp_02_microstructure_and_feeds.md) — On-chain counterparty decoding, `[-15s..+30s]` order-flow causality, 6-feed multi-exchange lead-lag & `15:15–17:15 UTC` mirror forensics (`440` decoded Exchange v2 receipts, `5,498` fills, `6` synchronized feeds)
> 3. [fp_03_objective_and_greeks.md](file:///Users/elysioneins/orca/workspaces/predict/seabass/docs/research/fp_03_objective_and_greeks.md) — Zero-aggregation chronological tapes, A-S vs Pair-Arb vs Vega-Inversion regression proofs, binary Greeks `(z, tau)` edge surface & 100× sizing law (`20,000` events, `15,045` BTC 5m/15m fills, `66,697` 1s klines)

---

## 1. The Unified First-Principles Answer: What They Are *Actually* Doing

Every surface myth from earlier histogram analysis is now replaced by a single, mathematically airtight picture verified directly against on-chain Polygon `OrderFilled` / `OrdersMatched` / `PositionSplit` logs and 1-second multi-exchange feeds:

### 1.1 Architecture & Capital Reality (Why 3 Wallets Exist)
- **Single Central Async Fan-Out Engine (`~$160K` Real Bankroll)**: All three wallets hold `~$47K–$50K` liquid `pUSD` (`$145.5K` cash + `$14.3K` open positions → **`~7.5×` daily turnover**, NOT `$1.2K` at `150×`), sit **strictly consecutive (`0` third-party orders between them)** in `82.4% (42/51)` of 3-wallet same-price shared txs, fire `REDEEM` on the exact same 300s clock (`med |Δt| = 0.0–2.0s`), and have **zero self-matches** and **zero `SELL` / `SPLIT`**.
- **NOT Rebate-Cap Dodging**: Polymarket's backend already links all 3 wallets into a single `Gold (Tier 3)` entity (`weightedVolume = 258457.020426` identical to 6 decimals), and daily rebates (`$651.76/day` = `$19.55K/mo`) account for only **`6%–8%`** of their `$282.8K/mo` profit.
- **The 4 True Architectural Drivers**:
  1. **3× CLOB API & Safe Nonce Throughput** (`~580` on-chain `MERGE`/`REDEEM` txs/day/wallet, `~84K` cumulative nonces each).
  2. **Queue-Preserving Inventory Sharding (`3 × 500 sh` vs `1 × 1,500 sh`)** so resizing/pausing one account never cancels the FIFO queue priority of the other two.
  3. **Footprint Masking** (entity already accounts for `4.6%` of BTC 5m, `5.9%` of BTC 15m, `14.8%` of BTC 1h, `23.7%` of BTC 4h).
  4. **Live Production A/B/C Parameter Grid**: `mo-money` persistently beats `almach`/`bosona` by `+22 bps` all-time (`+$100K`) and `+$9.4K` in 18.7h (`t = +2.92 / +3.11`), with **`93%` of that gap inside `[0.50, 0.70)`** via **`9.5×` lower Taker churn (`1.9%` vs `18.0%` $)** and **`+26s` later deployment (`94s` vs `68s`)** avoiding noisy `[0, 60s)` chop.

### 1.2 Zero-Sum Counterparty Mechanics (Who Funds Their `$1.61M` Profit?)
On-chain decoding proves **`97.5%` count / `91.3%` USDC TRUE MAKER** (`$0.00` fee) while counterparties pay **`+99.4 bps` (`0.677¢/share`)** pro-rata taker fees. Their edge comes from **two completely distinct structural counterparties**:
1. **Engine #1 — `MID_FAV (0.50–0.75)` + `MINT-MATCH` (`73.0%` count / `80.4%` USDC of all fills)**: Earns **`+9.34¢` (`+14.06%` ROI)** by sitting passively on the favorite bid while fragmented retail (`69.3%` orders `<$10`, med `$2.00`) and uninformed buy-only micro-bots (`uninformedfloww -32.1%`, `Car -33.9%`, `niming1 -8.3%`, `Eisregen -8.4%`; top 23 counterparties lost `-1.89%` pre-fee / `~-3.3%` post-fee on the exact same 77 markets) cross the spread to buy `0.25–0.50` underdogs! Conversely, `MID_FAV + SECONDARY-BOOK` bleeds **`-14.43¢`** (informed dumps).
2. **Engine #2 — `HEAVY_FAV (≥ 0.75)` + `SECONDARY-BOOK`**: Earns **`+7.46¢` (`+8.38%` ROI)** by passively absorbing `100%-SELL` early-profit harvesters (`Harrvest`, `Joble`, `wangjian888`) who dump winning shares at `0.88–0.92` rather than waiting 2 minutes for `$1.00`.

### 1.3 The Hidden Core Engine (Constant-Volatility Vega Inversion + 3-Clause Buy-Only Policy)
- **Refuted Models**: Continuous Avellaneda-Stoikov inventory skew (**wrong sign** `t = +9.05` on 5m; `0.0%–0.9%` simultaneous 2-sided switches on 15m), Kelly / volatility / drawdown sizing (`R² = 0.014` on per-order size; 100× window capital variation is **55%–62% passive FIFO fill rationing** on a fixed `500`-sh clip + `2,000`-sh cap + **23%–43% SL/TP churn**), and psychic reversal prediction (all 3 got crushed on `16:15` & `16:50` 5m whipsaws).
- **Proved Core Engine (`95.1%–99.7%` USDC coverage across all 3 wallets)**:
  - A **Constant-Volatility (`σ_bot ≈ 18–20 bps/min`) 60s TWAP-BS Fair-Value Oracle** anchored to `K = 60s TWAP(t=0)` (followed on **`95.0%` of USDC** whenever `Spot(t=0)` disagrees!).
  - **Vega-Inversion Proof**: Because binary Vega $\mathcal{V} < 0$ for Favorites and $\mathcal{V} > 0$ for Underdogs, whenever market IV > 19 bp/m (active hours), $P_{\text{bot}}(\text{Fav}) > P_{\text{CLOB}}(\text{Fav})$ → looks "Favorite-Only"; whenever market IV < 19 bp/m (quiet `06:00–09:00 UTC`), Vega flips sign and all 3 buy `0.15–0.45` underdogs from flat (`85.2%–88.8%` balanced accuracy overall; **`92.7%–96.7%` on 15m** vs `48.5%–57.1%` coin-flip for adaptive vol!).
  - Paired with a **3-Clause Buy-Only Machine**: (1) Complete-Set / Tail `TP_LOCK` whenever `dom_vwap + opp_bid < 1 - m` (`t = +12.24` on pair-cost headroom), (2) Two-Stage Synthetic SL (Maker clip + exact `1.00×` Taker IOC flatten), (3) Unconstrained Fair-Edge Maker Build (`argmax_u (P_bot[u] - bid_peg[u])`, median **`+1.3¢ to +1.5¢` strictly positive fair-value discount**).

### 1.4 Information Feeds, Microstructure Timing & Cross-Market Topology
- **Price Feed Lead-Lag**: **Binance Spot `BTCUSDT`** leads Deribit Perp by `~1s` (`+0.159` vs `+0.006`), `BTCUSDC` by `~0.5–1s`, and USD Composite Index by **`~2.0s`** (`+0.666`) — while **`BTCUSDC` 60s TWAP tracks Chainlink `priceToBeat` within `+2.30 ± 1.75 bps`** (never use `BTCFDUSD`, `+67 bp` depeg).
- **Order-Flow Toxicity Signal (`691 bps` ROI spread)**: **Quiet Binance 1s trade count (`< 0.7×` 60s baseline)** is the **ONLY positive-EV Maker fill bucket (`+1.19¢`, `+1.52%` ROI)**; **Elevated/Spike (`≥ 1.5×`)** bleeds **`-4.26¢` (`-5.39%` ROI)**, and **mild sustained 3s adverse drift (`-1..-5 bp`)** bleeds **`-9.92¢` (`-$4,376`)** without tripping fast 500ms jump CoM.
- **Multi-Market Reality**: **BTC is `96.2%` of volume and `>100%` of entity profit**; all 5 altcoins combined (`3.8%` vol) lost `-3.00%` ROI (BTC-to-alt latency sniping **refuted**). Longer BTC horizons (`15m +2.89%`, `mo-money +8.3%`; `1h +1.23%`; `4h +2.51%`) have superior Sharpe ($\Delta \propto 1/\sqrt{\tau}$), while `5m` exists for `$12M/day` capacity. Timeframes are `100%` directionally independent, **but** when `5m` opposes an existing `15m` position, `15m` add intensity drops **`35%–83%`** (pullback restraint).

---

## 2. How `poly-mm` Can **Surpass** (Not Just Clone) the Three Whales

Forensic PnL attribution across 18 hours exposes **`-$14,746` of structural leaks inside the whales' own bot** PLUS **four fixable weaknesses in our current `poly-mm`**:

| Edge / Leak Dimension | Whales' Behavior & 18h PnL | Our Current `poly-mm` | Next-Stage Upgrade to Beat Them |
| :--- | :--- | :--- | :--- |
| **1. Volatility Oracle (Vega Inversion)** | Constant `~19 bp/m` → **LEAK `-$4,663`** buying `<0.50` underdogs in quiet hours | Adaptive `0.80×R15` + `p≥0.53` (**already superior!**) | **Keep adaptive vol** & `p≥0.53` (never copy constant vol). |
| **2. Fair-Value Entry Discipline (`16:45 15m` bug)** | Median `P_twap_bs - P_fill = +1.3¢..+1.5¢` (strictly positive discount) | `max_fair_overpay = +0.03` allowed paying `-2.8¢` EV on `16:45 15m` (`-$153` vs `+$166`) | **Drop `max_fair_overpay` from `+0.03` → `0.00` (5m) / `-0.01` (15m)** — require positive fair-value edge! |
| **3. Binary Delta Cap & Final-Minute Pin Zone** | `tau < 60s` builds (**LEAK `-$3,628`**) + `Delta Q5 > 1.35 ¢/bp` (**LEAK `-$9,062`** across 5m+15m!) | `entry_cutoff_sec = 35s` (5m), no Delta cap | **Raise 5m `entry_cutoff_sec` `35s → 60s`** & add **analytical Delta cap** (`Delta_bp <= 1.35` 5m / `0.78` 15m). |
| **4. Tape-Burst & Sustained-Drift CoM** | Bleed `-4.26¢` in `≥1.5×` Binance trade bursts & `-9.92¢` in `-1..-5 bp` 3s drifts | Only 500ms/1500ms jump CoM | **Add Binance 1s trade-count burst (`≥1.5×` 60s baseline) + 3s sustained adverse drift (`-2.5 bp`) CoM**! |
| **5. Early-Window Time-Scaled Ramp + Pullback Throttle** | `mo-money` waits `+26s` longer on 5m `[0.50,0.70)` & `med +105s` on 15m; throttles `15m` adds `-83%` on `5m` pullback | Maxes `500 sh` on 15m by `t+25s` | **Time-scaled inventory cap** (`25%` cap in first `60s` 5m / `120s` 15m, `100%` after) + **30s–5m adverse-momentum add-throttle** when `inv >= 25%`. |
| **6. TP Lock & Capital Recycling** | Mid-price locks `0.10–0.50` (**LEAK `-$3,600`**, 6/6 cells neg); tail `≤0.08` (`+$3,162`) | Already tightened to `tp_max_opp_price = 0.06` (**superior!**) | **Keep tail-only `≤0.06`**; optionally require `tau >= 30s` (5m) / `90s` (15m). |
| **7. Chainlink Anchor & Venue Priority** | Anchors to 60s TWAP (`95%` USDC); `BTC 15m/1h/4h` highest ROI | Uses `BTCUSDT` 60s TWAP | Optionally add **`BTCUSDC` 60s TWAP** (`+2.30 ± 1.75 bp` vs Chainlink) while keeping `BTCUSDT` for fastest CoM; prioritize **`BTC 15m + 1h`**, skip altcoins. |
