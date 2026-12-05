# First-Principles Investigation: Multi-Wallet Topology, Portfolio Economics & Cross-Market Coupling (`mo-money` / `almach` / `bosona`)

> **Investigation Snapshot**: `2026-12-05 17:33 UTC`  
> **Primary Fresh Datasets (100% Newly Pulled & Reconciled)**:
> - **30,000 live Polymarket Data API v2 `activity` events** (10,000 per wallet), spanning an exact **18.70-hour common overlap** (`1796424628 .. 1796491966`, `2026-12-04 22:50 UTC – 2026-12-05 17:32 UTC`), plus live `/v2/positions`, `/v2/value`, `/v2/leaderboard` (`DAY`/`WEEK`/`MONTH`/`ALL`), and Gamma `public-profile`.
> - **666 / 666 (100%) Gamma market metadata records** (`closed=true` + `closed=false`), reconciling settlement PnL (`Winning_Shares - Buy_USDC`) against cashflow PnL (`Merge + Redeem - Buy`) across `n = 1,574` fully redeemed clean wallet-markets to **median `$0.0000` (`p90 = $0.0000`, `100.0% <= $2`)**.
> - **406,194 consecutive 1-second Binance spot klines** (`67,699s × 6 assets`: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `DOGEUSDT`, `BNBUSDT`) covering the entire 18.70h overlap plus 5-minute warm-up.
> - **976 decoded Polygon on-chain transaction receipts & contract calls** via `polygon-bor-rpc.publicnode.com` — including proxy bytecode/owner/collateral (`pUSD`, `0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb`) inspection, all **76 3-wallet shared `transaction_hash`es**, **120 2-wallet shared txs**, **600 random trade txs (200/wallet)**, and **180 post-BTC-shock altcoin txs** decoded at exact Exchange v2 (`0xe3333700ca9d93003f00f0f71f8515005f6c00aa`) `OrderFilled` (`0xd543adfd9457...`) log-index granularity.

---

## Executive Summary & Hypothesis Verdict Scorecard

Rather than repeating marginal histograms from [mo_money_almach_bosona_research.md](file:///Users/elysioneins/orca/workspaces/predict/seabass/docs/mo_money_almach_bosona_research.md) or [strategy_alignment_gap_analysis.md](file:///Users/elysioneins/orca/workspaces/predict/seabass/docs/strategy_alignment_gap_analysis.md), this investigation asks **WHY** the entity built a 3-wallet fleet, **WHERE** its economic profits actually originate across all 27 `(asset, timeframe)` cells, and **WHETHER** hidden cross-timeframe or cross-asset information signals couple its execution.

| # | First-Principles Hypothesis | Verdict | Core Quantitative Proof |
| :---: | :--- | :---: | :--- |
| **H1** | **Single Central Engine Fanning Out Across 3 Wallets** (vs. 3 independent uncoordinated bots) | **PROVED** *(with per-wallet A/B/C parameter overrides)* | In **82.4% (`42/51`)** of 3-wallet same-price shared txs, all 3 sit **strictly consecutive (`0` third-party orders between them)** in the on-chain CLOB FIFO queue (`p75 = 0` gaps), with all 6 arrival permutations from ~1–5ms async fan-out jitter; `REDEEM` fires on the exact same 300s clock (`med |Δt| = 0.0–2.0s`, `89.5%–93.2% <= 5s`). Yet per-wallet parameter overrides exist (e.g., `bosona` BTC 15m `[0.10, 0.50)` = `22.5%` vs `6.9%/5.9%`; `mo-money` Taker = `1.9% $` vs `18.0%/10.4%`). |
| **H2** | **Queue-Stacking at Identical Prices** (vs. staggered `best_bid / -1¢ / -2¢` ladder) | **PROVED** | `100.0%` (`468/468`) of shared txs are same-outcome (`0` self-matches); **`80.98%` (`379/468`)** are at the **exact same price (`0.0000` spread)**. Only `19.02%` are staggered (typically `±1¢–2¢` due to requote race or per-wallet state drift). |
| **H3** | **3 Wallets Exist to Dodge Fee-Tier / Rebate Caps** | **REFUTED** | Polymarket's backend already links all 3 wallets into a single `Gold (Tier 3)` entity (`weightedVolume = 258457.020426` identical to 6 decimals). Combined daily rebates (`$651.76/day` = `$19.55K/mo`) represent only **`6.0%–8.1%`** of monthly profit (`$282.8K/mo`). True drivers are **3× CLOB API/Relayer rate-limit & nonce throughput (`~83K–85K` Safe nonces each)**, **granular `3 × 500sh` queue-preserving inventory sharding**, and **live A/B/C parameter optimization**. |
| **H4** | **Stable Lead-Lag Hierarchy (`mo-money` Always Enters First)** | **REFUTED** *(for entry order)*; **PROVED** *(for structural PnL edge)* | Entry order rotates uniformly (`almach` 1st: `158`, `mo-money` 1st: `134`, `bosona` 1st: `128`; `med Δt = 0.0s`; 2-wallet FIFO #1 is `33 vs 32`). Yet `mo-money` systematically beats both siblings (`+$603K` vs `$503K`/`$498K` all-time; **`+$6,412` vs `-$3,000`/`-$3,550`** in our 18.7h sample, `t = +2.92 / +3.11` in `[0.50, 0.70)`) via **9× lower Taker churn (`1.9%` vs `18.0%` $)** and **+26s later `[0.50, 0.70)` deployment (`94s` vs `68s`)** avoiding noisy `[0, 60s)` chop. |
| **H5** | **Altcoins or Longer Timeframes Are the Hidden High-ROI Alpha Engine (vs. BTC 5m Rebate Grinder)** | **PARTIAL** *(BTC 15m/1h/4h YES; Altcoins REFUTED)* | **BTC is `96.2%` of clean settled volume (`$805.7K / $837.8K`)**. On this volatile `-6%` / whipsaw day, **`BTC 15m` (`+$3,788`, `+2.89%` ROI)**, **`BTC 1h` (`+$966`, `+1.23%`)**, and **`BTC 4h` (`+$769`, `+2.51%`)** carried ALL positive entity PnL while **`BTC 5m` lost `-$4,698` (`-0.83%`)** (though `mo-money` stayed `+$1,951` on 5m!). Meanwhile, **all 5 altcoins combined (`ETH/SOL/BNB/DOGE/XRP`) are only `3.8%` of volume (`$32.1K`) and LOST `-$962.5` (`-3.00%` ROI)** — thin-book small-clip (`30–50 sh`) probes, NOT an alpha engine. |
| **H6** | **Cross-Timeframe Coupling (`BTC 5m` Informs `BTC 15m` / `1h` Direction or Hedging)** | **PARTIAL** *(Directional/Hedging REFUTED; Pullback Throttling PROVED)* | When `5m` and `15m` have **opposite signs** (`|r15|, |r5| >= 5bp`), `15m` follows its own sign **`100.0%` (`108/108`)** and `5m` follows its own sign **`98.3%`** (`27/30 = 90%` of simultaneous 30s conflict slices buy **opposite** outcomes simultaneously!). **However**, even after controlling for `|r15| ∈ [15, 60]bp`, `30s` momentum, AND existing `15m` inventory, `15m` fill intensity drops **`35%–83%`** when `5m` opposes `15m` (`0.65×` at zero inv, `0.54×` at mid inv, **`0.17×` at `>=500 sh` inv**) — proving pullback/adverse-momentum add-throttling. |
| **H7** | **Cross-Asset Lead-Lag (`BTC >15bp` Shocks Trigger Pre-Adjustment Sniping on `ETH/SOL/XRP`)** | **REFUTED** *(as a sniping alpha engine)*; **PARTIAL** *(minor Taker reaction)* | On Binance 1s, altcoins move **contemporaneously** with BTC (`[-5s→0]`: BTC `+20.7bp`, ETH/SOL/DOGE `+15.7–15.8bp`; `[0→+5s]` lag drift ≈ `0bp`). When own-alt window sign disagrees with BTC (`n=254`), fills follow **OWN-ALT `99.6%` (`253/254`) vs BTC `0.4%`**. On BTC-only shocks (`|BTC|>=10, |ALT|<=4`), altcoin Pro/Anti response is weak (`1.22–1.51×`) vs ALT-only shocks (`1.68–2.80×`). Post-BTC-shock Pro non-BTC fills are still **`85.0%` passive Maker** (though Taker share rises `4×` to `15.0%` vs `3.8%` Anti-BTC) with near-zero/negative average edge. |

---

## 1. First-Principles Architectural Reverse-Engineering: WHY Three Wallets?

### 1.1 On-Chain Contract Topology, Collateral & Bankroll Reality

Direct Polygon RPC inspection (`eth_getCode`, `eth_call`, `eth_getStorageAt`) overturns the earlier surface assumption that the entity runs on `~$1,200–$1,400` of capital at `150×` daily turnover. Polymarket v2 settles in **`pUSD`** (`0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb`, 6 decimals; all three hold `$0.00` legacy `USDC.e`), and each wallet maintains a tightly balanced **`~$47K–$50K` liquid `pUSD` buffer** (`~$160K` combined entity equity):

| Dimension | `mo-money` | `almach` | `bosona` | First-Principles Implication |
| :--- | :--- | :--- | :--- | :--- |
| **Proxy Address** | `0x32ed2e546b187ca15e2841edc82b22c713cf8ec3` | `0x3725d52f3c252e8374999cc8617292ea2608ad88` | `0xc2ad03f79ca3f3c17d8c7de2612ce0c89b7d40ed` | 3 separate proxy contracts |
| **Contract Architecture** | Gnosis Safe v1.3 (`slot0 = 0xe51abdf8...`, `getOwners()`) | EIP-1967 Minimal Proxy (`0x363d3d37...`, `owner()`) | EIP-1967 Minimal Proxy (`0x363d3d37...`, `owner()`) | `mo-money` (`2025-08-07`) predates Polymarket's May 2026 EIP-1967 proxy upgrade used by `almach`/`bosona` (`2026-05-21`, 57m apart) |
| **Distinct EOA Owner** | `0xd1f9bc03d7395134647c6a7d3b468cfdd4b38292` | `0xb3f8b214298b939ee14cf3d6467bbe691a64a512` | `0x4acd0e52e40c7c2cd8de60a354bec5d7c0599186` | 3 distinct signing keys & CLOB API credentials |
| **On-Chain Nonce (`nonce()`)** | `83,149` | `83,770` | `84,670` | Nearly identical cumulative on-chain tx load (`~580 MERGE+REDEEM txs/day/wallet`) |
| **Liquid `pUSD` Balance** | `$49,534.80` | `$47,088.77` | `$48,893.35` | **`$145,517` liquid collateral** (keeps ~90% free for CLOB resting-bid balance reservation across simultaneous markets) |
| **Open Positions (`/v2/value`)** | `$5,010.48` (`546` pos) | `$4,583.44` (`450` pos) | `$4,755.48` (`478` pos) | **`$14,349` deployed** (`~$159.9K` total bankroll → **`~7.5×` daily turnover**, NOT `150×`) |
| **Gamma `weightedVolume` / Tier** | `258457.020426` (`Gold T3`) | `258457.020426` (`Gold T3`) | `258457.020426` (`Gold T3`) | Polymarket backend links all 3 as one fee-tier entity |
| **Daily Rebates (`Mk` + `Tk`)** | `$179.81 + $42.37 = $222.18` | `$178.94 + $46.59 = $225.52` | `$164.05 + $40.01 = $204.06` | **`$651.76/day` (`~$19.55K/mo`)**, all paid in same batch txs (`0x6be1fa6e...` / `0xe560f33d...`) |
| **Leaderboard `DAY` PnL / Vol** | **`+$5,993.4`** / `$402.7K` (`+1.49%`) | `-$2,760.6` / `$403.4K` (`-0.68%`) | `-$2,900.0` / `$393.2K` (`-0.74%`) | **`+$8,800` single-day divergence on identical volume!** |
| **Leaderboard `MONTH` PnL / Vol** | **`+$111,049`** / `$9.29M` (`+1.20%`) | `+$96,608` / `$9.16M` (`+1.05%`) | `+$75,143` / `$9.49M` (`+0.79%`) | Combined **`+$282.8K/mo`** (`~$9.3M/mo` volume lock per wallet) |
| **Leaderboard `ALL` PnL / Vol** | **`+$603,439`** / `$37.88M` (`+1.59%`) | `+$503,208` / `$36.60M` (`+1.37%`) | `+$498,311` / `$36.69M` (`+1.36%`) | Combined **`+$1.605M`**; `mo-money` leads siblings by **`+22 bps` (+$100K)** persistently |

> **Zero `SELL`, Zero `SPLIT` Confirmed at Scale**: Across all `30,000` live activity events (`26,942` `TRADE` fills across all 3 wallets), **`100.00%` (`26,942/26,942`) are `BUY`**, **`0` are `SELL`**, and **`0` are `SPLIT`**.

### 1.2 Smoking-Gun Proof: Single Async Fan-Out Engine vs. 3 Independent Bots

Testing `transaction_hash` sharing, on-chain `OrderFilled` (`0xd543adfd9457...` on Exchange v2 `0xe3333700ca9d93003f00f0f71f8515005f6c00aa`) `logIndex` ordering, and `REDEEM`/`MERGE` clock phases resolves the architecture question conclusively:

1. **Market Universe Overlap (Common 18.70h, `624` traded markets)**:
   - **`80.9%` (`505/624`)** are traded by all 3 wallets; on core BTC markets, overlap is **`100.0%` on BTC 5m (`225/225`)**, **`98.7%` on BTC 15m (`75/76`)**, and **`100.0%` on BTC 1h (`19/19`)**.
   - Single-wallet markets (`29` `almach`, `24` `mo-money`, `23` `bosona`) occur exclusively in thin altcoin 5m markets (`SOL 5m`, `DOGE 5m`, `ETH 5m`, `XRP 5m`) where resting small bids only get partially touched on whichever wallet won the queue draw. **Zero asset/timeframe specialization exists.**
2. **82.4% Strictly Consecutive CLOB FIFO Queue Adjacency (Decisive Proof of Single-Engine Async Fan-Out)**:
   - Across `25,443` unique `TRADE` txs in the 18.70h overlap, **`468` txs are shared by `>=2` wallets** (`76` by all 3 wallets).
   - **`100.00%` (`468/468`)** of shared txs are **same-outcome** (`0` opposite-outcome, **`0` wallet-vs-wallet self-matches** across `196` decoded on-chain receipts).
   - **`100.00%` (`475/475`)** of decoded fills inside shared txs are **all `MAKER`** (matched against a single external taker sweep).
   - **`80.98%` (`379/468`)** of shared txs are at the **EXACT same price (`0.0000` diff)**; only `19.02%` (`89/468`) are staggered (e.g., `0xfec57504...` on `btc-updown-5m-1796487300` `Up`: `mo-money @ 0.87`, `almach @ 0.88`; `0x4036694b...` on `btc-updown-5m-1796471400` `Down`: `mo-money @ 0.62`, `almach @ 0.60`). Even across **different txs within `|Δt| <= 1s`** on the same `(slug, outcome)`, **`53.6%–56.7%` are at the exact same price** and **`71.1%–76.0%` are within `±1¢`** (`p25 = p50 = p75 = 0.000`).
   - **On-Chain `logIndex` Consecutiveness (`n = 51` 3-wallet same-price shared txs)**:
     - In **`42 / 51 (82.4%)`** of 3-wallet same-price shared txs, all three wallets occupy **strictly consecutive `OrderFilled` slots (`0` third-party orders between #1 and #3; `p25 = p50 = p75 = 0`, mean `0.35` intervening orders)**!
     - Concrete on-chain proofs:
       - `0xa132255211ebfa89f707fd733ad3120c1a1f21a0a193a6560578ed92087bbc75` (`btc-updown-15m-1796490900`, `Up @ 0.76`): `almach` (`log 6`, `500.0 sh`) → `mo-money` (`log 8`, `500.0 sh`) → `bosona` (`log 10`, `500.0 sh`) — three identical 500-share clips stacked back-to-back with zero intervening orders.
       - `0x9dd3217b1089ace140040869b4c0c45b7e4c0d3701d7cf0a2e6c5c1df707d236` (`btc-updown-4h-1796475600`, `Up @ 0.86`): `mo-money` (`log 11`, `600.0 sh`) → `bosona` (`log 13`, `600.0 sh`) → `almach` (`log 15`, `600.0 sh`).
       - `0xd1dd7699109a18ece2fd361e4e850347a9166de8f39e5985c6a1b3adcfe82068` (`sol-updown-4h-1796490000`, `Up @ 0.75`): `mo-money` (`log 2`, `50.0 sh`) → `bosona` (`log 4`, `50.0 sh`) → `almach` (`log 6`, `50.0 sh`).
     - **All 6 FIFO arrival permutations occur**: `('almach','mo-money','bosona'): 11`, `('mo-money','almach','bosona'): 11`, `('mo-money','bosona','almach'): 10`, `('almach','bosona','mo-money'): 10`, `('bosona','mo-money','almach'): 8`, `('bosona','almach','mo-money'): 1`. In 2-wallet same-price shared txs, `(almach, mo-money)` is **`33 vs 32` (`50.8% / 49.2%`)**.
     - **Why this is mathematically airtight**: On an active BTC 5m/15m CLOB where competing HFT bots update quotes every tens of milliseconds, three uncoordinated independent bots would rarely land back-to-back (`0` intervening orders `82.4%` of the time). Conversely, a **single central signal engine firing 3 concurrent async order requests (`asyncio.gather` / goroutine fan-out)** lands all 3 orders inside the same `~1–5ms` window (so no competitor slips between them), while HTTP/TLS/CLOB ingestion micro-jitter randomly permutes which of the 3 hits the matching engine 1st vs 2nd vs 3rd (`bosona` slightly trails #1 at `9/51` vs `21/51` each for `mo-money`/`almach`, consistent with being dispatched last in a 3-element loop or slightly slower connection pool).
3. **First-Entry Lead-Lag (`492` Clean 3-Wallet Markets)**:
   - First-fill direction is 100% identical across all 3 wallets in `75.4%` (`371/492`) of markets; who fills first rotates evenly: `almach` sole 1st `158`, `mo-money` sole 1st `134`, `bosona` sole 1st `128`, exact-second ties `72` (`med(almach - mo-money) = 0.0s`, `med(bosona - mo-money) = 0.0s`). Chronological 3-hour buckets confirm **no fixed leader** (`mo-money` leads Buckets 2–3, `almach` Bucket 4, `bosona` Bucket 5).
4. **Wall-Clock Synchronized `REDEEM` vs. Fill-Driven `MERGE`**:
   - **`REDEEM`** runs on a **single synchronized 300-second wall-clock cron** firing at **`t ≡ 28–31s (mod 300s)`** across all 3 wallets: `|t(bosona) - nearest t(mo-money)|` has **median `0.0s` (`p25 = 0.0s`, `93.2% <= 5s`)**; `|t(almach) - nearest t(mo-money)|` has **median `2.0s` (`89.5% <= 5s`)**.
   - **`MERGE`** is **event-driven per wallet** (triggered ~15s after a wallet accumulates offsetting `Up`/`Down` pairs, batching `1.94–2.05` markets/tx, recycling `$124.5K–$131.1K` per wallet in 18.7h): `med |Δt|` across wallets is `16–30.5s` (`29%–33% <= 5s` when simultaneous sweeps create pairs across all 3 at once).

### 1.3 Solving the `+$9,412` Single-Day PnL Divergence: Live A/B/C Parameter Grid + Execution Discipline

Even though all 3 wallets share the same central signal engine and trade virtually identical volume (`$284.8K / $285.5K / $267.4K` clean settled in 18.7h), **`mo-money` made `+$6,412.2` (`+2.25%` ROI) while `almach` lost `-$2,999.6` (`-1.05%`) and `bosona` lost `-$3,549.8` (`-1.33%`)** — mirroring `mo-money`'s persistent `+$100K` (`+22 bps`) all-time outperformance!

Decomposing all `25,533` clean settled fills by **exact on-chain Maker/Taker role**, **price band**, **action type**, and **time-in-window (`t_rel`)** exposes the exact mechanism:

#### (a) Exact On-Chain Maker vs. Taker Profile (`200` random `TRADE` txs/wallet; properly separating Exchange v2 `taker == EXCHANGE_V2` taker-summary logs)

| Wallet | Sample Txs | **Maker % (tx / $)** | **Taker % (tx / $)** | On-Chain Taker Fee (bps of Taker $) | On-Chain Maker Fee |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mo-money`** | `200` | **`98.0%` / `98.1%`** | **`2.0%` / `1.9%`** | `$1.44` (`133.1 bps`) | `$0.0000` |
| **`almach`** | `200` | `96.0%` / `82.0%` | **`4.0%` / `18.0%`** (`9.5×`) | `$15.43` (`115.8 bps`) | `$0.0000` |
| **`bosona`** | `200` | `96.5%` / `89.6%` | **`3.5%` / `10.4%`** (`5.5×`) | `$15.04` (`201.1 bps`) | `$0.0000` |

#### (b) **93% of the Entire 18.7h PnL Gap Lives in One Single Price Band: `[0.50, 0.70)`**

| Price Bucket (All Clean Settled) | `mo-money` Vol / PnL (Edge) | `almach` Vol / PnL (Edge) | `bosona` Vol / PnL (Edge) | `mo - avg(al,bo)` |
| :--- | :---: | :---: | :---: | :---: |
| `< 0.10` *(TP dust leg)* | `$1,979` / `+$580` (`+0.8%`) | `$2,026` / `-$58` (`-0.1%`) | `$2,082` / `-$1,697` (`-2.3%`) | `+$1,458` |
| `[0.10, 0.30)` | `$3,243` / `-$986` (`-5.2%`) | `$3,300` / `-$708` (`-3.7%`) | `$5,344` / `-$1,971` (`-6.4%`) | `+$354` |
| `[0.30, 0.50)` | `$10,211` / `-$1,545` (`-6.4%`) | `$9,299` / `-$1,444` (`-6.4%`) | `$11,427` / `-$937` (`-3.4%`) | `-$355` |
| **`[0.50, 0.70)`** *(battleground!)* | **`$80,294` / `+$2,256` (`+1.7%`)** | **`$76,395` / `-$6,521` (`-5.3%`)** | **`$72,267` / `-$6,143` (`-5.2%`)** | **`+$8,588`** |
| `[0.70, 0.85)` *(core profit engine)* | `$103,012` / `+$4,019` (`+3.0%`) | `$100,856` / `+$3,506` (`+2.7%`) | `$85,529` / `+$4,068` (`+3.7%`) | `+$232` |
| `[0.85, 0.93)` *(core profit engine)* | `$53,557` / `+$1,708` (`+2.8%`) | `$52,809` / `+$1,779` (`+3.0%`) | `$45,125` / `+$2,009` (`+4.0%`) | `-$186` |
| `>= 0.93` | `$32,548` / `+$380` (`+1.1%`) | `$40,864` / `+$448` (`+1.1%`) | `$45,641` / `+$1,120` (`+2.4%`) | `-$404` |
| **TOTAL Clean Settled** | **`$284,844` / `+$6,412` (`+2.25%`)** | **`$285,549` / `-$3,000` (`-1.05%`)** | **`$267,414` / `-$3,550` (`-1.33%`)** | **`+$9,687`** |

This `[0.50, 0.70)` gap is **NOT** a single-window fluke: across **`257` BTC 5m+15m windows**, `mo-money` outperforms `almach` with **`t = +2.92` (`p < 0.004`, `131` wins vs `108`, `+$31.29/mkt`)** and `bosona` with **`t = +3.11` (`p < 0.002`, `144` wins vs `95`, `+$33.88/mkt`)**, winning **5 of 6 independent 3-hour blocks** — with its biggest edge during the two violent `-4.6%` BTC selloffs (Block 1: `+$424` vs `-$1,587`/`-$1,356`; Block 5: `+$1,848` vs `-$2,081`/`-$1,552`).

**Why?** Two concrete parameter/behavioral fingerprints separate `mo-money` from its siblings inside `[0.50, 0.70)`:
1. **Later Entry / Scaling Timing (`+26s` on 5m, `+21s–63s` on 15m)**:
   - On BTC 5m `[0.50, 0.70)`, `mo-money`'s median fill occurs at **`t_rel = 94s`** vs **`68s`** for both `almach` and `bosona`. In choppy early-window `t_rel ∈ [0, 60s)` (where `[0.50, 0.70)` edge is `-7.8%` to `-21.0%`), `mo-money` deploys `$3,074` less (`$19.4K` vs `$22.5K/$22.2K`), shifting capital to mid/late-window `[60, 300s)` where edge turns strongly positive (`+15.9%` in `[60, 120s)`, `+13.2%` in `[210, 300s)`).
   - On `ADD_SAME` in BTC 5m `[0.50, 0.70)`, `mo-money` achieves **`62.8%` WR (`+$76`)** vs `almach` **`51.5%` (`-$4,155`)** and `bosona` **`51.1%` (`-$4,103`)**. On BTC 15m `[0.50, 0.70)` `ADD_SAME`, `mo-money` hits **`93.3%` WR (`+28.49%` edge, `+$2,674`)** vs `almach` `66.9%` (`+$166`).
2. **Explicit Per-Wallet Parameter Overrides (Live A/B/C Fleet)**:
   - `bosona` runs a measurably different BTC 15m config: **`22.5%` of its BTC 15m volume sits in `[0.10, 0.50)`** (`$7.2K / $32.0K`) vs `6.9%` (`mo-money`) and `5.9%` (`almach`), and its total BTC 15m volume is `-36%` smaller (`$32.0K` vs `$49.4K`/`$50.6K`).
   - `almach` fires aggressive Taker sweeps **`9.5×` more by dollar share** (`18.0%` vs `mo-money`'s `1.9%`), bleeding both `116–201 bps` dynamic Taker fees and whipsaw slippage during `-4.6%` volatility bursts.

### 1.4 Synthesis: The Four Real First-Principles Reasons for Three Wallets

| Architectural Driver | Mechanism & Quantitative Evidence |
| :--- | :--- |
| **1. Parallel CLOB Rate-Limit & Safe Nonce Scaling** | Each wallet burns `~580` on-chain Safe/Proxy txs/day (`83.1K–84.7K` cumulative nonces) and quotes across `500+` markets/day. Splitting across 3 distinct EOA/API-key/Proxy tuples yields **3× CLOB order/cancel rate-limit headroom** and **3× parallel Relayer `MERGE`/`REDEEM` throughput** without single-Safe sequential nonce stalls. |
| **2. Queue-Preserving Inventory Sharding (`3 × 500 sh` vs. `1 × 1,500 sh`)** | On BTC 5m/15m, each wallet enforces `CLIP_SHARES = 500` and `MAX_NET_SHARES = 2,000` (combining to `1,500 sh` clip / **`5,998–6,293 sh` combined max net**, `7,198 sh` on BTC 1h). Posting three `500 sh` orders from separate accounts lets each account independently resize, pause, or flip on partial fills **without cancelling a monolithic `1,500 sh` resting bid and losing FIFO queue priority**. |
| **3. Market-Footprint Masking** | Combined, the entity already accounts for **`4.60%`** of all Polymarket BTC 5m volume, **`5.91%`** of BTC 15m, **`14.76%`** of BTC 1h, **`23.72%`** of BTC 4h, and **`33.86%`** of BNB 1h. Splitting visible resting size into 3× `500 sh` tickets avoids telegraphing a `1,500 sh` whale wall to competing HFT penny-jumpers and copy-bots. |
| **4. Live Production A/B/C Parameter Grid** | Keeping `mo-money` (conservative Maker / later `[0.50, 0.70)` scaling), `almach` (aggressive Taker / faster entry), and `bosona` (looser 15m low-price quoting) running live on identical market feeds provides zero-lookahead, exact-CLOB-fill A/B testing (`mo-money` is currently winning by `+22 bps` all-time and `+41 bps` over the last 30 days). |

---

## 2. Full Multi-Asset & Multi-Timeframe Portfolio Matrix

### 2.1 Complete Clean-Settled Portfolio Matrix (18.70h Common Overlap, `100%` Buy-Only)

Every market below started on or after `c_start` (`1796424628`) and resolved cleanly in Gamma (`outcomePrices ∈ {0, 1}`). Settlement PnL (`Winning_Shares - Buy_USDC`) reconciles to cashflow PnL (`Merge + Redeem - Buy`) at median `$0.0000`. Note that `PairCost` (`vwap_up + vwap_dn`, computed on markets where both sides were bought) exceeds `1.00` on BTC 5m (`1.119`) because **SL flips (`Buy Opposite @ 0.65–0.75`)** produce `PairCost > 1.25` while winning unhedged windows hold only 1 side (`PairCost` undefined, profitable at settlement!).

| Asset | TF | Mkts | Trades | Buy Vol ($) | Vol % | **Exact PnL ($)** | **ROI %** | WinR % | Med PC | Entity Mkt Share | `mo-money` PnL | `almach` PnL | `bosona` PnL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC** | **5m** | 224 | 17,916 | `$565,641.9` | **67.5%** | `-$4,697.7` | `-0.83%` | 62.6% | `1.119` | `4.60%` | **`+$1,950.5`** | `-$3,065.9` | `-$3,582.3` |
| **BTC** | **15m** | 74 | 2,896 | `$130,955.4` | **15.6%** | **`+$3,788.3`** | **`+2.89%`** | 56.3% | `0.997` | `5.91%` | **`+$4,110.3`** | `+$41.0` | `-$363.0` |
| **BTC** | **1h** | 17 | 1,976 | `$78,431.1` | **9.4%** | **`+$965.6`** | **`+1.23%`** | 58.8% | `1.037` | `14.76%` | `+$227.8` | `+$309.8` | `+$428.0` |
| **BTC** | **4h** | 4 | 392 | `$30,658.3` | **3.7%** | **`+$769.0`** | **`+2.51%`** | 60.0% | `0.912` | `23.72%` | `+$410.7` | `+$110.9` | `+$247.4` |
| ETH | 1h | 13 | 339 | `$5,630.8` | 0.7% | `-$618.3` | `-10.98%` | 42.4% | `1.176` | `7.38%` | `-$189.6` | `-$227.4` | `-$201.3` |
| SOL | 5m | 47 | 320 | `$4,779.0` | 0.6% | `+$187.2` | `+3.92%` | 72.0% | `1.427` | `4.89%` | `+$4.1` | `+$93.8` | `+$89.4` |
| BNB | 1h | 17 | 357 | `$4,707.9` | 0.6% | `-$280.1` | `-5.95%` | 50.0% | `1.305` | `33.86%` | `-$53.3` | `-$114.2` | `-$112.6` |
| ETH | 5m | 28 | 176 | `$4,099.7` | 0.5% | `+$86.8` | `+2.12%` | 62.7% | `1.261` | `1.74%` | `+$35.4` | `-$8.7` | `+$60.2` |
| SOL | 1h | 7 | 165 | `$2,500.5` | 0.3% | `-$169.2` | `-6.76%` | 44.4% | `1.320` | `18.11%` | `-$44.7` | `-$62.0` | `-$62.4` |
| ETH | 15m | 57 | 316 | `$1,691.5` | 0.2% | `-$163.7` | `-9.68%` | 24.0% | `0.604` | `0.42%` | `-$40.1` | `-$76.2` | `-$47.4` |
| DOGE | 5m | 30 | 127 | `$1,302.2` | 0.2% | `-$35.3` | `-2.71%` | 76.7% | `1.522` | `4.60%` | `-$0.4` | `-$33.8` | `-$1.2` |
| SOL | 15m | 5 | 74 | `$1,081.7` | 0.1% | `+$71.3` | `+6.59%` | 76.9% | `1.110` | `6.86%` | `+$20.7` | `+$23.9` | `+$26.7` |
| XRP | 5m | 20 | 97 | `$1,067.3` | 0.1% | `+$346.4` | `+32.46%` | 83.8% | `1.376` | `3.54%` | `+$111.1` | `+$137.7` | `+$97.7` |
| ETH | 4h | 3 | 48 | `$980.0` | 0.1% | `-$98.2` | `-10.02%` | 33.3% | `1.243` | `12.26%` | `-$39.3` | `-$35.2` | `-$23.7` |
| SOL | 4h | 3 | 31 | `$861.2` | 0.1% | `-$69.7` | `-8.10%` | 50.0% | `1.260` | — | `-$27.0` | `-$14.7` | `-$28.0` |
| DOGE | 1h | 12 | 68 | `$858.8` | 0.1% | `+$259.0` | `+30.15%` | 82.1% | `1.124` | — | `+$77.2` | `+$98.3` | `+$83.4` |
| BNB | 4h | 4 | 53 | `$690.5` | 0.1% | `-$351.9` | `-50.97%` | 0.0% | `1.202` | — | `-$117.8` | `-$133.3` | `-$100.8` |
| DOGE | 15m | 7 | 34 | `$568.1` | 0.1% | `+$106.0` | `+18.67%` | 77.8% | `1.212` | — | `+$47.5` | `+$47.4` | `+$11.2` |
| BNB | 5m | 12 | 71 | `$439.5` | 0.1% | `+$54.0` | `+12.29%` | 87.1% | `1.328` | — | `+$20.9` | `+$15.9` | `+$17.2` |
| XRP | 1h | 2 | 24 | `$308.4` | 0.0% | `+$26.0` | `+8.43%` | 66.7% | `1.333` | — | `+$8.4` | `-$0.8` | `+$18.4` |
| DOGE | 4h | 4 | 38 | `$291.9` | 0.0% | `-$243.7` | `-83.46%` | 0.0% | `0.687` | — | `-$78.7` | `-$80.1` | `-$84.9` |
| XRP | 4h | 1 | 15 | `$261.5` | 0.0% | `-$69.4` | `-26.52%` | 0.0% | `1.359` | — | `-$21.5` | `-$26.0` | `-$21.9` |
| **TOTAL** | **ALL** | **591** | **25,533** | **`$837,807.2`** | **100%** | **`-$137.3`** *(+$508 w/ reb)* | **`-0.02%`** | **58.4%** | — | — | **`+$6,412.2`** | **`-$2,999.6`** | **`-$3,549.8`** |

*(Additional boundary / open markets outside clean-settled: `1d` markets across `BTC/ETH/SOL/XRP/DOGE` totaled just `$2,003` — `0.23%` of total `$861K` overlap volume; open in-flight `BTC 15m/1h/4h` held `-$1,592` unrealized MTM at snapshot time. Zero non-crypto markets were traded across all 666 markets.)*

### 2.2 Asset & Timeframe Rollups: Where Does the Entity ACTUALLY Make Money?

| Asset Rollup | Clean Mkts | Trades | Buy Vol ($) | Vol Share | **Exact PnL ($)** | **ROI %** | `mo-money` | `almach` | `bosona` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC** | 319 | 23,180 | `$805,686.6` | **96.2%** | **`+$825.2`** | `+0.10%` | **`+$6,699.3`** | `-$2,604.2` | `-$3,269.9` |
| **All 5 Altcoins Combined** | 272 | 2,353 | `$32,120.4` | **3.8%** | **`-$962.5`** | **`-3.00%`** | `-$287.2` | `-$395.4` | `-$280.0` |
| ↳ `ETH` / `BNB` / `SOL` / `DOGE` / `XRP` | 101 / 33 / 62 / 53 / 23 | 2,353 | `$12.4K / $5.8K / $9.2K / $3.0K / $1.6K` | `1.5% / 0.7% / 1.1% / 0.4% / 0.2%` | `-$793 / -$578 / +$20 / +$86 / +$303` | `-6.4% / -9.9% / +0.2% / +2.9% / +18.5%` | — | — | — |

| Timeframe Rollup | Clean Mkts | Trades | Buy Vol ($) | Vol Share | **Exact PnL ($)** | **ROI %** | `mo-money` | `almach` | `bosona` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5m** | 361 | 18,707 | `$577,329.6` | **68.9%** | `-$4,058.5` | `-0.70%` | **`+$2,121.6`** | `-$2,861.0` | `-$3,319.0` |
| **15m** | 143 | 3,320 | `$134,296.7` | **16.0%** | **`+$3,802.0`** | **`+2.83%`** | **`+$4,138.4`** | `+$36.1` | `-$372.5` |
| **1h** | 68 | 2,929 | `$92,437.5` | **11.0%** | `+$183.0` | `+0.20%` | `+$25.8` | `+$3.7` | `+$153.6` |
| **4h** | 19 | 577 | `$33,743.3` | **4.0%** | `-$63.9` | `-0.19%` | `+$126.4` | `-$178.4` | `-$11.8` |

### 2.3 Economic Incentive Structure: High-Sharpe `BTC 15m/1h/4h` Alpha vs. High-Capacity `BTC 5m` Volume Engine

1. **BTC Is `96.2%` of Volume and `>100%` of Entity Profit**:
   - Longer-horizon BTC timeframes deliver **vastly superior risk-adjusted ROI per dollar traded** because binary-option gamma/delta scales inversely with $\sqrt{\tau}$ ($\Delta \propto 1/\sqrt{\tau}$), dramatically reducing 1–3s adverse-selection loss:
     - **`BTC 15m`**: **`+2.89%` ROI** (`+$3,788` across all 3; `mo-money` **`+8.3%` ROI / `+$4,110`**) on `15.6%` of volume.
     - **`BTC 4h`**: **`+2.51%` ROI** (`+$769`, all 3 wallets profitable) on `3.7%` of volume.
     - **`BTC 1h`**: **`+1.23%` ROI** (`+$966`, all 3 wallets profitable) on `9.4%` of volume.
   - **Why do they STILL allocate `67.5%` of volume to `BTC 5m`?** **Pure market-depth capacity!** Look at the `PolyMktVol` denominator:
     - `BTC 5m` has **`$12.29M`** total Polymarket volume in 18.7h (`5.5×` `BTC 15m`'s `$2.21M`, `23×` `BTC 1h`'s `$532K`, `95×` `BTC 4h`'s `$129K`!).
     - Even at `14.8%` market share on `BTC 1h` and `23.7%` on `BTC 4h`, those markets saturate at `$78K` and `$31K` per 18.7h. To deploy `$160K` equity into **`$28M/month` combined volume** (yielding **`$282.8K/month`** at `+1.01%` blended ROI), the entity **must** harvest the `$12M+/day` liquidity pool of `BTC 5m` — where the disciplined `mo-money` configuration STILL prints **`+$1,951` (`+1.03%`)** even on a brutal `-6%` whipsaw day when `almach`/`bosona` bleed `-1.6%` to `-1.9%`!
2. **Rebates Are a `6%–8%` Floor, NOT the Business Model**:
   - Combined rebates (`$651.76/day` = `$522.79` Maker + `$128.97` Taker, or `~5.5 bps` on `$1.20M/day` leaderboard volume) generate `~$19.55K/month` — only **`6.0%` (`mo-money`), `7.0%` (`almach`), and `8.1%` (`bosona`)** of monthly PnL. The remaining **`92%–94%`** of monthly profit comes from **genuine `[0.70, 0.93]` favorite-side Maker spread & momentum-drift capture** (`+$17,089` combined across the 3 wallets in `[0.70, 0.93]` in just 18.7h!).
3. **Why Do They Trade Altcoins (`3.8%` Vol, `-$962.5` PnL)?**:
   - Altcoin fills use tiny **`30–50 share` clips** (`fill_sh p90 = 30–50 sh` vs `107–265 sh` on BTC), with `ETH 15m` running a completely separate experimental probe: **`44.0%` in `[0.10, 0.50)` + `9.2%` `< 0.10`**, `MedPC = 0.604`, `30.0 sh` hard clip buying late-window cheap tails (`t+611s..+814s` at `$0.04–$0.27`, e.g., `eth-updown-15m-1796488200`, `eth-updown-15m-1796487300`), losing `-9.68%` (`24% WR`). Across `ETH 1h (-11.0%)`, `BNB 1h (-6.0%)`, `SOL 1h (-6.8%)`, and `4h` altcoins (`-10%` to `-83%`), thin CLOB liquidity turns the entity into `12%–34%` of total market volume — making it a sitting duck for informed adverse selection.

---

## 3. Cross-Timeframe & Cross-Asset Information Coupling

### 3.1 Cross-Timeframe Coupling (`BTC 5m` vs. `BTC 15m` vs. `BTC 1h`)

Every `BTC 15m` window `[T0, T0+900]` nests three `BTC 5m` windows: `Sub-1` (identical open anchor), `Sub-2 [T0+300..+600]`, and `Sub-3 [T0+600..+900]` (distinct 60s TWAP open anchors). Across `Sub-2` and `Sub-3` of all `74` clean `BTC 15m` windows (`24,673s` `ALIGNED` vs. `11,984s` `OPPOSITE` where both `|r15| >= 5bp` and `|r5| >= 5bp`):

#### Test 1: Directional Independence & Opposite-Sign Simultaneous Execution

| Regime (`Sub-2` & `Sub-3`, `\|r15\|>=5bp & \|r5\|>=5bp`) | Active Time | Fills (`p>=0.50`) | Vol ($) | Intensity (`$/min`) | Follows `15m` Sign | Follows `5m` Sign |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC 15m` when `5m` ALIGNED** | `411.2 min` | 699 | `$44,358.8` | **`$107.9/min`** | **`100.0%`** | `100.0%` |
| **`BTC 15m` when `5m` OPPOSITE** | `199.7 min` | 108 | `$9,412.6` | **`$47.1/min`** (`0.44×`) | **`100.0%`** | **`0.0%`** |
| **`BTC 5m` when `15m` ALIGNED** | `411.2 min` | 5,673 | `$202,128.4` | `$491.5/min` | `99.9%` | `99.9%` |
| **`BTC 5m` when `15m` OPPOSITE** | `199.7 min` | 3,244 | `$124,391.0` | **`$622.8/min`** (`1.27×`) | **`1.7%`** | **`98.3%`** |
| **`BTC 1h` vs `5m` ALIGNED** (`\|r\|>=8bp`) | `433.1 min` | 1,336 | `$54,609.6` | **`$126.1/min`** | `100.0%` (`1h`) | — |
| **`BTC 1h` vs `5m` OPPOSITE** (`\|r\|>=8bp`) | `282.0 min` | 185 | `$11,027.3` | **`$39.1/min`** (`0.31×`) | **`100.0%`** (`1h`) | — |

- **Simultaneous Opposite-Side Execution Proof**: In `30`-second conflict slices (`|r15| >= 8bp` and `|r5| >= 8bp`, opposite signs) where BOTH `5m` and `15m` filled, **`27 / 30 (90.0%)` bought OPPOSITE directions simultaneously**!
  - Example (`ts = 1796429460`): bought **`$1,163` of `Up`** on `btc-updown-5m-1796429400` (`r5 = +51.2 bp`) in the exact same 30 seconds as **`$343` of `Down`** on `btc-updown-15m-1796428800` (`r15 = -92.0 bp`).
  - Example (`ts = 1796442750`): bought **`$160` of `Down`** on `btc-updown-5m-1796442600` (`r5 = -31.1 bp`) simultaneously with **`$299` of `Up`** on `btc-updown-15m-1796442300` (`r15 = +21.3 bp`).
- **Verdict on Directional Coupling & Cross-TF Hedging**: **REFUTED**. Every timeframe instance determines its directional side **100% strictly from its own `spot_t vs window_open` anchor**; they never override 15m direction with 5m direction and never cross-hedge one timeframe against another.

#### Test 2: Confounder Decomposition — Why Does `15m` Fill Intensity Drop `56%` (`1h` `-69%`) When `5m` Opposes?

Naive observation of `$107.9 → $47.1/min` could be confounded by: (i) smaller `|r15|`, (ii) short-term 30s pullback Cancel-on-Move, or (iii) `15m` inventory already being saturated during `Sub-1`. We explicitly control for **ALL THREE confounders**:

| Control Dimension (Holding `\|r15\| ∈ [15, 60] bp`, Sub-2 & Sub-3) | `5m_ALIGN` Intensity | `5m_OPPOS` Intensity | Ratio (`Opp / Align`) |
| :--- | :---: | :---: | :---: |
| **By `\|r15\|` magnitude**: `05–15 bp` / `15–35 bp` / `35–75 bp` / `>=75 bp` | `$28.4` / `$94.7` / `$133.0` / `$107.4` /min | `$0.2` / `$38.3` / `$40.4` / `$95.9` /min | `0.01×` / `0.40×` / `0.30×` / `0.89×` |
| **2×2 Factorial × 30s Momentum**: `30s_PRO` (spot moving WITH 15m) | **`$128.5/min`** (`231` fills) | **`$63.7/min`** (`19` fills) | **`0.50×`** |
| **2×2 Factorial × 30s Momentum**: `30s_PULLBK` (spot pulling back vs 15m) | `$61.9/min` (`42` fills) | `$36.0/min` (`31` fills) | **`0.58×`** |
| **Inventory Control (`per wallet`)**: `INV_ZERO (< 50 sh)` | `$27.3/min` (`avg\|r15\|=36.5`) | `$17.7/min` (`avg\|r15\|=33.9`) | **`0.65×`** |
| **Inventory Control (`per wallet`)**: `INV_MID (50–500 sh)` | `$36.7/min` (`avg\|r15\|=38.5`) | `$19.9/min` (`avg\|r15\|=35.8`) | **`0.54×`** |
| **Inventory Control (`per wallet`)**: `INV_HIGH (>= 500 sh)` | **`$38.6/min`** (`avg\|r15\|=36.6`) | **`$6.5/min`** (`avg\|r15\|=34.7`) | **`0.17×` (-83%!)** |

**First-Principles Synthesis (PARTIAL Verdict)**:
- Even controlling for `|r15|`, `30s` momentum, AND exact existing 15m inventory, **a `5m` counter-trend pullback slashes `15m` fill rate by `35%` at zero inventory (`0.65×`), `46%` at mid inventory (`0.54×`), and `83%` at high inventory (`0.17×`)**.
- Why does the suppression intensify sharply from `0.65×` → `0.17×` once `net_inv >= 500 sh`? Because during an adverse `5m` pullback (`r15 > 0, r5 < 0`), `p_15m` is **falling below its prior `Sub-1` peak / entry VWAP** — triggering both **pullback/averaging-down restraint** (the bot avoids blindly adding to an already-built `>=500 sh` winning position while short-horizon `30s–5m` momentum is negative) and **Cancel-on-Move / spread widening** during adverse spot drift. Conversely, when `|r15| >= 75bp` (deep ITM `p_15m > 0.90`), the throttling disappears (`0.89×`).

### 3.2 Cross-Asset Lead-Lag (`BTC` Spot Shocks → `ETH / SOL / XRP / DOGE / BNB` Fills)

Across **`1,372` independent BTC 5-second shocks (`|ΔBTC_5s| >= 15 bps`, 15s cooldown)** inside the 18.70h overlap:

1. **Binance 1s Spot Co-Movement Leaves ~0s Macro Spot Lag**:
   - During the exact shock window `[-5s → 0]` (`BTC = +20.67 bp`), all five altcoins reprice **contemporaneously**: `ETH +15.70 bp`, `SOL +15.74 bp`, `DOGE +15.83 bp`, `BNB +14.77 bp`, `XRP +14.48 bp`. Subsequent `[0 → +5s]` and `[0 → +15s]` altcoin drift averages `-0.27` to `+0.15 bp` (`+0.77 bp` max on BNB).
2. **Lead-Lag Correlation Mirrors Own-Asset Reaction (Not BTC-Ahead-of-Alt Sniping)**:
   - Cross-correlation `Corr(ret_BTC(t-lag-5..t-lag), sign(SignedPolyFlow_Asset(t)))`:
     - **`BTC`** (`n=7,684` active sec): `L+0s = -0.045` → `L+4s = +0.130` → peaks **`L+6s..+8s = +0.166 .. +0.171`** (exact ~2–3s Polygon block lag + ~2–4s bot requote/sweep lag, where BTC `Pro/Anti $` surges from `0.70×` at `+1s` to **`3.21×–3.65×`** at `+5s..+8s`).
     - **`SOL`** (`n=411`): peaks **`L+6s..+8s = +0.209 .. +0.231`**; **`ETH`** (`n=533`): peaks **`L+6s = +0.117`**; **All Non-BTC** (`n=1,465`): peaks **`L+8s = +0.109`** — **the exact same `+6s..+8s` lag as BTC itself!**
3. **Decisive Discriminator Tests Prove Altcoin Quoting Is Own-Asset Driven (NOT BTC Latency-Arb)**:
   - **Window-Level Divergence (`p >= 0.50`, `|r_alt|, |r_btc| >= 8bp`)**: When an altcoin's own window sign disagrees with BTC's window sign (`n = 254` fills, `$4,103`), the 3 wallets follow **OWN-ALT `99.6%` (`253/254`)** and **BTC `0.4%` (`1/254`)**.
   - **Idiosyncratic Shock Separation (`[+2s .. +10s]` post-shock fills)**:

| Idiosyncratic Shock Test | Shocks | Pro-Shock Fills ($) | Anti-Shock Fills ($) | Pro / Anti ($) | Fills / 100 Shocks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ETH`: BTC-only shock** (`\|BTC\|>=10bp, \|ETH\|<=4bp`) | 479 | `70` (`$964`) | `42` (`$791`) | `1.22×` | `23.4` |
| **`ETH`: ETH-only shock** (`\|ETH\|>=15bp, \|BTC\|<=5bp`) | 110 | `41` (`$559`) | `16` (`$333`) | **`1.68×`** | **`51.8`** (`2.2×`) |
| **`SOL`: BTC-only shock** (`\|BTC\|>=10bp, \|SOL\|<=4bp`) | 609 | `76` (`$1,045`) | `35` (`$694`) | `1.51×` | `18.2` |
| **`SOL`: SOL-only shock** (`\|SOL\|>=15bp, \|BTC\|<=5bp`) | 100 | `37` (`$448`) | `13` (`$160`) | **`2.80×`** | **`50.0`** (`2.7×`) |

   - **On-Chain Maker vs. Taker on Non-BTC Fills in `[0..+8s]` After BTC `>=15bp` Shocks**:
     - **Pro-BTC non-BTC fills (`n = 100` decoded txs)**: **`85.0%` Maker (`$1,138`)**, **`15.0%` Taker (`$199`)**.
     - **Anti-BTC non-BTC fills (`n = 80` decoded txs)**: **`96.2%` Maker (`$1,214`)**, **`3.8%` Taker (`$26`)**.
     - While Pro-BTC non-BTC Taker rate does jump `4×` (`15.0%` vs `3.8%`) — reflecting occasional aggressive stop-loss/entry sweeps during correlated market-wide jumps — **85% of post-shock altcoin fills remain passive Maker**, post-shock Pro-BTC altcoin Edge is noisy/negative (`+4s: -16.6%`, `+5s: -5.6%`, `+7s: -11.6%`, `+8s: -10.7%`, `+6s: +9.5%`, `+10s: +10.6%`), and total altcoin PnL is **`-$962.5` (`-3.00%` ROI)**.
   - **Verdict**: **REFUTED** that the entity extracts alpha by sniping lagging altcoin CLOBs off BTC spikes. Apparent BTC → Altcoin correlation (`+0.11` to `+0.23` at `L+6s..+8s`) is overwhelmingly driven by **contemporaneous BTC-Alt spot co-movement (`r ≈ 0.75–0.80`)** feeding each altcoin's own independent favorite-side strategy.

---

## 4. Actionable First-Principles Engineering Implications for `poly-mm`

1. **Prioritize `BTC 15m` + `BTC 1h` First, Then Disciplined `mo-money`-Style `BTC 5m` — Skip Altcoins Completely**:
   - Altcoins contribute `<4%` of whale volume and `-3.00%` ROI due to thin CLOB depth and extreme adverse selection. Meanwhile, `BTC 15m` (`+2.89%` ROI, `mo-money +8.3%`) and `BTC 1h` (`+1.23%`) deliver higher Sharpe with far lower latency sensitivity ($\Delta \propto 1/\sqrt{\tau}$).
2. **Adopt `mo-money`'s `[0.50, 0.70)` Discipline — Not `almach`/`bosona`'s Early Churn**:
   - The single largest edge separator across all 3 wallets (`+$8,588` in 18.7h, `t = +2.92..+3.11`) is **restricting Taker sweeps (`<= 2%–3%` $) and tempering `[0.50, 0.70)` sizing during noisy early window `[0, 60s)`** while pressing `[0.70, 0.93]` and mid/late-window confirmed trends.
3. **Add Shorter-Horizon Pullback Throttling on `15m` / `1h` Adds (Without Flipping Direction)**:
   - Keep `5m`, `15m`, and `1h` directionally independent (`100%` own 60s-TWAP anchor), **but** replicate the observed `0.54×–0.17×` `INV_MID/INV_HIGH` pullback throttle: when an existing `15m`/`1h` position is already built (`>= 25%` of cap) and `30s–5m` spot momentum opposes the position, pause `BUILD_ADD` until momentum resumes (preventing catching falling knives on pullbacks).
4. **Do NOT Over-Engineer Multi-Wallet Sharding Until Capital > `$50K` or Order Caps Bind**:
   - A single wallet cleanly handles up to `CLIP = 500 sh`, `MAX_NET = 2,000 sh`, and `~$400K/day` (`~$9M/month`) volume. Multi-wallet async fan-out only becomes economically necessary once per-account CLOB rate limits, Safe `nonce` throughput (`~600 tx/day`), or `500 sh` clip masking constrain scaling beyond `$50K` bankroll — or when running live production A/B parameter experiments.
