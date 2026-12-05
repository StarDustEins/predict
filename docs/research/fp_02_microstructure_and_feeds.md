# First-Principles Investigation: Order-Flow Causality, Counterparty Microstructure & Multi-Exchange Price Feed Discovery (`mo-money` / `almach` / `bosona`)

> **Data Snapshot**: `2026-12-05 17:35 UTC` (live firsthand pull + Polygon RPC on-chain receipt decoding)  
> **Primary Datasets Collected (`/tmp/fp_w2/`)**:
> - **440 decoded Polygon CTF Exchange v2 (`0xe3333700ca9d93003f00f0f71f8515005f6c00aa`) transaction receipts** (`0` unparsed), partitioned into:
>   - **Unbiased Sample A (`240` stratified random txs, `244` whale fills, `80`/wallet)** for exact Maker/Taker, Mint-Match/Secondary-Book, counterparty size/identity, and on-chain fee attribution;
>   - **Sample B (`150` txs)** covering the 5 smoking-gun divergence windows;
>   - **Sample C (`60` high-value `≥ $200` txs)** isolating true Taker sweeps and large fills.
> - **5,498 aligned settled BTC 5m (`4,736`) & BTC 15m (`762`) fills** (`2026-12-05 12:55 – 17:32 UTC`) across `mo-money`, `almach`, and `bosona`, joined to **77 Gamma event metadata records** (`priceToBeat`, `finalPrice`, exact `outcomePrices`).
> - **6 synchronized multi-exchange price feeds**:
>   - Binance Spot 1s (`BTCUSDT`, `BTCUSDC`, `BTCFDUSD` — `17,101s` each, including exact 1s `taker_buy_base_asset_volume` & `trade_count`);
>   - Deribit `BTC-PERPETUAL` 1s trades (`4,793s` across `15:45 – 17:10 UTC`, including `direction` OFI and Deribit multi-exchange USD `index_price`);
>   - Binance Futures `BTCUSDT` 1m (`286m`) & Coinbase `BTC-USD` 1m (`286m`).
> - **Side-by-side live paper-trading logs** from `macmini` (`archive_v2_20261205T171512Z/paper_{5m,15m}`) covering `15:14 – 17:15 UTC` (`9` settled 15m windows, `25` settled 5m windows).

---

## Executive Verdict Matrix: What Actually Generates Their `$1.61M` Edge

In a zero-sum binary options CLOB, every dollar of profit requires a losing counterparty and a causal structural edge. Below are the first-principles verdicts proved or refuted by on-chain logs and 1-second multi-exchange alignment:

| Hypothesis / Question | Verdict | First-Principles Proof (Key Numbers) |
| :--- | :---: | :--- |
| **1. True Maker dominance & zero-fee asymmetry** | **PROVED** | On-chain `OrdersMatched` + `OrderFilled` (Sample A, `n=244`): **`97.5%` count / `91.3%` USDC TRUE MAKER** (`fee = $0.00`), while counterparties pay **`$54.12` pro-rata taker fee on `$5,443.9` whale USDC (`+99.4 bps` / `0.677¢/share`)** on top of directional loss. |
| **2. Mint-Match (`Buy Up` vs `Buy Down`) is the primary liquidity engine** | **PROVED** | Sample A: **`73.0%` count (`178/244`) / `80.4%` USDC (`$4,798.8 / $5,963.8`)** are on-chain **Mint-Matches** (`PositionSplit` `0xb6a6b8b1...`), NOT Secondary-Book sells (`27.0%` count / `19.6%` USDC). |
| **3. Two distinct counterparty profit engines (Underdog Mint-Match + Heavy-Fav Early Exiters)** | **PROVED** | In `MID_FAV (0.50–0.75)`, Maker **Mint-Match** earns **`+9.34¢` edge (`+14.06%` ROI)** vs Secondary-Book **`-14.43¢`** (toxic dumps). In `HEAVY_FAV (≥0.75)`, Maker **Secondary-Book** earns **`+7.46¢` edge (`+8.38%` ROI)** from retail/harvesting bots selling winners early at `0.88–0.92`. |
| **4. Fragmented retail & uninformed micro-bots fund the whales** | **PROVED** | **`69.3%`** of Maker fills hit **`<$10`** takers (med `$2.00`), **`93.7%`** hit `<$50`; `60.9%` unique wallets (`145/238`). Firsthand settlement reconstruction of the top 23 counterparties on the same 77 markets shows **`-$1,966.3` (`-1.89%`) pre-fee** (~`-3.3%` post-fee), led by bots like `uninformedfloww` (`-32.1%`), `Car` (`-33.9%`), `niming1` (`-8.3%`), and 100%-SELL harvesters (`Harrvest`, `Joble`). |
| **5. Maker fills occur on micro-pullbacks (NOT breakouts); Taker fills occur on violent breakouts** | **PROVED** | Verified Maker (`n=392`): **`+5.40 bp` setup impulse (`t-15s→t-5s`) → `-2.20 bp` micro-pullback (`t-5s→t-2s`, exact match instant)**; Mint-Match immediately rebounds (`accel = +1.59 bp`, `t+5s = +0.13 bp`) while Secondary-Book bleeds (`t+30s = -4.17 bp`). Verified Taker (`n=23`): pure **`+12.11 bp` breakout chase** (`VolX = 2.05×`, zero pullback). |
| **6. Binance 1s trade-count quietness & OFI separate benign retail from toxic flow** | **PROVED (Trade Burst) / PARTIAL (Raw OFI)** | Core fills (`n=5,034`) during **Quiet Binance tape (`<0.7×` 60s trade baseline)** are the **ONLY positive bucket (`+1.19¢`, `+$1,084`)**; **Elevated/Spike (`≥1.5×`)** bleeds **`-4.26¢` (`-$1,892`)**. Raw 1s OFI alone is weak (`+0.0136` xcorr), but combined with pullback/quietness identifies benign vs toxic flow. |
| **7. Binance Perp or Coinbase USD leads execution cleaner than Binance Spot `BTCUSDT`** | **REFUTED** | Across `5,100` common 1s ticks, **Binance Spot `BTCUSDT` leads Deribit Perp by ~1s** (`corr(Spot[t], Perp[t+1]) = +0.159` vs reverse `+0.006`), leads `BTCUSDC` (`+0.080`), leads `BTCFDUSD` (`+0.206`), and leads Deribit USD Composite Index by **2 full seconds** (`lag+2 = +0.666`). `BTCUSDT` (`+0.0514`) and `BTCUSDC` (`+0.0507`) lead whale flow cleanly at `lag = +5s`. |
| **8. Whales anchor to Chainlink 60s TWAP, NOT instantaneous `Spot(t=0)`** | **PROVED** | Across `362` fills where `Spot(t=0)` and `60s TWAP0` disagree on sign (`≥5 bp` apart), whales follow **`60s TWAP0` on `89.0%` of fills / `95.0%` of USDC (`74.8%` WR)** — and **`96.4%` (`85.2%` WR)** on 15m (`mo-money` 15m: **`100.0%`**). `BTCUSDC` 60s TWAP matches Chainlink `priceToBeat` within **`+2.30 ± 1.75 bps`**. |
| **9. Whales have psychic/hidden alpha on `16:45 15m` or avoid 5m whipsaws** | **REFUTED** | On `16:45 15m`, `mo-money` won `+$166.3` vs our bot `-$153.0` purely via **positive fair-value entry discipline** (`avg(P_twap_bs - P_fill) = +3.4¢` vs our bot's **`-2.8¢` overpay** at `t=+15s` due to `max_fair_overpay=+0.03`) and catching stale `Up @ 0.46` Maker Mint-Match bids when `P_twapUp = 0.484–0.500`. Meanwhile on `15:10–17:15 UTC` 5m whipsaws (`15:55`, `16:15`, `16:50`), **all 3 whales got crushed** (`mo-money -$400.4`, `almach -$2,015.1`, `bosona -$1,352.4`)! |

---

## 1. On-Chain Counterparty & Matching-Engine Mechanics (WHO Loses to Them?)

### 1.1 Exact Polymarket Exchange v2 (`0xe3333700...`) On-Chain ABI Verification

Inspecting real Polygon transaction receipts reveals that 2026 BTC 5m/15m markets settle on Polymarket's Exchange v2 (`0xe3333700ca9d93003f00f0f71f8515005f6c00aa`) with collateral `0xc011a7e12a19f7b1f670d46f03b03f3342e82dfb` and CTF splitter/merger `0x1000008dd9001b968442c1000017eae6e0da00ba`:

- **`OrderFilled`** (`topic0 = 0xd543adfd945773f1a62f74f0ee55a5e3b9b1a28262980ba90b1a89f2ea84d8ee`):
  - `topic[1] = orderHash`, `topic[2] = maker`, `topic[3] = taker` (equals `0xe3333700...` on the taker's own summary log, and equals the counterparty taker address on each resting maker's log).
  - `word[0] = side` (`0 = BUY`, `1 = SELL`), `word[1] = tokenId`, `word[2] = makerAmountFilled` (`1e6`), `word[3] = takerAmountFilled` (`1e6`), `word[4] = fee` (`1e6`).
- **`OrdersMatched`** (`topic0 = 0x174b3811690657c217184f89418266767c87e4805d09680c39fc9c031c0cab7c`):
  - `topic[2]` identifies the **exact true Taker (`takerOrderMaker`)** who crossed the spread.
- **`PositionSplit`** (`topic0 = 0xb6a6b8b17a43b07b9359dd12d304e42077eede9e672f8646144842c8604582a4`):
  - Emitted on **100% of Mint-Matches** (`Buy Up` matched against `Buy Down` — collateral is split into fresh Up+Down shares).
- **Concrete On-Chain Verification Examples**:
  - **Maker + Mint-Match**: `0xf41d4c9f3773e29ca0bf562b54486f1d1db1fc791d3ea0459b5b657fdbb38ede` (`btc-updown-15m-1796489100`, `t=+383s`): `mo-money` (`maker`, `fee = $0.00`) buys `40 Up @ 0.46` (`$18.40`); counterparty `0x6c158caf...` (`taker`) buys `40 Down @ 0.54` (`$21.60`) and pays **`$0.4968` fee** (`40 × 0.05 × 0.54 × 0.46 = $0.4968` exact), triggering `PositionSplit(40.0)`.
  - **Maker + Secondary-Book Match**: `0x050d0d33dc68938f6a31b3b207442353c2881e03b8bb56d1eeb654cc8783cc2f`: `mo-money` (`maker`, `fee = $0.00`) buys `7.0` shares `@ 0.63` (`$4.41`); counterparty `0xac90f9a6...` (`taker`, `side=SELL`) sells `7.0` shares of the **same token** `@ 0.63`, paying **`$0.08158` fee** (`7 × 0.05 × 0.63 × 0.37 = $0.081585`), `has_split = False`.
  - **Large Taker SELL Sweeping Both Secondary-Book & Merge**: `0x2f6eab61f6646166c6d6ad33e95a95b5bba2f9bb137c14a77269e5173528d506`: taker `0xfbdaacfd...` sells `1,417.05` shares across `32` maker legs (`mo-money` fills `500.0 @ 0.76` = `$380.0` via Secondary-Book match; other resting opposite-side sell orders merge).
  - **Whale True Taker**: `0x244b12f3ec757d4828dc3a85bd3e45e7ef6c754dda6ae4cd8924afbe2c54152e` (`btc-updown-5m-1796487300`, `t=+203s`): `mo-money` (`takerOrderMaker == 0x32ed2e54...`) sweeps `126.96 Down @ 0.6263` (`$79.52` + fee) during a violent stop-loss reversal.

### 1.2 Exact Maker vs Taker & Mint-Match vs Secondary-Book Decomposition

Across **Unbiased Sample A (`240` uniformly random txs, `80`/wallet, `244` whale fill legs, `0` unparsed)**:

| Slice (Unbiased Sample A) | Fills (`n`) | Count Share | Shares | USDC Volume | USDC Share | Avg Px | Settled WR | **Raw Edge** | Settlement PnL (ROI) | Med CP Order |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL Sample A** | `244` | `100.0%` | `8,696.8` | `$5,963.8` | `100.0%` | `0.680` | `71.9%` | **`+3.89¢`** | `+$318.2 (+5.59%)` | `$4.3` |
| **TRUE MAKER** | **`238`** | **`97.5%`** | `7,988.9` | **`$5,443.9`** | **`91.3%`** | `0.675` | `70.7%` | **`+3.19¢`** | `+$244.5 (+4.73%)` | `$4.0` |
| **TRUE TAKER** | `6` | `2.5%` | `707.9` | `$519.9` | `8.7%` | `0.735` | `84.8%` | `+11.36¢` | `+$73.8 (+14.19%)` | `$94.2` |
| **MINT-MATCH (`Buy Up` vs `Buy Dn`)** | **`178`** | **`73.0%`** | `7,215.4` | **`$4,798.8`** | **`80.4%`** | `0.658` | `69.4%` | **`+3.64¢`** | `+$243.9 (+5.38%)` | `$4.4` |
| **SECONDARY-BOOK (`Buy` vs `Sell`)** | **`66`** | **`27.0%`** | `1,481.4` | **`$1,165.0`** | **`19.6%`** | `0.786` | `83.7%` | **`+5.05¢`** | `+$74.3 (+6.42%)` | `$4.2` |
| `MAKER + MINT_MATCH` | `172` | `70.5%` | `6,507.5` | `$4,278.9` | `71.7%` | `0.649` | `67.7%` | `+2.75¢` | `+$170.2 (+4.24%)` | `$3.9` |
| `MAKER + SECONDARY_BOOK` | `66` | `27.0%` | `1,481.4` | `$1,165.0` | `19.6%` | `0.786` | `83.7%` | `+5.05¢` | `+$74.3 (+6.42%)` | `$4.2` |

Per-wallet consistency in Sample A:
- **`mo-money`** (`n=81`): **`98.8%` Maker count / `97.5%` Maker USDC**; **`75.3%` Mint-Match count / `78.1%` USDC**.
- **`almach`** (`n=82`): **`96.3%` Maker count / `86.7%` Maker USDC**; **`75.6%` Mint-Match count / `97.0%` USDC**.
- **`bosona`** (`n=81`): **`97.5%` Maker count / `89.9%` Maker USDC**; **`67.9%` Mint-Match count / `67.5%` USDC**.

Across **ALL 440 decoded txs (`455` whale fills, `$34,143.9`, including Sample C `≥ $200` sweeps)**:
- **`MAKER + MINT_MATCH` (`n=316`, `$20,619.2`)**: `avgP = 0.761`, `WR = 79.7%`, **`+3.58¢` edge (`+$959.1`, `+4.71%` ROI)**.
- **`MAKER + SECONDARY_BOOK` (`n=116`, `$6,716.8`)**: `avgP = 0.832`, `WR = 83.4%`, **`+0.13¢` edge (`+$10.5`, `+0.16%` ROI)** — much thinner once large toxic sell sweeps are included!
- **`TAKER` (`n=23`, `$6,807.9`, `22` Mint-Match + `1` Secondary-Book)**: `avgP = 0.699`, `WR = 57.6%`, **`-13.27¢` standalone mark-to-settlement edge (`-$1,293.8`)** — proving Taker orders are NOT an alpha-entry mechanism; they are emergency **HARD_SL stop-loss sweeps** paid during violent whipsaws.

### 1.3 The Structural Discovery: Two Completely Opposite Edge Regimes (`MID_FAV` vs `HEAVY_FAV`)

Splitting Sample A Maker fills (`n=238`) by **Price Regime × Match Type** uncovers the true economic mechanism of *why* Mint-Match and Secondary-Book behave completely differently:

| Price Regime × Match Type (Sample A Maker) | `n` | Shares | USDC | Avg Px | Settled WR | **Realized Edge** | PnL (ROI) | Economic Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`MID_FAV (0.50–0.75)` + `MINT_MATCH`** | `60` | `2,142.7` | `$1,427.8` | `0.665` | **`75.8%`** | **`+9.34¢`** | **`+$194.6 (+14.06%)`** | **Engine #1**: Retail/bots Taker-buy `0.25–0.50` underdogs paying peak ~`1.1¢` dynamic fee! |
| **`MID_FAV (0.50–0.75)` + `SECONDARY_BOOK`** | `15` | `95.6` | `$58.9` | `0.616` | **`47.2%`** | **`-14.43¢`** | **`-$13.8 (-23.41%)`** | **Adverse selection**: Informed holders dumping the favorite on a spot reversal! |
| **`HEAVY_FAV (≥0.75)` + `MINT_MATCH`** | `98` | `3,240.5` | `$2,804.9` | `0.868` | `87.5%` | `+0.73¢` | `+$21.8 (+0.84%)` | Retail buying `0.05–0.25` lottery tickets (near-fair + Maker rebates). |
| **`HEAVY_FAV (≥0.75)` + `SECONDARY_BOOK`** | `46` | `1,209.3` | `$1,076.1` | `0.891` | **`96.5%`** | **`+7.46¢`** | **`+$89.5 (+8.38%)`** | **Engine #2**: Impatient winners & SELL-bots (`Harrvest`, `Joble`, `rnzb`) early-exiting winners at `0.88–0.92` instead of waiting 2 min for `$1.00`! |
| `TP_DUST (<0.15)` (MINT + SEC) | `13` | `1,145.9` | `$28.3` | `0.025` | `0.0%` | `-2.47¢` | `-$28.3` | Intentional dust-leg buys to trigger intra-window `MERGE` & recycle USDC. |
| `UNDERDOG (0.15–0.50)` (MINT + SEC) | `6` | `154.9` | `$47.9` | `0.309` | `18.5%` | `-12.4¢` | `-$19.2` | Minor residual catching falling knives. |

**Exact On-Chain Fee Asymmetry (Sample A Maker fills, `n=238`)**:
- Whale Maker fee paid: **`$0.00` (`0.00 bps`)** (plus daily `MAKER_REBATE` of `~$164–$180/wallet`).
- Counterparty Taker fee paid (exact on-chain `OrderFilled.fee`, pro-rata to whale shares): **`$54.12` on `$5,443.9` whale USDC = `99.4 bps` (`0.677¢/share`)**. Every dollar crossing against the whales starts nearly `1%` underwater before directional miscalibration.

### 1.4 WHO Are the Counterparties? Size Distribution, Wallet Profiles & Firsthand PnL Proof

Across the `238` Sample A Maker fills, there are **`145` unique counterparty taker wallets (`60.9%` unique; only `30` repeat `≥2` times)**. Counterparty order sizes are overwhelmingly fragmented micro-flow:

| Counterparty Taker Order Size (USDC) | Sample A `n` (% fills) | Sample A Whale USDC | Sample A Edge / PnL | ALL 440 `n` | ALL 440 Whale USDC | ALL 440 Edge / PnL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Micro (`<$10`, med `$2.0`)** | **`165` (`69.3%`)** | `$2,240.4` | **`+3.28¢` / `+$87.2`** | `264` | `$3,942.6` | `+0.84¢` / `+$39.0` |
| **Small (`$10–$50`, med `$17.6`)** | **`58` (`24.4%`)** | `$1,842.0` | `-3.81¢` / `-$87.7` | `96` | `$6,030.6` | `-6.46¢` / `-$459.1` |
| **Medium (`$50–$150`, med `$76.5`)** | `10` (`4.2%`) | `$650.3` | `+16.89¢` / `+$186.3` | `42` | `$9,064.0` | `-1.53¢` / `-$174.7` |
| **Large (`$150–$500`, med `$291`)** | `1` (`0.4%`) | `$262.6` | `+11.00¢` / `+$32.5` | `8` | `$2,307.7` | `+17.00¢` / `+$472.6` |
| **Whale (`>$500`, med `$1,175`)** | `4` (`1.7%`) | `$448.6` | `+2.03¢` / `+$26.3` | `22` | `$5,991.1` | **`+12.31¢` / `+$1,091.8`** |

Profiling **70 counterparties** via Polymarket Data API v2 activity (`42.9%` `RETAIL_SMALL`, `31.4%` `MID_TRADER`, `25.7%` `BOT_OR_HIGH_FREQ` running `90–100` trades per `<1h` at `$2–$27` clip sizes) reveals **who actually loses**:
- **Whale Edge vs `RETAIL_SMALL` (`n=47`, `$1,007`)**: **`+7.17¢` edge (`+$87.6`, `+8.74%` ROI)**.
- **Whale Edge vs `BOT_OR_HIGH_FREQ` (`n=85`, `$2,118`)**: **`+10.80¢` edge (`+$274.9`, `+13.57%` ROI)**! Crucially, these are **NOT** sharp HFT latency snipers—they are high-frequency **uninformed retail-style directional bots, underdog gamblers, and early-profit-taking SELL bots**!
- **Whale Edge vs `MID_TRADER` (`n=23`, `$1,379`)**: `+0.76¢` (`+$12.8`, `+1.00%` ROI).

**Firsthand Settlement PnL Reconstruction of the Top 23 Sample-A Counterparties** across the exact same **77 settled BTC 5m/15m markets** (`2026-12-05 12:55 – 17:32 UTC`):
- **Aggregate Pre-Fee PnL**: **`-$1,966.3` on `$103,990.3` volume (`-1.89%`)** — adding estimated on-chain taker fees pushes aggregate counterparty ROI to **`~-3.3%`**.
- Notable named counterparties directly funding `mo-money / almach / bosona`:

| Counterparty Wallet | Handle | Profile Type | Activity (`B/S`, med$) | 77-Mkt Vol | **Pre-Fee PnL (ROI)** | Max Taker Fee | Behavioral Signature |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `0xa0e72d5575...` | **`uninformedfloww`** | `BOT_HIGH_FREQ` | `114B / 0S`, `$14.4` | `$2,611` | **`-$837.3 (-32.07%)`** | `$64.9` | Literally named uninformed flow; 100% Buy-only taker bot |
| `0x7c3db723f1...` | **`Car`** | `BOT_HIGH_FREQ` | `176B / 69S`, `$6.9` | `$5,703` | **`-$1,930.8 (-33.85%)`** | `$154.3` | High-churn directional taker crossing spreads |
| `0x3f320a70d5...` | **`niming1`** | `BOT_HIGH_FREQ` | `417B / 4S`, `$14+` | `$17,113` | **`-$1,424.7 (-8.33%)`** | `$168.5` | Heavy 99% Buy-only taker bleeding on reversals |
| `0x19b3823092...` | **`wzbbb`** | `BOT_HIGH_FREQ` | `415B / 0S`, `$26.6` | `$11,809` | **`-$177.6 (-1.50%)`** | `$248.8` | 100% Buy-only underdog/lottery taker; crushed by fees |
| `0xb9587c373c...` | **`blue.birds`** | `BOT_HIGH_FREQ` | `190B / 0S`, `$5.5` | `$3,020` | **`-$133.4 (-4.42%)`** | `$49.3` | Micro-clip Buy-only Mint-Match donor |
| `0x5d3cc45e53...` | **`Eisregen`** | `RETAIL_SMALL` | `436B / 0S`, `$2.8` | `$1,358` | **`-$114.1 (-8.40%)`** | `$41.6` | 67-market `$2.8` retail gambler |
| `0x89e239a7d1...` | **`wangjian888`** | `RETAIL_SMALL` | `17B / 5S`, `$17.6` | `$1,201` | **`-$105.8 (-8.81%)`** | `$24.6` | Retail early-seller (`$262.6` sell `@ 0.89` to `mo-money`) |
| `0x596b928ea8...` | **`Harrvest`** | `BOT_HIGH_FREQ` | `0B / 98S` (`100% SELL`) | — | *(SELL harvester)* | — | Dumps winning shares early into whale `HEAVY_FAV` bids |
| `0xbd050887b2...` | **`Joble`** | `BOT_HIGH_FREQ` | `0B / 93S` (`100% SELL`) | — | *(SELL harvester)* | — | Same 100% SELL early-exit pattern (`$6.0` med clip) |

---

## 2. Exact Event-Time Microstructure `[-15s .. 0s .. +30s]` & Order-Flow Causality

All `5,498` settled BTC 5m/15m fills (`5,034` core favorite fills with `p ≥ 0.50`, `$160,184` USDC) were aligned to 1-second Binance Spot `BTCUSDT` (`close`, `taker_buy_base_asset_volume`, `total_volume`, `trade_count`) and signed by whale direction (`dir = +1` for `Up`, `-1` for `Down`). Note that Polymarket's on-chain `timestamp` is Polygon block inclusion time, which lags CLOB matching by **`~2.0s`** (`t_match ≈ t_block - 2s`).

### 2.1 Event-Time Profiles: Maker vs Taker, Mint-Match vs Secondary-Book, Win vs Loss

Signed cumulative spot displacement `dP(t) = dir · (S[t] / S[0] - 1)` in **bps** (negative at `t < 0` means spot rose *into* `t=0`; positive at `t < 0` means spot *pulled back* into `t=0`):

| Cohort (`n`, USDC, AvgP, WR, Edge) | `[-15→0]` | `[-10→0]` | **`[-5→0]`** | **`[-3→0]`** | `1s @ t-3s` | **`1s @ t-2s`** | `1s @ t-1s` | `Accel` | `[0→+5]` | `[0→+10]` | **`[0→+30]`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL Core (`p≥0.50`, `n=5034`, `$160k`)** | `+4.28` | `+1.15` | **`-1.57`** | **`-0.93`** | `-0.72` | **`-0.84`** | `-0.05` | `-0.58` | `-0.41` | `-0.59` | `-3.00` |
| **Core WINNERS (`n=3822`, `$128k`)** | `+3.59` | `+1.01` | `-1.25` | `-0.70` | `-0.72` | `-0.79` | `+0.02` | `-0.47` | **`+0.19`** | **`+0.76`** | **`+0.54`** |
| **Core LOSERS (`n=1212`, `$32k`)** | `+6.49` | `+1.59` | **`-2.56`** | **`-1.66`** | `-0.70` | **`-0.97`** | `-0.27` | `-0.90` | **`-2.31`** | **`-4.86`** | **`-14.15`** |
| `PHASE = OPEN` (`n=222`, `+5.03¢`) | `+8.32` | `+4.98` | `+1.28` | `+0.37` | `+0.03` | `-0.51` | `+0.69` | `-1.43` | `+0.90` | `+1.96` | `-0.20` |
| `PHASE = ADD` (`n=3854`, `+0.89¢`) | `+2.35` | `-0.48` | **`-2.27`** | **`-1.23`** | `-0.90` | **`-1.00`** | `-0.07` | `-0.35` | `-0.35` | `-0.66` | `-3.06` |
| `PHASE = SL_FLIP` (`n=958`, `-7.73¢`) | **`+11.13`** | **`+6.83`** | `+0.61` | `-0.03` | `-0.15` | `-0.24` | `-0.13` | `-1.28` | `-0.96` | `-0.94` | `-3.41` |
| **On-Chain MAKER (`p≥0.50`, `n=392`, `+3.62¢`)** | `+3.48` | `-0.02` | **`-1.92`** | **`-0.56`** | **`-1.18`** | **`-0.85`** | `+0.01` | **`+1.17`** | `-0.30` | `-0.62` | `-2.44` |
| ↳ **`MAKER + MINT_MATCH` (`n=285`, `+4.36¢`)** | `+3.81` | `-0.01` | **`-1.78`** | `-0.39` | **`-1.26`** | **`-1.05`** | **`+0.24`** | **`+1.59`** | **`+0.13`** | `-0.36` | **`-1.80`** |
| ↳ **`MAKER + SECONDARY` (`n=107`, `+1.23¢`)** | `+2.62` | `-0.06` | **`-2.28`** | `-1.01` | `-0.96` | `-0.31` | **`-0.61`** | `+0.05` | **`-1.43`** | **`-1.32`** | **`-4.17`** |
| **On-Chain TAKER (`n=23`, `$6.9k`, `-13.27¢`)** | **`+12.11`** | **`+10.58`** | **`+3.22`** | **`+1.94`** | `+0.08` | **`+1.42`** | **`+0.90`** | `+0.22` | `-1.65` | `-0.37` | `-4.49` |

*(Note: In the table above, `[t_a → t_b]` denotes `dir · (S[t_b]/S[t_a] - 1)` in bps; `Accel = ret[-3→0] - ret[-6→-3]`.)*

**Three Causal Mechanisms Proved by the Event-Time Curve**:
1. **Maker Fills Are "Setup Impulse → 2-Second Micro-Pullback" Fills (`PROVED`)**:
   - Between `t-15s` and `t-5s`, spot pushes **`+5.40 bps`** in the whale's favor (`sOFI` peaks at **`+0.163`**, `VolX = 1.69×` at `t-10s`), establishing the favorite and prompting the whale to post a resting Best-Bid Maker order.
   - Between `t-5s` and `t-2s` (the exact CLOB match instant), spot dips **`-2.03 bps`** (`-1.18 bp` at `t-3s`, `-0.85 bp` at `t-2s`). Counterparties fade the move into the whale's resting bid!
   - **Mint-Match vs Secondary-Book Separation**: On `MAKER + MINT_MATCH`, the `-2.31 bp` dip at `t-3s..-2s` **immediately snaps back** at `t-1s..0s` (`+0.24, +0.41 bp`, `accel = +1.59 bp`, `t+5s = +0.13 bp`) — classic mean-reverting retail underdog buying! On `MAKER + SECONDARY_BOOK`, spot continues dropping through `t-1s` (`-0.61 bp`), `t+5s` (`-1.43 bp`), and `t+30s` (`-4.17 bp`, **2.3× worse adverse drift**).
2. **Taker Fills Are Pure Momentum Breakouts (`PROVED`)**:
   - On-chain verified Taker fills (`n=23`) show **zero pullback** — spot surges **`+12.11 bps` over `[-15s→0]`**, accelerating right through `t-2s` (`+1.42 bp`) and `t-1s` (`+0.90 bp`) on **`2.05×` volume** and **`1.64×` trade count**. They cross the spread exclusively to chase reversals (`HARD_SL`).
3. **Why Winning Fills Separate From Losing Fills (`PROVED`)**:
   - Before `t-2s`, Winners and Losers look nearly identical (`-0.72 / -0.79 bp` vs `-0.70 / -0.97 bp`). The bifurcation starts at `t-1s..t=0s`: on Winners, `sOFI` turns neutral/positive (`+0.001..+0.025`) and spot stabilizes (`+0.76 bp` at `t+10s`); on Losers, `sOFI` stays aggressively negative (`-0.061, -0.047, -0.039`) and spot collapses **`-14.15 bp` over `[0→+30s]`**.

### 2.2 Order-Flow Imbalance (OFI), Trade-Count Burst & Spot Acceleration Attribution

Testing predictive power on all `5,034` core fills (`p ≥ 0.50`, `$160,184` USDC):

| Feature & Bucket (`n=5,034` core fills) | `n` | USDC | Avg Px | WR | **Realized Edge** | PnL (ROI) | Causal Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Trade-Count Burst `[-3s..0s]` vs 60s baseline** | | | | | | | |
| ↳ **`Quiet (<0.7×)`** | **`2,326`** | **`$71,145`** | `0.782` | **`79.4%`** | **`+1.19¢`** | **`+$1,084.1 (+1.52%)`** | **ONLY positive regime**: uninformed retail flow during calm tape! |
| ↳ `Normal (0.7×–1.5×)` | `1,587` | `$53,398` | `0.783` | `76.6%` | `-1.73¢` | `-$1,182.0 (-2.21%)` | Mixed flow |
| ↳ **`Elevated (1.5×–3.0×)`** | `969` | `$30,113` | `0.803` | `76.0%` | **`-4.33¢`** | **`-$1,624.3 (-5.39%)`** | **Toxic adverse selection during spot activity bursts!** |
| ↳ **`Spike (≥3.0×)`** | `152` | `$5,529` | `0.797` | `75.8%` | **`-3.86¢`** | **`-$268.0 (-4.85%)`** | **Toxic shock fills!** |
| **Spot Move At-Block `[-3s→0s]` (Signed bps)** | | | | | | | |
| ↳ `Sharp Drop Against (<-5 bp)` | `1,312` | `$40,471` | `0.817` | `84.3%` | `+2.64¢` | `+$1,306.1 (+3.23%)` | Deep favorite (`0.82`) oversold bounce fills |
| ↳ **`Mild Drop Against (-5..-1 bp)`** | `1,234` | `$34,098` | `0.773` | **`67.4%`** | **`-9.92¢`** | **`-$4,375.7 (-12.83%)`** | **Worst toxic bleed**: sustained drift against bid without triggering CoM! |
| ↳ `Mild Push Favor (+1..+5 bp)` | `951` | `$28,799` | `0.756` | `76.5%` | `+0.93¢` | `+$352.5 (+1.22%)` | Benign momentum fills |
| ↳ **`Sharp Push Favor (≥+5 bp)`** | `921` | `$36,883` | `0.787` | **`82.4%`** | **`+3.62¢`** | **`+$1,697.6 (+4.60%)`** | Rebound / favorable drift |
| **Binance 1s Signed OFI `[-5s..0s]`** | | | | | | | |
| ↳ `Strong Against (<-0.40)` | `865` | `$27,935` | `0.812` | `78.5%` | **`-2.70¢`** | `-$929.4 (-3.33%)` | Aggressive spot selling against resting bid |
| ↳ `Strong Favor (≥+0.40)` | `944` | `$32,067` | `0.784` | **`80.1%`** | **`+1.70¢`** | **`+$696.8 (+2.17%)`** | Aggressive spot buying supporting resting bid |
| **Binance 1s Signed OFI Pre-Match `[-5s..-2s]`** | | | | | | | |
| ↳ **`Balanced (-0.10..+0.10)`** | `673` | `$21,976` | `0.792` | **`85.0%`** | **`+5.82¢`** | **`+$1,615.3 (+7.35%)`** | **Calm, non-directional tape = highest Maker edge!** |

**Actionable First-Principles Signal**: **Binance 1s Trade-Count Burst (`≥ 1.5×` trailing 60s baseline)** combined with **sustained adverse spot drift (`-1..-5 bp` over 3s) & negative OFI (`<-0.40`)** is a far cleaner toxic-flow detector than single-tick price jumps alone (`+1.52%` ROI in quiet tape vs `-5.39%` in elevated bursts — a **`691 bps` ROI spread**!).

---

## 3. Multi-Exchange Price Feed Discovery & Lead-Lag Analysis

### 3.1 Cross-Exchange 1-Second Lead-Lag Matrix (`n = 5,100` common seconds, `15:45 – 17:10 UTC`)

Computing `corr(FeedA[t], FeedB[t + lag])` (a peak at **positive `lag`** proves `FeedA` **leads** `FeedB`):

| `Feed A` → `Feed B` | `lag -2s` | `lag -1s` | `lag 0s` | **`lag +1s`** | **`lag +2s`** | `lag +3s` | **Lead-Lag Verdict** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Deribit_Perp` → `Bin_USDT` | `+0.033` | **`+0.159`** | `+0.718` | `+0.006` | `+0.011` | `+0.008` | **Binance Spot `BTCUSDT` LEADS Deribit Perp by ~1s!** |
| `Bin_USDT` → `Bin_USDC` | `+0.011` | `+0.004` | `+0.889` | **`+0.080`** | `+0.015` | `+0.017` | **Binance `BTCUSDT` LEADS `BTCUSDC`** |
| `Bin_USDT` → `Bin_FDUSD` | `-0.011` | `+0.037` | `+0.618` | **`+0.206`** | `+0.097` | `+0.062` | **Binance `BTCUSDT` LEADS `BTCFDUSD` by 1–2s** |
| `Bin_USDT` → `Deribit_Idx` | `-0.014` | `+0.008` | `+0.089` | **`+0.451`** | **`+0.666`** | `+0.140` | **Binance `BTCUSDT` LEADS USD Composite Index by ~2.0s!** |
| `Deribit_Perp` → `Deribit_Idx` | `-0.002` | `+0.003` | `+0.183` | `+0.448` | `+0.519` | `+0.096` | Perp also leads composite index by ~2s, but weaker than `Bin_USDT` |

### 3.2 Which Price Feed Drives Whale Execution? (`Feed[t]` → `Whale Signed Flow[t + lag]`)

Cross-correlation between 1-second feed returns and aggregate 1-second signed whale USDC flow (`Up = +USDC`, `Down = -USDC`, `p ≥ 0.50`):

| Feed (`15:45–17:10`, `n=5,100s`) | `lag +1s` | `lag +2s` | **`lag +3s`** *(~CLOB match)* | `lag +4s` | **`lag +5s`** *(~2–3s post-move)* | `lag +7s` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Bin_USDT` (Spot 1s)** | `-0.0079` | `-0.0118` | **`-0.0263`** | `+0.0207` | **`+0.0514`** | `+0.0374` | **Cleanest lead**: negative at `+3s` (passive dip fills) → sharp positive peak at **`+5s`** (requote/chase)! |
| **`Bin_USDC` (Spot 1s)** | `-0.0063` | `-0.0145` | `-0.0125` | `+0.0123` | **`+0.0507`** | `+0.0387` | Virtually identical to `Bin_USDT` (`+0.0507`) |
| `Bin_FDUSD` (Spot 1s) | `+0.0046` | `-0.0122` | `-0.0095` | `+0.0352` | `+0.0456` | `+0.0130` | Noisier, lags `BTCUSDT` |
| `Deribit_Perp` (1s) | `-0.0050` | `-0.0198` | `-0.0103` | `+0.0201` | `+0.0424` | `+0.0350` | Weaker than Binance Spot (`+0.0424` vs `+0.0514`) |
| `Deribit_Idx` (USD Index) | `-0.0289` | `+0.0061` | **`+0.0554`** | `+0.0483` | `+0.0378` | `+0.0324` | Shifted **-2s** (`+3s` instead of `+5s`) purely because the USD index itself lags Binance Spot by 2s! |

*(Full 4.75h `n=17,100s` confirms the exact same bimodal signature: `Bin_USDT` flips from `-0.0206` at `+3s` to `+0.0219..+0.0272` at `+4s..+7s`; raw `Bin_USDT_OFI` is weaker at `+0.0136` at `+6s`.)*

### 3.3 Multi-Exchange Basis & Chainlink `priceToBeat` Anchor Discovery

| Price Spread / Basis (`2026-12-05 12:50 – 17:35 UTC`) | `n` | Mean (bps) | SD (bps) | p10 | **p50** | p90 | Engineering Implication |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Bin BTCUSDC 60s TWAP - Chainlink priceToBeat`** | `75` | **`+2.30`** | **`1.75`** | `-0.18` | **`+2.29`** | `+4.77` | **Tightest Chainlink proxy!** Nearly zero USD basis (`±1.75 bp`). |
| **`Bin BTCUSDT 60s TWAP - Chainlink priceToBeat`** | `75` | **`+13.11`** | **`1.98`** | `+10.53` | **`+13.10`** | `+15.79` | Tight `±1.98 bp` spread; constant USDT discount cancels in `S_t / TWAP_0`. |
| `Bin BTCUSDT Spot(t=0) - Chainlink priceToBeat` | `75` | `+10.04` | **`14.25`** | `-6.92` | `+7.64` | `+28.88` | **7.2× noisier** due to pre-open 60s drift — NEVER use raw `Spot(t=0)`! |
| `Coinbase 1m Close - Chainlink priceToBeat` | `75` | `-2.99` | `13.39` | `-19.65` | `-3.25` | `+16.31` | Matches USD level, noisy without 1s TWAP integration. |
| `Bin BTCUSDT - Coinbase BTC-USD` (1m) | `285` | `+14.57` | — | `+12.62` | `+14.54` | `+16.39` | Stable `+14.5 bp` USDT/USD basis. |
| `Bin BTCUSDC - Coinbase BTC-USD` (1m) | `285` | `+3.78` | — | `+1.66` | `+3.72` | `+6.07` | USDC tracks Coinbase USD within `~3.8 bp`. |
| `Bin Perp BTCUSDT - Bin Spot BTCUSDT` (1m) | `285` | `-4.13` | — | `-5.14` | `-4.09` | `-3.10` | Tight `-4.1 bp` perp backwardation. |
| `Bin BTCFDUSD - Bin BTCUSDT` (1m) | `285` | **`+67.34`** | — | `+60.76` | `+66.74` | `+75.22` | **Massive FDUSD depeg (+67 bps)** — unsafe as unadjusted USD/USDT proxy. |

**Definitive Anchor Proof (When `60s TWAP0` vs `Spot(t=0)` Disagree by `≥ 5 bps`, `p ≥ 0.50`)**:
- **All 3 whales (`n = 362` fills)**: Follow **`60s TWAP0` on `89.0%` (`322/362`) of fills and `95.0%` (`$7,547/$7,946`) of USDC** (`74.8%` WR), vs only `5.0%` following `Spot(t=0)` (`25.0%` WR).
- **BTC 15m (`n = 28`)**: Follow **`60s TWAP0` on `96.4%` (`27/28`) of fills (`85.2%` WR)**; `mo-money` 15m is **`100.0%` (`5/5`, `80.0%` WR)**.

---

## 4. Smoking-Gun Divergence Forensics (`2026-12-05 15:15 – 17:15 UTC` Exact Mirror Windows)

### 4.1 Complete Side-by-Side Scoreboard (Our `macmini` Bot vs `mo-money` / `almach` / `bosona`)

Across the exact `15:14 – 17:15 UTC` `archive_v2` run:
- **BTC 15m (9 settled windows)**: **Our Bot = `-$387.44`** vs **`mo-money = +$573.52`**, **`almach = +$109.87`**, **`bosona = +$303.74`** (**`$961` divergence vs `mo-money`**!).
- **BTC 5m (25 settled windows)**: **Our Bot = `-$197.08`** vs **`mo-money = -$400.42`**, **`almach = -$2,015.13`**, **`bosona = -$1,352.35`**!

| Window (`15m` — All 8 Traded) | Win | **BOT First `t`** | **BOT Shares & Sides** | **BOT `avg(P_bs-P)`** | **BOT PnL** | **`mo` First `t`** | **`mo` Shares & Sides** | **`mo` `avg(P_bs-P)`** | **`mo` PnL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15:15` (`1796483700`) | Up | `25.4s` | `1000` (`Up`) | `+0.051` | `+$109.0` | `68s` | `612` (`Up`) | **`+0.067`** | `+$129.0` |
| `15:30` (`1796484600`) | Dn | `21.7s` | `600` (`Dn`) | `-0.004` | `+$93.0` | `29s` | `2` (`Dn`) | **`+0.026`** | `+$1.0` |
| `15:45` (`1796485500`) | Dn | `17.5s` | `900` (`Up,Dn`) | `+0.011` | `-$66.0` | `157s` | `49` (`Dn`) | **`+0.046`** | `+$13.0` |
| `16:00` (`1796486400`) | Dn | `46.8s` | `500` (`Up`) | `+0.013` | `-$142.0` | `143s` | `496` (`Up,Dn`) | `-0.003` | `+$39.5` |
| `16:15` (`1796487300`) | Up | `29.6s` | `500` (`Up`) | `+0.049` | `+$52.0` | `47s` | `694` (`Up`) | **`+0.054`** | `+$116.8` |
| **`16:30` (`1796488200`)** | **Up** | `61.5s` | `1000` (`Up,Dn`) | `+0.001` | **`-$329.4`** | **`209s`** | `367` (`Up,Dn`) | **`+0.007`** | **`-$3.0`** |
| **`16:45` (`1796489100`)** | **Up** | **`15.3s`** | `500` (`Dn`) | **`-0.028`** | **`-$153.0`** | `37s` | `325` (`Up`) | **`+0.034`** | **`+$166.3`** |
| `17:00` (`1796490000`) | Dn | `22.1s` | `200` (`Dn`) | `-0.008` | `+$49.0` | **`272s`** | `606` (`Dn,Up`) | **`+0.020`** | `+$69.2` |

**The Global Structural Pattern on 15m Jumps Off the Page**:
1. Our bot entered at **median `t = +23.7s`** and immediately maxed `500–1,000 shares` on tiny `±10–18 bp` early noise, paying **negative or zero fair-value edge (`-2.8¢ to +0.1¢`)** because `max_fair_overpay = +0.03` let it chase `best_bid_peg` above `P_twap_bs`.
2. `mo-money` entered at **median `t = +105s`**, stayed tiny (`2–49 shares`) in ambiguous regimes, and achieved a **strictly positive `(P_twap_bs - P_fill)` on 7/8 windows** (globally across all 5,170 fills with `p ≥ 0.45`, whales' median `P_twap_bs - P_fill` is **`+1.3¢` on 5m and `+1.5¢` on 15m**, with `61.8%` of 15m fills priced **at or below** `P_twap_bs`!).

### 4.2 Case #1 (THE SMOKING GUN): `btc-updown-15m-1796489100` (`16:45 – 17:00 UTC`, Winner = `Up`)

- **Settlement**: Chainlink `priceToBeat = $42,829.94` → `finalPrice = $43,295.99` (`+108.81 bps`). Binance USDT `60s TWAP0 = $42,881.59` (`+12.06 bps` USDT/USD basis), `BTCUSDC TWAP0 = $42,828.13` (`-0.42 bps` vs CL!), `Spot(t=0) = $42,820.60` (`-14.22 bps` below `TWAP0`!). 15m realized vol = `28.79 bps/min` (`0.80× IV = 23.03 bps/min`).
- **Outcome**: **Our Bot = `-$153.00`** (`500 Dn @ 0.576` → `SOFT_SL 500 Up @ 0.73`) vs **`mo-money = +$166.28` (`324.7 Up @ 0.488`, `0 Dn`)**, `almach = +$45.17` (`119.9 Up @ 0.623`, `0 Dn`), `bosona = +$22.31` (`47.4 Up @ 0.529`, `0 Dn`). **All three whales bought `0.0` shares of `Down`!**

**Second-by-Second Reconstruction — HOW `mo-money` Knew `Up @ 0.46–0.49` Was `+EV`**:
1. **`t = +10s .. +24s` (Our Bot's Fatal Overpay)**: Spot sits at `$42,826 – $42,869` (`-12.9 bp` climbing to `-2.9 bp` vs `TWAP0`), so `P_twapUp = 0.439 → 0.485` (`P_twapDown = 0.561 → 0.515`). Meanwhile, **Binance 1s OFI is screaming bullish for 14 of 15 consecutive seconds (`+0.59, +0.85, +0.88, +0.63, +0.64, +0.99, +0.98, +0.80, +0.88, +0.72, +0.79`)**!
   - **Our Bot** blindly pegs `Down @ 0.58` at `t=+15.3s` (`-2.0¢` EV vs `P_twapDown = 0.561`) and `Down @ 0.57` at `t=+23.8s` (**`-5.5¢` EV** vs `P_twapDown = 0.515`!), maxing out `500 Down @ 0.576` by `t=+140s` (`avg(P_bs - P) = -2.8¢`).
   - **`mo-money`** buys **ZERO `Down`** because `Down @ 0.57–0.58` is overpriced relative to `P_twapDown` (`< 0` fair edge), whereas **`Up @ 0.46` is discounted relative to `P_twapUp`**!
2. **`t = +30s .. +37s` (Wave 1: `mo-money` Buys `95.2 Up @ 0.46`)**:
   - At `t = +30s`, spot surges to **`$42,904.90` (`+5.4 bp` ABOVE `TWAP0`, `P_twapUp = 0.524`, `OFI = +0.93`, `295 tr/s`)**! `Up` flips to the true favorite (`+6.4¢` above `0.46`).
   - At `t = +35s` (CLOB match for block `t = +37s`), a tiny 5-second pullback to `$42,868.30` (`vsTWAP = -3.1 bp`, **`P_twapUp = 0.484`**, still **`+2.4¢` ABOVE `0.46`!**) brings retail taker `0xa6657a` (`$27.0`) Mint-Matching `Down @ 0.54` (`+1.24¢` taker fee!) against `mo-money`'s resting **`Up @ 0.46` Maker bid**!
3. **`t = +169s .. +188s` (Wave 2: `60.5 Up @ 0.52–0.56`)**: Spot breaks to `$42,969 – $42,994` (`+20.4..+26.3 bp` vs `TWAP0`, `P_twapUp = 0.60–0.63`). `mo-money` scales into `Up @ 0.56 / 0.52 / 0.54` — a **`+3¢ to +7¢` discount below `P_twapUp`**!
4. **`t = +381s` / block `+383s` (Wave 3: `155.0 Up @ 0.46`, on-chain tx `0xf41d4c9f...`)**: After a temporary dip to `-18.6 bp` at `t=+360s`, spot rebounds hard through `t=+370..+381s` (`OFI = +0.89, +0.75, +0.56, +0.72, +0.89`, `179 tr/s`) to **`$42,882.46` (`vsTWAP = +0.2 bp`, `P_twapUp = 0.500`!)**. Yet the Polymarket CLOB still had stale `Down @ 0.54 / Up @ 0.46` — handing `mo-money` **`155.0 Up @ 0.46` (`+4.0¢` pure fair-value mispricing!!)** via 5 Maker Mint-Match fills against `0xa6657a` & `0x6c158caf`!
5. **`t = +722s` (Wave 4: `14.0 Up @ 0.71`, tx `0x99fd4981...`)**: Spot `$42,951` (`P_twapUp = 0.68`) → 60s later BTC explodes `+113 bp` to `$43,435` (`P_twapUp = 1.00`).

**VERDICT on `16:45 15m`**: **NOT** Chainlink/Binance basis (basis was normal `+12.06 bp`), **NOT** Futures lead (Deribit Perp lagged Binance Spot). It was **100% Orderbook-vs-TWAP-BS Fair-Value Mispricing (`Up @ 0.46` when `P_twapUp = 0.484–0.500`, `+2.4¢..+4.0¢` edge, confirmed by `+0.80..+0.93` Binance buyer OFI)** combined with **our bot's fatal `+3¢` `max_fair_overpay` bug** that paid `0.58` for a `0.515–0.561` `Down` token!

### 4.3 Case #2: `btc-updown-15m-1796488200` (`16:30 – 16:45 UTC`, Winner = `Up`)

- **Settlement**: Chainlink `$42,379.02 → $42,829.94` (`+106.40 bps`); `TWAP0 = $42,440.43` (`+14.49 bps` basis).
- **Outcome**: **Our Bot = `-$329.44`** (`2` flips, `1,000` merged shares, `1` Taker `HARD_SL` paying `$5.44` fee) vs **`mo-money = -$3.01`** (`307 Up @ 0.883`, `60 Dn @ 0.650`), `bosona = +$70.01`, `almach = -$168.41`.
- **Exact Divergence Mechanism**:
  1. **`t = +61s..+106s`**: BTC drifted `+18 bp` (`P_twapUp = 0.58`). Our bot **instantly filled `500 Up @ 0.586`** (`avg(P_bs-P) = +0.001`, zero cushion!). **`mo-money` bought `0` shares.**
  2. **`t = +198s..+237s`**: BTC dropped to `-39 bp` (`$42,273`). Our bot stopped out (`500 Dn @ 0.68`) AND **immediately reloaded `500 MORE Dn @ 0.66–0.74`** (`-$133` realized + `500 Dn` trapped at `0.702`!). **`mo-money` only got passively filled on `60 Dn @ 0.65` at `t=+209s` (`[MAK/MINT cp=$21.0 0x94746e]`, `P_twapDn = 0.69`, `+4¢` discount!)** — `8.3×` smaller exposure!
  3. **`t = +511s..+631s`**: BTC reversed back up (`+24 bp → +73 bp`). Our bot **Taker `HARD_SL`'d `500 Up @ 0.68` (`+$5.44` fee)** for another `-$196` (`-$329.44` total) and locked out on `max_flips = 2`. Meanwhile, `mo-money` passively built **`307 Up` (`25 @ 0.66 → 50 @ 0.83 → 44.4 @ 0.91 → 187.6 @ 0.92`, all Maker Mint-Match!)** at `P_twapUp = 0.66 → 0.81 → 0.91 → 0.94`, recovering almost all of its tiny `60-share` `Down` loss to finish at **`-$3.01`**!

### 4.4 Case #3: `btc-updown-5m-1796485800` (`15:50 – 15:55 UTC`, Winner = `Down`)

- **Settlement**: Chainlink `$42,403.43 → $42,146.89` (`-60.50 bps`); `TWAP0 = $42,455.72` (`Spot(t=0) = $42,406.19`, `-11.67 bps` below `TWAP0`).
- **Outcome**: **Our Bot = `-$39.39`** (`2` flips, `1` Taker `HARD_SL`) vs **`mo-money = +$201.53` (`509.8 Dn @ 0.605`, `0 Up`)**, `bosona = +$144.53`, `almach = -$1.77`.
- **Exact Divergence Mechanism**:
  1. **`t = +8s..+13s`**: Both our bot (`25 Dn @ 0.55`, adverse inflight) and `mo-money` (`47.1 Dn @ 0.53`, Maker Mint-Match) start small on `Down` (`vsTWAP = -6.5 bp`).
  2. **`t = +74s..+128s` (The Fatal Flip Trap)**: BTC bounces `+15 bp` above `TWAP0` (`P_twapUp = 0.67`). Our bot **immediately stops out (`25 Up @ 0.69`) AND flips `4×` size into `100 Up @ 0.67`** right at the local high! `mo-money` refuses to panic-flip on a tiny `47-share` (`$25`) position — even catching `67.6 Dn @ 0.26` passively at `t=+128s`.
  3. **`t = +158s..+191s`**: BTC rolls over to `-12..-34 bp` (`P_twapDown = 0.68..0.94`). Our bot **Taker `HARD_SL`'s `100 Dn @ 0.65` (`-$39.39`)** and locks out on `max_flips = 2`, missing the entire `-61 bp` crash. `mo-money` calmly loads **`395 Dn @ 0.62–0.83`** (`100%` Maker Mint-Match against retail buying `Up @ 0.37`!) for **`+$201.53`**!

### 4.5 Cases #4 & #5 (THE CRITICAL REFUTATION CHECK): `16:15 5m` & `16:50 5m`

Examining `btc-updown-5m-1796487300` (`16:15 5m`) and `btc-updown-5m-1796489400` (`16:50 5m`) **refutes any myth that the whales predict late reversals**:
- **`btc-updown-5m-1796487300` (`16:15 5m`, Winner = `Up`, `+66.11 bps`)**:
  - BTC surged `+69 bp` by `t=+90s` (`mo-money` loaded `1,276 Up @ 0.83–0.92`, Maker Mint-Match), then crashed **`-83 bp`** to `-14 bp` at `t=+203s`. `mo-money` **panic-hedged `1,276 Down @ 0.63`** (including an on-chain verified **TRUE TAKER SWEEP `127.0 Down @ 0.63`**, tx `0x244b12f3...`, `OFI = -0.81`!). Then BTC ripped **`+83 bp` back up** in the final 60s (`t=+210..+270s`)! Result: **Our Bot `-$51.0`**, **`mo-money -$511.0`**, **`almach -$114.0`**, **`bosona -$833.7`**!
- **`btc-updown-5m-1796489400` (`16:50 5m`, Winner = `Down`, `-6.49 bps`)**:
  - BTC dropped `-30 bp` (`t=+60s`), ripped `+45 bp` to `+22 bp` above `TWAP0` (`t=+120..+230s`, `mo-money` loaded `831.6 Up @ 0.78–0.90` at `tau = 70s`), then crashed **`-35 bp` in the final 45 seconds (`t=+245..+270s`)** to settle `Down`! Result: **Our Bot `-$13.0`** (our `TP_LOCK` at `t=+172s` merged `100 Dn @ 0.20` flat *before* the crash!), while **`mo-money -$532.6`**, **`almach -$842.7`**, **`bosona -$414.7`**!

---

## 5. First-Principles Synthesis: The Exact Causal Edge Equation & Structural Fixes Needed

Putting all three investigations together, `mo-money / almach / bosona`'s `$1.61M` profit is explained completely by **four non-psychic, purely structural equations**:

$$\text{Expected Edge per Share} = \underbrace{\big(P_{\text{TWAP-BS}} - P_{\text{bid}}\big)}_{\text{+1.3¢ to +1.5¢ median discount}} + \underbrace{\text{Counterparty Flow Alpha}}_{\substack{\text{MID\_FAV Mint-Match: }+9.3\text{¢}\\ \text{HEAVY\_FAV Early-Exit SELL: }+7.5\text{¢}}} + \underbrace{\text{Fee \& Rebate Wedge}}_{\substack{0\text{ bps paid vs }+99.4\text{ bps CP fee}\\ +\text{ daily Maker Rebates}}} - \underbrace{\text{Toxic Burst + Whipsaw Drag}}_{\substack{\text{TradeBurst }\ge 1.5\times:\,-4.3\text{¢}\\ \text{Mid-Fav Sec-Book: }-14.4\text{¢}}}$$

**Five Highest-Leverage Engineering Takeaways (Strictly From First Principles — No Code Modified Here)**:
1. **Eliminate Positive `max_fair_overpay` on `BUILD` Entries (Especially on 15m!)**: Allowing `best_bid_peg` up to `P_twap_bs + 0.03` directly caused our bot's `-2.8¢` negative-EV `Down @ 0.58` entry on `16:45 15m` (`-$153` vs `mo-money +$166`). Require **`P_bid <= P_twap_bs(0.80σ) + 0.00`** (or strict `≥ +0.01` discount on 15m!) — and allow value bids down to `0.45–0.49` **ONLY** when `P_twap_bs - P_bid >= +0.02` and `OFI > 0`!
2. **Add Binance 1s Trade-Count Burst (`≥ 1.5×`) & Sustained-Drift Cancel-on-Move**: Quiet Binance tape (`< 0.7×` baseline trade count) is the **only** positive-EV Maker fill regime (`+1.19¢`, `+$1,084`), while `≥ 1.5×` bursts bleed `-4.26¢` (`-$1,892`) and `-1..-5 bp` 3-second adverse drifts bleed `-9.92¢` (`-$4,376`). Widening/canceling resting bids during Binance 1s trade bursts + negative 3s OFI cuts adverse selection directly.
3. **Use Binance Spot `BTCUSDT` (Speed) + `BTCUSDC` 60s TWAP (Chainlink Anchor)**: Binance Spot `BTCUSDT` leads Deribit Perp by `~1s` and multi-exchange USD indices by `~2s`, while `BTCUSDC` 60s TWAP matches Chainlink `priceToBeat` within **`+2.30 ± 1.75 bps`** (avoid `BTCFDUSD` due to `+67 bp` depeg).
4. **Slow Down 15m Early Inventory Ramp**: On 15m, our bot maxed `500–1,000` shares within `15–60s` (`-$329` on `16:30`, `-$153` on `16:45`), whereas `mo-money` entered at median `t = +105s` and kept initial clips small (`10–60 shares`) until spot cleared `±20 bp` from `TWAP0`. Enforce a **time-scaled inventory cap** on 15m (e.g., max `20%` of cap in first `120s`, `50%` before `300s`, `100%` after `300s`) and widen `min_open_sec` / `add_cooldown_sec` on 15m.
5. **Preserve Asymmetric Match-Type Awareness**: In `MID_FAV (0.50–0.75)`, secondary-book selling into your bid (`-14.43¢`) is toxic while Mint-Match (`+9.34¢`) is gold; in `HEAVY_FAV (≥ 0.75)`, resting on the bid to catch impatient `0.88–0.92` early-exit sellers (`+7.46¢`) is a pure, low-latency carry engine.
