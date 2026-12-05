# Polymarket `mo-money` / `almach` / `bosona` Deep-Mine & `poly-mm` Strategy Alignment Gap Analysis

> **Data Snapshot**: `2026-12-05 14:46 UTC` (13.6-hour fresh live pull)  
> **Primary Datasets**:
> - **18,000 live Polymarket Data API v2 `activity` events** (6,000 each for `mo-money`, `almach`, `bosona`, covering `2026-12-05 01:06 – 14:46 UTC`, including the exact `13:08 – 14:40 UTC` `macmini` paper-run mirror window)
> - **51,097 consecutive 1-second Binance `BTCUSDT` klines** (`00:36 – 14:46 UTC`, full 30m warm-up + mirror rally `$40,862 → $43,911`)
> - **221 Polymarket Gamma market metadata records** (`btc-updown-5m-*` & `btc-updown-15m-*`) including exact `events[0].eventMetadata.priceToBeat`, `finalPrice`, `outcomePrices`, and `resolutionSource`
> - **Codebase Baseline**: `src/poly_mm/{pricing.py, state_machine.py, strategy.py, config.py}`, `config/btc_5m_paper.json`, `config/btc_15m.json`

---

## Executive Summary: Why `poly-mm` Got 0 Fills During the Rally While Competitors Printed Cash

During the exact `2026-12-05 13:05 – 14:40 UTC` mirror window (BTC rallying from `$40,862` to `$43,911`), our paper bot traded only **2/18 BTC 5m windows** and **0/6 BTC 15m windows**. Over the **exact same windows**, `mo-money`, `almach`, and `bosona` participated in **19/19 (100%) BTC 5m windows** (`mo-money`: 673 fills, 98.2% Maker, **`+$1,039.88` / `+6.38%`**, 16/19 winning windows) and **6/6 (100%) BTC 15m windows** (`mo-money`: `+$377.23`, `almach`: `+$187.34`, `bosona`: `+$771.45`).

A literal second-by-second replay of our exact `src/poly_mm/pricing.py` and `src/poly_mm/state_machine.py` on the live 1s BTC stream reveals that **our bot passed all guards on only `9.3%` (5m) / `10.0%` (15m) of active seconds and would have quoted at the competitor fill price on only `2.3%` (33/1,460, 5m) and `1.7%` (4/240, 15m) of their Maker `BUILD` fills**.

Five root causes—four of them structural bugs in our pricing/guard architecture—compounded to freeze the bot completely:

1. **Wrong Settlement Contract Model (Chainlink 60s TWAP, NOT Instantaneous Spot)**: Gamma metadata proves Polymarket BTC 5m/15m Up/Down markets resolve on **`https://data.chain.link/streams/btc-usd-twap-60s-streams`** (60-second TWAP at window end $\ge$ 60-second TWAP at window start). Using raw `Binance spot(t=0)` as `spot_open` and standard spot-expiry $\sigma\sqrt{\tau}$ misses both the open TWAP anchor and the end-of-window TWAP variance reduction ($\tau_{\text{eff}} = \tau - 40\text{s}$ for $\tau \ge 60$, and $\tau^3 / (3 \cdot 60^2)$ inside the final 60s). Switching to **60s TWAP-adjusted BS + Binance 60s TWAP open + 0.80× subsampled 15m vol** cuts pricing MAE **3.34×** (from **`0.1266` → `0.0379`** on 5m, and **`0.0919` → `0.0385`** on 15m).
2. **Hard `fair_cap = P_bs - 0.03` Sits 8¢ Below the CLOB**: Because our naive BS underprices winning favorites by `-5.5¢` to `-9.7¢` (worsened by `EwmaVolEstimator(alpha=0.15)` spiking to `80.5 bps/min` on `>100 bp` moves) and we subtract another `-3.0¢` `maker_entry_edge`, our `fair_cap` sat a median **`-8.0¢` (`p25 = -16.0¢`, `p10 = -26.0¢`) below competitor Maker fills** (`74.2%` blocked by `>= 2¢` below market, `63.6%` by `>= 5¢`). Competitors do **not** bid `P_bs - 0.03`; they peg directly at **CLOB `best_bid_peg`** (where `med(P_twap_bs_0.80 - P_fill) = +0.005`) and rely on FIFO spread capture + Maker rebates + Cancel-on-Move.
3. **`SpotShockMonitor.is_chop()` Blocked 67.6% of a +$3,000 One-Way Rally**: Our 4s/20s dual-EMA with a `0.5 bps` deadband (`$0.21` on `$42k` BTC!) flips $\ge 3$ times per 120s on routine 1s microstructure noise. It disabled quoting on **67.6% (5m) / 66.3% (15m)** of active seconds and **63.5% / 62.9%** of competitor Maker fills—despite having near-zero predictive power for competitor PnL.
4. **`max_open_crosses` (`>= 2` with `1.5 bps` Deadband) Locked Out 60.3% of Active Seconds**: A `1.5 bps` (`$0.63`) deadband around raw `spot(t=0)` counts crossings during the first 10 seconds before `min_open_sec` even finishes, permanently locking out **51.3% (5m) / 65.4% (15m)** of competitor fills. Meanwhile, properly filtered `open_crosses` (with a `5–6 bps` deadband counted after `min_open_sec`) *is* a razor-sharp whipsaw predictor (`0–1` crosses: `+12.19%` ROI; `2–4`: `+2.20%`; `5–9`: `-6.72%`; `≥10`: `-10.68%`).
5. **Over-Restrictive Ceilings & Miscalibrated 15m Triggers**: `entry_max_price = 0.88` blocked `27.8%` of 5m rally fills; `max_pyramid_cents = 0.03` blocked the `+0.03..+0.15` scaling tiers that generated `+$2,591` (+2.1%–+4.8% edge) on 5m and `+$965` (+3.5%–+4.2% edge) on 15m; and `btc_15m.json` copied 5m SL thresholds (`soft_sl_loss = 0.16`, `hard_sl_loss = 0.26`) when empirical 15m SL losses are **+9¢ to +13¢ wider** (`SOFT_SL` p25=`0.288`/p50=`0.423`; `HARD_SL` p25=`0.379`/p50=`0.486`).

Applying our proposed Stage-2 alignment fixes in counterfactual replay lifts mirror-window active quoting time from **`9.3% → 69.3%` (5m)** and **`10.0% → 66.3%` (15m)**, and lifts competitor Maker fill capture from **`2.3% → 53.7%–61.8%` (5m)** and **`1.7% → 65.0%–67.1%` (15m)** while still filtering out the worst multi-cross whipsaw windows.

---

## 1. Mirror-Window Comparison (`2026-12-05 13:05 – 14:40 UTC`)

> **Accounting note**: On Polymarket Data API v2, `REDEEM` events for losing outcomes carry `size > 0` (burned shares) with `usdc_size = 0.0`. Counting strictly `usdc_size` reconciles `Merge + Redeem - Buy` to exact settlement payout (`Winner_Shares - Buy_USDC`) within `$0.08` across all windows.

### 1.1 BTC 5m: 19 Windows (`1796475900..1796481300`, `13:05 – 14:40 UTC`)

| Window (`btc-updown-5m-*`) | UTC | BTC Open | 5m Ret | `Spot0 - Beat` | Win | `mo-money` (fills/ords, Buy, ExactPnL) | `almach` (fills/ords, Buy, ExactPnL) | `bosona` (fills/ords, Buy, ExactPnL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1796475900` | `13:05–13:10` | `41,485.3` | `-87.8 bp` | `+0.8 bp` | Down | `32f/5o` `$650` **`+$105.5`** | `11f/3o` `$565` `-$28.4` | `8f/3o` `$532` `+$54.7` |
| `1796476200` | `13:10–13:15` | `41,121.0` | `+138.7 bp` | `+4.8 bp` | Up | `19f/6o` `$378` **`+$112.7`** | `36f/8o` `$863` `-$6.4` | `16f/7o` `$736` `-$32.0` |
| `1796476500` | `13:15–13:20` | `41,691.2` | `-55.9 bp` | `-1.8 bp` | Down | `41f/8o` `$1,274` **`+$371.7`** | `49f/11o` `$1,218` `+$89.5` | `35f/13o` `$962` `+$122.7` |
| `1796476800` | `13:20–13:25` | `41,458.3` | `+57.4 bp` | `+1.4 bp` | Up | `30f/6o` `$529` **`+$179.6`** | `27f/8o` `$543` `+$152.3` | `62f/11o` `$1,246` `+$385.7` |
| `1796477100` | `13:25–13:30` | `41,696.1` | `+59.8 bp` | `+3.2 bp` | Up | `23f/6o` `$867` **`+$223.8`** | `22f/6o` `$1,001` `+$147.8` | `25f/4o` `$738` `+$85.6` |
| `1796477400` | `13:30–13:35` | `41,945.3` | `-97.5 bp` | `+28.7 bp` | Down | `23f/8o` `$493` `+$54.1` | `33f/9o` `$1,806` `-$354.7` | `23f/8o` `$429` `+$123.9` |
| `1796477700` | `13:35–13:40` | `41,536.5` | `+100.0 bp` | `+1.4 bp` | Up | `23f/7o` `$693` `+$47.1` | `17f/7o` `$412` `+$9.8` | `24f/10o` `$1,291` `-$163.9` |
| `1796478000` | `13:40–13:45` | `41,951.8` | `+88.3 bp` | `-10.8 bp` | Up | `39f/15o` `$987` **`+$174.5`** | `12f/7o` `$206` `+$34.0` | `9f/4o` `$101` `-$100.5` |
| `1796478300` | `13:45–13:50` | `42,322.2` | `-60.6 bp` | `+39.5 bp` | Down | `38f/9o` `$716` `+$33.7` | `58f/14o` `$1,676` `-$181.6` | `17f/9o` `$1,099` `-$112.9` |
| `1796478600` | `13:50–13:55` | `42,065.8` | `+23.7 bp` | `+2.0 bp` | Up | `34f/9o` `$1,528` `-$382.6` | `39f/15o` `$659` `-$143.3` | `57f/16o` `$1,315` `-$426.2` |
| `1796478900` | `13:55–14:00` | `42,165.4` | `+21.9 bp` | `-1.8 bp` | Up | `45f/8o` `$944` **`+$113.7`** | `30f/4o` `$726` `+$90.9` | `46f/8o` `$769` `+$55.9` |
| `1796479200` | `14:00–14:05` | `42,257.6` | `+57.2 bp` | `+6.9 bp` | Up | `11f/5o` `$225` `+$48.6` | `14f/7o` `$412` `+$112.2` | `13f/5o` `$213` `+$31.7` |
| `1796479500` | `14:05–14:10` | `42,499.4` | `+139.5 bp` | `+19.4 bp` | Up | `19f/4o` `$320` `+$84.5` | `18f/3o` `$180` `+$30.3` | `16f/4o` `$655` `+$61.2` |
| `1796479800` | `14:10–14:15` | `43,092.4` | `-4.3 bp` | `+48.3 bp` | Up | `24f/7o` `$897` **`+$239.7`** | `47f/9o` `$1,041` **`+$378.4`** | `63f/7o` `$1,004` **`+$237.3`** |
| `1796480100` | `14:15–14:20` | `43,073.7` | `+74.1 bp` | `+11.7 bp` | Up | `18f/3o` `$377` `+$55.5` | `35f/11o` `$1,091` `+$24.5` | `55f/22o` `$1,694` `-$16.4` |
| `1796480400` | `14:20–14:25` | `43,393.0` | `+56.4 bp` | `+9.0 bp` | Up | `32f/7o` `$552` **`+$138.3`** | `24f/9o` `$865` `+$4.0` | `26f/10o` `$1,298` `-$185.1` |
| `1796480700` | `14:25–14:30` | `43,637.9` | `-14.4 bp` | `+15.8 bp` | Down | `117f/20o` `$2,535` `-$665.1` | `79f/19o` `$3,383` `-$1,007.7` | `47f/16o` `$975` `-$264.6` |
| `1796481000` | `14:30–14:35` | `43,575.2` | `-70.2 bp` | `+21.6 bp` | Down | `71f/15o` `$1,957` `-$6.7` | `22f/7o` `$394` `+$80.8` | `15f/8o` `$893` `+$248.7` |
| `1796481300` | `14:35–14:40` | `43,269.5` | `-79.7 bp` | `-17.0 bp` | Down | `34f/10o` `$374` **`+$111.3`** | `13f/5o` `$677` `+$36.3` | `11f/4o` `$117` `+$38.8` |

> **Spot-vs-TWAP highlight on `1796479800` (`14:10–14:15`)**: Binance 5m spot return was **`-4.3 bp`** (slightly red), yet Polymarket resolved **`Up`** and all three traders made `+$237` to `+$378` buying `Up`—because `Spot0 - priceToBeat` was **`+48.3 bp`** (the prior minute's surge left Chainlink's 60s TWAP `priceToBeat` far below instantaneous `spot(t=0)`!). Any bot anchored to raw `Binance spot(t=0)` was pricing the **wrong side** for the entire window.

#### Mirror-Window Totals (BTC 5m & BTC 15m)

| Cohort | Trader | Participated | Fills (Maker%) | Logical Orders | Buy USDC | Merge USDC | Redeem USDC | Cash PnL (`M+R-B`) | Exact PnL | ROI | Win Windows |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC 5m (19w, `13:05–14:40`)** | `mo-money` | **19/19** | `673` (`98.2%`) | `158` | `$16,296.1` | `$5,219.1` | `$12,116.9` | `+$1,039.87` | **`+$1,039.88`** | **`+6.38%`** | **16/19** |
| | `almach` | **19/19** | `586` (`97.1%`) | `162` | `$17,714.4` | `$6,038.4` | `$11,144.7` | `-$531.37` | `-$531.29` | `-3.00%` | 13/19 |
| | `bosona` | **19/19** | `568` (`97.2%`) | `169` | `$16,066.0` | `$5,830.7` | `$10,380.1` | `+$144.89` | `+$144.89` | `+0.90%` | 11/19 |
| **BTC 5m (18w, `13:10–14:40`)** | `mo-money` | **18/18** | `641` (`98.3%`) | `153` | `$15,646.6` | `$5,118.0` | `$11,463.0` | `+$934.35` | **`+$934.35`** | **`+5.97%`** | **15/18** |
| | `almach` | **18/18** | `575` (`97.0%`) | `159` | `$17,149.8` | `$5,951.3` | `$10,695.5` | `-$502.96` | `-$502.88` | `-2.93%` | 13/18 |
| | `bosona` | **18/18** | `560` (`97.1%`) | `166` | `$15,533.9` | `$5,830.7` | `$9,793.3` | `+$90.16` | `+$90.17` | `+0.58%` | 10/18 |
| **BTC 15m (6w, `13:00–14:30`)** | `mo-money` | **6/6** | `129` (`93.0%`) | `66` | `$5,767.1` | `$1,091.3` | `$5,053.0` | `+$377.23` | **`+$377.23`** | **`+6.54%`** | 4/6 |
| | `almach` | **6/6** | `136` (`95.6%`) | `61` | `$6,386.4` | `$1,487.4` | `$5,086.4` | `+$187.34` | `+$187.34` | `+2.93%` | 3/6 |
| | `bosona` | **6/6** | `106` (`100.0%`) | `49` | `$3,326.5` | `$1,497.9` | `$2,600.1` | `+$771.45` | **`+$771.45`** | **`+23.19%`** | 5/6 |
| **Our `macmini` paper bot** | `poly-mm` 5m / 15m | **2/18** / **0/6** | — | — | — | — | — | — | — | — | — |

### 1.2 BTC 15m Per-Window Detail (`1796475600..1796480100`)

| Window (`btc-updown-15m-*`) | UTC | BTC Open | 15m Ret | `Spot0 - Beat` | Win | `mo-money` | `almach` | `bosona` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1796475600` | `13:00–13:15` | `41,320.3` | `+89.8 bp` | `-6.9 bp` | Up | `42f/26o` `$1,940` `-$381.0` | `40f/23o` `$1,882` `-$227.9` | `9f/5o` `$413` `+$375.3` |
| `1796476500` | `13:15–13:30` | `41,691.2` | `+60.9 bp` | `-1.8 bp` | Up | `16f/7o` `$630` `+$139.0` | `20f/11o` `$594` `-$115.3` | `10f/8o` `$375` `-$141.0` |
| `1796477400` | `13:30–13:45` | `41,945.3` | `+89.8 bp` | `+28.7 bp` | Up | `19f/9o` `$1,146` `-$244.7` | `34f/14o` `$1,030` `-$259.9` | `17f/10o` `$513` `+$105.4` |
| `1796478300` | `13:45–14:00` | `42,322.2` | `-15.3 bp` | `+39.5 bp` | Up | `24f/10o` `$804` `+$305.6` | `27f/7o` `$1,091` `+$151.4` | `40f/14o` `$1,010` `+$33.3` |
| `1796479200` | `14:00–14:15` | `42,257.6` | `+193.1 bp` | `+6.9 bp` | Up | `12f/9o` `$489` `+$187.6` | `10f/2o` `$846` `+$337.7` | `12f/6o` `$486` `+$210.2` |
| `1796480100` | `14:15–14:30` | `43,073.7` | `+116.4 bp` | `+11.7 bp` | Up | `16f/5o` `$758` `+$370.8` | `5f/4o` `$944` `+$301.3` | `18f/6o` `$530` `+$188.3` |

### 1.3 Literal Replay of `poly-mm` Guards on the Mirror Window: Why We Got 0 Fills

Replaying the exact `EwmaVolEstimator`, `SpotShockMonitor`, and `WindowStateMachine` guards from `src/poly_mm/pricing.py` & `src/poly_mm/state_machine.py` across every active second (`t_rel ∈ [min_open, max_entry]`) and at every competitor Maker `BUILD` fill (`p >= 0.50`, evaluated at `ts - 2s` to adjust for Polygon block lag):

| Blocker / Metric | Mirror BTC 5m (`n=4,655` active sec / `n=1,460` comp fills) | Mirror BTC 15m (`n=4,680` active sec / `n=240` comp fills) | Exact Code Source |
| :--- | :---: | :---: | :--- |
| **Active seconds passing ALL guards** | **`9.3%` (`434 / 4,655`)** | **`10.0%` (`468 / 4,680`)** | `state_machine.py:477–556` |
| **Competitor Maker fills we would quote at fill price** | **`2.3%` (`33 / 1,460`)** | **`1.7%` (`4 / 240`)** | `state_machine.py:543–555` |
| Blocker #1: `fair_cap` sits `≥ 2¢` below fill price | **`74.2%` (`1,083`)** | **`59.2%` (`142`)** | `target_px = min(best_bid_peg, floor(p_fair - edge))` |
| Blocker #1b: `fair_cap` sits `≥ 5¢` below fill price | **`63.6%` (`928`)** | **`48.8%` (`117`)** | `p_fair` underpriced + `-3¢/-2¢` edge |
| Blocker #2: `chop_filter` (`ema_flips >= 3` in 120s) | **`67.6%` sec / `63.5%` fills** | **`66.3%` sec / `62.9%` fills** | `pricing.py:155–159, 288–290` (`4s/20s, 0.5bp`) |
| Blocker #3: `max_open_crosses` (`>= 2` / `>= 3`) | **`60.3%` sec / `51.3%` fills** | **`55.6%` sec / `65.4%` fills** | `pricing.py:154, 239–251` (`1.5bp`, starts at `t=0`) |
| Blocker #4: `side_book.bid > entry_max_price` (`0.88`/`0.90`) | **`27.8%` (`406`)** | `4.2%` (`10`) | `state_machine.py:549` |
| Blocker #5: `p_fair < min_fair_prob` (`0.57`/`0.56`) | `19.1%` (`279`) | `14.2%` (`34`) | `state_machine.py:532` |
| Blocker #6: Wrong side vs BS (open basis mismatch) | `7.9%` (`115`) | `5.0%` (`12`) | `spot_open = spot(t=0)` vs 60s TWAP |
| **Median `fair_cap(EWMA) - P_fill`** | **`-0.080` (`p25=-0.160`, `p10=-0.260`)** | **`-0.040` (`p25=-0.130`, `p10=-0.190`)** | Unfillable resting bid 4–26¢ behind top-of-book |

---

## 2. Exact Entry Pricing & Fair-Value Formula Reverse Engineering

### 2.1 Discovery #1: Polymarket Resolves on Chainlink 60s TWAP + Constant `+15.5 bps` USDT/USD Basis

Every Gamma record for `btc-updown-5m-*` and `btc-updown-15m-*` specifies:
> *"This market will resolve to 'Up' if the 60-second time-weighted average price (TWAP) of Bitcoin, generated by Chainlink (`btc-usd-twap-60s-streams`), at the end of the specified time range is greater than or equal to the 60-second TWAP at the beginning of that range."*

Comparing `events[0].eventMetadata.priceToBeat` against Binance `BTCUSDT` at window open (`t = ws`) across all 220 markets:

| Open-Price Basis (`bps`) | Market | `n` | Mean | p10 | p25 | **p50** | p75 | p90 | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Binance spot(t=0) - priceToBeat` | BTC 5m | 164 | `+13.12` | `-2.74` | `+4.08` | `+13.96` | `+21.93` | `+31.19` | Huge `±18 bp` noise from pre-open 60s drift |
| **`Binance 60s TWAP(t=0) - priceToBeat`** | BTC 5m | 164 | **`+15.46`** | `+11.86` | `+13.87` | **`+15.83`** | `+17.22` | `+18.81` | **Tight `±2.5 bp` dispersion!** Pure USDT/USD basis |
| `Binance spot(t=0) - priceToBeat` | BTC 15m | 56 | `+13.52` | `-0.37` | `+7.23` | `+15.34` | `+22.04` | `+31.19` | Same pre-open 60s drift error |
| **`Binance 60s TWAP(t=0) - priceToBeat`** | BTC 15m | 56 | **`+15.45`** | `+12.68` | `+13.90` | **`+16.00`** | `+17.22` | `+18.43` | Identical constant `+15.5 bp` USDT/USD basis |

**Crucial takeaway**: Because both `spot_t` (Binance `BTCUSDT`) and `K_twap = Binance 60s TWAP(t=0)` share the exact same `+15.5 bps` USDT/USD basis, **`log(spot_t / K_twap)` cancels the currency basis automatically** while matching Chainlink's 60s TWAP anchor within `±2.5 bps`—requiring **zero** external Chainlink feed! (If Chainlink `priceToBeat` is ever read directly from Gamma, it *must* be adjusted by the live Binance/Chainlink basis or compared against a USD feed, never directly against raw `BTCUSDT`.)

### 2.2 Discovery #2: 60s TWAP End-of-Window Variance Reduction (`TWAP-BS`)

Because settlement averages price over the final `W = 60s` (`[T - 60, T]`) rather than evaluating spot at `T`, a Brownian motion with volatility $\sigma_{1s}$ has strictly lower settlement variance:
- **When $\tau \ge 60\text{s}$**:
  $$\tau_{\text{eff}} = \tau - \frac{2}{3} W = \tau - 40, \qquad d_2 = \frac{\ln(S_t / K_{\text{twap}}) - \frac{1}{2}\sigma_{1s}^2 \tau_{\text{eff}}}{\sigma_{1s}\sqrt{\tau_{\text{eff}}}}$$
- **When $0 < \tau < 60\text{s}$** (the first $60 - \tau$ seconds of the final TWAP are already realized!):
  $$E[\text{TWAP}_{60}(T) \mid \mathcal{F}_t] = \frac{\sum_{s=T-60}^{t} S_s + \tau \cdot S_t}{60}, \qquad \tau_{\text{eff}} = \frac{\tau^3}{3 \cdot 60^2}, \qquad z = \frac{\ln\!\big(E[\text{TWAP}_{60}(T)] / K_{\text{twap}}\big)}{\sigma_{1s}\sqrt{\tau_{\text{eff}}}}$$

### 2.3 Full 13-Hour Pricing Model Shootout (1,827 BTC 5m & 498 BTC 15m Maker `BUILD` Logical Orders)

| Pricing Model (`P_model - P_fill`) | BTC 5m MAE | 5m `|d|≤2.5¢` | 5m `P_bs<P_fill` | 5m Median | BTC 15m MAE | 15m `|d|≤2.5¢` | 15m Median |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Current `poly-mm`**: `EWMA(0.15/0.12) + BinSpotOpen` (Naive BS) | `0.1266` | — | `67.3%` | `-0.055` | `0.0919` | — | `-0.028` |
| Naive BS: `1s-vol(15m) + BinSpotOpen` | `0.1174` | `19.7%` | `81.1%` | `-0.075` | `0.0726` | `27.3%` | `-0.039` |
| Naive BS: `1s-vol(15m) + Bin60sTWAP` | `0.0711` | `28.1%` | `82.4%` | `-0.045` | `0.0426` | `45.2%` | `-0.023` |
| `TWAP-BS`: `15s-vol(15m) + Bin60sTWAP` | `0.0477` | `41.9%` | `65.0%` | `-0.017` | `0.0369` | `45.2%` | `-0.011` |
| `TWAP-BS`: `15s-vol(5m) + Bin60sTWAP` | `0.0453` | `44.7%` | `57.7%` | `-0.008` | `0.0424` | `39.6%` | `-0.008` |
| **`TWAP-BS`: `0.80 × 15s-vol(15m) + Bin60sTWAP`** *(mirror)* | **`0.0379`** | — | — | **`+0.005`** | **`0.0385`** | — | **`+0.015`** |

### 2.4 Verification of the Strong-Move `EwmaVolEstimator` Blow-Up Hypothesis

**Hypothesis confirmed quantitatively.** With `alpha = 0.15` on 1s returns (`half-life = 4.6s`), `EwmaVolEstimator` tracks routine vol slightly low (`p50 = 20.0` vs `23.5 bps/min`) but **explodes during strong directional impulses** (`p90 = 78.4 bps/min` on 15m fills vs `54.1` for 30m rolling):

| Signed Spot Move (`ret_beat_bp`) | 5m `n` | 5m `medP` | Our `EWMA_v` | `R15_v` | `d_EWMA_bin` | `d_R15_beat` | 15m `n` | 15m `EWMA_v` | 15m `R15_v` | 15m `d_EWMA_bin` | 15m `d_R30_beat` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10..25 bp` | 358 | `0.730` | `22.7` | `29.3` | `-0.033` | `-0.106` | 48 | `19.5` | `20.5` | `-0.027` | `-0.060` |
| `25..50 bp` | 505 | `0.790` | `23.9` | `29.9` | `-0.046` | `+0.002` | 133 | `23.3` | `27.1` | `-0.025` | `-0.067` |
| **`50..100 bp`** | 324 | `0.860` | `38.5` | `36.2` | **`-0.084`** | `-0.005` | 214 | `30.7` | `31.9` | `-0.015` | `-0.012` |
| **`>100 bp`** | 33 | `0.940` | **`58.7`** | `34.7` | **`-0.182`** | `+0.009` | 69 | **`80.5`** | `51.4` | **`-0.097`** | `-0.007` |

When BTC surges `>100 bp`, `EwmaVolEstimator` inflates $\sigma_{1m}$ to **`58.7–80.5 bps/min`** (`1.6–1.7×` 15m realized vol), yanking `P_bs` **`-9.7¢` to `-18.2¢` below market**—and after subtracting our `-3¢` edge, our bid lands **`13–21¢` below the top of book**.

### 2.5 Calibration Proof: Market CLOB Beats Zero-Drift BS—Competitors Quote *AT* Best Bid

Back-solving implied volatility from `P_fill` confirms Polymarket CLOB trades at median **`0.80–0.82×` 15m realized vol** (`27.0` vs `32.7 bps/min` on 5m; `30.9` vs `31.4` on 15m). Even more decisively, look at **realized settlement Win Rate** by `(P_twap_bs - P_fill)` bucket on BTC 5m (`n = 1,827`) and BTC 15m (`n = 498`):

| `P_twap_bs - P_fill` Bucket | 5m `n` | 5m `AvgP_fill` | 5m `AvgP_bs` | **5m WinRate** | **5m Edge** | **5m PnL** | 15m `n` | 15m `AvgP_fill` | **15m WinRate** | **15m Edge** | **15m PnL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`< -0.05`** (`P_fill` > BS+5¢) | 445 | `0.803` | `0.699` | **`85.6%`** | **`+5.26%`** | **`+$2,987.9`** | 93 | `0.812` | **`83.0%`** | **`+1.77%`** | `+$161.5` |
| `-0.05 .. -0.02` | 411 | `0.789` | `0.755` | `78.2%` | `-0.69%` | `-$334.0` | 103 | `0.812` | **`85.8%`** | **`+4.58%`** | **`+$622.9`** |
| `-0.02 .. 0.00` | 332 | `0.770` | `0.759` | `77.1%` | `+0.15%` | `+$59.6` | 110 | `0.763` | `72.9%` | `-3.42%` | `-$494.1` |
| **`0.00 .. +0.02`** | 318 | `0.772` | `0.782` | **`81.6%`** | **`+4.36%`** | **`+$2,325.9`** | 79 | `0.765` | **`79.5%`** | **`+2.94%`** | `+$230.9` |
| `+0.02 .. +0.05` | 181 | `0.731` | `0.764` | `72.4%` | `-0.71%` | `-$201.3` | 88 | `0.766` | `71.3%` | `-5.22%` | `-$581.4` |
| **`> +0.05`** | 140 | `0.744` | `0.827` | **`83.1%`** | **`+8.68%`** | **`+$1,880.4`** | 25 | `0.717` | **`94.7%`** | **`+23.07%`** | **`+$880.7`** |

**Definitive Answer to Q2**: `mo-money` / `almach` / `bosona` are **NOT** pricing at `P_bs - 0.03`. Even when `P_fill` is `> 5¢` *above* zero-drift `P_twap_bs` (`0.803` vs `0.699`), realized win rate is **`85.6%` (`+5.26%` positive edge, `+$2,988` profit)**—proving that backward-looking realized vol over-penalizes momentum moves and that **Polymarket CLOB's best bid is better calibrated than pure zero-drift BS**. Competitors quote **directly on CLOB `best_bid_peg`** (for FIFO priority + spread + Maker rebates), using a **TWAP-BS sanity ceiling** (`best_bid_peg <= P_twap_bs(0.80*σ) + cushion`, or a blended `0.65 * P_clob_mid + 0.35 * P_twap_bs`) plus fast `Cancel-on-Move` to avoid toxic adverse selection.

---

## 3. Intra-Window Scaling, Inventory, Re-Entry & Flip Mechanics (152 BTC 5m + 50 BTC 15m Settled Windows)

### 3.1 `BUILD_OPEN` Distribution

| Metric | BTC 5m (`n=456`) | BTC 15m (`n=150`) | Current `poly-mm` (`5m` / `15m`) | Gap |
| :--- | :---: | :---: | :---: | :--- |
| Maker % / Win Rate | `97.4%` / `56.6%` | `98.0%` / `53.3%` | `100%` Maker | Aligned |
| `t_rel` (sec) | `p10=2, p25=8, p50=23, p75=52, p90=85` | `p10=5, p25=13, p50=79, p75=203, p90=391` | `min_open = 10s / 30s` | Slightly late vs `p25` (`8s / 13s`); `8s / 15s` fits better |
| `t_rel / T` (%) | `p25=2.7%, p50=7.7%, p90=28.3%` | `p25=1.4%, p50=8.8%, p90=43.4%` | `3.3% / 3.3%` | Good dimensionless scaling |
| `fill_price` (all / fav-only) | `p25=0.50, p50=0.59, p75=0.69` (`fav: p50=0.67, p90=0.90`) | `p25=0.41, p50=0.53, p75=0.65` (`fav: p50=0.68, p90=0.89`) | `[0.54, 0.88]` / `[0.54, 0.90]` | `0.88` upper cap cuts off `p90` rally entries; raise to **`0.92`** |
| `spot_ret_twap` (bps) | `p25=+1.0, p50=+10.0, p75=+23.5, p90=+40.2` | `p25=-11.7, p50=+8.8, p75=+36.1, p90=+63.0` | `min_fair_prob = 0.57 / 0.56` | Lower `min_fair_prob` to **`0.53`–`0.54`** on `TWAP-BS` |
| `z_score` (`TWAP-BS`) | `p25=+0.03, p50=+0.21, p75=+0.47, p90=+0.79` | `p25=-0.19, p50=+0.09, p75=+0.35, p90=+0.76` | Equivalent `z >= 0.18` | Aligned once `TWAP-BS` is used |

### 3.2 `BUILD_ADD` Scaling Curve & Pyramid Guard Re-Evaluation (`p >= 0.50, dom_vwap >= 0.45`)

| `P_add - dom_vwap` Bucket | 5m All3 `n` | 5m All3 WR | **5m All3 Edge** | **5m All3 PnL** | `mo-money` 5m Edge / PnL | 15m All3 `n` | **15m All3 Edge** | **15m All3 PnL** | `mo-money` 15m Edge / PnL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `< -0.03` (avg down) | 204 | `65.9%` | `-0.13%` | `-$26.5` | `+0.24%` / `+$17.8` | 46 | `+4.91%` | `+$341.8` | `-4.55%` / `-$48.7` |
| `-0.03 .. 0.00` | 169 | `71.3%` | `-2.34%` | `-$470.8` | `+4.68%` / `+$368.6` | 51 | `-3.42%` | `-$250.9` | `+5.37%` / `+$196.9` |
| **`0.00 .. +0.03`** | 188 | `83.8%` | **`+8.42%`** | **`+$2,170.3`** | **`+14.81%`** / `+$893.9` | 68 | **`+3.45%`** | `+$329.4` | **`+6.33%`** / `+$248.5` |
| **`+0.03 .. +0.08`** | 254 | `84.7%` | **`+4.78%`** | **`+$1,842.7`** | **`+4.75%`** / `+$662.7` | 106 | **`+3.52%`** | **`+$480.3`** | **`+8.22%`** / `+$539.7` |
| **`+0.08 .. +0.15`** | 265 | `84.6%` | **`+2.09%`** | **`+$748.4`** | **`+2.35%`** / `+$327.6` | 72 | **`+4.20%`** | **`+$485.0`** | **`+6.01%`** / `+$289.4` |
| `> +0.15` (late chase) | 269 | `89.3%` | `+1.03%` | `+$463.2` | `+6.26%` / `+$884.4` | 38 | `-0.51%` | `-$21.0` | `+13.13%` / `+$301.7` |

- **Add cadence (`dt_gap`)**: BTC 5m `p25=6s, p50=15s, p75=34s`; BTC 15m `p25=9s, p50=27s, p75=100s`. Our `add_cooldown_sec = 6.0 / 8.0` matches `p25` cleanly.
- **Pyramid Guard bug**: Our current `max_pyramid_cents = 0.03` (5m) and `0.04` (15m) **blocked the `+0.03 .. +0.15` scaling tiers**—which delivered **`+$2,591`** on 5m (`+$990` on `mo-money`) and **`+$965`** on 15m (`+$829` on `mo-money`) with **82%–85% win rate**! Why did the earlier baseline report show negative `add_higher`? Because that earlier split lumped in `>0.90` late-chasing and unmerged flips, whereas in trending regimes scaling up from `0.62 → 0.72 → 0.80` is **core momentum compounding**. Raise `max_pyramid_cents` to **`0.12`** (5m) and **`0.15`** (15m), gated by `target_px <= entry_max_price (0.92)` and `TWAP-BS` ceiling!

### 3.3 Post-`TP_LOCK` + Flat Re-Entry Mechanics

Across clean flat `TP_LOCK` episodes (`dom_vwap >= 0.45, opp_p <= 0.40, |net_after| <= 5`):
- **BTC 5m (`83` flat TP episodes)**:
  - **Clean favorite-side re-entries (`p >= 0.50`)**: **`19 / 83 (22.9%)`**, **100% same direction** (`19/19`), `med_p = 0.960`, `med_tau = 89s`, `WR = 89.5%`, **Net PnL = `-$235.2`** (negative EV! Buying `0.96` with `89.5%` win rate loses `-6.5%` on the 2 tail-reversal crashes).
  - **Dust/overshoot fills (`p < 0.50`)**: `25 / 83 (30.1%)`, `med_p = 0.030`, `WR = 0.0%`, **Net PnL = `-$376.4`** (excess resting TP bid on the `0.03` loser side overshooting `net=0`!).
- **BTC 15m (`21` flat TP episodes)**:
  - **Clean favorite-side re-entries (`p >= 0.50`)**: **`4 / 21 (19.0%)`**, `100%` same direction, `med_p = 0.860`, `med_tau = 302s`, `WR = 100%`, PnL `+$29.1`.

**Actionable rule for `poly-mm`**:
1. **Strictly cap `TP_LOCK` order size to exact `net_qty`** (our code already passes `size=net_qty`, eliminating the `-$376` dust overshoot leak!).
2. **Add a `post_tp_lockout` guard (or strict `entry_max_price = 0.92` ceiling)**: after a completed `TP_LOCK` returns `|net| <= dust_shares`, **do NOT re-enter at `p > 0.88–0.92`** (or disable post-TP re-entry on 5m entirely via `max_tp_cycles = 1`, since 5m post-TP re-entries lost `-$235` at `med_p = 0.96`). On 15m, allow a second cycle only if `tau >= 240s` and `p <= 0.85`.

### 3.4 Post-SL Flip vs Stay-Flat Mechanics

Across all SL episodes (`276` on 5m, `75` on 15m):
- **BTC 5m**: Stay flat `6.9%` (`19`), Re-enter same `10.9%` (`30`), **Flip opposite `82.2%` (`227`, of which `106` are direct single-order overshoots)**.
  - Opposite flips achieved **`75.3%` Win Rate (`171/227`)** and **`+$2,024.5` total PnL**!
  - **What separates winning flips from whipsaw losses?**
    - **Winning flips (`n=171`)**: `med_opp_p = 0.710`, `med_open_crosses = 4.0`, `med_tau = 151s`.
    - **Losing flips (`n=56`)**: `med_opp_p = 0.616` (**-9.4¢ weaker conviction!**), `med_open_crosses = 6.0` (**choppier market!**), `med_tau = 166s`.
- **BTC 15m**: Stay flat `18.7%` (`14`), Re-enter same `8.0%` (`6`), **Flip opposite `73.3%` (`55`, `36` direct overshoots)**: `72.7%` WR (`40/55`), `+$132.1` PnL (`Winning`: `med_opp_p=0.800, med_open_crosses=5.0, med_tau=470s` vs `Losing`: `med_opp_p=0.770, med_open_crosses=7.0, med_tau=616s`).

**Actionable rule**: Keep `max_flips = 1` (allow **one** post-SL reversal flip, block 2nd+ whipsaw flips!), AND require **higher conviction after 1 flip** (`flips >= 1` requires `p_fair >= 0.68` and `open_crosses < max_open_crosses`). Currently `state_machine.py:490` has `if self.flips >= self.params.max_flips` with `max_flips = 1`, which **blocks ALL post-SL flips (`0` flips allowed after 1st SL!)** because `on_fill()` increments `self.flips += 1` when the 1st SL flattens to `net = 0`! Fix `max_flips` semantics (or set `max_flips = 2` so 1 reversal entry is allowed, while a 2nd SL stops trading for the window).

### 3.5 Why `open_crosses` Works and `dual-EMA chop` Fails

| Filter Metric (Full 13h, All 3 Traders) | BTC 5m Windows (`n`) | 5m Win% | 5m Buy USDC | **5m Exact PnL (ROI)** | BTC 15m Windows (`n`) | 15m Win% | **15m Exact PnL (ROI)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `open_crosses: 0–1` | 156 | `71.8%` | `$101,669` | **`+$12,391.9 (+12.19%)`** | 45 | `53.3%` | `-$246.1 (-1.03%)` |
| `open_crosses: 2–4` | 144 | `63.2%` | `$70,086` | **`+$1,544.7 (+2.20%)`** | 33 | `63.6%` | **`+$2,863.8 (+15.08%)`** |
| `open_crosses: 5–9` | 102 | `46.1%` | `$97,711` | **`-$6,570.2 (-6.72%)`** | 42 | `33.3%` | **`-$2,450.1 (-8.59%)`** |
| `open_crosses: ≥10` | 54 | `63.0%` | `$46,161` | **`-$4,930.0 (-10.68%)`** | 30 | `60.0%` | `+$2,339.1 (+11.09%)` |
| `chop_frac < 0.25` | 27 | `66.7%` | `$19,845` | `+$1,945.1 (+9.80%)` | 0 | — | — |
| `chop_frac 0.25–0.50` | 117 | `59.0%` | `$74,318` | `+$435.3 (+0.59%)` | 39 | `53.8%` | `+$4,335.7 (+17.93%)` |
| `chop_frac 0.50–0.75` | 144 | `61.1%` | `$88,503` | **`+$2,833.5 (+3.20%)`** | 81 | `45.7%` | `-$3,079.1 (-6.52%)` |
| `chop_frac ≥ 0.75` | 168 | `64.9%` | `$132,961` | `-$2,777.5 (-2.09%)` | 30 | `63.3%` | **`+$1,250.1 (+5.96%)`** |

`open_crosses` is monotonically predictive on 5m (`+12.2% → +2.2% → -6.7% → -10.7%`), whereas our `4s/20s 0.5bp` dual-EMA chop filter is pure noise that killed 67.6% of the rally. Disable `chop_filter_enabled = false` by default (or widen `ema_deadband_bps` to `4.0+` and `ema_fast/slow` to `15s/60s`), and calibrate `open_crosses` with **`cross_deadband_bps = 5.0` (5m) / `6.0` (15m)**, counted **only after `min_open_sec`**, with `max_open_crosses = 4` (5m) / `6` (15m).

---

## 4. Exact `TP_LOCK` & Stop-Loss Trigger Calibration: BTC 5m vs BTC 15m

Using clean uncontaminated episodes (`dom_vwap >= 0.45`, `abs_net >= 25` shares) across 152 settled BTC 5m and 50 settled BTC 15m windows:

### 4.1 `TP_LOCK` Trigger Comparison

| Metric | BTC 5m (`n=259`) | BTC 15m (`n=94`) | Current `poly-mm` (`5m` & `15m`) | Alignment Finding |
| :--- | :---: | :---: | :---: | :--- |
| Maker % | **`97.4%`** | **`100.0%`** | `100%` Maker | Aligned |
| `opp_price` | `p10=0.01, p25=0.02, p50=0.03, p75=0.13, p90=0.27` | `p10=0.01, p25=0.02, p50=0.05, p75=0.11, p90=0.21` | `tp_max_opp_price = 0.15`, `tp_dust = 0.05` | Well-centered; raising `tp_max_opp_price` to **`0.20`** captures `p75–p85` early profit locks |
| `locked_margin` (`1 - vwap - opp`) | `p10=0.059, p25=0.116, p50=0.197, p75=0.276` | `p10=0.057, p25=0.100, p50=0.191, p75=0.297` | `tp_min_margin = 0.10`, `tp_dust_min = 0.04` | **Spot-on!** (`p25 ≈ 0.10`, `p10 ≈ 0.06`) |
| `tau_sec` remaining | `p10=50s, p25=67s, p50=112s, p75=161s` | `p10=172s, p25=215s, p50=295s, p75=442s` | Any `tau > 0` | Time-normalized (`~33–37%` of window left) |
| Multi-clip scaling? | **`29.6%` (`63/213`)** multi-clip; **`75%` (`47/63`) descend** (e.g. `0.09 → 0.04 → 0.02`) | **`41.1%` (`30/73`)** multi-clip; **`71%` (`24/34`) descend** | Single best-bid peg resized on partial fills | Best-bid peg naturally steps down as `opp_bid` falls; keep `fill_ratio` capped at `1.00x net_qty` |

### 4.2 `SOFT_SL` (Maker) vs `HARD_SL` (Taker): Major 5m vs 15m Divergence!

| Trigger Parameter | BTC 5m `SOFT_SL` (`n=338`) | BTC 5m `HARD_SL` (`n=121`) | BTC 15m `SOFT_SL` (`n=104`) | BTC 15m `HARD_SL` (`n=27`) | Current `poly-mm` (`5m` / `15m`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`opp_price`** (`p10 / p25 / p50 / p75`) | `0.50 / 0.60 / 0.67 / 0.81` | `0.55 / 0.62 / 0.70 / 0.78` | **`0.57 / 0.67 / 0.75 / 0.82`** | **`0.61 / 0.67 / 0.73 / 0.80`** | Soft `0.58/0.58`, Hard `0.62/0.62` |
| **`loss_all_in`** (`p10 / p25 / p50 / p75`) | `0.09 / 0.22 / 0.33 / 0.46` | `0.22 / 0.29 / 0.36 / 0.46` | **`0.19 / 0.29 / 0.42 / 0.51`** | **`0.34 / 0.38 / 0.49 / 0.62`** | Soft `0.16/0.16`, Hard `0.26/0.26` |
| **`opp_p_twap_bs`** (`p25 / p50 / p75`) | `0.59 / 0.68 / 0.79` | `0.59 / 0.67 / 0.75` | `0.65 / 0.71 / 0.76` | `0.65 / 0.69 / 0.74` | `hard_sl_fair_prob = 0.62 / 0.60` |
| **`opp_ret_twap` (bps)** (`p25 / p50 / p75`) | `+6.2 / +13.4 / +25.9` | `+11.7 / +21.5 / +33.5` | `+22.1 / +42.4 / +67.1` | `+29.1 / +71.0 / +100.0` | *(not used)* |
| **`tau_sec`** (`p25 / p50 / p75`) | `70s / 128s / 185s` | `100s / 151s / 208s` | `227s / 404s / 568s` | `343s / 482s / 634s` | Any `tau > 0` |
| **`fill_ratio` (`sh / abs_net`)** | `p50=0.28, p75=1.00` | **`p50=1.00, p75=1.00, p90=1.00`** | `p50=0.20, p75=0.58` | `p50=0.51, p75=1.26` | `1.00x` |
| **Opp Side Win Rate** | **`75.7%`** | **`71.1%`** | `58.7%` | **`74.1%`** | — |

**Key Calibration Findings**:
1. **BTC 15m uses materially wider SL thresholds than BTC 5m**: `SOFT_SL` fires at `opp_price` `0.67–0.75` (`loss` `0.29–0.42`, vs `0.60–0.67` / `0.22–0.33` on 5m); `HARD_SL` fires at `loss_all_in` `0.38–0.49` (vs `0.29–0.36` on 5m) and requires `+29..+71 bps` spot reversal (3.3× 5m!). Our `config/btc_15m.json` currently duplicates 5m's `0.16 / 0.26` loss triggers, which is far too tight for 15m.
2. **Even on BTC 5m**, our `soft_sl_loss_cents = 0.16` and `hard_sl_loss_cents = 0.26` sit near `p15–p20` of competitor exits—slightly tighter than `mo-money` (`p25 = 0.22 / 0.29`), which is acceptable for a lower-latency bot **only once `hard_sl_fair_prob` uses `TWAP-BS`** (so noisy EWMA vol doesn't suppress true hard stops or fire false ones!). For 5m, calibrate to `soft_sl_loss = 0.20, soft_sl_opp = 0.60`, `hard_sl_loss = 0.30, hard_sl_opp = 0.64, hard_sl_fair_prob = 0.62`. For 15m, calibrate to `soft_sl_loss = 0.26, soft_sl_opp = 0.64`, `hard_sl_loss = 0.38, hard_sl_opp = 0.68, hard_sl_fair_prob = 0.65`.

---

## 5. Counterfactual Verification & Prioritized Stage-2 Code-Level Alignment Plan

### 5.1 Mirror-Window Counterfactual: Before vs After Proposed Stage-2 Alignment

| Metric on Exact Mirror Window (`13:05–14:40 UTC`) | Current `poly-mm` (5m) | **Proposed Stage-2 (5m)** | Current `poly-mm` (15m) | **Proposed Stage-2 (15m)** |
| :--- | :---: | :---: | :---: | :---: |
| Pricing MAE vs Competitor Maker Fills | `0.1266` | **`0.0379` (`-70%`)** | `0.0919` | **`0.0385` (`-58%`)** |
| Median `P_model - P_fill` | `-0.080` (`fair_cap`) | **`+0.005`** | `-0.040` (`fair_cap`) | **`+0.015`** |
| Active Window Seconds Passing Guards | `9.3%` | **`69.3%` (`7.5×`)** | `10.0%` | **`66.3%` (`6.6×`)** |
| Competitor Maker `BUILD` Fills Quoted (cap `+0.03` / `+0.05`) | **`2.3%`** (`33/1,460`) | **`53.7%` / `61.8%`** (`784` / `902`) | **`1.7%`** (`4/240`) | **`65.0%` / `67.1%`** (`156` / `161`) |
| Whipsaw `open_crosses >= 4/6` Still Blocked | — | `23.0%` (blocks `1796480700`!) | — | `30.0%` |

### 5.2 Prioritized Code-Level Alignment Checklist (`src/poly_mm/` & `config/`)

#### P0 — Critical Blockers (Fix Immediately; Root Cause of 0-Fill Freeze)

1. **`src/poly_mm/pricing.py` — Replace Naive Spot BS with 60s TWAP-Adjusted Binary BS (`twap_binary_fair_prob_up`)**:
   - Add `twap_window_sec: float = 60.0` support to `binary_fair_prob_up(...)` (or add `twap_binary_fair_prob_up`):
     - For `tau_sec >= 60.0`: `eff_tau = max(1.0, tau_sec - 40.0)`.
     - For `0 < tau_sec < 60.0`: maintain a 60s rolling spot ring buffer in `WindowStateMachine` for `[window_end - 60s, t]`; compute `expected_twap = (locked_sum + tau_sec * spot) / 60.0` and `eff_tau = max(0.25, tau_sec**3 / (3.0 * 3600.0))`.
   - **Anchor `spot_open` to Binance 60s TWAP ending at `window_start_ns`** (NOT single-tick `spot(t=0)`):
     - In `src/poly_mm/strategy.py`, maintain a shared 60s time-weighted spot ring buffer (`_spot_twap_60s`) on `BuyOnlyFavoriteMMStrategy` (continuously updated on every Binance quote tick) and pass its exact 60s TWAP value at `ts_ns >= window_start_ns` into `sm.set_spot_open(...)`. Eliminates both the `±18 bp` pre-open drift error and the `+15.5 bp` Binance/Chainlink USDT/USD basis mismatch!

2. **`src/poly_mm/pricing.py` — Replace Fast 1s `EwmaVolEstimator(alpha=0.15)` with Subsampled Rolling/Slow Volatility + Market IV Discount**:
   - Replace 1s `alpha=0.15` (`4.6s` half-life that blows up to `80 bps/min` on impulses) with a **15-second subsampled rolling variance estimator over a 15-minute (`900s`) lookback** (or slow EWMA with `alpha = 0.008` on 5s–15s returns, `default_sigma_1m_bps = 22.0`, `min_sigma_1m_bps = 10.0`, `max_sigma_1m_bps = 55.0`).
   - Apply `vol_iv_scale = 0.80` (`sigma_eff = 0.80 * sigma_realized_1s`) to match Polymarket's empirical implied-to-realized vol ratio (`p50 = 0.80–0.82`), centering `P_twap_bs - P_fill` at **`+0.005`**.

3. **`src/poly_mm/state_machine.py` (lines `538–555`) — Switch from Haircut `fair_cap = P_bs - edge` to CLOB-Anchored Best-Bid Peg with Fair-Value Sanity Ceiling**:
   - Current broken logic:
     ```python
     fair_cap = round_down_tick(p_fair - edge, tick)
     target_px = min(best_bid_peg, fair_cap)
     ```
     Whenever `fair_cap < best_bid_peg`, this posts a dead unfillable bid `2–20¢` behind the top of book.
   - Replace with **CLOB-Anchored Best-Bid Peg + TWAP-BS Sanity Guard**:
     ```python
     # Optional blended fair value: p_blend = 0.50 * clob_mid + 0.50 * p_fair (or pure TWAP-BS with cushion)
     max_allowed_bid = round_down_tick(p_fair + self.params.max_fair_overpay, tick)
     if best_bid_peg > max_allowed_bid + 1e-9:
         # Market is too rich relative to TWAP-BS; do NOT post dead bid far below book
         actions.extend(self._cancel_active("overpriced_vs_fair"))
         return actions
     target_px = best_bid_peg  # Always compete at top-of-book FIFO!
     ```
   - Recommended `max_fair_overpay`: **`+0.03`** (conservative, captures `53.7%` 5m / `65.0%` 15m of mirror fills) to **`+0.04`** (balanced, captures `~58%` 5m / `67%` 15m). Keep `cancel_min_edge` (for `Cancel-on-Move` `fair_value_breach` in `state_machine.py:313`) aligned as `order.price - p_fair > self.params.max_fair_overpay + 0.015` so resting bids aren't immediately self-canceled by CoM!

4. **`src/poly_mm/pricing.py` & `state_machine.py` — Fix `SpotShockMonitor` Chop & Open-Cross Guards**:
   - **Disable broken `4s/20s 0.5bp` dual-EMA chop filter** (`chop_filter_enabled: false` in `btc_5m_paper.json` & `btc_15m.json`) — or if retained, recalibrate to `ema_fast_tau_sec = 15.0`, `ema_slow_tau_sec = 60.0`, `ema_deadband_bps = 4.0`, `chop_min_flips = 4`.
   - **Fix `open_crosses` in `SpotShockMonitor`**:
     - Raise `cross_deadband_bps` from `1.5` (`$0.63`) → **`5.0` (5m) / `6.0` (15m)** (`$2.10–$2.50`), configurable in `StrategyParams`.
     - **Gate `open_crosses` counting to `t_rel >= min_open_sec`** so noisy ticks in the first 10 seconds don't burn the window's cross budget before trading starts.
     - Anchor `set_spot_open` to the **60s TWAP open**, and set `max_open_crosses = 4` (5m) / `6` (15m).

#### P1 — High-Impact Alpha & Risk Alignment (Scaling, Flips, & 5m vs 15m Triggers)

5. **`config/btc_5m_paper.json` & `config/btc_15m.json` — Unblock Profitable Momentum Scaling & High-Favorite Entries**:
   - Raise `entry_max_price`: `0.88 → 0.92` (5m), `0.90 → 0.92` (15m).
   - Lower `entry_min_price` / `min_fair_prob`: `0.54 / 0.57 → 0.53 / 0.54` (5m), `0.54 / 0.56 → 0.53 / 0.54` (15m) now that `TWAP-BS` is unbiased.
   - Raise `max_pyramid_cents`: `0.03 → 0.12` (5m), `0.04 → 0.15` (15m) to capture the `+0.03..+0.15` positive-EV scaling tiers (`+$2,591` on 5m, `+$965` on 15m).
   - Tune `min_open_sec` / `entry_cutoff_sec`: `10s / 45s (85%) → 8s / 35s (90%)` (5m); `30s / 90s (90%) → 15s / 90s (90%)` (15m).

6. **`src/poly_mm/state_machine.py` — Fix Post-SL Flip Semantics & Add Post-TP Lockout**:
   - **Allow 1 high-conviction post-SL reversal flip**: `on_fill()` increments `self.flips += 1` upon flatting from SL; change the guard in `state_machine.py:490` to allow 1 reversal (`max_flips = 2`, OR increment `flips` only when entering the opposite side), and require `p_fair >= 0.68` when `self.flips >= 1` (matches winning flips `med_opp_p = 0.71` vs losing `0.62`).
   - **Prevent negative-EV late post-TP re-entries**: track `self.tp_cycles += 1` when `TP_LOCK` returns `|net| <= dust_shares`; on BTC 5m set `max_tp_cycles = 1` (stops `-$235` late `0.96` re-entries); on BTC 15m allow `max_tp_cycles = 2` only while `tau_sec >= 240` and `target_px <= 0.85`.

7. **`config/btc_5m_paper.json` & `config/btc_15m.json` — Separate 5m vs 15m `TP_LOCK` / `SOFT_SL` / `HARD_SL` Parameters**:

| Parameter | Current 5m | **Target 5m** | Current 15m | **Target 15m** | Empirical Basis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tp_max_opp_price` | `0.15` | **`0.20`** | `0.15` | **`0.20`** | Captures `p75–p85` early profit locks (`p50=0.03–0.05`) |
| `tp_min_margin_cents` | `0.10` | `0.10` | `0.10` | `0.10` | Matches `p25` (`0.100–0.116`) |
| `soft_sl_loss_cents` | `0.16` | **`0.20`** | `0.16` | **`0.26`** | Clean `SOFT_SL` `p25`: `0.219` (5m) vs `0.288` (15m) |
| `soft_sl_opp_price` | `0.58` | **`0.60`** | `0.58` | **`0.64`** | Clean `SOFT_SL` `p25`: `0.60` (5m) vs `0.67` (15m) |
| `hard_sl_loss_cents` | `0.26` | **`0.30`** | `0.26` | **`0.38`** | Clean `HARD_SL` `p25`: `0.290` (5m) vs `0.379` (15m) |
| `hard_sl_opp_price` | `0.62` | **`0.64`** | `0.62` | **`0.68`** | Clean `HARD_SL` `p25`: `0.62` (5m) vs `0.67` (15m) |
| `hard_sl_fair_prob` | `0.62` | `0.62` | `0.60` | **`0.65`** | Clean `HARD_SL` `opp_p_twap_bs` `p25`: `0.59` (5m) vs `0.65` (15m) |
| `vol_lookback_sec` / `vol_sample_sec` | EWMA `α=0.15` / `1s` | **`900s` / `15s`** | EWMA `α=0.12` / `1s` | **`900s` / `15s`** | Eliminates impulse vol blow-up (`80 bps/min`) |
| `vol_iv_scale` | `1.00` | **`0.80`** | `1.00` | **`0.80`** | Matches market IV/RV ratio (`0.80–0.82`) |
| `max_fair_overpay` (replaces `-edge` cap) | `-0.030` | **`+0.030`** | `-0.020` | **`+0.030`** | Eliminates dead resting bids 8¢ behind top-of-book |
| `cross_deadband_bps` / `max_open_crosses` | `1.5` / `2` | **`5.0` / `4`** | `1.5` / `3` | **`6.0` / `6`** | Keeps `0–4` cross winners (`+12% / +2%`), blocks `5+` whipsaws (`-6.7%`) |
| `chop_filter_enabled` | `true` | **`false`** | `true` | **`false`** | Removes 67.6% false lockout during trends |
| `entry_max_price` / `max_pyramid_cents` | `0.88` / `0.03` | **`0.92` / `0.12`** | `0.90` / `0.04` | **`0.92` / `0.15`** | Unlocks `p75–p90` rally entries & `+3..+15¢` scaling |

#### P2 — Observability & Execution Polish

8. **`src/poly_mm/strategy.py` — Add Per-Window Guard-Block Telemetry**:
   - Expose per-reason quoting-suppression counts (`blocked_by_reason`: `overpriced_vs_fair`, `max_open_crosses`, `chop_filter`, `pyramid_guard`, `price_out_of_band`, `fair_prob_low`) and live `(spot_twap_open, sigma_1m_bps, p_twap_bs, best_bid_peg)` snapshots in `get_metrics()` so future paper runs diagnose fill starvation in 10 seconds instead of requiring offline forensics.
9. **`src/poly_mm/strategy.py` — Ensure `SpotShockMonitor` & `VolEstimator` Receive Continuous Pre-Window Warm-Up**:
   - Keep a single strategy-level rolling 60s TWAP + 15m subsampled vol estimator so newly discovered windows (`on_instrument`) start immediately with warm `spot_twap_open` and warm `sigma_1s` instead of cold priors.
