# Module B 预开盘 60s TWAP 半锁定（`-45s..-5s`）实证研究与现有策略升级审计报告
# Pre-Open 60s TWAP Semi-Lock (`-45s..-5s`) & Existing Strategy Upgrade Audit

**Date**: 2026-12-07  
**Branch**: `StarDustEins/twap-preopen-upgrade`  
**Core Production Module**: [`src/poly_mm/twap_preopen_probe.py`](../../src/poly_mm/twap_preopen_probe.py) (`9/9` unit tests in [`tests/test_twap_preopen_probe.py`](../../tests/test_twap_preopen_probe.py))  
**Reproducible Lab**: [`scripts/twap_preopen_upgrade_lab.py`](../../scripts/twap_preopen_upgrade_lab.py)  
**Data Coverage (Strictly Causal, Zero Lookahead)**:
- **2-Year 1m Binance BTC (`2024-11-26 .. 2026-11-29`)**: `211,071` contiguous BTC 5m windows (Strict OOS `2025-12-01..2026-11-29`: `104,724` 5m windows, `8,085` `P05/P95` `MR_Price4` triggers; plus `70,350` BTC 15m windows).
- **Real Polymarket BTC 5m Archives (`460` deduplicated resolved windows across 5 sessions `S1..S5`)**: `369` windows with full 1-second real pre-open `[-60s, 0s]` BTC spot ticks (`359` with `>= 30s` coverage) + `44` with opening-tick `spot_open` (`413/460 = 89.8%` causal `delta_T0` coverage).
- **Real Polymarket BTC 15m Archives (`233` deduplicated resolved windows across 4 sessions)**: `126/233` with causal `delta_T0`, `113` triggered `Pure-15m-FLB` live trades.
- **3 Live Polymarket Pre-Open CLOB Boundary Probes (`t_rel = -75s..+10s`)**: `btc-updown-5m-1796625600`, `1796630700`, `1796631000` (`144` real-time CLOB + Binance snapshots, `58` inside `[-45s, -5s]`).

---

## Executive Verdicts Summary（核心决策总览）

| 评估对象 / Workstream | 最终裁定 / Verdict | 关键定量证据 / Key Quantitative Proof | 行动建议 / Action |
| :--- | :---: | :--- | :--- |
| **Module B 独立实盘** (`-45s..-5s` Maker+Merge) | **REJECT (Live)** / **UPGRADE (Shadow Telemetry Only)** | 3 窗口实时探测证实 Polymarket MM 滞后 `< 1s`（`lag=0s` MAE `2.84¢` 最低，2/3 窗口 MM 甚至超前定价 `fav_ask_edge < 0`）。`359` 窗口实盘回放：在实盘零滞后 MM 下全延迟负 EV（`-0.88¢..-2.89¢/sh`, `-1.6%..-5.5%` ROI）；即使 MM 滞后 `1.0s`，一旦我方延迟 `>= (1,1)s`，EV 跌至 `-1.23¢..-3.79¢/sh`（`(2,3)s` 在途逆向成交率高达 **`54.3%`**）。 | **严禁直接实盘**；将 `PreOpenTwapSemiLockAnalyzer` 与 `ShadowPreOpenMakerMergeSim` 挂载到 `POLY-PAPER-BTC5M-PREOPEN` 收集真实多日分布。 |
| **Upgrade #1: `PreOpen-5m-MR`** (`-70s..-65s` + `-45s..-5s` 叠加) | **REJECT (Trading Overlay)** / **UPGRADE (Telemetry Schema)** | 2 年 Strict OOS（`n=8,085`）：当 `-65s` 入场后盘前反向急跌（`delta_T0 < -10 bps`），市场将我方赔率压至 `23.7%`，但真实胜率高达 **`34.1%`**（反超盘口 `+10.4¢`，因盘前续跌放大了均值回归超卖！）。在 `T0` 对冲止损损失 **`-11.7¢..-13.0¢/sh`**（整体 EV `+4.58¢ → +3.54¢`, Sharpe `8.70 → 6.87`）；`T0` 确认 Merge `<0.98` 更将 EV 砍至 `+3.04¢`（真实盘口 `+14.92¢ → +8.31¢`）。 | **保持 `PreOpen-5m-MR` Pure Hold 不变**（零止损、零 T0 合并、零 T0 加仓）；仅升级影子日志 Schema（见 §2.3）同步采集 `-45s..-5s..0s` 探针。 |
| **Upgrade #2: `Pure-5m-L1+L0` & `Pure-15m-FLB`** (`delta_T0` 现货过滤/加权) | **REJECT (Spot Filter / Boost)** / **KEEP (100% Zero-Binance)** | 2 年 OOS 匹配强度检验（Markov 性质）：控制突破强度 `z` 后，5m 顺向 `delta_T0 > +3 bps` 胜率 **`88.25%`** 反略低于中性 **`89.35%`** 与逆向 **`89.38%`**（15m：`92.73%` vs `93.07%`）。实盘 `460` 窗口：`StrictAligned >= 0` 使组合 ROI `+4.11% → +4.05%`（`P(>base)=41.9%`, `-$6.55`）；`BlockOpposed > 3 bps` 误杀 `4/4` 赢单（`P=0%`）；`>5 bps` 为 0 触发空操作；`1.5× Boost >= 8 bps` 仅命中 `n=18` 笔、`95% CI [-0.10%, +0.38%]`（不显著且 MaxDD 恶化 `$19.28 → $21.07`）。15m `StrictAligned` 更显著恶化 ROI（`+5.39% → +4.56%`, `P=4.9%`）。 | **坚持 100% Zero-Binance 架构**，不引入 Binance `delta_T0` 过滤或加权，避免为噪声引入额外行情源单点故障。 |
| **Upgrade #3: 中盘 `Merge < 0.98`** (vs Pure Hold vs `TP_LOCK @ 0.04`) | **REJECT (`Merge < 0.98`)** / **KEEP (`Pure Hold` on PreOpen, `TP @ 0.04` on L1+L0)** | **截断盈利/保留尾部亏损铁律**：在 `Pure-5m-L1`（`n=190`）上，`Merge < 0.98`（Maker）锁定率 `94.7%`、周转 `7.51×`，但将 ROI 从 **`+6.81%` (Pure Hold) / `+5.40%` (`TP@0.04`) 砸穿至 `-1.53%` (`EV -1.48¢/sh`, `Sharpe -1.17`, 仅 `2/5` 场正收益)**！在 `PreOpen-5m-MR` 上同样暴跌：`P05/P95` `+14.92¢ → +1.39¢/sh`，`D10/D90` `+6.08¢ → -0.88¢/sh`（Taker `-2.34¢/sh`）。 | **全面否决 `Merge < 0.98` 叠加**；`PreOpen-5m-MR` 坚持 Pure Hold，`Pure-5m-L1+L0` 保留尾端 `TP_LOCK @ 0.04`（压低 MaxDD 至 `$18.44` 并释放 `2.19×` 跨策略并发资金周转）。 |

---

## 1. Resolving the Bonereaper `+4.12%` vs `-9.05¢ AS` Paradox（破解 Bonereaper 悖论）

### 1.1 Live Polymarket Pre-Open CLOB Repricing Speed (`[-45s, -5s]`, `3` Real Boundaries)

Using `PreOpenTwapSemiLockAnalyzer` on all 3 live Polymarket CLOB + Binance boundary traces (`144` snapshots; `58` inside `[-45s, -5s]`):

| Live Window (`btc-updown-5m-*`) | `n` (`[-45s,-5s]`) | Max `\|delta_bps\|` | `corr(P_0, up_mid)` | `MAE(P_0 - up_mid)` | `%` Snaps `fav_ask_edge > 0` | Checkpoint `fav_ask_edge` (`-45s / -30s / -15s / -5s / 0s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `1796625600` | `13` | `4.99 bps` | **`+0.7575`** | `2.71¢` | `61.5%` | `-3.58¢ / -0.22¢ / -4.45¢ / +3.75¢ / +2.90¢` |
| `1796630700` *(new)* | `19` | `4.24 bps` | **`+0.8366`** | `4.04¢` | **`5.3%`** | `— / -3.35¢ / -6.66¢ / -8.55¢ / -6.27¢` |
| `1796631000` *(new)* | `26` | `5.36 bps` | **`+0.9038`** | **`1.48¢`** | `30.8%` | `-2.18¢ / -1.87¢ / -3.36¢ / -3.88¢ / -4.83¢` |
| **Pooled (`3` windows)** | **`58`** | `5.36 bps` | **`+0.6961`** | **`2.59¢`** | `29.3%` | **Lag Curve MAE: `0s: 2.841¢` < `1s: 3.178¢` < `2s: 3.322¢` < `5s: 3.347¢`** |

**Key Microstructure Finding**:
1. **Polymarket MMs reprice with `< 1s` (`~0s`) lag**: `MAE(P_0(t - lag), up_mid(t))` is strictly minimized at **`lag = 0s` (`2.841¢`)** and degrades monotonically at `1s` (`3.178¢`), `2s` (`3.322¢`), and `5s` (`3.347¢`).
2. **MMs frequently over-shade momentum**: On `1796630700`, a modest `+3.8 bps` semi-lock (`P_0 = 0.5445`) was already priced at `0.62/0.63` on Polymarket at `t_rel = -4.9s` (`fav_ask_edge = -8.55¢`). On `1796631000`, `up_mid` tracked `P_0` within `1.48¢` with negative ask edge at all 5 checkpoints.

### 1.2 Exact Latency & Flow-Regime Sweep of Module B (`n = 359` Real 1s Pre-Open Spot Paths)

Using `ShadowPreOpenMakerMergeSim` (`|delta_bps| >= 3.0 bps`, Cancel-on-Fade `< 1.0 bps`, `5 sh` Post-Only Maker in `[-45s, -5s]`) across **`359` real Polymarket BTC 5m windows** with genuine 1-second `[-60s, 0s]` spot trajectories (`201` triggered signals, unconditional signal WR = `53.23%`) paired with real `[0s, 300s]` Polymarket CLOB tapes and real Chainlink resolutions:

| Scenario & Variant | Latency `(E, C)` | Fills (`%`) | Avg Px vs `P_0` | Fill Edge (`P_0-Px`) | Stale Cap% | Adv In-Flight% | Merge% | Net EV/sh | ROI % | Total PnL | Sharpe/Tr | MaxDD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Fast MM (`0s` lag), Pure Informed Flow** | | | | | | | | | | | | |
| Naive Resting (`NoCancel`) | `(0, 0)s` | `126` (`62.7%`) | `0.529 / 0.519` | `-0.94¢` | `0.0%` | `0.0%` | `0%` | **`-2.89¢`** | **`-5.46%`** | `-$18.20` | `-0.057` | `$32.65` |
| ModB Cancel-on-Fade (Hold) | `(0, 0)s` | `141` (`70.1%`) | `0.538 / 0.527` | `-1.05¢` | `0.0%` | `0.0%` | `0%` | **`-2.72¢`** | **`-5.06%`** | `-$19.20` | `-0.054` | `$35.65` |
| ModB Cancel-on-Fade (Hold) | `(0.5,0.5)s` | `141` (`70.1%`) | `0.538 / 0.527` | `-1.05¢` | `0.0%` | `0.0%` | `0%` | **`-2.72¢`** | **`-5.06%`** | `-$19.20` | `-0.054` | `$35.65` |
| ModB Cancel-on-Fade (Hold) | `(1, 1)s` | `140` (`69.7%`) | `0.538 / 0.528` | `-1.04¢` | `0.0%` | `0.7%` | `0%` | **`-2.39¢`** | **`-4.43%`** | `-$16.70` | `-0.048` | `$33.20` |
| ModB Cancel-on-Fade (Hold) | `(2, 3)s` | `142` (`70.6%`) | `0.537 / 0.525` | `-1.19¢` | `0.0%` | **`32.4%`** | `0%` | **`-2.27¢`** | **`-4.22%`** | `-$16.10` | `-0.045` | `$27.25` |
| ModB Cancel-on-Fade + Merge`<0.98` | `(2, 3)s` | `142` (`70.6%`) | `0.537 / 0.525` | `-1.19¢` | `0.0%` | **`32.4%`** | `85.9%` | **`-4.31¢`** | **`-4.78%`** | `-$30.60` | `-0.215` | `$31.40` |
| **B. Fast MM (`0s` lag), Mixed Retail Flow** | | | | | | | | | | | | |
| ModB Cancel-on-Fade (Hold) | `(0, 0)s` | `156` (`77.6%`) | `0.534 / 0.531` | `-0.33¢` | `26.3%` | `0.0%` | `0%` | **`-0.88¢`** | **`-1.64%`** | `-$6.85` | `-0.018` | `$22.65` |
| ModB Cancel-on-Fade (Hold) | `(0.5,0.5)s` | `156` (`77.6%`) | `0.534 / 0.531` | `-0.33¢` | `26.3%` | `0.0%` | `0%` | **`-0.88¢`** | **`-1.64%`** | `-$6.85` | `-0.018` | `$22.65` |
| ModB Cancel-on-Fade (Hold) | `(1, 1)s` | `153` (`76.1%`) | `0.535 / 0.530` | `-0.45¢` | `22.2%` | `0.0%` | `0%` | **`-1.16¢`** | **`-2.18%`** | `-$8.90` | `-0.023` | `$24.65` |
| ModB Cancel-on-Fade (Hold) | `(2, 3)s` | `154` (`76.6%`) | `0.534 / 0.527` | `-0.69¢` | `20.1%` | **`25.3%`** | `0%` | **`-1.48¢`** | **`-2.77%`** | `-$11.40` | `-0.030` | `$22.95` |
| ModB Cancel-on-Fade + Merge`<0.98` | `(1, 1)s` | `153` (`76.1%`) | `0.535 / 0.530` | `-0.45¢` | `22.2%` | `0.0%` | `86.9%` | **`-2.56¢`** | **`-2.84%`** | `-$19.55` | `-0.129` | `$21.35` |
| **C. Lagging MM (`1.0s` lag), Mixed Retail** | | | | | | | | | | | | |
| Passive Maker (`NoRequote`, Bonereaper-like) | `(0, 0)s` | `126` (`62.7%`) | `0.514 / 0.541` | **`+2.72¢`** | **`81.7%`** | `0.0%` | `0%` | **`+1.77¢`** | **`+3.44%`** | `+$11.15` | `+0.036` | `$22.70` |
| ModB Cancel-on-Fade (Hold) | `(0, 0)s` | `109` (`54.2%`) | `0.532 / 0.545` | `+1.28¢` | `63.3%` | `0.0%` | `0%` | `+0.02¢` | `+0.03%` | `+$0.10` | `0.000` | `$31.65` |
| ModB Cancel-on-Fade (Hold) | `(0.5,0.5)s` | `109` (`54.2%`) | `0.532 / 0.545` | `+1.28¢` | `63.3%` | `0.0%` | `0%` | `+0.02¢` | `+0.03%` | `+$0.10` | `0.000` | `$31.65` |
| ModB Cancel-on-Fade (Hold) | `(1, 1)s` | `94` (`46.8%`) | `0.534 / 0.547` | `+1.33¢` | `61.7%` | `0.0%` | `0%` | **`-1.23¢`** | **`-2.31%`** | `-$5.80` | `-0.025` | `$29.15` |
| ModB Cancel-on-Fade (Hold) | `(2, 3)s` | `129` (`64.2%`) | `0.534 / 0.532` | `-0.25¢` | `30.2%` | **`54.3%`** | `0%` | **`-3.79¢`** | **`-7.10%`** | `-$24.45` | `-0.075` | `$36.80` |
| ModB Cancel-on-Fade + Merge`<0.98` | `(2, 3)s` | `129` (`64.2%`) | `0.534 / 0.532` | `-0.25¢` | `30.2%` | **`54.3%`** | `87.6%` | **`-2.29¢`** | **`-2.52%`** | `-$14.75` | `-0.121` | `$22.20` |

**Why Bonereaper Made `+4.12%` While Naive / Cloud-API Makers Lose Money (Exact Resolution)**:
1. **Latency Phase Transition is at `<= 0.5s` AND Requires `MM Lag > Our Latency`**: Under today's live Polymarket MM speed (`~0s` lag verified in §1.1), Module B is negative EV at **every** latency (`-0.88¢` to `-2.89¢/sh`). Only when competing MMs lag by `>= 1.0s` AND our execution is **`<= 0.5s`** with high retail queue fill (`81.7%` stale-quote capture) does gross ROI reach **`+3.44%`** — matching Bonereaper's `+4.12%` (`+$195.83 / $4,757`, just `4%` of their `$117.4k` total volume across `62` windows, well within `1σ` variance).
2. **At `gcp-eu6` Cloud Latency (`(1,1)s` to `(2,3)s`), Adverse In-Flight Fills Destroy the Strategy**: At `(2,3)s`, **`25%–54%` of all fills occur while our Cancel-on-Fade is in flight**, driving EV down to `-2.3¢..-3.8¢/sh` (`-4.2%..-7.1%` ROI).
3. **Verdict (Module B Standalone)**: **REJECT live deployment**. Collect real multi-day `[-45s, -5s]` shadow telemetry first via `PreOpenTwapSemiLockAnalyzer` + `ShadowPreOpenMakerMergeSim`.

---

## 2. Upgrade #1 — Upgrading `PreOpen-5m-MR` (`-70s..-65s`)

### 2.1 Conditional Physics: What Happens When Spot Moves Against/With `PreOpen-5m-MR` During `[-60s, 0s]`?

On **2-Year Strict OOS (`2025-12-01..2026-11-29`, `n = 8,085` `P05/P95` `MR_Price4` triggers, all-in entry cost `51.75¢`)**:

| Aligned `delta_T0` Bucket (at `T0`) | `n` (`%`) | Fair `P_0` at `T0` | **Actual OOS WR** | **Alpha vs `P_0`** | **EV Pure Hold** | **EV `T0` Taker Hedge** | **Hedge − Hold** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Strongly Opposed (`< -10 bps`) | `176` (`2.2%`) | `23.69%` | **`34.09%`** | **`+10.40¢`** | `-17.66¢` | `-29.32¢` | **`-11.66¢`** |
| Mildly Opposed `[-10, -3)` | `1,073` (`13.3%`) | `34.75%` | **`46.13%`** | **`+11.38¢`** | `-5.62¢` | `-18.59¢` | **`-12.98¢`** |
| Neutral `[-3, +3]` | `5,476` (`67.7%`) | `50.43%` | **`56.10%`** | `+5.67¢` | **`+4.35¢`** | `-3.04¢` | **`-7.39¢`** |
| Mildly Confirmed `(+3, +10]` | `1,216` (`15.0%`) | `65.09%` | **`67.76%`** | `+2.67¢` | **`+16.01¢`** | `+11.72¢` | **`-4.29¢`** |
| Strongly Confirmed (`> +10 bps`) | `144` (`1.8%`) | `72.99%` | **`71.53%`** | `-1.46¢` | **`+19.78¢`** | `+19.76¢` | `-0.02¢` |

**Why Early Rescue-Hedging Against an Opposing `[-60s, 0s]` Dump Is a Catastrophic Trap**:
- When `PreOpen-5m-MR` buys `Up` at `-65s` (fading a prior 15m–60m dump) and BTC dumps *further* during `[-60s, 0s]`, the Polymarket CLOB marks `Up` down to `23.7%–34.8%` (pricing `Down` at `65.7¢–76.8¢` + fee).
- **Yet our `Up` contract's true OOS win rate is `34.1%–46.1%` — beating the CLOB by `+10.4¢ to +11.4¢`!** Because the extra pre-open drop *amplifies* mean-reversion exhaustion, buying `Down` at `T0` to "rescue" the position surrenders **`-11.7¢ to -13.0¢` per rescued trade** plus a second dynamic taker fee!

### 2.2 Full-Strategy Overlay Comparison (2-Year Strict OOS + Real Polymarket 1s Tape)

| Overlay on `PreOpen-5m-MR` (`P05/P95`, `\|score\| >= 0.87`) | 2yr OOS Act% | 2yr OOS EV/sh | 2yr Daily-`t` | 2yr Ann. Sharpe | 2yr MaxDD (sh) | Pos. Days | Real Poly `P05/P95` (`n=42`) EV | Real Poly `D10/D90` (`n=81`) EV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Pure Hold (Current)** | `0.0%` | **`+4.58¢`** | **`+8.69`** | **`+8.70`** | **`14.03`** | `70.1%` | **`+14.92¢`** (`66.7%` WR) | **`+7.51¢`** (`59.3%` WR) |
| Rescue Taker Cut (`opp > 5 bps`) | `8.1%` | `+3.54¢` | `+6.86` | `+6.87` | `15.17` | `65.7%` | `+13.95¢` (`4` cuts) | `+6.44¢` (`6` cuts) |
| Rescue Taker Cut (`opp > 10 bps`) | `2.2%` | `+4.32¢` | `+8.19` | `+8.20` | `14.83` | `69.2%` | `+15.70¢` (`1` cut) | `+7.92¢` (`1` cut) |
| Rescue Taker Cut (`opp > 15 bps`) | `0.7%` | `+4.48¢` | `+8.51` | `+8.53` | `15.00` | `70.3%` | — | — |
| Confirm `T0` Taker Merge (`< 0.98`) | `32.2%` | `+3.04¢` | `+6.64` | `+6.65` | `14.94` | `67.3%` | **`+8.31¢`** (`23` merges) | **`+3.31¢`** (`40` merges) |
| Confirm `T0` Pyramid (`+1x` at `>= +5 bps`) | `7.9%` | `+4.21¢` | `+7.93` | `+7.94` | `15.04` | `68.4%` | — | — |
| Confirm `T0` Pyramid (`+1x` at `>= +10 bps`) | `1.8%` | `+4.45¢` | `+8.44` | `+8.45` | `14.03` | `69.5%` | — | — |

**Verdict (Upgrade #1)**:
- **Trading Logic**: **REJECT** all `-45s..0s` rescue/merge/pyramid overlays. **KEEP Pure Hold** on `PreOpen-5m-MR` (`+4.58¢/sh`, `Sharpe 8.70`, `MaxDD 14.03 sh` strictly dominates every variant!).
- **Telemetry**: **UPGRADE `POLY-PAPER-BTC5M-PREOPEN`** to emit unified MR + TWAP semi-lock probes in the same shadow service.

### 2.3 Exact Additive Telemetry Schema for `POLY-PAPER-BTC5M-PREOPEN`

`src/poly_mm/paper.py` already flushes any dict returned by `ctx.sm.drain_probes()` as `[PREOPEN-PROBE <strategy_id>] <json>`. Attaching `PreOpenTwapSemiLockAnalyzer` alongside `PreOpenMr5mStateMachine` (zero breaking changes to existing `probe_90s` / `probe_65s` records) appends five structured checkpoint records per window (`tag in {"twap_m45s", "twap_m30s", "twap_m15s", "twap_m5s", "twap_0s"}`):

```json
{
  "tag": "twap_m15s",
  "checkpoint_sec": -15.0,
  "condition_id": "0x...",
  "window_start_sec": 1796631000,
  "t_rel": -14.54,
  "spot_mid": 48102.625,
  "s_pre": 48104.945,
  "expected_open_strike": 48104.383,
  "delta_bps": -0.482,
  "f_lock": 0.7577,
  "head_start_eff_bps": -0.365,
  "sigma_1m_bps": 11.643,
  "eff_tau_sec": 271.301,
  "p0_up": 0.4936,
  "fav_side": "Down",
  "up_bid": 0.48, "up_ask": 0.49, "up_mid": 0.485, "up_bid_sz": 50.0, "up_ask_sz": 815.8,
  "dn_bid": 0.53, "dn_ask": 0.54, "dn_mid": 0.535, "dn_bid_sz": 335.1, "dn_ask_sz": 596.45,
  "clob_mispricing_c": 0.86,
  "fav_ask_edge_c": -3.36,
  "twap_covered_sec": 45.46,
  "twap_sample_count": 29
}
```
Plus an optional end-of-window summary record (`tag: "twap_modb_shadow_summary"`) from `ShadowPreOpenMakerMergeSim.get_metrics()` recording `entry_filled`, `entry_side`, `entry_price`, `entry_t_rel`, `entry_delta_bps`, `entry_p0_fav`, `adverse_inflight_fills`, `stale_quote_captures`, `cancel_on_fade_count`, `merged_shares`, `merge_locked_pnl_usdc`, and `delta_t0_bps`.

---

## 3. Upgrade #2 — Upgrading Live `Pure-5m-L1+L0` & `Pure-15m-FLB` with Causal `delta_T0`

### 3.1 First-Principles 2-Year OOS Matched-`z` Persistence Proof (Markov Sufficiency Test)

Does a positive pre-open TWAP head-start `delta_T0` predict higher early-breakout persistence **conditional on the same breakout magnitude `z = (S_t - K_open) / (rv * sqrt(D))`** (i.e., once Polymarket L1 already quotes `0.75–0.85`)?

| Horizon (2-Year Strict OOS, Matched `z` Band) | Opposed (`delta_T0 < -3 bps`) | Neutral (`[-3, +3] bps`) | Aligned (`delta_T0 > +3 bps`) | Incremental Persistence? |
| :--- | :---: | :---: | :---: | :---: |
| **BTC 5m OOS** (`t=1m`, `z ∈ [1.0, 1.35]`, `n=3,908`) | `n=113`, `mean_z=1.140`, **`WR=89.38%`** | `n=2,816`, `mean_z=1.144`, **`WR=89.35%`** | `n=979`, `mean_z=1.148`, **`WR=88.25%`** | **NONE (`-1.10%` lower!)** |
| **BTC 15m OOS** (`t=5m`, `z ∈ [1.2, 1.55]`, `n=1,275`) | `n=56`, `mean_z=1.355`, **`WR=91.07%`** | `n=1,054`, `mean_z=1.350`, **`WR=93.07%`** | `n=165`, `mean_z=1.362`, **`WR=92.73%`** | **NONE (`-0.34%` noise)** |

**Why**: By the Markov property of spot diffusion, once `Pure-5m-L1` observes `ask ∈ [0.75, 0.85]` at `t ∈ [15, 120]s`, the total distance `S_t - K_60s` **already incorporates `delta_T0`**. Decomposing how much of `S_t - K_60s` happened before vs after `T0` adds **zero** persistence alpha.

### 3.2 Real Polymarket BTC 5m `Pure-5m-L1+L0` Ablations (`n = 460` Windows, 5 Sessions, `@(2,3)s` Latency)

**L1 Early-Breakout (`[0.75, 0.85]`) Stratified by Causal `aligned_delta_T0` (`n = 190` L1 Trades)**:
- Opposed `[-8, -3)`: `n = 4`, **`WR = 100.0%`**, `ROI = +18.98%` (0 trades `< -8 bps` — physically impossible to reverse from `<-8 bps` to `0.75–0.85` with `0` lead flips!)
- Neutral `[-3, +3]`: `n = 116`, **`WR = 85.34%`**, `Flip = 25.0%`, `ROI = +5.62%`
- Mildly Aligned `(+3, +8]`: `n = 32`, **`WR = 71.88%`** (*worst bucket!*), `Flip = 37.5%`, **`ROI = -8.56%`**
- Strongly Aligned `> +8 bps`: `n = 18`, `WR = 94.44%`, `Flip = 16.7%`, `ROI = +12.85%`
- No Spot (Zero-Binance sessions pass-through): `n = 20`, `WR = 95.00%`, `ROI = +16.92%`

**Portfolio Ablation Table (`Pure-5m-L1+L0`, 5,000 Paired Window Bootstraps vs Zero-Binance Baseline)**:

| Variant (`@(2,3)s` Latency) | `n` (L1 / Port) | L1 ROI% | **Port ROI%** | **Port PnL** | Port Sharpe | Port MaxDD | Pos. Sess | `ΔPort ROI` (`95% CI`) | `P(Port > Base)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Zero-Binance `L1+L0`** | `190 / 422` | `+5.40%` | **`+4.11%`** | **`+$77.22`** | **`+3.05`** | **`$19.28`** | **`5/5`** | `0.00%` (ref) | `50.0%` |
| (a) `L1_StrictAligned >= 0 bps` | `157 / 390` | `+5.46%` | `+4.05%` | `+$70.68` | `+2.98` | `$20.14` | `5/5` | `-0.06% [-0.93, +0.97]` | `41.9%` |
| (a) `L1_StrictAligned >= 3 bps` | `70 / 306` | `+4.23%` | `+3.47%` | `+$48.50` | `+2.55` | `$14.64` | `4/5` (`S2 -0.23%`) | `-0.64% [-2.48, +1.27]` | `24.4%` (`PnL 4.7%`) |
| (a) `L1_BlockOpposed > 3 bps` | `186 / 418` | `+5.10%` | `+3.98%` | `+$74.03` | `+2.93` | `$19.28` | `5/5` | **`-0.13% [-0.30, -0.02]`** | **`0.0%`** |
| (a) `L1_BlockOpposed > 5 / 8 / 10 bps` | `190 / 422` | `+5.40%` | `+4.11%` | `+$77.22` | `+3.05` | `$19.28` | `5/5` | `0.00%` *(0 trades blocked)* | — |
| (b) `L1_Boost 1.5x (Aligned >= 5 bps)` | `190 / 422` | `+5.09%` | `+4.02%` | `+$78.04` | `+2.83` | `$22.99` | `4/5` (`S2 -0.54%`) | `-0.09% [-0.59, +0.33]` | `35.4%` |
| (b) `L1_Boost 1.5x (Aligned >= 8 bps)` | `190 / 422` | `+5.74%` | `+4.28%` | `+$82.06` | `+3.16` | `$21.07` | `5/5` (`S2` worse) | `+0.17% [-0.10, +0.38]` | `91.0%` *(n=18, NS)* |

### 3.3 Real Polymarket BTC 15m `Pure-15m-FLB` Ablations (`n = 233` Windows, 4 Sessions, `@(2,3)s`)

| Variant (`Pure-15m-FLB`, `14 sh`, `ask ∈ [0.85, 0.96]`, `TP @ 0.04`) | `n` | WR% | ROI% | Total PnL | Sharpe | MaxDD | Pos. Sess | `ΔROI` (`95% CI`) | `P(> Base)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Zero-Binance `Pure-15m-FLB`** | `113` | `95.58%` | **`+5.39%`** | **`+$78.71`** | **`+3.38`** | `$12.53` | **`4/4`** | `0.00%` (ref) | `50.0%` |
| `StrictAligned >= 0 bps` | `84` | `95.24%` | `+4.56%` | `+$49.45` | `+2.13` | `$12.53` | `3/4` (`Dec7 -0.90%`) | **`-0.83% [-2.14, +0.12]`** | **`4.9%`** |
| `BlockOpposed > 5 bps` | `112` | `95.54%` | `+5.37%` | `+$77.80` | `+3.34` | `$12.53` | `4/4` | `-0.01% [-0.08, +0.01]` | `11.2%` |
| `BlockOpposed > 10 bps` | `113` | `95.58%` | `+5.39%` | `+$78.71` | `+3.38` | `$12.53` | `4/4` | `0.00%` *(0 blocked)* | — |
| `Boost 1.5x (Aligned >= 5 bps)` *(n=8)* | `113` | `95.58%` | `+5.46%` | `+$82.64` | `+3.53` | `$12.53` | `4/4` (`Nov30` worse) | `+0.07% [-0.04, +0.23]` | `87.6%` *(n=8, NS)* |

**Zero-Binance vs Spot-Filter Tradeoff Verdict (Upgrade #2)**:
- **REJECT** adding `delta_T0` spot filters or size boosts to `Pure-5m-L1+L0` or `Pure-15m-FLB`.
- Every strict filter (`>= 0 bps`, `>= 3 bps`, `BlockOpposed > 3 bps`) **loses money**; soft filters (`> 5 bps`) fire `0–1` times across `693` total windows; and the two tiny `1.5×` tail boosts (`n = 18` on 5m, `n = 8` on 15m) fail 95% statistical significance (`95% CI` crosses `0`), worsen worst-session DD (`S2_Nov29_PM`), and are directly refuted by the 2-year OOS matched-`z` Markov proof (`88.25%` vs `89.35%`). **KEEP 100% Zero-Binance purity.**

---

## 4. Upgrade #3 — Mid-Window Merge (`< 0.98`) Overlay vs `TP_LOCK @ 0.04` vs Pure Hold

### 4.1 Real Polymarket 1s Tape Comparison: `PreOpen-5m-MR` & `Pure-5m-L1`

| Strategy & Exit Policy (Real 1s Polymarket Tape) | `n` | Lock/Merge% | Avg Hold | Turnover | **Net EV/sh** | **ROI %** | Total PnL | **Sharpe** | MaxDD | Pos. Sess |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PreOpen-5m-MR` `P05/P95` (`entry 51.75¢`, `5 sh`)** | | | | | | | | | | |
| **Pure Hold (Current)** | `42` | `0.0%` | `300.0s` | `1.00×` | **`+14.92¢`** | **`+28.82%`** | **`+$31.33`** | `+2.03` | `$7.94` | — |
| `TP_LOCK @ 0.04` (Maker) | `42` | `66.7%` | `219.8s` | `1.37×` | `+14.63¢` | `+26.89%` | `+$30.73` | `+2.11` | `$8.14` | — |
| `Merge < 0.80` (Maker) | `42` | `78.6%` | `134.6s` | `2.23×` | `+6.56¢` | `+9.11%` | `+$13.78` | `+1.37` | `$6.10` | — |
| `Merge < 0.90` (Maker) | `42` | `85.7%` | `80.5s` | `3.73×` | `+4.54¢` | `+5.59%` | `+$9.53` | `+1.23` | `$3.80` | — |
| `Merge < 0.95` (Maker) | `42` | `88.1%` | `59.7s` | `5.03×` | `+3.58¢` | `+4.24%` | `+$7.53` | `+1.07` | `$3.95` | — |
| **`Merge < 0.98` (Maker)** | `42` | `88.1%` | `46.1s` | `6.51×` | **`+1.39¢`** | **`+1.61%`** | **`+$2.93`** | **`+0.44`** | `$4.59` | — |
| **`Merge < 0.98` (Taker)** | `42` | `88.1%` | `47.1s` | `6.37×` | **`+0.52¢`** | **`+0.59%`** | **`+$1.09`** | **`+0.17`** | `$4.90` | — |
| **`PreOpen-5m-MR` `D10/D90` (`entry 51.75¢`, `5 sh`)** | | | | | | | | | | |
| **Pure Hold** | `83` | `0.0%` | `300.0s` | `1.00×` | **`+6.08¢`** | **`+11.75%`** | **`+$25.24`** | **`+1.12`** | `$13.11` | — |
| `TP_LOCK @ 0.04` (Maker) | `83` | `56.6%` | `234.6s` | `1.28×` | `+5.02¢` | `+9.30%` | `+$20.84` | `+0.96` | `$13.31` | — |
| **`Merge < 0.98` (Maker)** | `83` | `85.5%` | `54.7s` | `5.49×` | **`-0.88¢`** | **`-1.02%`** | **`-$3.66`** | **`-0.37`** | `$8.67` | — |
| **`Merge < 0.98` (Taker)** | `83` | `84.3%` | `59.1s` | `5.08×` | **`-2.34¢`** | **`-2.70%`** | **`-$9.72`** | **`-0.97`** | `$13.00` | — |
| **`Pure-5m-L1` (`[0.75, 0.85]`, `n=460` windows, `@(2,3)s`)** | | | | | | | | | | |
| **Pure Hold** | `190` | `0.0%` | `246.0s` | `1.22×` | **`+5.44¢`** | **`+6.81%`** | **`+$51.66`** | **`+2.12`** | `$19.97` | `4/5` |
| **`TP_LOCK @ 0.04` (Current Live)** | `190` | `82.6%` | `136.9s` | **`2.19×`** | **`+4.47¢`** | **`+5.40%`** | **`+$42.51`** | **`+1.93`** | **`$18.44`** | **`4/5`** |
| `Merge < 0.92` (Maker) | `190` | `90.0%` | `77.5s` | `3.87×` | `+0.02¢` | `+0.02%` | `+$0.16` | `+0.01` | `$26.83` | `3/5` |
| `Merge < 0.95` (Maker) | `190` | `92.6%` | `59.0s` | `5.08×` | `-0.43¢` | `-0.46%` | `-$4.09` | `-0.28` | `$19.99` | `2/5` |
| **`Merge < 0.98` (Maker)** | `190` | `94.7%` | `39.9s` | `7.51×` | **`-1.48¢`** | **`-1.53%`** | **`-$14.09`** | **`-1.17`** | **`$24.65`** | **`2/5`** |
| **`Merge < 0.98` (Taker)** | `190` | `92.6%` | `53.3s` | `5.63×` | **`-1.14¢`** | **`-1.21%`** | **`-$10.87`** | **`-0.74`** | `$22.59` | **`2/5`** |

### 4.2 First-Principles Explanation (Why `Merge < 0.98` Systematically Destroys Directional Alpha)

Entering `Pure-5m-L1` at `avg_px = 0.790` (`eff_cost ≈ 0.80`) with `85.3%` true WR and posting a `Merge < 0.98` Maker bid on the opponent at `0.17` (`0.80 + 0.17 = 0.97`):
- Caps **94.7%** of trades at **`+3.0¢/sh`** profit (`1.00 - 0.97`).
- Leaves the **5.3%** of trades that immediately crash without touching opponent `<= 0.17` exposed to the **full `-80.0¢/sh` loss**.
- Exact expected value: `0.947 × (+3.0¢) + 0.053 × (-80.0¢) = +2.84¢ - 4.24¢ = -1.40¢/sh` (matching observed **`-1.48¢/sh`**!).
- Faster turnover (`7.51×`) does **not** help because (a) compounding negative EV loses faster, and (b) BTC 5m windows arrive at a fixed clock rate (`1` every `300s`), so releasing cash at `t = 40s` instead of `t = 137s` creates zero additional 5m windows.

**Verdict (Upgrade #3)**: **REJECT `Merge < 0.98`** on both `PreOpen-5m-MR` and `Pure-5m-L1`. **KEEP Pure Hold on `PreOpen-5m-MR`** and **KEEP `TP_LOCK @ 0.04` on `Pure-5m-L1+L0`** (retaining `82%` of Pure Hold's EV while cutting MaxDD `$19.97 → $18.44` and delivering `2.19×` concurrent multi-strategy capital release).

---

## 5. Concrete Engineering Next Steps（可执行落地路线）

1. **Zero changes to Live `Pure-5m-L1+L0` and `Pure-15m-FLB`** — both retain their 100% Zero-Binance architecture and current `TP_LOCK @ 0.04` tail lock.
2. **Zero trading changes to `PreOpen-5m-MR`** — retain `-70s..-65s` pre-TWAP Capped-FAK (`max_ask <= 0.51`) + Pure Hold.
3. **Wire `PreOpenTwapSemiLockAnalyzer` + `ShadowPreOpenMakerMergeSim` into `POLY-PAPER-BTC5M-PREOPEN` (Next PR)** — log the 5 checkpoints (`twap_m45s`, `twap_m30s`, `twap_m15s`, `twap_m5s`, `twap_0s`) and shadow Module B summary over 48–72h of live Polymarket CLOB tape to build an empirical distribution of real pre-open `fav_ask_edge`, MM repricing speed across volatility regimes, and passive fill toxicity without risking a single cent of live capital.
