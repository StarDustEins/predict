# BTC 4h alpha uplift — 2026-12-09

Read-only inventory of the working-tree manifest, the shared HAR-MR path at `interval_mins = 240`, and the two other 240-minute configs. No strategy source, config, or test was edited. No orders were sent. No production host was queried.

Source of truth for what is enabled: [`config/research/live_service_btc_hybrid_1h_har.json`](../../config/research/live_service_btc_hybrid_1h_har.json). That file wins over README claims.

## Lead table

| Strategy id | Mode | Participation | Win rate | PnL | Sample size | Top skip reason | Best proposed change |
|---|---|---|---|---|---|---|---|
| `POLY-HAR-BTC4H` (`HAR-MR-4h`) | **live, enabled**, budget `0.10`, risk group `low_risk` | not measured | not measured | not measured | not measured | not measured from fills. Structural clock block on every existing window is `pre_open` until `t_rel < 7200`. Whole-window drop in EST is `skip_utc_hour` on the 16:00 ET market (UTC start hour 21), 1 of 6 windows | Paper twin only: `entry_start_sec` / `min_open_sec` `7200 → 5760`, same `early_p_min = 0.72` and `min_taker_ev = 0.025`. Do not edit the live JSON |
| `Almach-4h-Paper` (no service id) | **off the manifest**. File exists, `paper_monitors` is `[]`, strategies list has no 4h Almach row | not measured (our process). Whale wallet figures are in the Almach doc and are not this slot | not measured | not measured | not measured | Config would block Mode A with `early_open_toxicity_guard` before `t_rel < 720` and `entry_cutoff` in the last `576s`. UTC skip list is empty | Do not promote. Optional later paper monitor of the existing JSON, after the HAR-MR paper twin has a tape |
| `POLY-TWAP-END-4H` (`TWAP-Endgame-4h`) | **off the working-tree manifest**. Working tree deletes [`config/research/btc_4h_twap_endgame_live.json`](../../config/research/btc_4h_twap_endgame_live.json) (`git status` shows `D`). `HEAD` still has the file and an older manifest that marked this id `live` | not measured | not measured | not measured | not measured | Engine block is `before_endgame_window` until `tau <= entry_last_sec`. The deleted config sets that to `1800` | Do not restore it to live. The README zero-liquidation sample is not in code or in the TWAP audit |

Only one 4h slot is enabled: `POLY-HAR-BTC4H`.

## What was checked

240-minute configs (`"interval_mins": 240`):

- [`config/research/btc_4h_har_mr_live.json`](../../config/research/btc_4h_har_mr_live.json) — on the manifest, `enabled: true`, `mode: live`.
- [`config/research/btc_4h_almach_paper.json`](../../config/research/btc_4h_almach_paper.json) — not on the manifest.
- `config/research/btc_4h_twap_endgame_live.json` — not in the working tree. Present at `HEAD`. Not on the working-tree manifest.

No other file under `config/` or `config/research/` sets `interval_mins` to 240. `config/research/live_service_btc_multi.json` and `config/research/paper_service_preopen_v2_core4.json` do not reference a 4h config.

Verified live HAR-MR-4h parameters match the noted set: `strategy_type = btc_1h_har_mr`, `interval_mins = 240`, `min_open_sec = 7200` on a `14400s` window, `entry_cutoff_sec = 180`, favorite band `0.68–0.94`, `clip_shares = 5`, `taker_fee_theta = 0.01`, `dynamic_sizing_enabled = true`, `max_session_loss_usdc = 14`. The nested `har_mr_1h` block repeats `entry_start_sec = 7200`, `entry_cutoff_sec = 180`, and the same band. Dynamic clip is pinned: `dynamic_min_clip_shares = dynamic_max_clip_shares = dynamic_max_net_shares_cap = 5`, and nested `order_size = max_net_shares = 5`.

Tests that touch this slot, and do not measure PnL: [`tests/test_market_intel_and_4h.py`](../../tests/test_market_intel_and_4h.py) (`eff_tau_min` at 0 / 7200 / 14400s, manifest load, intel sqlite), [`tests/test_har_mr_1h.py`](../../tests/test_har_mr_1h.py) (slot uses the Binance feed), [`tests/test_p0_dec8_fixes.py`](../../tests/test_p0_dec8_fixes.py) (`entry_min_price == 0.68`). There is no 4h lab script. `scripts/btc1h_alpha_lab.py` is the 1h study. `scripts/twap_endgame_backtest.py` loops `interval_mins in (5, 15)` only. `docs/research/almach_market_btc_1h_4h_1d.md` cites `scripts/almach_analyze_btc_long.py`; that file is not in the tree. This note does not add a script.

Local measurement: `data/` exists and is empty (`data/almach/` and `data/catalog/` are absent). No `*.db`, `*.sqlite`, or `*.parquet` under `data/`. Participation, win rate, PnL, and sample size for our 4h process are **not measured**. The manifest `db_path` is `/var/lib/poly-mm/trades.db`; that host was not opened.

## 1. How `interval_mins = 240` changes HAR-MR versus the 1h config

Both slots call `Btc1hHarMrStateMachine` in [`src/poly_mm/har_mr_1h.py`](../../src/poly_mm/har_mr_1h.py). `HarMr1hStrategy` copies `params.interval_mins` into `Btc1hHarMrParams`. Window length is the instrument's `expiration_ns - start_ns`, with `start_ns = max(activation_ns, end_ns - interval_mins * 60s)` in [`src/poly_mm/strategy.py`](../../src/poly_mm/strategy.py). Fair value uses that duration. The 4h market is loaded by Gamma series `10331` because 4h windows are ET-aligned, not UTC slugs ([`src/poly_mm/node.py`](../../src/poly_mm/node.py)). Documented slugs land on the 4-hour ET grid: `btc-updown-4h-1796432400` is 20:00 ET, `1796461200` is 04:00 ET, `1796475600` is 08:00 ET (`docs/research/almach_market_btc_1h_4h_1d.md`, `docs/research/fp_01_topology_and_coupling.md`). That is 6 windows a day. The 1h book has 24. Those 6 are structurally rare. Gates below skip windows, or time inside windows, that already exist.

`eff_tau_min` is the one duration branch in the math. For `duration_sec <= 3605` it uses the 60-minute Train profile `EFF_TAU_BY_MIN`. For a 4h window, remaining time above 60 minutes is raw minutes (`tau_sec / 60`). The last hour calls the 1h profile. At `t_rel = 7200` on a 14400s window, effective tau is exactly 120 minutes (`tests/test_market_intel_and_4h.py`). The 1h profile at minute 30 still has about 29.4 variance-minutes left, so this branch is not the participation bottleneck. Compression matters only in the final minutes (minute 50 of the 1h profile leaves about 8.1 variance-minutes).

Pre-open MR is the same 1h feature set on both horizons: lagged `r_0_15`, `r_15_60`, `r_60_240`, and 60-minute OFI, with `beta_mr = -0.0681`. The adjustment is `beta_mr * mr_comp * sqrt(min(60, etau) / 60)`, so on a 4h window it is already at full 1h strength whenever more than 60 minutes remain. It is not scaled to a 4h pre-open return. Anchor lookup is the 1m bar at `window_start_ms`. ET 4h starts in EST fall on UTC hours (01, 05, 09, 13, 17, 21), so the hour-open map can anchor them. `fail_open_pure_poly` is false, so a missing bar blocks entries instead of falling back to the book.

Top-level `min_open_sec` does **not** veto orders. The state machine uses nested `entry_start_sec`. Top-level `min_open_sec` only delays dynamic-sizing refresh (`strategy.py`). Both are 7200 today, so they match. Top-level `entry_cutoff_pct = 0.985` is also unused here. `StrategyParams.max_entry_elapsed_sec` would stop a classic engine at `min(14400 - 180, 14400 * 0.985) = 14184s` (last 216s). HAR-MR stops on `tau <= 180` only.

### Predicates that skip a 4h window or the rest of a tick

Order inside `on_book_update`. Names are the `blocked_by_reason` keys.

| Predicate | 4h live value | Versus 1h live ([`btc_1h_har_mr_taker.json`](../../config/research/btc_1h_har_mr_taker.json)) | What it does to a window that exists |
|---|---|---|---|
| `skip_utc_hour` | start hour in `(0, 20, 21)` | 1h uses `(0, 8, 16)`, the funding hours that lost `-2.10¢/sh` in the 1h OOS session table | Whole window, every tick. In EST this hits UTC 21 only: the 16:00–20:00 ET market, 1 of 6. UTC 0 and 20 are not EST 4h starts, so two of the three hours are dead in winter. In EDT, UTC 20 and UTC 0 are real starts (16:00 ET and 20:00 ET), so 2 of 6 drop, and settlement hour 0 also matches the 16:00 ET end |
| `skip_settlement_hour` | end hour in `(0,)` | 1h uses `(0, 8, 16)`, same as its start list, because a 1h window's start hour equals its end hour | EST 4h ends are 05, 09, 13, 17, 21, 01. Hour 0 never matches. Dead gate in winter. Live in EDT on the window that ends at 00:00 UTC |
| `max_entries` | `max_entries_per_window = 1` | same | After one build fill the window cannot add |
| `max_inventory` | 5 shares | 1h cap is 8 | Same effect at the 5-share cap |
| `entry_cutoff` | `tau <= 180` | 1h uses 120 | Last 180s of every 4h window. 1.25% of the clock, versus 3.3% on 1h |
| `pre_open` | `t_rel < 7200` | 1h uses 1800 of 3600, the same 50% fraction | Every tick of the first half. This is the dominant skip of time inside a window that was not hour-skipped. It is not a structural absence of the window |
| `invalid_book` | both legs need `0 < bid < ask < 1` | same | Tick skip |
| `complement_desync` | `\|up_bid + dn_ask - 1\| >= 0.015` | same constant `_DESYNC_THR` | Tick skip, no cancel |
| `spot_open_missing` / `spot_stale` | anchor required; spot age `<= 5s`; fail-open **off** | 1h fail-open is also off in the live JSON (code default is on) | Tick skip. No pure-book fallback |
| `wide_spread` | `ask - bid > 0.03` | same | Side skipped; both sides records `wide_spread` |
| `price_out_of_band` | ask in `[0.68, 0.94]`, ask `< 0.99`, and `p_side >= dynamic_p_min` | 1h band is `[0.66, 0.94]`; ramp is `0.72 → 0.66` from 1800s to 2700s | 4h ramp is `0.72` at 7200s to `0.68` at 10800s, then flat. For the first hour of the entry slice the probability floor is 0.72, above the 0.68 price floor |
| `insufficient_ev` | `p_side - effective_taker_ask >= 0.025` with `theta = 0.01` | 1h uses `0.020` | Fee at 0.78 is `0.00172`. Clearing 2.5¢ of edge needs `p_side >= 0.807` at that ask. At 0.90 the hurdle is `0.926`. At 0.94 it is `0.966` |
| `book_obi_adverse` | OBI `< -0.55` | same | After a side is chosen |
| `iv_rv_spike` | `iv_rv60_ratio > 1.60` when DVOL is fresh | 1h uses `1.45` | 4h is slightly looser |
| `ret_5m_exhaustion` | signed 5m return `> 55` bps | 1h uses 45 bps | 4h is slightly looser |
| `perp_ofi_chase` | signed `perp_ofi_15m > 0.24` | 1h uses 0.22 | 4h is slightly looser |
| `session_loss_limit` | epoch PnL `<= -14` USDC | 1h cap is 18 | Service gate in `can_open_new_risk`, not a window `blocked_by_reason` |

At `sigma = 6` bps (the config default, before HAR and the DVOL blend), Gaussian `p = 0.72` needs about a 38 bps move from the window open when `etau = 120`, and `p = 0.68` needs about 22 bps when `etau = 60`. The 0.35 DVOL blend (`dvol_vol_weight`; 1h uses 0.25) raises sigma when DVOL is fresh and makes those hurdles larger. `use_rv60_vol_floor` and `use_student_t_cdf` are on for both.

Stake and exit for the live slot: one capped-FAK buy, then hold to settlement. `sl_enabled` and `tp_lock_enabled` are false. `on_spot_tick` returns `[]` (no micro-cancel). Merge runs only if both legs are held, which a one-sided entry does not produce. Odds-aware and Kelly sizing are configured (`kelly_fraction = 0.25`) but `odds_and_kelly_shares` returns the cap when `min_order_shares` equals the cap, so the clip stays 5 shares. Session halt is about three full losses at a 0.78 ask (`5 * 0.78 ≈ 3.9` USDC before the tiny fee).

1h OOS context, which this 4h JSON partially copies and then tightens (`docs/research/btc1h_alpha_report.md` §4.2, Strict OOS, not a 4h sample): funding-hour taker `2100s..3480s`, band `[0.65, 0.95]`, edge `>= 2.0¢` was `n = 1,631`, win rate `84.7%`, `+5.17¢/sh`. The same rule at `1440s` (40% of the hour) was `n = 2,079`, win rate `82.3%`, `+4.77¢/sh`, Sharpe `+5.85` versus `+5.96` at the later slice. The published dynamic early sleeve (`p` floor 0.45 rising to 0.75) had the most total profit and still `+2.25¢/sh` when the book already knew HAR-Merton, at win rate `67.5%`. Intra-hour path features had no incremental OOS edge once HAR vol was in the model. Those numbers are 1h windows. They are not 4h participation.

## 2. TWAP-endgame 4h

README still says `POLY-TWAP-END-4H` is live on `btc_4h_twap_endgame_live.json`, last 30 minutes, 60s TWAP, series `10331`, 2 years, `4,397` windows, `0.000%` liquidation. The working-tree manifest does not list that id. The JSON is deleted in the worktree and present at `HEAD`.

What is still in code: `TwapEndgameParams.entry_last_sec` allows up to 3600s, so 1800s is representable. The deleted `HEAD` config does set `entry_last_sec = 1800`, `twap_window_sec = 60`, `min_z_score = 3.0`, `basis_buffer_bps = 6`, `basis_sigma_bps = 2`, band `[0.95, 0.985]`, maker preferred, taker only when `tau <= 300`. The state machine holds a single shot and does not merge. Skip names on that path are `before_endgame_window`, `endgame_cutoff`, `z_below_threshold`, `p_true_below_threshold`, `no_positive_ev_price`, plus book and anchor guards.

What is not in code or in the audit: `docs/research/twap_endgame_report.md` reports 5m and 15m only. Its "zero blowup" lines are `0.000% / 0.008% / 1.763%` on 5m at `z >= 3` with a 6+2 bp basis buffer, and it says real books are already at `$1.00` on `99.2%` (5m) to `100%` (15m) of those signals, so fills are a fraction of a percent of windows. `scripts/twap_endgame_backtest.py` never builds a 240-minute window. The string `4,397` and the 4h `0.000%` line appear in `README.md` and nowhere else. The manifest wins: the slot is off.

A second defect in the deleted config: nested and top-level `taker_fee_theta` are `0.05`. The 1h/4h fee schedule used everywhere else in this research set is `0.01` (`docs/research/almach_market_btc_1h_4h_1d.md`, and the live HAR-MR JSON). Restoring that file unchanged would charge the 5m/15m fee on a 4h taker.

## 3. Local performance

Not measured. Paths checked: `data/`, `data/almach/`, `data/catalog/`, and a filename search for sqlite and parquet under the repo data tree. `data/` is an empty directory. No query was run against `/var/lib/poly-mm/trades.db`.

Whale 4h figures below are from [`docs/research/almach_market_btc_1h_4h_1d.md`](almach_market_btc_1h_4h_1d.md). They describe wallet `0x3725…ad88`, not `POLY-HAR-BTC4H`. The cited replay script and `data/almach/` are not in the tree, so they were not recomputed.

## 4. Per-strategy report

### `POLY-HAR-BTC4H` — live

Enters only when every gate in the table above is clear, then sends one `PlaceTakerBuy` of 5 shares, limit capped so the slipped price still clears `min_taker_ev`. Holds to expiry. No stop, no take-profit.

Participation, win rate, PnL, sample size: **not measured**.

Dominant skip of clock time on windows that exist: `pre_open` (`entry_start_sec = 7200`). Dominant whole-window skip in EST (today's offset, 2026-12-09): `skip_utc_hour` for UTC 21. Which of `insufficient_ev`, `price_out_of_band`, or the intel vetoes rejects the most ticks after `t_rel = 7200` was not counted. There is no `blocked_by_reason` sample on disk.

### `Almach-4h-Paper` — config only

Would enter Mode A as a maker from `t_rel >= 720` until `tau <= 576`, band `[0.65, 0.96]`, BS edge `>= 0.02`, late-trap floor 0.80 in the last 900s, TP lock when the opposite bid is `<= 0.15` and margin is `>= 0.06`. Mode B (underdog `[0.15, 0.42]`, edge `>= 0.025`, pair cost `<= 0.94`) can start at the same 720s and stops adding 2880s before the end. Hard stop is on (`0.22` loss and opposite ask `>= 0.58`, or a `0.35` force). Soft stop is off. Clip 5, max net 15 (Mode B max net 10), session loss 22, dynamic sizing off. `mode_a_skip_utc_hours` is empty. Not scheduled.

Our participation, win rate, PnL, sample size: **not measured**.

External wallet, same doc, not our fills: lifecycle 945 markets, cost `$529,948`, gross `+$15,160`, ROI `2.86%`, market win rate `58.62%`, dual-leg share `85.5%` (2026-05-22 through 2026-12-07). Fourteen-day slice: 76 settled markets, net `+$1,989.5`, net ROI `+3.67%`. Median first fill at `17.2%` of the window. Open and add taker share `0%`; about `89%` of 4h taker notional was a stop. `PairCost < 1` on 32 markets made `+$5,475`. Those facts motivate an early maker-and-merge sleeve. They are not a measurement of this JSON.

### `POLY-TWAP-END-4H` — removed from the working tree

If the `HEAD` config were loaded, it would quote only in the last 1800s, require `z >= 3` and `p_true >= 0.975`, and prefer a maker bid inside `[0.95, 0.985]`. One shot, hold to expiry. Participation, win rate, PnL, sample size: **not measured**. The 5m/15m audit's fill rate under the same z and basis shield is the reason not to expect this sleeve to raise 4h participation.

## 5. Signals present and unused on the 4h path

Used on the live 4h path already: HAR-Parkinson sigma, RV60 floor, 35% DVOL blend, Student-t CDF, pre-open MR composite, book OBI, IV/RV veto, 5m exhaustion veto, 15m perp OFI veto, Kelly math that cannot change the 5-share clip.

Present and unused by `har_mr_1h.py` (no reads of these fields):

- `cb_prem_z_4h` and `coinbase_prem_bps`. Computed in [`src/poly_mm/intel.py`](../../src/poly_mm/intel.py) from a 4h Coinbase-versus-Binance premium, persisted on `intel_snapshots`, and consumed by 15m pure-poly as `up_lead_min_cb_prem_z_4h` ([`config/research/btc_15m_pure_poly_live.json`](../../config/research/btc_15m_pure_poly_live.json) sets `-0.75`). The 4h strategy never sees the 4h premium z.
- `spot_ofi_5m`, `spot_ofi_15m`, `spot_ofi_1h`, `perp_ofi_5m`, `perp_spot_basis_bps`, `dbasis_5m_bps`, `er_30m`, `vol_regime`. The hub fills them. HAR-MR uses only `dvol_1m_bps`, `iv_rv60_ratio`, `btc_ret_5m_bps`, and `perp_ofi_15m`.
- The 1h report's early pre-open sleeve (minutes 1–15 of a 1h window, band `[0.40, 0.65]`, edge `>= 1.5¢`). That is the slice that still made `+2.42¢/sh` against an adversarial book. The 4h engine cannot express it: `pre_open` is hard until halfway, and the price floor is 0.68.
- Almach 4h timing and inventory cycle in the long-horizon doc: first fills near 17% of the window, multi-cycle merge, BS edge rather than spot continuation. The paper JSON encodes a version of that and is not scheduled. Maker flow after the fill was flat to negative in spot (`4h` maker `+15m` spot `-13.78` bps in that doc), so a taker chase of the same path is not the same trade.
- 4h-specific features inside `scripts/btc1h_alpha_lab.py` (`ret_4h_pre`) and `scripts/btc15m_spot_alpha_lab.py` (a 15m/1h/4h tanh score). They are research features for other horizons. The 1h ablation said path shape added nothing once HAR vol was in. Do not port those path gates onto 4h.

Not useful as an uplift: another last-slice filter. The live slot already trades only the second half, and only when a favorite clears 2.5¢ after fees. Tightening `entry_max_price`, raising `min_taker_ev`, or turning TWAP-endgame back on raises win rate by skipping more windows. That fails the joint goal.

## 6. Ranked next edits

No edit below is a live promotion. `POLY-HAR-BTC4H` stays on `btc_4h_har_mr_live.json` until a paper sample falsifies or supports a change. Split: edits 1–3 are new paper JSON only. Edit 4 is a code candidate that must default to today's 1h behavior. Edit 5 is a paper manifest row for a file that already exists.

1. **Paper config. Highest expected value.** Clone the live JSON to a new paper file (do not edit `btc_4h_har_mr_live.json`). Set top-level `min_open_sec`, nested `entry_start_sec`, and `fail_open_entry_start_sec` from `7200` to `5760` (40% of 14400s, the same fraction as the 1h OOS `1440/3600` cell). Leave `early_p_min = 0.72`, `late_p_min = 0.68`, `ramp_end_sec = 10800`, `min_taker_ev = 0.025`, and the band `[0.68, 0.94]`. Direction: earlier, not looser on probability or edge. Why participation rises: any window whose open-to-spot move already clears `p >= 0.72` between 5760s and 7200s can trade; today `pre_open` deletes that hour even when the model is willing. Why win rate should not be bought by silence: the new trades face the same 0.72 floor as the first hour of the current slice, so they are not the 0.45-floor coin flips. The 1h cell at this fraction was still `82.3%` and `+4.77¢/sh` (`n = 2,079`), against `84.7%` at the later peak. A small win-rate dip is what that grid showed; a dip past a few points, or negative cents, kills the idea. Falsifier: on a causal 4h replay, trades with `5760 <= t_rel < 7200` have win rate more than 3 points below the `t_rel >= 7200` cohort, or mean cents per share `<= 0` after `theta = 0.01` and 2¢ of slip. Also falsified if the added set is empty, which would mean the clock was not the binding gate.

2. **Paper config, separate from edit 1.** On that paper file only, set `skip_utc_hours` from `[0, 20, 21]` to `[]` (or drop `21` alone) and set `skip_settlement_utc_hours` from `[0]` to `[]`. Direction: stop deleting the 16:00 ET window. The 1h funding bleed was hours 00/08/16 at `-2.10¢/sh` and win rate `77.7%` (`n = 282`). Late US `21–23 UTC` in that same table was still `+3.38¢/sh`, win rate `82.2%` (`n = 292`). The 4h list does not remove 08 or 16 UTC starts; in EST it removes a session the 1h study did not mark as the loss bucket, and it leaves the dead hours 0 and 20 in the file. Participation rises by up to one window in six. Win rate rises if that window's favorite edge is in the same band as the five traded sessions and the current book is thinned by a non-informative skip. Falsifier: the UTC-21-start 4h cohort has `<= 0` cents per share or win rate under `70%`. Do not copy this onto the 1h JSON. The 1h funding skip is a different predicate and was negative-EV in that study.

3. **Paper config.** Set nested `dvol_vol_weight` from `0.35` to `0.25` (the 1h live value) in the paper file only. Direction: less implied-vol blend. A heavier blend inflates sigma, shrinks `|z|`, and pushes marginal favorites into `insufficient_ev` or under `dynamic_p_min`. The 1h OOS winner was HAR-Parkinson plus the decay profile, not a 35% DVOL mix. If the extra weight is miscalibration, the trades it currently refuses are high-probability favorites, so taking them raises both the count of windows and the win rate of the traded set. Falsifier: the `0.25` book wins less often than the `0.35` book, or the incremental trades have negative cents per share. If that happens, keep 0.35.

4. **Code candidate, 4h-gated, paper config to turn it on.** In `fair_value`, the MR term caps at 60 minutes of tau. Add an optional parameter, default `60`, so 1h behavior and the 1h JSON stay unchanged. A 4h paper config may set it above 60 so the pre-open composite, which is the only 1h edge that survived an adversarial book (`+2.42¢/sh` in Regime C, band `[0.40, 0.65]`, first 15 minutes), can move `p_side` before the last hour. Pair it with a second entry band that is allowed only when `t_rel < 5760`, `0.40 <= ask <= 0.65`, and edge `>= 0.015`. That is an intra-window add, not another endgame filter. Why both rates can rise together: this sleeve is a different trade from the favorite. Blended settlement win rate will fall toward the 1h early-sleeve `55.8%` if you pool them, so judge the sleeve on its own win rate and on cents per share, and judge participation on windows where either sleeve trades. The edit fails if the early sleeve's own win rate is below `50%` after fees or its cents per share are `<= 0`. It also fails if implementing it requires changing the 1h default. Do not ship the 0.45 floor onto the favorite band. That 1h dynamic row bought PnL with a `67.5%` win rate and is the wrong tool for the joint target.

5. **Paper manifest row, no logic change.** Point a paper id at the existing `btc_4h_almach_paper.json` and leave HAR-MR live untouched. Mode A already opens at 720s (5% of the window), which is the region the live taker cannot see, and the wallet study's 4h profit was maker BS edge plus merge, not a late favorite take. Participation of this sleeve should exceed the live taker because the clock gate is 720s and 576s, not 7200s and 180s. Do not expect favorite-taker win rates. The wallet's market win rate was `58.62%` on 945 markets and the 14-day underdog band `[0.10, 0.50)` was about `+0.26%` ROI, while `[0.60, 0.70)` was `+19.27%`. Falsifier: after 30 settled paper windows, net ROI `<= 0`, or the fraction of windows with a fill is no higher than the HAR-MR paper twin. Our clip is 5 shares against that wallet's 4h p90 of 600, so a pass here still would not justify live size.

Rejected: restoring `POLY-TWAP-END-4H`. It is an endgame-only gate, the zero-liquidation 4h sample is not in the audit, and the deleted config uses the wrong fee theta. A paper shadow is optional only after `taker_fee_theta` is set to `0.01`, and only to measure fill rate, not to raise it.

## Close

Ready for implementation: **no**. There is no local 4h tape, and the live slot should not move until edit 1 is replayed.

Single highest-EV next edit: a paper clone of `config/research/btc_4h_har_mr_live.json` with `entry_start_sec` and `min_open_sec` set to `5760`, probability floor and `min_taker_ev` unchanged. Falsify on the `5760–7200s` cohort before any live edit.

`git status --short` at the end of this note is below. The tree was already dirty before this file existed. `scripts/preopen_slow_alpha_lab.py` showed up untracked while this note was being written and was left in place. Nothing else was reverted, because a restore would discard unrelated work. The only file this task wrote is `docs/research/horizon_4h_alpha_uplift_20261209.md`.

```
 M config/research/btc_15m_pure_poly_live.json
 M config/research/btc_1h_har_mr_taker.json
 D config/research/btc_1h_twap_endgame_live.json
 D config/research/btc_4h_twap_endgame_live.json
 D config/research/btc_5m_preopen_mr_paper.json
 D config/research/btc_5m_v5_compound_v2.json
 M config/research/live_service_btc_hybrid_1h_har.json
 M src/poly_mm/analytics/__init__.py
 M src/poly_mm/analytics/catalog_backtest.py
 M src/poly_mm/api/queries.py
 M src/poly_mm/api/schemas.py
 M src/poly_mm/api/server.py
 M src/poly_mm/backtest.py
 M src/poly_mm/cli.py
 M src/poly_mm/config.py
 M src/poly_mm/data/catalog.py
 M src/poly_mm/har_mr_1h.py
 M src/poly_mm/node.py
 M src/poly_mm/ops/__init__.py
 M src/poly_mm/ops/lifecycle.py
 M src/poly_mm/paper.py
 M src/poly_mm/preopen_mr_5m.py
 M src/poly_mm/pricing.py
 M src/poly_mm/pure_mm.py
 M src/poly_mm/risk_allocator.py
 M src/poly_mm/service.py
 M src/poly_mm/sizing.py
 M src/poly_mm/state_machine.py
 M src/poly_mm/storage.py
 M src/poly_mm/strategies/__init__.py
 M src/poly_mm/strategies/base.py
 M src/poly_mm/strategies/favorite_mm/strategy.py
 M src/poly_mm/strategies/har_mr_1h/strategy.py
 M src/poly_mm/strategies/mtf_sniper/strategy.py
 M src/poly_mm/strategies/preopen_mr_5m/strategy.py
 M src/poly_mm/strategies/pure_poly/strategy.py
 M src/poly_mm/strategies/registry.py
 M src/poly_mm/strategies/twap_endgame/strategy.py
 M src/poly_mm/strategy.py
 M src/poly_mm/telegram.py
 M tests/test_har_mr_1h.py
 M tests/test_multi_strategy_live.py
 M tests/test_nt_strategy_registry.py
 M tests/test_ops_and_checkpoint_restart.py
 M tests/test_portfolio_risk_allocator.py
 M tests/test_service_orchestration.py
 M tests/test_sniper_config.py
 M tests/test_strategy_core.py
 M tests/test_telegram_templates.py
 M tests/test_web_api.py
 M tests/test_zero_binance_runtime.py
 M web/eslint.config.mjs
 M web/next.config.ts
 M web/package.json
 M web/src/app/ops/page.tsx
 M web/src/app/risk/page.tsx
 M web/src/components/layout/app-shell.tsx
 M web/src/components/providers.tsx
 M web/src/lib/api.ts
 M web/src/lib/fallback-data.ts
 M web/src/lib/types.ts
 M web/tsconfig.json
?? config/research/btc_15m_almach_paper.json
?? config/research/btc_15m_convex_rev_live.json
?? config/research/btc_15m_convex_rev_paper.json
?? config/research/btc_15m_preopen_v2_paper.json
?? config/research/btc_15m_regime_mm_paper.json
?? config/research/btc_1d_almach_paper.json
?? config/research/btc_1h_almach_paper.json
?? config/research/btc_4h_almach_paper.json
?? config/research/btc_4h_har_mr_live.json
?? config/research/btc_5m_almach_live.json
?? config/research/btc_5m_almach_paper.json
?? config/research/btc_5m_classic_dec6_live.json
?? config/research/btc_5m_classic_dec6_paper.json
?? config/research/btc_5m_convex_rev_live.json
?? config/research/btc_5m_convex_rev_paper.json
?? config/research/btc_5m_preopen_v2_paper.json
?? config/research/btc_5m_preopen_v3_ma_paper.json
?? config/research/btc_5m_regime_mm_live.json
?? config/research/btc_5m_regime_mm_paper.json
?? config/research/eth_15m_preopen_v2_paper.json
?? config/research/eth_5m_preopen_v2_paper.json
?? config/research/eth_5m_preopen_v3_ma_paper.json
?? config/research/paper_service_preopen_v2_core4.json
?? docs/research/almach_btc5m_entry_pricing_secrets.md
?? docs/research/almach_btc5m_state_machine_secrets.md
?? docs/research/almach_deep_strategy_master.md
?? docs/research/almach_macro_evolution_cashflow.md
?? docs/research/almach_market_altcoins.md
?? docs/research/almach_market_btc_1h_4h_1d.md
?? docs/research/almach_market_btc_5m_15m.md
?? docs/research/alpha_convex_reversal_report.md
?? docs/research/alpha_regime_mm_report.md
?? docs/research/btc5m_head_to_head_gap_attribution.md
?? docs/research/btc5m_our_strategies_audit.md
?? docs/research/btc5m_vs_almach_master_diagnosis.md
?? docs/research/convex_00_master_blueprint.md
?? docs/research/convex_01_btc_eth_ma_bounce_2yr.md
?? docs/research/convex_02_swing_tp_mechanics.md
?? docs/research/convex_03_real_clob_replay.md
?? docs/research/convex_04_alt_triggers_and_sizing.md
?? docs/research/horizon_4h_alpha_uplift_20261209.md
?? docs/research/preopen_v2_alpha_report.md
?? docs/strategy_base_architecture.md
?? scripts/deploy_web.sh
?? scripts/preopen_slow_alpha_lab.py
?? scripts/safe_deploy.sh
?? src/poly_mm/almach_btc5m.py
?? src/poly_mm/analytics/parity.py
?? src/poly_mm/convex_reversal.py
?? src/poly_mm/intel.py
?? src/poly_mm/ops/replay.py
?? src/poly_mm/promotion.py
?? src/poly_mm/regime_mm.py
?? src/poly_mm/strategies/almach_btc5m/
?? src/poly_mm/strategies/convex_reversal/
?? src/poly_mm/strategies/protocols.py
?? src/poly_mm/strategies/regime_mm/
?? tests/test_almach_btc5m.py
?? tests/test_almach_multi_interval.py
?? tests/test_backtest_live_parity.py
?? tests/test_convex_reversal.py
?? tests/test_framework_invariants.py
?? tests/test_market_intel_and_4h.py
?? tests/test_p0_dec8_fixes.py
?? tests/test_preopen_v2.py
?? tests/test_regime_mm.py
?? tests/test_strategy_base_protocols.py
?? tests/test_tg_hourly_and_format.py
?? web/.gitignore
?? web/scripts/
```
