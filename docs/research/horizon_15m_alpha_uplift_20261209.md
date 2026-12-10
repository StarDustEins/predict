# BTC 15m alpha uplift — 2026-12-09

Read-only inventory of the working-tree manifest, the three enabled 15-minute slots, and the 15-minute configs that are not scheduled. No strategy source, config, or test was edited. No orders were sent. No production host was queried. No live flag is proposed.

Source of truth for what is enabled: [`config/research/live_service_btc_hybrid_1h_har.json`](../../config/research/live_service_btc_hybrid_1h_har.json). That file wins over the README production table.

## Lead table

| Strategy id | Mode | Participation | Win rate | PnL | Sample size | Top skip reason | Best proposed change |
|---|---|---|---|---|---|---|---|
| `POLY-LIVE-CREV15M` (`ConvexRev-15m`) | **live, enabled**, budget `0.08`, `use_binance_feed: true` | Strict OOS **38/84** windows. Train **24/77**. Raw tape (spot missing on 51/84) **15/84**. Live 6-share participation: not measured | Strict OOS **39.5%** at avg ask 0.35 (payoff 1.80x). Train 50.0%. Raw tape 33.3%. A low win rate is the payoff design | Strict OOS **+$14.01** / +10.3% ROI at **10 shares**, MaxDD $24.20, trade Sharpe +0.07. Train +$41.48. Raw tape **-$3.94**. Live 6-share PnL: not measured | 84 strict OOS windows after 2026-12-07 19:00 UTC, plus 77 train. Source [`docs/research/alpha_convex_reversal_report.md`](alpha_convex_reversal_report.md). Not re-run: `live_trades_20261209.db` is not in this repo | Histogram: not measured. Binding structural gates are `price_out_of_band`, `no_snapback_impulse`, `insufficient_ev`. Clock is **not** a one-tick window | No live edit. No paper edit has published trade counts and a win rate. Wider `entry_max_price` raised OOS PnL and left win rate unpublished. Do not turn profit-lock on |
| `POLY-PURE-BTC15M` (`Pure-15m-FLB`) | **paper, enabled**. `use_binance_feed: false`. Telegram notifies off. Also referenced by `live_service_btc_multi.json` | Book-lab current analogue **82/227 (36.1%)** through Dec 7. Convex-report strict OOS **13/84**. Regime-report live-cfg OOS **10/58**. Production skip histogram: not measured | Book-lab analogue **97.6%** (80W/2L). Convex-report OOS **69.2%**. Regime-report OOS **80%** (8W/2L). These are different samples | Book-lab analogue **+$31.13** / +4.06% ROI, flat 10 shares, MaxDD $9.52. Convex-report OOS **-$30.45**. Regime-report OOS **-$13.36**. Production dynamic-sizer PnL: not measured | Book lab n=227 deduped windows, this session. Convex report n=84. Regime report n=58 clean Dec 8 windows | Production reason histogram: not measured. On the analogue, moving the open from 360s to 240s is the only ablation that adds trades without adding a loss | **Paper config only.** `pure_poly.entry_start_sec` `360 → 240` and top-level `min_open_sec` `355 → 240`. Keep the 0.90 floor, 30s hold, flips ≤ 1, cutoff 120s |
| `POLY-PAPER-RGMM15M` (`Regime-MM-15m`) | **paper, enabled**, `use_binance_feed: true`, Telegram off | Train **19/107**. Clean OOS **6/58** under the report's `rv >= 9.5` ChopFlat gate. Shipped JSON uses `min_trend_rv_bps = 6.5`: participation at 6.5 is not measured | Train **78.9%** (15W/4L). OOS **50%** (3W/3L). Combined 18W/7L = 72% on 25 trades | Train **+$10.85** / +15.70%. OOS **-$5.36** / -23.98%, MaxDD $7.25, Sharpe -1.51. Combined +$5.49. Source [`docs/research/alpha_regime_mm_report.md`](alpha_regime_mm_report.md). Not re-run | 107 train + 58 clean OOS (frozen-book outage 08:00–15:59 UTC excluded) | **`low_vol_chop_flat`**: stood down **52/58 (89.7%)** OOS windows under the published 9.5 gate | No joint-rate edit. Do not enable chop extreme-EV. Re-measure 6.5 vs 9.5 before any parameter edit. Restoring 9.5 cuts participation |
| `TWAP-Endgame-15m` (no service id) | **off every service manifest** found. File [`config/research/btc_15m_twap_endgame_live.json`](../../config/research/btc_15m_twap_endgame_live.json) exists. README still lists `POLY-TWAP-END-15M` as live | Real tape at the safe point is **1 fill or 0**, depending on latency. Participation under 0.5% of ~225 windows. Source [`docs/research/twap_endgame_report.md`](twap_endgame_report.md). Not re-run | 100% on 1 trade where a fill exists. That is a win rate bought by almost never trading | `+$0.095` at `(0,0)s` taker, `min_z=3.0`, basis 6+2. Strict 1–5s latency: **$0.00** | 225 real BTC 15m windows in that report; 70,372 windows in the 2-year stress | Asks are already `$1.00` once `z_cons >= 3.5` (1882/1882 ticks). `z_below_threshold` / no positive EV after that | Do not schedule it. Loosening `min_z` or the basis buffer adds blowups. Fails the joint test |
| `Sniper-15m-v2` and the other `mtf_sniper` 15m files | **off the hybrid manifest**. Not referenced by `live_service_btc_multi.json` or `paper_service_preopen_v2_core4.json` | Old forensics sniper: **4/33** traded. Current v2 file: not measured | Old sniper 3W/1L. Current file: not measured | Old sniper **+$0.61**. Current file: not measured | 33 windows in [`docs/research/btc_15m_1h_live_forensics.md`](btc_15m_1h_live_forensics.md), before the current pure taker config | Old run: 29/33 flat. Mechanism today is the wrong sign, not a clock | Do not arm. Two-year continuation at `\|MTF\| >= 0.35` is **46.64%** (z = -13.9σ). `sniper_trend_drift_z_scale = 0.22` points the wrong way |

Only three 15-minute slots are enabled: `POLY-LIVE-CREV15M` (live), `POLY-PURE-BTC15M` (paper), `POLY-PAPER-RGMM15M` (paper).

## What was checked

15-minute configs:

- On the hybrid manifest: [`btc_15m_convex_rev_live.json`](../../config/research/btc_15m_convex_rev_live.json), [`btc_15m_pure_poly_live.json`](../../config/research/btc_15m_pure_poly_live.json), [`btc_15m_regime_mm_paper.json`](../../config/research/btc_15m_regime_mm_paper.json).
- Present, not on any service manifest found by a config-path search: `btc_15m_convex_rev_paper.json`, `btc_15m_pure_taker_hold.json`, `btc_15m_pure_maker_flb.json`, `btc_15m_twap_endgame_live.json`, `btc_15m_mtf_sniper_live_v2.json`, `btc_15m_almach_paper.json`, `config/btc_15m.json`, `config/btc_15m_mtf_sniper_paper.json`, `config/btc_15m_mtf_sniper_micro_live.json`, `config/btc_15m_mtf_sniper_compounding.json`.
- On [`paper_service_preopen_v2_core4.json`](../../config/research/paper_service_preopen_v2_core4.json) only: `btc_15m_preopen_v2_paper.json`, `eth_15m_preopen_v2_paper.json`. Left alone. The 5-minute PreOpen probe was not touched.
- `live_service_btc_multi.json` also points `POLY-PURE-BTC15M` at the same pure JSON. It does not enable convex, regime, TWAP, or sniper.

README lines 35 and 118–121 still call Pure-15m the live $36 book and `POLY-TWAP-END-15M` a live 180s harvester. The manifest does not. [`docs/strategy_alignment_gap_analysis.md`](../strategy_alignment_gap_analysis.md) is a Dec 5 favorite-MM autopsy (quote crosses, spot-shock, merge). Those predicates are not the convex, regime, or current pure state machines. Settlement in that note is a 60s TWAP, which still matters for TWAP-endgame and is not a reason to revive favorite-MM.

Search of `src/` and `scripts/` for `v3.8`, `v38`, `置信`, `reactive_v3`, `alpha_gain`, and `first_hold` returned no matches. A reactive v3.8 15m taker is not in this repo. The prior gate that rejected 置信且顺流, because the test-segment 95% CI on per-window PnL versus v3.6 included 0, is not reopened here.

Labs this session:

- Ran, read-only, no repo write: `uv run python -` importing [`scripts/btc15m_book_alpha_lab.py`](../../scripts/btc15m_book_alpha_lab.py), `load_asset_windows("BTC", include_gcp=True)`, then `evaluate` at submit latency 2.0s, cancel latency 3.0s, `fill_mode="strict"`, flat 10 shares. Exit 0. Repo `data/` is empty. The loader read sibling sqlite under `/Users/elysioneins/orca/workspaces/predict/predict/data/` plus a `gcp_live.db`. Inventory before dedupe: fresh_audit 198, reactive_paper_slim 165, macmini-tonight 127, macmini-overnight 34, macmini-1218Z-tape 108, look-1128 8, pareto-1128 2, gcp_live.db 31. Deduped **n = 227**. Published BASE (184/227, 79.3%, +$41.27) and C1 (114/227, 95.6%, +$79.47) reproduced exactly, so the new rows below are on the same sample as [`docs/research/btc15m_book_alpha_report.md`](btc15m_book_alpha_report.md). `entry_cutoff_sec` in that lab is remaining time (`tk.tau` at lines 866 and 910), the same clock as production.
- Not run: `scripts/btc15m_spot_alpha_lab.py --mode champions`. The published spot report is cited below. Gap: no fresh head-to-head on today's pure band.
- Not run: `scripts/twap_endgame_backtest.py`. `main()` always runs 5m and 15m and the 2-year stress, and writes if `--out-json` is passed. The script's `base_params` uses `entry_last_sec=90`. The 15m JSON uses `180`. That disagreement is recorded, not re-simulated.
- Not run: `scripts/audit_15m_1h_live_forensics.py`. It opens sqlite with `mode=ro` and takes no credentials. Its default db is a Gemini scratch `gcp_live.db`, which is the old pure/sniper tape already published. Current pure has TP and SL off and a 0.90–0.96 taker band, so a re-audit would not describe the slot as it is configured now.

`live_trades_20261209.db` is the convex and regime sample. It is not in this repo. A home-wide search was started and killed before it returned. Convex and regime figures are **not re-run**.

## 1. `POLY-LIVE-CREV15M`

`strategy_type = convex_reversal`. Clip, max net, and nested `order_size` are **6 shares**. Top-level and nested bands are **0.18–0.45**. `min_impulse_bps = 3.5` over `impulse_lookback_sec = 10`. `min_taker_ev = 0.06`. `taker_slip_cap = 0.04` (the paper twin is 0.02 and 10 shares). `profit_lock_enabled = false`. `min_rebound_from_extreme_bps = 0` (rebound gate off). `max_rv_15m_bps = 0` (RV gate off). `min_book_obi = -1.0` and `max_iv_rv_ratio = 0` (both intel vetoes off, because the code arms OBI only when `min_book_obi > -0.999` and IV/RV only when `max_iv_rv_ratio > 0`). `skip_utc_hours = []`. `max_entries_per_window = 1`. Dynamic sizing off. `max_session_loss_usdc = 8`.

### The 135/135 clock is a 630-second window

`ConvexReversalParams` rejects `entry_start_sec + entry_cutoff_sec >= duration` ([`src/poly_mm/convex_reversal.py`](../../src/poly_mm/convex_reversal.py) around line 276). 135 + 135 = 270, which is under 900, so the validator accepts it. `on_book_update` blocks `entry_cutoff` when `tau <= entry_cutoff_sec` and `pre_open` when `t_rel < entry_start_sec` (lines 784–787). Allowed entry is `t_rel` in **[135, 765)**. It is not a one-instant window. [`src/poly_mm/strategies/convex_reversal/strategy.py`](../../src/poly_mm/strategies/convex_reversal/strategy.py) defaults both ends to 15% of duration (also 135 on a 15m window) and the nested block sets the same 135.

### Predicates that skip a tick or the window

Order inside `on_book_update`. Names are `blocked_by_reason`.

| Predicate | Live value | Effect |
|---|---|---|
| `invalid_book` | both legs need a real bid/ask | Tick skip |
| profit-lock path | off | Hold. No merge lock |
| `skip_utc_hour` | empty list | Never |
| `max_entries` | 1 | After one build the window cannot add |
| `max_inventory` | 6 shares | Same, at the clip |
| `entry_cutoff` | `tau <= 135` | Last 135s |
| `pre_open` | `t_rel < 135` | First 135s |
| `complement_desync` | `\|up_bid + dn_ask - 1\|` over the desync threshold, if `reject_complement_desync` | Tick skip |
| `spot_stale` | spot missing or age > 5s | Tick skip. The raw-tape 15m loss is this gate eating the sample (`btc_mid` null on 51/84 OOS) |
| `spot_open_missing` | window-open spot required | Tick skip |
| `vr_breakout_regime` | VR5 > 1.45 | Window-side skip while the ratio stays hot |
| `er_runaway_trend` | ER30 > 0.45 | Same |
| `rv15_extreme_vol` | off (`max_rv_15m_bps = 0`) | Never |
| `impulse_warmup` | 10s spot history missing | Tick skip |
| `wide_spread` | ask − bid > 0.04 | Side skip |
| `price_out_of_band` | ask outside [0.18, 0.45] | Side skip. This is the underdog band |
| `no_snapback_impulse` | `sign * impulse_up_bps < 3.5` | Up needs a +3.5 bp 10s rise. Down needs a −3.5 bp 10s fall. Cheap side must be the side spot just moved against |
| `insufficient_rebound` | off | Never |
| `insufficient_ev` | `p_side − effective_taker_ask < 0.06` | Fee is `shares * 0.05 * p * (1−p)` inside the effective ask |
| `book_obi_adverse`, `iv_rv_spike` | off | Never |
| `signal_confirm` | default 0, not set in JSON | Never |

When no side survives, the recorder prefers `wide_spread` if both sides are wide, else `insufficient_ev`, `insufficient_rebound`, `no_snapback_impulse`, `price_out_of_band`. Stake: one Capped-FAK buy of 6 shares, then hold to expiry. The published OOS economics are the paper twin's **10 shares**. Do not scale +$14.01 by 6/10 and call it live PnL.

The report has no `blocked_by_reason` histogram. Train mechanism (5m tape, cited as the design evidence, not a 15m count): unconditional underdog asks in [0.18, 0.46] were about −1.6% ROI; a falling knife was about −1.7%; a snapback with 10s impulse ≥ +5 bp was about +19%. Loosening `min_impulse_bps` or `min_taker_ev` without a new trade count adds the negative unconditional bucket.

OOS perturbations in that report have PnL and ROI and **no trade counts**, so participation and win rate are not measured:

| Perturbation | 15m OOS PnL | 15m OOS ROI |
|---|---|---|
| baseline 10sh | +$14.01 | +10.3% |
| `min_taker_ev −20%` | +$16.27 | +10.6% |
| `min_taker_ev +20%` | +$12.15 | +9.5% |
| `min_impulse_bps −20%` | +$16.48 | +11.5% |
| `min_impulse_bps +20%` | +$19.47 | +13.9% |
| `entry_max_price −10%` | +$5.94 | +4.8% |
| `entry_max_price +10%` | +$23.28 | +13.6% |
| `max_vr_5m −20%` | +$18.05 | +14.8% |
| `max_vr_5m +20%` | +$14.01 | +10.3% |

`entry_max_price +10%` is the largest 15m PnL cell (0.45 → 0.495). A wider band should add windows. Payoff shrinks as the ask rises, so win rate is the unknown that can fall. Stricter impulse raised ROI and is the change most likely to **cut** participation. Hold-to-expiry beat merge locks on the same 38 OOS trades: pair cost ≤ 0.55 was +$3.38, ≤ 0.75 was −$19.30, ≤ 0.85 was −$24.49, against hold +$14.01. A profit-lock that raises win rate by merging winners destroys PnL. Latency 200–600ms stayed near +$14. Window PnL correlation versus Pure on that OOS is −0.138, so the sleeve is a hedge against the favorite buyer, not a second favorite.

## 2. `POLY-PURE-BTC15M`

`strategy_type = pure_poly`. The slot is paper. Nested block: `entry_mode = taker_fak`, `sl_enabled = false`, `tp_lock_enabled = false`, `entry_start_sec = 360`, `entry_cutoff_sec = 120`, band **0.90–0.96**, `min_lead_hold_sec = 30`, `max_window_lead_flips = 1`, `max_book_spread = 0.04`, `reject_complement_desync = true`, `book_whipsaw_max_crosses = 3`, `book_shock_cents = 0.06`, `max_flips = 0`, `taker_slip_cap = 0.02`, `theta = 0.05`. Intel vetoes are **on**: `min_book_obi = -0.55`, `max_iv_rv_ratio = 1.45`, `max_ret_5m_exhaustion_bps = 40`, `max_perp_ofi_15m_chase = 0.22`, `up_lead_min_cb_prem_z_4h = -0.75`. `vol_regime_adapt_enabled = true` (elevated +0.02 price / size 0.65; extreme +0.04 / size 0.50 / `vol_extreme_max_tau_sec = 300`). Odds-aware sizing is on. `clip_shares = 14`, but `dynamic_max_clip_shares` and `dynamic_max_net_shares_cap` are **10**. Top-level `min_open_sec = 355`.

`PurePolyStrategy` forces `use_binance_feed=False` for its own spot instrument ([`src/poly_mm/strategies/pure_poly/strategy.py`](../../src/poly_mm/strategies/pure_poly/strategy.py)). That does **not** stop intel. Service `market_intel.enabled` is true, and [`src/poly_mm/strategy.py`](../../src/poly_mm/strategy.py) pushes `intel_hub.snapshot()` into any state machine with `set_intel_snapshot` (around line 2513). OBI, vol regime, IV/RV, 5m return, perp OFI, and Coinbase premium still run. They fail open only when the snapshot is missing or stale (`vol_regime_adjustments` in [`src/poly_mm/intel.py`](../../src/poly_mm/intel.py) returns NORMAL if neither Binance nor DVOL is fresh).

The entry clock is `t_rel >= 360` and `tau > 120`, so `t_rel` in **[360, 780)**. `pre_open` is `t_rel < entry_start_sec` ([`src/poly_mm/pure_mm.py`](../../src/poly_mm/pure_mm.py) around line 375). `entry_cutoff` is `tau <= 120`. Top-level `min_open_sec` does not veto the order. It delays `_refresh_window_sizing` until `t_rel >= 355` (strategy.py around line 1216). Refresh runs before `on_book_update` on the same tick. Today 355 is 5 seconds before 360, so the first eligible tick is already dynamically sized and capped at 10. The static clip of 14 applies only before that refresh. Stake after sizing: one-sided dynamic size, cap 10, hold to settlement. SL and TP parameters in the JSON are unused because both flags are false.

### Skip predicates before a quote

`pre_open`; then, only if already positioned, hard SL / TP (both off, so the path falls through); `book_shock`; `book_whipsaw` when crosses ≥ 3 in the whipsaw window; `max_lead_flips` when `total_lead_flips > 1`; `max_flips`; `entry_cutoff`; `invalid_book`; `complement_desync`; `wide_spread` if ask − bid > 0.04; inventory and add-cooldown caps; `lead_hold_short` if the side has been favorite for < 30s at the band floor; `vol_regime_wait_endgame` when vol is EXTREME and `tau > 300`; `price_out_of_band` if ask < 0.90 plus the vol add, ask > 0.96, or ask ≥ 0.99. Intel vetoes when no dominant inventory yet: `book_obi_adverse` (OBI < −0.55), `iv_rv_spike`, `ret_5m_exhaustion` (signed 5m return > 40 bp), `perp_ofi_chase` (signed perp OFI > 0.22), `cb_prem_discount` (Up only, `cb_prem_z_4h < -0.75`). ELEVATED vol also lifts the floor by +0.02 (+0.04 more if `er_30m < 0.12`) and cuts size. EXTREME lifts the floor by +0.04 and cuts size to 0.50.

The book report's "current live" BASE is a stale maker model: start 360, band 0.70–0.92, lead-flip gate off, SL and TP on. That row is not this JSON. This JSON is already partway to the book-lab taker: taker, flips ≤ 1, SL off, TP off, high band. It is stricter than C1 on three knobs (start 360 vs 240, floor 0.90 vs 0.87, hold 30 vs 0) and it adds OBI, vol, intel, and whipsaw, which the lab does not model.

### Book-lab ablation, this session

Same 227 windows, strict (2s, 3s), flat 10 shares. The simulator is `StrategyParams`, not `PurePolyStateMachine`. No OBI, no vol regime, no intel veto, no whipsaw=3, no book shock, slip 0.04 rather than production 0.02. Sample ends in the Dec 7 session (S4). Dec 8 chop is **not** in it. That is the sample on which Pure later lost money in the convex and regime reports.

| Label | What changed vs the current JSON shape | Traded | Win rate | PnL | ROI | MaxDD | Sharpe |
|---|---|---|---|---|---|---|---|
| BASE (stale maker) | maker, 0.70–0.92, start 360 | 184/227 (81.1%), 146W/38L | 79.3% | +$41.27 | +2.30% | $23.78 | +1.09 |
| **CURRENT analogue** | taker, start 360, cutoff 120, **0.90–0.96**, hold 30, flips ≤ 1, TP off, SL off | **82/227 (36.1%), 80W/2L** | **97.6%** | **+$31.13** | +4.06% | $9.52 | +2.19 |
| **START240** | start 360→240 only | **89/227 (39.2%), 87W/2L** | **97.8%** | **+$35.50** | +4.27% | $9.52 | +2.48 |
| FLOOR087 | floor 0.90→0.87 only | 92/227 (40.5%), 89W/3L | 96.7% | +$41.13 | +4.86% | $18.47 | +2.37 |
| HOLD0 | hold 30→0 only | 102/227 (44.9%), 98W/4L | 96.1% | +$49.78 | +5.38% | $19.02 | +2.49 |
| C1 | start 240, floor 0.87, hold 0 | 114/227 (50.2%), 109W/5L | 95.6% | +$79.47 | +7.91% | $17.70 | +3.57 |
| C1 with hold 30 | start 240 and floor 0.87, hold stays 30 | 100/227 (44.1%), 97W/3L | 97.0% | +$49.70 | +5.42% | $18.19 | +2.89 |

START240 is the only row that raises participation, win rate, and PnL together versus CURRENT. The added set is **7 wins and 0 losses**. The lift is small: +7 windows, +0.2 percentage points of win rate, +$4.37. Session split for START240: S1 37/106 WR 97.3% +$13.27; S2 21/48 WR 100% +$11.91; S3 19/43 WR 94.7% +$3.17; S4 12/30 WR 100% +$7.15. CURRENT sessions were all non-negative on PnL (S3 was +$2.12). C1 is the PnL maximum and the participation maximum. It fails the joint test because win rate falls from 97.6% to 95.6%. Floor-only and hold-only fail the same way. `btc_15m_pure_taker_hold.json` already encodes the C1 shape and is off the manifest. It is not the next edit.

Published book calibration on the same 227 windows (first touch, t in [180, 840], spread ≤ 0.04), taker net edge by band: [0.55, 0.65) −1.81¢; [0.65, 0.72) −1.60¢; [0.72, 0.80) +0.93¢; [0.80, 0.88) +1.88¢; [0.88, 0.94) −0.05¢; [0.94, 0.97] +1.32¢. Early 0–360s at asks ≥ 0.85 was +4.76¢ to +10.07¢. Late 720–840s at ≥ 0.88 was −1.48¢ to −3.04¢, which is why cutoff stays at 120. Lead flips = 0 had taker edge +4.41¢, flips = 1 had +1.74¢, flips ≥ 2 had −5.80¢. Do not disable the flips ≤ 1 gate.

The Dec 8 numbers sit beside this, and they disagree with 97.6%:

- Convex report, Pure 10sh "prod" strict OOS: **13/84, WR 69.2%, avg 0.93, +$0.57 per win / −$8.90 per loss, payoff 0.06x, −$30.45, ROI −25.3%, MaxDD $33.97**. Train on that split was 24/77, WR 100%, +$16.12.
- Regime report, Pure live cfg: train 28/107, WR 92.9%, **−$1.50** (avg win +$0.62 / avg loss −$8.85). Clean OOS 10/58, WR 80%, **−$13.36**, ROI −14.16%, MaxDD $17.57.

Those replays include the chop day the book lab does not, and they are not this session's analogue. Production participation of the current JSON, with OBI, vol, intel, and whipsaw applied, is **not measured**. The 82/227 figure is an upper bound for that stack, because those gates can only remove trades.

Forensics ([`docs/research/btc_15m_1h_live_forensics.md`](btc_15m_1h_live_forensics.md)) is an older pure: 7 settled, 5 traded, 5W/0L, +$6.70, four of them TP_LOCK. A cutoff 120→60 counterfactual on 30 tape windows lifted +$8.27 to +$12.11. That n=30 cell conflicts with the book-lab late-window negative edge and used a different band. Do not lower cutoff to 60. `min_merge_shares` is already 1.0, and TP/SL are already off, so the forensics P0 merge and partial-fill items are not the 15m plan.

## 3. `POLY-PAPER-RGMM15M`

`strategy_type = regime_mm`. Nested: `entry_start_sec = 60`, `entry_cutoff_sec = 90`, so `t_rel` in **[60, 810)** outside the pre-open branch. `execution_mode = taker_only` (the hybrid maker branch is unreachable). `theta = 0.05`, slip 0.02, `max_book_spread = 0.03`, desync reject on, spot stale 5s, `max_book_frozen_sec = 30`. Regime: `min_trend_rv_bps = 6.5`, `min_trend_vr = 0.85`, `use_vr_15m_gate = false` (the VR gate is VR_5m), `max_iv_rv_ratio = 1.65`, `fail_closed_when_unwarmed = false`, `preopen_enabled = false`, `chop_allow_extreme_ev = false`. Band 0.55–0.82, `min_fair_prob = 0.56`, `min_taker_ev = 0.03`, `min_book_obi = -0.6`. `order_size = 8`, Kelly fraction 0.25, `kelly_ref_risk_pct = 0.15`, ref price 0.65. One entry. Hold. No TP_LOCK and no hard SL in the 15m OOS table (0 sells).

Code default and the report's architecture line are **`min_trend_rv_bps = 9.5`** and **`max_iv_rv_ratio = 1.45`** ([`src/poly_mm/regime_mm.py`](../../src/poly_mm/regime_mm.py) line 225; report section describing TREND as rv ≥ 9.5 and iv/rv ≤ 1.45). The shipped 15m paper JSON is looser on both (6.5 and 1.65). The 5m regime files still use 9.5. Do not change 5m. `evaluate_regime`: PREOPEN only if `preopen_enabled` (false here). Unwarmed fails open to `TREND_SYMMETRIC` because `fail_closed_when_unwarmed` is false. IV/RV above the cap forces `LOW_VOL_CHOP` with reason `iv_rv_spike`. Else TREND if `rv_1m >= min_trend_rv` and (VR_5m ≥ 0.85 or VR is None). Else `LOW_VOL_CHOP` with `low_rv_and_low_vr`, `low_rv`, or `low_vr_mean_reverting`.

`on_book_update` blocks, in order: `invalid_book`, `skip_utc_hour` (list empty), `max_entries`, `max_inventory`, `entry_cutoff`, `stale_frozen_book` if the book is unchanged for ≥ 30s after `t_rel > 15`, `complement_desync`, `spot_stale`, `pre_open` when not PREOPEN and `t_rel < 60`, **`low_vol_chop_flat`** when the regime is LOW_VOL_CHOP (this is the published dominant skip), missing fair value (`spot_open_missing`), then `wide_spread`, `insufficient_ev_{regime}`, `price_out_of_band` (also if `p_side < 0.56` or the ask is outside 0.55–0.82), `book_obi_adverse` if OBI < −0.6, else `no_signal`.

Published 15m OOS under ChopFlat at the **9.5** gate: 6/58, WR 50%, −$5.36. Stood down 52/58. Ungated OOS was 39 trades, WR 56.4%, **−$12.58**, MaxDD $27.66. ChopEV at 5¢ was 42 trades, WR 47.6%, **−$17.28**, MaxDD $31.23. Train ChopEV looked better than ChopFlat (+$25.55 / +24.23% vs +$10.85) and then flipped on the one OOS day. The one 15m maker fill lost −$4.64. Turning preopen off did not change 15m ChopFlat. Loosening the chop gate raises participation by adding negative-EV trades. That fails the joint test. Moving 6.5 back to 9.5 is a safety realignment that **lowers** participation. It is not an uplift, and the 6.5 book has not been measured. The report also notes `catalog_backtest.load_causal_spot_warmup_from_sqlite` can mix symbols. Fixing that loader is out of scope here.

## 4. Off-manifest 15m paths

**TWAP-endgame.** JSON: `entry_last_sec = 180`, cancel cutoff 3, `min_z_score = 3.0`, `cancel_z = 2.2`, basis 6+2 bp, vol safety 1.25, min sigma 10, `min_p_true = 0.975`, band 0.95–0.985, min maker and taker EV 0.010, maker preferred, taker only below tau 45, order size 5, theta 0.05. The backtest script's baseline uses `entry_last_sec = 90`, and the report's own ship table says 75. Three clocks, one file, none scheduled. Two-year 70,372 BTC 15m windows: basis buffer 0 blows up; buffer 6+2 and `min_z = 3` keeps the loss rate low and the real tape empty. At `z_cons >= 3.5`, 1882/1882 ticks already have ask = $1.00. Complementarity versus the then-live Pure on n=225 was Pure +$79.66 and endgame strict $0.00. Raising participation by cutting z or basis is how the blowup cell is built. A strategy that is safe only when it almost never trades fails the joint test.

**mtf_sniper.** `btc_15m_mtf_sniper_live_v2.json` sets `sniper_trend_drift_z_scale = 0.22` and `entry_max_price = 0.9`. [`docs/research/btc15m_spot_alpha_report.md`](btc15m_spot_alpha_report.md): two-year `|MTF| >= 0.35` continuation is **46.64%** on 42,469 windows (z = −13.9σ), train 46.90% and OOS 46.38%. The drift has the wrong sign. Old forensics sniper traded 4/33 and made +$0.61, with `min_sigma` inflation flattening `p_fair`. Do not put any of these files on the manifest.

**Pure taker-hold and pure maker.** `btc_15m_pure_taker_hold.json` is the C1 shape (taker, start 240, cutoff 120, band 0.87–0.96, hold 0, flips ≤ 1, TP/SL off) and is off-manifest. `btc_15m_pure_maker_flb.json` is a maker book (start 180, band 0.83–0.95) and is off-manifest. Maker is not the next edit. The book-lab BASE maker made less PnL than C1 and won 79.3% of a much larger trade set.

**Almach 15m and legacy `config/btc_15m.json`.** Off the hybrid manifest. Not redesigned here.

**15m preopen v2.** On the preopen paper service only. Not on the hybrid manifest. Not touched.

## 5. Signals present in code or reports and unused, or used in a way that does not lift both rates

| Signal | Where it lives | Mechanism | Evidence | Can it raise participation and win rate together? |
|---|---|---|---|---|
| Book taker, favorite ask in a high band, flips ≤ 1, no SL/TP, enter after ~240s and stop 120s before the end | Book lab and the current pure JSON. The JSON uses 360 and 0.90, not 240 and 0.87 | The book already prices the favorite. Waiting until 0.90 and until 360s skips early favorites that the calibration says are positive | This session's START240 row. Direct on the Dec 7-and-earlier tape. Indirect once OBI, vol, and intel are on | **Yes, for the start move only.** Floor 0.87 and hold 0 raise PnL and participation and cut win rate |
| Snapback impulse on the cheap side, EV ≥ 6¢, VR and ER caps, hold to expiry | Live convex. Rebound, RV, OBI, and IV/RV caps are in the class and **off** in the JSON | Underdog that just snapped is not the same trade as a falling knife | Convex report. Direct on ~2.1 days. Raw tape without spot is negative. Perturbations omit n and win rate | Not as a published joint move. Turning the off gates **on** would remove trades. Widening the band is PnL-up and win-rate-unknown |
| Regime TREND vs LOW_VOL_CHOP | Paper regime. Chop extreme-EV exists in code and is **off** | Chop on 15m was toxic even at +5¢ model EV | Regime report. Direct, and the OOS n under ChopFlat is 6 | No. Enabling chop EV raises participation and loses money |
| Student-t / HAR fair value as a reason to buy a favorite | Spot lab F1; convex uses it only for the underdog | When `p_model − ask >= +3¢`, realized win rate collapsed and taker EV was about −6¢ to −8¢ (vol lags the book) | Spot report, 218 windows with spot. Direct refutation for adding it onto pure | No. It adds negative-EV favorite trades |
| MTF 15m/1h/4h continuation, ETH confirmation, spot delta at T0 | Sniper drift; spot lab F2–F5; [`docs/research/twap_preopen_upgrade_report.md`](twap_preopen_upgrade_report.md) | Prior-trend continuation is below 50% for two years. ETH confirmation and a T0 spot filter both cut pure ROI | Spot report z = −13.9σ. Preopen upgrade: 15m StrictAligned ROI +5.39% → +4.56% | No |
| Final-60s TWAP z-score | TWAP-endgame class and report. Not scheduled | The book is already at $1 when the z gate passes | Report section 3 and the complementarity table | No. The safe point does not trade. The loose point blows up |
| Vol regime, IV/RV, signed 5m return, perp OFI, Coinbase premium z | On in the pure JSON. Service intel hub. Fail-open if stale | These are spot/vol vetoes on a book that the spot study said should stay zero-Binance for **pricing**. They can delete winners the book lab counted | Indirect. Those exact thresholds were not a row in the spot lab. Vol-lag inversion says "model says cheap" is when the favorite is right, so an IV/RV spike veto can cut a correct favorite | Possible, and unmeasured. A paper A/B that turns them off can raise participation only by admitting trades. It raises win rate only if those trades win. See edit 2 |
| Book OBI < −0.55 | On in pure (and −0.6 in regime). Off in convex | Book-native, not a spot model | No 15m ablation of this threshold in the reports read | Do not turn it off in the same change as edit 1. No count says it is the binding skip |
| Reactive v3.8 置信且顺流 | Not in `src/` or `scripts/` | Prior gate: test-segment 95% CI on per-window PnL versus v3.6 included 0 | The rejection stands. Code is absent | No. Do not revive it |
| Favorite-MM quote-more, merge-lock, cutoff 60 | Alignment-gap doc and forensics | Older pure/sniper bugs and a 30-window counterfactual | Superseded by the current state machines, or contradicted by the 227-window late-window edge | No |

A change that adds negative-EV trades, or that raises win rate by almost never trading, is a failure. C1, floor 0.87, hold 0, chop EV, ungated regime, TWAP z-cuts, MTF drift, spot-BS favorite adds, convex profit-lock, and the rejected v3.8 candidate all fail that test on the evidence above.

## 6. Ranked next edits

No edit is a live promotion. `POLY-LIVE-CREV15M` stays on `btc_15m_convex_rev_live.json`. No logic change is supported. Both edits are paper-config experiments on the already-paper pure slot. They should not be stacked in one diff.

1. **Paper config. Highest expected value. The only measured joint lift.** In [`config/research/btc_15m_pure_poly_live.json`](../../config/research/btc_15m_pure_poly_live.json) set nested `pure_poly.entry_start_sec` from `360` to `240`, and set top-level `min_open_sec` from `355` to `240`. Leave `entry_min_price = 0.90`, `entry_max_price = 0.96`, `min_lead_hold_sec = 30`, `max_window_lead_flips = 1`, `entry_cutoff_sec = 120`, `entry_mode = taker_fak`, `sl_enabled = false`, `tp_lock_enabled = false`. Direction: earlier by 120 seconds, same price floor and same hold. `min_open_sec` has to move with the entry clock. It does not block the order, but dynamic sizing stays on the static 14-share clip until `t_rel` reaches it. Refresh runs before the book update, so 240 and 240 sizes the first eligible tick at the cap of 10. Leaving `min_open_sec` at 355 would make the new 240–355s trades a different, larger stake than the lab. Why both rates rise: on the 227-window strict replay the extra trades were 7 wins and 0 losses (82/227, 97.6%, +$31.13 → 89/227, 97.8%, +$35.50). They are the same 0.90–0.96 favorites, admitted 120s earlier, which is the region where the published calibration still had positive taker edge at high asks. Falsify if, on a Dec 8 (or later chop) tape, the trades with `240 <= t_rel < 360` at ask ≥ 0.90 have win rate below the `t_rel >= 360` cohort or cents per share ≤ 0 after `theta = 0.05` and the production 2¢ slip. Also falsify if production OBI, vol-regime, whipsaw, and intel vetoes block all 7, which makes the JSON change a no-op. The lab does not model those gates. Do not also drop the floor to 0.87 or the hold to 0 in this change.

2. **Paper config, separate from edit 1, and only after edit 1 has a tape.** On a copy of the pure JSON (or a later commit of the same paper file, not stacked blindly), set `vol_regime_adapt_enabled` to false and disable the spot chase vetoes: `max_iv_rv_ratio = 0`, `max_ret_5m_exhaustion_bps = 0`, `max_perp_ofi_15m_chase = 0`, `up_lead_min_cb_prem_z_4h` cleared. Keep `min_book_obi = -0.55`, the flips ≤ 1 gate, the spread and desync rejects, and the 0.90–0.96 band. Direction: stop deleting book favorites because a spot or implied-vol feature fired. Why both rates can rise: the spot report's conclusion is that Binance spot, MTF, and ETH do not beat the book taker, and the vol-lag inversion says the moments when a model calls the ask cheap are when the favorite is correct. Those vetoes can only remove windows relative to the book analogue, so if they are removing winners, turning them off adds winning trades. Evidence quality is **indirect**. The spot lab did not test these exact thresholds. Falsify if the newly admitted trades have win rate below the kept set, or mean PnL ≤ 0. If the paper A/B loses, put the vetoes back. Do not infer a live change from a pass.

Not ranked, because they do not have a both-rates case:

- Convex paper `entry_max_price` 0.45 → 0.495 on `btc_15m_convex_rev_paper.json` only. OOS PnL +$14.01 → +$23.28 and ROI +10.3% → +13.6%, with **no published trade count or win rate**. Run that count before anyone edits even the paper file. Do not touch the live JSON. Do not loosen `min_impulse_bps` below 3.5 or `min_taker_ev` below 0.06 on the strength of a PnL cell. Do not enable profit-lock.
- Regime. Keep paper. Do not set `chop_allow_extreme_ev`. Do not treat 6.5 → 9.5 as an uplift. The honest next measurement is a replay of the shipped 6.5 / 1.65 gates against the published 9.5 / 1.45 gates on the same Dec 8 tape. Until that exists, the OOS −$5.36 figure is not the number the JSON will produce.
- C1 / `btc_15m_pure_taker_hold.json`. Highest book-lab PnL. Win rate 95.6% versus the current analogue's 97.6%. Reject as the joint edit. A later A/B is allowed only after edit 1, and only if its win rate does not fall below the current analogue.
- TWAP-endgame, mtf_sniper, maker pure, favorite-MM alignment fixes, cutoff 60, flips ≥ 2, and any arming of a live flag.

## Close

Ready for implementation: **yes**, as paper-config edit 1 only. The pure slot is already `mode: paper`. The Dec 8 falsifier is still open, so the edit is an experiment, not a proven edge. No live promotion. No source change. No convex, regime, TWAP, sniper, or 5-minute edit.

Single highest-EV next edit: in `config/research/btc_15m_pure_poly_live.json`, set `pure_poly.entry_start_sec` to `240` and top-level `min_open_sec` to `240`. Keep `entry_min_price = 0.90`, `min_lead_hold_sec = 30`, `max_window_lead_flips = 1`, and `entry_cutoff_sec = 120`.

`git status --short` at the end of this note is below. The tree was already dirty before this file existed. Nothing else was reverted, because a restore would discard unrelated work. The only file this task wrote is `docs/research/horizon_15m_alpha_uplift_20261209.md`.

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
?? docs/research/horizon_15m_alpha_uplift_20261209.md
?? docs/research/horizon_1h_alpha_uplift_20261209.md
?? docs/research/horizon_4h_alpha_uplift_20261209.md
?? docs/research/preopen_v2_alpha_report.md
?? docs/strategy_base_architecture.md
?? scripts/deploy_web.sh
?? scripts/preopen_micro_alpha_lab.py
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
