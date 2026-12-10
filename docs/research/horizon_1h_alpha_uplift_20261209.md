# BTC 1h alpha uplift — participation, win rate, and PnL

**Date:** 2026-12-09
**Source of truth for enabled slots:** [`config/research/live_service_btc_hybrid_1h_har.json`](../../config/research/live_service_btc_hybrid_1h_har.json)
**Scope:** BTC 60-minute slots only. The 4h slot reuses `Btc1hHarMrStateMachine` through `strategy_type: btc_1h_har_mr` and is not a candidate for change here.

The only enabled 1-hour slot on the hybrid manifest is `POLY-HAR-BTC60M` (`HAR-MR-1h`, live). Its live participation, win rate, and PnL are **not measured**: `gcp_live.db` has zero `POLY-HAR-BTC60M` rows. The published positive-EV book is a second-half favorite taker. The live config is that book plus several stricter gates the OOS simulator never turned on. Those extra gates are the participation leak. Opening the early `0.40–0.65` mean-reversion sleeve in this same one-entry slot is positive-EV per share and **lowers** win rate, so it fails the joint target.

## Lead table

| Strategy id | Mode | Participation | Win rate | PnL | Sample | Top skip reason | Best proposed change |
|---|---|---|---|---|---|---|---|
| `POLY-HAR-BTC60M` | **live** on hybrid manifest | **not measured** live. Code ceiling: 6 of 24 start hours are hard-skipped before the book (`{0,7,8,15,16,23}`). OOS trade counts, funding hours excluded, are 1,631 (start 2100s) and 2,079 (start 1440s). Fraction of windows is not published. | **not measured** live. Nearest OOS: 84.7% at start 2100s; 82.3% at start 1440s. | **not measured** live. Nearest OOS: +5.17¢/sh, ROI +6.50% (2100s); +4.77¢/sh, ROI +6.16% (1440s). | Live n=0 in `gcp_live.db`. OOS grid n=1,631 and 2,079 trades inside 8,727 windows (`2025-12-01..2026-11-29`). | **not measured** (`blocked_by_reason` has no live dump). Structural order: `skip_utc_hour` / `skip_settlement_hour`, then `pre_open` until `t_rel >= 1800`. | Paper copy: set `use_rv60_vol_floor` false and `dvol_vol_weight` 0 so fair value matches the Merton book that produced the OOS rows. |
| `POLY-PURE-BTC60M` | **live** on [`live_service_btc_multi.json`](../../config/research/live_service_btc_multi.json) only. **Absent** from the hybrid manifest. | 2/2 windows traded on the Dec tape (100%). OOS fraction not published (nearest rows n=5,513 and 8,247 trades). | Live 2/2 = 100%, both `TP_LOCK`. OOS Pure Late Taker 86.5%; Pure Canary Taker 77.1%. | Live `+$1.45`, fees `$0`. OOS RegA −0.39¢/sh (late taker) and −0.76¢/sh (canary taker). | Live n=2 windows. OOS n=5,513 and 8,247. | Live frequencies **not measured**. Current config blocks until `entry_start_sec` 1440 and ask outside `[0.78, 0.94]`, plus `min_lead_hold_sec` 30. | Leave it off the hybrid manifest. RegA EV is at or below zero. |
| `POLY-SNIPER-BTC60M` | **Absent** from both service manifests. Config file remains. | 1/8 windows traded (12.5%) on the Dec tape. | 0/1 = 0%. | `−$1.80`. | n=8 windows, 1 fill. | `min_sigma_1m_bps` 18.0 pins recorded vol at 18.0 bp vs market-implied p50 11.92 bp (this run). | No edit. The 18 bp floor is the bug the HAR path already replaced. |
| `POLY-TWAP-END-1H` | **Absent from the working-tree manifest.** The JSON is deleted in the working tree and still present at `HEAD` (`strategy_type` `twap_endgame`, `entry_last_sec` 600, `min_z_score` 3.0, ask `[0.95, 0.985]`, 5 shares). `HEAD`’s manifest still marks it live. | **not measured** | **not measured** | **not measured** | README cites 17,592 windows and 0.000% blowups. `twap_endgame_report.md` and `scripts/twap_endgame_backtest.py` cover 5m and 15m only. | n/a | No 1h TWAP change. The working-tree manifest has already dropped the slot. |
| Almach-1h paper, legacy `config/btc_1h.json`, other 1h sniper files | **Absent** from both manifests. | **not measured** for our engine | **not measured** | **not measured** | Almach’s own 1h book is observational (3,387 markets, ROI 3.73%). It is not a replay of our state machine. | n/a | No promotion. Our OOS maker rows are negative. |

Sources for the OOS cells: [`docs/research/btc1h_alpha_report.md`](btc1h_alpha_report.md) §4.1–§4.2. Sources for the Dec tape cells: `uv run python scripts/audit_15m_1h_live_forensics.py` on 2026-12-09 (read-only SQLite URI), which reprints [`docs/research/btc_15m_1h_live_forensics.md`](btc_15m_1h_live_forensics.md) §2.

## 1. What is enabled

Hybrid manifest `strategies[]`, 1h only:

| Id | Label | Config | mode | enabled | Budget |
|---|---|---|---|---|---|
| `POLY-HAR-BTC60M` | HAR-MR-1h | `config/research/btc_1h_har_mr_taker.json` | live | true | `allocated_budget_pct` 0.18, `use_binance_feed` true |

Every other hybrid slot is 5m, 15m, 4h, or ETH 5m. `paper_monitors` is empty.

`POLY-PURE-BTC60M` is enabled live on the other service file `config/research/live_service_btc_multi.json` (`poly-mm-btc-pure`, budget `$20`, `use_binance_feed` false). It is not an enabled hybrid slot. No manifest enables a 1h sniper, a 1h Almach paper slot, or a 1h TWAP slot.

### Every 60-minute config

| File | `strategy_type` | On hybrid manifest |
|---|---|---|
| `config/research/btc_1h_har_mr_taker.json` | `btc_1h_har_mr` | Yes, `POLY-HAR-BTC60M`, live |
| `config/research/btc_1h_pure_poly_canary.json` | `pure_poly` | No. Enabled only on `live_service_btc_multi.json` |
| `config/research/btc_1h_mtf_sniper_live_v2.json` | `mtf_sniper` | No |
| `config/research/btc_1h_almach_paper.json` | `almach_btc5m` | No |
| `config/btc_1h.json` | omitted, so the default `favorite_mm` | No |
| `config/btc_1h_mtf_sniper_micro_live.json` | `mtf_sniper` | No |
| `config/btc_1h_mtf_sniper_paper.json` | `mtf_sniper` | No |
| `config/btc_1h_mtf_sniper_compounding.json` | `mtf_sniper` | No |
| `config/research/btc_1h_twap_endgame_live.json` | `twap_endgame` at `HEAD` only | Working tree: file deleted. `HEAD` manifest: `POLY-TWAP-END-1H` live. Current on-disk manifest: not listed |

All four sniper files still set `min_sigma_1m_bps` 18.0 and `default_sigma_1m_bps` 22.0.

## 2. HAR-MR-1h as configured

Verified in [`config/research/btc_1h_har_mr_taker.json`](../../config/research/btc_1h_har_mr_taker.json) against [`src/poly_mm/strategies/har_mr_1h/strategy.py`](../../src/poly_mm/strategies/har_mr_1h/strategy.py) and [`src/poly_mm/har_mr_1h.py`](../../src/poly_mm/har_mr_1h.py).

The wrapper copies top-level `interval_mins`, `clip_shares` → `order_size`, `max_net_shares`, `taker_fee_theta`, and `entry_min_price`, then overlays the `har_mr_1h` object. The state machine therefore sees:

| Parameter | Live value | What it does |
|---|---|---|
| `entry_start_sec` | 1800 | Blocks the first half of the 3600s window (`pre_open`) |
| `entry_cutoff_sec` | 120 | Blocks the last 120s (`entry_cutoff`) |
| `early_p_min` / `late_p_min` / `ramp_end_sec` | 0.72 / 0.66 / 2700 | Fair-probability floor. At the first legal tick it is 0.72 and it falls to 0.66 only at `t_rel >= 2700` |
| `entry_min_price` / `entry_max_price` | 0.66 / 0.94 | Ask band. Asks at or above 0.99 are also rejected in code |
| `min_taker_ev` | 0.02 | `p_side - effective_taker_ask` must clear 2¢ |
| `max_book_spread` | 0.03 | Both legs wider than 3¢ → `wide_spread` |
| `order_size` / `max_net_shares` | 8 / 8 | One clip, one entry (`max_entries_per_window` 1) |
| `tp_lock_enabled` / `sl_enabled` | false / false | Hold to redeem. No opposite-side lock, no stop |
| `fail_open_pure_poly` | false | Missing or stale spot blocks the window. The pure-poly fallback does not run |
| `skip_utc_hours` and `skip_settlement_utc_hours` | both `[0, 8, 16]` | Start hour in that set, or the hour of `window_end`, is a full-window skip |
| `use_student_t_cdf` | true | Replaces `merton_cdf`. The configured `merton_q_jump` 0.0535 and `merton_s_jump` 2.231 are unused |
| `use_rv60_vol_floor` / `dvol_vol_weight` | true / 0.25 | One-sided vol inflators after the HAR equation |
| `max_iv_rv_ratio` | 1.45 | Veto `iv_rv_spike` |
| `max_ret_5m_exhaustion_bps` | 45 | Veto `ret_5m_exhaustion` when the 5m return is in the trade direction |
| `max_perp_ofi_15m_chase` | 0.22 | Veto `perp_ofi_chase` |
| `min_book_obi` | −0.55 | Veto `book_obi_adverse` |
| `odds_aware_sizing` / `kelly_fraction` | true / 0.25 | Scales the clip down inside `[min_order_shares, base]`. Does not skip the window |
| Top-level `dynamic_sizing_enabled` | true | `dynamic_max_risk_pct` 0.26, taper to `dynamic_alpha_high_eq_pct` 0.18 from $120 to $350 equity, clip cap 8, floor 5 |
| Top-level `min_open_sec` | 1800 | Delays the dynamic-sizing refresh only. The entry predicate is `entry_start_sec` |
| Top-level `entry_cutoff_pct` | 0.97 | Unused by this state machine. `max_entry_elapsed_sec` is called only from `state_machine.py` (favorite MM) |
| Top-level `max_session_loss_usdc` | 18 | Outer BUILD block `circuit_breaker_loss` in `strategy.py` |

`min_open_sec` and `entry_start_sec` are both 1800 today, so sizing and entries open together. A paper test that moves only one of them leaves the other on the old clock.

Stake and exit: dynamic sizing sets `effective_order_size` up to 8 shares, then `odds_and_kelly_shares` (`src/poly_mm/intel.py`) never exceeds that base and never drops below `min(5, base)`. With `tp_lock_enabled` false and `sl_enabled` false the machine does not buy the other leg and does not sell. A one-sided fill is held for redeem. Merge runs only if both legs are already held.

### Exact skip predicates, in `on_book_update` order

File: `src/poly_mm/har_mr_1h.py`, `Btc1hHarMrStateMachine.on_book_update`. `tau` is seconds to `window_end`. `t_rel` is seconds since `window_start`.

**Time window**

- `utc_hour(window_start) in skip_utc_hours` → `skip_utc_hour`. Live set `{0, 8, 16}`.
- `utc_hour(window_end) in skip_settlement_utc_hours` → `skip_settlement_hour`. Live set `{0, 8, 16}`. A 3600s window ends on the next hour, so this also drops start hours `{23, 7, 15}`.
- Union of those start hours: `{0, 7, 8, 15, 16, 23}`, 6/24 of the clock, before any book check.
- `entries_count >= max_entries_per_window` → `max_entries` (recorded, orders left alone).
- `effective_max_net_shares - abs_net < 1` share → `max_inventory`.
- `tau <= entry_cutoff_sec` → `entry_cutoff` (120s). The same predicate cancels a resting BUILD on the timer.
- `t_rel < entry_start_sec` → `pre_open` (1800s). This is the second-half-only gate.

**Book**

- Either leg fails `0 < bid < ask < 1`, or mid is missing → `invalid_book`.
- Taker inflight for 1.5s returns with no new block reason.
- `reject_complement_desync` and `|up_bid + dn_ask - 1| >= 0.015` → `complement_desync`.

**Spot anchor (not a vol gate)**

- Need `last_spot` fresh within `spot_max_stale_sec` (5s) and `spot_open > 0`.
- If either fails and `fail_open_pure_poly` is false → `spot_open_missing` or `spot_stale`.
- The fail-open branch (`fail_open_pre_open`, `max_lead_flips`, `lead_hold_short`, fail-open price band) is compiled and **off**.

**Volatility (changes fair value; it does not have its own skip reason)**

`estimate_sigma_1m_bps` is the HAR-Parkinson log equation in `HAR_MERTON_WEIGHTS`, then:

- if `use_rv60_vol_floor`: `sigma = max(sigma, rv_60m * 1e4)`
- if `dvol_vol_weight > 0` and fresh `dvol_1m_bps > 0.5`: geometric blend with weight 0.25
- clamp to `[min_sigma_1m_bps, max_sigma_1m_bps]` = `[2, 65]`

There is no `sigma_too_high` or `sigma_too_low` skip. Sigma enters

`z_raw = log(spot/open) / (sigma_1m * sqrt(eff_tau_min))`.

A higher sigma shrinks `|z|` and pulls `P(favorite)` toward 0.5, so the same ask fails `dynamic_p_min` or `min_taker_ev`.

`dvol_1m_bps` is `(dvol_pct/100) / sqrt(525600) * 1e4` (`src/poly_mm/intel.py`). No live DVOL print is in the 1h tape audit, so the size of today’s blend is **not measured**.

**Merton tail**

`use_student_t_cdf` true selects `student_t_cdf_df12(z_adj)`. `merton_cdf(z, q=0.0535, s=2.231)` runs only when that flag is false. The module docstring still describes the Merton engine. The OOS script prices with `merton_cdf` (`scripts/btc1h_alpha_lab.py`).

**Pre-open mean reversion (a fair-value tilt, not a skip)**

`z_adj = z_raw + beta_mr * mr_comp * sqrt(min(60, eff_tau) / 60)` with `beta_mr = -0.0681`.

`mr_comp` uses only bars that close at or before `window_start` (`c[i-1]`): 0–15m, 15–60m, and 60–240m log-returns plus the prior hour’s spot taker-buy imbalance, weights `0.30 / 0.20 / 0.30 / 0.20`.

The tilt shrinks as the hour ages. From `MIN_VAR_RATIO_BY_MIN` in the same file, the multiplier `sqrt(min(60, eff_tau)/60)` is 1.00 at minute 0, about 0.70 at minute 30, about 0.47 at minute 45, and about 0.25 at minute 55. The live entry window opens at minute 30, so the MR term is already attenuated, and the price band forbids the `0.40–0.65` region where the report measured MR as a standalone trade.

**Price band and EV (per side, then a single block reason)**

For Up and for Down:

- `ask - bid > 0.03` counts as wide
- reject the side when `p_side < dynamic_p_min(t_rel)` or `ask < 0.66` or `ask > 0.94` or `ask >= 0.99` or `ask < 0.01`
- `effective_taker_ask = ask + 0.01 * ask * (1-ask)`; reject when `p_side - effective_taker_ask < 0.02`

If neither side survives: `wide_spread` when both legs are wide, else `insufficient_ev` if any side failed EV, else `price_out_of_band`.

`dynamic_p_min` at `t_rel` just above 1800 is just under 0.72. From 1800s to 2700s the probability floor is stricter than the 0.66 ask floor. A 0.68 ask with fair value 0.71 (about 3¢ of gross edge) is blocked by `early_p_min` even though it clears `entry_min_price` and `min_taker_ev`.

**Spread, intel, and book-imbalance vetoes (after a side has passed the band)**

- `book_obi_net < -0.55` → `book_obi_adverse`
- fresh DVOL and `iv_rv60_ratio > 1.45` → `iv_rv_spike`
- fresh Binance and signed `btc_ret_5m_bps > 45` → `ret_5m_exhaustion`
- fresh Binance and signed `perp_ofi_15m > 0.22` → `perp_ofi_chase`

The Dec tape’s 1h spread P99 is 3¢ and complement desync `>= 1.5¢` is 0.49% of 7,754 ticks (`btc1h_alpha_report.md` §1.1 and this forensics run). The 3¢ spread gate and the 1.5¢ desync gate are thin filters on that tape. IV/RV medians in the alpha report are 0.85–1.02 by `tau`, so `max_iv_rv_ratio` 1.45 should rarely fire. How often it fires live is **not measured**.

**Risk gates outside the state machine** (`src/poly_mm/strategy.py`, before a live BUILD is sent)

- session PnL `<= -18` USDC → `circuit_breaker_loss`
- dynamic drawdown at the config default `dynamic_max_drawdown_stop_pct` 0.35 → `circuit_breaker_dd_stop`
- free cash under the dynamic reserve (`dynamic_min_free_reserve_pct` 0.05) → `circuit_breaker_balance`
- clip not affordable → `insufficient_affordable_cash` or `insufficient_balance`

`can_open_new_risk` (eliminated / draining / `risk_scale` 0 / session loss) is implemented on the base class and has no production caller outside tests. Portfolio `risk_scale` still reaches sizing through `portfolio_risk_scale` on the dynamic-sizing path. Chop and cross-asset monitors are off (`chop_regime_enabled` false, `cross_asset_enabled` false).

## 3. Docs versus the code and the manifest

| Document | What it says about 1h | Check |
|---|---|---|
| `docs/research/btc1h_alpha_report.md` (2026-12-07) | OOS HAR-Merton + MR taker is the only 1h architecture with positive EV in all three CLOB regimes. Primary spec is `entry_start_sec` 60 with a floor that ramps **up** from 0.45 to 0.75. The high-WR alternative is start 1440 or 2100, ask `[0.65, 0.95]`, EV `>= 2¢`, skip start hours `{0,8,16}`, no TP, no SL. | The live file kept the taker, the fee, the funding-hour skip, `tp_lock` false, and `min_taker_ev` 0.02. It did **not** ship start-at-60s or the 0.45→0.75 ramp. It ships start 1800, a ramp **down** from 0.72 to 0.66, ask `[0.66, 0.94]`, settlement-hour skips, Student-t instead of Merton, and the RV60/DVOL inflators. The OOS script never applies those inflators. |
| `docs/research/twap_endgame_report.md` | Zero-blowup stress is 211,117 windows of 5m and 70,372 windows of 15m. Real-tape replay is 433 windows of 5m and 225 of 15m. No 1h table. | Matches `scripts/twap_endgame_backtest.py`: `main()` loops `(5, 15)` only, and `run_2yr_basis_stress_test` loops `(5, 15)` only. |
| `docs/research/btc_15m_1h_live_forensics.md` | Pure-1h: 2 windows, 2W/0L, `+$1.45`, both TP locks, 0 merges. Sniper-1h: 8 windows, 7 flat, 0W/1L, `−$1.80`, vol pinned at 18 bp. 1h strike is spot-at-open, not a 60s TWAP. | Re-run on 2026-12-09 reproduced those autopsy rows exactly. The database still has no HAR-MR rows. The pure-1h sample is the older TP-on behavior; the current canary file has `tp_lock_enabled` false. |
| `docs/research/almach_market_btc_1h_4h_1d.md` | Almach’s own BTC 1h ROI is 3.73% on 3,387 markets. Dual-leg pair-cost below 1.00 is the profit; single-leg is −3.98% ROI. 1h taker flow is almost all stop-outs, not entries. | This is another trader’s tape. Our OOS maker rows are negative (`btc1h_alpha_report.md` §4.1). It is not evidence that turning maker quotes on in HAR-MR raises our win rate. |
| `README.md` production table | Lists 6 live + 3 paper, including `POLY-TWAP-END-1H` on `btc_1h_twap_endgame_live.json`, and describes HAR-MR as `$18` and dynamic 40%. | That table matches `HEAD` of the manifest, not the working tree. The on-disk manifest is 6 live + 5 paper: HAR-MR-1h, HAR-MR-4h, ConvexRev-5m, Regime-MM-5m, ConvexRev-15m, and Classic-5m-Dec6, plus five paper slots. The 1h TWAP file is deleted in the working tree (`git status` shows `D`). HAR budget on the on-disk manifest is `allocated_budget_pct` 0.18, and `dynamic_max_risk_pct` is 0.26. The on-disk manifest wins. |

## 4. Scripts this run

| Command | Result |
|---|---|
| `uv run python scripts/audit_15m_1h_live_forensics.py` | Exit 0. Read-only URI `file:…/gcp_live.db?mode=ro`. No network and no credential read. 60m autopsy matches the table above. Full stdout was 91 lines. |
| `scripts/btc1h_alpha_lab.py --mode summary` | **Not run.** This repo’s `data/` directory is empty (0 files). The script default `DEFAULT_DATA_DIR` is `/Users/elysioneins/orca/workspaces/predict/predict/data`, and `btc_1m.parquet`, `btc_perp_1m.parquet`, and `eth_1m.parquet` exist there, along with the default `gcp_live.db`. Pointing the lab outside this repo was out of scope. Its `analyze_live_clob` also opens SQLite without `mode=ro`, so a missing path would create a file. Gap: no fresh OOS refit on 2026-12-09. Numbers below are the 2026-12-07 report, not a new fit. |
| `scripts/twap_endgame_backtest.py` 1h slice | **Not run.** The script has no 60-minute branch. `main()` and the 2-year stress loop are `(5, 15)` only. A 1h invocation does not exist. |

Direct read-only query of `window_results` in that same `gcp_live.db`: interval 60 is `''` ×2, `POLY-PURE-BTC60M` ×2, `POLY-SNIPER-BTC60M` ×8. No HAR id.

## 5. Each 1h strategy

### `POLY-HAR-BTC60M` (the live hybrid slot)

**When it may enter.** One Capped-FAK buy per window, only when all of the following hold: start hour not in `{0,7,8,15,16,23}`, `t_rel` in `[1800, 3480)`, both books valid, complement within 1.5¢, spot fresh and hour-open anchored, at least one ask inside `[0.66, 0.94)` with fair probability at or above the ramp (0.72 down to 0.66) and at least 2¢ of EV after `theta=0.01`, spread `<= 3¢`, and the four vetoes clear. Size is 5–8 shares. Hold to redeem.

**Dominant skip.** Live reason counts are **not measured**. The first predicates that delete a whole window are the two hour lists (25% of start hours) and then `pre_open` for the entire first 1800s of every remaining window. Inside the open half, the code’s next economic filters are the 0.72 probability floor, the 0.66 ask floor, and `min_taker_ev` 0.02. Vol inflation makes those three fail more often. It does not have a separate reason string.

**Participation, win rate, PnL.** Live: **not measured** (n=0). OOS proxy from the report, RegA, funding start-hours excluded, `p` in `[0.65, 0.95]`, EV `>= 2¢`, no TP:

| entry_start | trades n | WR | avg | ROI | Sharpe |
|---|---:|---:|---:|---:|---:|
| 2100s (35m) | 1,631 | 84.7% | +5.17¢/sh | +6.50% | +5.96 |
| 1440s (24m) | 2,079 | 82.3% | +4.77¢/sh | +6.16% | +5.85 |
| 900s (15m) | 2,345 | 80.1% | +4.60¢/sh | +6.09% | +5.70 |

The live 1800s / 0.72-ramp / Student-t / RV-floor stack is **not** one of these rows. Dec tape replay of Spot M2 (`600–120s`, floor 0.45, EV `>= 2¢`) was 6 trades, 83% WR, `+100.9¢` per share at 0s latency, on 8 settled windows. That is a different entry rule and a sample of 8.

### `POLY-PURE-BTC60M` (other manifest only)

**When it may enter.** `pure_poly.entry_mode` `taker_fak`, `entry_start_sec` 1440, cutoff 120, ask `[0.78, 0.94]`, lead held 30s, at most one lead flip, spread `<= 3¢`, skip start hours `{0,8,16}`, no SL, no TP. Clip 10. No Binance fair value.

**Hold versus exit.** Current file holds to redeem. The only live sample still in `gcp_live.db` exited by `TP_LOCK` (2/2).

**Results.** Live: participation 2/2, WR 100%, PnL `+$1.45`, n=2 (`audit` rerun). OOS RegA: Pure Canary Taker `[24–55m, 0.70–0.92, no SL]` is n=8,247, WR 77.1%, −0.76¢/sh, ROI −0.98%, Sharpe −1.67. Pure Late Taker `[45–58m, 0.80–0.94, no SL]` is n=5,513, WR 86.5%, −0.39¢/sh, Sharpe −0.86. The exact current band `[0.78, 0.94]` from 1440s to 3480s is **not measured**. High WR here is the “almost never wrong because the ask is already a lock” pattern, and RegA EV does not pay for it.

### 1h snipers (not enabled)

Four files, all `min_sigma_1m_bps` 18. Live v2 also has positive MTF drift `sniper_trend_drift_z_scale` 0.22, maker allowed, settle window `tau` 10–300s. Dec tape: participation 1/8, WR 0/1, PnL `−$1.80`. Recorded sigma p50 on that 1h tape is 18.0 bp versus implied p50 11.92 bp (this forensics run). That is the participation bug the alpha report diagnosed. They are not on a manifest.

### 1h TWAP (not on the current manifest)

The working tree has deleted `config/research/btc_1h_twap_endgame_live.json`. `HEAD` still has it: `TWAP-Endgame-1h`, last 600s, `min_z_score` 3.0, ask `[0.95, 0.985]`, 5 shares, and `HEAD`’s manifest still enables `POLY-TWAP-END-1H` live. There is no 1h branch in `scripts/twap_endgame_backtest.py`. README’s 17,592-window / 0.000% blowup line has no table in `twap_endgame_report.md`. Participation and PnL are **not measured**. The 5m/15m report’s own finding is the relevant caution: once `z` is high enough to be safe, the ask is already at $1.00 and the trade count collapses (15m real-tape fill rate under 0.5% of windows in that report’s summary). A safe high-WR tail strategy that almost never trades fails the joint target. Not proposed, and the on-disk manifest has already removed the slot.

### Almach 1h paper and legacy `config/btc_1h.json`

Not enabled. Almach paper is a dual-band maker (`mode_a` from 360s, prices 0.65–0.97, TP on, plus an underdog `mode_b`). No replay of that config was run. Legacy `btc_1h.json` is `favorite_mm` (clip 100, `min_sigma_1m_bps` 10, `twap_window_sec` 60). The forensics note that 1h prices spot-at-open means a 60s TWAP anchor on 1h is a biased strike. No metrics.

## 6. Signals present and unused, and the two participation hypotheses

| Signal | Where it lives | Used by live HAR-MR-1h? | Evidence | Can it raise participation and win rate together? |
|---|---|---|---|---|
| HAR-Parkinson + intra-hour `eff_tau` | `har_mr_1h.py` | Yes | OOS DM t +8.31 vs naive BS (`btc1h_alpha_report.md` §2.2) | Already in the path. |
| Merton jump CDF `q=0.0535`, `s=2.231` | same file; OOS script | **No.** Flag `use_student_t_cdf` replaces it | M1b OOS log-loss 0.42132 vs Student-t M1a 0.42136. Almost the same fit | Fidelity fix. Too small a gap to be the uplift by itself. |
| Pre-open MR composite, `beta=−0.0681` | `compute_pre_open_mr` | Yes as a shrunk `z` tilt after minute 30. The early trade is unreachable | OOS t −5.47, 9/9 quarters negative. Standalone sleeve `[1–15m, 0.40–0.65]`: n=3,508, WR **55.8%**, +2.53¢/sh RegA, +2.42¢/sh even in adversarial RegC | The sleeve raises participation and per-share PnL. It lowers win rate from the mid-80s to the mid-50s. `max_entries_per_window` is 1, so an early fill also consumes the later favorite entry. Blended dynamic book: n=3,211, WR **67.5%**, +3.64¢/sh. Fails the joint win-rate test inside this slot. |
| RV60 floor and 25% DVOL blend | live `har_mr_1h` block | Yes. OOS simulator does not use them | Mechanism only. No A/B row | Best joint hypothesis. See edit 1. |
| 5m exhaustion veto (45 bp) | live config; report §3.2 | Yes | Mild, OOS DM t +1.93 after HAR control | Small WR help, small participation cost. Not an uplift lever. |
| Perp OFI chase veto, book OBI veto, IV/RV 1.45 veto | live config | Yes | No OOS row for these thresholds | Unknown. Do not loosen them until a skip histogram exists. |
| Funding-hour skip `{0,8,16}` on the **start** hour | live config and the OOS grid | Yes | Those hours: n=282, WR 77.7%, **−2.10¢/sh** (§4.2) | Already correct. Removing it adds negative-EV trades. |
| Settlement-hour skip of start hours `{7,15,23}` | live config only | Yes. The OOS “funding excluded” grid does not list this second set | Those hours sit inside the positive OOS sample. Marginal WR of `{7,15,23}` alone is **not measured**. Late US `21–23` as a bucket is WR 82.2%, +3.38¢/sh | Restoring them raises eligibility (3/24 of hours) toward a sample that was already +EV. It is not a measured WR increase versus a book that already excluded them. |
| Capped-FAK, no TP, no SL | live | Yes | TP at 0.04 costs about 0.66¢/sh vs TP off (§4.2). Live Dec pure-1h replay: no TP/SL `+51.8¢` vs TP+SL `−0.4¢` on 8 windows | Already correct. Turning TP on spends win rate’s companion, the cents per share. |
| Pure-poly fail-open | code, flag false | No | RegA pure taker is −0.76¢ to −0.39¢/sh | Adds trades with EV at or below zero. Fail. |
| Almach dual-leg maker + merge | Almach report; `btc_1h_almach_paper.json` | No | Observational ROI on someone else’s flow. Our Spot M2 maker is −0.82¢/sh RegA | Not a joint upgrade for this taker. |
| ETH lead, intra-hour path features (`open_crosses`, `pullback_z`, `lead_hold`) | alpha report §3.2 | Correctly unused | OOS DM t near 0 or wrong-signed once HAR vol is in the model | No. |
| Latency sniping | alpha report §1.3 | Correctly unused | 1h CLOB has priced ~89% of a Binance move within 1–2s. `fair_minus_ask` at 0s is −0.62¢ | No. Negative EV. |

### Hypothesis: second-half-only entry (`entry_start_sec` 1800)

Confirmed in code. `t_rel < 1800` returns `pre_open`. Top-level `min_open_sec` 1800 matches it for sizing only.

Relaxing it is positive-EV on the published grid, and it does **not** raise win rate:

- 1800 → 1440 moves toward the measured row n=2,079, WR 82.3%, +4.77¢/sh, ROI +6.16%, Sharpe +5.85. Versus the 2100s row, participation is higher (2,079 vs 1,631) and WR is 2.4 points lower. The exact 1800s row is **not measured**, so the delta versus today’s file is an interpolation, not a printed cell.
- 1800 → 60 with the report’s 0.45→0.75 ramp is the highest total OOS profit in the report (`+116.9` units/year in RegA) and stays +2.25¢/sh in adversarial RegC, at WR 67.5%. That buys participation with a large WR cut, and one entry per window means the early fill replaces the 84% favorite.

So the second-half gate is a real participation cap. Relaxing it inside `1440–2100` stays positive-EV. It is the wrong first edit if win rate must rise at the same time.

### Hypothesis: the 0.66 favorite floor

Confirmed in code as two predicates, not one.

- `ask < entry_min_price (0.66)` → side fails the band (`price_out_of_band` if nothing else survives).
- `p_side < dynamic_p_min`, and `dynamic_p_min` is **0.72** at the open of the entry window, not 0.66. The 0.66 floor is the ask floor and the late probability floor after 2700s.

The OOS taker that is +EV uses a flat `[0.65, 0.95]` band (WR 80–85% depending on start). Moving 0.66 → 0.65 sits inside that measured band. The marginal sliver `[0.65, 0.66)` is not isolated, so its own WR is **not measured**. It is a small participation add, not a new regime.

Going below 0.65 into `[0.40, 0.65]` is the MR sleeve: positive EV (+2.53¢ RegA, +2.42¢ RegC) and WR 55.8%. Calibration after M2 still shows only +0.47¢ of residual in the `[0.60, 0.70)` favorite bucket (t +1.28), which does not by itself clear a 2¢ EV gate. The trades the 0.66 ask floor blocks that still matter are cheap asks whose **fair** is well above 0.66 (the EV gate would have kept them). The 0.72 ramp blocks those in the first 15 minutes of the only entry window. Flattening `early_p_min` from 0.72 to 0.66 is the part of this hypothesis that matches the measured favorite band without inviting the 55.8% sleeve.

M2 residuals that justify staying in the favorite band (`btc1h_alpha_report.md` §2.3, strict OOS): `[0.70, 0.75)` +1.16¢ (t +2.35), `[0.80, 0.85)` +1.88¢ (t +4.36), `[0.85, 0.90)` +1.41¢ (t +3.72), `[0.90, 0.95)` +1.06¢ (t +3.75). `[0.95, 0.99)` is −0.01¢. `[0.99, 1.00)` is −0.15¢ (t −2.93). A vol inflator that lets only the extreme favorites through selects the bucket where the edge is gone.

## 7. Ranked next edits

All five are paper-config experiments on a copy of `config/research/btc_1h_har_mr_taker.json`. None of them edit `src/poly_mm/har_mr_1h.py`, and none of them change the live manifest. Compare each copy to the untouched live file on the same windows. Falsify on ROI and on win rate, not on win rate alone.

1. **Paper. Turn off post-HAR vol inflation.** Parameters: `har_mr_1h.use_rv60_vol_floor` true → false, `har_mr_1h.dvol_vol_weight` 0.25 → 0. Files: a new paper JSON only. Predicates affected: no new predicate; `p_side < dynamic_p_min` and `ev < min_taker_ev` become easier to pass because `|z|` is no longer shrunk by `max(HAR, RV60)` and the DVOL geometric blend. Why both rates can rise: the OOS money is in `[0.70, 0.90]`, where residual edge is +1.1¢ to +1.9¢ and the favorite hit rate is what produces WR 80–85%. Inflation pushes `P(favorite)` down until only the dearest asks still clear 0.72 and 2¢, and that tail is the ~0¢ bucket. Restoring the tested vol should add sweet-spot trades (participation and PnL) and should stop concentrating fills in the no-edge tail (win rate). The OOS script already prices this way (`merton_cdf`, no floor, no DVOL). **Falsifier:** on one fixed window set, the floor-off book does not increase trade count, or its ROI or WR is worse than the floor-on book.

2. **Paper. Flatten the 0.72 ramp.** Parameter: `early_p_min` 0.72 → 0.66 (equal to `late_p_min` and `entry_min_price`). Predicate: `p_side < dynamic_p_min(t_rel)` for `t_rel` in `[1800, 2700)`. Why both rates can rise: this admits asks that already pass the 0.66 band and the 2¢ EV gate during the first 15 minutes of the only entry window. Those asks sit in the measured favorite band, not in the 55.8% MR sleeve. Participation rises inside hours that already trade. WR should stay with the 80%+ favorite book rather than drop into the underdog book. **Falsifier:** trades whose fair value is in `[0.66, 0.72)` and whose `t_rel` is in `[1800, 2700)` have average cents `<= 0`, or the combined WR falls by more than the participation gain is worth on total PnL (pre-declare that cutoff before looking).

3. **Paper. Drop the settlement-hour list only.** Parameter: `skip_settlement_utc_hours` `[0, 8, 16]` → `[]`. Keep `skip_utc_hours` `[0, 8, 16]`. Predicate: `end_utc_hour in skip_settlement_utc_hours` → `skip_settlement_hour`, which today deletes start hours `{7, 15, 23}`. Why participation rises: three hours re-enter the eligible set. Why WR need not fall: the positive OOS rows (WR 82.3–84.7%, ROI +6.16% to +6.50%) were computed with start-hour funding exclusion only. `{7, 15, 23}` were inside that sample. **Falsifier:** an hour-level split shows start hours `{7, 15, 23}` with ROI `<= 0` or WR low enough that total PnL falls versus keeping the skip. Do not also delete `skip_utc_hours`; those three start hours are measured at −2.10¢/sh.

4. **Paper. Move the entry open from 30m to 24m, both clocks.** Parameters: `har_mr_1h.entry_start_sec` 1800 → 1440 and top-level `min_open_sec` 1800 → 1440. Predicate: `t_rel < entry_start_sec` → `pre_open`. Why participation and PnL rise: the printed 1440s row has 2,079 trades, +4.77¢/sh, ROI +6.16%, Sharpe +5.85, against 1,631 trades at 2100s. **Win rate does not rise** on that grid (82.3% vs 84.7%). This edit fails the joint WR test against the later entry. Rank it under the three above, and run it only as a participation/PnL experiment with the WR drop stated up front. **Falsifier:** a replay that actually starts at 1800 beats the 1440s book on total PnL, or the 1440s ROI is `<= 0` once the live vol flags and the 0.72 ramp are left on. Do not combine this with the 0.45 early floor in the same slot.

5. **Paper. Put Merton back on the CDF the OOS table used.** Parameter: `use_student_t_cdf` true → false. Predicate: the branch in `fair_value` that calls `student_t_cdf_df12` instead of `merton_cdf`. `merton_q_jump` and `merton_s_jump` are already set to the train values. Why it is last: OOS log-loss differs by 0.00004. Expect almost the same trades. It is a fidelity fix so a later A/B is comparable to §2.2 and §4.2, not an expected WR jump. **Falsifier:** the trade list and PnL are identical for practical purposes, in which case leave the flag alone and spend the experiment budget on edits 1–3.

### Explicit non-edits

- Do not set `entry_start_sec` to 60 or `early_p_min` to 0.45 on this slot. That is the WR 67.5% book (or WR 55.8% if the price floor is also dropped). Positive EV, failed joint target, and it burns the single entry.
- Do not lower `entry_min_price` below 0.65 on this slot.
- Do not set `fail_open_pure_poly` true. RegA pure-poly taker EV is negative to flat.
- Do not enable `tp_lock`. The sweep pays less per share at every `tp_max_opp_price` above 0.01, and live is already off.
- Do not remove `skip_utc_hours` `{0, 8, 16}`.
- Do not promote sniper, pure-1h, Almach-1h, or a 1h TWAP file onto the hybrid manifest.
- Do not change the 4h HAR config. Same class, different file, out of scope.

## Ready for implementation: yes

The single highest-EV next edit is a **paper** copy of `config/research/btc_1h_har_mr_taker.json` with `har_mr_1h.use_rv60_vol_floor` set to false and `har_mr_1h.dvol_vol_weight` set to 0, scored against the live file on the same windows. Live promotion is out of scope. The joint lift is a mechanism claim tied to the OOS favorite-band residuals; it is not yet an A/B on the live stack, and live HAR-MR participation, win rate, and PnL are not measured.

`git status --short` (working tree, after this report was the only file this pass wrote):

The status is not empty. It was already dirty before this research pass: modified tracked files, deletions (including both TWAP live JSON files), and untracked strategy, test, and research files. This pass added only `docs/research/horizon_1h_alpha_uplift_20261209.md`. Those other paths were left in place. Reverting them would discard the tree this report describes, including `docs/research/horizon_4h_alpha_uplift_20261209.md`.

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
?? docs/research/horizon_1h_alpha_uplift_20261209.md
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
