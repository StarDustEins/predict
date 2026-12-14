# 03 — Production Strategy Integration Blueprint & BTC 1h / 15m Portfolio Synergy Audit

- **Reproducible Benchmark Script**: [`scripts/research_1h_and_portfolio_synergy.py`](../../../scripts/research_1h_and_portfolio_synergy.py) (`uv run python scripts/research_1h_and_portfolio_synergy.py`)
- **Dataset Audited**: `data/research/pg_snapshot_20261210_1330/` (`market_tape.csv.gz` 917,806 rows; `window_results.csv.gz` 6,206 rows; `intel_snapshots.csv.gz` 6,469 rows; `fills.csv.gz`, `order_events.csv.gz`) + `data/research/convex495_20261209/official.csv`
- **Coverage**: **88 BTC 1h windows** (`95,021` ticks, `86` GT-resolved, `0` frozen, `3.75d` span) & **347 BTC 15m windows** (`329,043` ticks, `334` GT-resolved, `9` frozen excluded)

---

## Part I — Production Strategy Integration Blueprint (New 15m Strategy)

### 1. Exact File-by-File Integration Checklist

Every built-in NautilusTrader 2.0 strategy in `poly_mm` inherits from `BasePolymarketStrategy` (aliased as `PolyStrategyBase` in `src/poly_mm/strategies/base.py:25,722`) and delegates per-window trading logic to a pure-Python state machine (ideally subclassing `BaseBuyOnlyStateMachine` in `src/poly_mm/strategies/state_machine_base.py:43`).

Below is the **complete, zero-guesswork checklist** of files to create or update when adding a new first-class `strategy_type` (denoted `<new_15m>` below, e.g. `btc_15m_<alpha>`):

| # | Action | File Path & Exact Location | Required Change |
| :-: | :--- | :--- | :--- |
| **1** | **Create** | `src/poly_mm/<new_15m>.py` | Pure-Python, zero-IO module defining `<New15m>Params(BaseModel)` (`ConfigDict(extra="forbid")`, `interval_mins=15` validator) and `<New15m>StateMachine(BaseBuyOnlyStateMachine)` implementing `_build`/alpha logic, `on_book_update`, `on_spot_tick`, `on_timer`, `set_intel_snapshot`, `set_bankroll_context`, `set_spot_open(..., clean=...)`, `pricing_snapshot()`, and `get_metrics()`. |
| **2** | **Create** | `src/poly_mm/strategies/<new_15m>/strategy.py` & `__init__.py` | Concrete `BasePolymarketStrategy` subclass with `STRATEGY_VERSION`, `STRATEGY_TYPE`, `DEFAULT_LABEL`, `REQUIRES_BINANCE_FEED = True`, `ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK = False` (recommended for 15m so restarts never inject dirty spot anchors), `PARAM_BLOCK_ATTR = "<new_15m>"`, `REQUIRE_HAR_MR_TRACKER = True`, and `_build_window_state_machine(...)` using `self._resolve_state_machine_params(...)`. Optionally define `Paper<New15m>Strategy(PaperBuyOnlyMMStrategy, <New15m>Strategy)` if standalone `SandboxExecutionClient` paper mode will also be used. |
| **3** | **Update** | `src/poly_mm/config.py:24-47` | (a) Add `"<new_15m>"` to `StrategyParams.strategy_type: Literal[...]` (`L24-37`).<br>(b) Add optional config block field `<new_15m>: dict[str, Any] | None = None` (`L38-46`).<br>(c) If the strategy aliases another engine family, update `execution_family` (`L621-627`); if it needs `MultiTimeframeMAEngine`, update `needs_ma_engine` (`L630-632`). |
| **4** | **Update** | `src/poly_mm/strategies/registry.py:219-223, 392-455` | (a) Import `<New15m>Strategy` and append `(cls, desc)` to `builtins` in `_populate_builtin_strategies(registry)` (`L392-455`).<br>(b) **Critical**: Add `"<new_15m>": 15` to the `interval_mins` map inside `validate_protocols()` (`L219-223`) so protocol audit instantiates `StrategyParams(interval_mins=15)` instead of defaulting to `5`! |
| **5** | **Update** | `src/poly_mm/strategies/__init__.py:5-73` | Export `<New15m>Strategy` (and optional `Paper<New15m>Strategy`) in imports and `__all__`. |
| **6** | **Update** | `src/poly_mm/sizing.py:208-238` | Add `"<new_15m>"` to the `params.execution_family in (...)` tuple (`L208-217`) and the `sl_on = False` tuple (`L218-225`) if hold-to-settlement (or add its `sub_cfg` branch if SL is enabled), otherwise `compute_dynamic_sizing` (`L247-249`) will conservatively over-reserve full `soft_sl_opp_price` / `hard_sl_opp_price` collateral on every clip! |
| **7** | **Update** | `src/poly_mm/service.py:158-165, 2416-2427, 2639-2719, 2839-2848` | (a) `_slot_min_operable_floor_usdc()` (`L158-165`): add `"<new_15m>"` to the zero-SL-headroom tuple so `SMALL_LOSS` / `WARMUP` allocator floor matches `sizing.py`.<br>(b) `slot_binance_flags` (`L2416-2427`): add `"<new_15m>"` so Shadow Paper slots inside a live manifest still receive the Binance feed.<br>(c) `SharedWarmupCoordinator` tracker wiring (`L2639-2648`): add `"<new_15m>"` so `har_tracker = HarMr1hTracker()` is created, registered with `intel_hub.register_har_tracker(har_tracker, symbol=sym)`, and warmed up with 1,500 closed 1m Binance REST bars on boot.<br>(d) `eff_label` fallback chain (`L2668-2720`): add default label branch (optional if `DEFAULT_LABEL` / JSON `strategy_label` is set, though `L2668` currently returns `None` for unlisted types and `slot.label` is used).<br>(e) If standalone `mode="paper"` (`SandboxExecutionClient`) is used, add `elif p.strategy_type == "<new_15m>": paper_strategy_cls = Paper<New15m>Strategy` (`L2839-2848`). |
| **8** | **Update** | `src/poly_mm/strategy.py:286-298, 2191-2440, 2496-2502` | **Only needed for legacy `BuyOnlyFavoriteMMStrategy` / `PaperBuyOnlyMMStrategy` direct callers** (since `BasePolymarketStrategy` overrides `_create_state_machine` and `REQUIRE_HAR_MR_TRACKER=True` handles tracker creation, and `ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK=False` blocks dirty spot anchors):<br>(a) `needs_har` tuple (`L286-298`) & `_create_state_machine` (`L2191-2440`) if `PaperBuyOnlyMMStrategy` / `BuyOnlyFavoriteMMStrategy` is ever instantiated directly without `BasePolymarketStrategy` MRO.<br>(b) `_register_window` (`L2496-2502`): add `"<new_15m>"` to `in ("btc_1h_har_mr", "convex_reversal", "regime_mm", "apex_alpha")` for `set_spot_open(..., clean=(lag_sec <= 5.0))`. |
| **9** | **Update** | `src/poly_mm/analytics/catalog_backtest.py:203-216` & `src/poly_mm/backtest.py:1599-1609` | (a) `catalog_backtest.py:_needs_har_tracker()` (`L203-216`): add `"<new_15m>"` so `run_framework_backtest` / `poly-mm backtest --framework` / `poly-mm visualize` warms `HarMr1hTracker` causally before window 0 and across inter-window gaps.<br>(b) `backtest.py` (`L1599-1609`): add `elif params.strategy_type == "<new_15m>":` (or use `default_registry().get(params.strategy_type).strategy_cls`) if legacy `run_backtest()` is called. |
| **10** | **Check** | `src/poly_mm/cli.py`, `src/poly_mm/api/queries.py`, `src/poly_mm/telegram.py`, `src/poly_mm/promotion.py` | **No edits required** unless adding custom TG label fallbacks (`telegram.py:614-636`) or tightening rules (`promotion.py:40-100`). `cli.py` (`L464, 1453, 1566`) and `api/queries.py` (`L669, 1403, 1454`) resolve dynamically from `default_registry()` and `StrategyParams.strategy_type` strings. `ops/replay.py:235` is strictly `almach_btc5m`-only. |
| **11** | **Update** | `tests/test_nt_strategy_registry.py:80-93, 173, 282, 422` & new `tests/test_<new_15m>.py` | Add `"<new_15m>"` to `EXPECTED_STRATEGIES` and the `interval_mins` map (`L173, 282, 422`), plus unit & `BacktestEngine` smoke tests. Confirm `default_registry().validate_protocols("<new_15m>").conforms_all` and `shadow_conforms_all` are both `True`. |
| **12** | **Create** | `config/research/btc_15m_<new_15m>_paper.json` & manifest entry | Start in `mode="paper"` inside the live service manifest (Shadow Paper) with a fresh versioned `strategy_id` (`verify_existing_strategies_immutable` in `promotion.py:213-275` blocks unincubated `mode="live"` slots!). |

---

### 2. How All 6 `PolyStrategyProtocol` Checks, Shadow Paper, CLI, & `BacktestEngine` Work Automatically

Subclassing `BasePolymarketStrategy` (`src/poly_mm/strategies/base.py:25`) satisfies all 6 protocols in `src/poly_mm/strategies/protocols.py:96-213` out of the box:

1. **`StorageProtocol`** (`base.py:231-302`): `has_store()`, `storage_stats()`, `persist_checkpoint()`, `restore_checkpoints()`. Uses `self._store` (PostgreSQL `TradeStore`).
2. **`TelegramPushProtocol`** (`base.py:307-390`): `tg_notification_flags()`, `build_tg_summary_snapshot()`, `push_tg_alert()` (hard-silenced when `_is_paper_strategy=True`).
3. **`BacktestableProtocol`** (`base.py:396-459`): `backtest_profile()`, `@classmethod run_backtest(...)` -> lazy-imports `poly_mm.analytics.catalog_backtest.run_framework_backtest`.
4. **`VersionedStrategyProtocol`** (`base.py:464-480`): `STRATEGY_VERSION` classvar, `config_fingerprint()` (12-char SHA-256 via `promotion.compute_strategy_fingerprint`), `version_info()`.
5. **`RiskManagedProtocol`** (`base.py:485-540`): `risk_snapshot()`, `can_open_new_risk(required_usdc)`, and extensible `custom_risk_veto(required_usdc)` hook.
6. **`LifecycleTransitionProtocol`** (`base.py:546-696`): `promote_to_live()`, `demote_to_paper()`, `enter_drain_mode()`, `evaluate_promotion_gate()`, `on_promoted()`, `on_demoted()`.

**Shadow Paper Composition (`src/poly_mm/strategies/shadow.py:19-110`)**:
- `registry.create_strategy(cfg, mode="paper")` dynamically creates `Shadow<Strategy>` with MRO `(Shadow<Strategy>, ShadowPaperBuyOnlyMMStrategy, <Strategy>, BasePolymarketStrategy, BuyOnlyFavoriteMMStrategy, Strategy)`.
- Guarantees hard isolation (`submit_order` / `cancel_order` raise `RuntimeError`, real-time TG silenced, virtual bankroll) while invoking `<Strategy>._build_window_state_machine`.

**CLI & BacktestEngine**:
- `poly-mm strategies-list` (`cli.py:1450`), `poly-mm backtest --framework` (`cli.py:461-477`), and `poly-mm visualize` (`cli.py:1561-1578`) automatically discover the strategy via `default_registry().get(params.strategy_type)` and `ImportableStrategyConfig` (`registry.py:344-386`).

---

### 3. Live Data Feeds, Injections & Math Helpers Available to State Machines

Every live/paper feed and helper already wired in `BuyOnlyFavoriteMMStrategy`, `BasePolymarketStrategy`, `intel.py`, and `pricing.py`:

| Feed / Hook | Exact Signature & Call Site | Data Provided & Cadence / Behavior |
| :--- | :--- | :--- |
| **Window Construction** | `_build_window_state_machine(self, *, condition_id: str, window_start_ns: int, window_end_ns: int)` (`strategies/base.py:78-84`) | Instantiates per-window state machine when `on_instrument` pairs Up & Down `BinaryOption`s (`strategy.py:2140-2189`). Use `self._resolve_state_machine_params(base_overrides, params_cls=..., explicit=...)` (`base.py:161-210`). |
| **Canonical Spot Open** | `sm.set_spot_open(spot_open: float, *, clean: bool = True)` (`strategy.py:2488-2504`) | Called on window registration using `_spot_twap.twap(end_ms=start_ms, window_sec=...)` or `_last_spot_mid`. Set `ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK = False` (`base.py:48,121-141`) so mid-window restarts do **not** pass dirty `_last_spot_mid`, and resolve exact open/TWAP from `HarMr1hTracker` closed 1m bars. |
| **Binance Spot Tick** | `sm.on_spot_tick(mid: float, ts_ns: int, book_up: BookTop \| None, book_dn: BookTop \| None) -> list[Action]` (`strategy.py:2724`) | Driven by Binance `QuoteTick` (`strategy.py:2645-2727`). Throttled in `LiveNode`: **10 Hz** (`100 ms`) idle, **40 Hz** (`25 ms`) when `active_order` is resting (`L182-183, 2666-2677`). Also automatically updates `_vol_estimator`, `_spot_twap`, `_cross_asset_monitor`, `_ma_engine`, `_chop_monitor`, and `_har_mr_tracker` (`L460-475`). Return `[]` for zero micro-cancels on taker strategies. |
| **Polymarket L1 Book** | `sm.on_book_update(ts_ns: int, book_up: BookTop, book_dn: BookTop) -> list[Action]` (`strategy.py:2840`) | Driven by Polymarket `QuoteTick` (`L2749-2843`). Deduplicated on identical L1 prices/sizes (`250 ms` same-L1, `100 ms` same-price idle, `L2807-2826`). Both `book_up` and `book_dn` are non-`None` `BookTop(bid, ask, bid_size, ask_size)`. |
| **MarketIntelSnapshot** | `sm.set_intel_snapshot(snap: MarketIntelSnapshot \| None)` (`strategy.py:2836-2839`) | Injected before every `on_book_update` from `MarketIntelHub.snapshot()` (`intel.py:269-297`). Contains `spot_rv_60m_bps`, `btc_ret_5m_bps`, `spot_ofi_{5m,15m,1h}`, `perp_ofi_{5m,15m}`, `perp_spot_basis_bps`, `dbasis_5m_bps`, `dvol_pct`, `dvol_1m_bps`, `iv_rv60_ratio`, `coinbase_prem_bps`, `cb_prem_z_4h`, `eff_vol_bps`, `er_30m`, `vol_regime` (`"NORMAL" \| "ELEVATED" \| "EXTREME"`). Always check `.is_binance_fresh(ts_ns, ttl)` / `.is_dvol_fresh` / `.is_coinbase_fresh` and **fail-open** when missing/stale. |
| **Live Bankroll Context** | `sm.set_bankroll_context(equity_usdc: float, free_usdc: float, peak_equity_usdc: float \| None = None)` (`strategy.py:2830-2835`) | Injected before every `on_book_update` using `self._sizing_balances()` (`L1289-1326`, honoring `allocated_budget_pct`, `locked_collateral_usdc`, sibling locks) and `self._sizing_peak_equity_usdc(eq_usdc)` (`L1328-1333`). |
| **Dynamic Sizing Hook** | `sm.set_unfrozen_sizing(decision: SizingDecision) -> bool` (`strategy.py:1394`) | Refreshed flat (`!sm.sizing_frozen`) when `dynamic_sizing_enabled=True` (`L1335-1395`). Note: `ApexAlphaStateMachine` uses `set_unfrozen_sizing` strictly to capture `(equity, free, peak)` without letting `BankrollTracker` override Calibrated Kelly (`apex_alpha.py:376-394`). |
| **Shared Trackers (Config / Init)** | `self._har_mr_tracker` (`HarMr1hTracker`), `self._vol_estimator` (`RollingSubsampledVolEstimator`), `self._spot_twap` (`SpotTwapTracker`), `self._cross_asset_monitor` (`CrossAssetConfirmMonitor`), `self._ma_engine` (`MultiTimeframeMAEngine`), `self._chop_monitor` (`ChopRegimeMonitor`) (`strategy.py:238-307`) | Pass via `_build_window_state_machine` constructor (see `har_mr_1h/strategy.py:43`, `apex_alpha/strategy.py:66`, `twap_endgame/strategy.py:43-44`). `SharedWarmupCoordinator` pre-seeds 1,500 closed 1m Binance REST bars into `_har_mr_tracker` and `_vol_estimator` on boot (`service.py:649-988`), and `MarketIntelHub` continuously syncs closed 1m bars into `_har_mr_tracker` (`intel.py:617-618`). |
| **Order & Settlement Lifecycle** | `sm.on_timer(ts_ns)`, `sm.on_order_acked(...)`, `sm.on_order_venue_accepted(...)`, `sm.on_taker_submitted(...)`, `sm.on_order_canceled(...)`, `sm.on_order_rejected(...)`, `sm.on_fill(...)`, `sm.check_merge(ts_ns)`, `sm.on_merge_confirmed(shares)`, `sm.on_window_settled(...)` | Invoked by `strategy.py` (`L1526, 1762-1782, 3657, 3738, 4161, 4282, 4409, 4450`) and `paper.py` (`ShadowPaper`). Inheriting `BaseBuyOnlyStateMachine` implements all of these cleanly. |
| **Calibrated Math Helpers** | `compute_calibrated_kelly_shares(...)` (`intel.py:124-250`), `odds_and_kelly_shares(...)` (`intel.py:87-122`), `student_t_cdf_df12(t)` (`intel.py:52-66`), `book_obi_net(book_up, book_dn, side)` (`intel.py:68-85`), `vol_regime_adjustments(...)` (`intel.py:416-442`), `compute_causal_regime_stats(...)` (`convex_reversal.py:108-200`), `effective_taker_price(px, theta)` (`pricing.py:224`) | Zero-dependency, strictly causal math helpers ready for direct import into the new 15m module. |

---

### 4. Live & Paper Bug Audit: Fixed vs Open Guardrails Required in New 15m Strategy

Auditing the current codebase against the forensic findings in `01_strategy_forensics.md` and `btc_15m_1h_live_forensics.md`:

| Issue / Bug | Current Code Status | Concrete Action / Guard Needed in New 15m Strategy |
| :--- | :--- | :--- |
| **1. `twap_close` vs On-Chain Settlement Reconciliation on PAPER** | **FIXED** in `strategy.py:2003-2051` & `paper.py:1871-1887`. `_reconcile_onchain_winner` now updates both `LIVE` and `PAPER`, and `ShadowPaper` isolates `twap_close` into `_provisional_*` counters until `onchain_*` confirms. Also `strategy.py:1451-1491` adds `SPOT_OPEN_DRIFT_GUARD` (>25 bps) and `SETTLEMENT_SPOT_OPEN_CONFLICT` (>=0.92 vs <=0.08 CLOB override). | Preserve `ShadowPaper` mode (not legacy `PaperBuyOnlyMMStrategy`) for incubating the new 15m strategy. |
| **2. `ShadowPaperBuyOnlyMMStrategy` Latency & Queue-Bypass Optimism** | **PARTIALLY FIXED**: `service.py:2831,2835` sets ShadowPaper `taker_latency_ms = max(base_latency_ms, 400)` and `require_fresh_poly_quote_for_taker = True`, and `paper.py:1503` checks `book.ask_size >= min_order_shares`. **HOWEVER, OPEN BUGS REMAIN**: (a) `paper.py:915-922` still defaults `maker_latency_ms=120, cancel_latency_ms=120, strict_maker_cross=True`; (b) `paper.py:1669-1673` STILL bypasses queue priority whenever `strict_maker_cross=True` (`queue_ok = deep_sweep or self._strict_maker_cross or ...`); (c) `ServiceManifest.base_latency_ms` defaults to `120` unless explicitly set to `400` in the manifest JSON! | **(1)** Prefer **Capped-FAK Taker** (not passive 15m Maker) for latency-sensitive signals, or calibrate manifest `base_latency_ms: 400`, `cancel_latency_ms: 550`; **(2)** Do not rely on `ShadowPaper` Maker fills as live proof while `paper.py:1671` remains unpatched. |
| **3. Hot-Demoted `_step_demoted_paper_orders` (`DEMP-*`) Optimism** | **PARTIALLY FIXED**: `strategy.py:3849-3860` upgraded DEMP Taker to `400 ms` + fresh-quote wait (`1500 ms`), and `L3783, 3829` call `_check_book_hygiene`. **OPEN BUGS**: DEMP Taker (`L3912`) and Maker (`L3966`) still perform **ZERO `book.ask_size` depth check**, and DEMP Maker still fills at `120 ms` on single-tick touch with zero queue-ahead simulation. | Keep live `max_session_loss_usdc` / drawdown stops realistic so hot-demotion isn't confused with an optimistic simulator. |
| **4. Live Deep-Discount IOC Fill Trap (`qty > 10, px < 0.35`, 0W/7L)** | **PARTIALLY FIXED**: `strategy.py:2053-2079, 3711` (`_live_taker_blocked_by_dust_ask`) now blocks pre-submit if visible `book.ask < max(0.14, min(0.40, entry_min_price))`. **STILL OPEN AT FILL TIME**: `strategy.py:4322-4328` only logs `[DUST_FILL]` warning if Polymarket matches a resting dust print below `0.40` or converts notional into `>2x` shares! | **Mandatory internal guards in new 15m state machine**: (a) hard `entry_min_price >= 0.15` (ideally `0.18`); (b) check `book.ask_size >= min_order_shares` pre-submit; (c) keep `limit_price = min(ask + dyn_slip, max_px_cap)` tight (never send loose `0.55–0.65` IOC limits on cheap asks); (d) enforce `max_book_frozen_sec = 20.0` + `min_book_updates_before_entry >= 2` + `min/max_complement_ask_sum` (`0.94..1.08`) internally (matching `apex_alpha.py:870-888`, stricter than `strategy.py:176-178`'s `30s` / `0.02` bid+ask check). |
| **5. `spot_open` Divergence & Mid-Window Restart Corruption** | **FIXED IN `ApexAlpha` / `HarMr`**, **OPEN IN LEGACY `BuyOnlyFavoriteMMStrategy`**: `strategy.py:2495-2504` only passes `clean=(lag_sec <= 5.0)` for 4 hardcoded families; otherwise it injects dirty `_last_spot_mid`. | Set `ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK = False` on the new `BasePolymarketStrategy` subclass AND implement `twap_open_sec=60.0` with exact `HarMr1hTracker` 1m closed-bar fallback (`OHLC4` of `start_ms - 60_000` bar, as in `apex_alpha.py:461-517`) because **15m Polymarket settles 100% (40/40) on 60s TWAP[-60s, 0s]**, unlike 1h which settles on exact candle open. |
| **6. Multi-Horizon `SandboxExecutionClient` Fee Bug (`service.py:2924-2928`)** | **OPEN**: When `manifest.mode == "paper"` runs mixed `5m/15m` (`theta=0.05`) and `1h/4h` (`theta=0.01`) slots, `build_sandbox_exec_config(taker_fee_theta=primary_params.taker_fee_theta)` applies slot 0's fee globally! Verified in `pg_snapshot_20261210_1330/fills.csv.gz`: `POLY-PAPER-APEX-BTC1H` got charged `theta=0.05` (`$0.0415` on `5sh @ 0.79`) instead of `0.01` (`$0.0083`). | Run the new 15m strategy as a `mode: "paper"` ShadowPaper slot inside the live manifest (where `ShadowPaper` uses per-strategy `self.params.taker_fee_theta` at `paper.py:1513`), OR keep separate `mode="paper"` manifests by fee tier. |
| **7. `on_order_rejected` Delegation & Partial-Fill `add_cooldown`** | **FIXED**: `strategy.py:4450-4456` delegates to `ctx.sm.on_order_rejected(...)`, and `pure_mm.py:512` fixes `add_cooldown` for partial fills. | Inherit `BaseBuyOnlyStateMachine` so `on_order_rejected` + exponential FAK backoff + `on_fill` partial-fill state are handled automatically. |

---

### 5. Uncommitted `git diff` Inventory (Preserve Cleanly in Phase 2)

Three files currently have uncommitted working-tree changes that Phase 2 MUST preserve without reverting or breaking:
1. **`src/poly_mm/strategy.py` (+102 / -9 lines)**: Adds `_demoted_paper_hydrated` and `_demoted_provisional_{wins,losses,pnl,volume_usdc}` counters (`L431-439`), `_hydrate_demoted_paper_stats()` (`L1101-1149`) on first hot-demotion, provisional->confirmed promotion shifts in `_apply_reconciled_settlement()` (`L1945-1987`), and provisional vs confirmed split in `_settle_demoted_paper_window()` (`L4077-4111`).
2. **`src/poly_mm/service.py` (+87 / -28 lines)**: Updates `_lifecycle_strategy_rows()` (`L1547-1614`) to report hot-demoted strategies' real paper stats (`_demoted_paper_*` + `_demoted_provisional_*`) under `mode="PAPER"`, updates `_snapshot_summary_totals()` and `_compute_hourly_delta()` (`L1654-1742`) to diff `primary_by_id` / `paper_by_id` per strategy so hot-demotion never injects stale live PnL into hourly `Δ1h`, and updates `build_summary_card()` / `build_status_card()` counts (`L1783-1855`).
3. **`tests/test_tg_hourly_and_format.py` (+83 lines)**: Adds `test_hot_demoted_paper_stats_summary_delta_and_status_accuracy()` verifying the above hot-demotion TG card and `Δ1h` accounting.

---

## Part II — BTC 1h Benchmark (88 Windows) & 15m+1h Portfolio Synergy

### 6. Dataset & Canonical Ground-Truth Audit (`pg_snapshot_20261210_1330`)

- **BTC 1h**: `88` windows in `market_tape.csv.gz` (`95,021` rows), `86` with complete Ground Truth (`Up`/`Down`), `0` frozen excluded, spanning **`3.75` days** (`2026-12-06 17:10 UTC` – `2026-12-10 13:24 UTC`). Split chronologically: **Train (60%) = `51` windows (`2.29d`)**, **OOS (40%) = `35` windows (`1.46d`)**.
- **BTC 15m**: `347` windows in `market_tape.csv.gz` (`329,043` rows), `9` frozen excluded, **`334` GT-resolved windows** (**Train = `200`**, **OOS = `134`**).
- **Canonical GT Hierarchy**: `official.csv` > `onchain_position_closed` / `onchain_instrument_close` > `terminal_clob` (`t_rel >= duration - 120s`, `bid >= 0.90` vs `<= 0.10`) > `book_bid_override` > `twap_close` > `book_bid` > `book_mid`. This automatically corrected the 2 disputed live `POLY-HAR-BTC60M` `twap_close` misgradings (`0x018c1353` and `0x01fed9b4`, terminal CLOB `Down` `0.990–0.998`) and the 2 disputed 15m `twap_close` rows (`0x01854d6f`, `0x01d72c90`).

---

### 7. BTC 1h Strategy Replay Matrix (`theta = 0.01` vs `0.05`, `L500 / L1500 / L3000`)

All strategies were replayed tick-by-tick using their **actual production state machines** (`Btc1hHarMrStateMachine`, `ApexAlphaStateMachine`, `ConvexReversalStateMachine`, `PurePolyStateMachine`, `TwapEndgameStateMachine`) with strictly causal `HarMr1hTracker` 1m closed bars and `MarketIntelSnapshot` joins (`$100` equity reference per window, real L1 `ask_sz` depth checks):

| Strategy (`theta`) | Lat | Train (`N / Rate / WR / PnL / ROI`) | OOS (`N / Rate / WR / PnL / ROI`) | Full (`N / Rate / WR / AvgPx`) | Fee (`$`) | Full PnL (`$`) | Full ROI | `$/day` | MaxDD (`$`) | PF |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`HAR_MR_1H_LIVE`** (`0.01`) | `L500` | 21 / 41.2% / 71.4% / `$-2.83` / `-3.5%` | 6 / 17.1% / 83.3% / `$+3.79` / `+17.1%` | 27 / 31.4% / 74.1% / `0.741` | `$0.26` | `$+0.96` | `+0.9%` | `$+0.26` | `$11.53` | `1.04` |
| **`HAR_MR_1H_LIVE`** (`0.01`) | `L1500` | 21 / 41.2% / 71.4% / `$-3.32` / `-4.0%` | 6 / 17.1% / 83.3% / `$+3.79` / `+17.1%` | 27 / 31.4% / 74.1% / `0.744` | `$0.25` | `$+0.47` | `+0.4%` | `$+0.12` | `$11.48` | `1.02` |
| **`HAR_MR_1H_LIVE`** (`0.01`) | `L3000` | 21 / 41.2% / 71.4% / `$-3.27` / `-4.0%` | 6 / 17.1% / 83.3% / `$+3.79` / `+17.1%` | 27 / 31.4% / 74.1% / `0.744` | `$0.25` | `$+0.52` | `+0.5%` | `$+0.14` | `$11.58` | `1.02` |
| **`HAR_MR_1H_LIVE`** (`0.05`) | `L1500` | 21 / 41.2% / 71.4% / `$-4.05` / `-4.9%` | 5 / 14.3% / 80.0% / `$+1.60` / `+8.3%` | 26 / 30.2% / 73.1% / `0.750` | `$1.21` | `$-2.44` | `-2.4%` | `$-0.65` | `$11.77` | `0.91` |
| **`HAR_MR_1H_NO_SSKIP`** (`0.01`) | `L500` | 24 / 47.1% / 75.0% / `$+1.35` / `+1.5%` | 8 / 22.9% / 87.5% / `$+6.42` / `+21.7%` | 32 / 37.2% / **78.1%** / `0.738` | `$0.31` | **`$+7.76`** | **`+6.4%`** | **`$+2.07`** | `$8.98` | `1.30` |
| **`HAR_MR_1H_NO_SSKIP`** (`0.01`) | `L1500` | 24 / 47.1% / 75.0% / `$+0.80` / `+0.9%` | 8 / 22.9% / 87.5% / `$+6.42` / `+21.7%` | 32 / 37.2% / **78.1%** / `0.742` | `$0.30` | **`$+7.22`** | **`+5.9%`** | **`$+1.92`** | `$8.98` | `1.28` |
| **`HAR_MR_1H_NO_SSKIP`** (`0.01`) | `L3000` | 24 / 47.1% / 75.0% / `$+0.75` / `+0.8%` | 8 / 22.9% / 87.5% / `$+6.42` / `+21.7%` | 32 / 37.2% / **78.1%** / `0.742` | `$0.30` | **`$+7.17`** | **`+5.8%`** | **`$+1.91`** | `$9.05` | `1.27` |
| **`HAR_MR_1H_NO_SSKIP`** (`0.05`) | `L1500` | 24 / 47.1% / 75.0% / `$-0.67` / `-0.7%` | 7 / 20.0% / 85.7% / `$+4.16` / `+15.5%` | 31 / 36.0% / 77.4% / `0.750` | `$1.44` | `$+3.48` | `+2.9%` | `$+0.93` | `$9.21` | `1.13` |
| **`HAR_MR_1H_UPLIFT`** (`0.01`) | `L1500` | 34 / 66.7% / 67.6% / `$-9.13` / `-7.1%` | 20 / 57.1% / 75.0% / `$-0.16` / `-0.2%` | 54 / 62.8% / 70.4% / `0.742` | `$0.51` | `$-9.29` | `-4.5%` | `$-2.48` | `$15.69` | `0.84` |
| **`HAR_MR_1H_UPLIFT`** (`0.05`) | `L1500` | 33 / 64.7% / 69.7% / `$-9.96` / `-7.7%` | 19 / 54.3% / 78.9% / `$+3.50` / `+4.8%` | 52 / 60.5% / 73.1% / `0.753` | `$2.38` | `$-6.46` | `-3.2%` | `$-1.72` | `$17.71` | `0.88` |
| **`APEX_ALPHA_1H`** (`0.01`) | `L500` | 20 / 39.2% / 75.0% / `$+7.82` / `+10.1%` | 6 / 17.1% / 66.7% / `$+0.23` / `+1.0%` | 26 / 30.2% / 73.1% / `0.687` | `$0.28` | **`$+8.06`** | **`+8.1%`** | **`$+2.15`** | **`$6.87`** | `1.35` |
| **`APEX_ALPHA_1H`** (`0.01`) | `L1500` | 20 / 39.2% / 75.0% / `$+7.69` / `+9.7%` | 6 / 17.1% / 66.7% / `$+0.23` / `+1.0%` | 26 / 30.2% / 73.1% / `0.691` | `$0.28` | **`$+7.93`** | **`+7.8%`** | **`$+2.11`** | **`$6.87`** | `1.35` |
| **`APEX_ALPHA_1H`** (`0.01`) | `L3000` | 20 / 39.2% / 75.0% / `$+7.81` / `+9.9%` | 6 / 17.1% / 66.7% / `$+0.23` / `+1.0%` | 26 / 30.2% / 73.1% / `0.690` | `$0.28` | **`$+8.05`** | **`+7.9%`** | **`$+2.15`** | **`$6.87`** | `1.35` |
| **`APEX_ALPHA_1H`** (`0.05`) | `L1500` | 19 / 37.3% / 78.9% / `$+10.40` / `+12.7%` | 6 / 17.1% / 83.3% / `$+4.99` / `+22.7%` | 25 / 29.1% / 80.0% / `0.692` | `$1.36` | **`$+15.39`** | **`+14.9%`** | **`$+4.10`** | `$6.52` | `1.99` |
| **`CREV_1H_045`** (`0.01`) | `L500` | 9 / 17.6% / 44.4% / `$+4.53` / `+16.5%` | 4 / 11.4% / 75.0% / `$+12.65` / `+111.4%` | 13 / 15.1% / 53.8% / `0.385` | `$0.23` | `$+17.18` | `+44.2%` | `$+4.58` | `$12.31` | `2.00` |
| **`CREV_1H_045`** (`0.01`) | `L1500` | 9 / 17.6% / 44.4% / `$+4.13` / `+14.8%` | 4 / 11.4% / 75.0% / `$+12.65` / `+111.4%` | 13 / 15.1% / 53.8% / `0.388` | `$0.24` | `$+16.77` | `+42.8%` | `$+4.47` | `$12.31` | `1.98` |
| **`CREV_1H_045`** (`0.01`) | `L3000` | 9 / 17.6% / 44.4% / `$+4.05` / `+14.5%` | 4 / 11.4% / 75.0% / `$+12.65` / `+111.4%` | 13 / 15.1% / 53.8% / `0.389` | `$0.24` | `$+16.69` | `+42.5%` | `$+4.45` | `$12.39` | `1.97` |
| **`CREV_1H_045`** (`0.05`) | `L1500` | 10 / 19.6% / 50.0% / `$+11.10` / `+38.4%` | 4 / 11.4% / 75.0% / `$+12.36` / `+106.1%` | 14 / 16.3% / 57.1% / `0.364` | `$1.23` | `$+23.46` | `+57.9%` | `$+6.26` | `$10.17` | `2.55` |
| **`CREV_1H_495`** (`0.01`) | `L500` | 12 / 23.5% / 58.3% / `$+17.51` / `+45.5%` | 4 / 11.4% / 75.0% / `$+12.01` / `+100.1%` | 16 / 18.6% / **62.5%** / `0.403` | `$0.29` | **`$+29.52`** | **`+58.5%`** | **`$+7.87`** | `$9.10` | **`2.72`** |
| **`CREV_1H_495`** (`0.01`) | `L1500` | 12 / 23.5% / 58.3% / `$+17.27` / `+44.6%` | 4 / 11.4% / 75.0% / `$+12.01` / `+100.1%` | 16 / 18.6% / **62.5%** / `0.405` | `$0.30` | **`$+29.27`** | **`+57.7%`** | **`$+7.81`** | `$9.10` | **`2.70`** |
| **`CREV_1H_495`** (`0.01`) | `L3000` | 12 / 23.5% / 58.3% / `$+17.19` / `+44.3%` | 4 / 11.4% / 75.0% / `$+12.01` / `+100.1%` | 16 / 18.6% / **62.5%** / `0.406` | `$0.30` | **`$+29.19`** | **`+57.5%`** | **`$+7.78`** | `$9.18` | **`2.69`** |
| **`CREV_1H_495`** (`0.05`) | `L1500` | 12 / 23.5% / 58.3% / `$+18.50` / `+49.3%` | 4 / 11.4% / 75.0% / `$+11.71` / `+95.3%` | 16 / 18.6% / 62.5% / `0.389` | `$1.44` | `$+30.21` | `+60.7%` | `$+8.06` | `$6.63` | `2.99` |
| **`PURE_POLY_1H`** (`0.01`) | `L500–L3000` | 16 / 31.4% / 81.2% / `$-2.06` / `-2.0%` | 4 / 11.4% / 100.0% / `$+4.92` / `+18.2%` | 20 / 23.3% / 85.0% / `0.827` | `$0.22` | `$+2.86` | `+2.2%` | `$+0.76` | `$17.65` | `1.15` |
| **`PURE_POLY_1H`** (`0.05`) | `L500–L3000` | 16 / 31.4% / 81.2% / `$-2.78` / `-2.7%` | 4 / 11.4% / 100.0% / `$+4.75` / `+17.4%` | 20 / 23.3% / 85.0% / `0.827` | `$1.11` | `$+1.97` | `+1.5%` | `$+0.53` | `$17.86` | `1.10` |
| **`TWAP_ENDGAME_1H`** (`0.01`/`0.05`) | `L500–L3000` | 1 / 2.0% / 100.0% / `$+0.25` / `+5.3%` | 0 / 0.0% / — / `$0.00` | 1 / 1.2% / 100.0% / `0.950` | `$0.00` | `$+0.25` | `+5.3%` | `$+0.07` | `$0.00` | `inf` |

---

### 8. Actionable 1h Config & Architecture Findings

1. **`har_mr_1h` Double-Hour-Skip Leak (`skip_settlement_utc_hours=[0, 8, 16]`)**:
   - `config/research/btc_1h_har_mr_taker.json` sets BOTH `skip_utc_hours: [0, 8, 16]` AND `skip_settlement_utc_hours: [0, 8, 16]`, which silently drops **6/24 hours (`{0, 7, 8, 15, 16, 23}` UTC)**.
   - Clearing ONLY `skip_settlement_utc_hours: []` (`HAR_MR_1H_NO_SSKIP`) lifts `HAR_MR_1H` from **`+$0.47` (`+0.4%` ROI)** to **`+$7.22` (`+5.9%` ROI, `+$1.92/day`, `78.1%` WR, `MaxDD $8.98`, PF `1.28`)** — positive in BOTH Train (`+$0.80`) and OOS (`+$6.42`, `87.5%` WR)!
   - **Warning on `HAR_MR_1H_UPLIFT`**: Disabling `use_rv60_vol_floor=False` + `dvol_vol_weight=0.0` + `entry_start_sec=1440` (per earlier `horizon_1h_alpha_uplift` suggestion) **loses `-$9.29` (`-4.5%` ROI, `70.4%` WR)** on the 88-window Dec 6–10 tape because it floods mid-hour elevated-vol chop (`54` trades). **Keep `use_rv60_vol_floor=True`, `dvol_vol_weight=0.25`, and `entry_start_sec=1800`.**
2. **Fee Tier `0.01` vs `0.05` Sensitivity**:
   - On `HAR_MR_1H_LIVE`, paying `0.05` fee (as `SandboxExecutionClient` accidentally charged `POLY-PAPER-APEX-BTC1H`!) flips `+$0.47` (`+0.4%`) to **`-$2.44` (`-2.4%`)** (`$1.21` fees vs `$0.25`). On `HAR_MR_1H_NO_SSKIP`, `0.01` earns `+$7.22` vs `+$3.48` at `0.05`.
   - Zero latency cliff across `L500 -> L3000` on ALL 1h strategies (`HAR_MR_1H_NO_SSKIP`: `$+7.76 -> $+7.22 -> $+7.17`; `CREV_1H_495`: `$+29.52 -> $+29.27 -> $+29.19`), confirming 1h CLOB books do not outrun `500–3000ms` latency.
3. **`CREV_1H_495` (`convex_reversal` 1h Underdog) Is the #1 Standalone 1h Engine**:
   - `16` trades (`18.6%` rate), **`62.5%` WR** at `0.405` avgPx, **`+$29.27` (`+57.7%` ROI, `+$7.81/day`, PF `2.70`)** at `theta=0.01`, and even **`+$30.21` (`+60.7%` ROI)** at `theta=0.05`!
   - Crucially, `CREV_1H_495` trades **underdogs (`0.18–0.495`) in `t_rel in [540s, 3240s]`** while `HAR_MR_1H` trades **second-half favorites (`0.66–0.94`) in `[1800s, 3480s]`** — making them **orthogonal/complementary** even inside the 1h horizon!
4. **`apex_alpha 1h` 5-Share Kelly Sensitivity Under Compounding**:
   - Solo (`$100`–`$500`): `+$7.93` to `+$9.80` (`+6.9%–+7.8%` ROI, `73.1%` WR, `$6.87` MaxDD). However, inside a shared compounding portfolio where 15m grew equity above `$130`, `ApexAlpha`'s `kelly_risk_pct >= 0.015` threshold unlocked 4 extra low-conviction `0.55–0.62` trades (`26 -> 30` trades) that went `0W/4L`, dragging `APEX_1H` from `+$9.80` down to `-$1.88`! Raising `min_p_side` (`0.62 -> 0.66`) or `entry_min_price` (`0.55 -> 0.65`) fixes this leak cleanly.
5. **`pure_poly 1h` & `twap_endgame 1h`**:
   - `pure_poly 1h` (`+$2.86, +2.2%` ROI, `MaxDD $17.65`) is blocked on `32,867` ticks by `max_lead_flips=1` and suffers negative Train (`-$2.06`) on expensive `0.83` favorites.
   - `twap_endgame 1h` fired only **1 trade (`+$0.25`) across 86 windows (`1.2%` trade rate)** (`before_endgame_window`: 151,431 blocks, `z_below_threshold`: 16,544 blocks) AND structurally mismatches 1h's exact-candle-open settlement. Do **not** deploy `twap_endgame 1h`.

---

### 9. Focused 15m + 1h Portfolio Synergy (Correlation, Diversification & Shared Collateral)

#### 9A. Correlation & Loss Co-Occurrence (`L1500`, `3.75` days)

Reference 15m benchmarks (`L1500`, `theta=0.05`):
- `APEX_15M_1TR` (`btc_15m_apex_alpha_paper.json`): `98` trades, `43.9%` WR, `+$42.71` (`+$11.39/day`, `MaxDD $17.10`, OOS `+$7.84 / +9.3%` ROI).
- `CREV_15M_495` (`btc_15m_convex_ask495_paper.json`): `118` trades, `48.5%` TR / `38.0%` OOS WR, `+$70.18` (`+$18.71/day`, `MaxDD $27.78`, OOS `+$4.97 / +2.8%` ROI).

| 15m vs 1h Pair | Hourly Corr (All) | Hourly Corr (Both Active) | Daily Corr (`n=5d`) | `P(1h loss)` | `P(1h loss \| 15m loss)` | Dec 6 (`15m/1h`) | Dec 7 (`15m/1h`) | Dec 8 (`15m/1h`) | Dec 9 (`15m/1h`) | Dec 10 (`15m/1h`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `APEX_15M_1TR` vs `HAR_MR_1H_LIVE` | `+0.088` | `+0.228` (`n=19`) | `+0.768` | `25.9%` | `37.5%` (3/8) | `-0.04 / -2.47` | `+32.05 / +1.37` | `+0.42 / -2.22` | `+24.30 / +5.76` | `-14.02 / -1.97` |
| `APEX_15M_1TR` vs `HAR_MR_1H_NO_SSKIP` | `+0.112` | `+0.282` (`n=21`) | `+0.863` | `21.9%` | `37.5%` (3/8) | `-0.04 / -2.47` | `+32.05 / +4.60` | `+0.42 / -1.33` | `+24.30 / +8.39` | `-14.02 / -1.97` |
| `APEX_15M_1TR` vs `APEX_ALPHA_1H` | `+0.085` | `+0.292` (`n=17`) | `+0.646` | `26.9%` | `40.0%` (2/5) | `-0.04 / +1.54` | `+32.05 / +5.05` | `+0.42 / +1.11` | `+24.30 / +0.23` | `-14.02 / +0.00` |
| **`APEX_15M_1TR` vs `CREV_1H_495`** | **`+0.068`** | **`-0.009`** (`n=12`) | **`-0.200`** | `37.5%` | `50.0%` (1/2) | `-0.04 / +0.00` | `+32.05 / -5.60` | **`+0.42 / +25.23`** | `+24.30 / +9.64` | `-14.02 / +0.00` |
| **`CREV_15M_495` vs `CREV_1H_495`** | **`+0.134`** | **`+0.037`** (`n=15`) | **`-0.129`** | `37.5%` | `75.0%` (3/4) | `+3.25 / +0.00` | `+44.71 / -5.60` | **`+5.03 / +25.23`** | `+37.92 / +9.64` | `-20.73 / +0.00` |

**Key Diversification Finding**:
- Favorite-1h (`HAR_MR_1H` / `APEX_ALPHA_1H`) has **near-zero hourly correlation (`+0.085..+0.112`)** overall with 15m, though daily PnL is moderately pro-cyclical (`+0.65..+0.86`) because both enjoy clean trending/vol regimes (Dec 7 & Dec 9) and flatten during choppy Dec 10 morning.
- **Underdog-1h (`CREV_1H_495`) is genuinely anti-cyclical (`daily corr = -0.200`, `hourly_both_active = -0.009`)**: on **Dec 8** when `APEX_15M_1TR` stalled at `+$0.42`, `CREV_1H_495` printed **`+$25.23`**!

#### 9B. Chronological Cash-Locked Shared-Collateral Simulation (`$100 / $200 / $500`, `L1500`)

| Bankroll | Portfolio Configuration | Trades | WR% | End Eq | Net PnL | Bankroll Ret% | Cost ROI% | `$/day` | MaxDD% (`$`) | Avg / Peak Lock% | Skips |
| :---: | :--- | ---: | :---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`$100`** | `SOLO_15M_APEX_1TR` | 98 | 43.9% | `$145.82` | `$+45.82` | `+45.8%` | `+19.6%` | `$+12.43` | `14.2%` (`$23.71`) | `0.0% / 2.8%` | 0 |
| **`$100`** | `PORT_15M_1TR + HAR_NSS` | 129 | 51.9% | `$149.16` | `$+49.16` | `+49.2%` | `+13.9%` | `$+13.22` | `16.4%` (`$28.71`) | `0.3% / 4.6%` | 0 |
| **`$100`** | `PORT_15M_1TR + CREV1H_495` | 120 | 45.0% | `$166.15` | `$+66.15` | `+66.2%` | `+21.1%` | `$+17.79` | `16.4%` (`$32.31`) | `0.2% / 4.9%` | 0 |
| **`$100`** | **`PORT_15M_1TR + HAR_NSS + CREV1H`** | **152** | **52.6%** | **`$178.21`** | **`$+78.21`** | **`+78.2%`** | `+17.6%` | **`$+20.86`** | `15.8%` (`$33.27`) | `0.6% / 7.9%` | **0** |
| **`$200`** | `SOLO_15M_APEX_1TR` | 99 | 43.4% | `$278.40` | `$+78.40` | `+39.2%` | `+17.7%` | `$+21.26` | `13.9%` (`$43.84`) | `0.0% / 2.8%` | 0 |
| **`$200`** | `PORT_15M_1TR + HAR_NSS` | 131 | 51.9% | `$281.91` | `$+81.91` | `+41.0%` | `+14.4%` | `$+22.03` | `14.6%` (`$47.32`) | `0.2% / 3.7%` | 0 |
| **`$200`** | `PORT_15M_1TR + CREV1H_495` | 121 | 44.6% | `$296.52` | `$+96.52` | `+48.3%` | `+18.3%` | `$+25.96` | `16.0%` (`$55.98`) | `0.2% / 4.0%` | 0 |
| **`$200`** | **`PORT_15M_1TR + HAR_NSS + CREV1H`** | **154** | **52.6%** | **`$313.59`** | **`$+113.59`** | **`+56.8%`** | `+17.2%` | **`$+30.29`** | `14.8%` (`$53.87`) | `0.4% / 4.4%` | **0** |
| **`$500`** | `SOLO_15M_APEX_1TR` | 99 | 43.4% | `$699.63` | `$+199.63` | `+39.9%` | `+19.7%` | `$+54.14` | `11.6%` (`$89.90`) | `0.0% / 2.3%` | 0 |
| **`$500`** | `PORT_15M_1TR + HAR_NSS` | 131 | 51.9% | `$711.31` | `$+211.31` | `+42.3%` | `+18.4%` | `$+56.82` | `11.8%` (`$92.75`) | `0.1% / 3.3%` | 0 |
| **`$500`** | `PORT_15M_1TR + CREV1H_495` | 121 | 44.6% | `$721.58` | `$+221.58` | `+44.3%` | `+20.3%` | `$+59.58` | `12.2%` (`$98.28`) | `0.1% / 3.3%` | 0 |
| **`$500`** | **`PORT_15M_1TR + HAR_NSS + CREV1H`** | **154** | **52.6%** | **`$742.24`** | **`$+242.24`** | **`+48.4%`** | `+19.8%` | **`$+64.60`** | **`11.7%`** (`$96.69`) | `0.2% / 3.4%` | **0** |

### 10. Concrete Recommendations for Phase 2 (`15m + 1h` Focused Portfolio)

1. **Zero Collateral Contention**: Even at a `$100` shared bankroll running 15m + two 1h sleeves concurrently, **peak locked collateral is only `7.9%` (`0.6%` average) with `0` cash-skips**. Both horizons co-exist effortlessly on a single shared USDC wallet with `cash_reserve_pct = 0.30`.
2. **Recommended 1h Lineup Alongside the New 15m Engine**:
   - **Sleeve 1h-A (`HAR-MR-1h`, `theta=0.01`)**: Fix `btc_1h_har_mr_taker.json` by setting `skip_settlement_utc_hours: []` (keeping `skip_utc_hours: [0, 8, 16]`, `use_rv60_vol_floor: true`, `dvol_vol_weight: 0.25`, `entry_start_sec: 1800`). Adds **`+7.22` (`78.1%` WR)** and boosts portfolio win rate by **+8.7 pp** (`43.9% -> 52.6%`) for smoother daily equity.
   - **Sleeve 1h-B (`CREV-1h-Ask495`, `theta=0.01`)**: Incubate a new Shadow Paper 1h `convex_reversal` underdog slot (`0.18–0.495`, `entry_start_sec=540`, `entry_cutoff_sec=360`, `min_impulse_bps=3.5`, `min_taker_ev=0.06`). It delivers **`+$29.27` (`+57.7%` ROI, `62.5%` WR)** with **negative daily correlation (`-0.200`)** to 15m, lifting `$100` portfolio return from `+45.8%` to **`+78.2%` (`+$20.86/day`)** at nearly identical MaxDD (`15.8%` vs `14.2%`).
   - **Retire / Leave Off**: Do not run `twap_endgame 1h` (1.2% trade rate + TWAP strike mismatch) or `pure_poly 1h` (weak `-2.0%` Train / `$17.65` MaxDD), and keep `apex_alpha 1h`'s `min_p_side >= 0.66` / `entry_min_price >= 0.65` if scaled above `$130` equity.
