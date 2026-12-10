# Unified NautilusTrader 2.0 Strategy Base Class & 6 Standard Protocols

`BasePolymarketStrategy` (exported as `PolyStrategyBase` from `poly_mm.strategies`) is the single canonical NautilusTrader 2.0 `Strategy` base class for every Polymarket strategy in this repository. It bridges NautilusTrader's native order/event loop with six `@runtime_checkable` operational protocols so live execution, shadow-paper incubation, backtesting, Telegram telemetry, portfolio risk control, and zero-loss upgrades all speak one uniform contract.

## 1. Inheritance Chain & Shadow Paper MRO

```text
nautilus_trader.trading.Strategy
  └── BuyOnlyFavoriteMMStrategy           (order execution, cancel-on-move, fill/merge/redeem, SQLite/TG wiring)
        └── BasePolymarketStrategy        (alias: PolyStrategyBase — implements all 6 standard protocols)
              ├── FavoriteMMStrategy      (v1.0.0, strategy_type="favorite_mm")
              ├── PurePolyStrategy        (v1.0.0, strategy_type="pure_poly", zero Binance feed)
              ├── MtfSniperStrategy       (v2.0.0, strategy_type="mtf_sniper")
              ├── HarMr1hStrategy         (v1.0.0, strategy_type="btc_1h_har_mr")
              ├── PreOpenMr5mStrategy     (v1.0.0, strategy_type="btc_5m_preopen_mr")
              ├── TwapEndgameStrategy     (v2.0.0, strategy_type="twap_endgame")
              └── AlmachBtc5mStrategy     (v2.0.0, strategy_type="almach_btc5m")
```

For in-process Shadow Paper incubation, `make_shadow_strategy_class(strategy_cls)` dynamically composes:

```text
Shadow<Strategy> -> ShadowPaperBuyOnlyMMStrategy -> <Strategy> -> BasePolymarketStrategy -> BuyOnlyFavoriteMMStrategy -> Strategy
```

Because `ShadowPaperBuyOnlyMMStrategy` sits ahead of `<Strategy>` in the MRO while `BasePolymarketStrategy` remains in the chain:
- Every Shadow Paper strategy satisfies `isinstance(s, PolyStrategyProtocol)` and all 6 protocols.
- Live order submission (`submit_order` / `cancel_order`), real-time Telegram alerts (`push_tg_alert` / `tg_notification_flags`), live checkpoints (`persist_checkpoint`), and in-place live promotion remain strictly isolated.

## 2. The 6 Standard Protocols (`poly_mm.strategies.protocols`)

All 6 protocols are `@runtime_checkable` and combined into `PolyStrategyProtocol` for single-check verification (`isinstance(strategy, PolyStrategyProtocol)`).

| # | Protocol | Responsibility | Key Methods / Attributes | Value Object |
|---|---|---|---|---|
| 1 | `StorageProtocol` | SQLite `TradeStore` health & crash-safe checkpointing | `has_store()`, `storage_stats()`, `persist_checkpoint()`, `restore_checkpoints()` | `dict[str, Any]` |
| 2 | `TelegramPushProtocol` | Telegram summary snapshots, throttled alerts & flags | `build_tg_summary_snapshot()`, `push_tg_alert(key, text, *, min_interval_sec=0.0)`, `tg_notification_flags()` | `dict[str, Any]` |
| 3 | `BacktestableProtocol` | Declarative backtest metadata & lazy NT runner (zero eager `pandas` import) | `backtest_profile()`, `@classmethod run_backtest(params, *, windows=None, catalog_path=None, **kwargs)` | `FrameworkBacktestResult` |
| 4 | `VersionedStrategyProtocol` | Semantic strategy version & deterministic 12-char SHA-256 config fingerprint | `STRATEGY_VERSION: ClassVar[str]`, `config_fingerprint()`, `version_info()` | `StrategyVersionInfo` |
| 5 | `RiskManagedProtocol` | Risk telemetry snapshot, pre-trade risk gate & extensible subclass veto | `risk_snapshot()`, `can_open_new_risk(required_usdc=0.0)`, `custom_risk_veto(required_usdc=0.0)` | `StrategyRiskSnapshot` |
| 6 | `LifecycleTransitionProtocol` | Live/Paper promotion, hot-demotion, graceful drain, promotion gate & hooks | `promote_to_live(...)`, `demote_to_paper(...)`, `enter_drain_mode(...)`, `evaluate_promotion_gate(...)`, `on_promoted(...)`, `on_demoted(...)` | `LifecycleTransitionResult` |

### Key Design Guarantees
- **Headless VM friendly**: `run_backtest()` lazily imports `poly_mm.analytics.catalog_backtest.run_framework_backtest` inside the method body so production live nodes never require `pandas` at import time.
- **Deterministic fingerprinting**: `config_fingerprint()` delegates to `poly_mm.promotion.compute_strategy_fingerprint(self.params)` so display-only edits (`strategy_label`, `record_market_tape`) never alter a strategy's config fingerprint.
- **Registry-enforced audits**: `default_registry().validate_protocols(strategy_type)` and `validate_all_protocols()` verify both live and Shadow Paper conformance against `PolyStrategyProtocol`, `nautilus_trader.trading.Strategy`, and non-empty `STRATEGY_VERSION`.

## 3. Writing a New Strategy Subclass (~25 Lines)

Subclass `PolyStrategyBase`, declare class-level metadata, implement `_build_window_state_machine(...)`, and optionally override `custom_risk_veto`, `on_promoted`, or `on_demoted`:

```python
from typing import ClassVar
from poly_mm.state_machine import WindowStateMachine
from poly_mm.strategies import LifecycleTransitionResult, PolyStrategyBase, register_strategy

@register_strategy
class SpreadScalperStrategy(PolyStrategyBase):
    """Custom Polymarket spread-capture strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "spread_scalper"
    DEFAULT_LABEL: ClassVar[str] = "Spread-Scalper"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = False

    def _build_window_state_machine(self, *, condition_id: str, window_start_ns: int, window_end_ns: int):
        return WindowStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=self.params,
        )

    def custom_risk_veto(self, required_usdc: float = 0.0) -> str | None:
        return "max_clip_exceeded" if required_usdc > 25.0 else None

    def on_demoted(self, result: LifecycleTransitionResult) -> None:
        self.log.warning(f"Demoted to paper: {result.reason}")
```

Every registered subclass automatically inherits SQLite checkpoint persistence, Telegram summary snapshots, lazy NautilusTrader backtesting (`SpreadScalperStrategy.run_backtest(params)`), SHA-256 config fingerprinting, dynamic portfolio risk gating, hot-demotion/promotion lifecycle transitions, and isolated Shadow Paper execution.
