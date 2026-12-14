"""Tests for the modular NautilusTrader 2.0 per-strategy hierarchy and StrategyRegistry."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import (
    MakerTakerFeeModel,
    ProbabilityPriceFeeModel,
    StaticLatencyModel,
)
from nautilus_trader.live.config import resolve_path
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    StrategyId,
    TraderId,
)
from nautilus_trader.trading import ImportableStrategyConfig, Strategy

from poly_mm.almach_btc5m import AlmachBtc5mStateMachine
from poly_mm.apex_alpha import ApexAlphaStateMachine
from poly_mm.backtest import (
    BINANCE_VENUE,
    NS_PER_MS,
    NS_PER_SEC,
    _make_binary_option,
    _make_spot_instrument,
    _poly_quote,
    _spot_quote,
)
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.convex_reversal import ConvexReversalStateMachine
from poly_mm.har_mr_1h import Btc1hHarMrStateMachine
from poly_mm.multi_horizon_15m import MultiHorizon15mStateMachine
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.preopen_mr_5m import PreOpenMr5mStateMachine
from poly_mm.pure_mm import PurePolyStateMachine
from poly_mm.regime_mm import RegimeAdaptiveMMStateMachine
from poly_mm.regime_mm_v2 import RegimeAdaptiveMMV2StateMachine
from poly_mm.sniper_state_machine import SniperWindowStateMachine
from poly_mm.state_machine import WindowStateMachine
from poly_mm.strategies import (
    AlmachBtc5mStrategy,
    ApexAlphaStrategy,
    BasePolymarketStrategy,
    ConvexAsk495Strategy,
    ConvexReversalStrategy,
    FavoriteMMStrategy,
    HarMr1hStrategy,
    MtfSniperStrategy,
    MultiHorizon15mStrategy,
    PreOpenMr5mStrategy,
    PurePolyStrategy,
    RegimeAdaptiveMMStrategy,
    RegimeAdaptiveMMV2Strategy,
    StrategyRegistry,
    StrategySpec,
    TwapEndgameStrategy,
    build_shadow_strategy,
    default_registry,
    make_shadow_strategy_class,
    register_strategy,
)
from poly_mm.twap_endgame import TwapEndgameStateMachine

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_CONFIG_DIR = REPO_ROOT / "config" / "research"

EXPECTED_STRATEGIES: tuple[tuple[str, type[BasePolymarketStrategy], type[Any], bool], ...] = (
    ("favorite_mm", FavoriteMMStrategy, WindowStateMachine, True),
    ("pure_poly", PurePolyStrategy, PurePolyStateMachine, False),
    ("mtf_sniper", MtfSniperStrategy, SniperWindowStateMachine, True),
    ("btc_1h_har_mr", HarMr1hStrategy, Btc1hHarMrStateMachine, True),
    ("btc_5m_preopen_mr", PreOpenMr5mStrategy, PreOpenMr5mStateMachine, True),
    ("twap_endgame", TwapEndgameStrategy, TwapEndgameStateMachine, True),
    ("almach_btc5m", AlmachBtc5mStrategy, AlmachBtc5mStateMachine, True),
    ("convex_reversal", ConvexReversalStrategy, ConvexReversalStateMachine, True),
    ("convex_ask495", ConvexAsk495Strategy, ConvexReversalStateMachine, True),
    ("regime_mm", RegimeAdaptiveMMStrategy, RegimeAdaptiveMMStateMachine, True),
    ("apex_alpha", ApexAlphaStrategy, ApexAlphaStateMachine, True),
    ("regime_mm_v2", RegimeAdaptiveMMV2Strategy, RegimeAdaptiveMMV2StateMachine, True),
    ("multi_horizon_15m", MultiHorizon15mStrategy, MultiHorizon15mStateMachine, True),
)


def _make_config(
    strategy_type: str = "favorite_mm",
    *,
    symbol: str = "BTC",
    interval_mins: int = 5,
    strategy_id: str | None = None,
    strategy_label: str | None = None,
    params: StrategyParams | None = None,
) -> BuyOnlyMMConfig:
    if params is None:
        params = StrategyParams(
            symbol=symbol,
            interval_mins=interval_mins,
            strategy_type=strategy_type,  # type: ignore[arg-type]
        )
    sid = strategy_id or f"TEST-{strategy_type.upper().replace('_', '-')}-001"
    return BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str(f"{symbol}USDT.BINANCE"),
        params=params,
        strategy_label=strategy_label,
        strategy_id=StrategyId(sid),
    )


# ======================================================================
# 1. Default Registry & Class Metadata
# ======================================================================


def test_default_registry_contains_all_builtin_strategies() -> None:
    registry = default_registry()
    expected_types = [t for t, _, _, _ in EXPECTED_STRATEGIES]
    assert registry.list_types() == expected_types
    assert len(registry) == len(expected_types)
    assert len(registry.list_specs()) == len(expected_types)

    for strategy_type, expected_cls, _, requires_binance in EXPECTED_STRATEGIES:
        assert strategy_type in registry
        spec = registry.get(strategy_type)
        assert isinstance(spec, StrategySpec)
        assert spec.strategy_type == strategy_type
        assert spec.strategy_cls is expected_cls
        assert spec.requires_binance_feed is requires_binance
        assert spec.config_cls is BuyOnlyMMConfig
        assert spec.default_label == expected_cls.DEFAULT_LABEL

    with pytest.raises(KeyError, match="Unknown strategy_type"):
        registry.get("nonexistent_strategy")


def test_strategy_class_policy_hooks() -> None:
    assert FavoriteMMStrategy.REQUIRES_BINANCE_FEED is True
    assert PurePolyStrategy.REQUIRES_BINANCE_FEED is False
    assert MtfSniperStrategy.REQUIRES_BINANCE_FEED is True
    assert HarMr1hStrategy.REQUIRES_BINANCE_FEED is True
    assert PreOpenMr5mStrategy.REQUIRES_BINANCE_FEED is True
    assert PreOpenMr5mStrategy.PREOPEN_QUOTE_LEAD_SEC == pytest.approx(120.0)
    assert TwapEndgameStrategy.REQUIRES_BINANCE_FEED is True
    assert TwapEndgameStrategy.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK is False


# ======================================================================
# 2. Per-Strategy Instantiation, State Machines, & describe()
# ======================================================================


@pytest.mark.parametrize(
    ("strategy_type", "expected_cls", "expected_sm_cls", "expected_binance"),
    EXPECTED_STRATEGIES,
)
def test_registered_strategy_live_instantiation_and_state_machine(
    strategy_type: str,
    expected_cls: type[BasePolymarketStrategy],
    expected_sm_cls: type[Any],
    expected_binance: bool,
) -> None:
    registry = default_registry()
    interval_mins = {
        "btc_1h_har_mr": 60,
        "convex_ask495": 15,
        "apex_alpha": 15,
        "multi_horizon_15m": 15,
    }.get(strategy_type, 5)
    cfg = _make_config(strategy_type, interval_mins=interval_mins)

    strat = registry.create_strategy(cfg, mode="live")
    assert isinstance(strat, Strategy)
    assert isinstance(strat, BasePolymarketStrategy)
    assert type(strat) is expected_cls
    assert strat.use_binance_feed is expected_binance

    start_ns = 1_735_689_600 * NS_PER_SEC
    end_ns = start_ns + interval_mins * 60 * NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id=f"cond-{strategy_type}",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    assert type(sm) is expected_sm_cls

    meta = strat.describe()
    assert meta["strategy_id"] == str(cfg.strategy_id)
    assert meta["strategy_type"] == strategy_type
    assert meta["class_name"] == expected_cls.__name__
    assert meta["symbol"] == "BTC"
    assert meta["interval_mins"] == interval_mins
    assert meta["use_binance_feed"] is expected_binance
    assert meta["label"] == expected_cls.DEFAULT_LABEL


def test_convex_ask495_strategy_enforces_its_code_level_entry_cap() -> None:
    config = _make_config(
        "convex_reversal",
        interval_mins=15,
        params=StrategyParams(
            symbol="BTC",
            interval_mins=15,
            strategy_type="convex_reversal",
            entry_min_price=0.18,
            entry_max_price=0.45,
            convex_reversal={"entry_max_price": 0.45},
        ),
    )
    strategy = ConvexAsk495Strategy(config)
    start_ns = 1_735_689_600 * NS_PER_SEC
    sm = strategy._create_state_machine(
        condition_id="ask495-code-cap",
        window_start_ns=start_ns,
        window_end_ns=start_ns + 15 * 60 * NS_PER_SEC,
    )

    assert sm.params.entry_max_price == pytest.approx(0.495)


def test_state_machine_factory_injection_override_is_honored() -> None:
    sentinel = object()
    captured: list[dict[str, Any]] = []

    def _factory(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return sentinel

    cfg = _make_config("pure_poly")
    strat = PurePolyStrategy(cfg, state_machine_factory=_factory)
    sm = strat._create_state_machine(
        condition_id="cond-factory",
        window_start_ns=100,
        window_end_ns=200,
    )
    assert sm is sentinel
    assert len(captured) == 1
    assert captured[0]["condition_id"] == "cond-factory"


def test_twap_endgame_disables_mid_window_spot_anchor_fallback() -> None:
    cfg = _make_config("twap_endgame", interval_mins=15)
    strat = TwapEndgameStrategy(cfg)
    strat._last_spot_mid = 100_000.0
    start_ns = 1_735_689_600 * NS_PER_SEC
    end_ns = start_ns + 15 * 60 * NS_PER_SEC
    # Simulate mid-window registration timestamp
    strat._monotonic_ts_ns = start_ns + 120 * NS_PER_SEC

    up_inst = _make_binary_option("cond-te", "UP", "Up", start_ns, end_ns, interval_mins=15)
    dn_inst = _make_binary_option("cond-te", "DN", "Down", start_ns, end_ns, interval_mins=15)
    strat.subscribe_quotes = lambda _inst_id: None  # type: ignore[method-assign]

    ctx = strat._register_window("cond-te", up_inst.id, dn_inst.id, start_ns, end_ns)
    assert isinstance(ctx.sm, TwapEndgameStateMachine)
    assert ctx.sm.spot_open is None
    assert strat._last_spot_mid == pytest.approx(100_000.0)


# ======================================================================
# 3. Shadow Paper Wrapper & Custom 3rd-Party Strategy Registration
# ======================================================================


@pytest.mark.parametrize(
    ("strategy_type", "expected_cls", "expected_sm_cls", "expected_binance"),
    EXPECTED_STRATEGIES,
)
def test_registered_strategy_shadow_paper_mode(
    strategy_type: str,
    expected_cls: type[BasePolymarketStrategy],
    expected_sm_cls: type[Any],
    expected_binance: bool,
) -> None:
    registry = default_registry()
    interval_mins = {
        "btc_1h_har_mr": 60,
        "convex_ask495": 15,
        "apex_alpha": 15,
        "multi_horizon_15m": 15,
    }.get(strategy_type, 5)
    cfg = _make_config(strategy_type, interval_mins=interval_mins)

    strat = registry.create_strategy(cfg, mode="paper", virtual_bankroll_usdc=250.0)
    assert isinstance(strat, Strategy)
    assert isinstance(strat, ShadowPaperBuyOnlyMMStrategy)
    assert isinstance(strat, expected_cls)
    assert strat.use_binance_feed is expected_binance
    assert make_shadow_strategy_class(expected_cls) is type(strat)

    start_ns = 1_735_689_600 * NS_PER_SEC
    end_ns = start_ns + interval_mins * 60 * NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id=f"shadow-{strategy_type}",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    assert type(sm) is expected_sm_cls

    with pytest.raises(RuntimeError, match="NEVER submit orders"):
        strat.submit_order(None)
    with pytest.raises(RuntimeError, match="NEVER cancel orders"):
        strat.cancel_order(None)

    meta = strat.describe()
    assert meta["strategy_type"] == strategy_type
    assert meta["is_shadow_paper"] is True
    assert meta["base_class_name"] == expected_cls.__name__


@dataclass
class _DummyCustomStateMachine:
    condition_id: str
    window_start_ns: int
    window_end_ns: int
    tag: str = "custom-alpha"


class _CustomThirdPartyStrategy(BasePolymarketStrategy):
    """Custom 3rd-party Polymarket strategy for registry extensibility testing."""

    STRATEGY_TYPE: ClassVar[str] = "custom_alpha"
    DEFAULT_LABEL: ClassVar[str] = "Custom-Alpha"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = False

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> _DummyCustomStateMachine:
        return _DummyCustomStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
        )


def test_custom_third_party_strategy_registration_live_and_paper() -> None:
    isolated = StrategyRegistry()
    spec = isolated.register(_CustomThirdPartyStrategy)
    assert spec.strategy_type == "custom_alpha"
    assert spec.strategy_cls is _CustomThirdPartyStrategy
    assert spec.requires_binance_feed is False

    # Duplicate registration fails unless overwrite=True
    with pytest.raises(ValueError, match="already registered"):
        isolated.register(_CustomThirdPartyStrategy)
    isolated.register(_CustomThirdPartyStrategy, overwrite=True)

    # Decorator registration on isolated registry works too
    @register_strategy(registry=isolated, strategy_type="custom_alpha_v2")
    class _DecoratedStrategy(_CustomThirdPartyStrategy):
        STRATEGY_TYPE: ClassVar[str] = "custom_alpha_v2"
        DEFAULT_LABEL: ClassVar[str] = "Custom-Alpha-V2"

    assert "custom_alpha_v2" in isolated

    # Live mode instantiation without modifying strategy.py or config.py
    cfg = _make_config("favorite_mm", strategy_id="CUSTOM-LIVE-001", strategy_label="AlphaLive")
    live_strat = isolated.create_strategy(cfg, mode="live", strategy_type="custom_alpha")
    assert isinstance(live_strat, Strategy)
    assert type(live_strat) is _CustomThirdPartyStrategy
    assert live_strat.use_binance_feed is False
    live_sm = live_strat._create_state_machine(
        condition_id="cid-live",
        window_start_ns=10,
        window_end_ns=20,
    )
    assert isinstance(live_sm, _DummyCustomStateMachine)
    assert live_strat.describe()["strategy_type"] == "custom_alpha"
    assert live_strat.describe()["label"] == "AlphaLive"

    # Paper (Shadow) mode instantiation via both registry and build_shadow_strategy
    paper_strat = isolated.create_strategy(
        cfg,
        mode="paper",
        strategy_type="custom_alpha",
        virtual_bankroll_usdc=400.0,
    )
    assert isinstance(paper_strat, Strategy)
    assert isinstance(paper_strat, ShadowPaperBuyOnlyMMStrategy)
    assert isinstance(paper_strat, _CustomThirdPartyStrategy)
    assert paper_strat.use_binance_feed is False
    paper_sm = paper_strat._create_state_machine(
        condition_id="cid-paper",
        window_start_ns=10,
        window_end_ns=20,
    )
    assert isinstance(paper_sm, _DummyCustomStateMachine)
    with pytest.raises(RuntimeError, match="NEVER submit orders"):
        paper_strat.submit_order(None)

    direct_shadow = build_shadow_strategy("custom_alpha", cfg, registry=isolated)
    assert type(direct_shadow) is type(paper_strat)

    # Decorated strategy also resolves cleanly
    v2_strat = isolated.create_strategy(cfg, mode="live", strategy_type="custom_alpha_v2")
    assert type(v2_strat) is _DecoratedStrategy


# ======================================================================
# 4. NautilusTrader 2.0 ImportableStrategyConfig Builder
# ======================================================================


@pytest.mark.parametrize(
    ("strategy_type", "expected_cls", "_sm_cls", "_binance"),
    EXPECTED_STRATEGIES,
)
def test_build_importable_config_resolvable_paths(
    strategy_type: str,
    expected_cls: type[BasePolymarketStrategy],
    _sm_cls: type[Any],
    _binance: bool,
) -> None:
    registry = default_registry()
    interval_mins = {
        "btc_1h_har_mr": 60,
        "convex_ask495": 15,
        "apex_alpha": 15,
        "multi_horizon_15m": 15,
    }.get(strategy_type, 5)
    params = StrategyParams(
        symbol="BTC",
        interval_mins=interval_mins,
        strategy_type=strategy_type,  # type: ignore[arg-type]
    )
    imp = registry.build_importable_config(
        params,
        strategy_id=f"IMP-{strategy_type.upper().replace('_', '-')}-01",
        tg_summary_mins=15,
    )
    assert isinstance(imp, ImportableStrategyConfig)
    assert resolve_path(imp.strategy_path) is expected_cls
    assert resolve_path(imp.config_path) is BuyOnlyMMConfig
    assert imp.config["strategy_id"] == f"IMP-{strategy_type.upper().replace('_', '-')}-01"
    assert imp.config["spot_instrument_id"] == "BTCUSDT.BINANCE"
    assert imp.config["params"]["strategy_type"] == strategy_type
    assert imp.config["params"]["symbol"] == "BTC"
    assert imp.config["tg_summary_mins"] == 15


# ======================================================================
# 5. Real NautilusTrader BacktestEngine Smoke Tests
# ======================================================================


def _build_engine(
    trader_id: str,
    *,
    taker_fee_theta: float = 0.05,
    include_binance: bool = True,
) -> BacktestEngine:
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId(trader_id),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    if include_binance:
        engine.add_venue(
            venue=BINANCE_VENUE,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            starting_balances=[Money(100_000.0, usdt)],
            fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
            book_type=BookType.L1_MBP,
        )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(50_000.0, usdc)],
        fee_model=ProbabilityPriceFeeModel(
            maker_rate=Decimal("0"),
            taker_rate=Decimal(str(taker_fee_theta)),
        ),
        latency_model=StaticLatencyModel(
            base_latency_nanos=20 * NS_PER_MS,
            insert_latency_nanos=0,
            update_latency_nanos=0,
            cancel_latency_nanos=50 * NS_PER_MS,
        ),
        book_type=BookType.L1_MBP,
    )
    return engine


def test_backtest_engine_smoke_pure_poly_strategy_directly() -> None:
    """Run PurePolyStrategy directly in BacktestEngine with zero Binance feed."""
    params = load_params(RESEARCH_CONFIG_DIR / "btc_5m_pure_taker_canary.json")
    start_ns = 1_735_689_600 * NS_PER_SEC
    end_ns = start_ns + 300 * NS_PER_SEC
    cond_id = "cond-pure-poly-smoke"

    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option(cond_id, "UP", "Up", start_ns, end_ns, interval_mins=5)
    dn_inst = _make_binary_option(cond_id, "DN", "Down", start_ns, end_ns, interval_mins=5)

    engine = _build_engine("BT-PURE-POLY-001", taker_fee_theta=params.taker_fee_theta)
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id=cond_id,
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        params=params,
        strategy_id=StrategyId("PURE-POLY-SMOKE-001"),
    )
    strategy = PurePolyStrategy(cfg)
    assert type(strategy) is PurePolyStrategy
    assert strategy.use_binance_feed is False
    engine.add_strategy(strategy)

    # Feed strictly Polymarket Up/Down ticks (zero Binance ticks needed)
    ticks = []
    for sec in range(0, 301):
        ts_ns = start_ns + sec * NS_PER_SEC
        if sec < 15:
            up_bid, up_ask = 0.72, 0.74
            dn_bid, dn_ask = 0.26, 0.28
        elif sec < 130:
            # Stable early-tranche band (0.75-0.85, spread <= 0.02, held >= 5s)
            up_bid, up_ask = 0.79, 0.81
            dn_bid, dn_ask = 0.19, 0.21
        else:
            # Main-tranche favorite band (0.88-0.96, spread <= 0.02)
            up_bid, up_ask = 0.90, 0.92
            dn_bid, dn_ask = 0.08, 0.10
        ticks.append(_poly_quote(up_inst.id, up_bid, up_ask, ts_ns))
        ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, ts_ns + 1_000_000))

    engine.add_data(ticks, sort=True)
    engine.run()

    assert cond_id in strategy._windows
    assert isinstance(strategy._windows[cond_id].sm, PurePolyStateMachine)
    orders = engine.cache.orders()
    assert len(orders) > 0
    assert all(order.side == OrderSide.BUY for order in orders)
    assert any(order.filled_qty.as_double() > 0.0 for order in orders)


def test_backtest_engine_smoke_twap_endgame_strategy_directly() -> None:
    """Run TwapEndgameStrategy directly in BacktestEngine through a full 15m window."""
    params = load_params(RESEARCH_CONFIG_DIR / "btc_15m_twap_endgame_live.json")
    start_ns = 1_735_689_600 * NS_PER_SEC
    end_ns = start_ns + 900 * NS_PER_SEC
    cond_id = "cond-twap-endgame-smoke"

    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option(cond_id, "UP", "Up", start_ns, end_ns, interval_mins=15)
    dn_inst = _make_binary_option(cond_id, "DN", "Down", start_ns, end_ns, interval_mins=15)

    engine = _build_engine("BT-TWAP-ENDGAME-001", taker_fee_theta=params.taker_fee_theta)
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id=cond_id,
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        params=params,
        strategy_id=StrategyId("TWAP-ENDGAME-SMOKE-001"),
    )
    strategy = TwapEndgameStrategy(cfg)
    assert type(strategy) is TwapEndgameStrategy
    assert strategy.use_binance_feed is True
    engine.add_strategy(strategy)

    ticks = []
    # Pre-open 70s Binance warmup so opening 60s TWAP coverage >= 45s
    for sec in range(-70, 0):
        ts_ns = start_ns + sec * NS_PER_SEC
        ticks.append(_spot_quote(spot_inst.id, 100_000.0, ts_ns))

    # Window ticks: clean rally to +150 bps above open so final 180s locks p_true > 0.99
    for sec in range(0, 901):
        ts_ns = start_ns + sec * NS_PER_SEC
        if sec <= 600:
            mid = 100_000.0 + (sec / 600.0) * 1_500.0
        else:
            mid = 101_500.0 + ((sec % 3) - 1) * 2.0
        ticks.append(_spot_quote(spot_inst.id, mid, ts_ns))

        # Only emit Polymarket quotes at 1s cadence during window
        if sec < 720:
            up_bid, up_ask = 0.85, 0.87
            dn_bid, dn_ask = 0.13, 0.15
        elif sec < 810:
            # Endgame window (tau <= 180s): maker bid joins/improves at 0.95-0.96
            up_bid, up_ask = 0.95, 0.97
            dn_bid, dn_ask = 0.03, 0.05
        else:
            # Retail ask dips to 0.95 -> fills resting maker bid or taker endgame entry
            up_bid, up_ask = 0.94, 0.95
            dn_bid, dn_ask = 0.05, 0.06
        ticks.append(_poly_quote(up_inst.id, up_bid, up_ask, ts_ns + 1_000_000))
        ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, ts_ns + 2_000_000))

    engine.add_data(ticks, sort=True)
    engine.run()

    assert cond_id in strategy._windows
    assert isinstance(strategy._windows[cond_id].sm, TwapEndgameStateMachine)
    orders = engine.cache.orders()
    assert len(orders) > 0
    assert all(order.side == OrderSide.BUY for order in orders)
    assert any(order.filled_qty.as_double() > 0.0 for order in orders)
