"""Central registry and NautilusTrader ImportableStrategyConfig builder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal, get_args, get_protocol_members, overload

from nautilus_trader.model import InstrumentId, StrategyId
from nautilus_trader.trading import ImportableStrategyConfig, Strategy, StrategyConfig
from pydantic import BaseModel

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.strategies.base import BasePolymarketStrategy
from poly_mm.strategies.protocols import STRATEGY_PROTOCOLS, PolyStrategyProtocol
from poly_mm.strategies.shadow import build_shadow_strategy

_BUILTIN_PARAM_STRATEGY_TYPES: frozenset[str] = frozenset(
    get_args(StrategyParams.model_fields["strategy_type"].annotation)
)


def _qualified_import_path(cls: type[Any]) -> str:
    """Return NautilusTrader ``module:qualname`` import path for ``cls``."""
    return f"{cls.__module__}:{cls.__qualname__}"


def _json_safe_config_value(value: Any) -> Any:
    """Convert Nautilus/Pydantic domain objects into JSON-safe ImportableStrategyConfig values."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (InstrumentId, StrategyId)):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe_config_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_config_value(v) for v in value]
    return value


@dataclass(frozen=True)
class StrategySpec:
    """Immutable descriptor for a registered Polymarket NautilusTrader strategy."""

    strategy_type: str
    strategy_cls: type[BasePolymarketStrategy]
    default_label: str
    requires_binance_feed: bool
    config_cls: type[StrategyConfig] = BuyOnlyMMConfig
    description: str = ""
    strategy_version: str = "1.0.0"

    @property
    def strategy_path(self) -> str:
        """NautilusTrader ``module:ClassName`` path for ``strategy_cls``."""
        return _qualified_import_path(self.strategy_cls)

    @property
    def config_path(self) -> str:
        """NautilusTrader ``module:ClassName`` path for ``config_cls``."""
        return _qualified_import_path(self.config_cls)


@dataclass(frozen=True, slots=True)
class ProtocolComplianceReport:
    """Protocol conformance audit result for a registered strategy."""

    strategy_type: str
    class_name: str
    strategy_version: str
    is_nautilus_strategy: bool
    conforms_all: bool
    protocols: dict[str, bool]
    missing_members: tuple[str, ...] = ()
    shadow_conforms_all: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


class StrategyRegistry:
    """Registry mapping ``strategy_type`` keys to NautilusTrader Strategy subclasses."""

    def __init__(self) -> None:
        self._specs: dict[str, StrategySpec] = {}

    def register(
        self,
        spec_or_cls: StrategySpec | type[BasePolymarketStrategy],
        *,
        strategy_type: str | None = None,
        default_label: str | None = None,
        requires_binance_feed: bool | None = None,
        config_cls: type[StrategyConfig] = BuyOnlyMMConfig,
        description: str = "",
        strategy_version: str | None = None,
        overwrite: bool = False,
    ) -> StrategySpec:
        """Register a :class:`StrategySpec` or :class:`BasePolymarketStrategy` subclass."""
        if isinstance(spec_or_cls, StrategySpec):
            spec = spec_or_cls
        elif isinstance(spec_or_cls, type) and issubclass(
            spec_or_cls, BasePolymarketStrategy
        ):
            resolved_type = (strategy_type or spec_or_cls.STRATEGY_TYPE).strip()
            resolved_label = (default_label or spec_or_cls.DEFAULT_LABEL).strip()
            resolved_binance = (
                spec_or_cls.REQUIRES_BINANCE_FEED
                if requires_binance_feed is None
                else bool(requires_binance_feed)
            )
            doc_lines = (spec_or_cls.__doc__ or "").strip().splitlines()
            resolved_desc = description or (doc_lines[0] if doc_lines else "")
            resolved_version = (
                strategy_version
                if strategy_version is not None
                else str(getattr(spec_or_cls, "STRATEGY_VERSION", "1.0.0"))
            ).strip()
            spec = StrategySpec(
                strategy_type=resolved_type,
                strategy_cls=spec_or_cls,
                default_label=resolved_label,
                requires_binance_feed=resolved_binance,
                config_cls=config_cls,
                description=resolved_desc,
                strategy_version=resolved_version,
            )
        else:
            msg = (
                "register() expects a StrategySpec or BasePolymarketStrategy subclass, "
                f"got {spec_or_cls!r}"
            )
            raise TypeError(msg)

        if not spec.strategy_type or spec.strategy_type == "base":
            msg = (
                f"Invalid strategy_type {spec.strategy_type!r} for "
                f"{spec.strategy_cls.__name__}"
            )
            raise ValueError(msg)
        if not issubclass(spec.strategy_cls, BasePolymarketStrategy):
            msg = (
                f"{spec.strategy_cls!r} must subclass BasePolymarketStrategy"
            )
            raise TypeError(msg)
        if spec.strategy_type in self._specs and not overwrite:
            msg = f"Strategy type {spec.strategy_type!r} is already registered"
            raise ValueError(msg)

        self._specs[spec.strategy_type] = spec
        return spec

    def get(self, strategy_type: str) -> StrategySpec:
        """Look up a registered :class:`StrategySpec` by ``strategy_type``."""
        key = strategy_type.strip()
        try:
            return self._specs[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._specs))
            msg = f"Unknown strategy_type {strategy_type!r}; available: [{available}]"
            raise KeyError(msg) from exc

    def has(self, strategy_type: str) -> bool:
        """Return True if ``strategy_type`` is registered."""
        return strategy_type.strip() in self._specs

    def __contains__(self, strategy_type: object) -> bool:
        return isinstance(strategy_type, str) and self.has(strategy_type)

    def __len__(self) -> int:
        return len(self._specs)

    def list_types(self) -> list[str]:
        """Return registered strategy_type keys in registration order."""
        return list(self._specs.keys())

    def list_specs(self) -> list[StrategySpec]:
        """Return registered :class:`StrategySpec` descriptors in registration order."""
        return list(self._specs.values())

    def validate_protocols(self, strategy_type: str) -> ProtocolComplianceReport:
        """Audit a registered strategy (and its Shadow Paper wrapper) against all 6 protocols."""
        spec = self.get(strategy_type)
        cls = spec.strategy_cls
        is_nt = issubclass(cls, Strategy)

        raw_ver = getattr(cls, "STRATEGY_VERSION", None)
        ver_str = raw_ver.strip() if isinstance(raw_ver, str) else ""
        ver_ok = bool(ver_str)

        missing: list[str] = []
        class_proto_ok: dict[str, bool] = {}
        for proto_name, proto in STRATEGY_PROTOCOLS:
            proto_missing = False
            for member in sorted(get_protocol_members(proto)):
                if not hasattr(cls, member):
                    missing.append(member)
                    proto_missing = True
                elif member == "STRATEGY_VERSION":
                    if not ver_ok:
                        missing.append(member)
                        proto_missing = True
                elif not callable(getattr(cls, member)):
                    missing.append(member)
                    proto_missing = True
            class_proto_ok[proto_name] = not proto_missing

        live_composite_ok = False
        shadow_conforms_all = False
        proto_results: dict[str, bool] = dict(class_proto_ok)

        if spec.config_cls is BuyOnlyMMConfig:
            param_type = (
                spec.strategy_type
                if spec.strategy_type in _BUILTIN_PARAM_STRATEGY_TYPES
                else "favorite_mm"
            )
            interval_mins = {
                "btc_1h_har_mr": 60,
                "convex_ask495": 15,
                "apex_alpha": 15,
                "multi_horizon_15m": 15,
            }.get(param_type, 5)
            audit_params = StrategyParams(
                symbol="BTC",
                interval_mins=interval_mins,
                strategy_type=param_type,  # type: ignore[arg-type]
            )
            slug = spec.strategy_type.upper().replace("_", "-")
            audit_cfg = BuyOnlyMMConfig(
                spot_instrument_id=(
                    InstrumentId.from_str("BTCUSDT.BINANCE")
                    if spec.requires_binance_feed
                    else None  # type: ignore[arg-type]
                ),
                params=audit_params,
                strategy_id=StrategyId(f"AUDIT-{slug}-01"),
            )
            live_inst = self.create_strategy(
                audit_cfg,
                mode="live",
                strategy_type=spec.strategy_type,
            )
            shadow_inst = self.create_strategy(
                audit_cfg,
                mode="paper",
                strategy_type=spec.strategy_type,
            )
            proto_results = {
                name: (
                    class_proto_ok[name]
                    and isinstance(live_inst, proto)
                    and (name != "versioned" or ver_ok)
                )
                for name, proto in STRATEGY_PROTOCOLS
            }
            live_composite_ok = isinstance(live_inst, PolyStrategyProtocol)
            shadow_conforms_all = (
                isinstance(shadow_inst, Strategy)
                and isinstance(shadow_inst, PolyStrategyProtocol)
                and all(isinstance(shadow_inst, proto) for _, proto in STRATEGY_PROTOCOLS)
                and ver_ok
            )
        else:
            live_composite_ok = all(class_proto_ok.values())

        conforms_all = (
            is_nt
            and live_composite_ok
            and all(proto_results.values())
            and not missing
        )
        return ProtocolComplianceReport(
            strategy_type=spec.strategy_type,
            class_name=cls.__name__,
            strategy_version=ver_str or spec.strategy_version,
            is_nautilus_strategy=is_nt,
            conforms_all=conforms_all,
            protocols=proto_results,
            missing_members=tuple(dict.fromkeys(missing)),
            shadow_conforms_all=shadow_conforms_all,
        )

    def validate_all_protocols(self) -> dict[str, ProtocolComplianceReport]:
        """Audit every registered strategy in order against ``PolyStrategyProtocol``."""
        return {
            strategy_type: self.validate_protocols(strategy_type)
            for strategy_type in self._specs
        }

    def create_strategy(
        self,
        config: BuyOnlyMMConfig,
        *,
        mode: Literal["live", "paper"] = "live",
        strategy_type: str | None = None,
        use_binance_feed: bool | None = None,
        **kwargs: Any,
    ) -> Strategy:
        """Instantiate the registered NautilusTrader strategy for live or shadow paper mode.

        Parameters
        ----------
        config : BuyOnlyMMConfig
            NautilusTrader strategy configuration.
        mode : {"live", "paper"}, default "live"
            ``"live"`` returns the concrete :class:`BasePolymarketStrategy` subclass;
            ``"paper"`` returns an isolated :class:`ShadowPaperBuyOnlyMMStrategy`
            composed with the registered strategy class.
        strategy_type : str | None, optional
            Explicit registry key override (useful for custom 3rd-party strategies
            whose key is outside the built-in ``StrategyParams.strategy_type`` literal).
            Defaults to ``config.params.strategy_type``.
        use_binance_feed : bool | None, optional
            Explicit Binance feed toggle override. Defaults to the spec's
            ``requires_binance_feed`` policy.
        """
        resolved_type = (strategy_type or config.params.strategy_type).strip()
        spec = self.get(resolved_type)

        if mode == "paper":
            return build_shadow_strategy(
                resolved_type,
                config,
                registry=self,
                use_binance_feed=use_binance_feed,
                **kwargs,
            )

        if mode != "live":
            msg = f"Unsupported strategy mode {mode!r}; expected 'live' or 'paper'"
            raise ValueError(msg)

        effective_use_binance: bool | None = use_binance_feed
        if not spec.requires_binance_feed and effective_use_binance is None:
            effective_use_binance = False

        return spec.strategy_cls(
            config,
            use_binance_feed=effective_use_binance,
            **kwargs,
        )

    def build_importable_config(
        self,
        params: StrategyParams,
        *,
        strategy_id: str | None = None,
        strategy_type: str | None = None,
        spot_instrument_id: str | InstrumentId | None = None,
        **extra: Any,
    ) -> ImportableStrategyConfig:
        """Build a native NautilusTrader 2.0 ``ImportableStrategyConfig``.

        Suitable for declarative ``BacktestNode`` / ``LiveNode`` configuration.
        """
        resolved_type = (strategy_type or params.strategy_type).strip()
        spec = self.get(resolved_type)

        clean_symbol = params.symbol.strip().upper().removesuffix("USDT")
        resolved_spot = (
            str(spot_instrument_id)
            if spot_instrument_id is not None
            else f"{clean_symbol}USDT.BINANCE"
        )
        type_slug = resolved_type.upper().replace("_", "-")
        resolved_sid = (
            strategy_id.strip()
            if strategy_id is not None and strategy_id.strip()
            else f"POLY-{type_slug}-{clean_symbol}{params.interval_mins}M"
        )

        config_payload: dict[str, Any] = {
            "strategy_id": resolved_sid,
            "spot_instrument_id": resolved_spot,
            "params": params.model_dump(mode="json"),
            "strategy_label": params.strategy_label or spec.default_label,
        }
        for key, value in extra.items():
            config_payload[key] = _json_safe_config_value(value)

        return ImportableStrategyConfig(
            strategy_path=spec.strategy_path,
            config_path=spec.config_path,
            config=config_payload,
        )


_DEFAULT_REGISTRY: StrategyRegistry | None = None


def _populate_builtin_strategies(registry: StrategyRegistry) -> StrategyRegistry:
    from poly_mm.strategies.almach_btc5m.strategy import AlmachBtc5mStrategy
    from poly_mm.strategies.apex_alpha.strategy import ApexAlphaStrategy
    from poly_mm.strategies.convex_reversal.ask495 import ConvexAsk495Strategy
    from poly_mm.strategies.convex_reversal.strategy import ConvexReversalStrategy
    from poly_mm.strategies.favorite_mm.strategy import FavoriteMMStrategy
    from poly_mm.strategies.har_mr_1h.strategy import HarMr1hStrategy
    from poly_mm.strategies.mtf_sniper.strategy import MtfSniperStrategy
    from poly_mm.strategies.multi_horizon_15m.strategy import MultiHorizon15mStrategy
    from poly_mm.strategies.preopen_mr_5m.strategy import PreOpenMr5mStrategy
    from poly_mm.strategies.pure_poly.strategy import PurePolyStrategy
    from poly_mm.strategies.regime_mm.strategy import RegimeAdaptiveMMStrategy
    from poly_mm.strategies.regime_mm_v2.strategy import RegimeAdaptiveMMV2Strategy
    from poly_mm.strategies.twap_endgame.strategy import TwapEndgameStrategy

    builtins: tuple[tuple[type[BasePolymarketStrategy], str], ...] = (
        (
            FavoriteMMStrategy,
            "Buy-only favorite-side market maker with Binance spot fair-value & Cancel-on-Move.",
        ),
        (
            PurePolyStrategy,
            "100% Polymarket-native orderbook strategy with zero external Binance feed.",
        ),
        (
            MtfSniperStrategy,
            "Multi-timeframe trend & settlement-countdown directional sniper.",
        ),
        (
            HarMr1hStrategy,
            "1-hour HAR realized-volatility + pre-open mean-reversion taker strategy.",
        ),
        (
            PreOpenMr5mStrategy,
            "5-minute pre-open (-65s to -5s) mean-reversion taker strategy.",
        ),
        (
            TwapEndgameStrategy,
            "Final-60s TWAP variance-collapse endgame harvester (no mid-window anchor fallback).",
        ),
        (
            AlmachBtc5mStrategy,
            "Optimized Almach dual-mode BTC 5m buy-only maker (Mode A endgame + Mode B Pair-Arb).",
        ),
        (
            ConvexReversalStrategy,
            "Strictly causal impulse-confirmed underdog convex reversal taker (0.18-0.45).",
        ),
        (ConvexAsk495Strategy, "BTC 15m impulse-confirmed reversal with a 0.495 trigger ask cap."),
        (
            RegimeAdaptiveMMStrategy,
            "Causal 3-state regime-adaptive fair-value & pre-open 60s TWAP engine.",
        ),
        (
            ApexAlphaStrategy,
            "Multi-sleeve calibrated-Kelly hold-to-settlement flagship strategy (RV60+DVOL t12).",
        ),
        (
            RegimeAdaptiveMMV2Strategy,
            "Causal 3-state regime-adaptive fair-value & pre-open 60s TWAP v2 engine.",
        ),
        (
            MultiHorizon15mStrategy,
            "Multi-horizon BTC 15m Student-t(12) + directional tilt hold-to-settlement taker.",
        ),
    )
    for cls, desc in builtins:
        registry.register(cls, description=desc)
    return registry


def default_registry() -> StrategyRegistry:
    """Return the singleton :class:`StrategyRegistry` pre-populated with the built-in strategies."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = _populate_builtin_strategies(StrategyRegistry())
    return _DEFAULT_REGISTRY


@overload
def register_strategy[StrategyClsT: type[BasePolymarketStrategy]](
    cls: StrategyClsT,
    *,
    registry: StrategyRegistry | None = None,
    strategy_type: str | None = None,
    default_label: str | None = None,
    requires_binance_feed: bool | None = None,
    config_cls: type[StrategyConfig] = BuyOnlyMMConfig,
    description: str = "",
    strategy_version: str | None = None,
    overwrite: bool = False,
) -> StrategyClsT: ...


@overload
def register_strategy[StrategyClsT: type[BasePolymarketStrategy]](
    cls: None = None,
    *,
    registry: StrategyRegistry | None = None,
    strategy_type: str | None = None,
    default_label: str | None = None,
    requires_binance_feed: bool | None = None,
    config_cls: type[StrategyConfig] = BuyOnlyMMConfig,
    description: str = "",
    strategy_version: str | None = None,
    overwrite: bool = False,
) -> Callable[[StrategyClsT], StrategyClsT]: ...


def register_strategy[StrategyClsT: type[BasePolymarketStrategy]](
    cls: StrategyClsT | None = None,
    *,
    registry: StrategyRegistry | None = None,
    strategy_type: str | None = None,
    default_label: str | None = None,
    requires_binance_feed: bool | None = None,
    config_cls: type[StrategyConfig] = BuyOnlyMMConfig,
    description: str = "",
    strategy_version: str | None = None,
    overwrite: bool = False,
) -> StrategyClsT | Callable[[StrategyClsT], StrategyClsT]:
    """Class decorator registering a :class:`BasePolymarketStrategy` subclass."""
    target_registry = registry if registry is not None else default_registry()

    def _decorator(strategy_cls: StrategyClsT) -> StrategyClsT:
        target_registry.register(
            strategy_cls,
            strategy_type=strategy_type,
            default_label=default_label,
            requires_binance_feed=requires_binance_feed,
            config_cls=config_cls,
            description=description,
            strategy_version=strategy_version,
            overwrite=overwrite,
        )
        return strategy_cls

    if cls is not None:
        return _decorator(cls)
    return _decorator


__all__ = [
    "ProtocolComplianceReport",
    "StrategyRegistry",
    "StrategySpec",
    "default_registry",
    "register_strategy",
]
