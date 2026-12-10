"""Central registry and NautilusTrader ImportableStrategyConfig builder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, overload

from nautilus_trader.model import InstrumentId, StrategyId
from nautilus_trader.trading import ImportableStrategyConfig, Strategy, StrategyConfig
from pydantic import BaseModel

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.strategies.base import BasePolymarketStrategy
from poly_mm.strategies.shadow import build_shadow_strategy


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

    @property
    def strategy_path(self) -> str:
        """NautilusTrader ``module:ClassName`` path for ``strategy_cls``."""
        return _qualified_import_path(self.strategy_cls)

    @property
    def config_path(self) -> str:
        """NautilusTrader ``module:ClassName`` path for ``config_cls``."""
        return _qualified_import_path(self.config_cls)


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
            spec = StrategySpec(
                strategy_type=resolved_type,
                strategy_cls=spec_or_cls,
                default_label=resolved_label,
                requires_binance_feed=resolved_binance,
                config_cls=config_cls,
                description=resolved_desc,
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
    from poly_mm.strategies.favorite_mm.strategy import FavoriteMMStrategy
    from poly_mm.strategies.har_mr_1h.strategy import HarMr1hStrategy
    from poly_mm.strategies.mtf_sniper.strategy import MtfSniperStrategy
    from poly_mm.strategies.preopen_mr_5m.strategy import PreOpenMr5mStrategy
    from poly_mm.strategies.pure_poly.strategy import PurePolyStrategy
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
    )
    for cls, desc in builtins:
        registry.register(cls, description=desc)
    return registry


def default_registry() -> StrategyRegistry:
    """Return the singleton :class:`StrategyRegistry` pre-populated with all 6 built-ins."""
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
            overwrite=overwrite,
        )
        return strategy_cls

    if cls is not None:
        return _decorator(cls)
    return _decorator


__all__ = [
    "StrategyRegistry",
    "StrategySpec",
    "default_registry",
    "register_strategy",
]
