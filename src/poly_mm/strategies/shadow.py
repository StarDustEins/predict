"""Generic in-process Shadow Paper wrapper for any registered Polymarket strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.strategies.base import BasePolymarketStrategy

if TYPE_CHECKING:
    from poly_mm.strategies.registry import StrategyRegistry

_SHADOW_CLASS_CACHE: dict[
    type[BasePolymarketStrategy], type[ShadowPaperBuyOnlyMMStrategy]
] = {}


def make_shadow_strategy_class(
    strategy_cls: type[BasePolymarketStrategy],
) -> type[ShadowPaperBuyOnlyMMStrategy]:
    """Build (and cache) a Shadow Paper subclass composed with ``strategy_cls``.

    MRO is ``(Shadow<Strategy>, ShadowPaperBuyOnlyMMStrategy, <Strategy>,
    BasePolymarketStrategy, BuyOnlyFavoriteMMStrategy, Strategy, object)``,
    guaranteeing:
    - Hard live-order / live-wallet / real-time-TG isolation from
      :class:`ShadowPaperBuyOnlyMMStrategy`.
    - Exact per-strategy state-machine creation and class metadata from
      ``strategy_cls._build_window_state_machine``.
    """
    if not isinstance(strategy_cls, type) or not issubclass(
        strategy_cls, BasePolymarketStrategy
    ):
        msg = (
            "strategy_cls must be a BasePolymarketStrategy subclass, "
            f"got {strategy_cls!r}"
        )
        raise TypeError(msg)

    cached = _SHADOW_CLASS_CACHE.get(strategy_cls)
    if cached is not None:
        return cached

    shadow_name = f"Shadow{strategy_cls.__name__}"

    def _describe(self: Any) -> dict[str, Any]:
        meta = BasePolymarketStrategy.describe(self)
        meta["is_shadow_paper"] = True
        meta["base_class_name"] = strategy_cls.__name__
        return meta

    shadow_cls: type[ShadowPaperBuyOnlyMMStrategy] = type(
        shadow_name,
        (ShadowPaperBuyOnlyMMStrategy, strategy_cls),
        {
            "__module__": __name__,
            "__doc__": (
                f"In-process Shadow Paper wrapper for {strategy_cls.__name__} "
                "(zero live order submission)."
            ),
            "describe": _describe,
        },
    )
    _SHADOW_CLASS_CACHE[strategy_cls] = shadow_cls
    return shadow_cls


def build_shadow_strategy(
    strategy_type: str,
    config: BuyOnlyMMConfig,
    *,
    registry: StrategyRegistry | None = None,
    use_binance_feed: bool | None = None,
    **shadow_kwargs: Any,
) -> ShadowPaperBuyOnlyMMStrategy:
    """Instantiate an isolated Shadow Paper strategy for any registered ``strategy_type``.

    Works for all built-in strategies and any custom strategy registered via
    :func:`~poly_mm.strategies.registry.register_strategy` or
    :meth:`~poly_mm.strategies.registry.StrategyRegistry.register`.
    """
    if registry is None:
        from poly_mm.strategies.registry import default_registry

        registry = default_registry()

    spec = registry.get(strategy_type)
    shadow_cls = make_shadow_strategy_class(spec.strategy_cls)

    if use_binance_feed is None:
        cfg_use_binance = getattr(config, "use_binance_feed", None)
        if not spec.requires_binance_feed:
            effective_use_binance = False
        elif cfg_use_binance is not None:
            effective_use_binance = bool(cfg_use_binance) and (
                config.spot_instrument_id is not None
            )
        else:
            effective_use_binance = config.spot_instrument_id is not None
    else:
        effective_use_binance = bool(use_binance_feed) and (
            config.spot_instrument_id is not None
        )

    return shadow_cls(
        config,
        use_binance_feed=effective_use_binance,
        **shadow_kwargs,
    )


__all__ = [
    "build_shadow_strategy",
    "make_shadow_strategy_class",
]
