"""策略自动加载。

    from predict.strategies import get_strategy
    strategy = get_strategy("v2-martingale")

把 :class:`~predict.strategies.base.Strategy` 子类放到
``strategies/<目录>/`` 并在该目录的 ``__init__.py`` 导出，即会被发现。
"""

from __future__ import annotations

import importlib
import pkgutil

from .base import (
    Context,
    Side,
    Signal,
    Strategy,
    StrategyInput,
    StrategyOutput,
    fair_up_prob,
    norm_cdf,
    remaining_sigma,
    validate_signal,
)
from .decision import TrendDecision, trend_to_signal


def _load_registry() -> dict[str, type[Strategy]]:
    """扫描本包下每个子模块，收集 name 不为 base 的策略类。"""
    found: dict[str, type[Strategy]] = {}
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_") or info.name == "base":
            continue
        modules = [importlib.import_module(f"{__name__}.{info.name}")]
        try:
            modules.append(importlib.import_module(f"{__name__}.{info.name}.strategy"))
        except ModuleNotFoundError:
            pass
        for module in modules:
            for obj in vars(module).values():
                if not isinstance(obj, type) or not issubclass(obj, Strategy) or obj is Strategy:
                    continue
                if obj.name == "base":
                    continue
                previous = found.get(obj.name)
                if previous is not None and previous is not obj:
                    raise RuntimeError(
                        f"策略名 {obj.name!r} 冲突: {previous.__name__} 与 {obj.__name__}"
                    )
                found[obj.name] = obj
    return dict(sorted(found.items()))


REGISTRY: dict[str, type[Strategy]] = _load_registry()


def get_strategy(name: str, **params: object) -> Strategy:
    """按名称实例化策略。名称未知时列出已加载的版本。"""
    try:
        cls = REGISTRY[name]
    except KeyError:
        available = ", ".join(REGISTRY) or "(无)"
        raise ValueError(f"未知策略 {name!r}，已加载: {available}") from None
    return cls(**params)


def available_strategies() -> list[str]:
    return list(REGISTRY)


__all__ = [
    "Context",
    "REGISTRY",
    "Side",
    "Signal",
    "Strategy",
    "StrategyInput",
    "StrategyOutput",
    "TrendDecision",
    "available_strategies",
    "fair_up_prob",
    "get_strategy",
    "norm_cdf",
    "remaining_sigma",
    "trend_to_signal",
    "validate_signal",
]
