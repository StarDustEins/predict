"""Extensible strategy registry for the unified PreOpen multi-strategy service."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SERVICE_LABEL = "com.elysioneins.preopen-live"
SERVICE_DATA_SUBPATH = "data/live"
SERVICE_LOG_REL = "logs/live.log"
SERVICE_VARIANT = "v8.0-PureFuture"
ALL_INPLAY_SYMBOLS: tuple[str, ...] = ("ETH", "BTC", "SOL", "XRP", "BNB", "HYPE", "DOGE")


@dataclass(frozen=True, slots=True)
class StrategyProfile:
    """Validated per-strategy preset, risk limits, and unified service metadata."""

    name: str
    symbol: str
    display_name: str
    launchd_label: str
    remote_data_subpath: str
    remote_log_rel: str
    fee_rate: float
    # Signal & execution window (aligned with T-5s~T-1.5s pre-open TWAP lock-in)
    min_ev: float
    min_ask: float
    max_ask: float
    max_spread: float
    tick_buffer: float
    max_vol_shock: float
    tilt_weight: float
    btc_opp_mult: float
    trigger_secs: float
    early_confirm_cutoff_secs: float
    min_secs_before_open: float
    scan_interval_secs: float
    confirm_scans: int
    instant_ev: float
    # Sizing & risk guardrails
    sizing_mode: str
    stake_usdc: float
    min_stake_mult: float
    max_stake_mult: float
    max_order_usdc: float
    max_equity_pct: float
    daily_loss_limit_usdc: float
    min_cash_reserve_usdc: float
    allow_contrarian: bool = False
    order_type: str = "FAK"
    strategy_id: str = ""
    kind: str = "preopen-alpha"
    interval_mins: int = 5
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.strategy_id:
            sid = f"{self.symbol.lower()}-{self.interval_mins}min"
            object.__setattr__(self, "strategy_id", sid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ETH_PROFILE = StrategyProfile(
    strategy_id="eth-5min",
    name="eth",
    symbol="ETH",
    display_name="eth-5min",
    launchd_label=SERVICE_LABEL,
    remote_data_subpath=SERVICE_DATA_SUBPATH,
    remote_log_rel=SERVICE_LOG_REL,
    fee_rate=0.01,
    min_ev=0.025,
    min_ask=0.35,
    max_ask=0.66,
    max_spread=0.05,
    tick_buffer=0.01,
    max_vol_shock=0.80,
    tilt_weight=1.0,  # Pure-future tilt (zero fake-prior leakage) applied cleanly at 1.0x
    btc_opp_mult=1.0,
    trigger_secs=6.0,
    early_confirm_cutoff_secs=4.0,
    min_secs_before_open=1.0,
    scan_interval_secs=1.0,
    confirm_scans=2,
    instant_ev=0.045,
    sizing_mode="fixed",
    stake_usdc=10.0,
    min_stake_mult=1.0,
    max_stake_mult=1.0,
    max_order_usdc=10.0,
    max_equity_pct=1.0,
    daily_loss_limit_usdc=20.0,
    min_cash_reserve_usdc=2.0,
    allow_contrarian=False,
    order_type="FAK",
    kind="preopen-alpha",
    interval_mins=5,
    enabled=True,
)

BTC_PROFILE = StrategyProfile(
    strategy_id="btc-5min",
    name="btc",
    symbol="BTC",
    display_name="btc-5min",
    launchd_label=SERVICE_LABEL,
    remote_data_subpath=SERVICE_DATA_SUBPATH,
    remote_log_rel=SERVICE_LOG_REL,
    fee_rate=0.05,
    min_ev=0.025,
    min_ask=0.35,
    max_ask=0.66,
    max_spread=0.05,
    tick_buffer=0.01,
    max_vol_shock=0.80,
    tilt_weight=1.0,  # Pure-future tilt (zero fake-prior leakage) applied cleanly at 1.0x
    btc_opp_mult=1.0,
    trigger_secs=6.0,
    early_confirm_cutoff_secs=4.0,
    min_secs_before_open=1.0,
    scan_interval_secs=1.0,
    confirm_scans=2,
    instant_ev=0.050,
    sizing_mode="fixed",
    stake_usdc=10.0,
    min_stake_mult=1.0,
    max_stake_mult=1.0,
    max_order_usdc=10.0,
    max_equity_pct=1.0,
    daily_loss_limit_usdc=20.0,
    min_cash_reserve_usdc=2.0,
    allow_contrarian=False,
    order_type="FAK",
    kind="preopen-alpha",
    interval_mins=5,
    enabled=True,
)

# Canonical strategy registry keyed by strategy_id (e.g. "eth-5min", "btc-5min").
# Add future strategies here to expose them uniformly across runner, CLI, deploy, and config.
STRATEGY_REGISTRY: dict[str, StrategyProfile] = {
    ETH_PROFILE.strategy_id: ETH_PROFILE,
    BTC_PROFILE.strategy_id: BTC_PROFILE,
}

# Short-name compatibility map ("eth", "btc")
STRATEGY_PROFILES: dict[str, StrategyProfile] = {
    profile.name: profile for profile in STRATEGY_REGISTRY.values()
}

_ALIASES: dict[str, StrategyProfile] = {}
for _prof in STRATEGY_REGISTRY.values():
    _ALIASES[_prof.strategy_id.lower()] = _prof
    _ALIASES[_prof.name.lower()] = _prof
    _ALIASES.setdefault(_prof.symbol.lower(), _prof)


def default_service_profiles() -> list[StrategyProfile]:
    """Return all enabled strategies registered for the unified service."""
    return [profile for profile in STRATEGY_REGISTRY.values() if profile.enabled]


def list_strategy_ids(*, include_disabled: bool = False) -> list[str]:
    """Return registered strategy IDs in registration order."""
    return [
        sid
        for sid, profile in STRATEGY_REGISTRY.items()
        if include_disabled or profile.enabled
    ]


def get_profile(name: str) -> StrategyProfile:
    """Resolve a strategy by ``strategy_id`` (``eth-5min``), short name (``eth``), or symbol."""
    key = name.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    opts = ", ".join(STRATEGY_REGISTRY)
    raise ValueError(f"未知策略配置 '{name}'，可选: {opts}")


def resolve_strategies(spec: str = "all") -> list[StrategyProfile]:
    """Resolve strategy selector (``all``/``default``/``live``, ID, short name, or CSV)."""
    key = spec.strip().lower()
    if key in ("all", "default", "live", "combined"):
        profiles = default_service_profiles()
        if not profiles:
            raise ValueError("未启用任何默认策略")
        return profiles
    if "," in key:
        seen: list[StrategyProfile] = []
        for part in key.split(","):
            part_s = part.strip()
            if not part_s:
                continue
            p = get_profile(part_s)
            if p not in seen:
                seen.append(p)
        if not seen:
            raise ValueError(f"未解析出有效策略: {spec!r}")
        return seen
    return [get_profile(key)]


def resolve_targets(target: str = "all") -> list[StrategyProfile]:
    """Resolve CLI target string (``eth-5min`` / ``eth`` / ``btc-5min`` / ``btc`` / ``all``)."""
    return resolve_strategies(target)


def profile_for_symbol(symbol: str) -> StrategyProfile | None:
    """Return the primary enabled profile matching ``symbol``, if registered."""
    sym_u = symbol.strip().upper()
    for profile in STRATEGY_REGISTRY.values():
        if profile.symbol.upper() == sym_u and profile.enabled:
            return profile
    for profile in STRATEGY_REGISTRY.values():
        if profile.symbol.upper() == sym_u:
            return profile
    return None


def apply_profile_overrides(
    profile: StrategyProfile,
    overrides: dict[str, Any],
) -> StrategyProfile:
    """Return a copy of ``profile`` with non-None CLI/runtime field overrides applied."""
    from dataclasses import replace

    updates = {k: v for k, v in overrides.items() if v is not None and hasattr(profile, k)}
    return replace(profile, **updates) if updates else profile

