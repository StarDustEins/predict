"""NautilusTrader 2.0 LiveNode builder, credentials loader, and readiness diagnostics.

Strictly targets the verified ``nautilus_trader==2.0.0rc10`` API surface on Python 3.15:
- ``LiveNode.builder(...)`` (replaces 1.x ``TradingNode``)
- ``PolymarketDataClientConfig`` with ``PolymarketUpDownEventSlugConfig``
- ``PolymarketExecutionClientConfig`` with ``heartbeat_enabled=True``
- Optional ``BinanceDataClientConfig`` (disabled by default for 100% Polymarket-native runs)
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from nautilus_trader.adapters.binance import (
    BINANCE,
    BinanceDataClientConfig,
    BinanceDataClientFactory,
    BinanceEnvironment,
    BinanceInstrumentProviderConfig,
    BinanceProductType,
    BinanceSpotMarketDataMode,
)
from nautilus_trader.adapters.polymarket import (
    POLYMARKET,
    POLYMARKET_VENUE,
    PolymarketDataClientConfig,
    PolymarketDataClientFactory,
    PolymarketExecutionClientConfig,
    PolymarketExecutionClientFactory,
    PolymarketInstrumentProviderConfig,
    PolymarketSignatureType,
    PolymarketUpDownEventSlugConfig,
)
from nautilus_trader.adapters.sandbox import (
    SandboxExecutionClientConfig,
    SandboxExecutionClientFactory,
)
from nautilus_trader.common import CacheConfig, Environment, LoggerConfig, LogLevel
from nautilus_trader.execution import ProbabilityPriceFeeModel, StaticLatencyModel
from nautilus_trader.live import LiveExecutionEngineConfig, LiveNode
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    CurrencyType,
    Money,
    OmsType,
    TraderId,
)

OPTIMAL_DEPLOY_REGIONS: frozenset[str] = frozenset({"eu-west-1", "eu-west-2"})
REGION_LATENCY_HINT = (
    "Deploy in AWS eu-west-1 (Dublin) for < 5ms RTT to Polymarket's eu-west-2 "
    "(London) matching engine (eu-west-2 London itself may be geoblocked for some flows)."
)

_SIGNATURE_TYPE_ALIASES: dict[str, PolymarketSignatureType] = {
    "0": PolymarketSignatureType.Eoa,
    "eoa": PolymarketSignatureType.Eoa,
    "1": PolymarketSignatureType.PolyProxy,
    "proxy": PolymarketSignatureType.PolyProxy,
    "polyproxy": PolymarketSignatureType.PolyProxy,
    "poly_proxy": PolymarketSignatureType.PolyProxy,
    "2": PolymarketSignatureType.PolyGnosisSafe,
    "safe": PolymarketSignatureType.PolyGnosisSafe,
    "gnosis": PolymarketSignatureType.PolyGnosisSafe,
    "gnosis_safe": PolymarketSignatureType.PolyGnosisSafe,
    "polygnosissafe": PolymarketSignatureType.PolyGnosisSafe,
    "poly_gnosis_safe": PolymarketSignatureType.PolyGnosisSafe,
    "3": PolymarketSignatureType.Poly1271,
    "1271": PolymarketSignatureType.Poly1271,
    "poly1271": PolymarketSignatureType.Poly1271,
    "poly_1271": PolymarketSignatureType.Poly1271,
}


def _clean_env(env: Mapping[str, str], key: str) -> str | None:
    value = env.get(key)
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def parse_signature_type(value: str | PolymarketSignatureType | None) -> PolymarketSignatureType:
    """Parse ``POLYMARKET_SIGNATURE_TYPE`` into a ``PolymarketSignatureType`` enum."""
    if isinstance(value, PolymarketSignatureType):
        return value
    if value is None or not str(value).strip():
        return PolymarketSignatureType.Eoa
    normalized = str(value).strip().lower().replace("-", "_")
    parsed = _SIGNATURE_TYPE_ALIASES.get(normalized)
    if parsed is None:
        valid = sorted({"eoa", "poly_proxy", "poly_gnosis_safe", "poly1271"})
        raise ValueError(
            f"Unsupported POLYMARKET_SIGNATURE_TYPE={value!r}; expected one of {valid}"
        )
    return parsed


@dataclass(frozen=True)
class LiveCredentials:
    """Environment-backed credentials and runtime settings for live Polymarket trading."""

    private_key: str | None = None
    api_key: str | None = None
    api_secret: str | None = None
    passphrase: str | None = None
    funder: str | None = None
    signature_type: PolymarketSignatureType = PolymarketSignatureType.Eoa
    relayer_api_key: str | None = None
    relayer_api_key_address: str | None = None
    binance_proxy_url: str | None = None
    polymarket_proxy_url: str | None = None
    trader_id: str = "POLY-MM-001"
    deploy_region: str | None = None

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_env_file: bool = True,
        env_file: str | Path | None = None,
    ) -> LiveCredentials:
        """Load credentials from ``.env`` and environment variables.

        When ``env`` is explicitly supplied, reads exclusively from ``env`` without
        mutating ``os.environ`` (useful for deterministic unit tests).
        """
        if env is None:
            if load_env_file:
                load_dotenv(dotenv_path=env_file, override=False)
            source: Mapping[str, str] = os.environ
        else:
            source = env

        funder = _clean_env(source, "POLYMARKET_FUNDER") or _clean_env(
            source, "POLYMARKET_DEPOSIT_WALLET"
        )
        sig_type = parse_signature_type(_clean_env(source, "POLYMARKET_SIGNATURE_TYPE"))
        trader_id = _clean_env(source, "POLYMARKET_TRADER_ID") or "POLY-MM-001"

        shared_proxy = _clean_env(source, "HTTPS_PROXY") or _clean_env(source, "https_proxy")
        return cls(
            private_key=_clean_env(source, "POLYMARKET_PRIVATE_KEY"),
            api_key=_clean_env(source, "POLYMARKET_API_KEY"),
            api_secret=_clean_env(source, "POLYMARKET_API_SECRET"),
            passphrase=_clean_env(source, "POLYMARKET_PASSPHRASE"),
            funder=funder,
            signature_type=sig_type,
            relayer_api_key=_clean_env(source, "POLYMARKET_RELAYER_API_KEY"),
            relayer_api_key_address=_clean_env(source, "POLYMARKET_RELAYER_API_KEY_ADDRESS"),
            binance_proxy_url=_clean_env(source, "BINANCE_PROXY_URL") or shared_proxy,
            polymarket_proxy_url=_clean_env(source, "POLYMARKET_PROXY_URL") or shared_proxy,
            trader_id=trader_id,
            deploy_region=_clean_env(source, "DEPLOY_REGION"),
        )

    def missing_live_fields(self) -> list[str]:
        """Return names of required environment variables missing for live CLOB trading."""
        missing: list[str] = []
        if not self.private_key:
            missing.append("POLYMARKET_PRIVATE_KEY")
        if not self.api_key:
            missing.append("POLYMARKET_API_KEY")
        if not self.api_secret:
            missing.append("POLYMARKET_API_SECRET")
        if not self.passphrase:
            missing.append("POLYMARKET_PASSPHRASE")
        if self.signature_type != PolymarketSignatureType.Eoa and not self.funder:
            missing.append("POLYMARKET_FUNDER")
        return missing

    def has_relayer_credentials(self) -> bool:
        """Return ``True`` when gasless Relayer API key credentials are configured."""
        return bool(self.relayer_api_key and self.relayer_api_key_address)


POLYMARKET_UPDOWN_SERIES_IDS: dict[tuple[str, int], int] = {
    ("btc", 5): 10684,
    ("btc", 15): 10192,
    ("btc", 60): 10114,
    ("btc", 240): 10331,
    ("btc", 1440): 41,
    ("eth", 5): 10683,
    ("eth", 15): 10191,
    ("sol", 5): 10686,
    ("sol", 15): 10423,
}


def build_polymarket_instrument_config(
    *,
    asset: str = "btc",
    interval_mins: int = 5,
    periods: int = 3,
    start_offset_periods: int = 0,
) -> PolymarketInstrumentProviderConfig:
    """Build rolling Polymarket Up/Down instrument provider config."""
    slug_cfg = PolymarketUpDownEventSlugConfig(
        assets=[asset.strip().lower()],
        interval_mins=interval_mins,
        periods=periods,
        start_offset_periods=start_offset_periods,
    )
    return PolymarketInstrumentProviderConfig(event_slug_builder=slug_cfg)


def build_polymarket_multi_interval_instrument_config(
    symbol_intervals: Sequence[tuple[str, int]],
    *,
    periods: int = 3,
    start_offset_periods: int = 0,
) -> PolymarketInstrumentProviderConfig:
    """Build Polymarket instrument config supporting one or multiple Up/Down intervals.

    Single-interval runs preserve the deterministic ``PolymarketUpDownEventSlugConfig``
    builder; multi-interval runs use Gamma ``series_ids`` so one ``LiveNode`` can host
    independent strategies (e.g. BTC 5m + 15m + 1h) cleanly under one CLOB session.
    """
    unique_pairs: list[tuple[str, int]] = []
    for sym, iv in symbol_intervals:
        key = (sym.strip().lower().removesuffix("usdt"), int(iv))
        if key not in unique_pairs:
            unique_pairs.append(key)
    if not unique_pairs:
        msg = "symbol_intervals must contain at least one (symbol, interval_mins) pair"
        raise ValueError(msg)
    # ET-aligned 4h (240m) and 1d (1440m) markets MUST load via Gamma series_ids, not UTC slugs
    if any(iv >= 240 for _, iv in unique_pairs) and all(
        key in POLYMARKET_UPDOWN_SERIES_IDS for key in unique_pairs
    ):
        series_ids_long: list[int] = []
        for key in unique_pairs:
            sid = POLYMARKET_UPDOWN_SERIES_IDS[key]
            if sid not in series_ids_long:
                series_ids_long.append(sid)
        return PolymarketInstrumentProviderConfig(
            series_ids=series_ids_long,
            use_gamma_markets=True,
        )
    if len(unique_pairs) == 1:
        asset, iv = unique_pairs[0]
        return build_polymarket_instrument_config(
            asset=asset,
            interval_mins=iv,
            periods=periods,
            start_offset_periods=start_offset_periods,
        )
    distinct_intervals = {iv for _, iv in unique_pairs}
    if len(distinct_intervals) == 1:
        shared_iv = next(iter(distinct_intervals))
        slug_cfg = PolymarketUpDownEventSlugConfig(
            assets=[asset for asset, _ in unique_pairs],
            interval_mins=shared_iv,
            periods=periods,
            start_offset_periods=start_offset_periods,
        )
        return PolymarketInstrumentProviderConfig(event_slug_builder=slug_cfg)
    series_ids: list[int] = []
    for key in unique_pairs:
        sid = POLYMARKET_UPDOWN_SERIES_IDS.get(key)
        if sid is None:
            msg = (
                f"No verified Polymarket Gamma series_id registered for {key!r}; "
                f"supported multi-interval targets: {sorted(POLYMARKET_UPDOWN_SERIES_IDS)}"
            )
            raise ValueError(msg)
        if sid not in series_ids:
            series_ids.append(sid)
    return PolymarketInstrumentProviderConfig(
        series_ids=series_ids,
        use_gamma_markets=True,
    )


def build_polymarket_data_config(
    *,
    asset: str = "btc",
    interval_mins: int = 5,
    periods: int = 3,
    credentials: LiveCredentials | None = None,
    instrument_config: PolymarketInstrumentProviderConfig | None = None,
    http_timeout_secs: int = 10,
) -> PolymarketDataClientConfig:
    """Build NautilusTrader 2.0 ``PolymarketDataClientConfig`` for rolling markets."""
    inst_cfg = instrument_config or build_polymarket_instrument_config(
        asset=asset,
        interval_mins=interval_mins,
        periods=periods,
    )
    refresh_mins = max(2, min(interval_mins, 15))
    return PolymarketDataClientConfig(
        instrument_config=inst_cfg,
        http_timeout_secs=http_timeout_secs,
        update_instruments_interval_mins=refresh_mins,
        subscribe_new_markets=False,
        auto_load_missing_instruments=False,
        drop_quotes_missing_side=True,
        book_stale_check_interval_secs=5,
        resolve_poll_enabled=True,
        proxy_url=credentials.polymarket_proxy_url if credentials else None,
        api_key=credentials.api_key if credentials else None,
        api_secret=credentials.api_secret if credentials else None,
        passphrase=credentials.passphrase if credentials else None,
    )


def build_polymarket_exec_config(
    *,
    credentials: LiveCredentials,
    instrument_config: PolymarketInstrumentProviderConfig,
    heartbeat_enabled: bool = True,
    max_retries: int = 3,
    http_timeout_secs: int = 10,
    retry_delay_initial_ms: int = 150,
    retry_delay_max_ms: int = 1000,
    account_id: str | None = None,
) -> PolymarketExecutionClientConfig:
    """Build NautilusTrader 2.0 ``PolymarketExecutionClientConfig``.

    Enables CLOB heartbeat by default so resting Maker orders cancel automatically
    if the strategy disconnects unexpectedly, and tightens HTTP timeout & retry
    backoff (``150ms -> 1000ms`` vs Nautilus default ``1000ms -> 10000ms``) to
    eliminate 1–3s retry stalls on transient CLOB/Cloudflare errors.
    """
    return PolymarketExecutionClientConfig(
        account_id=account_id,
        private_key=credentials.private_key,
        api_key=credentials.api_key,
        api_secret=credentials.api_secret,
        passphrase=credentials.passphrase,
        funder=credentials.funder,
        signature_type=credentials.signature_type,
        http_timeout_secs=http_timeout_secs,
        max_retries=max_retries,
        retry_delay_initial_ms=retry_delay_initial_ms,
        retry_delay_max_ms=retry_delay_max_ms,
        heartbeat_enabled=heartbeat_enabled,
        proxy_url=credentials.polymarket_proxy_url,
        instrument_config=instrument_config,
    )


def build_live_exec_engine_config(
    *,
    reconciliation: bool = True,
    inflight_check_interval_ms: int = 500,
    inflight_check_threshold_ms: int = 1500,
    inflight_check_retries: int = 5,
) -> LiveExecutionEngineConfig:
    """Build low-latency ``LiveExecutionEngineConfig`` for faster stuck-order recovery.

    Tightens in-flight checks from Nautilus defaults (``2000ms`` interval /
    ``5000ms`` threshold) to ``500ms`` / ``1500ms`` so dropped user-WS acks or
    cancels reconcile 3–4x faster without adding steady-state REST load.
    """
    return LiveExecutionEngineConfig(
        reconciliation=reconciliation,
        inflight_check_interval_ms=inflight_check_interval_ms,
        inflight_check_threshold_ms=inflight_check_threshold_ms,
        inflight_check_retries=inflight_check_retries,
    )


def _format_binance_spot_id(symbol: str) -> str:
    clean_symbol = symbol.strip().upper()
    if clean_symbol.endswith("USDT"):
        return f"{clean_symbol}.BINANCE"
    return f"{clean_symbol}USDT.BINANCE"


def build_binance_data_config(
    *,
    symbol: str = "BTC",
    extra_symbols: Sequence[str] = (),
    credentials: LiveCredentials | None = None,
) -> BinanceDataClientConfig:
    """Build public unauthenticated Binance Spot ``BinanceDataClientConfig``.

    Explicitly sets ``spot_market_data_mode=BinanceSpotMarketDataMode.Json`` so
    public Spot ``bookTicker`` feeds work without Ed25519 API keys.
    """
    load_ids: list[str] = []
    for sym in (symbol, *extra_symbols):
        if sym and sym.strip():
            inst_id = _format_binance_spot_id(sym)
            if inst_id not in load_ids:
                load_ids.append(inst_id)

    return BinanceDataClientConfig(
        product_type=BinanceProductType.SPOT,
        environment=BinanceEnvironment.LIVE,
        spot_market_data_mode=BinanceSpotMarketDataMode.Json,
        instrument_provider=BinanceInstrumentProviderConfig(
            load_all=False,
            load_ids=load_ids,
        ),
        proxy_url=credentials.binance_proxy_url if credentials else None,
    )


def build_sandbox_exec_config(
    *,
    taker_fee_theta: float = 0.05,
    base_latency_ms: int = 120,
    cancel_latency_ms: int = 120,
    starting_balance: float = 1_000_000.0,
) -> SandboxExecutionClientConfig:
    """Build native NautilusTrader 2.0 ``SandboxExecutionClientConfig`` for Polymarket paper mode.

    Funds both ``pUSD`` (live Polymarket v2 BinaryOption quote currency) and ``USDC``
    (synthetic/fallback) with exact 2026 ``ProbabilityPriceFeeModel`` and
    ``StaticLatencyModel`` cancel/submission RTT simulation.
    """
    pusd = Currency("pUSD", 6, 0, "pUSD", CurrencyType.CRYPTO)
    usdc = Currency.from_str("USDC")
    return SandboxExecutionClientConfig(
        venue=POLYMARKET_VENUE,
        starting_balances=[
            Money(starting_balance, pusd),
            Money(starting_balance, usdc),
        ],
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        book_type=BookType.L1_MBP,
        fee_model=ProbabilityPriceFeeModel(Decimal("0"), Decimal(str(taker_fee_theta))),
        latency_model=StaticLatencyModel(
            base_latency_nanos=max(0, int(base_latency_ms)) * 1_000_000,
            cancel_latency_nanos=max(0, int(cancel_latency_ms)) * 1_000_000,
        ),
    )


def build_cache_config(
    *,
    data_capacity: int = 64,
    bar_capacity: int = 64,
) -> CacheConfig:
    """Build compact NautilusTrader 2.0 ``CacheConfig`` for bounded 24/7 memory."""
    return CacheConfig(
        data_capacity=data_capacity,
        bar_capacity=bar_capacity,
        save_market_data=False,
    )


def build_live_node(
    *,
    symbol: str = "BTC",
    extra_spot_symbols: Sequence[str] = (),
    interval_mins: int = 5,
    periods: int = 3,
    credentials: LiveCredentials | None = None,
    strategy: Any | None = None,
    strategies: Sequence[Any] | None = None,
    instrument_config: PolymarketInstrumentProviderConfig | None = None,
    node_name: str = "poly-mm",
    trader_id: str | None = None,
    reconciliation: bool = True,
    log_level: str = "INFO",
    bypass_logging: bool = False,
    include_exec_client: bool = True,
    include_binance_client: bool = False,
    cache_config: CacheConfig | None = None,
    exec_engine_config: LiveExecutionEngineConfig | None = None,
    environment: Environment | None = None,
    sandbox_exec_config: SandboxExecutionClientConfig | None = None,
) -> LiveNode:
    """Build a NautilusTrader 2.0 :class:`LiveNode` wired for Polymarket (zero-Binance default).

    By default (``include_binance_client=False``), only the Polymarket data and
    execution clients are registered — zero Binance WebSocket connections, zero
    spot instrument subscriptions, and zero Binance startup wait. Pass
    ``include_binance_client=True`` only for legacy Binance-coupled configs.

    When ``sandbox_exec_config`` is supplied, wires NautilusTrader's native
    ``SandboxExecutionClient`` via ``add_simulated_exec_client`` under
    ``Environment.SANDBOX`` (for real-time paper trading against live market data).
    """
    creds = credentials or LiveCredentials.from_env()
    resolved_trader_id = trader_id or creds.trader_id or "POLY-MM-001"
    asset = symbol.strip().upper().removesuffix("USDT").lower()

    inst_cfg = instrument_config or build_polymarket_instrument_config(
        asset=asset,
        interval_mins=interval_mins,
        periods=periods,
    )
    poly_data_cfg = build_polymarket_data_config(
        asset=asset,
        interval_mins=interval_mins,
        periods=periods,
        credentials=creds,
        instrument_config=inst_cfg,
    )

    logger_cfg = LoggerConfig(
        stdout_level=LogLevel.from_str(log_level.upper()),
        bypass_logging=bypass_logging,
    )
    resolved_cache_cfg = cache_config or build_cache_config()
    resolved_exec_engine_cfg = exec_engine_config or build_live_exec_engine_config(
        reconciliation=reconciliation,
    )
    resolved_env = environment or (
        Environment.SANDBOX if sandbox_exec_config is not None else Environment.LIVE
    )

    builder = (
        LiveNode.builder(node_name, TraderId(resolved_trader_id), resolved_env)
        .with_logging(logger_cfg)
        .with_cache_config(resolved_cache_cfg)
        .with_exec_engine_config(resolved_exec_engine_cfg)
        .add_data_client(POLYMARKET, PolymarketDataClientFactory(), poly_data_cfg)
    )
    if include_binance_client:
        binance_data_cfg = build_binance_data_config(
            symbol=symbol,
            extra_symbols=extra_spot_symbols,
            credentials=creds,
        )
        builder = builder.add_data_client(
            BINANCE,
            BinanceDataClientFactory(),
            binance_data_cfg,
        )

    if sandbox_exec_config is not None:
        builder = builder.add_simulated_exec_client(
            POLYMARKET,
            SandboxExecutionClientFactory(),
            sandbox_exec_config,
        )
    elif include_exec_client:
        poly_exec_cfg = build_polymarket_exec_config(
            credentials=creds,
            instrument_config=inst_cfg,
            heartbeat_enabled=True,
            max_retries=3,
        )
        builder = builder.add_exec_client(
            POLYMARKET,
            PolymarketExecutionClientFactory(),
            poly_exec_cfg,
        )

    node = builder.build()
    all_strategies: list[Any] = []
    if strategy is not None:
        all_strategies.append(strategy)
    if strategies is not None:
        all_strategies.extend(strategies)
    for strat in all_strategies:
        node.add_strategy(strat)
    return node


def build_paper_node(
    *,
    symbol: str = "BTC",
    extra_spot_symbols: Sequence[str] = (),
    interval_mins: int = 5,
    periods: int = 6,
    credentials: LiveCredentials | None = None,
    strategy: Any | None = None,
    strategies: Sequence[Any] | None = None,
    instrument_config: PolymarketInstrumentProviderConfig | None = None,
    node_name: str = "poly-mm-paper",
    trader_id: str | None = None,
    log_level: str = "INFO",
    bypass_logging: bool = False,
    include_binance_client: bool = False,
    taker_fee_theta: float = 0.05,
    base_latency_ms: int = 120,
    cancel_latency_ms: int = 120,
    cache_config: CacheConfig | None = None,
    sandbox_exec_config: SandboxExecutionClientConfig | None = None,
) -> LiveNode:
    """Build a NautilusTrader 2.0 Sandbox paper ``LiveNode`` (zero-Binance default)."""
    resolved_sandbox_cfg = sandbox_exec_config or build_sandbox_exec_config(
        taker_fee_theta=taker_fee_theta,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
    )
    resolved_trader_id = (
        trader_id or f"POLY-PAPER-{symbol.strip().upper().removesuffix('USDT')}-{interval_mins}M"
    )
    return build_live_node(
        symbol=symbol,
        extra_spot_symbols=extra_spot_symbols,
        interval_mins=interval_mins,
        periods=periods,
        credentials=credentials,
        strategy=strategy,
        strategies=strategies,
        instrument_config=instrument_config,
        node_name=node_name,
        trader_id=resolved_trader_id,
        reconciliation=False,
        log_level=log_level,
        bypass_logging=bypass_logging,
        include_exec_client=False,
        include_binance_client=include_binance_client,
        cache_config=cache_config,
        environment=Environment.SANDBOX,
        sandbox_exec_config=resolved_sandbox_cfg,
    )


def check_live_readiness(
    *,
    credentials: LiveCredentials | None = None,
    symbol: str = "BTC",
    interval_mins: int = 5,
    periods: int = 3,
    include_binance_client: bool = False,
) -> dict[str, Any]:
    """Run non-destructive live-readiness diagnostics (for ``poly-mm doctor``)."""
    import nautilus_trader

    creds = credentials or LiveCredentials.from_env()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 15)

    nt_ver = str(getattr(nautilus_trader, "__version__", "unknown"))
    nt_ok = nt_ver.startswith("2.")

    try:
        import polymarket

        pm_client_ver = str(getattr(polymarket, "__version__", "installed"))
        pm_client_ok = True
    except Exception as exc:  # pragma: no cover - environment dependent
        pm_client_ver = f"unavailable: {exc}"
        pm_client_ok = False

    config_ok = True
    config_error: str | None = None
    try:
        asset = symbol.strip().upper().removesuffix("USDT").lower()
        inst_cfg = build_polymarket_instrument_config(
            asset=asset,
            interval_mins=interval_mins,
            periods=periods,
        )
        poly_data_cfg = build_polymarket_data_config(
            asset=asset,
            interval_mins=interval_mins,
            periods=periods,
            credentials=creds,
            instrument_config=inst_cfg,
        )
        poly_exec_cfg = build_polymarket_exec_config(
            credentials=creds,
            instrument_config=inst_cfg,
            heartbeat_enabled=True,
            max_retries=3,
        )
        if include_binance_client:
            binance_data_cfg = build_binance_data_config(symbol=symbol, credentials=creds)
            assert binance_data_cfg.spot_market_data_mode == BinanceSpotMarketDataMode.Json
        sandbox_cfg = build_sandbox_exec_config()
        assert poly_exec_cfg.heartbeat_enabled is True
        assert poly_data_cfg.subscribe_new_markets is False
        assert poly_data_cfg.auto_load_missing_instruments is False
        assert sandbox_cfg.venue == POLYMARKET_VENUE
    except Exception as exc:  # pragma: no cover - defensive guard
        config_ok = False
        config_error = str(exc)

    missing_env = creds.missing_live_fields()
    warnings: list[str] = []

    if not creds.has_relayer_credentials():
        warnings.append(
            "Gasless Relayer credentials (POLYMARKET_RELAYER_API_KEY / "
            "POLYMARKET_RELAYER_API_KEY_ADDRESS) are not set; batch merge/redeem "
            "will require dry-run or EOA gas."
        )

    region = (creds.deploy_region or "").strip().lower() or None
    region_optimal = region in OPTIMAL_DEPLOY_REGIONS
    if not region_optimal:
        warnings.append(
            f"DEPLOY_REGION={creds.deploy_region or 'unset'}. {REGION_LATENCY_HINT}"
        )

    checks = {
        "python": {"ok": py_ok, "version": py_ver, "required": ">=3.15"},
        "nautilus_trader": {"ok": nt_ok, "version": nt_ver, "required": "2.0.x"},
        "polymarket_client": {"ok": pm_client_ok, "version": pm_client_ver},
        "configs": {
            "ok": config_ok,
            "error": config_error,
            "heartbeat_enabled": True,
            "http_timeout_secs": 10,
            "retry_delay_initial_ms": 150,
            "retry_delay_max_ms": 1000,
            "binance_enabled": include_binance_client,
            "binance_spot_mode": "Json" if include_binance_client else "disabled",
            "symbol": symbol.upper(),
            "interval_mins": interval_mins,
        },
        "credentials": {
            "ok": len(missing_env) == 0,
            "missing": missing_env,
            "signature_type": str(creds.signature_type),
            "funder_set": bool(creds.funder),
            "relayer_configured": creds.has_relayer_credentials(),
            "trader_id": creds.trader_id,
        },
        "region": {
            "ok": region_optimal,
            "deploy_region": creds.deploy_region,
            "recommended": "eu-west-1",
            "hint": REGION_LATENCY_HINT,
        },
    }

    ready = py_ok and nt_ok and config_ok and len(missing_env) == 0
    return {
        "ready": ready,
        "checks": checks,
        "missing_env": missing_env,
        "warnings": warnings,
        "region_hint": REGION_LATENCY_HINT,
    }


__all__ = [
    "LiveCredentials",
    "OPTIMAL_DEPLOY_REGIONS",
    "REGION_LATENCY_HINT",
    "build_binance_data_config",
    "build_cache_config",
    "build_live_exec_engine_config",
    "build_live_node",
    "build_paper_node",
    "build_polymarket_data_config",
    "build_polymarket_exec_config",
    "build_polymarket_instrument_config",
    "build_sandbox_exec_config",
    "check_live_readiness",
    "parse_signature_type",
]
