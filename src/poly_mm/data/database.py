"""Native NautilusTrader 2.0 cache, database backend, and streaming configurations.

Wraps the exact ``nautilus_trader`` 2.0.0rc10 configuration types:
- ``nautilus_trader.config.CacheConfig``
- ``nautilus_trader.config.StreamingConfig``
- ``nautilus_trader.config.DataCatalogConfig``
- ``nautilus_trader.config.FileWriterConfig``
- ``nautilus_trader.infrastructure.PostgresCacheConfig``
- ``nautilus_trader.infrastructure.RedisCacheConfig``
- ``nautilus_trader.infrastructure.RedisMessageBusConfig``

In NautilusTrader 2.0.0rc10, ``CacheConfig`` holds cache behavior flags
(``save_market_data``, ``persist_account_events``, ``flush_on_start``, capacities)
and does not take a ``database=`` keyword argument. Database connection configs
(``PostgresCacheConfig`` / ``RedisCacheConfig``) are distinct infrastructure
objects carried alongside ``CacheConfig`` inside :class:`NautilusPersistenceBundle`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from nautilus_trader.config import (
    CacheConfig,
    DataCatalogConfig,
    FileWriterConfig,
    StreamingConfig,
)
from nautilus_trader.infrastructure import (
    PostgresCacheConfig,
    RedisCacheConfig,
    RedisMessageBusConfig,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

CacheBackendType = Literal["memory", "postgres", "redis"]

_DEFAULT_PORTS: dict[str, int] = {
    "postgres": 5432,
    "redis": 6379,
}

_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off", ""})


def _parse_env_bool(raw: str | None, *, default: bool, name: str) -> bool:
    """Parse an environment variable boolean with strict validation."""
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned in _TRUTHY_ENV_VALUES:
        return True
    if cleaned in _FALSY_ENV_VALUES:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_env_int(raw: str | None, *, default: int | None, name: str) -> int | None:
    """Parse an optional integer environment variable."""
    if raw is None:
        return default
    cleaned = raw.strip()
    if not cleaned:
        return default
    try:
        return int(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc


def _clean_optional_str(raw: str | None) -> str | None:
    """Return stripped non-empty string or None."""
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


class DatabaseBackendConfig(BaseModel):
    """Pydantic configuration for NautilusTrader 2.0 cache & database backends."""

    model_config = ConfigDict(extra="forbid")

    backend: CacheBackendType = "memory"
    host: str = "127.0.0.1"
    port: int | None = None
    username: str | None = None
    password: str | None = None
    database: str = "nautilus"
    ssl: bool = False
    save_market_data: bool = True
    persist_account_events: bool = True
    flush_on_start: bool = False
    data_capacity: int | None = Field(default=None, ge=1)
    bar_capacity: int | None = Field(default=None, ge=1)
    buffer_interval_ms: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_and_resolve_defaults(self) -> DatabaseBackendConfig:
        if self.port is None and self.backend in _DEFAULT_PORTS:
            self.port = _DEFAULT_PORTS[self.backend]
        if self.port is not None and not (1 <= self.port <= 65535):
            raise ValueError(f"port must be in 1..65535, got {self.port}")
        if not self.host.strip():
            raise ValueError("host must be non-empty")
        if not self.database.strip():
            raise ValueError("database must be non-empty")
        return self

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> DatabaseBackendConfig:
        """Build configuration from ``NAUTILUS_*`` environment variables."""
        source = os.environ if env is None else env
        backend_raw = source.get("NAUTILUS_CACHE_BACKEND", "memory").strip().lower() or "memory"
        host = source.get("NAUTILUS_DB_HOST", "127.0.0.1").strip() or "127.0.0.1"
        port = _parse_env_int(source.get("NAUTILUS_DB_PORT"), default=None, name="NAUTILUS_DB_PORT")
        username = _clean_optional_str(source.get("NAUTILUS_DB_USER"))
        raw_pw = source.get("NAUTILUS_DB_PASSWORD")
        password = raw_pw if raw_pw not in (None, "") else None
        database = source.get("NAUTILUS_DB_NAME", "nautilus").strip() or "nautilus"
        ssl = _parse_env_bool(source.get("NAUTILUS_DB_SSL"), default=False, name="NAUTILUS_DB_SSL")
        save_market_data = _parse_env_bool(
            source.get("NAUTILUS_CACHE_SAVE_MARKET_DATA"),
            default=True,
            name="NAUTILUS_CACHE_SAVE_MARKET_DATA",
        )
        persist_account_events = _parse_env_bool(
            source.get("NAUTILUS_CACHE_PERSIST_ACCOUNT_EVENTS"),
            default=True,
            name="NAUTILUS_CACHE_PERSIST_ACCOUNT_EVENTS",
        )
        flush_on_start = _parse_env_bool(
            source.get("NAUTILUS_CACHE_FLUSH_ON_START"),
            default=False,
            name="NAUTILUS_CACHE_FLUSH_ON_START",
        )
        return cls(
            backend=backend_raw,  # type: ignore[arg-type]
            host=host,
            port=port,
            username=username,
            password=password,
            database=database,
            ssl=ssl,
            save_market_data=save_market_data,
            persist_account_events=persist_account_events,
            flush_on_start=flush_on_start,
        )

    def build_cache_config(self) -> CacheConfig:
        """Build a native NautilusTrader 2.0 :class:`CacheConfig`."""
        kwargs: dict[str, Any] = {
            "flush_on_start": self.flush_on_start,
            "save_market_data": self.save_market_data,
            "persist_account_events": self.persist_account_events,
        }
        if self.data_capacity is not None:
            kwargs["data_capacity"] = self.data_capacity
        if self.bar_capacity is not None:
            kwargs["bar_capacity"] = self.bar_capacity
        if self.buffer_interval_ms is not None:
            kwargs["buffer_interval_ms"] = self.buffer_interval_ms
        return CacheConfig(**kwargs)

    def build_backend_config(self) -> PostgresCacheConfig | RedisCacheConfig | None:
        """Build the native NautilusTrader external cache backend config if configured."""
        if self.backend == "memory":
            return None
        if self.backend == "postgres":
            return PostgresCacheConfig(
                host=self.host,
                port=self.port,
                username=self.username,
                password=self.password,
                database=self.database,
            )
        if self.backend == "redis":
            return RedisCacheConfig(
                host=self.host,
                port=self.port,
                username=self.username,
                password=self.password,
                ssl=self.ssl,
            )
        raise ValueError(f"Unsupported cache backend: {self.backend!r}")

    def build_message_bus_config(self) -> RedisMessageBusConfig | None:
        """Build a native :class:`RedisMessageBusConfig` when backend is ``redis``."""
        if self.backend != "redis":
            return None
        return RedisMessageBusConfig(
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password,
            ssl=self.ssl,
        )


class StreamingRecordConfig(BaseModel):
    """Pydantic configuration for NautilusTrader 2.0 Feather streaming & Parquet promotion."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    writer_path: str = "data/streams"
    catalog_path: str = "data/catalog"
    flush_interval_ms: int = Field(default=1000, ge=100)
    replace_existing: bool = False
    promote_on_close: bool = True
    delete_feather_after_promotion: bool = False

    @model_validator(mode="after")
    def _validate_paths(self) -> StreamingRecordConfig:
        if not self.writer_path.strip():
            raise ValueError("writer_path must be non-empty")
        if not self.catalog_path.strip():
            raise ValueError("catalog_path must be non-empty")
        return self

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
    ) -> StreamingRecordConfig:
        """Build streaming configuration from ``NAUTILUS_STREAM*`` environment variables."""
        source = os.environ if env is None else env
        enabled = _parse_env_bool(
            source.get("NAUTILUS_STREAMING_ENABLED"),
            default=False,
            name="NAUTILUS_STREAMING_ENABLED",
        )
        writer_path = source.get("NAUTILUS_STREAM_WRITER_PATH", "data/streams").strip()
        catalog_path = source.get("NAUTILUS_CATALOG_PATH", "data/catalog").strip()
        flush_ms = _parse_env_int(
            source.get("NAUTILUS_STREAM_FLUSH_INTERVAL_MS"),
            default=1000,
            name="NAUTILUS_STREAM_FLUSH_INTERVAL_MS",
        )
        replace_existing = _parse_env_bool(
            source.get("NAUTILUS_STREAM_REPLACE_EXISTING"),
            default=False,
            name="NAUTILUS_STREAM_REPLACE_EXISTING",
        )
        promote_on_close = _parse_env_bool(
            source.get("NAUTILUS_STREAM_PROMOTE_ON_CLOSE"),
            default=True,
            name="NAUTILUS_STREAM_PROMOTE_ON_CLOSE",
        )
        delete_after = _parse_env_bool(
            source.get("NAUTILUS_STREAM_DELETE_FEATHER"),
            default=False,
            name="NAUTILUS_STREAM_DELETE_FEATHER",
        )
        return cls(
            enabled=enabled,
            writer_path=writer_path or "data/streams",
            catalog_path=catalog_path or "data/catalog",
            flush_interval_ms=flush_ms if flush_ms is not None else 1000,
            replace_existing=replace_existing,
            promote_on_close=promote_on_close,
            delete_feather_after_promotion=delete_after,
        )

    def build_catalog_config(
        self,
        *,
        ensure_dir: bool = True,
        read_only: bool = False,
        name: str | None = None,
    ) -> DataCatalogConfig:
        """Build a native NautilusTrader 2.0 :class:`DataCatalogConfig`."""
        catalog_dir = Path(self.catalog_path)
        if ensure_dir and not read_only:
            catalog_dir.mkdir(parents=True, exist_ok=True)
        return DataCatalogConfig(
            path=str(catalog_dir),
            name=name,
            read_only=read_only,
        )

    def build_streaming_config(self) -> StreamingConfig | None:
        """Build a native :class:`StreamingConfig`, or ``None`` when disabled."""
        if not self.enabled:
            return None
        writer_dir = Path(self.writer_path)
        writer_dir.mkdir(parents=True, exist_ok=True)
        catalog_cfg = self.build_catalog_config(ensure_dir=True)
        return StreamingConfig(
            writer_path=str(writer_dir),
            catalog=catalog_cfg,
            flush_interval_ms=self.flush_interval_ms,
            replace_existing=self.replace_existing,
            promote_on_close=self.promote_on_close,
            delete_feather_after_promotion=self.delete_feather_after_promotion,
        )


def build_file_writer_config(
    directory: str | Path,
    *,
    file_name: str | None = None,
    file_format: str | None = None,
    ensure_dir: bool = True,
) -> FileWriterConfig:
    """Build a native NautilusTrader 2.0 :class:`FileWriterConfig` for file logs."""
    log_dir = Path(directory)
    if ensure_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    return FileWriterConfig(
        directory=str(log_dir),
        file_name=file_name,
        file_format=file_format,
    )


@dataclass(frozen=True, slots=True)
class NautilusPersistenceBundle:
    """Ready-to-plug NautilusTrader 2.0 persistence configuration bundle."""

    cache: CacheConfig
    streaming: StreamingConfig | None
    catalogs: list[DataCatalogConfig]
    db_backend_config: PostgresCacheConfig | RedisCacheConfig | None
    redis_msgbus_config: RedisMessageBusConfig | None = None
    backend: CacheBackendType = "memory"

    def node_config_kwargs(self) -> dict[str, Any]:
        """Return kwargs accepted by ``LiveNodeConfig`` and ``BacktestEngineConfig``."""
        return {
            "cache": self.cache,
            "streaming": self.streaming,
            "catalogs": list(self.catalogs),
        }

    def as_dict(self) -> dict[str, Any]:
        """Return a dictionary view of the bundle's core persistence fields."""
        return {
            "cache": self.cache,
            "streaming": self.streaming,
            "catalogs": list(self.catalogs),
            "db_backend_config": self.db_backend_config,
        }


def build_persistence_bundle(
    db_cfg: DatabaseBackendConfig | None = None,
    stream_cfg: StreamingRecordConfig | None = None,
    *,
    include_catalog: bool | None = None,
) -> NautilusPersistenceBundle:
    """Assemble a persistence bundle for ``LiveNodeConfig`` or ``BacktestEngineConfig``.

    Parameters
    ----------
    db_cfg:
        Cache and database backend configuration. Defaults to in-memory
        :class:`DatabaseBackendConfig`.
    stream_cfg:
        Feather streaming and Parquet catalog configuration. Defaults to disabled
        :class:`StreamingRecordConfig`.
    include_catalog:
        Whether to register ``stream_cfg.build_catalog_config()`` in ``catalogs``.
        Defaults to ``True`` when ``stream_cfg`` is enabled, and ``False`` when
        disabled (avoiding unexpected directory creation in CWD). Pass ``True``
        explicitly to attach a catalog for read/backtest use without streaming.
    """
    resolved_db = db_cfg if db_cfg is not None else DatabaseBackendConfig()
    resolved_stream = stream_cfg if stream_cfg is not None else StreamingRecordConfig()

    cache_cfg = resolved_db.build_cache_config()
    db_backend_cfg = resolved_db.build_backend_config()
    redis_msgbus_cfg = resolved_db.build_message_bus_config()
    streaming_cfg = resolved_stream.build_streaming_config()

    attach_catalog = resolved_stream.enabled if include_catalog is None else include_catalog
    catalogs: list[DataCatalogConfig] = []
    if attach_catalog:
        if streaming_cfg is not None and streaming_cfg.catalog is not None:
            catalogs.append(streaming_cfg.catalog)
        else:
            catalogs.append(resolved_stream.build_catalog_config(ensure_dir=True))

    return NautilusPersistenceBundle(
        cache=cache_cfg,
        streaming=streaming_cfg,
        catalogs=catalogs,
        db_backend_config=db_backend_cfg,
        redis_msgbus_config=redis_msgbus_cfg,
        backend=resolved_db.backend,
    )
