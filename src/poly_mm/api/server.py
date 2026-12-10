"""FastAPI application factory for the Poly-MM v1.0 web console."""

from __future__ import annotations

import asyncio
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import Scope

from poly_mm.api.queries import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_REPORTS_DIR,
    ConsoleBackend,
    _pkg_version,
    fetch_btc_klines,
)
from poly_mm.api.schemas import (
    BtcKlinesResponse,
    CheckpointsResponse,
    HealthResponse,
    ModeFilter,
    NetworkLatencySnapshot,
    OpsResponse,
    OverviewResponse,
    QuotaActionRequest,
    ReportsListResponse,
    RiskActionRequest,
    RiskActionResponse,
    RiskResponse,
    StrategiesListResponse,
    StrategyDetailResponse,
    TradesResponse,
    TradesTab,
)
from poly_mm.operator_control import parse_quota_spec, quota_fraction_from_human_percent

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


class NextExportStaticFiles(StaticFiles):
    """Serve a static Next.js export (``next build`` with ``output: "export"``).

    Handles both export layouts: ``trailingSlash: true`` (``strategies/index.html``,
    served natively by ``html=True``) and the default (``strategies.html``), which
    is resolved here as a fallback for extension-less paths such as ``/strategies``.
    Unmatched ``/api/*`` paths always yield a plain 404 rather than the UI shell.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        clean = path.replace("\\", "/").strip("/")
        if clean == "api" or clean.startswith("api/"):
            raise StarletteHTTPException(status_code=404)

        response: Response | None
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            response = None
        if response is not None and response.status_code != 404:
            return response

        if clean and clean != "." and not os.path.splitext(clean)[1]:
            try:
                full_path, stat_result = await anyio.to_thread.run_sync(
                    self.lookup_path, f"{clean}.html"
                )
            except (OSError, ValueError):
                stat_result = None
            if stat_result is not None and stat.S_ISREG(stat_result.st_mode):
                return self.file_response(full_path, stat_result, scope)

        if response is not None:
            return response
        raise StarletteHTTPException(status_code=404)


def _normalize_mode(raw: str) -> ModeFilter:
    cleaned = raw.strip().upper()
    if cleaned not in {"ALL", "LIVE", "PAPER"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode {raw!r}; expected ALL, LIVE, or PAPER",
        )
    return cleaned  # type: ignore[return-value]


def _normalize_tab(raw: str) -> TradesTab:
    cleaned = raw.strip().lower()
    if cleaned not in {"windows", "fills"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid tab {raw!r}; expected 'windows' or 'fills'",
        )
    return cleaned  # type: ignore[return-value]


def create_app(
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    pg_dsn: str | None = None,
    wallet_equity_usdc: float | None = None,
    demo_fallback: bool = True,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    static_dir: str | Path | None = None,
    cors_origins: Sequence[str] | None = None,
    service_unit: str = "poly-mm.service",
) -> FastAPI:
    """Build and configure the FastAPI application for the Poly-MM console."""
    backend = ConsoleBackend(
        manifest_path=manifest_path,
        pg_dsn=pg_dsn,
        wallet_equity_usdc=wallet_equity_usdc,
        demo_fallback=demo_fallback,
        reports_dir=reports_dir,
        service_unit=service_unit,
    )

    app = FastAPI(
        title="Poly-MM Console API",
        version=_pkg_version(),
        description="Read/control REST API for Poly-MM v1.0 multi-strategy trading console.",
    )
    app.state.backend = backend

    origins = list(cors_origins) if cors_origins is not None else list(DEFAULT_CORS_ORIGINS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def api_health() -> HealthResponse:
        return backend.get_health()

    @app.get("/api/overview", response_model=OverviewResponse, tags=["overview"])
    def api_overview(
        mode: Annotated[str, Query(description="Mode filter: ALL, LIVE, or PAPER")] = "ALL",
        strategy_ids: Annotated[
            str, Query(description="Optional comma-separated strategy_id filter")
        ] = "",
    ) -> OverviewResponse:
        ids = [s.strip() for s in strategy_ids.split(",") if s.strip()]
        return backend.get_overview(
            mode=_normalize_mode(mode),
            strategy_ids=ids or None,
        )

    @app.get("/api/strategies", response_model=StrategiesListResponse, tags=["strategies"])
    def api_strategies() -> StrategiesListResponse:
        return backend.get_strategies()

    @app.get(
        "/api/strategies/{strategy_id}",
        response_model=StrategyDetailResponse,
        tags=["strategies"],
    )
    def api_strategy_detail(strategy_id: str) -> StrategyDetailResponse:
        try:
            return backend.get_strategy_detail(strategy_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy_id: {strategy_id}",
            ) from exc

    @app.post(
        "/api/strategies/{strategy_id}/pause",
        response_model=RiskActionResponse,
        tags=["strategies"],
    )
    def api_strategy_pause(
        strategy_id: str,
        payload: Annotated[RiskActionRequest | None, Body()] = None,
    ) -> RiskActionResponse:
        try:
            return backend.pause_strategy(
                strategy_id,
                reason=payload.reason if payload is not None else None,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy_id: {strategy_id}",
            ) from exc

    @app.post(
        "/api/strategies/{strategy_id}/resume",
        response_model=RiskActionResponse,
        tags=["strategies"],
    )
    def api_strategy_resume(
        strategy_id: str,
        payload: Annotated[RiskActionRequest | None, Body()] = None,
    ) -> RiskActionResponse:
        try:
            return backend.resume_strategy(
                strategy_id,
                reason=payload.reason if payload is not None else None,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy_id: {strategy_id}",
            ) from exc

    @app.post(
        "/api/strategies/{strategy_id}/quota",
        response_model=RiskActionResponse,
        tags=["strategies"],
    )
    def api_strategy_quota(
        strategy_id: str,
        payload: Annotated[QuotaActionRequest | None, Body()] = None,
    ) -> RiskActionResponse:
        body = payload or QuotaActionRequest()
        clear = bool(body.clear)
        fraction: float | None = None
        if not clear:
            if body.quota_percent is None or (
                isinstance(body.quota_percent, str) and not body.quota_percent.strip()
            ):
                raise HTTPException(status_code=400, detail="缺少配额百分比")
            if isinstance(body.quota_percent, str):
                kind, parsed = parse_quota_spec(body.quota_percent.strip())
                if kind == "clear":
                    clear = True
                elif kind != "set":
                    raise HTTPException(status_code=400, detail="配额百分比无法识别")
                else:
                    # String tokens follow Telegram: 16 and 0.16 both mean 16%.
                    fraction = parsed
            else:
                fraction = quota_fraction_from_human_percent(float(body.quota_percent))
                if fraction is None:
                    raise HTTPException(status_code=400, detail="配额百分比无法识别")
        try:
            return backend.set_quota(
                strategy_id,
                quota_fraction=fraction,
                clear=clear,
                reason=body.reason,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy_id: {strategy_id}",
            ) from exc

    @app.get("/api/trades", response_model=TradesResponse, tags=["trades"])
    def api_trades(
        tab: Annotated[str, Query(description="Tab: windows or fills")] = "windows",
        mode: Annotated[str, Query(description="Mode filter: ALL, LIVE, or PAPER")] = "ALL",
        strategy_id: Annotated[str, Query(description="Filter by strategy_id")] = "",
        symbol: Annotated[str, Query(description="Filter by symbol (e.g. BTC)")] = "",
        q: Annotated[str, Query(description="Free-text search query")] = "",
        limit: Annotated[int, Query(ge=1, le=5000)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> TradesResponse:
        return backend.get_trades(
            tab=_normalize_tab(tab),
            mode=_normalize_mode(mode),
            strategy_id=strategy_id,
            symbol=symbol,
            q=q,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/checkpoints", response_model=CheckpointsResponse, tags=["checkpoints"])
    def api_checkpoints() -> CheckpointsResponse:
        return backend.get_checkpoints()

    @app.get("/api/market/klines", response_model=BtcKlinesResponse, tags=["market"])
    def api_market_klines(
        symbol: Annotated[str, Query(description="Binance symbol, e.g. BTCUSDT")] = "BTCUSDT",
        interval: Annotated[str, Query(description="Candle interval: 1m/3m/5m/15m/1h")] = "1m",
        limit: Annotated[int, Query(ge=1, le=1000)] = 240,
    ) -> BtcKlinesResponse:
        return fetch_btc_klines(symbol=symbol, interval=interval, limit=limit)

    @app.get("/api/risk", response_model=RiskResponse, tags=["risk"])
    def api_risk() -> RiskResponse:
        return backend.get_risk()

    @app.post(
        "/api/risk/{strategy_id}/demote",
        response_model=RiskActionResponse,
        tags=["risk"],
    )
    def api_risk_demote(
        strategy_id: str,
        payload: Annotated[RiskActionRequest | None, Body()] = None,
    ) -> RiskActionResponse:
        try:
            return backend.demote_strategy(
                strategy_id,
                reason=payload.reason if payload is not None else None,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy_id: {strategy_id}",
            ) from exc

    @app.post(
        "/api/risk/{strategy_id}/promote",
        response_model=RiskActionResponse,
        tags=["risk"],
    )
    def api_risk_promote(
        strategy_id: str,
        payload: Annotated[RiskActionRequest | None, Body()] = None,
    ) -> RiskActionResponse:
        try:
            return backend.promote_strategy(
                strategy_id,
                reason=payload.reason if payload is not None else None,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown strategy_id: {strategy_id}",
            ) from exc

    @app.get("/api/ops", response_model=OpsResponse, tags=["ops"])
    def api_ops() -> OpsResponse:
        return backend.get_ops()

    @app.post(
        "/api/ops/latency",
        response_model=NetworkLatencySnapshot,
        tags=["ops"],
    )
    async def api_ops_latency() -> NetworkLatencySnapshot:
        return await asyncio.to_thread(backend.probe_latency, samples=2)

    @app.get("/api/reports", response_model=ReportsListResponse, tags=["reports"])
    def api_reports_list() -> ReportsListResponse:
        return backend.get_reports_response()

    @app.get("/api/reports/{filename:path}", tags=["reports"])
    def api_report_file(filename: str) -> FileResponse:
        try:
            resolved = backend.resolve_report_path(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail=f"Report not found: {filename}"
            ) from exc
        return FileResponse(resolved, media_type="text/html; charset=utf-8")

    if static_dir is not None:
        static_path = Path(static_dir)
        if static_path.is_dir():
            app.mount(
                "/",
                NextExportStaticFiles(directory=static_path, html=True),
                name="console-ui",
            )

    return app


def create_app_from_env() -> FastAPI:
    """Factory used by ``uvicorn --reload`` via ``POLY_MM_WEB_*`` environment variables."""
    manifest_env = os.environ.get("POLY_MM_WEB_MANIFEST") or str(DEFAULT_MANIFEST_PATH)
    db_env = os.environ.get("POLY_MM_WEB_PG_DSN") or None
    wallet_env = os.environ.get("POLY_MM_WEB_WALLET")
    wallet_val = float(wallet_env) if wallet_env else None
    demo_env = os.environ.get("POLY_MM_WEB_DEMO", "1").strip().lower()
    demo_val = demo_env not in {"0", "false", "no", "off"}
    static_env = os.environ.get("POLY_MM_WEB_STATIC_DIR") or None
    cors_env = os.environ.get("POLY_MM_WEB_CORS_ORIGINS")
    cors_val = (
        [o.strip() for o in cors_env.split(",") if o.strip()] if cors_env else None
    )
    return create_app(
        manifest_path=manifest_env,
        pg_dsn=db_env,
        wallet_equity_usdc=wallet_val,
        demo_fallback=demo_val,
        static_dir=static_env,
        cors_origins=cors_val,
    )
