"""FastAPI application factory for the Poly-MM v1.0 web console."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from poly_mm.api.queries import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_REPORTS_DIR,
    ConsoleBackend,
    _pkg_version,
)
from poly_mm.api.schemas import (
    CheckpointsResponse,
    HealthResponse,
    ModeFilter,
    NetworkLatencySnapshot,
    OpsResponse,
    OverviewResponse,
    ReportsListResponse,
    RiskActionRequest,
    RiskActionResponse,
    RiskResponse,
    StrategiesListResponse,
    StrategyDetailResponse,
    TradesResponse,
    TradesTab,
)

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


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
    db_path: str | Path | None = None,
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
        db_path=db_path,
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
    ) -> OverviewResponse:
        return backend.get_overview(mode=_normalize_mode(mode))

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

    @app.get("/api/trades", response_model=TradesResponse, tags=["trades"])
    def api_trades(
        tab: Annotated[str, Query(description="Tab: windows or fills")] = "windows",
        mode: Annotated[str, Query(description="Mode filter: ALL, LIVE, or PAPER")] = "ALL",
        strategy_id: Annotated[str, Query(description="Filter by strategy_id")] = "",
        symbol: Annotated[str, Query(description="Filter by symbol (e.g. BTC)")] = "",
        q: Annotated[str, Query(description="Free-text search query")] = "",
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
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
            app.mount("/", StaticFiles(directory=static_path, html=True), name="console-ui")

    return app


def create_app_from_env() -> FastAPI:
    """Factory used by ``uvicorn --reload`` via ``POLY_MM_WEB_*`` environment variables."""
    manifest_env = os.environ.get("POLY_MM_WEB_MANIFEST") or str(DEFAULT_MANIFEST_PATH)
    db_env = os.environ.get("POLY_MM_WEB_DB_PATH") or None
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
        db_path=db_env,
        wallet_equity_usdc=wallet_val,
        demo_fallback=demo_val,
        static_dir=static_env,
        cors_origins=cors_val,
    )
