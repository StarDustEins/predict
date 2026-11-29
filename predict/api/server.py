"""FastAPI control plane for the unified PreOpen multi-strategy service.

Wraps a live ``PreOpenPaperRunner`` / ``PreOpenLiveRunner`` instance running in the
same event loop and exposes:

- ``GET  /health``                      liveness probe (no auth)
- ``GET  /status``                      full runner status snapshot
- ``GET  /params``                      global dynamic params (specs/overrides/effective)
- ``PATCH /params``                     merge-update global overrides
- ``DELETE /params/{name}``             remove one global override
- ``GET  /strategies``                  per-strategy view (enabled/params/stats)
- ``GET  /strategies/{sid}``            single strategy detail
- ``PATCH /strategies/{sid}``           per-strategy overrides: enabled/stake/params
- ``DELETE /strategies/{sid}/overrides`` clear all per-strategy overrides
- ``GET  /orders``                      recent live ledger orders (live mode only)
- ``GET  /report``                      interactive Taker/Maker report shell
- ``GET  /report/data``                 sanitized current-ledger report dataset

Mutations validate via ``predict.core.runtime_config``, persist to
``runtime_config.json`` (audit history included), and hot-apply immediately.
When ``token`` is set, every endpoint except ``/health`` requires
``Authorization: Bearer <token>``.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..core.runtime_config import (
    PARAM_SPECS,
    normalize_strategy_symbol,
    save_runtime_config_file,
    validate_overrides,
    validate_strategy_overrides,
)
from .report import build_report_payload, report_html

LOG = logging.getLogger("predict.api")


class ConsoleStaticFiles(StaticFiles):
    """Serve the built console and only fall back to its shell for HTML navigation."""

    async def get_response(self, path: str, scope: dict[str, Any]) -> Any:
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            headers = dict(scope.get("headers") or [])
            accept = headers.get(b"accept", b"").decode("latin1")
            accepts_html = "text/html" in accept
            if (
                exc.status_code != 404
                or scope.get("method") not in {"GET", "HEAD"}
                or not accepts_html
            ):
                raise
            response = await super().get_response("index.html", scope)
        if getattr(response, "media_type", None) == "text/html":
            response.headers["Cache-Control"] = "no-store"
        return response


class ParamsPatch(BaseModel):
    overrides: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class StrategyPatch(BaseModel):
    enabled: bool | None = None
    min_ev: float | None = None
    min_ask: float | None = None
    max_ask: float | None = None
    max_spread: float | None = None
    tick_buffer: float | None = None
    tilt_weight: float | None = None
    max_vol_shock: float | None = None
    allow_contrarian: bool | None = None
    stake_usdc: float | None = None
    max_order_usdc: float | None = None
    reason: str | None = None


def _strategy_view(runner: Any, sym: str) -> dict[str, Any]:
    strat = runner.strategies.get(sym)
    engine = runner.inplay_engines.get(sym)
    cfg = engine.config if engine is not None else None
    profile = runner.strategy_profiles.get(sym)
    sid = runner._strategy_id_for_symbol(sym)
    source = strat if strat is not None else cfg
    params = {
        "min_ev": getattr(source, "min_ev", None),
        "min_ask": getattr(source, "min_ask", None),
        "max_ask": getattr(source, "max_ask", None),
        "max_spread": getattr(source, "max_spread", None),
        "tick_buffer": (
            strat.tick_buffer
            if strat is not None
            else getattr(cfg, "execution_buffer", None)
        ),
        "tilt_weight": getattr(strat, "tilt_weight", None),
        "max_vol_shock": getattr(strat, "max_vol_shock", None),
        "stake_usdc": (
            strat.fixed_stake_usdc
            if strat is not None
            else getattr(cfg, "snipe_stake_usdc", None)
        ),
        "max_order_usdc": (
            strat.max_order_usdc
            if strat is not None
            else getattr(cfg, "max_snipe_usdc", None)
        ),
        "sizing_mode": getattr(strat, "sizing_mode", "fixed"),
        "fee_rate": getattr(strat, "fee_rate", None),
    }
    return {
        "strategy_id": sid,
        "symbol": sym,
        "enabled": sym in runner.enabled_symbols,
        "capabilities": {
            "preopen": sym in runner.preopen_symbols,
            "inplay_shadow": sym in runner.inplay_symbols and runner.enable_inplay_shadow,
            "maker_shadow": (
                sym in runner.inplay_symbols and runner.enable_inplay_maker_shadow
            ),
        },
        "params": params,
        "overrides": dict(runner._strategy_overrides.get(sym, {})),
        "profile": profile.to_dict() if profile else None,
    }


def _strategy_stats(status: dict[str, Any], sym: str) -> dict[str, Any]:
    live = (status.get("live_summary") or {}).get("by_symbol") or {}
    summary = status.get("summary") or {}
    paper = summary.get("by_symbol") or {}
    inplay = (summary.get("inplay_shadow") or {}).get("by_symbol") or {}
    maker = (summary.get("inplay_maker_shadow") or {}).get("by_symbol") or {}
    return {
        "live": live.get(sym) or {},
        "paper": paper.get(sym) or {},
        "inplay": inplay.get(sym) or {},
        "maker": maker.get(sym) or {},
    }


def create_app(
    runner: Any,
    *,
    token: str | None = None,
    updated_by: str = "api",
    console_dir: str | Path | None = None,
) -> FastAPI:
    """Build the FastAPI control app around an already-constructed runner."""
    app = FastAPI(title="predict control", version="1.0")
    app.state.runner = runner

    async def auth(request: Request) -> None:
        if not token:
            return
        header = request.headers.get("Authorization", "")
        supplied = header.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="无效或缺失 API token")

    def _persist(
        overrides: dict[str, Any],
        strategy_overrides: dict[str, dict[str, Any]],
        reason: str | None,
    ) -> None:
        """Write runtime_config.json then hot-apply via the runner's mtime reload."""
        runner._validate_runtime_combination(overrides, strategy_overrides)
        save_runtime_config_file(
            runner.runtime_config_path,
            overrides,
            strategy_overrides=strategy_overrides,
            reason=reason or "",
            updated_by=updated_by,
        )
        runner.maybe_reload_runtime_config(notify=True)

    def _resolve_sym(sid: str) -> str:
        try:
            sym = normalize_strategy_symbol(sid)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if sym not in runner.symbols:
            raise HTTPException(status_code=404, detail=f"策略 {sid} 未在本服务运行 ({sym})")
        return sym

    @app.exception_handler(ValueError)
    async def _value_error(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "real_live" if getattr(runner, "live_mode", False) else "paper_readonly",
            "pid": os.getpid(),
            "accepting_new": bool(getattr(runner, "accepting_new", True)),
        }

    @app.get("/status", dependencies=[Depends(auth)])
    async def status() -> dict[str, Any]:
        return runner.build_status_snapshot()

    @app.get("/params", dependencies=[Depends(auth)])
    async def get_params() -> dict[str, Any]:
        return {
            "specs": {
                name: {
                    "kind": spec.kind,
                    "min": spec.min_val,
                    "max": spec.max_val,
                    "description": spec.description,
                }
                for name, spec in PARAM_SPECS.items()
            },
            "overrides": dict(runner._runtime_overrides),
            "effective": runner._capture_current_runtime_values(),
        }

    @app.patch("/params", dependencies=[Depends(auth)])
    async def patch_params(body: ParamsPatch) -> dict[str, Any]:
        merged = {**runner._runtime_overrides, **body.overrides}
        clean = validate_overrides(merged, base_values=runner._ensure_runtime_defaults())
        _persist(
            clean,
            runner._strategy_overrides,
            body.reason or f"api patch params {sorted(body.overrides)}",
        )
        return {"ok": True, "overrides": dict(runner._runtime_overrides)}

    @app.delete("/params/{name}", dependencies=[Depends(auth)])
    async def delete_param(name: str, reason: str | None = None) -> dict[str, Any]:
        if name not in runner._runtime_overrides:
            raise HTTPException(status_code=404, detail=f"参数 {name} 当前没有覆盖项")
        remaining = {k: v for k, v in runner._runtime_overrides.items() if k != name}
        _persist(remaining, runner._strategy_overrides, reason or f"api remove param {name}")
        return {"ok": True, "overrides": dict(runner._runtime_overrides)}

    @app.get("/strategies", dependencies=[Depends(auth)])
    async def list_strategies() -> dict[str, Any]:
        # One shared snapshot for all rows (avoids per-symbol sqlite summaries).
        status = runner.build_status_snapshot()
        return {
            "strategies": [
                {**_strategy_view(runner, sym), "stats": _strategy_stats(status, sym)}
                for sym in runner.symbols
            ]
        }

    @app.get("/strategies/{sid}", dependencies=[Depends(auth)])
    async def get_strategy(sid: str) -> dict[str, Any]:
        sym = _resolve_sym(sid)
        return {
            **_strategy_view(runner, sym),
            "stats": _strategy_stats(runner.build_status_snapshot(), sym),
        }

    @app.patch("/strategies/{sid}", dependencies=[Depends(auth)])
    async def patch_strategy(sid: str, body: StrategyPatch) -> dict[str, Any]:
        sym = _resolve_sym(sid)
        patch = {k: v for k, v in body.model_dump().items() if v is not None and k != "reason"}
        if not patch:
            raise HTTPException(status_code=422, detail="没有需要更新的字段")
        merged = {**runner._strategy_overrides.get(sym, {}), **patch}
        clean = validate_strategy_overrides({sym: merged})
        new_sov = {k: dict(v) for k, v in runner._strategy_overrides.items()}
        new_sov[sym] = clean[sym]
        _persist(
            runner._runtime_overrides,
            new_sov,
            body.reason or f"api patch strategy {sid}: {sorted(patch)}",
        )
        return {"ok": True, **_strategy_view(runner, sym)}

    @app.delete("/strategies/{sid}/overrides", dependencies=[Depends(auth)])
    async def clear_strategy(sid: str, reason: str | None = None) -> dict[str, Any]:
        sym = _resolve_sym(sid)
        if sym not in runner._strategy_overrides:
            raise HTTPException(status_code=404, detail=f"策略 {sid} 当前没有覆盖项")
        new_sov = {k: dict(v) for k, v in runner._strategy_overrides.items() if k != sym}
        _persist(
            runner._runtime_overrides,
            new_sov,
            reason or f"api clear strategy overrides {sid}",
        )
        return {"ok": True, **_strategy_view(runner, sym)}

    @app.get("/report", response_class=HTMLResponse, include_in_schema=False)
    async def trade_report() -> HTMLResponse:
        # The shell contains no ledger data. The browser authenticates /report/data
        # with a Bearer header, keeping API tokens out of URLs and browser history.
        return HTMLResponse(report_html(), headers={"Cache-Control": "no-store"})

    @app.get("/report/data", dependencies=[Depends(auth)])
    async def trade_report_data(
        days: int = Query(default=30, ge=1, le=90),
    ) -> JSONResponse:
        payload = build_report_payload(runner, days=days)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/orders", dependencies=[Depends(auth)])
    async def orders(
        limit: int = Query(default=50, ge=1, le=500),
        symbol: str | None = Query(default=None),
    ) -> dict[str, Any]:
        executor = getattr(runner, "executor", None)
        ledger = getattr(executor, "ledger", None) if executor else None
        if ledger is None:
            raise HTTPException(status_code=400, detail="当前为模拟盘模式，无实盘账本")
        return {"orders": ledger.recent_orders(limit=limit, symbol=symbol)}

    # The shell is public like /report; ledger data remains behind Bearer auth.
    # A missing production build does not prevent the API from starting.
    static_dir = (
        Path(console_dir)
        if console_dir is not None
        else Path(__file__).resolve().parents[2] / "web" / "dist"
    )
    if static_dir.joinpath("index.html").is_file():
        app.mount(
            "/console",
            ConsoleStaticFiles(directory=static_dir, html=True),
            name="predict-console",
        )

    return app


async def run_api_server(
    runner: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    token: str | None = None,
) -> None:
    """Run the runner and the FastAPI server in one event loop; either stops both."""
    import uvicorn

    app = create_app(runner, token=token)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    runner_task = asyncio.create_task(runner.run(), name="runner")
    server_task = asyncio.create_task(server.serve(), name="uvicorn")
    done, _pending = await asyncio.wait(
        {runner_task, server_task}, return_when=asyncio.FIRST_COMPLETED
    )
    if runner_task in done:
        LOG.info("runner 已退出，关闭 API 服务")
        server.should_exit = True
        await server_task
    else:
        LOG.info("API 服务已停止，通知 runner 退出")
        runner._stop_event.set()
        await runner_task
    for task in (runner_task, server_task):
        if not task.cancelled() and task.exception() is not None:
            raise task.exception()  # type: ignore[misc]
