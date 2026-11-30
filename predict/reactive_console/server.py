"""FastAPI JSON API and static host for the reactive operations console."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from predict.reactive_console.config import (
    ConfigConflict,
    load_config_document,
    save_config_document,
)
from predict.reactive_console.market import (
    attach_spot_prices,
    load_decisions,
    load_market_windows,
    load_price_series,
    load_strategy_log,
    resample_candles,
)
from predict.reactive_console.stats import (
    filter_trades,
    load_trades,
    overall_stats,
    summarize_trades,
)
from scripts.reactive_platform import notifications_from_payload

REPO_ROOT = Path(__file__).resolve().parents[2]
Mode = Literal["paper", "live"]


class StrategyUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fingerprint: str
    enabled: bool
    live: bool
    taker: bool
    maker: bool
    stake_usd: float = Field(ge=1, le=100)
    live_clip_usd: float | None = Field(default=None, ge=1, le=100)


class NotificationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fingerprint: str
    enabled: bool
    digest_minutes: Literal[15, 30, 60]
    no_order: bool


def _env_path(name: str, default: str) -> Path:
    value = Path(os.environ.get(name, default)).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


def _service_status(db_path: Path) -> dict[str, object]:
    lock = db_path.with_name(f"{db_path.name}.lock")
    try:
        pid = int(lock.read_text(encoding="utf-8").strip().removeprefix("pid="))
        os.kill(pid, 0)
    except (OSError, ValueError):
        return {"running": False, "pid": None}
    return {"running": True, "pid": pid}


def _strategy_view(row: dict) -> dict:
    fields = (
        "name", "symbol", "horizon_min", "kind", "enabled", "live", "taker", "maker", "stake_usd",
        "live_clip_usd",
    )
    return {field: row.get(field) for field in fields}


def _save_error(exc: Exception) -> None:
    if isinstance(exc, ConfigConflict):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(
    *,
    config_path: Path | None = None,
    paper_path: Path | None = None,
    live_path: Path | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    config_path = config_path or _env_path(
        "PREDICT_REACTIVE_CONFIG", "config/macmini_multi_strategies.json"
    )
    paper_path = paper_path or _env_path(
        "PREDICT_REACTIVE_DB", "data/reactive_paper/reactive_paper.sqlite3"
    )
    live_path = live_path or _env_path(
        "PREDICT_REACTIVE_LIVE_DB", "data/live/reactive/live.sqlite3"
    )
    static_dir = static_dir or Path(__file__).with_name("static")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def no_api_cache(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, **_service_status(paper_path)}

    @app.get("/api/overview")
    def overview(mode: Mode = "paper", days: int = Query(default=30, ge=1, le=3650)) -> dict:
        try:
            document = load_config_document(config_path)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        db_path = live_path if mode == "live" else paper_path
        frame, warnings = load_trades(db_path, mode)
        selected = filter_trades(frame, days=days)
        summary = summarize_trades(selected)
        return {
            "fingerprint": document.fingerprint,
            "strategies": [_strategy_view(row) for row in document.strategies],
            "notifications": notifications_from_payload(document.payload).__dict__,
            "stats": overall_stats(selected),
            "strategy_stats": _records(summary),
            "service": _service_status(paper_path),
            "warnings": warnings,
            "mode": mode,
            "days": days,
        }

    @app.put("/api/strategies/{name}")
    def update_strategy(name: str, update: StrategyUpdate) -> dict:
        try:
            document = load_config_document(config_path)
            index = next(
                (i for i, row in enumerate(document.strategies) if row["name"] == name), None
            )
            if index is None:
                raise HTTPException(status_code=404, detail="策略不存在")
            payload = copy.deepcopy(document.payload)
            row = payload["strategies"][index]
            row.update({
                "enabled": update.enabled, "live": update.live, "taker": update.taker,
                "maker": update.maker, "stake_usd": update.stake_usd,
            })
            if update.live_clip_usd is not None:
                row["live_clip_usd"] = update.live_clip_usd
            result = save_config_document(
                config_path, payload, expected_fingerprint=update.fingerprint,
                reason="控制台调整开关或额度", updated_by="fastapi",
            )
        except (ValueError, ConfigConflict) as exc:
            _save_error(exc)
        return {
            "ok": True, "fingerprint": result.document.fingerprint,
            "changes": list(result.changes), "history_error": result.history_error,
        }

    @app.put("/api/notifications")
    def update_notifications(update: NotificationUpdate) -> dict:
        try:
            document = load_config_document(config_path)
            payload = dict(document.payload)
            payload["notifications"] = {
                "enabled": update.enabled, "digest_minutes": update.digest_minutes,
                "no_order": update.no_order,
            }
            result = save_config_document(
                config_path, payload, expected_fingerprint=update.fingerprint,
                reason="控制台调整推送配置", updated_by="fastapi",
            )
        except (ValueError, ConfigConflict) as exc:
            _save_error(exc)
        return {
            "ok": True, "fingerprint": result.document.fingerprint,
            "changes": list(result.changes), "history_error": result.history_error,
        }

    @app.get("/api/market")
    def market(
        strategy: str,
        mode: Mode = "paper",
        interval: Literal["1s", "5s", "15s", "30s", "1min"] = "5s",
        slug: str | None = None,
    ) -> dict:
        try:
            document = load_config_document(config_path)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        selected = next((row for row in document.strategies if row["name"] == strategy), None)
        if selected is None:
            raise HTTPException(status_code=404, detail="策略不存在")
        windows = load_market_windows(
            paper_path, str(selected["symbol"]), int(selected["horizon_min"])
        )
        window_records = _records(windows)
        if slug is None and windows.empty:
            return {"windows": [], "candles": [], "decisions": [], "warnings": []}
        chosen = slug or str(windows.iloc[0]["slug"])
        prices = load_price_series(paper_path, chosen)
        if chosen not in set(windows["slug"]):
            # Older windows referenced by the strategy log are not in the recent
            # window list; serve them directly when price data still exists.
            if prices.empty:
                raise HTTPException(status_code=404, detail="市场窗口不存在")
            window_records.insert(0, {
                "slug": chosen, "start_ts": float(prices["ts"].iloc[0]),
                "end_ts": float(prices["ts"].iloc[-1]), "ticks": int(len(prices)),
            })
        candles = resample_candles(prices, interval)
        decisions, warnings = load_decisions(
            live_path if mode == "live" else paper_path, mode, strategy,
            str(selected.get("kind", "v38")), chosen,
        )
        plotted = attach_spot_prices(decisions, prices)
        candle_rows = [{
            "time": int(row.time.timestamp()), "open": float(row.open), "high": float(row.high),
            "low": float(row.low), "close": float(row.close), "ticks": int(row.ticks),
        } for row in candles.itertuples()]
        decision_rows = [{
            "time": int(row.ts), "category": row.category, "event": row.event,
            "side": row.side or "", "detail": row.detail,
            "order_price": None if pd.isna(row.order_price) else float(row.order_price),
            "spot_now": None if pd.isna(row.spot_now) else float(row.spot_now),
        } for row in plotted.itertuples()]
        latest = None
        if not prices.empty:
            row = prices.iloc[-1]
            latest = {
                "spot_now": float(row["spot_now"]),
                "p_model": None if pd.isna(row["p_model"]) else float(row["p_model"]),
            }
        return {
            "windows": window_records, "slug": chosen, "candles": candle_rows,
            "decisions": decision_rows, "latest": latest, "warnings": warnings,
        }

    @app.get("/api/strategy-log")
    def strategy_log(
        strategy: str, mode: Mode = "paper", limit: int = Query(default=100, ge=1, le=500)
    ) -> dict:
        try:
            document = load_config_document(config_path)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        selected = next((row for row in document.strategies if row["name"] == strategy), None)
        if selected is None:
            raise HTTPException(status_code=404, detail="策略不存在")
        rows, warnings = load_strategy_log(
            live_path if mode == "live" else paper_path,
            mode, strategy, str(selected.get("kind", "v38")), limit=limit,
        )
        return {"events": rows, "warnings": warnings}

    app.frontend("/", directory=static_dir, fallback="index.html")
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        create_app(), host=os.environ.get("PREDICT_REACTIVE_HOST", "127.0.0.1"),
        port=int(os.environ.get("PREDICT_REACTIVE_PORT", "8501")), access_log=False,
    )
