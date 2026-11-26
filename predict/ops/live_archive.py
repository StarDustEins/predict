"""WAL-safe online backup of Mac mini live trading data and analytics dataset export."""

from __future__ import annotations

import io
import json
import shutil
import sqlite3
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..strategies.preopen_alpha.execution import DepthLevel, all_in_unit_cost, walk_ask_depth
from ..strategies.preopen_alpha.profiles import default_service_profiles
from .deploy_live import HOST, REMOTE

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_ARCHIVE_DIR = DATA_DIR / "live_archive"


def _utc_stamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


DEFAULT_ARCHIVE_TARGETS = ("live", "eth", "btc")
ARCHIVE_SOURCES = {
    "live": ("data/live", "live.log"),
    "eth": ("data/live/eth", "live_eth.log"),
    "btc": ("data/live/btc", "live_btc.log"),
    "legacy": ("data/live", "live.log"),
}


def _resolve_archive_targets(target: str = "all") -> list[str]:
    keys = (
        list(DEFAULT_ARCHIVE_TARGETS)
        if target.strip().lower() == "all"
        else [part.strip().lower() for part in target.split(",") if part.strip()]
    )
    invalid = sorted(set(keys) - set(ARCHIVE_SOURCES))
    if not keys or invalid:
        raise ValueError(
            f"无效同步目标: {target!r}；可选 all / live / eth / btc / legacy，或逗号分隔组合"
        )
    return list(dict.fromkeys(keys))


def backup_remote_live_data(
    *,
    host: str = HOST,
    out_dir: Path = DEFAULT_ARCHIVE_DIR,
    export_datasets: bool = True,
    target: str = "all",
) -> dict[str, Any]:
    """Take WAL-consistent SQLite backups and logs for selected Mac mini services."""
    targets = _resolve_archive_targets(target)
    sources = [
        (tag, str(Path(REMOTE) / data_subpath), log_name)
        for tag in targets
        for data_subpath, log_name in [ARCHIVE_SOURCES[tag]]
    ]
    stamp = _utc_stamp()
    snap_dir = out_dir / "snapshots" / stamp
    latest_dir = out_dir / "latest"
    snap_dir.mkdir(parents=True, exist_ok=True)

    registered_syms = list(
        dict.fromkeys(prof.symbol.lower() for prof in default_service_profiles())
    )
    manifest_syms = registered_syms or ["eth", "btc"]
    for sym_key in ("eth", "btc"):
        if sym_key not in manifest_syms:
            manifest_syms.append(sym_key)
    remote_script = f"""
import io, pathlib, shutil, sqlite3, sys, tarfile, tempfile
import hashlib, json

remote_root = pathlib.Path({REMOTE!r})
log_dir = remote_root / 'logs'
sources = {sources!r}
manifest_syms = {manifest_syms!r}

with tempfile.TemporaryDirectory() as tmp:
    stage = pathlib.Path(tmp)
    for tag, src_dir_name, log_name in sources:
        src_dir = pathlib.Path(src_dir_name)
        if not src_dir.exists():
            continue
        dst_dir = stage / tag
        has_any = False
        for db_name in ('live.sqlite3', 'paper.sqlite3'):
            src = src_dir / db_name
            if src.exists():
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / db_name
                src_conn = sqlite3.connect(f'file:{{src}}?mode=ro', uri=True, timeout=15.0)
                dst_conn = sqlite3.connect(str(dst))
                try:
                    src_conn.backup(dst_conn)
                finally:
                    dst_conn.close()
                    src_conn.close()
                has_any = True

        for fname in (
            'decisions.jsonl',
            'candidate_scans.jsonl',
            'markouts.jsonl',
            'live_orders.jsonl',
            'status.json',
            'run_meta.json',
            'summary_report.json',
            'telegram_card.json',
            'runtime_config.json',
            'runtime_config_history.jsonl',
        ):
            src = src_dir / fname
            if src.exists():
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst_dir / fname)
                has_any = True

        log_src = log_dir / log_name
        if has_any and log_src.exists():
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_src, dst_dir / log_name)

    manifest = {{'models': {{}}, 'code_sha256': {{}}}}
    for sym in manifest_syms:
        model_path = remote_root / 'data' / f'preopen_alpha_{{sym}}_model.json'
        cal_path = remote_root / 'data' / f'preopen_alpha_{{sym}}_model_calibration.json'
        if model_path.exists():
            raw = model_path.read_bytes()
            model = json.loads(raw)
            entry = {{
                'sha256': hashlib.sha256(raw).hexdigest(),
                'version': model.get('version'),
                'train_end': model.get('train_end'),
                'train_last_observed_at': model.get('train_last_observed_at'),
            }}
            if cal_path.exists():
                cal_raw = cal_path.read_bytes()
                cal = json.loads(cal_raw)
                entry['calibration'] = {{
                    'sha256': hashlib.sha256(cal_raw).hexdigest(),
                    'version': cal.get('version'),
                    'enabled': cal.get('enabled'),
                    'model_train_end': cal.get('model_train_end'),
                }}
            manifest['models'][sym] = entry
    for rel in (
        'predict/strategies/preopen_alpha/paper',
        'predict/strategies/preopen_alpha/live',
        'predict/core/runtime_config.py',
    ):
        base = remote_root / rel
        files = sorted(base.rglob('*.py')) if base.is_dir() else ([base] if base.exists() else [])
        for path in files:
            key = str(path.relative_to(remote_root))
            manifest['code_sha256'][key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (stage / 'deployment_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for p in sorted(stage.rglob('*')):
            if p.is_file():
                tar.add(p, arcname=str(p.relative_to(stage)))
    sys.stdout.buffer.write(buf.getvalue())
"""
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            "/opt/homebrew/bin/python3 -",
        ],
        input=remote_script.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    payload = proc.stdout
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        tar.extractall(path=snap_dir, filter="data")

    if target.strip().lower() == "all" and latest_dir.exists():
        shutil.rmtree(latest_dir)
    latest_dir.mkdir(parents=True, exist_ok=True)
    synced_targets: list[str] = []
    for tag in targets:
        src = snap_dir / tag
        dst = latest_dir / tag
        if dst.exists():
            shutil.rmtree(dst)
        if src.exists():
            shutil.copytree(src, dst)
            synced_targets.append(tag)
    manifest_src = snap_dir / "deployment_manifest.json"
    if manifest_src.exists():
        shutil.copy2(manifest_src, latest_dir / "deployment_manifest.json")

    files = sorted(
        {
            str(p.relative_to(snap_dir)): p.stat().st_size
            for p in snap_dir.rglob("*")
            if p.is_file()
        }.items()
    )
    result: dict[str, Any] = {
        "stamp": stamp,
        "host": host,
        "target": target,
        "synced_targets": synced_targets,
        "snapshot_dir": str(snap_dir),
        "latest_dir": str(latest_dir),
        "bundle_kb": round(len(payload) / 1024.0, 1),
        "files": dict(files),
    }

    if export_datasets:
        result["export"] = export_live_datasets(
            source_dir=latest_dir,
            datasets_dir=out_dir / "datasets",
        )
    return result


def _parse_depth_levels(raw: Any) -> list[DepthLevel]:
    levels: list[DepthLevel] = []
    if not isinstance(raw, list):
        return levels
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            px, sz = float(item[0]), float(item[1])
            if px > 0.0 and sz > 0.0:
                levels.append(DepthLevel(price=px, size=sz))
        elif isinstance(item, dict):
            px = float(item.get("price") or 0.0)
            sz = float(item.get("size") or 0.0)
            if px > 0.0 and sz > 0.0:
                levels.append(DepthLevel(price=px, size=sz))
    return levels


def _extract_payload_features(payload_raw: str | None) -> dict[str, Any]:
    if not payload_raw:
        return {}
    try:
        d = json.loads(payload_raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(d, dict):
        return {}
    out: dict[str, Any] = {}
    for k in (
        "model_version",
        "strategy_variant",
        "p_mm",
        "raw_tilt",
        "z_hs",
        "perp_basis_bps",
        "perp_basis_chg_1m_v",
        "perp_basis_chg_5m_v",
        "perp_basis_chg_15m_v",
        "perp_basis_source",
        "vol_shock_1h_7d",
        "shock_15m_7d",
        "macro_shock_active",
        "stake_mult",
        "scan_count",
        "best_ev_seen",
        "streak_count",
        "shadow_captured",
        "shadow_reason",
        "real_available_cash",
        "max_equity_pct",
        "tick_buffer",
    ):
        if k in d:
            out[f"feat_{k}"] = d[k]
    up_lvls = _parse_depth_levels(d.get("up_asks_top5"))
    dn_lvls = _parse_depth_levels(d.get("down_asks_top5"))
    if up_lvls:
        out["up_ask_top1_size"] = round(up_lvls[0].size, 4)
    if dn_lvls:
        out["down_ask_top1_size"] = round(dn_lvls[0].size, 4)
    return out


def _reconstruct_shadow_signals(windows_df: pd.DataFrame) -> pd.DataFrame:
    """Build unified shadow-signal table from native SHADOW + backfilled legacy rows."""
    if windows_df.empty:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for _, row in windows_df.iterrows():
        action = str(row.get("action") or "")
        skip_reason = str(row.get("skip_reason") or "")
        up_won_raw = row.get("up_won")
        up_won = None if pd.isna(up_won_raw) else bool(int(up_won_raw))
        fee_rate = float(row.get("fee_rate") or 0.01)

        # 1) Native v7.2-Split SHADOW signal
        if action == "SHADOW":
            side = row.get("side")
            if pd.isna(side) or str(side) not in ("YES", "NO"):
                continue
            side_s = str(side)
            p_side_val = float(row["p_model"]) if pd.notna(row.get("p_model")) else None
            p_up_val = (
                (p_side_val if side_s == "YES" else round(1.0 - p_side_val, 6))
                if p_side_val is not None
                else None
            )
            shares = float(row.get("shares") or 0.0)
            avg_px = float(row.get("avg_fill_price") or row.get("ask_price") or 0.5)
            stake = float(row.get("stake_usdc") or (shares * avg_px))
            won_val = row.get("won")
            pnl_val = row.get("pnl_usdc")
            won: int | None = None if pd.isna(won_val) else int(won_val)
            pnl: float | None = None if pd.isna(pnl_val) else float(pnl_val)
            if won is None and up_won is not None and shares > 0.0:
                is_win = (side_s == "YES" and up_won) or (side_s == "NO" and not up_won)
                won = int(is_win)
                uc = all_in_unit_cost(avg_px, fee_rate)
                cost = shares * uc
                pnl = round((shares - cost) if is_win else -cost, 4)
            records.append(
                {
                    "slug": str(row["slug"]),
                    "symbol": str(row["symbol"]),
                    "source_service": str(row.get("source_service") or "unknown"),
                    "shadow_source": "native",
                    "shadow_reason": skip_reason or "shadow",
                    "start_epoch": int(row["start_epoch"]),
                    "end_epoch": int(row["end_epoch"]),
                    "evaluated_at": str(row.get("evaluated_at") or ""),
                    "secs_before_open": float(row.get("secs_before_open") or 0.0),
                    "side": side_s,
                    "p_prior": (
                        float(row["p_prior"]) if pd.notna(row.get("p_prior")) else None
                    ),
                    "alpha_tilt": (
                        float(row["alpha_tilt"]) if pd.notna(row.get("alpha_tilt")) else None
                    ),
                    "p_model": p_side_val,
                    "p_side_model": p_side_val,
                    "p_up_model": p_up_val,
                    "ask_price": float(row.get("ask_price") or avg_px),
                    "avg_fill_price": avg_px,
                    "shares": round(shares, 4),
                    "stake_usdc": round(stake, 4),
                    "expected_ev": (
                        float(row["expected_ev"]) if pd.notna(row.get("expected_ev")) else None
                    ),
                    "fee_rate": fee_rate,
                    "up_won": None if up_won is None else int(up_won),
                    "won": won,
                    "hypo_pnl_usdc": pnl,
                }
            )
            continue

        # 2) Legacy live FAK rejection recorded as SKIP with valid side & shares
        if action == "SKIP" and skip_reason.startswith("实盘未成交"):
            side = row.get("side")
            shares = float(row.get("shares") or 0.0) if pd.notna(row.get("shares")) else 0.0
            if pd.notna(side) and str(side) in ("YES", "NO") and shares > 0.0:
                side_s = str(side)
                p_side_val = float(row["p_model"]) if pd.notna(row.get("p_model")) else None
                p_up_val = (
                    (p_side_val if side_s == "YES" else round(1.0 - p_side_val, 6))
                    if p_side_val is not None
                    else None
                )
                avg_px = float(row.get("avg_fill_price") or row.get("ask_price") or 0.5)
                stake = float(row.get("stake_usdc") or (shares * avg_px))
                won = None
                pnl = None
                if up_won is not None:
                    is_win = (side_s == "YES" and up_won) or (side_s == "NO" and not up_won)
                    won = int(is_win)
                    uc = all_in_unit_cost(avg_px, fee_rate)
                    cost = shares * uc
                    pnl = round((shares - cost) if is_win else -cost, 4)
                records.append(
                    {
                        "slug": str(row["slug"]),
                        "symbol": str(row["symbol"]),
                        "source_service": str(row.get("source_service") or "legacy"),
                        "shadow_source": "backfill_live_reject",
                        "shadow_reason": skip_reason,
                        "start_epoch": int(row["start_epoch"]),
                        "end_epoch": int(row["end_epoch"]),
                        "evaluated_at": str(row.get("evaluated_at") or ""),
                        "secs_before_open": float(row.get("secs_before_open") or 0.0),
                        "side": side_s,
                        "p_prior": (
                            float(row["p_prior"]) if pd.notna(row.get("p_prior")) else None
                        ),
                        "alpha_tilt": (
                            float(row["alpha_tilt"]) if pd.notna(row.get("alpha_tilt")) else None
                        ),
                        "p_model": p_side_val,
                        "p_side_model": p_side_val,
                        "p_up_model": p_up_val,
                        "ask_price": float(row.get("ask_price") or avg_px),
                        "avg_fill_price": avg_px,
                        "shares": round(shares, 4),
                        "stake_usdc": round(stake, 4),
                        "expected_ev": (
                            float(row["expected_ev"])
                            if pd.notna(row.get("expected_ev"))
                            else None
                        ),
                        "fee_rate": fee_rate,
                        "up_won": None if up_won is None else int(up_won),
                        "won": won,
                        "hypo_pnl_usdc": pnl,
                    }
                )
            continue

        # 3) Legacy unfunded low-balance signals mislabeled as "盘口深度不足或滑点后净利不合格"
        # Strictly restricted to pre-split legacy service; v7.2-Split natively captures low-cash
        # signals as action=="SHADOW", so any SKIP here in split services is a genuine book reject.
        src_svc = str(row.get("source_service") or "legacy")
        if (
            src_svc == "legacy"
            and action == "SKIP"
            and skip_reason == "盘口深度不足或滑点后净利不合格"
        ):
            p_mod = row.get("p_model")
            if pd.isna(p_mod):
                continue
            payload_raw = row.get("payload_json")
            if not isinstance(payload_raw, str) or not payload_raw:
                continue
            try:
                payload = json.loads(payload_raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if str(payload.get("strategy_variant") or "").startswith(("v7.2", "v7.3")):
                continue
            if payload.get("shadow_captured") is not None:
                continue

            vol_shock = payload.get("vol_shock_1h_7d")
            if vol_shock is not None and float(vol_shock) > 0.80:
                continue

            min_shares = float(payload.get("min_shares") or 5.0)
            nom_stake = float(payload.get("base_stake_usdc") or 10.0)
            min_ev_cfg = float(payload.get("min_ev") or 0.02)
            p_up = float(p_mod)
            candidates: list[tuple[str, float, Any, float]] = []
            for side_cand, ask_col, depth_key, p_side in (
                ("YES", "up_ask", "up_asks_top5", p_up),
                ("NO", "down_ask", "down_asks_top5", 1.0 - p_up),
            ):
                ask_v = row.get(ask_col)
                if pd.isna(ask_v):
                    continue
                ask_f = float(ask_v)
                if not (0.25 <= ask_f <= 0.66):
                    continue
                lvls = _parse_depth_levels(payload.get(depth_key))
                if not lvls:
                    continue
                fill = walk_ask_depth(
                    lvls,
                    target_usdc=nom_stake,
                    p_lead=p_side,
                    fee_rate=fee_rate,
                    min_shares=min_shares,
                    min_ev=min_ev_cfg,
                    tick_buffer=0.01,
                    execution_buffer=0.01,
                    available_cash=max(nom_stake * 2.5, 25.0),
                )
                if fill is not None:
                    candidates.append((side_cand, ask_f, fill, p_side))

            if not candidates:
                continue
            best_side, best_ask, best_fill, best_p_side = max(
                candidates, key=lambda x: x[2].expected_ev
            )
            won = None
            pnl = None
            if up_won is not None:
                is_win = (best_side == "YES" and up_won) or (best_side == "NO" and not up_won)
                won = int(is_win)
                uc = all_in_unit_cost(best_fill.avg_price, fee_rate)
                cost = best_fill.shares * uc
                pnl = round((best_fill.shares - cost) if is_win else -cost, 4)

            records.append(
                {
                    "slug": str(row["slug"]),
                    "symbol": str(row["symbol"]),
                    "source_service": src_svc,
                    "shadow_source": "backfill_low_balance",
                    "shadow_reason": "历史余额不足回补(原误标盘口深度不足)",
                    "start_epoch": int(row["start_epoch"]),
                    "end_epoch": int(row["end_epoch"]),
                    "evaluated_at": str(row.get("evaluated_at") or ""),
                    "secs_before_open": float(row.get("secs_before_open") or 0.0),
                    "side": best_side,
                    "p_prior": float(row["p_prior"]) if pd.notna(row.get("p_prior")) else None,
                    "alpha_tilt": (
                        float(row["alpha_tilt"]) if pd.notna(row.get("alpha_tilt")) else None
                    ),
                    "p_model": round(best_p_side, 6),
                    "p_side_model": round(best_p_side, 6),
                    "p_up_model": round(p_up, 6),
                    "ask_price": best_ask,
                    "avg_fill_price": round(best_fill.avg_price, 5),
                    "shares": round(best_fill.shares, 4),
                    "stake_usdc": round(best_fill.amount_usdc, 4),
                    "expected_ev": round(best_fill.expected_ev, 5),
                    "fee_rate": fee_rate,
                    "up_won": None if up_won is None else int(up_won),
                    "won": won,
                    "hypo_pnl_usdc": pnl,
                }
            )

    if not records:
        return pd.DataFrame()
    return (
        pd.DataFrame(records)
        .drop_duplicates(subset=["slug"], keep="last")
        .sort_values(["start_epoch", "symbol"])
        .reset_index(drop=True)
    )


def _discover_sqlite_sources(source_dir: Path, filename: str) -> list[tuple[str, Path]]:
    """Find flat or per-service (live/legacy/eth/btc) SQLite files under ``source_dir``."""
    found: list[tuple[str, Path]] = []
    flat = source_dir / filename
    if flat.exists():
        found.append(("legacy", flat))
    for sub in ("live", "legacy", "eth", "btc"):
        p = source_dir / sub / filename
        if p.exists():
            found.append((sub, p))
    return found


def normalize_window_up_probabilities(windows: pd.DataFrame) -> pd.DataFrame:
    """Normalize mixed decision/skip rows to Up probability and retain selected-side probability."""
    if windows.empty or "p_side_model" in windows.columns:
        return windows
    out = windows.copy()
    if "side" not in out.columns:
        out["p_side_model"] = float("nan")
        return out
    has_side = out["side"].isin(["YES", "NO"])
    out["p_side_model"] = out["p_model"].where(has_side)
    no_side = out["side"].eq("NO") & out["p_side_model"].notna()
    out.loc[no_side, "p_model"] = 1.0 - out.loc[no_side, "p_side_model"].astype(float)
    return out


def _read_jsonl_records(source_dir: Path, filename: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for tag, path in _discover_sqlite_sources(source_dir, filename):
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    records.append({**value, "source_service": tag})
    return records


def export_live_datasets(
    *,
    source_dir: Path,
    datasets_dir: Path,
) -> dict[str, Any]:
    """Export SQLite live/paper snapshots (flat or split) into Parquet + shadow signals + calib."""
    datasets_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "source_dir": str(source_dir),
        "datasets_dir": str(datasets_dir),
        "windows_rows": 0,
        "orders_rows": 0,
        "shadow_rows": 0,
        "candidate_rows": 0,
        "markout_rows": 0,
    }

    paper_frames: list[pd.DataFrame] = []
    for tag, db_p in _discover_sqlite_sources(source_dir, "paper.sqlite3"):
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
        try:
            df = pd.read_sql_query("SELECT * FROM paper_windows ORDER BY start_epoch ASC", conn)
        finally:
            conn.close()
        if not df.empty:
            df["source_service"] = tag
            paper_frames.append(df)

    windows_df = pd.DataFrame()
    if paper_frames:
        merged_w = pd.concat(paper_frames, ignore_index=True)
        w_sort = [
            c
            for c in ("start_epoch", "decision_ts", "evaluated_at", "updated_at")
            if c in merged_w.columns
        ]
        if w_sort:
            merged_w = merged_w.sort_values(w_sort)
        w_out_sort = [c for c in ("start_epoch", "symbol") if c in merged_w.columns]
        windows_df = (
            merged_w.drop_duplicates(subset=["slug"], keep="last")
            .sort_values(w_out_sort or ["slug"])
            .reset_index(drop=True)
        )

    shadow_df = _reconstruct_shadow_signals(windows_df)
    windows_df = normalize_window_up_probabilities(windows_df)

    outcomes = (
        windows_df.drop_duplicates("slug", keep="last").set_index("slug")["up_won"].to_dict()
        if not windows_df.empty and {"slug", "up_won"}.issubset(windows_df.columns)
        else {}
    )
    from ..training.forward_shadow import build_forward_candidate_frame

    candidate_records = _read_jsonl_records(source_dir, "candidate_scans.jsonl")
    markout_records = _read_jsonl_records(source_dir, "markouts.jsonl")
    candidate_df, forward_summary = build_forward_candidate_frame(
        candidate_records, markout_records, outcomes
    )
    forward_path = datasets_dir / "forward_shadow_summary.json"
    forward_path.write_text(
        json.dumps(forward_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary["forward_shadow_summary_path"] = str(forward_path)
    summary["forward_shadow"] = forward_summary
    if not candidate_df.empty:
        candidate_path = datasets_dir / "live_candidate_scans.parquet"
        tmp_candidate = candidate_path.with_suffix(".parquet.tmp")
        candidate_df.to_parquet(tmp_candidate, index=False)
        tmp_candidate.replace(candidate_path)
        summary["candidate_rows"] = int(len(candidate_df))
        summary["candidate_parquet"] = str(candidate_path)
    if markout_records:
        markout_df = pd.DataFrame(markout_records)
        if "live_execution" in markout_df:
            markout_df["live_execution"] = markout_df["live_execution"].map(
                lambda value: (
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(value, (dict, list))
                    else None
                )
            )
        markout_path = datasets_dir / "live_markouts.parquet"
        tmp_markout = markout_path.with_suffix(".parquet.tmp")
        markout_df.to_parquet(tmp_markout, index=False)
        tmp_markout.replace(markout_path)
        summary["markout_rows"] = int(len(markout_df))
        summary["markout_parquet"] = str(markout_path)

    shadow_slugs = set(shadow_df["slug"].astype(str)) if not shadow_df.empty else set()
    if not shadow_df.empty:
        sh_path = datasets_dir / "live_shadow_signals.parquet"
        tmp_sh = sh_path.with_suffix(".parquet.tmp")
        shadow_df.to_parquet(tmp_sh, index=False)
        tmp_sh.replace(sh_path)
        summary["shadow_rows"] = int(len(shadow_df))
        summary["shadow_parquet"] = str(sh_path)

    if not windows_df.empty:
        extra = pd.DataFrame([_extract_payload_features(v) for v in windows_df["payload_json"]])
        windows_out = pd.concat([windows_df.drop(columns=["payload_json"]), extra], axis=1)
        windows_out["is_shadow_signal"] = windows_out["slug"].astype(str).isin(shadow_slugs)
        win_path = datasets_dir / "live_windows.parquet"
        tmp = win_path.with_suffix(".parquet.tmp")
        windows_out.to_parquet(tmp, index=False)
        tmp.replace(win_path)
        summary["windows_rows"] = int(len(windows_out))
        summary["windows_parquet"] = str(win_path)

    order_frames: list[pd.DataFrame] = []
    for tag, db_p in _discover_sqlite_sources(source_dir, "live.sqlite3"):
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
        try:
            df = pd.read_sql_query("SELECT * FROM live_orders ORDER BY created_at ASC", conn)
        finally:
            conn.close()
        if not df.empty:
            df["source_service"] = tag
            order_frames.append(df)

    orders_df = pd.DataFrame()
    if order_frames:
        merged_o = pd.concat(order_frames, ignore_index=True)
        o_sort = [c for c in ("created_at", "updated_at") if c in merged_o.columns]
        if o_sort:
            merged_o = merged_o.sort_values(o_sort)
        o_out_sort = [c for c in ("created_at", "symbol") if c in merged_o.columns]
        orders_df = (
            merged_o.drop_duplicates(subset=["slug"], keep="last")
            .sort_values(o_out_sort or ["slug"])
            .reset_index(drop=True)
        )
        ord_path = datasets_dir / "live_orders.parquet"
        tmp = ord_path.with_suffix(".parquet.tmp")
        orders_df.to_parquet(tmp, index=False)
        tmp.replace(ord_path)
        summary["orders_rows"] = int(len(orders_df))
        summary["orders_parquet"] = str(ord_path)

    # Calibration & execution quality diagnostics
    calib: dict[str, Any] = {"exported_at_utc": _utc_stamp()}
    if not windows_df.empty:
        settled_w = windows_df[windows_df["up_won"].notna()].copy()
        calib["windows_total"] = int(len(windows_df))
        calib["windows_settled"] = int(len(settled_w))
        if not settled_w.empty:
            y = settled_w["up_won"].astype(float)
            p_m = settled_w["p_model"].astype(float)
            p_pr = settled_w["p_prior"].astype(float)
            calib["mean_up_rate"] = round(float(y.mean()), 4)
            calib["mean_p_model"] = round(float(p_m.mean()), 4)
            calib["mean_p_prior"] = round(float(p_pr.mean()), 4)
            calib["brier_prior"] = round(float(((y - p_pr) ** 2).mean()), 6)
            calib["brier_model"] = round(float(((y - p_m) ** 2).mean()), 6)

    if not orders_df.empty:
        filled = orders_df[orders_df["status"].isin(["filled", "partial"])].copy()
        settled_o = filled[filled["won"].notna()].copy()
        calib["orders_total"] = int(len(orders_df))
        calib["orders_filled"] = int(len(filled))
        calib["fill_rate"] = round(len(filled) / max(len(orders_df), 1), 4)
        calib["orders_settled"] = int(len(settled_o))
        if not settled_o.empty:
            wins = int(settled_o["won"].sum())
            spent = float(settled_o["filled_usdc"].fillna(0.0).sum())
            pnl = float(settled_o["realized_pnl_usdc"].fillna(0.0).sum())
            calib["live_wins"] = wins
            calib["live_losses"] = int(len(settled_o) - wins)
            calib["live_win_rate"] = round(wins / len(settled_o), 4)
            calib["live_pnl_usdc"] = round(pnl, 4)
            calib["live_roi"] = round(pnl / spent, 4) if spent > 0 else 0.0
        if not filled.empty and not windows_df.empty:
            joined = filled.merge(
                windows_df[["slug", "ask_price", "p_model", "expected_ev"]],
                on="slug",
                how="left",
            )
            valid = joined[joined["ask_price"].notna() & joined["avg_fill_price"].notna()]
            if not valid.empty:
                slip = valid["avg_fill_price"].astype(float) - valid["ask_price"].astype(float)
                calib["avg_fill_slippage_px"] = round(float(slip.mean()), 5)
                calib["max_fill_slippage_px"] = round(float(slip.max()), 5)

    if not shadow_df.empty:
        sh_set = shadow_df[shadow_df["won"].notna()].copy()
        sh_wins = int(sh_set["won"].sum()) if not sh_set.empty else 0
        sh_n = int(len(sh_set))
        sh_stake = float(sh_set["stake_usdc"].fillna(0.0).sum()) if sh_n else 0.0
        sh_pnl = float(sh_set["hypo_pnl_usdc"].fillna(0.0).sum()) if sh_n else 0.0
        by_src: dict[str, dict[str, Any]] = {}
        for src, grp in shadow_df.groupby("shadow_source"):
            gs = grp[grp["won"].notna()]
            gw = int(gs["won"].sum()) if not gs.empty else 0
            gn = int(len(gs))
            gp = float(gs["hypo_pnl_usdc"].fillna(0.0).sum()) if gn else 0.0
            by_src[str(src)] = {
                "captured": int(len(grp)),
                "settled": gn,
                "wins": gw,
                "losses": max(gn - gw, 0),
                "win_rate": round(gw / gn, 4) if gn else None,
                "hypo_pnl_usdc": round(gp, 4),
            }
        calib["shadow_signals"] = {
            "captured": int(len(shadow_df)),
            "settled": sh_n,
            "wins": sh_wins,
            "losses": max(sh_n - sh_wins, 0),
            "win_rate": round(sh_wins / sh_n, 4) if sh_n else None,
            "hypo_stake_usdc": round(sh_stake, 4),
            "hypo_pnl_usdc": round(sh_pnl, 4),
            "hypo_roi": round(sh_pnl / sh_stake, 4) if sh_stake > 0 else 0.0,
            "by_source": by_src,
        }

    calib["forward_shadow"] = forward_summary
    calib_path = datasets_dir / "live_calibration_summary.json"
    calib_path.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["calibration_path"] = str(calib_path)
    summary["calibration"] = calib
    return summary
