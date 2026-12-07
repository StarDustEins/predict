"""Server status check, multi-endpoint network latency benchmark, and environment assessment.

Zero external runtime dependencies beyond Python stdlib + existing project packages so
it runs cleanly on both lightweight headless Linux trading VMs and developer laptops.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import resource
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class SystemdStatus:
    """Health snapshot of a systemd unit (when running on Linux with systemd)."""

    available: bool
    unit: str
    active_state: str = "unavailable"
    sub_state: str = "unavailable"
    main_pid: int = 0
    n_restarts: int = 0
    memory_mb: float | None = None
    memory_high_mb: float | None = None
    memory_max_mb: float | None = None
    limit_nofile_soft: int | None = None
    environment_file: str | None = None
    recent_error_count: int = 0


@dataclass(frozen=True, slots=True)
class ServerHealthReport:
    """Local host resource, SQLite ledger, checkpoint, and systemd service health."""

    timestamp_utc: str
    hostname: str
    platform_summary: str
    cpu_count: int
    load_avg: tuple[float, float, float] | None
    ram_total_mb: float | None
    ram_avail_mb: float | None
    ram_used_pct: float | None
    disk_path: str
    disk_total_gb: float
    disk_free_gb: float
    disk_used_pct: float
    nofile_soft: int
    nofile_hard: int
    db_path: str | None
    db_exists: bool
    db_size_mb: float
    db_wal_size_mb: float
    db_journal_mode: str | None
    db_integrity_ok: bool | None
    open_checkpoints: int
    systemd: SystemdStatus

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EndpointLatency:
    """Multi-sample TCP/TLS/HTTP latency statistics for one trading endpoint."""

    name: str
    url: str
    samples: int
    successes: int
    tcp_p50_ms: float | None
    tls_p50_ms: float | None
    ttfb_min_ms: float | None
    ttfb_p50_ms: float | None
    ttfb_p95_ms: float | None
    ttfb_max_ms: float | None
    jitter_ms: float | None
    http_status: int | None
    clock_skew_ms: float | None = None
    error: str | None = None

    @property
    def ok_rate(self) -> float:
        return (self.successes / self.samples) if self.samples > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ok_rate"] = round(self.ok_rate, 4)
        return d


@dataclass(frozen=True, slots=True)
class NetworkLatencyReport:
    """Aggregated latency benchmark across Polymarket, Binance, and Telegram endpoints."""

    timestamp_utc: str
    proxy_url: str | None
    endpoints: list[EndpointLatency] = field(default_factory=list)
    clock_skew_ms: float | None = None
    clock_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "proxy_url": self.proxy_url,
            "clock_skew_ms": self.clock_skew_ms,
            "clock_source": self.clock_source,
            "endpoints": [e.to_dict() for e in self.endpoints],
        }


@dataclass(frozen=True, slots=True)
class CheckItem:
    """One discrete environment readiness check."""

    category: str
    name: str
    status: Literal["PASS", "WARN", "FAIL"]
    detail: str
    weight: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EnvironmentAuditReport:
    """Complete trading environment readiness score, grade, and pass/warn/fail items."""

    timestamp_utc: str
    score: int
    grade: Literal["A", "B", "C", "FAIL"]
    passed: int
    warnings: int
    failures: int
    checks: list[CheckItem] = field(default_factory=list)
    server: ServerHealthReport | None = None
    latency: NetworkLatencyReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "score": self.score,
            "grade": self.grade,
            "passed": self.passed,
            "warnings": self.warnings,
            "failures": self.failures,
            "checks": [c.to_dict() for c in self.checks],
            "server": self.server.to_dict() if self.server else None,
            "latency": self.latency.to_dict() if self.latency else None,
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _read_ram_mb() -> tuple[float | None, float | None, float | None]:
    """Read (total_mb, avail_mb, used_pct) cleanly on Linux or macOS without psutil."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: dict[str, float] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    vals[parts[0][:-1]] = float(parts[1]) / 1024.0
                except ValueError:
                    pass
        tot = vals.get("MemTotal")
        avail = vals.get("MemAvailable") or vals.get("MemFree")
        if tot and avail is not None:
            used_pct = max(0.0, min(100.0, (tot - avail) / tot * 100.0))
            return (round(tot, 1), round(avail, 1), round(used_pct, 1))

    if sys.platform == "darwin":
        try:
            tot_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            )
            tot_mb = tot_bytes / (1024.0 * 1024.0)
            vm_out = subprocess.check_output(["vm_stat"], text=True)
            page_sz = 16384
            free_pages = 0
            for line in vm_out.splitlines():
                if "page size of" in line:
                    tokens = [t for t in line.split() if t.isdigit()]
                    if tokens:
                        page_sz = int(tokens[0])
                elif line.startswith(("Pages free:", "Pages inactive:", "Pages speculative:")):
                    num = line.split(":")[1].strip().rstrip(".")
                    if num.isdigit():
                        free_pages += int(num)
            avail_mb = (free_pages * page_sz) / (1024.0 * 1024.0)
            used_pct = max(0.0, min(100.0, (tot_mb - avail_mb) / tot_mb * 100.0))
            return (round(tot_mb, 1), round(avail_mb, 1), round(used_pct, 1))
        except Exception:
            return (None, None, None)
    return (None, None, None)


def _probe_systemd(unit: str) -> SystemdStatus:
    """Query systemd status + recent error count safely (graceful no-op on macOS)."""
    if shutil.which("systemctl") is None:
        return SystemdStatus(available=False, unit=unit)
    try:
        out = subprocess.check_output(
            [
                "systemctl",
                "show",
                unit,
                "-p",
                "ActiveState",
                "-p",
                "SubState",
                "-p",
                "MainPID",
                "-p",
                "NRestarts",
                "-p",
                "MemoryCurrent",
                "-p",
                "MemoryHigh",
                "-p",
                "MemoryMax",
                "-p",
                "LimitNOFILESoft",
                "-p",
                "EnvironmentFiles",
                "--no-pager",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except Exception:
        return SystemdStatus(available=False, unit=unit)

    kv: dict[str, str] = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    pid = int(kv.get("MainPID", "0") or 0)
    restarts = int(kv.get("NRestarts", "0") or 0)
    def _parse_mem_mb(raw: str) -> float | None:
        if raw.isdigit():
            val = int(raw)
            if 0 < val < (1 << 60):
                return round(val / (1024.0 * 1024.0), 1)
        return None

    mem_mb = _parse_mem_mb(kv.get("MemoryCurrent", ""))
    mem_high_mb = _parse_mem_mb(kv.get("MemoryHigh", ""))
    mem_max_mb = _parse_mem_mb(kv.get("MemoryMax", ""))
    nofile_raw = kv.get("LimitNOFILESoft", "")
    nofile_soft = int(nofile_raw) if nofile_raw.isdigit() else None
    env_files_raw = kv.get("EnvironmentFiles", "").strip()
    env_file: str | None = None
    if env_files_raw:
        first_tok = env_files_raw.split()[0].lstrip("-")
        if first_tok.startswith("/"):
            env_file = first_tok

    err_count = 0
    if pid > 0 and shutil.which("journalctl") is not None:
        try:
            j_out = subprocess.check_output(
                ["journalctl", f"_PID={pid}", "--since", "1 hour ago", "--no-pager"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
            err_count = sum(
                1 for line in j_out.splitlines() if ("ERROR" in line or "Traceback" in line)
            )
        except Exception:
            err_count = 0

    return SystemdStatus(
        available=True,
        unit=unit,
        active_state=kv.get("ActiveState", "unknown"),
        sub_state=kv.get("SubState", "unknown"),
        main_pid=pid,
        n_restarts=restarts,
        memory_mb=mem_mb,
        memory_high_mb=mem_high_mb,
        memory_max_mb=mem_max_mb,
        limit_nofile_soft=nofile_soft,
        environment_file=env_file,
        recent_error_count=err_count,
    )


def collect_server_health(
    *,
    db_path: str | Path | None = None,
    service_name: str = "poly-mm.service",
) -> ServerHealthReport:
    """Collect host CPU/RAM/Disk/FD/SQLite/checkpoint/systemd health metrics."""
    now_utc = datetime.now(UTC).isoformat()
    cpu_cnt = os.cpu_count() or 1
    load_avg: tuple[float, float, float] | None = None
    if hasattr(os, "getloadavg"):
        try:
            la = os.getloadavg()
            load_avg = (round(la[0], 2), round(la[1], 2), round(la[2], 2))
        except OSError:
            load_avg = None

    ram_tot, ram_avail, ram_pct = _read_ram_mb()

    db_p = Path(db_path) if db_path is not None else None
    disk_target = db_p.parent if (db_p is not None and db_p.parent.exists()) else Path.cwd()
    du = shutil.disk_usage(disk_target)
    disk_tot_gb = round(du.total / (1024.0**3), 2)
    disk_free_gb = round(du.free / (1024.0**3), 2)
    disk_used_pct = round((du.used / du.total) * 100.0, 1) if du.total > 0 else 0.0

    try:
        nofile_soft, nofile_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except Exception:
        nofile_soft, nofile_hard = (0, 0)

    db_exists = bool(db_p is not None and db_p.exists())
    db_size_mb = round(db_p.stat().st_size / (1024.0 * 1024.0), 2) if db_exists and db_p else 0.0
    wal_p = Path(f"{db_p}-wal") if db_p is not None else None
    db_wal_mb = (
        round(wal_p.stat().st_size / (1024.0 * 1024.0), 2)
        if wal_p is not None and wal_p.exists()
        else 0.0
    )
    journal_mode: str | None = None
    integrity_ok: bool | None = None
    open_ckpts = 0
    if db_exists and db_p is not None:
        conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=5.0)
        try:
            jm = conn.execute("PRAGMA journal_mode").fetchone()
            journal_mode = str(jm[0]) if jm else None
            qc = conn.execute("PRAGMA quick_check").fetchone()
            integrity_ok = bool(qc and str(qc[0]).lower() == "ok")
            tbl = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name='open_positions_checkpoint'"
            ).fetchone()
            if tbl is not None:
                row = conn.execute("SELECT COUNT(*) FROM open_positions_checkpoint").fetchone()
                open_ckpts = int(row[0]) if row else 0
        finally:
            conn.close()

    return ServerHealthReport(
        timestamp_utc=now_utc,
        hostname=socket.gethostname(),
        platform_summary=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_count=cpu_cnt,
        load_avg=load_avg,
        ram_total_mb=ram_tot,
        ram_avail_mb=ram_avail,
        ram_used_pct=ram_pct,
        disk_path=str(disk_target),
        disk_total_gb=disk_tot_gb,
        disk_free_gb=disk_free_gb,
        disk_used_pct=disk_used_pct,
        nofile_soft=int(nofile_soft),
        nofile_hard=int(nofile_hard),
        db_path=str(db_p) if db_p is not None else None,
        db_exists=db_exists,
        db_size_mb=db_size_mb,
        db_wal_size_mb=db_wal_mb,
        db_journal_mode=journal_mode,
        db_integrity_ok=integrity_ok,
        open_checkpoints=open_ckpts,
        systemd=_probe_systemd(service_name),
    )


DEFAULT_LATENCY_TARGETS: tuple[tuple[str, str], ...] = (
    ("Polymarket CLOB /time", "https://clob.polymarket.com/time"),
    ("Polymarket CLOB /ok", "https://clob.polymarket.com/ok"),
    ("Polymarket Gamma API", "https://gamma-api.polymarket.com/markets?limit=1"),
    ("Polymarket CLOB WS", "wss://ws-subscriptions-clob.polymarket.com/ws/market"),
    ("Binance Spot /time", "https://api.binance.com/api/v3/time"),
    ("Telegram Bot API", "https://api.telegram.org"),
)


def _probe_single_endpoint(
    name: str,
    url: str,
    *,
    samples: int,
    timeout_sec: float,
    proxy_url: str | None,
) -> EndpointLatency:
    parsed = urllib.parse.urlparse(url)
    is_ws = parsed.scheme in ("ws", "wss")
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme in ("https", "wss") else 80)

    tcp_vals: list[float] = []
    tls_vals: list[float] = []
    ttfb_vals: list[float] = []
    last_status: int | None = None
    last_err: str | None = None
    clock_skew_ms: float | None = None

    ssl_ctx = ssl.create_default_context()
    opener = (
        urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
        if proxy_url
        else urllib.request.build_opener()
    )

    for _ in range(max(1, samples)):
        try:
            # Direct TCP + TLS timing when no proxy is set (or for WS endpoints)
            if not proxy_url or is_ws:
                t0 = time.perf_counter()
                raw_sock = socket.create_connection((host, port), timeout=timeout_sec)
                t_tcp = time.perf_counter()
                tcp_ms = (t_tcp - t0) * 1000.0
                if parsed.scheme in ("https", "wss"):
                    with ssl_ctx.wrap_socket(raw_sock, server_hostname=host):
                        t_tls = time.perf_counter()
                        tls_ms = (t_tls - t_tcp) * 1000.0
                        tcp_vals.append(tcp_ms)
                        tls_vals.append(tls_ms)
                        if is_ws:
                            ttfb_vals.append(tcp_ms + tls_ms)
                            last_status = 101
                            continue
                else:
                    raw_sock.close()
                    tcp_vals.append(tcp_ms)
                    if is_ws:
                        ttfb_vals.append(tcp_ms)
                        last_status = 101
                        continue

            # HTTP TTFB timing + optional server clock skew extraction
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "poly-mm-ops-audit/1.0", "Connection": "close"},
            )
            t_req = time.perf_counter()
            t_wall_mid_start = time.time()
            try:
                with opener.open(req, timeout=timeout_sec) as resp:
                    body = resp.read(2048)
                    t_done = time.perf_counter()
                    t_wall_mid = 0.5 * (t_wall_mid_start + time.time())
                    ttfb_vals.append((t_done - t_req) * 1000.0)
                    last_status = int(getattr(resp, "status", 200))
                    # Parse exact server epoch time for clock skew check
                    if url.endswith("/time") or url.endswith("/api/v3/time"):
                        try:
                            text = body.decode("utf-8", errors="ignore").strip()
                            if text.isdigit():
                                srv_sec = float(text)
                                clock_skew_ms = round((t_wall_mid - srv_sec) * 1000.0, 1)
                            else:
                                data = json.loads(text)
                                if isinstance(data, dict) and "serverTime" in data:
                                    srv_sec = float(data["serverTime"]) / 1000.0
                                    clock_skew_ms = round((t_wall_mid - srv_sec) * 1000.0, 1)
                        except Exception:
                            pass
            except urllib.error.HTTPError as he:
                # 404/401 on Telegram root still proves valid TLS+HTTP reachability
                t_done = time.perf_counter()
                if "api.telegram.org" in host and he.code in (401, 404):
                    ttfb_vals.append((t_done - t_req) * 1000.0)
                    last_status = int(he.code)
                else:
                    last_status = int(he.code)
                    last_err = f"HTTP {he.code}"
        except Exception as exc:
            last_err = str(exc)[:120]

    jitter = (
        round(_percentile(ttfb_vals, 95) - _percentile(ttfb_vals, 50), 2)
        if len(ttfb_vals) >= 2
        else (0.0 if ttfb_vals else None)
    )
    return EndpointLatency(
        name=name,
        url=url,
        samples=samples,
        successes=len(ttfb_vals),
        tcp_p50_ms=round(_percentile(tcp_vals, 50), 2) if tcp_vals else None,
        tls_p50_ms=round(_percentile(tls_vals, 50), 2) if tls_vals else None,
        ttfb_min_ms=round(min(ttfb_vals), 2) if ttfb_vals else None,
        ttfb_p50_ms=round(_percentile(ttfb_vals, 50), 2) if ttfb_vals else None,
        ttfb_p95_ms=round(_percentile(ttfb_vals, 95), 2) if ttfb_vals else None,
        ttfb_max_ms=round(max(ttfb_vals), 2) if ttfb_vals else None,
        jitter_ms=jitter,
        http_status=last_status,
        clock_skew_ms=clock_skew_ms,
        error=last_err if not ttfb_vals else None,
    )


def run_network_latency_suite(
    *,
    samples: int = 5,
    timeout_sec: float = 5.0,
    proxy_url: str | None = None,
    targets: tuple[tuple[str, str], ...] = DEFAULT_LATENCY_TARGETS,
) -> NetworkLatencyReport:
    """Measure real TCP/TLS/HTTP/WS latency and server clock skew across trading endpoints."""
    results: list[EndpointLatency] = []
    best_skew: float | None = None
    skew_source: str | None = None
    for name, url in targets:
        ep = _probe_single_endpoint(
            name,
            url,
            samples=samples,
            timeout_sec=timeout_sec,
            proxy_url=proxy_url,
        )
        results.append(ep)
        if ep.clock_skew_ms is not None and (
            best_skew is None or "Binance" in name
        ):
            best_skew = ep.clock_skew_ms
            skew_source = name

    return NetworkLatencyReport(
        timestamp_utc=datetime.now(UTC).isoformat(),
        proxy_url=proxy_url,
        endpoints=results,
        clock_skew_ms=best_skew,
        clock_source=skew_source,
    )


def evaluate_environment(
    *,
    manifest_path: str | Path | None = None,
    db_path: str | Path | None = None,
    service_name: str = "poly-mm.service",
    latency_report: NetworkLatencyReport | None = None,
    include_latency: bool = True,
    latency_samples: int = 3,
    proxy_url: str | None = None,
) -> EnvironmentAuditReport:
    """Evaluate complete production trading readiness (0-100 score + A/B/C/FAIL grade)."""
    from poly_mm.node import LiveCredentials
    from poly_mm.service import load_service_manifest

    checks: list[CheckItem] = []

    # 1. Runtime & NautilusTrader version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    try:
        nt_ver = importlib.metadata.version("nautilus-trader")
        checks.append(
            CheckItem(
                "Runtime",
                "Python & NautilusTrader",
                "PASS",
                f"Python {py_ver} | nautilus_trader {nt_ver}",
                weight=10,
            )
        )
    except importlib.metadata.PackageNotFoundError:
        checks.append(
            CheckItem(
                "Runtime",
                "Python & NautilusTrader",
                "FAIL",
                f"Python {py_ver} | nautilus-trader not installed",
                weight=15,
            )
        )

    # 2. Manifest & Portfolio Risk integrity
    eff_db = Path(db_path) if db_path is not None else None
    if manifest_path is not None and Path(manifest_path).exists():
        try:
            loaded = load_service_manifest(manifest_path)
            if eff_db is None:
                eff_db = Path(loaded.db_path)
            n_live = sum(
                1 for s in loaded.enabled_strategies if (s.mode or loaded.mode) == "live"
            )
            n_paper = len(loaded.enabled_strategies) - n_live
            risk_on = loaded.portfolio_risk.enabled
            checks.append(
                CheckItem(
                    "Config",
                    "ServiceManifest & Risk Engine",
                    "PASS" if risk_on else "WARN",
                    f"{n_live} live + {n_paper} paper | "
                    f"portfolio_risk={'ON' if risk_on else 'OFF'}",
                    weight=10,
                )
            )
        except Exception as exc:
            checks.append(
                CheckItem("Config", "ServiceManifest", "FAIL", str(exc)[:100], weight=15)
            )

    # 3. Server Health (probe first so systemd EnvironmentFile & LimitNOFILE are available)
    srv = collect_server_health(db_path=eff_db, service_name=service_name)

    # 4. Live credentials (masked key-presence check only — never exposes secret values)
    creds = LiveCredentials.from_env()
    missing = creds.missing_live_fields()
    if not missing:
        checks.append(
            CheckItem(
                "Credentials",
                "Polymarket API & Signer Env",
                "PASS",
                "All required live credentials present in environment",
                weight=10,
            )
        )
    elif srv.systemd.available and srv.systemd.environment_file:
        env_p = Path(srv.systemd.environment_file)
        if env_p.exists() and srv.systemd.active_state == "active":
            checks.append(
                CheckItem(
                    "Credentials",
                    "Polymarket API & Signer Env",
                    "PASS",
                    f"Loaded via systemd EnvironmentFile ({env_p}) on active service",
                    weight=10,
                )
            )
        else:
            checks.append(
                CheckItem(
                    "Credentials",
                    "Polymarket API & Signer Env",
                    "WARN",
                    f"EnvironmentFile={env_p} configured; missing in current shell",
                    weight=5,
                )
            )
    else:
        checks.append(
            CheckItem(
                "Credentials",
                "Polymarket API & Signer Env",
                "WARN",
                f"Missing in shell env: {', '.join(missing)} "
                "(OK if loaded via systemd EnvironmentFile)",
                weight=5,
            )
        )

    load_ratio = (srv.load_avg[0] / max(1, srv.cpu_count)) if srv.load_avg else 0.0
    checks.append(
        CheckItem(
            "Server",
            "CPU Load",
            "PASS" if load_ratio < 0.75 else ("WARN" if load_ratio < 1.25 else "FAIL"),
            f"{srv.cpu_count} vCPU | load1m={srv.load_avg[0] if srv.load_avg else 'n/a'} "
            f"({load_ratio:.2f}/core)",
            weight=10,
        )
    )
    if srv.ram_used_pct is not None:
        ram_st: Literal["PASS", "WARN", "FAIL"] = (
            "PASS" if srv.ram_used_pct < 80.0 else ("WARN" if srv.ram_used_pct < 92.0 else "FAIL")
        )
        checks.append(
            CheckItem(
                "Server",
                "Memory Headroom",
                ram_st,
                f"avail={srv.ram_avail_mb:.0f}MB / {srv.ram_total_mb:.0f}MB "
                f"({srv.ram_used_pct:.1f}% used)",
                weight=10,
            )
        )
    disk_st: Literal["PASS", "WARN", "FAIL"] = (
        "PASS" if srv.disk_used_pct < 80.0 else ("WARN" if srv.disk_used_pct < 92.0 else "FAIL")
    )
    checks.append(
        CheckItem(
            "Server",
            "Disk Space",
            disk_st,
            f"free={srv.disk_free_gb:.1f}GB / {srv.disk_total_gb:.1f}GB "
            f"({srv.disk_used_pct:.1f}% used)",
            weight=10,
        )
    )
    eff_nofile = (
        srv.systemd.limit_nofile_soft
        if (srv.systemd.available and srv.systemd.limit_nofile_soft is not None)
        else srv.nofile_soft
    )
    nofile_src = (
        "systemd LimitNOFILE"
        if (srv.systemd.available and srv.systemd.limit_nofile_soft is not None)
        else "shell ulimit -n"
    )
    checks.append(
        CheckItem(
            "Server",
            f"Open File Descriptors ({nofile_src})",
            "PASS" if eff_nofile >= 4096 else ("WARN" if eff_nofile >= 1024 else "FAIL"),
            f"soft={eff_nofile}, hard={srv.nofile_hard}",
            weight=5,
        )
    )

    # 5. SQLite WAL & integrity
    if srv.db_exists:
        wal_ok = (srv.db_journal_mode or "").lower() == "wal" and bool(srv.db_integrity_ok)
        checks.append(
            CheckItem(
                "Storage",
                "SQLite WAL & Integrity",
                "PASS" if wal_ok else "FAIL",
                f"size={srv.db_size_mb:.2f}MB wal={srv.db_wal_size_mb:.2f}MB "
                f"mode={srv.db_journal_mode} quick_check={'ok' if srv.db_integrity_ok else 'FAIL'} "
                f"checkpoints={srv.open_checkpoints}",
                weight=10,
            )
        )

    # 6. Systemd health (if Linux systemd available)
    if srv.systemd.available:
        sd = srv.systemd
        mem_tight = bool(
            sd.memory_mb is not None
            and sd.memory_high_mb is not None
            and sd.memory_high_mb > 0
            and sd.memory_mb >= 0.80 * sd.memory_high_mb
        )
        sd_ok = sd.active_state == "active" and sd.recent_error_count == 0 and not mem_tight
        mem_tag = (
            f"rss={sd.memory_mb}MB/{sd.memory_high_mb:.0f}M(hi)/{sd.memory_max_mb:.0f}M(max)"
            if (sd.memory_mb is not None and sd.memory_high_mb and sd.memory_max_mb)
            else f"rss={sd.memory_mb}MB"
        )
        checks.append(
            CheckItem(
                "Service",
                f"systemd {sd.unit}",
                "PASS" if sd_ok else ("WARN" if sd.active_state == "active" else "FAIL"),
                f"state={sd.active_state} pid={sd.main_pid} restarts={sd.n_restarts} "
                f"{mem_tag} err_1h={sd.recent_error_count}",
                weight=10,
            )
        )

    # 7. Network latency & clock skew
    lat = latency_report
    if lat is None and include_latency:
        lat = run_network_latency_suite(
            samples=latency_samples,
            proxy_url=proxy_url or creds.polymarket_proxy_url,
        )
    if lat is not None:
        clob = next((e for e in lat.endpoints if "CLOB /time" in e.name), None)
        if clob is not None:
            if clob.successes == 0:
                checks.append(
                    CheckItem(
                        "Network",
                        "Polymarket CLOB Latency",
                        "FAIL",
                        f"Unreachable ({clob.error})",
                        weight=15,
                    )
                )
            else:
                p50 = clob.ttfb_p50_ms or 999.0
                st: Literal["PASS", "WARN", "FAIL"] = (
                    "PASS" if p50 <= 120.0 else ("WARN" if p50 <= 300.0 else "FAIL")
                )
                checks.append(
                    CheckItem(
                        "Network",
                        "Polymarket CLOB Latency",
                        st,
                        f"p50={p50:.1f}ms p95={clob.ttfb_p95_ms:.1f}ms "
                        f"jitter={clob.jitter_ms:.1f}ms",
                        weight=15,
                    )
                )

        bnc = next((e for e in lat.endpoints if "Binance" in e.name), None)
        if bnc is not None:
            if bnc.successes == 0:
                checks.append(
                    CheckItem(
                        "Network",
                        "Binance Spot Feed Latency",
                        "WARN",
                        f"Unreachable/geoblocked ({bnc.error}); pure-poly unaffected",
                        weight=10,
                    )
                )
            else:
                p50 = bnc.ttfb_p50_ms or 999.0
                checks.append(
                    CheckItem(
                        "Network",
                        "Binance Spot Feed Latency",
                        "PASS" if p50 <= 150.0 else "WARN",
                        f"p50={p50:.1f}ms p95={bnc.ttfb_p95_ms:.1f}ms",
                        weight=10,
                    )
                )

        if lat.clock_skew_ms is not None:
            abs_skew = abs(lat.clock_skew_ms)
            checks.append(
                CheckItem(
                    "Clock",
                    f"NTP Clock Skew ({lat.clock_source})",
                    "PASS" if abs_skew <= 250.0 else ("WARN" if abs_skew <= 1000.0 else "FAIL"),
                    f"skew={lat.clock_skew_ms:+.1f}ms",
                    weight=10,
                )
            )

    # Compute weighted 0..100 readiness score & grade
    total_w = sum(c.weight for c in checks) or 1
    earned = sum(
        c.weight if c.status == "PASS" else (c.weight * 0.5 if c.status == "WARN" else 0.0)
        for c in checks
    )
    score = int(round((earned / total_w) * 100.0))
    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_warn = sum(1 for c in checks if c.status == "WARN")
    n_fail = sum(1 for c in checks if c.status == "FAIL")

    if n_fail > 0 or score < 60:
        grade: Literal["A", "B", "C", "FAIL"] = "FAIL"
    elif score >= 90 and n_warn <= 1:
        grade = "A"
    elif score >= 75:
        grade = "B"
    else:
        grade = "C"

    return EnvironmentAuditReport(
        timestamp_utc=datetime.now(UTC).isoformat(),
        score=score,
        grade=grade,
        passed=n_pass,
        warnings=n_warn,
        failures=n_fail,
        checks=checks,
        server=srv,
        latency=lat,
    )
