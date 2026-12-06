#!/usr/bin/env python3
"""End-to-end Polymarket + Binance Latency Diagnostic & Server Pre-Flight Benchmark.

Decomposes trading latency into 6 independent layers so you can pinpoint whether
high order/cancel RTT comes from:
  0. Host / CPU / Hypervisor steal / asyncio event-loop jitter / clock skew
  1. Pure network distance & routing (DNS + TCP SYN-ACK + TLS + Cloudflare PoP)
  2. Polymarket CLOB origin processing (keep-alive /time vs /book vs fresh conn)
  3. WebSocket feed freshness & ping/pong RTT (Binance Spot WS + Polymarket CLOB WS)
  4. Authenticated CLOB API & real safe Post-Only order/cancel RTT (bypassing app)
  5. Application / NautilusTrader overhead (comparing live DB order_events vs raw API)

Standalone design:
  - Copy this single file to ANY fresh Linux/macOS server and run:
      python3 latency_probe.py
    Layers 0, 1, 2, 4a (L2 auth GET), and 5 (SQLite DB audit) use Python stdlib ONLY.
  - Inside the poly-mm `.venv`, Layers 3 (WebSocket) and 4b (--order-probe real
    far-OTM 0.01 Post-Only submit+cancel via `polymarket.SecureClient`) activate
    automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import http.client
import json
import math
import os
import platform
import socket
import sqlite3
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Optional extras (auto-detected when running inside poly-mm venv)
try:
    import websockets  # type: ignore[import-not-found]
except ImportError:
    websockets = None

try:
    import polymarket as _pm_sdk  # type: ignore[import-not-found]
except ImportError:
    _pm_sdk = None


ENDPOINTS: list[tuple[str, str, int, str]] = [
    ("Polymarket CLOB REST", "clob.polymarket.com", 443, "/time"),
    ("Polymarket CLOB WS", "ws-subscriptions-clob.polymarket.com", 443, "/"),
    ("Polymarket Gamma API", "gamma-api.polymarket.com", 443, "/markets?limit=1"),
    ("Polymarket Data API", "data-api.polymarket.com", 443, "/"),
    ("Binance Spot REST", "api.binance.com", 443, "/api/v3/time"),
    ("Binance Spot WS", "stream.binance.com", 9443, "/"),
]


@dataclass
class Stats:
    n: int = 0
    min_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    max_ms: float | None = None
    mean_ms: float | None = None
    errors: int = 0

    @classmethod
    def from_samples(cls, samples: list[float], *, errors: int = 0) -> Stats:
        if not samples:
            return cls(n=0, errors=errors)
        xs = sorted(samples)
        return cls(
            n=len(xs),
            min_ms=round(xs[0], 2),
            p50_ms=round(_percentile(xs, 50.0), 2),
            p95_ms=round(_percentile(xs, 95.0), 2),
            max_ms=round(xs[-1], 2),
            mean_ms=round(statistics.fmean(xs), 2),
            errors=errors,
        )

    def fmt(self) -> str:
        if self.n == 0:
            return f"n=0 (err={self.errors})"
        err_s = f" err={self.errors}" if self.errors else ""
        return (
            f"p50={self.p50_ms:.1f}ms | p95={self.p95_ms:.1f}ms | "
            f"min={self.min_ms:.1f}ms | max={self.max_ms:.1f}ms (n={self.n}{err_s})"
        )


@dataclass
class EndpointProbeResult:
    label: str
    host: str
    port: int
    resolved_ips: list[str] = field(default_factory=list)
    dns_ms: float | None = None
    tcp: Stats = field(default_factory=Stats)
    tls_handshake: Stats = field(default_factory=Stats)
    http_fresh: Stats = field(default_factory=Stats)
    http_keepalive: Stats = field(default_factory=Stats)
    cf_ray: str | None = None
    cf_pop: str | None = None
    server_header: str | None = None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def _load_env_file(path: str | None) -> dict[str, str]:
    env = dict(os.environ)
    if not path:
        return env
    p = Path(path)
    if not p.is_file():
        return env
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            env[k] = v
    return env


def _redact_proxy(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urllib.parse.urlsplit(url)
    if parsed.password or parsed.username:
        netloc = f"***@{parsed.hostname}"
        if parsed.port:
            netloc += f":{parsed.port}"
        return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    return url


# ---------------------------------------------------------------------------
# Layer 0: Host, CPU Steal, Event-Loop Jitter, Cloud Meta, Clock Skew
# ---------------------------------------------------------------------------


def _read_proc_stat() -> tuple[int, int, int] | None:
    """Return ``(total_jiffies, steal_jiffies, iowait_jiffies)`` on Linux."""
    stat_path = Path("/proc/stat")
    if not stat_path.is_file():
        return None
    try:
        first = stat_path.read_text(encoding="utf-8").splitlines()[0]
        parts = [int(x) for x in first.split()[1:]]
        total = sum(parts)
        iowait = parts[4] if len(parts) > 4 else 0
        steal = parts[7] if len(parts) > 7 else 0
        return total, steal, iowait
    except Exception:
        return None


def _measure_cpu_steal(window_sec: float = 1.0) -> dict[str, Any]:
    s0 = _read_proc_stat()
    if s0 is None:
        return {"supported": False}
    time.sleep(window_sec)
    s1 = _read_proc_stat()
    if s1 is None:
        return {"supported": False}
    dt = max(1, s1[0] - s0[0])
    steal_pct = round((s1[1] - s0[1]) * 100.0 / dt, 2)
    iowait_pct = round((s1[2] - s0[2]) * 100.0 / dt, 2)
    return {"supported": True, "steal_pct": steal_pct, "iowait_pct": iowait_pct}


async def _measure_event_loop_jitter(samples: int = 80, sleep_ms: float = 10.0) -> Stats:
    jitters: list[float] = []
    target_sec = sleep_ms / 1000.0
    for _ in range(samples):
        t0 = time.perf_counter()
        await asyncio.sleep(target_sec)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        jitters.append(max(0.0, elapsed_ms - sleep_ms))
    return Stats.from_samples(jitters)


def _fetch_text(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 2.5,
) -> str | None:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="ignore").strip()
    except Exception:
        return None


def _detect_cloud_and_geo() -> dict[str, Any]:
    info: dict[str, Any] = {}
    gcp_zone = _fetch_text(
        "http://metadata.google.internal/computeMetadata/v1/instance/zone",
        headers={"Metadata-Flavor": "Google"},
        timeout=1.0,
    )
    if gcp_zone:
        info["cloud"] = "GCP"
        info["zone"] = gcp_zone.rsplit("/", 1)[-1]
        mtype = _fetch_text(
            "http://metadata.google.internal/computeMetadata/v1/instance/machine-type",
            headers={"Metadata-Flavor": "Google"},
            timeout=1.0,
        )
        if mtype:
            info["machine_type"] = mtype.rsplit("/", 1)[-1]
    else:
        aws_az = _fetch_text(
            "http://169.254.169.254/latest/meta-data/placement/availability-zone",
            timeout=0.8,
        )
        if aws_az:
            info["cloud"] = "AWS"
            info["zone"] = aws_az

    raw_geo = _fetch_text("https://ipinfo.io/json", timeout=3.0)
    if raw_geo:
        try:
            g = json.loads(raw_geo)
            info["public_ip"] = g.get("ip")
            info["city"] = g.get("city")
            info["region"] = g.get("region")
            info["country"] = g.get("country")
            info["org"] = g.get("org")
        except Exception:
            pass
    return info


def _measure_clock_skew() -> dict[str, Any]:
    out: dict[str, Any] = {}
    # Binance server time (ms precision)
    try:
        t0 = time.time()
        raw = _fetch_text("https://api.binance.com/api/v3/time", timeout=3.0)
        t1 = time.time()
        if raw:
            srv_ms = float(json.loads(raw)["serverTime"])
            local_mid_ms = ((t0 + t1) / 2.0) * 1000.0
            out["binance_offset_ms"] = round(local_mid_ms - srv_ms, 1)
            out["binance_time_rtt_ms"] = round((t1 - t0) * 1000.0, 1)
    except Exception:
        pass
    # Polymarket server time (1s precision)
    try:
        t0 = time.time()
        raw = _fetch_text("https://clob.polymarket.com/time", timeout=3.0)
        t1 = time.time()
        if raw:
            srv_s = float(raw.strip().strip('"'))
            local_mid_s = (t0 + t1) / 2.0
            out["polymarket_offset_sec"] = round(local_mid_s - srv_s, 3)
            out["polymarket_time_rtt_ms"] = round((t1 - t0) * 1000.0, 1)
    except Exception:
        pass
    return out


def _read_cgroup_cpu_throttle() -> dict[str, Any]:
    """Read Linux cgroup v2 CPU throttling counters for current/service slice."""
    out: dict[str, Any] = {}
    for label, p in (
        ("poly_mm_service", Path("/sys/fs/cgroup/system.slice/poly-mm.service/cpu.stat")),
        ("self", Path("/proc/self/cgroup")),
    ):
        if label == "poly_mm_service" and p.is_file():
            try:
                kv = dict(
                    line.split()[:2]
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if len(line.split()) >= 2
                )
                if "nr_throttled" in kv:
                    t_usec = int(kv.get("throttled_usec", "0"))
                    out["poly_mm_nr_throttled"] = int(kv["nr_throttled"])
                    out["poly_mm_throttled_sec"] = round(t_usec / 1e6, 2)
            except Exception:
                pass
    return out


def _check_polymarket_geoblock() -> dict[str, Any]:
    """Check official Polymarket geoblock status from this server's egress IP."""
    raw = _fetch_text("https://polymarket.com/api/geoblock", timeout=4.0)
    if not raw:
        return {"checked": False}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return {
                "checked": True,
                "blocked": bool(data.get("blocked")),
                "country": data.get("country"),
                "region": data.get("region"),
                "ip": data.get("ip"),
            }
    except Exception:
        pass
    return {"checked": False}


def probe_host_layer(env: dict[str, str]) -> dict[str, Any]:
    load_avg = os.getloadavg() if hasattr(os, "getloadavg") else None
    proxies = {
        k: _redact_proxy(env.get(k))
        for k in (
            "POLYMARKET_PROXY_URL",
            "BINANCE_PROXY_URL",
            "HTTPS_PROXY",
            "https_proxy",
            "HTTP_PROXY",
            "http_proxy",
        )
        if env.get(k)
    }
    cpu_steal = _measure_cpu_steal(1.0)
    cgroup_throttle = _read_cgroup_cpu_throttle()
    loop_jitter = asyncio.run(_measure_event_loop_jitter())
    geo = _detect_cloud_and_geo()
    geoblock = _check_polymarket_geoblock()
    clock = _measure_clock_skew()
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "load_avg": [round(x, 2) for x in load_avg] if load_avg else None,
        "cpu_steal": cpu_steal,
        "cgroup_throttle": cgroup_throttle,
        "event_loop_jitter": asdict(loop_jitter),
        "proxies": proxies,
        "cloud_geo": geo,
        "polymarket_geoblock": geoblock,
        "clock_skew": clock,
    }


# ---------------------------------------------------------------------------
# Layer 1: Pure Network (DNS, TCP SYN-ACK, TLS Handshake, Fresh vs Keep-Alive)
# ---------------------------------------------------------------------------


def probe_endpoint(
    label: str,
    host: str,
    port: int,
    http_path: str,
    *,
    samples: int = 12,
    timeout: float = 4.0,
) -> EndpointProbeResult:
    res = EndpointProbeResult(label=label, host=host, port=port)

    # DNS lookup
    t0 = time.perf_counter()
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        res.dns_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        seen: list[str] = []
        for fam, _, _, _, sockaddr in infos:
            ip = sockaddr[0]
            if fam == socket.AF_INET and ip not in seen:
                seen.append(ip)
        if not seen:
            seen = list(dict.fromkeys(info[4][0] for info in infos))
        res.resolved_ips = seen[:4]
    except OSError:
        return res

    if not res.resolved_ips:
        return res

    target_ip = res.resolved_ips[0]
    ssl_ctx = ssl.create_default_context()

    # Pure TCP + TLS handshake probes (fresh sockets)
    tcp_samples: list[float] = []
    tls_samples: list[float] = []
    tcp_errs = 0
    for _ in range(samples):
        sock: socket.socket | None = None
        ssock: ssl.SSLSocket | None = None
        try:
            t_tcp0 = time.perf_counter()
            sock = socket.create_connection((target_ip, port), timeout=timeout)
            tcp_ms = (time.perf_counter() - t_tcp0) * 1000.0
            tcp_samples.append(tcp_ms)

            t_tls0 = time.perf_counter()
            ssock = ssl_ctx.wrap_socket(sock, server_hostname=host)
            tls_ms = (time.perf_counter() - t_tls0) * 1000.0
            tls_samples.append(tls_ms)
        except OSError:
            tcp_errs += 1
        finally:
            if ssock is not None:
                try:
                    ssock.close()
                except OSError:
                    pass
            elif sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    res.tcp = Stats.from_samples(tcp_samples, errors=tcp_errs)
    res.tls_handshake = Stats.from_samples(tls_samples, errors=tcp_errs)

    # HTTP Fresh vs Keep-Alive probes (skip WS-only port 9443)
    if port == 443 and http_path != "/":
        fresh_samples: list[float] = []
        fresh_errs = 0
        for _ in range(min(5, samples)):
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl_ctx)
            try:
                t_f0 = time.perf_counter()
                conn.request("GET", http_path, headers={"User-Agent": "poly-mm-latency-probe/1.0"})
                resp = conn.getresponse()
                resp.read()
                fresh_samples.append((time.perf_counter() - t_f0) * 1000.0)
                if res.cf_ray is None:
                    ray = resp.getheader("cf-ray")
                    if ray:
                        res.cf_ray = ray
                        if "-" in ray:
                            res.cf_pop = ray.rsplit("-", 1)[-1]
                    res.server_header = resp.getheader("server")
            except Exception:
                fresh_errs += 1
            finally:
                conn.close()
        res.http_fresh = Stats.from_samples(fresh_samples, errors=fresh_errs)

        # Keep-Alive warm HTTP probes
        ka_samples: list[float] = []
        ka_errs = 0
        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl_ctx)
        try:
            # Warm up TLS connection once
            conn.request(
                "GET",
                http_path,
                headers={"Connection": "keep-alive", "User-Agent": "poly-mm-latency-probe/1.0"},
            )
            r0 = conn.getresponse()
            r0.read()
            if res.cf_ray is None:
                ray = r0.getheader("cf-ray")
                if ray:
                    res.cf_ray = ray
                    if "-" in ray:
                        res.cf_pop = ray.rsplit("-", 1)[-1]
                res.server_header = r0.getheader("server")

            for _ in range(samples):
                t_k0 = time.perf_counter()
                conn.request(
                    "GET",
                    http_path,
                    headers={"Connection": "keep-alive", "User-Agent": "poly-mm-latency-probe/1.0"},
                )
                r = conn.getresponse()
                r.read()
                ka_samples.append((time.perf_counter() - t_k0) * 1000.0)
        except Exception:
            ka_errs += 1
        finally:
            conn.close()
        res.http_keepalive = Stats.from_samples(ka_samples, errors=ka_errs)
    elif port == 443:
        # Capture cf-ray header on WS/Data endpoints too via single HEAD/GET
        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl_ctx)
        try:
            conn.request("GET", "/", headers={"User-Agent": "poly-mm-latency-probe/1.0"})
            r = conn.getresponse()
            r.read()
            ray = r.getheader("cf-ray")
            if ray:
                res.cf_ray = ray
                if "-" in ray:
                    res.cf_pop = ray.rsplit("-", 1)[-1]
            res.server_header = r.getheader("server")
        except Exception:
            pass
        finally:
            conn.close()

    return res


# ---------------------------------------------------------------------------
# Layer 2: Polymarket CLOB Origin Endpoints (/time vs /book on active market)
# ---------------------------------------------------------------------------


def _discover_active_btc_token() -> tuple[str | None, str | None]:
    """Find an active BTC 5m/15m Polymarket token_id for live /book & WS probes."""
    now_sec = int(time.time())
    for interval_mins in (5, 15):
        step = interval_mins * 60
        base = (now_sec // step) * step
        for start in (base, base + step, base - step):
            slug = f"btc-updown-{interval_mins}m-{start}"
            raw = _fetch_text(f"https://gamma-api.polymarket.com/events?slug={slug}", timeout=4.0)
            if not raw:
                continue
            try:
                events = json.loads(raw)
                if not events:
                    continue
                markets = events[0].get("markets") or []
                if not markets:
                    continue
                m = markets[0]
                tids = m.get("clobTokenIds")
                if isinstance(tids, str):
                    tids = json.loads(tids)
                if isinstance(tids, list) and tids:
                    return str(tids[0]), slug
            except Exception:
                continue
    return None, None


def _discover_probe_order_token() -> tuple[str | None, str | None]:
    """Pick an active non-BTC/non-ETH market token for isolated --order-probe tests."""
    raw = _fetch_text(
        "https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=30",
        timeout=4.0,
    )
    if not raw:
        return None, None
    try:
        markets = json.loads(raw)
    except Exception:
        return None, None
    for m in markets:
        if not isinstance(m, dict):
            continue
        if not m.get("enableOrderBook") or not m.get("acceptingOrders"):
            continue
        slug = str(m.get("slug") or "")
        low = slug.lower()
        if any(k in low for k in ("btc", "bitcoin", "eth", "ethereum", "updown")):
            continue
        tids = m.get("clobTokenIds")
        if isinstance(tids, str):
            try:
                tids = json.loads(tids)
            except Exception:
                continue
        if isinstance(tids, list) and tids:
            return str(tids[0]), slug
    return None, None


def probe_clob_origin(samples: int = 15) -> dict[str, Any]:
    token_id, slug = _discover_active_btc_token()
    ssl_ctx = ssl.create_default_context()
    out: dict[str, Any] = {"active_slug": slug, "token_id": token_id}

    def _bench_path(path: str) -> tuple[Stats, str | None]:
        vals: list[float] = []
        errs = 0
        cf_cache: str | None = None
        conn = http.client.HTTPSConnection("clob.polymarket.com", 443, timeout=5.0, context=ssl_ctx)
        try:
            # Warm connection
            conn.request("GET", path, headers={"Connection": "keep-alive"})
            r0 = conn.getresponse()
            r0.read()
            cf_cache = r0.getheader("cf-cache-status")
            for _ in range(samples):
                t0 = time.perf_counter()
                conn.request("GET", path, headers={"Connection": "keep-alive"})
                r = conn.getresponse()
                r.read()
                vals.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            errs += 1
        finally:
            conn.close()
        return Stats.from_samples(vals, errors=errs), cf_cache

    time_stats, time_cache = _bench_path("/time")
    out["get_time_ka"] = asdict(time_stats)
    out["get_time_cf_cache"] = time_cache

    if token_id:
        book_stats, book_cache = _bench_path(f"/book?token_id={token_id}")
        out["get_book_ka"] = asdict(book_stats)
        out["get_book_cf_cache"] = book_cache
        tick_stats, _ = _bench_path(f"/tick-size?token_id={token_id}")
        out["get_tick_size_ka"] = asdict(tick_stats)
    return out


# ---------------------------------------------------------------------------
# Layer 3: WebSocket Ping/Pong RTT & Live Feed Lag
# ---------------------------------------------------------------------------


async def probe_websockets(
    token_id: str | None,
    *,
    binance_clock_offset_ms: float = 0.0,
    duration_sec: float = 4.0,
) -> dict[str, Any]:
    if websockets is None:
        return {"available": False, "note": "Install 'websockets' (or run in venv) for WS probes"}

    result: dict[str, Any] = {"available": True}

    # 3a. Binance Spot WS trade transit lag (clock-skew adjusted)
    try:
        msg_lags: list[float] = []
        t_conn0 = time.perf_counter()
        async with websockets.connect(
            "wss://stream.binance.com:9443/ws/btcusdt@trade",
            open_timeout=6.0,
            ping_interval=None,
        ) as ws:
            result["binance_ws_connect_ms"] = round((time.perf_counter() - t_conn0) * 1000.0, 2)
            deadline = time.perf_counter() + duration_sec
            while time.perf_counter() < deadline and len(msg_lags) < 60:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.5)
                    now_ms = time.time() * 1000.0
                    data = json.loads(raw)
                    ev_ms = data.get("E")
                    if ev_ms is not None:
                        # Remove local-vs-Binance clock offset to isolate network transit lag
                        transit_ms = (now_ms - binance_clock_offset_ms) - float(ev_ms)
                        msg_lags.append(transit_ms)
                except TimeoutError:
                    break
        result["binance_trade_transit_ms"] = asdict(Stats.from_samples(msg_lags))
    except Exception as exc:
        result["binance_ws_error"] = f"{type(exc).__name__}: {exc}"

    # 3b. Polymarket CLOB Market WS subscribe -> text PING/PONG RTT & book event lag
    try:
        pm_pings: list[float] = []
        pm_lags: list[float] = []
        t_conn0 = time.perf_counter()
        async with websockets.connect(
            "wss://ws-subscriptions-clob.polymarket.com/ws/market",
            open_timeout=6.0,
            ping_interval=None,
        ) as ws:
            result["poly_ws_connect_ms"] = round((time.perf_counter() - t_conn0) * 1000.0, 2)
            if token_id:
                await ws.send(json.dumps({"assets_ids": [token_id], "type": "market"}))
                # Drain initial snapshot message
                try:
                    _ = await asyncio.wait_for(ws.recv(), timeout=2.0)
                except TimeoutError:
                    pass
                # Now measure application-level text PING/PONG RTT
                for _ in range(5):
                    tp0 = time.perf_counter()
                    await ws.send("PING")
                    ping_deadline = time.perf_counter() + 3.0
                    while time.perf_counter() < ping_deadline:
                        reply = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        if str(reply).strip().upper() == "PONG":
                            pm_pings.append((time.perf_counter() - tp0) * 1000.0)
                            break
            deadline = time.perf_counter() + duration_sec
            while time.perf_counter() < deadline and len(pm_lags) < 40:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.5)
                    if str(raw).strip().upper() == "PONG":
                        continue
                    now_ms = time.time() * 1000.0
                    payload = json.loads(raw)
                    items = payload if isinstance(payload, list) else [payload]
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        ts_raw = item.get("timestamp")
                        if ts_raw is not None:
                            ts_f = float(ts_raw)
                            if ts_f > 1e12:
                                pm_lags.append(now_ms - ts_f)
                except TimeoutError:
                    break
        result["poly_ws_ping"] = asdict(Stats.from_samples(pm_pings))
        result["poly_book_event_lag_ms"] = asdict(Stats.from_samples(pm_lags))
    except Exception as exc:
        result["poly_ws_error"] = f"{type(exc).__name__}: {exc}"

    return result


# ---------------------------------------------------------------------------
# Layer 4: Authenticated Polymarket CLOB API & Real Order Submit/Cancel Probe
# ---------------------------------------------------------------------------


def _build_l2_headers(
    *,
    address: str,
    api_key: str,
    api_secret: str,
    passphrase: str,
    method: str,
    request_path: str,
    body: str = "",
) -> dict[str, str]:
    ts = str(int(time.time()))
    msg = f"{ts}{method.upper()}{request_path}{body}"
    secret_bytes = base64.urlsafe_b64decode(api_secret)
    sig = base64.urlsafe_b64encode(
        hmac.new(secret_bytes, msg.encode("utf-8"), hashlib.sha256).digest()
    ).decode("utf-8")
    return {
        "POLY_ADDRESS": address,
        "POLY_SIGNATURE": sig,
        "POLY_TIMESTAMP": ts,
        "POLY_API_KEY": api_key,
        "POLY_PASSPHRASE": passphrase,
        "Connection": "keep-alive",
    }


def probe_auth_clob(
    env: dict[str, str],
    *,
    token_id: str | None,
    do_order_probe: bool = False,
    samples: int = 8,
    order_trials: int = 4,
) -> dict[str, Any]:
    api_key = env.get("POLYMARKET_API_KEY", "").strip()
    api_secret = env.get("POLYMARKET_API_SECRET", "").strip()
    passphrase = env.get("POLYMARKET_PASSPHRASE", "").strip()
    private_key = env.get("POLYMARKET_PRIVATE_KEY", "").strip()
    funder = (
        env.get("POLYMARKET_FUNDER")
        or env.get("POLYMARKET_WALLET_ADDRESS")
        or ""
    ).strip()

    if not (api_key and api_secret and passphrase):
        return {"enabled": False, "reason": "Missing POLYMARKET_API_KEY/SECRET/PASSPHRASE"}

    out: dict[str, Any] = {"enabled": True}

    # Derive EOA signer address from private key if available
    signer_addr = funder
    if private_key:
        try:
            from eth_account import Account  # type: ignore[import-not-found]

            signer_addr = Account.from_key(private_key).address
        except Exception:
            pass

    # 4a. Authenticated GET /data/orders via keep-alive stdlib HTTPSConnection
    if signer_addr:
        ssl_ctx = ssl.create_default_context()
        ka_rtts: list[float] = []
        ka_errs = 0
        statuses: list[int] = []
        conn = http.client.HTTPSConnection("clob.polymarket.com", 443, timeout=6.0, context=ssl_ctx)
        try:
            for i in range(samples + 1):
                hdrs = _build_l2_headers(
                    address=signer_addr,
                    api_key=api_key,
                    api_secret=api_secret,
                    passphrase=passphrase,
                    method="GET",
                    request_path="/data/orders",
                )
                t0 = time.perf_counter()
                conn.request("GET", "/data/orders", headers=hdrs)
                resp = conn.getresponse()
                resp.read()
                dt = (time.perf_counter() - t0) * 1000.0
                if i > 0:  # skip cold TLS handshake sample
                    ka_rtts.append(dt)
                    statuses.append(resp.status)
        except Exception as exc:
            ka_errs += 1
            out["auth_get_error"] = str(exc)
        finally:
            conn.close()
        out["auth_get_orders_ka"] = asdict(Stats.from_samples(ka_rtts, errors=ka_errs))
        out["auth_get_statuses"] = sorted(set(statuses))

    # 4b. Optional ultra-safe real far-OTM (0.01 Post-Only) order submit + immediate cancel
    if do_order_probe:
        if _pm_sdk is None:
            out["order_probe"] = {"available": False, "reason": "polymarket SDK not installed"}
        elif not private_key or not token_id:
            out["order_probe"] = {
                "available": False,
                "reason": "Requires POLYMARKET_PRIVATE_KEY and an active BTC token_id",
            }
        else:
            out["order_probe"] = _run_safe_order_probe(
                private_key=private_key,
                wallet=funder or None,
                api_key=api_key,
                api_secret=api_secret,
                passphrase=passphrase,
                token_id=token_id,
                trials=order_trials,
            )
    return out


def _run_safe_order_probe(
    *,
    private_key: str,
    wallet: str | None,
    api_key: str,
    api_secret: str,
    passphrase: str,
    token_id: str,
    trials: int = 4,
) -> dict[str, Any]:
    """Place and immediately cancel 5-share Post-Only BUY @ 0.01 via raw SDK."""
    assert _pm_sdk is not None
    sign_ms_list: list[float] = []
    post_ms_list: list[float] = []
    cancel_ms_list: list[float] = []
    errors: list[str] = []

    try:
        creds = _pm_sdk.ApiKeyCreds(apiKey=api_key, secret=api_secret, passphrase=passphrase)
        t_init0 = time.perf_counter()
        client = _pm_sdk.SecureClient.create(
            private_key=private_key,
            wallet=wallet,
            credentials=creds,
        )
        init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    except Exception as exc:
        return {"available": False, "reason": f"SecureClient init failed: {exc}"}

    try:
        # Warm up client connection pool with one lightweight call
        try:
            _ = client.get_order_book(token_id=token_id)
        except Exception:
            pass

        for _ in range(trials):
            order_id: str | None = None
            try:
                ts0 = time.perf_counter()
                signed = client.create_limit_order(
                    token_id=token_id,
                    price="0.01",
                    size="5",
                    side="BUY",
                    post_only=True,
                )
                sign_ms_list.append((time.perf_counter() - ts0) * 1000.0)

                tp0 = time.perf_counter()
                resp = client.post_order(signed)
                post_ms_list.append((time.perf_counter() - tp0) * 1000.0)

                order_id = getattr(resp, "order_id", None)
                if order_id:
                    tc0 = time.perf_counter()
                    client.cancel_order(order_id=str(order_id))
                    cancel_ms_list.append((time.perf_counter() - tc0) * 1000.0)
                    order_id = None
                else:
                    errors.append(f"post_rejected: {resp!r}")
            except Exception as exc:
                errors.append(str(exc))
            finally:
                if order_id:
                    try:
                        client.cancel_order(order_id=str(order_id))
                    except Exception:
                        pass
            time.sleep(0.25)
    finally:
        client.close()

    return {
        "available": True,
        "client_init_ms": init_ms,
        "eip712_sign": asdict(Stats.from_samples(sign_ms_list)),
        "raw_post_order": asdict(Stats.from_samples(post_ms_list)),
        "raw_cancel_order": asdict(Stats.from_samples(cancel_ms_list)),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Layer 5: Live SQLite order_events Comparison
# ---------------------------------------------------------------------------


def analyze_live_db(db_path: str | None) -> dict[str, Any]:
    if not db_path:
        return {"available": False}
    p = Path(db_path)
    if not p.is_file():
        return {"available": False, "reason": f"DB not found: {p}"}

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True, timeout=2.0)
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "order_events" not in tables:
            return {"available": False, "reason": "No order_events table"}
        by_type: dict[str, Any] = {}
        for ev in ("ACCEPTED", "CANCELED", "FILLED", "REJECTED"):
            rows = conn.execute(
                "SELECT latency_ms FROM order_events "
                "WHERE event_type = ? AND latency_ms IS NOT NULL",
                (ev,),
            ).fetchall()
            vals = [float(r[0]) for r in rows]
            by_type[ev] = asdict(Stats.from_samples(vals))

        # Breakdown ACCEPTED / CANCELED for BUILD only (exclude FAK HARD_SL noise)
        for ev in ("ACCEPTED", "CANCELED"):
            rows = conn.execute(
                "SELECT latency_ms FROM order_events "
                "WHERE event_type = ? AND intent = 'BUILD' AND latency_ms IS NOT NULL",
                (ev,),
            ).fetchall()
            by_type[f"{ev}_BUILD"] = asdict(Stats.from_samples([float(r[0]) for r in rows]))
        return {"available": True, "db_path": str(p), "events": by_type}
    except sqlite3.Error as exc:
        return {"available": False, "reason": str(exc)}
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Automated Diagnosis & Pre-Flight Scorecard
# ---------------------------------------------------------------------------


def _stat_p50(d: dict[str, Any] | None) -> float | None:
    if not isinstance(d, dict):
        return None
    v = d.get("p50_ms")
    return float(v) if v is not None else None


def _stat_p95(d: dict[str, Any] | None) -> float | None:
    if not isinstance(d, dict):
        return None
    v = d.get("p95_ms")
    return float(v) if v is not None else None


def build_diagnosis(report: dict[str, Any]) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    host = report["host"]
    endpoints = {e["host"]: e for e in report["endpoints"]}
    clob_ep = endpoints.get("clob.polymarket.com", {})
    bin_ep = endpoints.get("api.binance.com", {})
    origin = report["clob_origin"]
    auth = report["auth_clob"]
    db = report["live_db"]

    # 0. Polymarket Geo-Block check (HARD blocker for live order placement)
    gb = host.get("polymarket_geoblock") or {}
    if gb.get("checked"):
        if gb.get("blocked"):
            findings.append(
                {
                    "layer": "GEOBLOCK",
                    "status": "FAIL",
                    "detail": (
                        f"Polymarket GEO-BLOCKED this egress IP ({gb.get('ip')}, "
                        f"{gb.get('country')}/{gb.get('region')})! "
                        "Live POST /order will be rejected."
                    ),
                }
            )
        else:
            findings.append(
                {
                    "layer": "GEOBLOCK",
                    "status": "PASS",
                    "detail": (
                        f"Polymarket trading ALLOWED from {gb.get('country')}/{gb.get('region')} "
                        f"({gb.get('ip')})."
                    ),
                }
            )

    # 1. Server / CPU / Event-loop check
    steal = host.get("cpu_steal", {}).get("steal_pct")
    jitter_p95 = _stat_p95(host.get("event_loop_jitter"))
    if (steal is not None and steal >= 5.0) or (jitter_p95 is not None and jitter_p95 >= 10.0):
        findings.append(
            {
                "layer": "SERVER/CPU",
                "status": "FAIL",
                "detail": (
                    f"CPU steal={steal}%, asyncio jitter p95={jitter_p95}ms "
                    "(shared vCPU throttling / noisy neighbor)."
                ),
            }
        )
    else:
        findings.append(
            {
                "layer": "SERVER/CPU",
                "status": "PASS",
                "detail": f"CPU steal={steal}%, asyncio event-loop jitter p95={jitter_p95}ms.",
            }
        )

    # 2. Proxy check
    proxies = host.get("proxies") or {}
    if proxies:
        findings.append(
            {
                "layer": "PROXY",
                "status": "WARN",
                "detail": f"Proxy env active ({list(proxies.keys())}); may add extra RTT hops.",
            }
        )

    # 3. Pure Network RTT to Polymarket & Binance
    clob_tcp = _stat_p50(clob_ep.get("tcp"))
    clob_ka = _stat_p50(clob_ep.get("http_keepalive"))
    bin_tcp = _stat_p50(bin_ep.get("tcp"))
    book_ka = _stat_p50(origin.get("get_book_ka"))
    pop = clob_ep.get("cf_pop") or "?"

    if clob_tcp is not None:
        if clob_tcp > 60.0:
            net_status = "FAIL"
            net_note = "Server is geographically far from Polymarket Cloudflare PoP."
        elif clob_tcp > 25.0:
            net_status = "WARN"
            net_note = "Moderate network distance to Polymarket edge."
        else:
            net_status = "PASS"
            net_note = "Very close to Polymarket Cloudflare edge."
        findings.append(
            {
                "layer": "NETWORK",
                "status": net_status,
                "detail": (
                    f"Polymarket TCP p50={clob_tcp}ms (CF PoP={pop}), "
                    f"GET /time KA p50={clob_ka}ms, GET /book KA p50={book_ka}ms | "
                    f"Binance TCP p50={bin_tcp}ms. {net_note}"
                ),
            }
        )

    # 4. Origin distance (GET /book vs TCP RTT)
    if clob_tcp is not None and book_ka is not None:
        origin_overhead = round(book_ka - clob_tcp, 1)
        if origin_overhead > 150.0:
            st = "FAIL"
            msg = (
                f"Origin round-trip overhead ~{origin_overhead}ms "
                "(server region is far from Polymarket AWS origin, typically eu-west-2 London)."
            )
        elif origin_overhead > 60.0:
            st = "WARN"
            msg = (
                f"Origin round-trip overhead ~{origin_overhead}ms "
                "(cross-region Europe/US hop from CF edge to Polymarket CLOB origin)."
            )
        else:
            st = "PASS"
            msg = f"Origin round-trip overhead ~{origin_overhead}ms (optimal proximity to CLOB)."
        findings.append({"layer": "CLOB_ORIGIN", "status": st, "detail": msg})

    # 5. Raw Order Submit/Cancel vs Nautilus Live DB
    op = auth.get("order_probe") if isinstance(auth, dict) else None
    raw_post = _stat_p50(op.get("raw_post_order")) if isinstance(op, dict) else None
    raw_cancel = _stat_p50(op.get("raw_cancel_order")) if isinstance(op, dict) else None
    sign_p50 = _stat_p50(op.get("eip712_sign")) if isinstance(op, dict) else None

    if raw_post is not None or raw_cancel is not None:
        st = "PASS" if (raw_cancel or 0.0) <= 250.0 else (
            "WARN" if (raw_cancel or 0.0) <= 600.0 else "FAIL"
        )
        findings.append(
            {
                "layer": "RAW_CLOB_ORDER",
                "status": st,
                "detail": (
                    f"Direct SDK (bypassing Nautilus): EIP-712 sign p50={sign_p50}ms | "
                    f"POST /order p50={raw_post}ms | DELETE /order p50={raw_cancel}ms."
                ),
            }
        )

    if db.get("available"):
        ev = db.get("events", {})
        db_acc = _stat_p50(ev.get("ACCEPTED_BUILD")) or _stat_p50(ev.get("ACCEPTED"))
        db_can = _stat_p50(ev.get("CANCELED_BUILD")) or _stat_p50(ev.get("CANCELED"))
        db_can_p95 = _stat_p95(ev.get("CANCELED_BUILD")) or _stat_p95(ev.get("CANCELED"))
        if db_acc is not None or db_can is not None:
            if raw_cancel is not None and db_can is not None and db_can > raw_cancel * 2.0 + 150.0:
                app_st = "FAIL"
                app_note = (
                    f"Live Nautilus CANCELED p50={db_can}ms (p95={db_can_p95}ms) is "
                    f"{db_can / max(1.0, raw_cancel):.1f}x slower than direct REST cancel "
                    f"({raw_cancel}ms) -> BOTTLENECK IS IN APP/NAUTILUS/WS-ACK LAYER, NOT SERVER!"
                )
            elif raw_cancel is not None and db_can is not None:
                app_st = "PASS" if db_can <= 400.0 else "WARN"
                app_note = (
                    f"Live Nautilus ACCEPTED p50={db_acc}ms, CANCELED p50={db_can}ms "
                    f"(p95={db_can_p95}ms) tracks direct REST cancel ({raw_cancel}ms)."
                )
            else:
                app_st = "WARN" if (db_can or 0.0) > 400.0 else "PASS"
                app_note = (
                    f"Live DB ACCEPTED p50={db_acc}ms, CANCELED p50={db_can}ms "
                    f"(p95={db_can_p95}ms). Run with --order-probe to separate REST vs app."
                )
            findings.append({"layer": "APP/NAUTILUS", "status": app_st, "detail": app_note})

    return findings


def print_report(report: dict[str, Any]) -> None:
    print("=" * 84)
    print(f"POLY-MM LATENCY DIAGNOSTIC REPORT  |  {report['timestamp_utc']}")
    print("=" * 84)

    h = report["host"]
    geo = h.get("cloud_geo") or {}
    loc = ", ".join(x for x in (geo.get("city"), geo.get("region"), geo.get("country")) if x)
    cloud = f"{geo.get('cloud', 'unknown')} {geo.get('zone', '')} {geo.get('machine_type', '')}"
    print("\n[Layer 0] Host & System")
    print(f"  Host / Cloud : {h['hostname']} | {cloud.strip()}")
    print(f"  Public IP/Geo: {geo.get('public_ip', '?')} | {loc or '?'} | {geo.get('org', '?')}")
    gb = h.get("polymarket_geoblock") or {}
    if gb.get("checked"):
        gb_tag = "BLOCKED" if gb.get("blocked") else "ALLOWED"
        print(
            f"  Poly Geoblock: {gb_tag} (country={gb.get('country')}, region={gb.get('region')})"
        )
    print(f"  CPU / Load   : {h['cpu_count']} vCPU | load={h['load_avg']} | steal={h['cpu_steal']}")
    if h.get("cgroup_throttle"):
        print(f"  Cgroup Throt : {h['cgroup_throttle']}")
    print(f"  Loop Jitter  : {Stats(**h['event_loop_jitter']).fmt()}")
    print(f"  Clock Skew   : {h['clock_skew']}")
    print(f"  Proxy Env    : {h['proxies'] or 'None (direct)'}")

    print("\n[Layer 1] Pure Network (DNS / TCP SYN-ACK / TLS / HTTP Fresh vs Keep-Alive)")
    for ep in report["endpoints"]:
        pop_s = (
            f"CF-PoP={ep['cf_pop']}"
            if ep.get("cf_pop")
            else f"server={ep.get('server_header') or '?'}"
        )
        ips = ",".join(ep.get("resolved_ips") or [])
        print(
            f"  * {ep['label']} ({ep['host']}:{ep['port']} -> {ips} | "
            f"{pop_s} | dns={ep['dns_ms']}ms)"
        )
        print(f"      TCP SYN-ACK : {Stats(**ep['tcp']).fmt()}")
        print(f"      TLS Handshk : {Stats(**ep['tls_handshake']).fmt()}")
        if ep["http_fresh"]["n"] > 0:
            print(f"      HTTP Fresh  : {Stats(**ep['http_fresh']).fmt()}")
        if ep["http_keepalive"]["n"] > 0:
            print(f"      HTTP KeepAlv: {Stats(**ep['http_keepalive']).fmt()}")

    print("\n[Layer 2] Polymarket CLOB Origin Endpoints (Keep-Alive)")
    orig = report["clob_origin"]
    tok_short = str(orig.get("token_id") or "")[:18]
    print(f"  Active Market: {orig.get('active_slug')} (token={tok_short}...)")
    time_fmt = Stats(**orig["get_time_ka"]).fmt()
    print(f"  GET /time    : {time_fmt} [cf-cache={orig.get('get_time_cf_cache')}]")
    if "get_book_ka" in orig:
        book_fmt = Stats(**orig["get_book_ka"]).fmt()
        print(f"  GET /book    : {book_fmt} [cf-cache={orig.get('get_book_cf_cache')}]")
        print(f"  GET /tick-sz : {Stats(**orig['get_tick_size_ka']).fmt()}")

    print("\n[Layer 3] WebSocket RTT & Live Feed Transit Lag")
    ws = report["websockets"]
    if not ws.get("available"):
        print(f"  Skipped: {ws.get('note')}")
    else:
        if "binance_trade_transit_ms" in ws:
            print(
                f"  Binance WS   : connect={ws.get('binance_ws_connect_ms')}ms | "
                f"trade transit {Stats(**ws['binance_trade_transit_ms']).fmt()}"
            )
        elif "binance_ws_error" in ws:
            print(f"  Binance WS   : ERROR {ws['binance_ws_error']}")
        if "poly_ws_ping" in ws:
            print(
                f"  Poly CLOB WS : connect={ws.get('poly_ws_connect_ms')}ms | "
                f"ping {Stats(**ws['poly_ws_ping']).fmt()}"
            )
            if ws["poly_book_event_lag_ms"]["n"] > 0:
                print(f"  Poly Book Lag: {Stats(**ws['poly_book_event_lag_ms']).fmt()}")
        elif "poly_ws_error" in ws:
            print(f"  Poly CLOB WS : ERROR {ws['poly_ws_error']}")

    print("\n[Layer 4] Authenticated Polymarket CLOB & Direct Order/Cancel RTT")
    auth = report["auth_clob"]
    if not auth.get("enabled"):
        print(f"  Skipped: {auth.get('reason')}")
    else:
        if "auth_get_orders_ka" in auth:
            print(
                f"  GET /data/orders (L2 KA, status={auth.get('auth_get_statuses')}): "
                f"{Stats(**auth['auth_get_orders_ka']).fmt()}"
            )
        op = auth.get("order_probe")
        if isinstance(op, dict):
            if op.get("available"):
                print(f"  SDK Init     : {op.get('client_init_ms')}ms")
                print(f"  EIP-712 Sign : {Stats(**op['eip712_sign']).fmt()}")
                print(f"  POST /order  : {Stats(**op['raw_post_order']).fmt()}")
                print(f"  DELETE /order: {Stats(**op['raw_cancel_order']).fmt()}")
                if op.get("errors"):
                    print(f"  Errors       : {op['errors']}")
            else:
                print(f"  Order Probe  : skipped ({op.get('reason')})")

    print("\n[Layer 5] Live TradeStore order_events (Nautilus End-to-End)")
    db = report["live_db"]
    if not db.get("available"):
        print(f"  Skipped: {db.get('reason', 'no --db-path')}")
    else:
        for key, st in db["events"].items():
            if st["n"] > 0:
                print(f"  {key:<15}: {Stats(**st).fmt()}")

    print("\n" + "=" * 84)
    print("ROOT-CAUSE DIAGNOSIS & PRE-FLIGHT SCORECARD")
    print("=" * 84)
    for item in report["diagnosis"]:
        print(f"  [{item['status']:<4}] {item['layer']:<15} -> {item['detail']}")
    print("=" * 84)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Layer-by-layer Polymarket + Binance latency benchmark & server validator."
    )
    parser.add_argument("--samples", type=int, default=12, help="Samples per network endpoint.")
    parser.add_argument("--env-file", type=str, default=None, help="Optional .env file for auth.")
    parser.add_argument(
        "--auth-probe",
        action="store_true",
        help="Run authenticated GET /data/orders latency check.",
    )
    parser.add_argument(
        "--order-probe",
        action="store_true",
        help="Run safe far-OTM (0.01 Post-Only, 5sh) direct POST+DELETE /order RTT benchmark.",
    )
    parser.add_argument(
        "--order-trials",
        type=int,
        default=4,
        help="Number of submit+cancel trials for --order-probe.",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Optional SQLite trades.db path to compare live Nautilus order_events latency.",
    )
    parser.add_argument("--json-out", type=str, default=None, help="Save full JSON report to path.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any diagnosis layer is FAIL (useful for server pre-flight).",
    )
    args = parser.parse_args()

    env = _load_env_file(args.env_file)
    host_res = probe_host_layer(env)

    ep_results = [
        asdict(probe_endpoint(label, host, port, path, samples=args.samples))
        for label, host, port, path in ENDPOINTS
    ]

    origin_res = probe_clob_origin(samples=max(8, args.samples))
    token_id = origin_res.get("token_id")

    bin_offset = float(host_res.get("clock_skew", {}).get("binance_offset_ms") or 0.0)
    ws_res = asyncio.run(
        probe_websockets(token_id, binance_clock_offset_ms=bin_offset, duration_sec=4.0)
    )

    auth_res: dict[str, Any] = {"enabled": False, "reason": "Pass --auth-probe or --order-probe"}
    if args.auth_probe or args.order_probe:
        probe_tok, probe_slug = (None, None)
        if args.order_probe:
            probe_tok, probe_slug = _discover_probe_order_token()
            if probe_tok is None:
                probe_tok, probe_slug = token_id, origin_res.get("active_slug")
        auth_res = probe_auth_clob(
            env,
            token_id=probe_tok or token_id,
            do_order_probe=args.order_probe,
            samples=max(6, args.samples // 2),
            order_trials=args.order_trials,
        )
        if probe_slug:
            auth_res["order_probe_market"] = probe_slug

    db_res = analyze_live_db(args.db_path)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "host": host_res,
        "endpoints": ep_results,
        "clob_origin": origin_res,
        "websockets": ws_res,
        "auth_clob": auth_res,
        "live_db": db_res,
    }
    report["diagnosis"] = build_diagnosis(report)
    print_report(report)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")

    if args.strict and any(d["status"] == "FAIL" for d in report["diagnosis"]):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
