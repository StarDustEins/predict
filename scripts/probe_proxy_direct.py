#!/usr/bin/env python3
"""Probe paper endpoints: local ISP vs yecaoyun (10819) vs vps01 SOCKS.

A host is DIRECT_OK only if HTTPS returns a usable body AND, when it has a
WebSocket, at least one data frame arrives. Connect-without-frames is a fail
(fstream via HK did that).

Usage (on Mini):
  ~/preopen-live/.venv/bin/python scripts/probe_proxy_direct.py
  ~/preopen-live/.venv/bin/python scripts/probe_proxy_direct.py \\
      --apply-xray ~/preopen-live/proxy/xray-yecaoyun-hk.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

HTTP_TARGETS: list[dict[str, Any]] = [
    {
        "host": "api.binance.com",
        "url": "https://api.binance.com/api/v3/ping",
        "ok": lambda st, body: st == 200 and b"{}" in body,
    },
    {
        "host": "api.binance.com",
        "url": "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=1",
        "ok": lambda st, body: st == 200 and body[:1] == b"[",
    },
    {
        "host": "fapi.binance.com",
        "url": "https://fapi.binance.com/fapi/v1/ping",
        "ok": lambda st, body: st == 200 and b"{}" in body,
    },
    {
        "host": "fapi.binance.com",
        "url": "https://fapi.binance.com/fapi/v1/ticker/price?symbol=BTCUSDT",
        "ok": lambda st, body: st == 200 and b"price" in body,
    },
    {
        "host": "data-api.binance.vision",
        "url": "https://data-api.binance.vision/api/v3/ping",
        "ok": lambda st, body: st == 200,
    },
    {
        "host": "data.binance.vision",
        "url": "https://data.binance.vision/",
        "ok": lambda st, body: st in {200, 301, 302, 403},
    },
    {
        "host": "gamma-api.polymarket.com",
        "url": "https://gamma-api.polymarket.com/markets?limit=1",
        "ok": lambda st, body: st == 200 and len(body) > 2,
    },
    {
        "host": "clob.polymarket.com",
        "url": "https://clob.polymarket.com/time",
        "ok": lambda st, body: st == 200,
    },
    {
        "host": "api.telegram.org",
        "url": "https://api.telegram.org/",
        "ok": lambda st, body: st in {200, 302, 404},
    },
    {
        "host": "api.ipify.org",
        "url": "https://api.ipify.org",
        "ok": lambda st, body: st == 200 and body.decode("utf-8", "replace").count(".") == 3,
    },
]

WS_TARGETS: list[dict[str, Any]] = [
    {
        "host": "stream.binance.com",
        "url": "wss://stream.binance.com:9443/ws/btcusdt@kline_1s",
        "send": None,
        "want": lambda m: "k" in m or "kline" in m,
    },
    {
        "host": "fstream.binance.com",
        "url": "wss://fstream.binance.com/ws/btcusdt@markPrice@1s",
        "send": None,
        "want": lambda m: "p" in m or "markPrice" in m or "E" in m,
    },
    {
        "host": "ws-subscriptions-clob.polymarket.com",
        "url": "wss://ws-subscriptions-clob.polymarket.com/ws/market",
        "send": json.dumps({"assets_ids": [], "type": "market"}),
        "want": lambda m: True,
        "accept_pong": True,
    },
    {
        "host": "ws-live-data.polymarket.com",
        "url": "wss://ws-live-data.polymarket.com",
        "send": json.dumps(
            {
                "action": "subscribe",
                "subscriptions": [{"topic": "crypto_prices_chainlink", "type": "*"}],
            }
        ),
        "want": lambda m: True,
    },
]


@dataclass
class Hit:
    path: str
    ok: bool
    detail: str
    ms: int
    extra: str = ""


@dataclass
class HostScore:
    host: str
    hits: list[Hit] = field(default_factory=list)

    def path_ok(self, path: str) -> bool:
        rows = [h for h in self.hits if h.path == path]
        return bool(rows) and all(h.ok for h in rows)


def _curl() -> str:
    exe = shutil.which("curl")
    if not exe:
        raise SystemExit("curl not found")
    return exe


def _curl_argv(url: str, path: str, timeout: float) -> list[str]:
    cmd = [
        _curl(),
        "-sS",
        "-L",
        "--max-time",
        str(timeout),
        "-o",
        "-",
        "-w",
        "\n__META__ %{http_code} %{time_total} %{size_download} %{remote_ip}",
        "-A",
        "probe-proxy-direct/1.0",
        "--http1.1",
    ]
    if path == "hk":
        cmd += ["-x", "http://127.0.0.1:10819"]
    elif path == "vps01":
        cmd += ["--socks5-hostname", "127.0.0.1:10808"]
    cmd.append(url)
    return cmd


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def http_once(url: str, path: str, timeout: float, ok_fn) -> Hit:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            _curl_argv(url, path, timeout),
            capture_output=True,
            timeout=timeout + 2,
        )
    except subprocess.TimeoutExpired:
        return Hit(path, False, "timeout", int((time.perf_counter() - t0) * 1000))
    ms = int((time.perf_counter() - t0) * 1000)
    raw = proc.stdout
    err = proc.stderr.decode("utf-8", "replace").strip()
    if b"\n__META__ " not in raw:
        return Hit(path, False, err or f"curl_exit={proc.returncode}", ms)
    body, _, meta = raw.rpartition(b"\n__META__ ")
    parts = meta.decode().split()
    status = int(parts[0]) if parts and parts[0].isdigit() else 0
    remote = parts[3] if len(parts) > 3 else ""
    if status == 451:
        return Hit(path, False, "HTTP 451", ms, remote)
    try:
        good = bool(ok_fn(status, body))
    except Exception as exc:
        return Hit(path, False, f"check:{exc}", ms, remote)
    snippet = body[:60].decode("utf-8", "replace").replace("\n", " ")
    return Hit(
        path,
        good,
        f"HTTP {status} {snippet}" if good else (err or f"HTTP {status} {snippet}"),
        ms,
        remote,
    )


async def ws_once(
    url: str, path: str, send: str | None, want, timeout: float, accept_pong: bool = False
) -> Hit:
    try:
        import websockets
    except ImportError:
        return Hit(path, False, "no websockets pkg", 0)
    proxy = None
    if path == "hk":
        proxy = "http://127.0.0.1:10819"
    elif path == "vps01":
        proxy = "socks5://127.0.0.1:10808"
    t0 = time.perf_counter()
    try:
        async with websockets.connect(
            url,
            proxy=proxy,
            ping_interval=None,
            open_timeout=timeout,
            max_size=2**20,
        ) as ws:
            if send:
                await ws.send(send)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.monotonic()))
                text = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
                if text in {"PONG", "ping", "PING"}:
                    if accept_pong:
                        ms = int((time.perf_counter() - t0) * 1000)
                        return Hit(path, True, f"frame {text}", ms)
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    msg = {"_raw": text[:80]}
                if want(msg if isinstance(msg, dict) else {"_list": True}):
                    ms = int((time.perf_counter() - t0) * 1000)
                    return Hit(path, True, f"frame {text[:70].replace(chr(10), ' ')}", ms)
            return Hit(path, False, "connected, no data frame", int((time.perf_counter() - t0) * 1000))
    except Exception as exc:
        return Hit(path, False, f"{type(exc).__name__}: {exc}", int((time.perf_counter() - t0) * 1000))


def _dns(host: str) -> str:
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        ips = sorted({i[4][0] for i in infos})
        tag = " POISON" if any(_looks_poison(ip) for ip in ips) else ""
        return ",".join(ips[:4]) + tag
    except OSError as exc:
        return f"FAIL {exc}"


def _looks_poison(ip: str) -> bool:
    """GFW-style sinkholes Mini actually resolved (Meta / RFC6890 test nets)."""
    return ip.startswith(
        ("157.240.", "31.13.", "173.252.", "69.171.", "66.220.", "108.160.", "198.18.", "198.19.")
    )


async def probe_all(paths: list[str], timeout: float) -> dict[str, HostScore]:
    scores: dict[str, HostScore] = {}

    def score(host: str) -> HostScore:
        return scores.setdefault(host, HostScore(host))

    loop = asyncio.get_running_loop()
    http_jobs = []
    for tgt in HTTP_TARGETS:
        for path in paths:
            http_jobs.append((tgt, path))

    async def run_http(tgt, path):
        hit = await loop.run_in_executor(
            None, lambda: http_once(tgt["url"], path, timeout, tgt["ok"])
        )
        hit.extra = hit.extra or tgt["url"]
        sc = score(tgt["host"])
        sc.hits.append(Hit(path, hit.ok, f"{urlparse(tgt['url']).path or '/'} {hit.detail}", hit.ms, hit.extra))

    await asyncio.gather(*(run_http(t, p) for t, p in http_jobs))

    for tgt in WS_TARGETS:
        for path in paths:
            hit = await ws_once(
                tgt["url"],
                path,
                tgt["send"],
                tgt["want"],
                timeout,
                bool(tgt.get("accept_pong")),
            )
            sc = score(tgt["host"])
            sc.hits.append(Hit(path, hit.ok, f"WS {hit.detail}", hit.ms, tgt["url"]))
    return scores


def verdict(sc: HostScore, paths: list[str]) -> str:
    direct = sc.path_ok("direct")
    hk = sc.path_ok("hk") if "hk" in paths else False
    if direct:
        return "DIRECT_OK"
    if hk:
        return "PROXY_ONLY"
    return "FAIL"


def print_report(scores: dict[str, HostScore], paths: list[str]) -> list[str]:
    direct_hosts: list[str] = []
    print(f"{'host':<42} {'verdict':<12} dns")
    print("-" * 88)
    for host in sorted(scores):
        sc = scores[host]
        v = verdict(sc, paths)
        print(f"{host:<42} {v:<12} {_dns(host)}")
        by_path: dict[str, list[Hit]] = {}
        for h in sc.hits:
            by_path.setdefault(h.path, []).append(h)
        for path in paths:
            for h in by_path.get(path, []):
                flag = "ok" if h.ok else "NO"
                print(f"  {path:<7} {flag:<3} {h.ms:>5}ms  {h.detail[:90]}")
        if v == "DIRECT_OK":
            direct_hosts.append(host)
        print()
    print("DIRECT_OK hosts (xray → freedom / local ISP):")
    if direct_hosts:
        for h in direct_hosts:
            print(f"  {h}")
    else:
        print("  (none)")
    return direct_hosts


KNOWN_HOSTS = {t["host"] for t in HTTP_TARGETS} | {t["host"] for t in WS_TARGETS}


def _is_probe_direct_rule(rule: dict[str, Any]) -> bool:
    if rule.get("outboundTag") != "direct":
        return False
    domains = rule.get("domain") or []
    if not domains:
        return False
    return all(
        isinstance(d, str) and d.startswith("full:") and d[5:] in KNOWN_HOSTS for d in domains
    )


def apply_xray(cfg_path: Path, hosts: list[str]) -> None:
    cfg = json.loads(cfg_path.read_text())
    bak = cfg_path.with_suffix(cfg_path.suffix + ".bak-direct-probe")
    if not bak.exists():
        bak.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"backup {bak}")
    routing = cfg.setdefault("routing", {})
    rules = [r for r in (routing.get("rules") or []) if not _is_probe_direct_rule(r)]
    insert_at = 0
    for i, r in enumerate(rules):
        if r.get("outboundTag") == "direct" and r.get("ip"):
            insert_at = i + 1
            break
    if hosts:
        rules.insert(
            insert_at,
            {
                "type": "field",
                "domain": [f"full:{h}" for h in hosts],
                "outboundTag": "direct",
            },
        )
    routing["rules"] = rules
    routing.setdefault("domainStrategy", "AsIs")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {cfg_path}")
    print("direct domains:", hosts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--no-hk", action="store_true")
    ap.add_argument("--no-vps01", action="store_true")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--apply-xray", type=Path, help="Rewrite xray routing for DIRECT_OK hosts")
    args = ap.parse_args()

    paths = ["direct"]
    if not args.no_hk and _port_open("127.0.0.1", 10819):
        paths.append("hk")
    elif not args.no_hk:
        print("skip hk: 127.0.0.1:10819 closed", file=sys.stderr)
    if not args.no_vps01 and _port_open("127.0.0.1", 10808):
        paths.append("vps01")
    elif not args.no_vps01:
        print("skip vps01: 127.0.0.1:10808 closed", file=sys.stderr)

    print(f"paths={paths} timeout={args.timeout}s")
    scores = asyncio.run(probe_all(paths, args.timeout))
    direct_hosts = print_report(scores, paths)

    if args.json_out:
        payload = {
            "paths": paths,
            "direct_hosts": direct_hosts,
            "hosts": {
                h: {
                    "verdict": verdict(sc, paths),
                    "hits": [h.__dict__ for h in sc.hits],
                }
                for h, sc in scores.items()
            },
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"json {args.json_out}")

    if args.apply_xray:
        if not args.apply_xray.exists():
            raise SystemExit(f"missing {args.apply_xray}")
        apply_xray(args.apply_xray, direct_hosts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
