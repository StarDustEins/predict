"""Comprehensive tests for Poly-MM v1.0 FastAPI console backend and CLI."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from poly_mm.api.server import create_app
from poly_mm.cli import app as cli_app
from poly_mm.ops.diagnostics import EndpointLatency, NetworkLatencyReport
from poly_mm.risk_allocator import StrategyRiskDecision
from poly_mm.storage import TradeStore

DEFAULT_MANIFEST = Path("config/research/live_service_btc_hybrid_1h_har.json")

EXPECTED_RISK_DECISION_KEYS = {
    "strategy_id",
    "label",
    "previous_tier",
    "tier",
    "base_weight_pct",
    "allocated_budget_pct",
    "allocated_budget_usdc",
    "bet_size_mode",
    "risk_scale",
    "force_min_bet",
    "demoted_to_paper",
    "perf_score",
    "reason",
    "changed",
    "demoted_at_utc",
    "evaluation_epoch_utc",
    "manual_override",
    "trades",
    "wins",
    "losses",
    "net_pnl",
    "roi",
    "rolling_pnl",
    "rolling_roi",
    "drawdown_usdc",
    "consecutive_losses",
}


def _populate_test_db(db_path: Path) -> None:
    store = TradeStore(db_path)
    try:
        # 2 LIVE wins + 1 LIVE loss for POLY-PURE-BTC15M, 1 PAPER win for POLY-PAPER-ETH5M
        store.record_fill(
            mode="LIVE",
            strategy_id="POLY-PURE-BTC15M",
            symbol="BTC",
            interval_mins=15,
            condition_id="0xcond_live_1",
            order_id="ord-live-1",
            outcome="UP",
            side="BUY",
            intent="BUILD",
            liquidity="MAKER",
            qty=40.0,
            price=0.60,
            fee=0.0,
            spot_mid=84100.0,
        )
        store.record_fill(
            mode="LIVE",
            strategy_id="POLY-PURE-BTC15M",
            symbol="BTC",
            interval_mins=15,
            condition_id="0xcond_live_2",
            order_id="ord-live-2",
            outcome="DOWN",
            side="BUY",
            intent="BUILD",
            liquidity="TAKER",
            qty=20.0,
            price=0.65,
            fee=0.25,
            spot_mid=84050.0,
        )
        store.record_fill(
            mode="LIVE",
            strategy_id="POLY-HAR-BTC60M",
            symbol="BTC",
            interval_mins=60,
            condition_id="0xcond_live_3",
            order_id="ord-live-3",
            outcome="UP",
            side="BUY",
            intent="BUILD",
            liquidity="MAKER",
            qty=50.0,
            price=0.58,
            fee=0.0,
            spot_mid=84200.0,
        )
        store.record_fill(
            mode="PAPER",
            strategy_id="POLY-PAPER-ETH5M",
            symbol="ETH",
            interval_mins=5,
            condition_id="0xcond_paper_1",
            order_id="ord-paper-1",
            outcome="UP",
            side="BUY",
            intent="BUILD",
            liquidity="TAKER",
            qty=15.0,
            price=0.62,
            fee=0.10,
            spot_mid=2190.0,
        )

        store.record_window_result(
            mode="LIVE",
            strategy_id="POLY-PURE-BTC15M",
            symbol="BTC",
            interval_mins=15,
            condition_id="0xcond_live_1",
            winner="UP",
            resolution_source="polymarket_clob",
            side_traded="UP",
            spot_open=84000.0,
            spot_close=84180.0,
            up_shares=40.0,
            dn_shares=4.0,
            merged_shares=4.0,
            total_cost=24.0,
            total_fees=0.0,
            payout=40.0,
            net_pnl=16.0,
            cumulative_pnl=16.0,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.record_window_result(
            mode="LIVE",
            strategy_id="POLY-PURE-BTC15M",
            symbol="BTC",
            interval_mins=15,
            condition_id="0xcond_live_2",
            winner="UP",
            resolution_source="polymarket_clob",
            side_traded="DOWN",
            spot_open=84100.0,
            spot_close=84220.0,
            up_shares=0.0,
            dn_shares=20.0,
            merged_shares=0.0,
            total_cost=13.25,
            total_fees=0.25,
            payout=9.25,
            net_pnl=-4.0,
            cumulative_pnl=12.0,
            maker_fills=0,
            taker_fills=1,
            flips=1,
        )
        store.record_window_result(
            mode="LIVE",
            strategy_id="POLY-HAR-BTC60M",
            symbol="BTC",
            interval_mins=60,
            condition_id="0xcond_live_3",
            winner="UP",
            resolution_source="polymarket_clob",
            side_traded="UP",
            spot_open=84050.0,
            spot_close=84350.0,
            up_shares=50.0,
            dn_shares=5.0,
            merged_shares=5.0,
            total_cost=29.0,
            total_fees=0.0,
            payout=39.0,
            net_pnl=10.0,
            cumulative_pnl=22.0,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.record_window_result(
            mode="PAPER",
            strategy_id="POLY-PAPER-ETH5M",
            symbol="ETH",
            interval_mins=5,
            condition_id="0xcond_paper_1",
            winner="UP",
            resolution_source="polymarket_clob",
            side_traded="UP",
            spot_open=2180.0,
            spot_close=2195.0,
            up_shares=15.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=9.4,
            total_fees=0.10,
            payout=15.0,
            net_pnl=5.6,
            cumulative_pnl=5.6,
            maker_fills=0,
            taker_fills=1,
            flips=0,
        )
        store.flush(timeout_sec=5.0)
    finally:
        store.close()

    now_ns = time.time_ns()
    TradeStore.upsert_open_position_checkpoint(
        db_path,
        strategy_id="POLY-PURE-BTC15M",
        condition_id="0xckpt_active_1",
        symbol="BTC",
        interval_mins=15,
        window_start_ns=now_ns - 180_000_000_000,
        window_end_ns=now_ns + 720_000_000_000,
        up_shares=25.0,
        dn_shares=5.0,
        merged_shares=5.0,
        total_cost=19.5,
        total_fees=0.05,
        side_traded="UP",
        spot_open=84300.0,
        maker_fills=2,
        taker_fills=0,
        flips=0,
        dominant_vwap=0.64,
        tp_cycles=1,
        pending_redeem_usdc=5.0,
    )

    TradeStore.record_maintenance_run(
        db_path,
        {
            "trigger": "scheduled_daily_0600",
            "ok": True,
            "duration_sec": 9.8,
            "wallet_equity_before_usdc": 1000.0,
            "wallet_equity_after_usdc": 1018.5,
            "redeem_sweep": {"redeemed_count": 2, "redeemed_usdc": 18.5},
            "prune_result": {"tape_deleted": 4200},
            "backup_result": {"backup_path": "/tmp/trades_backup.db"},
            "env_audit": {"grade": "A", "score": 97},
        },
    )


def test_demo_fallback_all_endpoints_and_risk_controls(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.db"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "demo_tearsheet.html").write_text(
        "<html><body><h1>Tearsheet</h1></body></html>", encoding="utf-8"
    )

    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        db_path=missing_db,
        demo_fallback=True,
        reports_dir=reports_dir,
    )
    client = TestClient(app)

    # 1. Health
    r = client.get("/api/health")
    assert r.status_code == 200
    health = r.json()
    assert health["status"] == "ok"
    assert health["version"] == "1.0.0"
    assert health["service_name"] == "poly-mm-btc-hybrid"
    assert health["data_source"] == "demo"
    assert health["db_exists"] is False

    # 2. Overview across ALL / LIVE / PAPER
    r_all = client.get("/api/overview?mode=ALL")
    assert r_all.status_code == 200
    ov_all = r_all.json()
    assert ov_all["data_source"] == "demo"
    assert ov_all["mode_filter"] == "ALL"
    kpis = ov_all["kpis"]
    assert kpis["live_strategy_count"] == 6
    assert kpis["paper_strategy_count"] == 3
    assert kpis["open_checkpoints"] == 2
    assert abs(kpis["net_pnl"] - (kpis["live_net_pnl"] + kpis["paper_net_pnl"])) < 1e-3
    assert len(ov_all["equity_curve"]) >= 30
    assert len(ov_all["strategies"]) == 9
    assert len(ov_all["open_checkpoints"]) == 2
    assert len(ov_all["recent_windows"]) > 0

    r_live = client.get("/api/overview?mode=LIVE")
    assert r_live.status_code == 200
    ov_live = r_live.json()
    assert ov_live["mode_filter"] == "LIVE"
    assert len(ov_live["strategies"]) == 6
    assert abs(ov_live["kpis"]["net_pnl"] - ov_live["kpis"]["live_net_pnl"]) < 1e-3

    r_paper = client.get("/api/overview?mode=PAPER")
    assert r_paper.status_code == 200
    assert len(r_paper.json()["strategies"]) == 3

    # Invalid mode returns 400
    assert client.get("/api/overview?mode=INVALID").status_code == 400

    # 3. Strategies list & detail
    r_strats = client.get("/api/strategies")
    assert r_strats.status_code == 200
    strats = r_strats.json()
    assert strats["data_source"] == "demo"
    assert strats["total"] == 9
    assert strats["live_count"] == 6
    assert strats["paper_count"] == 3
    ids = [s["strategy_id"] for s in strats["strategies"]]
    assert "POLY-PURE-BTC15M" in ids
    assert "POLY-HAR-BTC60M" in ids
    assert "POLY-PAPER-SOL5M" in ids

    r_detail = client.get("/api/strategies/POLY-PURE-BTC15M")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert detail["data_source"] == "demo"
    assert detail["strategy"]["strategy_id"] == "POLY-PURE-BTC15M"
    assert detail["params"]["symbol"] == "BTC"
    assert len(detail["equity_curve"]) > 0
    assert len(detail["recent_windows"]) > 0
    assert len(detail["recent_fills"]) > 0

    assert client.get("/api/strategies/DOES-NOT-EXIST").status_code == 404

    # 4. Trades (windows + fills)
    r_tw = client.get("/api/trades?tab=windows&mode=LIVE&limit=5&offset=0")
    assert r_tw.status_code == 200
    tw = r_tw.json()
    assert tw["data_source"] == "demo"
    assert tw["tab"] == "windows"
    assert tw["total"] >= 5
    assert len(tw["windows"]) == 5
    assert tw["fills"] == []

    r_tf = client.get("/api/trades?tab=fills&symbol=BTC&limit=10&offset=0")
    assert r_tf.status_code == 200
    tf = r_tf.json()
    assert tf["tab"] == "fills"
    assert len(tf["fills"]) == 10
    assert all(f["symbol"] == "BTC" for f in tf["fills"])

    # 5. Checkpoints
    r_ckpt = client.get("/api/checkpoints")
    assert r_ckpt.status_code == 200
    ckpt = r_ckpt.json()
    assert ckpt["data_source"] == "demo"
    assert ckpt["count"] == 2
    assert len(ckpt["checkpoints"]) == 2

    # 6. Risk + demo demote/promote overlay
    r_risk = client.get("/api/risk")
    assert r_risk.status_code == 200
    risk = r_risk.json()
    assert risk["data_source"] == "demo"
    assert len(risk["decisions"]) == 6
    assert set(risk["decisions"][0].keys()) == EXPECTED_RISK_DECISION_KEYS
    assert len(risk["events"]) == 5

    # Demote in demo mode -> in-memory overlay, does not create missing_db
    r_dem = client.post(
        "/api/risk/POLY-PURE-BTC15M/demote",
        json={"reason": "demo_manual_test"},
    )
    assert r_dem.status_code == 200
    dem = r_dem.json()
    assert dem["ok"] is True
    assert dem["action"] == "demote"
    assert dem["new_tier"] == "DEMOTED_PAPER"
    assert dem["data_source"] == "demo"
    assert not missing_db.exists()

    risk_after_dem = client.get("/api/risk").json()
    dec_map = {d["strategy_id"]: d for d in risk_after_dem["decisions"]}
    assert dec_map["POLY-PURE-BTC15M"]["tier"] == "DEMOTED_PAPER"
    assert dec_map["POLY-PURE-BTC15M"]["demoted_to_paper"] is True
    assert dec_map["POLY-PURE-BTC15M"]["allocated_budget_pct"] == 0.0
    assert risk_after_dem["events"][0]["new_tier"] == "DEMOTED_PAPER"

    # Promote back to probation in demo mode
    r_pro = client.post(
        "/api/risk/POLY-PURE-BTC15M/promote",
        json={"reason": "demo_promote_test"},
    )
    assert r_pro.status_code == 200
    pro = r_pro.json()
    assert pro["ok"] is True
    assert pro["action"] == "promote"
    assert pro["new_tier"] == "SMALL_LOSS"
    assert pro["data_source"] == "demo"

    risk_after_pro = client.get("/api/risk").json()
    dec_map_pro = {d["strategy_id"]: d for d in risk_after_pro["decisions"]}
    assert dec_map_pro["POLY-PURE-BTC15M"]["tier"] == "SMALL_LOSS"
    assert dec_map_pro["POLY-PURE-BTC15M"]["manual_override"] == "PROBATION"

    assert client.post("/api/risk/UNKNOWN-STRAT/demote").status_code == 404
    assert client.post("/api/risk/UNKNOWN-STRAT/promote").status_code == 404

    # 7. Ops & reports
    r_ops = client.get("/api/ops")
    assert r_ops.status_code == 200
    ops = r_ops.json()
    assert ops["data_source"] == "demo"
    assert ops["server"]["open_checkpoints"] == 2
    assert ops["latency"] is not None
    assert len(ops["latency"]["endpoints"]) == 6
    assert len(ops["maintenance_runs"]) == 5
    assert len(ops["reports"]) == 1
    assert ops["reports"][0]["name"] == "demo_tearsheet.html"


def test_demo_fallback_on_empty_sqlite_vs_no_demo(tmp_path: Path) -> None:
    empty_db = tmp_path / "empty.db"
    TradeStore.ensure_risk_tables(empty_db)

    # demo_fallback=True with 0 window_results -> demo mode
    client_demo = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, db_path=empty_db, demo_fallback=True)
    )
    assert client_demo.get("/api/health").json()["data_source"] == "demo"
    assert client_demo.get("/api/health").json()["db_exists"] is True

    # demo_fallback=False with 0 window_results -> sqlite mode (empty data)
    client_real = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, db_path=empty_db, demo_fallback=False)
    )
    assert client_real.get("/api/health").json()["data_source"] == "sqlite"
    ov = client_real.get("/api/overview").json()
    assert ov["data_source"] == "sqlite"
    assert ov["kpis"]["total_windows"] == 0
    assert ov["kpis"]["net_pnl"] == 0.0
    assert ov["equity_curve"] == []


def test_real_sqlite_mode_kpis_filtering_and_risk_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "trades.db"
    _populate_test_db(db_path)

    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        db_path=db_path,
        wallet_equity_usdc=1000.0,
        demo_fallback=True,  # Must automatically switch to sqlite when rows exist!
    )
    client = TestClient(app)

    # Health reports sqlite
    health = client.get("/api/health").json()
    assert health["data_source"] == "sqlite"
    assert health["db_exists"] is True

    # Overview KPIs match populated SQLite rows exactly
    ov = client.get("/api/overview?mode=ALL").json()
    assert ov["data_source"] == "sqlite"
    k = ov["kpis"]
    assert k["total_windows"] == 4
    assert k["traded_windows"] == 4
    assert k["wins"] == 3
    assert k["losses"] == 1
    assert abs(k["live_net_pnl"] - 22.0) < 1e-4
    assert abs(k["paper_net_pnl"] - 5.6) < 1e-4
    assert abs(k["net_pnl"] - 27.6) < 1e-4
    assert abs(k["merged_shares"] - 9.0) < 1e-4
    assert k["total_fills"] == 4
    assert k["maker_fills"] == 2
    assert k["taker_fills"] == 2
    assert abs(k["maker_ratio_pct"] - 50.0) < 1e-4
    assert abs(k["win_rate_pct"] - 75.0) < 1e-4
    # gross profit = 16 + 10 + 5.6 = 31.6, gross loss = 4.0 -> PF = 7.9
    assert abs(k["profit_factor"] - 7.9) < 1e-2
    assert k["open_checkpoints"] == 1
    assert k["wallet_equity_usdc"] == 1000.0
    assert len(ov["equity_curve"]) == 4

    # Trades filtering & pagination
    tw_live = client.get(
        "/api/trades?tab=windows&mode=LIVE&strategy_id=POLY-PURE-BTC15M&limit=1&offset=0"
    ).json()
    assert tw_live["data_source"] == "sqlite"
    assert tw_live["total"] == 2
    assert len(tw_live["windows"]) == 1
    assert tw_live["windows"][0]["condition_id"] == "0xcond_live_2"

    tw_page2 = client.get(
        "/api/trades?tab=windows&mode=LIVE&strategy_id=POLY-PURE-BTC15M&limit=1&offset=1"
    ).json()
    assert tw_page2["total"] == 2
    assert tw_page2["windows"][0]["condition_id"] == "0xcond_live_1"

    tf_search = client.get("/api/trades?tab=fills&symbol=ETH&q=ord-paper").json()
    assert tf_search["total"] == 1
    assert tf_search["fills"][0]["order_id"] == "ord-paper-1"
    assert tf_search["fills"][0]["mode"] == "PAPER"

    # Strategy detail
    detail = client.get("/api/strategies/POLY-PURE-BTC15M").json()
    assert detail["data_source"] == "sqlite"
    assert detail["strategy"]["trades"] == 2
    assert detail["strategy"]["wins"] == 1
    assert detail["strategy"]["losses"] == 1
    assert abs(detail["strategy"]["net_pnl"] - 12.0) < 1e-4
    assert len(detail["recent_windows"]) == 2
    assert len(detail["recent_fills"]) == 2
    assert client.get("/api/strategies/NONEXISTENT").status_code == 404

    # Checkpoints
    ckpt = client.get("/api/checkpoints").json()
    assert ckpt["data_source"] == "sqlite"
    assert ckpt["count"] == 1
    assert ckpt["checkpoints"][0]["condition_id"] == "0xckpt_active_1"

    # Ops real maintenance runs
    ops = client.get("/api/ops").json()
    assert ops["data_source"] == "sqlite"
    assert ops["latency"] is None
    assert len(ops["maintenance_runs"]) == 1
    assert ops["maintenance_runs"][0]["redeemed_usdc"] == 18.5
    assert ops["maintenance_runs"][0]["env_grade"] == "A"

    # Risk demote persists to real SQLite
    r_dem = client.post(
        "/api/risk/POLY-HAR-BTC60M/demote",
        json={"reason": "sqlite_manual_demote"},
    )
    assert r_dem.status_code == 200
    assert r_dem.json()["data_source"] == "sqlite"
    assert r_dem.json()["new_tier"] == "DEMOTED_PAPER"

    persisted = TradeStore.query_strategy_risk_states(db_path)
    assert persisted["POLY-HAR-BTC60M"].tier.value == "DEMOTED_PAPER"
    assert persisted["POLY-HAR-BTC60M"].manual_override == "FORCE_PAPER"

    risk_data = client.get("/api/risk").json()
    assert risk_data["data_source"] == "sqlite"
    har_dec = next(d for d in risk_data["decisions"] if d["strategy_id"] == "POLY-HAR-BTC60M")
    assert har_dec["tier"] == "DEMOTED_PAPER"
    assert har_dec["demoted_to_paper"] is True
    assert risk_data["events"][0]["strategy_id"] == "POLY-HAR-BTC60M"
    assert risk_data["events"][0]["new_tier"] == "DEMOTED_PAPER"

    # Verify exact StrategyRiskDecision.to_dict() key parity
    expected_keys = (
        set(StrategyRiskDecision.__annotations__.keys())
        | {
            "trades",
            "wins",
            "losses",
            "net_pnl",
            "roi",
            "rolling_pnl",
            "rolling_roi",
            "drawdown_usdc",
            "consecutive_losses",
        }
    ) - {"metrics"}
    assert set(har_dec.keys()) == expected_keys

    # Risk promote persists probation state to real SQLite
    r_pro = client.post(
        "/api/risk/POLY-HAR-BTC60M/promote",
        json={"reason": "sqlite_manual_promote"},
    )
    assert r_pro.status_code == 200
    assert r_pro.json()["new_tier"] == "SMALL_LOSS"

    persisted2 = TradeStore.query_strategy_risk_states(db_path)
    assert persisted2["POLY-HAR-BTC60M"].tier.value == "SMALL_LOSS"
    assert persisted2["POLY-HAR-BTC60M"].manual_override == "PROBATION"

    events = TradeStore.query_recent_risk_events(db_path, limit=5)
    assert len(events) == 2
    assert events[0]["new_tier"] == "SMALL_LOSS"
    assert events[1]["new_tier"] == "DEMOTED_PAPER"


def test_ops_latency_endpoint_caches_result(tmp_path: Path, monkeypatch) -> None:
    fake_report = NetworkLatencyReport(
        timestamp_utc="2026-04-06T00:00:00+00:00",
        proxy_url=None,
        clock_skew_ms=8.5,
        clock_source="Binance Spot /time",
        endpoints=[
            EndpointLatency(
                name="Polymarket CLOB /ok",
                url="https://clob.polymarket.com/ok",
                samples=2,
                successes=2,
                tcp_p50_ms=12.0,
                tls_p50_ms=18.0,
                ttfb_min_ms=32.0,
                ttfb_p50_ms=35.0,
                ttfb_p95_ms=38.0,
                ttfb_max_ms=38.0,
                jitter_ms=3.0,
                http_status=200,
            )
        ],
    )
    monkeypatch.setattr(
        "poly_mm.api.queries.run_network_latency_suite",
        lambda samples=2: fake_report,
    )

    db_path = tmp_path / "empty.db"
    TradeStore.ensure_risk_tables(db_path)
    client = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, db_path=db_path, demo_fallback=False)
    )
    assert client.get("/api/ops").json()["latency"] is None

    r = client.post("/api/ops/latency")
    assert r.status_code == 200
    lat = r.json()
    assert lat["clock_skew_ms"] == 8.5
    assert lat["endpoints"][0]["ok_rate"] == 1.0

    # Cached in GET /api/ops
    assert client.get("/api/ops").json()["latency"]["clock_skew_ms"] == 8.5


def test_reports_serving_and_path_traversal_protection(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "valid_report.html").write_text("<html><body>OK</body></html>", encoding="utf-8")
    (reports_dir / "notes.txt").write_text("secret", encoding="utf-8")
    (tmp_path / "outside.html").write_text("<html>outside</html>", encoding="utf-8")

    client = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            db_path=tmp_path / "missing.db",
            reports_dir=reports_dir,
        )
    )

    # Listing returns only .html inside reports_dir
    r_list = client.get("/api/reports")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 1
    assert r_list.json()["reports"][0]["name"] == "valid_report.html"

    # Valid HTML report served
    r_ok = client.get("/api/reports/valid_report.html")
    assert r_ok.status_code == 200
    assert "text/html" in r_ok.headers["content-type"]
    assert "OK" in r_ok.text

    # Missing HTML returns 404
    assert client.get("/api/reports/missing.html").status_code == 404

    # Non-HTML file rejected with 400
    assert client.get("/api/reports/notes.txt").status_code == 400

    # Path traversal attacks blocked (never 200)
    for bad_path in (
        "/api/reports/../../etc/passwd",
        "/api/reports/%2e%2e/%2e%2e/etc/passwd",
        "/api/reports/..%2foutside.html",
        "/api/reports/sub/../../outside.html",
    ):
        resp = client.get(bad_path)
        assert resp.status_code in {400, 404}, (
            f"Expected 400/404 for {bad_path}, got {resp.status_code}"
        )


def test_cors_and_static_dir_fallback(tmp_path: Path) -> None:
    static_dir = tmp_path / "web_out"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>Poly-MM UI</body></html>", encoding="utf-8")

    client = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            db_path=tmp_path / "missing.db",
            static_dir=static_dir,
        )
    )

    # CORS header for localhost:3000
    r_cors = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r_cors.status_code == 200
    assert r_cors.headers.get("access-control-allow-origin") == "http://localhost:3000"

    # Static root served while /api routes take precedence
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Poly-MM UI" in r_root.text
    assert client.get("/api/health").status_code == 200


def test_top_level_poly_mm_import_does_not_eagerly_import_fastapi() -> None:
    code = (
        "import sys; import poly_mm; "
        "assert 'fastapi' not in sys.modules, 'fastapi eagerly imported!'; "
        "assert 'uvicorn' not in sys.modules, 'uvicorn eagerly imported!'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "OK"


def test_cli_web_and_console_help() -> None:
    runner = CliRunner()
    for cmd in ("web", "console"):
        res = runner.invoke(cli_app, [cmd, "--help"])
        assert res.exit_code == 0, res.output
        assert "--manifest" in res.output
        assert "--db-path" in res.output
        assert "--host" in res.output
        assert "--port" in res.output
        assert "--wallet" in res.output
        assert "--demo" in res.output
        assert "--static-dir" in res.output
        assert "--reload" in res.output
