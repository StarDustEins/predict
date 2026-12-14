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
from poly_mm.risk_allocator import (
    BetSizeMode,
    PersistedRiskState,
    PortfolioRiskConfig,
    RiskTier,
    StrategyPerformanceMetrics,
    StrategyRiskDecision,
    evaluate_portfolio_risk,
)
from poly_mm.storage import TradeStore

DEFAULT_MANIFEST = Path("config/research/live_service_btc_hybrid_1h_har.json")

#: DSN that is guaranteed unreachable: simulates a missing/disconnected ledger.
UNREACHABLE_DSN = "postgresql://postgres:poly_mm@127.0.0.1:59999/poly_mm_unreachable"

EXPECTED_RISK_DECISION_KEYS = {
    "strategy_id",
    "label",
    "mode",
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
    "operator_quota_pct",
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


def _populate_test_db(dsn: str) -> None:
    store = TradeStore(dsn)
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
        dsn,
        strategy_id="POLY-HAR-BTC60M",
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
        dsn,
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
    missing_db = UNREACHABLE_DSN
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "demo_tearsheet.html").write_text(
        "<html><body><h1>Tearsheet</h1></body></html>", encoding="utf-8"
    )

    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=missing_db,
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
    assert kpis["live_strategy_count"] == 7
    assert kpis["paper_strategy_count"] == 21
    assert kpis["open_checkpoints"] == 2
    assert abs(kpis["net_pnl"] - (kpis["live_net_pnl"] + kpis["paper_net_pnl"])) < 1e-3
    assert len(ov_all["equity_curve"]) >= 20
    assert len(ov_all["strategies"]) == 28
    assert len(ov_all["open_checkpoints"]) == 2
    assert len(ov_all["recent_windows"]) > 0

    r_live = client.get("/api/overview?mode=LIVE")
    assert r_live.status_code == 200
    ov_live = r_live.json()
    assert ov_live["mode_filter"] == "LIVE"
    assert len(ov_live["strategies"]) == 7
    assert abs(ov_live["kpis"]["net_pnl"] - ov_live["kpis"]["live_net_pnl"]) < 1e-3

    r_paper = client.get("/api/overview?mode=PAPER")
    assert r_paper.status_code == 200
    assert len(r_paper.json()["strategies"]) == 21

    # Invalid mode returns 400
    assert client.get("/api/overview?mode=INVALID").status_code == 400

    # 3. Strategies list & detail
    r_strats = client.get("/api/strategies")
    assert r_strats.status_code == 200
    strats = r_strats.json()
    assert strats["data_source"] == "demo"
    assert strats["total"] == 28
    assert strats["live_count"] == 7
    assert strats["paper_count"] == 21
    ids = [s["strategy_id"] for s in strats["strategies"]]
    assert "POLY-PURE-BTC15M" in ids
    assert "POLY-HAR-BTC60M" in ids
    assert "POLY-HAR-BTC4H" in ids
    assert "POLY-ALMACH-BTC5M" in ids
    assert "POLY-PAPER-V2BTC5M" in ids
    assert "POLY-PAPER-V2ETH5M" in ids
    assert "POLY-PAPER-V2BTC15M" in ids
    assert "POLY-PAPER-V2ETH15M" in ids
    assert "POLY-PAPER-C1FLB15M" in ids
    assert "POLY-PAPER-APEX15M" in ids
    assert "POLY-PAPER-APEX1H" in ids
    assert "POLY-PAPER-APEX4H" in ids
    assert "POLY-PAPER-CREV15MV2" in ids
    assert "copy-follow" in ids
    copy_row = next(s for s in strats["strategies"] if s["strategy_id"] == "copy-follow")
    assert copy_row["label"] == "跟单"
    assert copy_row["strategy_type"] == "copy_follow"
    assert copy_row["mode"] == "live"

    r_copy = client.get("/api/strategies/copy-follow")
    assert r_copy.status_code == 200
    assert r_copy.json()["strategy"]["label"] == "跟单"
    r_pause = client.post("/api/strategies/copy-follow/pause")
    assert r_pause.status_code == 200
    assert r_pause.json()["ok"] is False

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
    for c in ckpt["checkpoints"]:
        assert c["mode"] in {"LIVE", "PAPER"}
        assert c["strategy_label"]

    # 6. Risk + demo demote/promote overlay
    r_risk = client.get("/api/risk")
    assert r_risk.status_code == 200
    risk = r_risk.json()
    assert risk["data_source"] == "demo"
    assert len(risk["decisions"]) == 6
    assert set(risk["decisions"][0].keys()) == EXPECTED_RISK_DECISION_KEYS
    assert all(d["mode"] == "LIVE" for d in risk["decisions"])
    assert len(risk["events"]) == 5

    # Demote in demo mode -> in-memory overlay, does not create missing_db
    r_dem = client.post(
        "/api/risk/POLY-HAR-BTC60M/demote",
        json={"reason": "demo_manual_test"},
    )
    assert r_dem.status_code == 200
    dem = r_dem.json()
    assert dem["ok"] is True
    assert dem["action"] == "demote"
    assert dem["new_tier"] == "DEMOTED_PAPER"
    assert dem["data_source"] == "demo"
    assert client.get("/api/health").json()["db_exists"] is False

    risk_after_dem = client.get("/api/risk").json()
    dec_map = {d["strategy_id"]: d for d in risk_after_dem["decisions"]}
    assert dec_map["POLY-HAR-BTC60M"]["tier"] == "DEMOTED_PAPER"
    assert dec_map["POLY-HAR-BTC60M"]["demoted_to_paper"] is True
    assert dec_map["POLY-HAR-BTC60M"]["allocated_budget_pct"] == 0.0
    assert risk_after_dem["events"][0]["new_tier"] == "DEMOTED_PAPER"

    # Promote back to probation in demo mode
    r_pro = client.post(
        "/api/risk/POLY-HAR-BTC60M/promote",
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
    assert dec_map_pro["POLY-HAR-BTC60M"]["tier"] == "SMALL_LOSS"
    assert dec_map_pro["POLY-HAR-BTC60M"]["manual_override"] == "PROBATION"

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


def test_demo_fallback_on_empty_pg_vs_no_demo(pg_dsn: str) -> None:
    TradeStore.ensure_risk_tables(pg_dsn)

    # demo_fallback=True with 0 window_results -> demo mode
    client_demo = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, pg_dsn=pg_dsn, demo_fallback=True)
    )
    assert client_demo.get("/api/health").json()["data_source"] == "demo"
    assert client_demo.get("/api/health").json()["db_exists"] is True

    # demo_fallback=False with 0 window_results -> pg mode (empty data)
    client_real = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, pg_dsn=pg_dsn, demo_fallback=False)
    )
    assert client_real.get("/api/health").json()["data_source"] == "pg"
    ov = client_real.get("/api/overview").json()
    assert ov["data_source"] == "pg"
    assert ov["kpis"]["total_windows"] == 0
    assert ov["kpis"]["net_pnl"] == 0.0
    assert ov["equity_curve"] == []


def test_real_pg_mode_kpis_filtering_and_risk_persistence(pg_dsn: str) -> None:
    _populate_test_db(pg_dsn)

    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=pg_dsn,
        wallet_equity_usdc=1000.0,
        demo_fallback=True,  # Must automatically switch to pg when rows exist!
    )
    client = TestClient(app)

    # Health reports pg
    health = client.get("/api/health").json()
    assert health["data_source"] == "pg"
    assert health["db_exists"] is True

    # Overview KPIs match populated PG rows exactly
    ov = client.get("/api/overview?mode=ALL").json()
    assert ov["data_source"] == "pg"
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
    assert abs(k["participation_pct"] - 100.0) < 1e-6
    # gross profit = 16 + 10 + 5.6 = 31.6, gross loss = 4.0 -> PF = 7.9
    assert abs(k["profit_factor"] - 7.9) < 1e-2
    assert k["open_checkpoints"] == 1
    assert k["wallet_equity_usdc"] == 1000.0
    assert len(ov["equity_curve"]) == 4

    # Trades filtering & pagination
    tw_live = client.get(
        "/api/trades?tab=windows&mode=LIVE&strategy_id=POLY-PURE-BTC15M&limit=1&offset=0"
    ).json()
    assert tw_live["data_source"] == "pg"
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

    # Strategy detail (HAR-1h is active LIVE in manifest; PURE-15M is in defensive PAPER)
    detail = client.get("/api/strategies/POLY-HAR-BTC60M").json()
    assert detail["data_source"] == "pg"
    assert detail["strategy"]["trades"] == 1
    assert detail["strategy"]["wins"] == 1
    assert detail["strategy"]["losses"] == 0
    assert abs(detail["strategy"]["net_pnl"] - 10.0) < 1e-4
    assert detail["strategy"]["settled_windows"] == 1
    assert detail["strategy"]["participation_trades"] == 1
    assert abs(detail["strategy"]["participation_pct"] - 100.0) < 1e-6
    assert detail["strategy"]["in_position"] is True
    by_id = {row["strategy_id"]: row for row in ov["strategies"]}
    # Slot is paper now; the LIVE rows above stay on the LIVE book.
    assert by_id["POLY-PURE-BTC15M"]["mode"] == "paper"
    assert by_id["POLY-PURE-BTC15M"]["settled_windows"] == 0
    assert by_id["POLY-PURE-BTC15M"]["participation_pct"] is None
    assert by_id["POLY-PAPER-V2BTC5M"]["participation_pct"] is None
    assert len(detail["recent_windows"]) == 1
    assert len(detail["recent_fills"]) == 1
    assert client.get("/api/strategies/NONEXISTENT").status_code == 404

    # Checkpoints
    ckpt = client.get("/api/checkpoints").json()
    assert ckpt["data_source"] == "pg"
    assert ckpt["count"] == 1
    assert ckpt["checkpoints"][0]["condition_id"] == "0xckpt_active_1"
    assert ckpt["checkpoints"][0]["mode"] == "LIVE"
    assert ckpt["checkpoints"][0]["strategy_label"]
    assert ov["open_checkpoints"][0]["mode"] == "LIVE"

    # Ops real maintenance runs
    ops = client.get("/api/ops").json()
    assert ops["data_source"] == "pg"
    assert ops["latency"] is None
    assert len(ops["maintenance_runs"]) == 1
    assert ops["maintenance_runs"][0]["redeemed_usdc"] == 18.5
    assert ops["maintenance_runs"][0]["env_grade"] == "A"

    # Risk demote persists to real PG ledger
    r_dem = client.post(
        "/api/risk/POLY-HAR-BTC60M/demote",
        json={"reason": "pg_manual_demote"},
    )
    assert r_dem.status_code == 200
    assert r_dem.json()["data_source"] == "pg"
    assert r_dem.json()["new_tier"] == "DEMOTED_PAPER"

    persisted = TradeStore.query_strategy_risk_states(pg_dsn)
    assert persisted["POLY-HAR-BTC60M"].tier.value == "DEMOTED_PAPER"
    assert persisted["POLY-HAR-BTC60M"].manual_override == "FORCE_PAPER"

    risk_data = client.get("/api/risk").json()
    assert risk_data["data_source"] == "pg"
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
            "mode",
        }
    ) - {"metrics"}
    assert set(har_dec.keys()) == expected_keys

    # Risk promote persists probation state to real PG ledger
    r_pro = client.post(
        "/api/risk/POLY-HAR-BTC60M/promote",
        json={"reason": "pg_manual_promote"},
    )
    assert r_pro.status_code == 200
    assert r_pro.json()["new_tier"] == "SMALL_LOSS"

    persisted2 = TradeStore.query_strategy_risk_states(pg_dsn)
    assert persisted2["POLY-HAR-BTC60M"].tier.value == "SMALL_LOSS"
    assert persisted2["POLY-HAR-BTC60M"].manual_override == "PROBATION"

    events = TradeStore.query_recent_risk_events(pg_dsn, limit=5)
    assert len(events) == 2
    assert events[0]["new_tier"] == "SMALL_LOSS"
    assert events[1]["new_tier"] == "DEMOTED_PAPER"


def _record_window(
    store: TradeStore,
    *,
    mode: str,
    strategy_id: str,
    condition_id: str,
    total_cost: float,
    net_pnl: float,
    symbol: str = "BTC",
    interval_mins: int = 5,
) -> None:
    store.record_window_result(
        mode=mode,
        strategy_id=strategy_id,
        symbol=symbol,
        interval_mins=interval_mins,
        condition_id=condition_id,
        winner="UP",
        resolution_source="polymarket_clob",
        side_traded="UP" if total_cost > 0 else "",
        spot_open=100.0,
        spot_close=101.0,
        up_shares=1.0 if total_cost > 0 else 0.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=total_cost,
        total_fees=0.0,
        payout=total_cost + net_pnl,
        net_pnl=net_pnl,
        cumulative_pnl=net_pnl,
        maker_fills=0,
        taker_fills=1 if total_cost > 0 else 0,
        flips=0,
    )


def test_participation_uses_flat_windows_as_the_denominator(pg_dsn: str) -> None:
    store = TradeStore(pg_dsn)
    try:
        _record_window(
            store,
            mode="LIVE",
            strategy_id="POLY-HAR-BTC60M",
            condition_id="0xhar_trade",
            total_cost=10.0,
            net_pnl=2.0,
            interval_mins=60,
        )
        _record_window(
            store,
            mode="LIVE",
            strategy_id="POLY-HAR-BTC60M",
            condition_id="0xhar_flat_1",
            total_cost=0.0,
            net_pnl=0.0,
            interval_mins=60,
        )
        _record_window(
            store,
            mode="LIVE",
            strategy_id="POLY-HAR-BTC60M",
            condition_id="0xhar_flat_2",
            total_cost=0.0,
            net_pnl=0.0,
            interval_mins=60,
        )
        _record_window(
            store,
            mode="PAPER",
            strategy_id="POLY-PAPER-V2BTC5M",
            condition_id="0xv2_trade",
            total_cost=5.0,
            net_pnl=1.0,
        )
        _record_window(
            store,
            mode="PAPER",
            strategy_id="POLY-PAPER-V2BTC5M",
            condition_id="0xv2_flat",
            total_cost=0.0,
            net_pnl=0.0,
        )
        store.flush(timeout_sec=5.0)
    finally:
        store.close()

    client = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            pg_dsn=pg_dsn,
            wallet_equity_usdc=1000.0,
            demo_fallback=False,
        )
    )
    overview = client.get("/api/overview?mode=ALL").json()
    kpis = overview["kpis"]
    assert kpis["total_windows"] == 5
    assert kpis["traded_windows"] == 2
    assert abs(kpis["participation_pct"] - 40.0) < 1e-6

    by_id = {
        row["strategy_id"]: row
        for row in client.get("/api/strategies").json()["strategies"]
    }
    har = by_id["POLY-HAR-BTC60M"]
    assert har["trades"] == 1
    assert har["settled_windows"] == 3
    assert har["participation_trades"] == 1
    assert abs(har["participation_pct"] - 33.33) < 1e-6
    assert har["last_settled_at_bj"]

    v2 = by_id["POLY-PAPER-V2BTC5M"]
    assert v2["mode"] == "paper"
    assert v2["settled_windows"] == 2
    assert v2["participation_trades"] == 1
    assert abs(v2["participation_pct"] - 50.0) < 1e-6

    untouched = by_id["POLY-PAPER-V2ETH5M"]
    assert untouched["settled_windows"] == 0
    assert untouched["participation_trades"] == 0
    assert untouched["participation_pct"] is None


def test_ops_latency_endpoint_caches_result(pg_dsn: str, monkeypatch) -> None:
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

    TradeStore.ensure_risk_tables(pg_dsn)
    client = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, pg_dsn=pg_dsn, demo_fallback=False)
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
            pg_dsn=UNREACHABLE_DSN,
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
            pg_dsn=UNREACHABLE_DSN,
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


def test_static_next_export_routes_alongside_api(tmp_path: Path) -> None:
    static_dir = tmp_path / "web_out"
    static_dir.mkdir()
    (static_dir / "index.html").write_text(
        "<html><body>Overview Page</body></html>", encoding="utf-8"
    )
    (static_dir / "strategies").mkdir()
    (static_dir / "strategies" / "index.html").write_text(
        "<html><body>Strategies Page</body></html>", encoding="utf-8"
    )
    # Default (non-trailingSlash) Next.js export layout: risk.html
    (static_dir / "risk.html").write_text(
        "<html><body>Risk Page</body></html>", encoding="utf-8"
    )

    client = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            pg_dsn=UNREACHABLE_DSN,
            static_dir=static_dir,
        )
    )

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Overview Page" in r_root.text

    r_strats = client.get("/strategies/")
    assert r_strats.status_code == 200
    assert "Strategies Page" in r_strats.text

    # No trailing slash -> redirected to directory index, then served
    r_strats_noslash = client.get("/strategies")
    assert r_strats_noslash.status_code == 200
    assert "Strategies Page" in r_strats_noslash.text

    r_risk = client.get("/risk")
    assert r_risk.status_code == 200
    assert "Risk Page" in r_risk.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert client.get("/api/strategies").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200

    # Unknown pages and unknown API paths 404 instead of leaking the UI shell
    assert client.get("/does-not-exist/").status_code == 404
    r_api_missing = client.get("/api/does-not-exist")
    assert r_api_missing.status_code == 404
    assert r_api_missing.json() == {"detail": "Not Found"}


def test_wallet_equity_auto_resolves_from_pg(pg_dsn: str, pg_dsn_factory) -> None:
    _populate_test_db(pg_dsn)

    # No explicit wallet -> falls back to latest maintenance_runs.wallet_after_usdc
    client = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, pg_dsn=pg_dsn, demo_fallback=True)
    )
    ov = client.get("/api/overview").json()
    assert ov["data_source"] == "pg"
    assert ov["kpis"]["wallet_equity_usdc"] == 1018.5
    risk = client.get("/api/risk").json()
    assert risk["wallet_equity_usdc"] == 1018.5
    assert all(d["mode"] == "LIVE" for d in risk["decisions"])
    assert any(d["allocated_budget_usdc"] is not None for d in risk["decisions"])
    live_strats = [s for s in ov["strategies"] if s["mode"] == "live"]
    assert any(s["allocated_budget_usdc"] is not None for s in live_strats)

    # risk_tier_events.wallet_equity_usdc takes priority over maintenance_runs
    TradeStore.record_risk_tier_event(
        pg_dsn,
        strategy_id="POLY-PURE-BTC15M",
        prev_tier=None,
        new_tier="WARMUP",
        allocated_budget_pct=0.1,
        bet_size_mode="PERCENTAGE",
        reason="test_event",
        wallet_equity_usdc=1234.56,
    )
    assert client.get("/api/overview").json()["kpis"]["wallet_equity_usdc"] == 1234.56

    # Explicit wallet always wins
    explicit = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            pg_dsn=pg_dsn,
            wallet_equity_usdc=500.0,
        )
    )
    assert explicit.get("/api/overview").json()["kpis"]["wallet_equity_usdc"] == 500.0

    # Empty DB with no recorded equity -> None
    empty_dsn = pg_dsn_factory()
    TradeStore.ensure_risk_tables(empty_dsn)
    empty_client = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, pg_dsn=empty_dsn, demo_fallback=False)
    )
    assert empty_client.get("/api/overview").json()["kpis"]["wallet_equity_usdc"] is None

    # Missing DB -> helper returns None without touching a real ledger
    backend = create_app(
        manifest_path=DEFAULT_MANIFEST, pg_dsn=UNREACHABLE_DSN, demo_fallback=False
    ).state.backend
    assert backend._query_latest_wallet_equity_pg() is None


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


def test_pause_resume_is_idempotent_and_unknown_strategy_is_404(pg_dsn: str) -> None:
    client = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            pg_dsn=pg_dsn,
            demo_fallback=False,
        )
    )
    sid = "POLY-HAR-BTC60M"
    paper_id = "POLY-PURE-BTC15M"

    assert client.post("/api/strategies/NO-SUCH/pause").status_code == 404
    assert client.post("/api/strategies/NO-SUCH/resume").status_code == 404

    first = client.post(f"/api/strategies/{sid}/pause").json()
    assert first["ok"] is True
    assert first["action"] == "pause"
    assert first["paused"] is True
    assert first["new_tier"] == "PAUSED"
    assert "已停止新的实盘建仓" in first["message"]
    stored = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert stored.paused is True
    assert stored.control_only is True

    again = client.post(f"/api/strategies/{sid}/pause").json()
    assert again["ok"] is True
    assert again["paused"] is True
    assert "没有重复变更" in again["message"]

    listed = {
        row["strategy_id"]: row
        for row in client.get("/api/strategies").json()["strategies"]
    }
    assert listed[sid]["paused"] is True
    detail = client.get(f"/api/strategies/{sid}").json()
    assert detail["strategy"]["paused"] is True

    resumed = client.post(f"/api/strategies/{sid}/resume").json()
    assert resumed["ok"] is True
    assert resumed["action"] == "resume"
    assert resumed["paused"] is False
    assert resumed["new_tier"] == "RUNNING"
    assert "已恢复" in resumed["message"]
    assert sid not in TradeStore.query_strategy_risk_states(pg_dsn)

    noop = client.post(f"/api/strategies/{sid}/resume").json()
    assert noop["ok"] is True
    assert noop["paused"] is False
    assert "无需恢复" in noop["message"]

    client.post(f"/api/strategies/{sid}/pause")
    TradeStore.upsert_strategy_risk_state(
        pg_dsn,
        PersistedRiskState(
            strategy_id=sid,
            tier=RiskTier.PROFIT,
            allocated_budget_pct=0.1,
            bet_size_mode=BetSizeMode.PERCENTAGE,
            risk_scale=1.0,
            reason="rebalance",
            updated_at_utc="2026-12-09T00:00:00+00:00",
            paused=False,
            control_only=False,
        ),
    )
    kept = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert kept.tier.value == "PROFIT"
    assert kept.paused is True
    assert kept.control_only is False

    after_profit = client.post(f"/api/strategies/{sid}/resume").json()
    assert after_profit["new_tier"] == "PROFIT"
    assert after_profit["paused"] is False
    kept = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert kept.paused is False
    assert kept.tier.value == "PROFIT"

    demoted = client.post(
        f"/api/risk/{sid}/demote",
        json={"reason": "pause_over_demote"},
    ).json()
    assert demoted["new_tier"] == "DEMOTED_PAPER"
    paused_demoted = client.post(f"/api/strategies/{sid}/pause").json()
    assert paused_demoted["new_tier"] == "DEMOTED_PAPER"
    state = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert state.tier.value == "DEMOTED_PAPER"
    assert state.manual_override == "FORCE_PAPER"
    assert state.paused is True

    cleared = client.post(f"/api/strategies/{sid}/resume").json()
    assert cleared["paused"] is False
    assert "不会恢复实盘建仓" in cleared["message"]
    state = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert state.tier.value == "DEMOTED_PAPER"
    assert state.manual_override == "FORCE_PAPER"
    assert state.paused is False

    promoted = client.post(
        f"/api/risk/{sid}/promote",
        json={"reason": "still_promotes"},
    ).json()
    assert promoted["ok"] is True
    assert promoted["new_tier"] == "SMALL_LOSS"
    assert TradeStore.query_strategy_risk_states(pg_dsn)[sid].manual_override == "PROBATION"

    rejected = client.post(f"/api/risk/{paper_id}/promote").json()
    assert rejected["ok"] is False
    assert rejected["action"] == "promote"
    assert "mode=paper" in rejected["message"]
    assert paper_id not in TradeStore.query_strategy_risk_states(pg_dsn)


def test_quota_pin_rejects_over_cap_and_survives_rebalance(pg_dsn: str) -> None:
    client = TestClient(
        create_app(
            manifest_path=DEFAULT_MANIFEST,
            pg_dsn=pg_dsn,
            demo_fallback=False,
        )
    )
    sid = "POLY-HAR-BTC60M"
    paper_id = "POLY-PURE-BTC15M"

    assert (
        client.post("/api/strategies/NO-SUCH/quota", json={"quota_percent": 16}).status_code
        == 404
    )
    assert client.post(f"/api/strategies/{sid}/quota", json={}).status_code == 400
    assert (
        client.post(
            f"/api/strategies/{sid}/quota",
            json={"quota_percent": "nope"},
        ).status_code
        == 400
    )

    paper = client.post(f"/api/strategies/{paper_id}/quota", json={"quota_percent": 10}).json()
    assert paper["ok"] is False
    assert paper["action"] == "quota"
    assert "纸盘" in paper["message"]
    assert paper_id not in TradeStore.query_strategy_risk_states(pg_dsn)

    too_wide = client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 40}).json()
    assert too_wide["ok"] is False
    assert "上限" in too_wide["message"]

    over_sum = client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 25}).json()
    assert over_sum["ok"] is False
    assert "可部署" in over_sum["message"]
    assert sid not in TradeStore.query_strategy_risk_states(pg_dsn)

    first = client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 16}).json()
    assert first["ok"] is True
    assert first["action"] == "quota"
    assert "16%" in first["message"]
    assert "下一次配额重算" in first["message"]
    stored = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert stored.operator_quota_pct is not None
    assert abs(stored.operator_quota_pct - 0.16) < 1e-6
    assert stored.control_only is True

    again = client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 16}).json()
    assert again["ok"] is True
    assert "没有重复变更" in again["message"]

    TradeStore.upsert_strategy_risk_state(
        pg_dsn,
        PersistedRiskState(
            strategy_id=sid,
            tier=RiskTier.PROFIT,
            allocated_budget_pct=0.18,
            bet_size_mode=BetSizeMode.PERCENTAGE,
            risk_scale=1.0,
            reason="rebalance",
            updated_at_utc="2026-12-09T00:00:00+00:00",
        ),
    )
    kept = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert kept.tier.value == "PROFIT"
    assert kept.control_only is False
    assert kept.operator_quota_pct is not None
    assert abs(kept.operator_quota_pct - 0.16) < 1e-6

    cleared = client.post(f"/api/strategies/{sid}/quota", json={"clear": True}).json()
    assert cleared["ok"] is True
    assert "自动分配" in cleared["message"]
    assert TradeStore.query_strategy_risk_states(pg_dsn)[sid].operator_quota_pct is None

    client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 16})
    promoted = client.post(f"/api/risk/{sid}/promote", json={"reason": "quota_promote"}).json()
    assert promoted["ok"] is True
    assert promoted["new_tier"] == "SMALL_LOSS"
    after_promote = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert after_promote.operator_quota_pct is None
    assert after_promote.manual_override == "PROBATION"

    reset = client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 16}).json()
    assert reset["ok"] is True
    pinned = TradeStore.query_strategy_risk_states(pg_dsn)[sid]
    assert pinned.tier.value == "SMALL_LOSS"
    assert pinned.manual_override == "PROBATION"
    assert pinned.operator_quota_pct is not None
    assert abs(pinned.operator_quota_pct - 0.16) < 1e-6

    demoted = client.post(f"/api/risk/{sid}/demote", json={"reason": "quota_demote"}).json()
    assert demoted["new_tier"] == "DEMOTED_PAPER"
    assert TradeStore.query_strategy_risk_states(pg_dsn)[sid].operator_quota_pct is None

    refused = client.post(f"/api/strategies/{sid}/quota", json={"quota_percent": 16}).json()
    assert refused["ok"] is False
    assert "0%" in refused["message"]


def test_pause_placeholder_does_not_pin_warmup_tier() -> None:
    metrics = StrategyPerformanceMetrics(
        strategy_id="POLY-HAR-BTC60M",
        label="HAR",
        base_weight_pct=0.2,
        trades=30,
        wins=20,
        losses=10,
        net_pnl=20.0,
        total_cost=40.0,
        peak_pnl=20.0,
        rolling_trades=10,
        rolling_wins=7,
        rolling_pnl=8.0,
        rolling_cost=16.0,
    )
    placeholder = PersistedRiskState(
        strategy_id="POLY-HAR-BTC60M",
        tier=RiskTier.WARMUP,
        allocated_budget_pct=0.0,
        bet_size_mode=BetSizeMode.PERCENTAGE,
        risk_scale=1.0,
        reason="operator_pause_hold:operator_pause",
        updated_at_utc="2026-12-09T00:00:00+00:00",
        paused=True,
        control_only=True,
    )
    cfg = PortfolioRiskConfig(upgrades_only_at_daily_maintenance=True)
    plan = evaluate_portfolio_risk(
        [metrics],
        previous_states={"POLY-HAR-BTC60M": placeholder},
        wallet_equity_usdc=1000.0,
        config=cfg,
        allow_upgrades=False,
    )
    assert plan.decisions["POLY-HAR-BTC60M"].tier == RiskTier.PROFIT

    pinned = PersistedRiskState(
        strategy_id="POLY-HAR-BTC60M",
        tier=RiskTier.WARMUP,
        allocated_budget_pct=0.2,
        bet_size_mode=BetSizeMode.PERCENTAGE,
        risk_scale=1.0,
        reason="warmup_sample",
        updated_at_utc="2026-12-09T00:00:00+00:00",
        paused=True,
        control_only=False,
    )
    held = evaluate_portfolio_risk(
        [metrics],
        previous_states={"POLY-HAR-BTC60M": pinned},
        wallet_equity_usdc=1000.0,
        config=cfg,
        allow_upgrades=False,
    )
    assert held.decisions["POLY-HAR-BTC60M"].tier == RiskTier.WARMUP


def test_session_stats_scope_matches_tg_card(pg_dsn: str) -> None:
    """Web session_* stats must follow the persisted service-boot marker (TG card scope)."""
    from datetime import UTC, datetime, timedelta

    from poly_mm.db import record_service_kv, service_boot_key

    _populate_test_db(pg_dsn)
    svc = "poly-mm-btc-hybrid"

    # Boot marker one hour in the past -> every seeded window is in-session.
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    record_service_kv(pg_dsn, service_boot_key(svc), past)

    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=pg_dsn,
        wallet_equity_usdc=1000.0,
        demo_fallback=True,
    )
    client = TestClient(app)

    strat = client.get("/api/strategies").json()
    assert strat["session_started_at_utc"] == past
    by_id = {s["strategy_id"]: s for s in strat["strategies"]}
    pure = by_id["POLY-PURE-BTC15M"]
    # TG card scope: every settled window of the strategy since boot, any mode.
    assert pure["session_trades"] == 2
    assert pure["session_wins"] == 1
    assert pure["session_losses"] == 1
    assert abs(pure["session_net_pnl"] - 12.0) < 1e-4
    har = by_id["POLY-HAR-BTC60M"]
    assert har["session_trades"] == 1
    assert abs(har["session_net_pnl"] - 10.0) < 1e-4

    ov = client.get("/api/overview?mode=ALL").json()
    k = ov["kpis"]
    assert k["session_started_at_utc"] == past
    assert abs(k["session_live_net_pnl"] - 22.0) < 1e-4
    assert abs(k["session_paper_net_pnl"] - 5.6) < 1e-4

    # Boot marker after all seeded windows -> session scope is empty.
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    record_service_kv(pg_dsn, service_boot_key(svc), future)
    app2 = create_app(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=pg_dsn,
        wallet_equity_usdc=1000.0,
        demo_fallback=True,
    )
    client2 = TestClient(app2)
    strat2 = client2.get("/api/strategies").json()
    assert strat2["session_started_at_utc"] == future
    by_id2 = {s["strategy_id"]: s for s in strat2["strategies"]}
    assert by_id2["POLY-PURE-BTC15M"]["session_trades"] == 0
    assert by_id2["POLY-PURE-BTC15M"]["session_net_pnl"] == 0.0
    ov2 = client2.get("/api/overview?mode=ALL").json()
    assert ov2["kpis"]["session_live_net_pnl"] == 0.0
    assert ov2["kpis"]["session_paper_net_pnl"] == 0.0


def test_strategies_endpoint_reports_demoted_live_slot_as_paper(pg_dsn: str) -> None:
    """Demoted live slots must surface as mode=paper (same attribution as TG)."""
    from datetime import UTC, datetime

    _populate_test_db(pg_dsn)
    now = datetime.now(UTC).isoformat()
    TradeStore.upsert_strategy_risk_state(
        pg_dsn,
        PersistedRiskState(
            strategy_id="POLY-HAR-BTC60M",
            tier=RiskTier.DEMOTED_PAPER,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.PAPER_ONLY,
            risk_scale=0.0,
            reason="circuit breaker demotion",
            updated_at_utc=now,
            demoted_at_utc=now,
            evaluation_epoch_utc=now,
        ),
    )

    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=pg_dsn,
        wallet_equity_usdc=1000.0,
        demo_fallback=True,
    )
    client = TestClient(app)
    strat = client.get("/api/strategies").json()
    by_id = {s["strategy_id"]: s for s in strat["strategies"]}
    row = by_id["POLY-HAR-BTC60M"]
    assert row["mode"] == "paper"
    assert row["tier"] == "DEMOTED_PAPER"
    assert row["demoted_to_paper"] is True
    # LIVE tab must exclude the demoted strategy.
    ov = client.get("/api/overview?mode=LIVE").json()
    live_ids = {s["strategy_id"] for s in ov["strategies"]}
    assert "POLY-HAR-BTC60M" not in live_ids


def test_market_klines_endpoint_parses_binance_rows(monkeypatch) -> None:
    """Overview BTC chart endpoint: Binance rows -> typed kline points."""
    import json as _json

    import poly_mm.api.queries as queries_module
    from poly_mm.api.schemas import BtcKlinesResponse, KlinePoint

    rows = [
        [1796890080000, "100.0", "110.0", "95.0", "105.0", "12.5", 0, "0", "0", "0", "0", "0"],
        [1796890140000, "105.0", "112.0", "101.0", "108.0", "9.0", 0, "0", "0", "0", "0", "0"],
    ]

    class _FakeResp:
        def read(self) -> bytes:
            return _json.dumps(rows).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(
        queries_module.urllib.request, "urlopen", lambda req, timeout=8: _FakeResp()
    )
    queries_module._KLINE_CACHE.clear()

    out = queries_module.fetch_btc_klines("BTCUSDT", "1m", 240)
    assert isinstance(out, BtcKlinesResponse)
    assert out.data_source == "binance"
    assert out.points[0] == KlinePoint(
        t=1796890080000, o=100.0, h=110.0, l=95.0, c=105.0, v=12.5
    )
    # Unknown interval normalizes to 1m instead of erroring.
    queries_module._KLINE_CACHE.clear()
    assert queries_module.fetch_btc_klines("BTCUSDT", "bogus", 5).interval == "1m"


def test_overview_strategy_ids_filter_kpis_and_curve(tmp_path: Path) -> None:
    """Overview endpoint filters KPIs and equity_curve when strategy_ids is passed."""
    app = create_app(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn="postgresql://127.0.0.1:1/nonexistent_db_for_demo_test",
        wallet_equity_usdc=1000.0,
        demo_fallback=True,
    )
    client = TestClient(app)

    r_all = client.get("/api/overview?mode=ALL")
    assert r_all.status_code == 200
    all_body = r_all.json()
    first_id = all_body["strategies"][0]["strategy_id"]

    r_one = client.get(f"/api/overview?mode=LIVE&strategy_ids={first_id}")
    assert r_one.status_code == 200
    one_body = r_one.json()
    # KPIs & equity_curve reflect only the selected strategy, while strategies list stays populated.
    assert one_body["kpis"]["total_windows"] <= all_body["kpis"]["total_windows"]
    assert len(one_body["strategies"]) >= 1
    for w in one_body["recent_windows"]:
        assert w["strategy_id"] == first_id
