"""Tests for 24h 06:00 daily treasury sweep, quota rebalance, backup, and ops maintenance."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from poly_mm.ops.maintenance import (
    BackupResult,
    DailyMaintenanceConfig,
    RedeemablePosition,
    backup_pg_ledger,
    run_daily_maintenance,
    seconds_until_next_run,
    sweep_unclaimed_redeems,
)
from poly_mm.risk_allocator import StrategyPerformanceMetrics, evaluate_portfolio_risk
from poly_mm.service import load_service_manifest
from poly_mm.storage import TradeStore
from poly_mm.telegram import format_daily_maintenance_card


def _install_fake_pg_dump(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a fake ``pg_dump`` executable that writes a synthetic dump file."""
    fake_bin = tmp_path / "fake_pg_dump"
    fake_bin.write_text(
        "#!/bin/sh\n"
        "# fake pg_dump: writes marker bytes to the --file target\n"
        'out=""\n'
        "while [ $# -gt 0 ]; do\n"
        '  if [ "$1" = "--file" ]; then shift; out="$1"; fi\n'
        "  shift\n"
        "done\n"
        'printf "PGDMP-fake-backup" > "$out"\n',
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    monkeypatch.setattr(
        "poly_mm.ops.maintenance.shutil.which",
        lambda name: str(fake_bin) if name == "pg_dump" else None,
    )
    return fake_bin


class _FakeRelayerBackend:
    def __init__(self) -> None:
        self.redeemed_batches: list[list[str]] = []

    async def redeem_batch(self, condition_ids: list[str]) -> str:
        batch = list(condition_ids)
        self.redeemed_batches.append(batch)
        return f"0xtx_{len(self.redeemed_batches)}"


def test_seconds_until_next_run_default_0600_bj() -> None:
    """Scheduler targets exact 06:00 UTC+8 (22:00 UTC previous day)."""
    # 2026-12-07 05:30 BJ = 2026-12-06 21:30 UTC -> 30 minutes (1800s) until 06:00 BJ
    now_before = datetime(2026, 12, 6, 21, 30, 0, tzinfo=UTC)
    sec, nxt = seconds_until_next_run(
        now_utc=now_before,
        hour_local=6,
        minute_local=0,
        timezone_offset_hours=8.0,
    )
    assert sec == pytest.approx(1800.0)
    assert nxt.hour == 6 and nxt.minute == 0 and nxt.day == 7

    # 2026-12-07 06:00 BJ exact -> rolls to NEXT day 06:00 BJ (86400s)
    now_exact = datetime(2026, 12, 6, 22, 0, 0, tzinfo=UTC)
    sec2, nxt2 = seconds_until_next_run(
        now_utc=now_exact,
        hour_local=6,
        minute_local=0,
        timezone_offset_hours=8.0,
    )
    assert sec2 == pytest.approx(86400.0)
    assert nxt2.day == 8 and nxt2.hour == 6


@pytest.mark.asyncio
async def test_sweep_unclaimed_redeems_batches_and_cleans_checkpoints(pg_dsn: str) -> None:
    """Unclaimed winners from Data API + expired PG checkpoints are batch-redeemed."""
    # Insert 1 expired PG checkpoint not returned by Data API
    TradeStore.upsert_open_position_checkpoint(
        pg_dsn,
        strategy_id="POLY-HAR-BTC60M",
        condition_id="0xexpired_ckpt",
        symbol="BTC",
        interval_mins=60,
        window_start_ns=1_000_000_000,
        window_end_ns=2_000_000_000,
        up_shares=12.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=8.0,
        total_fees=0.04,
        pending_redeem_usdc=12.0,
    )

    def _fake_fetch(*_args: object, **_kwargs: object) -> list[RedeemablePosition]:
        return [
            RedeemablePosition(
                condition_id="0xapi_win_1",
                size=16.0,
                estimated_usdc=16.0,
                source="polymarket_data_api",
            ),
            RedeemablePosition(
                condition_id="0xapi_win_2",
                size=5.0,
                estimated_usdc=5.0,
                source="polymarket_data_api",
            ),
        ]

    backend = _FakeRelayerBackend()
    res = await sweep_unclaimed_redeems(
        wallet_address="0x1111111111111111111111111111111111111111",
        backend=backend,
        dsn=pg_dsn,
        batch_size=2,
        fetcher=_fake_fetch,
    )
    assert res.discovered_count == 3
    assert res.redeemed_count == 3
    assert res.redeemed_usdc == pytest.approx(33.0)
    assert len(backend.redeemed_batches) == 2
    assert res.tx_hashes == ["0xtx_1", "0xtx_2"]
    # Expired checkpoint was cleaned after redemption
    assert TradeStore.query_open_position_checkpoints(pg_dsn) == []


def test_backup_pg_ledger_creates_valid_copy_and_rotates_old(
    pg_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pg_dump snapshot is written and backups older than retention are rotated."""
    _install_fake_pg_dump(tmp_path, monkeypatch)

    bdir = tmp_path / "backups"
    bdir.mkdir()
    # Rotation key is the resolved DSN's dbname; age the stale file beyond retention.
    import psycopg

    stem = psycopg.conninfo.conninfo_to_dict(pg_dsn)["dbname"]
    stale = bdir / f"{stem}-20200101.dump"
    stale.write_bytes(b"old")
    old_mtime = time.time() - 30 * 86_400
    os.utime(stale, (old_mtime, old_mtime))

    res = backup_pg_ledger(pg_dsn, backup_dir=bdir, retention_days=7)
    assert res.ok is True
    assert res.backup_path is not None and Path(res.backup_path).exists()
    assert Path(res.backup_path).read_bytes() == b"PGDMP-fake-backup"
    assert res.rotated_count == 1
    assert not stale.exists()

    # Graceful degradation: no pg_dump binary on PATH -> ok=False, never raises
    monkeypatch.setattr("poly_mm.ops.maintenance.shutil.which", lambda _name: None)
    degraded = backup_pg_ledger(pg_dsn, backup_dir=bdir, retention_days=7)
    assert degraded.ok is False
    assert degraded.backup_path is None
    assert "pg_dump" in (degraded.error or "")


@pytest.mark.asyncio
async def test_run_daily_maintenance_end_to_end_redeem_rebalance_backup_persist(
    pg_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full daily pipeline redeems winnings, refreshes equity, rebalances, backs up & logs."""
    # Backup step is exercised with a fake pg_dump binary (real one may not exist).
    _install_fake_pg_dump(tmp_path, monkeypatch)
    # Materialize the schema up-front (mirrors service boot).
    TradeStore(pg_dsn).close(wait_sec=2.0)

    equity_state = {"eq": 100.0}
    backend = _FakeRelayerBackend()

    def _fake_fetch(*_args: object, **_kwargs: object) -> list[RedeemablePosition]:
        return [
            RedeemablePosition(
                condition_id="0xwin_e2e",
                size=15.0,
                estimated_usdc=15.0,
                source="polymarket_data_api",
            )
        ]

    async def _fake_refresh() -> None:
        # Simulate redeemed $15 arriving in live free balance
        equity_state["eq"] = 115.0

    def _fake_rebalance() -> object:
        return evaluate_portfolio_risk(
            [
                StrategyPerformanceMetrics(
                    strategy_id="POLY-PURE-BTC15M",
                    label="Pure-15m-FLB",
                    base_weight_pct=0.50,
                    trades=10,
                    wins=9,
                    losses=1,
                    net_pnl=12.0,
                    total_cost=120.0,
                ),
                StrategyPerformanceMetrics(
                    strategy_id="POLY-HAR-BTC60M",
                    label="HAR-MR-1h",
                    base_weight_pct=0.50,
                    trades=6,
                    wins=6,
                    losses=0,
                    net_pnl=18.0,
                    total_cost=45.0,
                ),
            ],
            wallet_equity_usdc=equity_state["eq"],
        )

    cfg = DailyMaintenanceConfig(
        post_redeem_wait_sec=0.0,
        run_env_audit=False,
    )
    report = await run_daily_maintenance(
        config=cfg,
        dsn=pg_dsn,
        wallet_address="0x1111111111111111111111111111111111111111",
        relayer_backend=backend,
        trigger="scheduled_06:00",
        get_wallet_equity_fn=lambda: equity_state["eq"],
        refresh_wallet_fn=_fake_refresh,
        rebalance_fn=_fake_rebalance,
        fetcher=_fake_fetch,
    )
    assert report.ok is True
    assert report.wallet_equity_before_usdc == pytest.approx(100.0)
    assert report.wallet_equity_after_usdc == pytest.approx(115.0)
    assert report.redeem_sweep is not None and report.redeem_sweep.redeemed_count == 1
    assert report.rebalance_summary is not None
    assert report.rebalance_summary["wallet_equity_usdc"] == pytest.approx(115.0)
    assert report.backup_result is not None and report.backup_result.ok is True

    # Persisted to PG maintenance_runs
    runs = TradeStore.query_recent_maintenance_runs(pg_dsn, limit=5)
    assert len(runs) == 1
    assert runs[0]["redeemed_count"] == 1
    assert runs[0]["wallet_after_usdc"] == pytest.approx(115.0)

    # Morning Telegram card renders cleanly
    card = format_daily_maintenance_card(time_bj="12-08 06:00:05", report=report)
    assert "每日例行运维简报" in card
    assert "$100.00 → $115.00" in card
    assert "已兑换 1/1 笔" in card


def test_live_manifest_daily_maintenance_default_0600_bj() -> None:
    """Production manifest enables 06:00 UTC+8 daily maintenance with full sweep & backup."""
    manifest = load_service_manifest("config/research/live_service_btc_hybrid_1h_har.json")
    dm = manifest.daily_maintenance
    assert dm.enabled is True
    assert dm.run_hour_local == 6
    assert dm.run_minute_local == 0
    assert dm.timezone_offset_hours == pytest.approx(8.0)
    assert dm.sweep_unclaimed_redeems is True
    assert dm.rebalance_portfolio is True
    assert dm.archive_cold_telemetry is True
    assert dm.prune_telemetry is False
    assert dm.backup_ledger is True
    assert dm.backup_retention_days == 0


def test_archive_cold_telemetry_zero_data_loss_and_idempotent(
    pg_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot->cold archive preserves 100% of rows across hot+cold PG tables with zero deletion."""
    import psycopg

    store = TradeStore(pg_dsn)
    now_ms = int(time.time() * 1000)
    old_ms = now_ms - 10 * 86_400_000
    try:
        for ts_ms in (old_ms, old_ms + 5000, now_ms):
            store.record_market_tape(
                ts_ms=ts_ms,
                symbol="BTC",
                interval_mins=5,
                condition_id=f"0xtape_{ts_ms}",
                window_start_sec=0,
                window_end_sec=300,
                t_rel=10.0,
                btc_mid=50000.0,
                eth_mid=None,
                spot_open=50000.0,
                up_bid=0.5,
                up_ask=0.51,
                dn_bid=0.49,
                dn_ask=0.5,
                sigma_1m_bps=5.0,
                p_fair_up=0.5,
                session=None,
                eth_ready=False,
                btc_ret_60s_bps=None,
                eth_ret_60s_bps=None,
                eth_rel_up_bps=None,
                phase="IDLE",
                up_shares=0.0,
                dn_shares=0.0,
                strategy_id="POLY-PURE-BTC5M-L1",
            )
    finally:
        store.close(wait_sec=2.0)

    res = TradeStore.archive_cold_telemetry(
        pg_dsn,
        market_tape_hot_days=7,
        order_events_hot_days=14,
    )
    assert res["tape_archived"] == 2
    assert len(res["cold_files"]) == 1

    # Verify exact row conservation: 1 hot + 2 cold = 3 total (ZERO loss!)
    with psycopg.connect(pg_dsn) as conn:
        hot_cnt = conn.execute("SELECT COUNT(*) FROM market_tape").fetchone()[0]
        cold_cnt = conn.execute("SELECT COUNT(*) FROM market_tape_cold").fetchone()[0]
    assert hot_cnt == 1
    assert cold_cnt == 2

    # Second run is a clean idempotent no-op
    res2 = TradeStore.archive_cold_telemetry(pg_dsn, market_tape_hot_days=7)
    assert res2["tape_archived"] == 0

    # Backup with retention_days=0 NEVER deletes existing backups
    _install_fake_pg_dump(tmp_path, monkeypatch)
    bdir = tmp_path / "backups"
    bdir.mkdir()
    stem = psycopg.conninfo.conninfo_to_dict(pg_dsn)["dbname"]
    ancient = bdir / f"{stem}-20200101.dump"
    ancient.write_bytes(b"keep-me")
    os.utime(ancient, (time.time() - 365 * 86_400, time.time() - 365 * 86_400))
    bk = backup_pg_ledger(pg_dsn, backup_dir=bdir, retention_days=0)
    assert bk.ok is True
    assert bk.rotated_count == 0
    assert ancient.exists()


def test_parse_data_api_v2_positions_filters_winners_only() -> None:
    """Data API v2 dict envelope keeps redeemable winners and drops active/0-value losers."""
    from poly_mm.ops.maintenance import _parse_positions_payload

    payload = {
        "data": [
            {
                "condition_id": "0xactive",
                "current_size": 21.3,
                "current_price": 0.74,
                "current_value": 15.76,
                "redeemable": False,
            },
            {
                "condition_id": "0xloser",
                "current_size": 10.0,
                "current_price": 0.0,
                "current_value": 0.0,
                "redeemable": True,
            },
            {
                "condition_id": "0xwinner",
                "current_size": 0.2873,
                "current_price": 1.0,
                "current_value": 0.2873,
                "redeemable": True,
                "title": "BTC 5m",
            },
        ],
        "pagination": {"limit": 200, "offset": 0, "has_more": True, "next_cursor": "abc123"},
    }
    items, nxt = _parse_positions_payload(payload, min_redeem_usdc=0.10)
    assert nxt == "abc123"
    assert len(items) == 1
    assert items[0].condition_id == "0xwinner"
    assert items[0].estimated_usdc == pytest.approx(0.2873)
