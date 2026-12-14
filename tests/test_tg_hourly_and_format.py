"""Tests for on-the-hour (整点) Telegram summary scheduling, Δ1h tracking & beautified cards."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from poly_mm.ops.maintenance import DailyMaintenanceReport, RedeemSweepResult
from poly_mm.risk_allocator import StrategyPerformanceMetrics, evaluate_portfolio_risk
from poly_mm.service import (
    ServiceManifest,
    StrategySlotSpec,
    build_multi_strategy_runtime,
    load_service_manifest,
    seconds_until_next_summary_slot,
)
from poly_mm.telegram import (
    _CARD_DIVIDER,
    _fmt_bar,
    format_circuit_breaker_alert,
    format_daily_maintenance_card,
    format_fill_alert,
    format_paper_monitors_card,
    format_risk_allocation_card,
    format_risk_tier_change_alert,
    format_service_lifecycle_alert,
    format_service_status_card,
    format_tg_help_card,
    format_window_alert,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = REPO_ROOT / "config" / "research"
BJ_TZ = timezone(timedelta(hours=8))


def _bj(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    """Create a UTC datetime from Beijing Time (UTC+8) wall-clock components."""
    return datetime(year, month, day, hour, minute, second, tzinfo=BJ_TZ).astimezone(UTC)


class TestSecondsUntilNextSummarySlot:
    """Verify exact clock-boundary alignment across edge cases."""

    def test_hourly_boundary_edge_cases_bj(self) -> None:
        # 21:59:58 BJ -> fires at 22:00:05 BJ (7s wait)
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 21, 59, 58),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot == "22:00"
        assert wait == pytest.approx(7.0)

        # 22:00:00 BJ -> fires at 22:00:05 BJ (5s grace wait so settlements finish writing)
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 22, 0, 0),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot == "22:00"
        assert wait == pytest.approx(5.0)

        # 22:00:03 BJ -> inside grace window before 22:00:05, clamped to >= 5.0s min sleep
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 22, 0, 3),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot == "22:00"
        assert wait >= 5.0
        assert wait == pytest.approx(5.0)

        # 22:00:05 BJ -> grace elapsed, advances to 23:00:05 BJ (3600s wait)
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 22, 0, 5),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot == "23:00"
        assert wait == pytest.approx(3600.0)

        # 22:00:10 BJ -> advances to 23:00:05 BJ (3595s wait)
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 22, 0, 10),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot == "23:00"
        assert wait == pytest.approx(3595.0)

    def test_midnight_rollover_to_next_day_bj(self) -> None:
        # 23:45:00 BJ -> 00:00:05 BJ next day (15m + 5s = 905s)
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 23, 45, 0),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot == "00:00"
        assert wait == pytest.approx(905.0)

    def test_subhourly_and_non_divisor_intervals(self) -> None:
        # interval=30 at 21:12:00 BJ -> 21:30:05 (18m + 5s = 1085s)
        wait30, slot30 = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 21, 12, 0),
            interval_mins=30,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot30 == "21:30"
        assert wait30 == pytest.approx(1085.0)

        # interval=30 at 21:30:10 BJ -> 22:00:05 (29m55s = 1795s)
        wait30b, slot30b = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 21, 30, 10),
            interval_mins=30,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot30b == "22:00"
        assert wait30b == pytest.approx(1795.0)

        # interval=15 at 21:31:00 BJ -> 21:45:05 (14m + 5s = 845s)
        wait15, slot15 = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 21, 31, 0),
            interval_mins=15,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot15 == "21:45"
        assert wait15 == pytest.approx(845.0)

        # interval=90 (does not divide 60) at 22:35:00 BJ -> wraps to 00:00:05 next day
        wait90, slot90 = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 22, 35, 0),
            interval_mins=90,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot90 == "00:00"
        assert wait90 == pytest.approx(85 * 60 + 5.0)

        # interval=70 (does not divide 1440) at 23:30:00 BJ -> wraps cleanly to 00:00:05 next day
        wait70, slot70 = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 23, 30, 0),
            interval_mins=70,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert slot70 == "00:00"
        assert wait70 == pytest.approx(30 * 60 + 5.0)

    def test_unaligned_mode_and_zero_grace_and_naive_utc(self) -> None:
        # align_clock=False sleeps flat interval_mins * 60
        wait, slot = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 21, 13, 0),
            interval_mins=30,
            align_clock=False,
            tz_offset_hours=8.0,
            grace_sec=5.0,
        )
        assert wait == pytest.approx(1800.0)
        assert slot == "21:43"

        # grace_sec=0.0 at exact 22:00:00 BJ must advance to 23:00 (zero tight-loop risk)
        wait_z, slot_z = seconds_until_next_summary_slot(
            _bj(2026, 12, 8, 22, 0, 0),
            interval_mins=60,
            align_clock=True,
            tz_offset_hours=8.0,
            grace_sec=0.0,
        )
        assert slot_z == "23:00"
        assert wait_z == pytest.approx(3600.0)

        # Naive datetime treated as UTC (13:30 UTC == 21:30 BJ -> next slot 22:00 BJ)
        naive_utc = datetime(2026, 12, 8, 13, 30, 0)
        wait_n, slot_n = seconds_until_next_summary_slot(
            naive_utc, interval_mins=60, align_clock=True, tz_offset_hours=8.0, grace_sec=5.0
        )
        assert slot_n == "22:00"
        assert wait_n == pytest.approx(1805.0)


def test_summary_loop_zero_double_fire_around_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _summary_loop never double-fires the same hourly slot when waking near boundary."""
    manifest = ServiceManifest(
        service_name="hourly-dedup-test",
        mode="live",
        tg_summary_mins=60,
        tg_summary_align_hourly=True,
        tg_summary_timezone_offset_hours=8.0,
        tg_summary_clock_grace_sec=5.0,
        strategies=[
            StrategySlotSpec(
                id="STRAT-1H",
                label="HAR-MR-1h",
                config=str(RESEARCH_DIR / "btc_1h_har_mr_taker.json"),
                allocated_budget_pct=0.25,
            )
        ],
    )
    runtime = build_multi_strategy_runtime(manifest, dry_run=True)
    sent: list[str] = []

    class _FakeNotifier:
        enabled = True

        def send(self, text: str) -> bool:
            sent.append(text)
            return True

        def send_sync(self, text: str) -> bool:
            sent.append(text)
            return True

    runtime.notifier = _FakeNotifier()  # type: ignore[assignment]

    # Simulated wall clock advanced deterministically on each sleep:
    # Start at 21:59:58 -> schedules 22:00 (waits 7s)
    # 1st sleep wakes slightly early at 22:00:03 -> emits 22:00, next iteration sees 22:00 again
    # 2nd sleep is dedup guard (>= 5s) -> advances clock to 22:00:10 -> schedules 23:00 (3595s)
    # 3rd sleep advances clock to 23:00:05 -> emits 23:00
    # 4th sleep stops loop via CancelledError
    clock_state = [_bj(2026, 12, 8, 21, 59, 58)]
    post_sleep_times = [
        _bj(2026, 12, 8, 22, 0, 3),
        _bj(2026, 12, 8, 22, 0, 10),
        _bj(2026, 12, 8, 23, 0, 5),
    ]
    sleep_calls: list[float] = []

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            t = clock_state[0]
            return t if tz is None else t.astimezone(tz)

    async def _fake_sleep(sec: float) -> None:
        idx = len(sleep_calls)
        sleep_calls.append(sec)
        if idx >= len(post_sleep_times):
            raise asyncio.CancelledError
        clock_state[0] = post_sleep_times[idx]

    import poly_mm.service as svc_mod

    monkeypatch.setattr(svc_mod, "datetime", _FakeDatetime)
    monkeypatch.setattr(svc_mod.asyncio, "sleep", _fake_sleep)

    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(runtime._summary_loop())

        assert len(sent) == 2
        assert "⏰ 实盘整点汇总 · 22:00 BJ" in sent[0]
        assert "⏰ 实盘整点汇总 · 23:00 BJ" in sent[1]
        # 2nd sleep was the dedup grace guard (>= 5s), 1st was 7s, 3rd was 3595s
        assert sleep_calls[0] == pytest.approx(7.0)
        assert sleep_calls[1] >= 5.0
        assert sleep_calls[2] == pytest.approx(3595.0)
    finally:
        runtime.close()


def test_hourly_delta_tracking_across_consecutive_summaries() -> None:
    """Verify Δ1h tracks per-hour PnL & trade changes without drifting on manual /summary."""
    manifest = ServiceManifest(
        service_name="delta-track-test",
        mode="live",
        tg_summary_mins=60,
        tg_summary_align_hourly=True,
        strategies=[
            StrategySlotSpec(
                id="STRAT-LIVE",
                label="HAR-MR-1h",
                config=str(RESEARCH_DIR / "btc_1h_har_mr_taker.json"),
                allocated_budget_pct=0.25,
            ),
            StrategySlotSpec(
                id="STRAT-PAPER",
                label="Pure-15m-FLB",
                config=str(RESEARCH_DIR / "btc_15m_pure_poly_live.json"),
                mode="paper",
            ),
        ],
    )
    runtime = build_multi_strategy_runtime(manifest, dry_run=True)
    try:
        live_s, paper_s = runtime.strategies

        # Hour 1: live +$4.50 (2W/1L), paper -$1.20 (1W/2L)
        live_s._live_wins = 2
        live_s._live_losses = 1
        live_s._live_cumulative_pnl = 4.50
        paper_s._live_wins = 1
        paper_s._live_losses = 2
        paper_s._live_cumulative_pnl = -1.20

        # Manual /summary previews delta without advancing the hourly baseline
        preview = runtime.build_summary_card("SUMMARY", commit_delta=False)
        assert "📊 周期汇总" in preview
        assert "📈 本小时 +$4.50 (2W/1L) | 累计 +$4.50" in preview

        # Scheduled 22:00 hourly push commits baseline
        h1 = runtime.build_summary_card("SUMMARY", slot_label="22:00", commit_delta=True)
        assert "⏰ 整点汇总 · 22:00 BJ" in h1
        assert "📈 本小时 +$4.50 (2W/1L) | 累计 +$4.50" in h1
        assert "Δ -$1.20" in h1

        # Hour 2: live earns another +$2.00 (1W/0L -> cumulative +$6.50)
        live_s._live_wins = 3
        live_s._live_cumulative_pnl = 6.50
        h2 = runtime.build_summary_card("SUMMARY", slot_label="23:00", commit_delta=True)
        assert "⏰ 整点汇总 · 23:00 BJ" in h2
        assert "📈 本小时 +$2.00 (1W/0L) | 累计 +$6.50" in h2

        # Hour 3: zero new trades -> clean quiet-hour delta
        h3 = runtime.build_summary_card("SUMMARY", slot_label="00:00", commit_delta=True)
        assert "⏰ 整点汇总 · 00:00 BJ" in h3
        assert "⏱️ 本小时 +$0.00 (无新成交) | 累计 +$6.50" in h3
    finally:
        runtime.close()


def test_production_manifest_hourly_config_and_status_card() -> None:
    """live_service_btc_hybrid_1h_har.json is configured for 60m BJ hourly pushes."""
    manifest = load_service_manifest(RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json")
    assert manifest.tg_summary_mins == 60
    assert manifest.tg_summary_align_hourly is True
    assert manifest.tg_summary_timezone_offset_hours == pytest.approx(8.0)

    runtime = build_multi_strategy_runtime(manifest, dry_run=True)
    try:
        assert runtime.tg_summary_mins == 60
        assert runtime.tg_summary_align_hourly is True
        assert runtime.tg_summary_timezone_offset_hours == pytest.approx(8.0)

        status_card = runtime.build_status_card()
        assert "🩺 服务运行状态" in status_card
        assert _CARD_DIVIDER in status_card
        assert "下次整点推送：" in status_card
        assert "BJ" in status_card
        assert len(status_card) < 4096

        summary_card = runtime.build_summary_card("SUMMARY", slot_label="22:00")
        assert "⏰ 整点汇总 · 22:00 BJ" in summary_card
        assert "━━ ⚡ 实盘策略 ━━" in summary_card
        assert "━━ 📝 模拟纸盘（仅周期）━━" in summary_card
        assert "ConvexRev-5m · BTC 5m" in summary_card
        assert "Regime-MM-5m · BTC 5m" in summary_card
        assert len(summary_card) < 3800
    finally:
        runtime.close()


def test_all_beautified_cards_visual_integrity_and_length_bounds() -> None:
    """Every TG card renders cleanly, includes visual polish, and stays well under 4096 chars."""
    assert _fmt_bar(1.0, width=5) == "▮▮▮▮▮"
    assert _fmt_bar(0.8, width=5) == "▮▮▮▮▯"
    assert _fmt_bar(0.0, width=5) == "▯▯▯▯▯"

    # Stress-test 13-strategy mixed hourly summary (2 live + 11 paper, matching production)
    strategies: list[dict[str, Any]] = [
        {
            "id": "POLY-HAR-BTC60M",
            "label": "HAR-MR-1h",
            "symbol": "BTC",
            "interval_mins": 60,
            "mode": "LIVE",
            "budget_pct": 0.25,
            "budget_usdc": 24.20,
            "risk_tier": "PROFIT",
            "wins": 12,
            "losses": 3,
            "pnl": 18.40,
            "volume_usdc": 150.0,
        },
        {
            "id": "POLY-HAR-BTC4H",
            "label": "HAR-MR-4h",
            "symbol": "BTC",
            "interval_mins": 240,
            "mode": "LIVE",
            "budget_pct": 0.10,
            "budget_usdc": 9.68,
            "risk_tier": "WARMUP",
            "wins": 0,
            "losses": 0,
            "pnl": 0.0,
        },
    ]
    for i in range(1, 12):
        strategies.append(
            {
                "id": f"POLY-PAPER-{i}",
                "label": f"Paper-Strat-{i}",
                "symbol": "BTC" if i % 2 else "ETH",
                "interval_mins": 1440 if i == 11 else 15,
                "mode": "PAPER",
                "risk_tier": "DEMOTED_PAPER" if i == 1 else None,
                "wins": 5 + i,
                "losses": 4,
                "pnl": (1.2 * i) - 4.0,
                "volume_usdc": 25.0 + i,
            }
        )

    hourly_card = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="12-08 22:00:05",
        service_name="poly-mm-btc-hybrid",
        strategies=strategies,
        free_usdc=96.80,
        total_pnl=18.40,
        slot_label="22:00",
        hourly_delta={
            "pnl": 3.50,
            "wins": 2,
            "losses": 1,
            "trades": 3,
            "paper_pnl": 1.10,
            "paper_trades": 4,
        },
        cash_reserve_pct=0.65,
        allocated_pct=0.35,
        next_summary_label="23:00",
    )
    assert "⏰ 整点汇总 · 22:00 BJ" in hourly_card
    assert "[🟢 PROFIT]" in hourly_card
    assert "[🟡 WARMUP]" in hourly_card
    assert "[🧊 降级纸盘]" in hourly_card
    assert "预留 65%" in hourly_card
    assert "📈 本小时 +$3.50 (2W/1L) | 累计 +$18.40" in hourly_card
    assert "下次 23:00 BJ" in hourly_card
    assert "▮▮▮▮▯" in hourly_card

    fill_card = format_fill_alert(
        mode="LIVE",
        time_bj="12-08 21:45:00",
        symbol="BTC",
        interval_mins=60,
        outcome="Up",
        amount_usdc=5.50,
        price=0.55,
        qty=10.0,
        intent="BUILD",
        strategy_label="HAR-MR-1h",
    )
    win_card = format_window_alert(
        mode="LIVE",
        time_bj="12-08 22:00:01",
        symbol="BTC",
        interval_mins=60,
        amount_usdc=5.50,
        net_pnl=4.50,
        cumulative_pnl=18.40,
        wins=12,
        losses=3,
        strategy_label="HAR-MR-1h",
    )
    cb_card = format_circuit_breaker_alert(
        mode="LIVE",
        time_bj="12-08 21:55:00",
        symbol="BTC",
        interval_mins=60,
        reason_title="日内回撤触及上限",
        detail_lines=["📊 回撤：-36.0%"],
        strategy_label="HAR-MR-1h",
    )
    paper_card = format_paper_monitors_card(
        time_bj="12-08 22:00:05",
        paper_strategies=[s for s in strategies if s["mode"] == "PAPER"],
    )
    status_card = format_service_status_card(
        time_bj="12-08 21:30:00",
        service_name="poly-mm-btc-hybrid",
        uptime_sec=14_520.0,
        free_usdc=96.80,
        live_count=2,
        paper_count=11,
        summary_mins=60,
        h1_tp_lock_enabled=False,
        align_hourly=True,
        next_summary_slot="22:00",
        cash_reserve_pct=0.65,
    )
    assert "下次整点推送：22:00 BJ" in status_card
    assert "现金预留 65%" in status_card

    m_profit = StrategyPerformanceMetrics(
        strategy_id="POLY-HAR-BTC60M",
        label="HAR-MR-1h",
        base_weight_pct=0.25,
        trades=15,
        wins=12,
        losses=3,
        net_pnl=18.40,
        total_cost=150.0,
        rolling_trades=10,
        rolling_pnl=11.0,
        rolling_cost=100.0,
        peak_pnl=20.0,
        drawdown_usdc=1.6,
        consecutive_losses=0,
    )
    plan = evaluate_portfolio_risk([m_profit], wallet_equity_usdc=96.80)
    risk_card = format_risk_allocation_card(
        time_bj="12-08 22:00:00",
        wallet_equity_usdc=96.80,
        decisions=list(plan.decisions.values()),
        total_allocated_pct=plan.total_allocated_pct,
        idle_cash_pct=plan.idle_cash_pct,
    )
    assert "📊 资金分布" in risk_card
    tier_alert = format_risk_tier_change_alert(
        time_bj="12-08 22:00:00",
        decision=plan.decisions["POLY-HAR-BTC60M"],
        wallet_equity_usdc=96.80,
    )
    daily_report = DailyMaintenanceReport(
        started_at_utc="2026-12-07T22:00:00Z",
        finished_at_utc="2026-12-07T22:00:06Z",
        duration_sec=6.0,
        trigger="scheduled_06:00",
        dry_run=False,
        wallet_equity_before_usdc=82.30,
        wallet_equity_after_usdc=96.80,
        redeem_sweep=RedeemSweepResult(
            wallet_address="0x000000000000000000000000000000000000dead",
            discovered_count=2,
            discovered_usdc=14.50,
            redeemed_count=2,
            redeemed_usdc=14.50,
            dry_run=False,
        ),
    )
    daily_card = format_daily_maintenance_card(time_bj="12-08 06:00:06", report=daily_report)
    help_card = format_tg_help_card()

    all_cards = [
        hourly_card,
        fill_card,
        win_card,
        cb_card,
        paper_card,
        status_card,
        risk_card,
        tier_alert,
        daily_card,
        help_card,
    ]
    for card in all_cards:
        assert card.strip()
        assert _CARD_DIVIDER in card
        assert len(card) < 3800, f"Card exceeded 3800 chars ({len(card)}): {card[:80]}"
        assert len(card) < 4096


def test_hot_demoted_paper_stats_summary_delta_and_status_accuracy() -> None:
    """Hot-demoted strategies must report demoted paper stats, clean live totals & Δ1h."""
    manifest = ServiceManifest(
        service_name="test-hot-demote-tg",
        mode="live",
        tg_summary_mins=60,
        tg_summary_align_hourly=True,
        tg_summary_timezone_offset_hours=8.0,
        strategies=[
            StrategySlotSpec(
                id="POLY-LIVE-A",
                label="Live-A",
                config=str(RESEARCH_DIR / "btc_1h_har_mr_taker.json"),
                mode="live",
            ),
            StrategySlotSpec(
                id="POLY-LIVE-B",
                label="Live-B",
                config=str(RESEARCH_DIR / "btc_15m_convex_rev_live.json"),
                mode="live",
            ),
        ],
    )
    runtime = build_multi_strategy_runtime(manifest, dry_run=True)
    try:
        strat_a, strat_b = runtime.strategies

        # Hour 1: both live; A earns +$10 (2W/0L), B earns +$5 (1W/0L)
        strat_a._live_wins = 2
        strat_a._live_cumulative_pnl = 10.0
        strat_b._live_wins = 1
        strat_b._live_cumulative_pnl = 5.0

        h1 = runtime.build_summary_card("SUMMARY", slot_label="14:00", commit_delta=True)
        assert "累计 +$15.00" in h1
        assert "实盘累计 +$15.00" not in h1  # no paper strategies yet
        assert "2 实盘 + 0 模拟纸盘" in runtime.build_status_card()

        # Hot-demote B mid-session and accumulate confirmed + provisional paper stats
        strat_b.apply_risk_directive(
            tier="DEMOTED_PAPER",
            allocated_budget_pct=0.0,
            risk_scale=0.0,
            demoted_to_paper=True,
            reason="loss_streak",
        )
        strat_b._demoted_paper_wins = 2
        strat_b._demoted_paper_losses = 1
        strat_b._demoted_paper_pnl = 3.25
        strat_b._demoted_paper_volume_usdc = 10.0
        strat_b._demoted_provisional_wins = 1
        strat_b._demoted_provisional_losses = 2
        strat_b._demoted_provisional_pnl = -1.75
        strat_b._demoted_provisional_volume_usdc = 6.0

        # A has +$2.00 new live PnL in Hour 2; B's old +$5.00 live PnL must NOT distort Δ1h
        strat_a._live_wins = 3
        strat_a._live_cumulative_pnl = 12.0

        h2 = runtime.build_summary_card("SUMMARY", slot_label="15:00", commit_delta=True)
        # Live total matches ONLY active live strategy A (+$12.00, 3W/0L)
        assert "📈 本小时 +$2.00 (1W/0L) | 累计 +$12.00" in h2
        assert "💰 实盘累计 +$12.00 · 3W/0L (100%)" in h2
        # Demoted B shows its real paper stats (confirmed +$3.25 & provisional -$1.75), NOT +$5.00
        assert "[🧊 降级纸盘]" in h2
        assert "+$3.25 · 2W/1L (67%)" in h2
        assert "未确认 TWAP -$1.75 · 1W/2L (33%)" in h2
        assert "1 实盘 + 1 模拟纸盘" in runtime.build_status_card()

        paper_card = runtime.build_paper_card()
        assert "+$3.25 · 2W/1L (67%)" in paper_card
        assert "未确认 TWAP -$1.75 · 1W/2L (33%)" in paper_card

        # Hour 3: B gets another confirmed paper win (+$1.75 -> +$5.00) -> Δ reflects +$1.75
        strat_b._demoted_paper_wins = 3
        strat_b._demoted_paper_pnl = 5.00
        h3 = runtime.build_summary_card("SUMMARY", slot_label="16:00", commit_delta=True)
        assert "⏱️ 本小时 +$0.00 (无新成交) | 累计 +$12.00" in h3
        assert "Δ +$1.75" in h3
    finally:
        runtime.close()
