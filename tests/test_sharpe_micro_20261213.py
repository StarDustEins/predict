import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from scripts import sharpe_shooter_micro_20261213 as trial

from poly_mm.sharpe_shooter import engine


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(trial.FIRST, UTC)

    monkeypatch.setattr(engine, "datetime", Clock)
    monkeypatch.setattr(trial.time, "time", lambda: trial.FIRST)
    cfg = trial.SharpeShooterConfig.from_json(
        "config/research/btc_5m_sharpe_shooter_live_10usd.json"
    )
    cfg.data_dir = str(tmp_path)
    (tmp_path / "verified_settlements.json").write_text(
        json.dumps(
            {"wallet": "w", "settled": {"past": {"utc": "2026-12-13", "pnl_usdc": trial.BASE}}}
        )
    )
    return cfg


def market(ws):
    return SimpleNamespace(slug=f"btc-updown-5m-{ws}", window_start_sec=ws, split_confirmed=True)


def test_exact_windows_and_no_reset(cfg):
    e = trial.Trial(cfg)
    assert e.daily_realized_pnl == trial.BASE
    assert cfg.settlement_only and cfg.max_daily_loss_usdc == 10
    assert not e.can_split(market(trial.FIRST - 300), trial.FIRST - 300)
    for ws in trial.STARTS:
        w = market(ws)
        assert e.can_split(w, ws)
        e.journal.write("split_intent", slug=w.slug)
        e.journal.write("split", slug=w.slug, usdc=5, condition_id="c", tx_hash=w.slug)
        e.journal.write("window_settled", slug=w.slug, pnl_usdc=-0.25)
        e = trial.Trial(cfg)
        assert not e.can_split(w, ws + 10)
    assert e.halted and e.finished(trial.END)
    assert e.daily_realized_pnl == pytest.approx(trial.BASE - 1.5)
    assert not e.can_split(market(trial.END), trial.END)


def test_stop_only_after_settlement(cfg):
    e = trial.Trial(cfg)
    assert not e.finished(trial.FIRST)
    e.windows[trial.STARTS[-1]] = market(trial.STARTS[-1])
    assert not e.finished(trial.END + 60)
    e.windows.clear()
    assert e.finished(trial.END)
    assert not e.can_split(market(trial.END), trial.END)


def test_incomplete_split_stays_blocked(cfg):
    e = trial.Trial(cfg)
    e.journal.write("split_intent", slug=market(trial.FIRST).slug)
    assert trial.Trial(cfg).halted


def test_strict_budget_and_config(cfg):
    e = trial.Trial(cfg)
    e.daily_realized_pnl = trial.BASE - 1.251
    assert e._risk_blocked()
    cfg.max_concurrent_splits = 2
    with pytest.raises(ValueError):
        trial.Trial(cfg)


@pytest.mark.asyncio
async def test_live_sell_limits_and_uncertain_call(cfg, monkeypatch):
    e = trial.Trial(cfg)
    assert e.cfg.split_usdc == e.cfg.capital_limit_usdc == 5
    assert e.cfg.effective_max_window_loss_usdc == 0.25
    assert not e.cfg.low_wing_enabled
    calls = []

    async def fake_call(self, win, act):
        calls.append((win.slug, act.price))
        raise TimeoutError

    monkeypatch.setattr(trial.SharpeShooterLiveEngine, "_exec_place", fake_call)
    win = market(trial.FIRST)
    win.split_shares = 5
    e._attempted.add(win.slug)
    now = trial.FIRST
    monkeypatch.setattr(trial.time, "time", lambda: now)
    for dt, price, size in (
        (4, 0.95, 5),
        (150, 0.95, 5),
        (10, 0.94, 5),
        (10, 1.0, 5),
        (10, 0.95, 6),
    ):
        now = trial.FIRST + dt
        act = SimpleNamespace(side_idx=0, size=size, phase="high_endgame", price=price)
        await e._exec_place(win, act)
    assert not calls
    act = SimpleNamespace(side_idx=0, size=5, phase="high_endgame", price=0.95)
    with pytest.raises(TimeoutError):
        await e._exec_place(win, act)
    act.side_idx = 1
    await e._exec_place(win, act)
    assert calls == [(win.slug, 0.95)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal,trade,partial,ok",
    [
        (True, False, False, True),
        (False, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
    ],
)
async def test_cancel_archive_requires_terminal_and_complete_wallet(
    cfg, monkeypatch, terminal, trade, partial, ok
):
    engine = trial.Trial(cfg)
    win = market(trial.FIRST)
    win.condition_id = "market"
    win.sold_shares = [0.0, 0.0]
    win.sold_usdc = [0.0, 0.0]
    engine._orders[win.slug] = {"x": {"id": "x"}}
    engine.journal.write("place_sell", slug=win.slug, order_id="x")
    if terminal:
        engine.journal.write("order_closed", slug=win.slug, order_id="x", status="CANCELED")

    async def unavailable(*args, **kwargs):
        raise RuntimeError("Order not found")

    monkeypatch.setattr(trial.SharpeShooterLiveEngine, "_verify_sales", unavailable)

    async def get(*args, **kwargs):
        rows = [dict(condition_id="market", type="SPLIT", usdc_size=5)]
        if trade:
            rows.append(dict(condition_id="market", type="TRADE", usdc_size=4.75))
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: dict(data=rows, pagination={"has_more": partial}),
        )

    engine.http = SimpleNamespace(get=get)
    if ok:
        await engine._verify_sales(win)
        assert win.fill_count == 0
    else:
        with pytest.raises(RuntimeError):
            await engine._verify_sales(win)
