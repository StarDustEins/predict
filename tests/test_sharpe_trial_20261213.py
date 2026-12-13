import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from scripts import sharpe_shooter_trial_20261213 as trial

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
        e.journal.write("split", slug=w.slug, usdc=10, condition_id="c", tx_hash=w.slug)
        e.journal.write("window_settled", slug=w.slug, pnl_usdc=-1.5)
        e = trial.Trial(cfg)
        assert not e.can_split(w, ws + 10)
    assert e.halted and e.finished(trial.END)
    assert e.daily_realized_pnl == pytest.approx(trial.BASE - 4.5)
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
    e.daily_realized_pnl = trial.BASE - 3.001
    assert e._risk_blocked()
    cfg.max_concurrent_splits = 2
    with pytest.raises(ValueError):
        trial.Trial(cfg)
