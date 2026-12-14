"""Regression tests for live attribution and the matched-market replay."""

import json
import sqlite3
from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    import original_compare
    import venue_compare

    return original_compare, venue_compare


def test_frozen_configs_and_market_selection(study):
    oc, _ = study
    assert oc.ORIG.dynamic_sizing_enabled
    assert Path(oc.engine.__file__).resolve().is_relative_to(oc.SNAPSHOT)
    changes = {k for k, v in oc.ORIG.model_dump().items() if oc.FIXED.model_dump()[k] != v}
    assert changes == {"dynamic_sizing_enabled", "clip_shares", "max_net_shares"}
    assert oc.FIXED.clip_shares == oc.FIXED.max_net_shares == 5
    hours = oc.hours_for("btc5_prior")
    assert len(set(hours)) == 35
    assert len({h.date() for h in hours}) == 7
    assert all(h.hour not in oc.AB5.blocked_utc_hours for h in hours)
    for name in ("btc5_ab6_holdout", "btc5_late_holdout"):
        extra = oc.hours_for(name)
        assert len(set(extra)) == 35 and set(extra).isdisjoint(hours)
        assert all(h.hour not in oc.AB5.blocked_utc_hours for h in extra)
        hours.extend(extra)


def test_late_research_keeps_ab5_entries_and_changes_only_the_cutoff(study):
    from ab6 import AB5, MODELS, params
    from ab6_report import verify_extension

    assert "late" not in MODELS
    late = params("late")
    changed = {k for k, value in AB5.model_dump().items() if late.model_dump()[k] != value}
    assert changed == {"entry_cutoff_pct", "entry_cutoff_sec"}
    assert late.max_entry_elapsed_sec(300) - late.entry_guard.cancel_ms / 1000 == 268
    previous = dict(attempts=1, elapsed=83, traded=0)
    skipped = dict(attempts=0, traded=0)
    new = dict(attempts=1, elapsed=178, traded=1)
    verify_extension([previous, new], [previous, skipped])
    with pytest.raises(ValueError, match="changed"):
        verify_extension([new], [previous])
    for when in (177.9, 268):
        with pytest.raises(ValueError, match="outside extension"):
            verify_extension([dict(new, elapsed=when)], [skipped])


def test_unsettled_ledger_row_is_kept_and_fee_is_counted_once(study, tmp_path):
    oc, _ = study
    (tmp_path / "btc5_dec6").mkdir()
    catalog = {s: [str(s), "Up"] for s in range(oc.START, oc.END, 300)}
    (tmp_path / "btc5_dec6/catalog.json").write_text(json.dumps(catalog))
    (tmp_path / "buyonly1212").mkdir()
    with sqlite3.connect(tmp_path / "buyonly1212/dec6.db") as db:
        db.executescript("""
            CREATE TABLE window_results (condition_id TEXT, mode TEXT);
            CREATE TABLE fills (id INT, ts_utc TEXT, mode TEXT, condition_id TEXT, intent TEXT,
                outcome TEXT, qty REAL, price REAL, fee REAL, notional REAL,
                adverse_inflight INT, order_id TEXT);
        """)
        db.execute(
            "INSERT INTO fills VALUES(1,'2026-12-06 03:45:52','LIVE',?,'BUILD',"
            "'Up',5,0.6,0.06,3.06,0,'first')",
            (str(oc.START),),
        )
    rows = oc.live(tmp_path)
    assert len(rows) == 50
    assert rows[0]["book"] is None
    assert oc.summarize(rows)["net"] == 1.94
    assert oc.attribution(rows)["by_first_fill"]["<60"]["actual"]["n"] == 1


def test_account_multi_price_fill_and_quantity_check(study):
    _, venue = study
    fill = dict(
        status="CONFIRMED",
        side="BUY",
        liquidity="TAKER",
        qty=5,
        price=0.70,
        cuts=[[1, 0.7], [4, 0.71]],
    )
    assert venue.check_cost(fill) == pytest.approx(3.54)
    with pytest.raises(ValueError):
        venue.check_cost(dict(fill, qty=6))
    with pytest.raises(ValueError):
        venue.check_cost(dict(fill, status="FAILED"))


def test_post_only_and_pre_accept_cancel_queue(study):
    _, venue = study

    def hit(arrival, after, strict=False, cancel=1):
        rows = [
            (t, None, None, BookTop(p - 0.01, p, 5, 5), BookTop(0, 0))
            for t, p in enumerate([0.62, 0.60, arrival, after, 0.56])
        ]
        return venue.maker_hit(rows, "Up", 0.60, 0, cancel, 2, 2, strict)

    assert not hit(0.6, 0.57)  # arrival crosses, post-only rejects
    assert hit(0.62, 0.6)  # fill just before acknowledgement of cancel
    assert not hit(0.62, 0.6, True)  # strict through-price variant
    assert not hit(0.62, 0.61)  # cancel acknowledged before next cross
    assert hit(0.62, 0.61, cancel=3)


def test_partial_maker_cannot_reuse_a_static_top(study):
    oc, _ = study

    class State:
        params = oc.FIXED
        active_order = None
        sizing_decision = None
        window_start_ns = 0

        def on_spot_tick(self, mid, ts, up, dn):
            if not ts:
                return [oc.engine.PlaceMakerBid("Up", 0.60, 5, oc.engine.OrderIntent.BUILD)]
            return []

        def on_order_acked(self, *args):
            self.active_order = oc.engine.ActiveOrder(*args)

        def on_fill(self, side, qty, *args, **kwargs):
            self.active_order.size -= qty

    rows = [
        (i * 10**8, 100, 100, BookTop(px - 0.01, px, 20, 2), BookTop(0, 0))
        for i, px in enumerate([0.61, 0.61, 0.60, 0.60, 0.60])
    ]
    sample = (0, "window", "Up", rows, [])
    out = oc.maker_window(sample, State(), 1, 1)
    assert out["pnl"] == pytest.approx(0.8)
    assert len(out["fills"]) == 1


def test_empty_trial_needs_independent_close_evidence(study, tmp_path):
    from trial_report import summarize

    (tmp_path / "execution.jsonl").write_text(
        '{"kind":"armed","until_ns":100}\n{"kind":"halt","reason":"deadline","local_ns":101}\n'
    )
    status = tmp_path / "closed_trial.json"
    check = dict(closed=True, submissions=0, fills=0, spend=0, reserved=False)
    status.write_text(json.dumps(check))
    assert summarize(tmp_path)["total_spend"] == 0
    for key in ("submissions", "reserved", "fills", "spend"):
        status.write_text(json.dumps(dict(check, **{key: 1})))
        with pytest.raises(ValueError):
            summarize(tmp_path)


def test_ab6_attribution_counts_missed_windows_and_replacements(study):
    from ab6_report import compare

    def sample(pnls):
        return [
            dict(s=300 * i, winner="Up", traded=int(p is not None), pnl=p or 0.0)
            for i, p in enumerate(pnls)
        ]

    x = sample([2, None, -2.5, None])
    y = sample([None, -1, 1, None])
    assert compare(x, y) == dict(added=1, added_net=2, lost=1, lost_net=1, both=1, both_net=-3.5)
    with pytest.raises(ValueError):
        compare(x, y[::-1])


def test_warmup_only_consumes_closed_preopen_prices(study):
    from ab6 import preopen

    oc, _ = study
    m = oc.engine.WindowStateMachine("test", 100 * 10**9, 400 * 10**9, oc.FIXED)
    m.set_spot_open(100)
    preopen(m, [(s * 10**9, 100) for s in range(40, 100)])
    assert m.last_spot is None and not m.shock_monitor.open_crosses
    m.on_spot_tick(100.05, 100 * 10**9)
    assert m.shock_monitor.ret_30s_bps == pytest.approx(5)


def test_no_order_diagnostics_do_not_hide_submission(tmp_path, study):
    from trial_report import summarize

    (tmp_path / "closed_trial.json").write_text(
        json.dumps(dict(closed=True, submissions=0, fills=0, spend=0, reserved=False))
    )
    trace = dict(kind="entry_diagnostics", submitted_ns=None)

    def save():
        (tmp_path / "execution.jsonl").write_text(
            "\n".join(
                map(
                    json.dumps,
                    [
                        {"kind": "armed", "until_ns": 100},
                        trace,
                        {"kind": "halt", "local_ns": 101, "reason": "deadline"},
                    ],
                )
            )
        )

    save()
    assert summarize(tmp_path)["entry_diagnostics"] == [trace]
    trace["submitted_ns"] = 90
    save()
    with pytest.raises(ValueError):
        summarize(tmp_path)


def test_paper_trace_uses_markets_not_quote_counts(study):
    from paper_score import entry_windows

    row = dict(
        complete=True,
        feed_checks=100,
        fresh_checks=98,
        evaluations=200,
        confirmations=2,
        submitted_ns=None,
        blocked={"ioc_unmarketable": 2},
    )
    counts = entry_windows([row, dict(row, complete=False), dict(row, feed_checks=0)])
    assert counts["observed_windows"] == 1 and counts["confirmed"] == 1
    assert counts["submitted"] == 0 and counts["incomplete_or_unobserved"] == 2
    assert counts["windows_by_blocker"] == {"ioc_unmarketable": 1}
    assert counts["stale_checks"] is None
    row.update(
        condition_id="a", eligible_start_ns=10, stale_checks={"spot": 1, "up": 0, "down": 2}
    )
    assert entry_windows([row], {"a": 11})["observed_windows"] == 0
    report = entry_windows([row], {"a": 10})
    assert report["fresh_checks"] == 98 and report["feed_checks"] == 100
    assert report["stale_checks"] == row["stale_checks"]


def test_session_replay_matches_ab3_and_keeps_pause_across_1600(study):
    from session_replay import NS, RISK, Gate, band

    gate = Gate()
    for h in range(24):
        blocked = h in RISK.blocked_utc_hours
        assert gate.blocked(h * 3600 * NS) == blocked
        assert (band(h * 3600) == "off") == blocked
    t = 8 * 3600 * NS  # 16:00 Beijing
    assert band(t // NS - 1) == "12-16" and band(t // NS) == "16-21"
    for i, ms in enumerate((300, 800, 400, 500, 450)):
        assert not gate.observe(t - (6 - i) * NS, ms)
    assert gate.observe(t - NS, 501)
    assert gate.blocked(t) and not gate.observe(t + NS, 900)
    assert not gate.samples
    assert gate.blocked(t + 598 * NS) and not gate.blocked(t + 599 * NS)


def test_session_selection_can_abstain(study):
    from session_report import pick

    assert pick({"original": [-1, -1, 8], "ab3": [2, 1, -4]}) == "off"
    assert pick({"original": [1, 1, 1], "ab3": [-1, 4, 2]}) == "ab3"
    with pytest.raises(ValueError):
        pick({"original": [3, 4]})


def test_replay_pause_blocks_only_build_and_preserves_cancel_race(study):
    from session_replay import Gate

    oc, _ = study
    engine = oc.engine

    class State:
        params = oc.FIXED
        active_order = None
        sizing_decision = None
        window_start_ns = 0

        def on_spot_tick(self, mid, ts, up, dn):
            intent = engine.OrderIntent.TP_LOCK if ts >= 12 * 10**8 else engine.OrderIntent.BUILD
            return [engine.PlaceMakerBid("Up", 0.60, 5, intent)]

        def on_order_acked(self, *args):
            self.active_order = engine.ActiveOrder(*args)

        def on_order_canceled(self, cid):
            self.active_order = None

        def on_fill(self, side, qty, *args, **kwargs):
            self.active_order.size -= qty

    gate = Gate()
    for i in range(4):
        gate.observe(i, 600)
    state = State()
    rows = [
        (i * 10**8, 100, 100, BookTop(0.58, 0.60 if i == 6 else 0.62, 20, 2), BookTop(0, 0))
        for i in range(14)
    ]
    result = oc.maker_window((0, "w", "Up", rows, []), state, 5, 4, gate=gate)
    assert gate.trips == 1 and result["attempts"] == 1
    assert result["fills"][0]["adverse"]
    assert state.active_order.intent == engine.OrderIntent.TP_LOCK
