from pathlib import Path

import pytest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    import almach_fetch
    import almach_passive
    import almach_replay
    import almach_review

    return almach_fetch, almach_passive, almach_replay, almach_review


def test_split_reconciles_cash_and_same_second(lab):
    review = lab[3]
    fills = [
        dict(side="Up", qty=7, cost=4.21, price=0.60, elapsed=30),
        dict(side="Down", qty=5, cost=1.50, price=0.30, elapsed=30),
    ]
    r = review.split(dict(s=0, winner="Up", fills=fills))
    assert r["side"] is None and r["price"] is None
    assert r["pair"] == 5
    assert r["locked"] == pytest.approx(5 * (1 - 4.21 / 7 - 0.3))
    assert r["locked"] + r["residual"] == pytest.approx(1.29)
    assert review.summary([r])["first"] == 0


def test_activity_boundary_preserves_multiplicity(lab, monkeypatch):
    fetch = lab[0]

    def page(client, url, params):
        return dict(
            data=[dict(proxy_wallet=fetch.WALLET, timestamp=t) for t in (9, 10, 10, 11, 12)],
            pagination={"has_more": False},
        )

    monkeypatch.setattr(fetch, "get", page)
    assert [r["timestamp"] for r in fetch.segment(None, "activity", 10, 12)] == [10, 10, 11]


def test_no_book_cross_or_stale_depth_reuse(lab):
    from btc5m_buyonly.state_machine import BookTop

    rest = lab[1].rest
    rows = [(None, None, None, BookTop(0.2, a, 1, 2)) for a in [0.31, 0.31, 0.29, 0.29, 0.28]]
    assert not rest(rows, 3, 0.31, 0, 1, 5, False)
    assert sum(x["qty"] for x in rest(rows, 3, 0.29, 0, 1, 5, False)) == 4
    assert not rest(rows, 3, 0.29, 0, 1, 4, True)
    assert rest(rows, 3, 0.29, 0, 1, 5, True)[0]["elapsed"] == 0.4


def test_policy_isolation_and_alignment(lab):
    replay = lab[2]
    baseline = replay.FIXED.model_dump()
    for name in replay.POLICIES:
        changed = {k for k, v in replay.policy(name).model_dump().items() if v != baseline[k]}
        assert changed <= {"tp_min_tau_sec", "tp_min_margin_cents", "tp_max_opp_price"}
    assert replay.opposite_cap(0.2, 0.035) == pytest.approx(0.165)
    assert replay.opposite_cap(0.01, 0.035) == 0
    assert replay.opposite_cap(0.7, 0.035) == 0.37
    with pytest.raises(ValueError):
        lab[3].compare({0: dict(winner="Up")}, {0: dict(winner="Down")})
