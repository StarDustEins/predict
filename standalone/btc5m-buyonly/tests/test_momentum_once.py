import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    import momentum_once as m
    from almach_signal import Intent

    order = dict(
        side="BUY",
        order_type="FAK",
        post_only=False,
        signature_type=3,
        maker="funder",
        token_id="42",
        builder="0x00",
        maker_amount=1000000,
        taker_amount=1666600,
    )
    t = m.START * 1000 + 12300
    monkeypatch.setattr(m, "now", lambda: t)
    return m, Intent(123, True, 0.60, 0.71, 3.0), order


@pytest.mark.parametrize(
    "bad",
    [
        dict(side="SELL"),
        dict(order_type="GTC"),
        dict(maker_amount=1000001),
        dict(taker_amount=1400000),
        dict(token_id="wrong"),
        dict(signature_type=1),
        dict(maker="other"),
        dict(builder="0x02"),
    ],
)
def test_verify_minimum_order(probe, bad):
    m, sig, order = probe
    m.verify_ticket(SimpleNamespace(**order), "42", sig.limit, "funder")
    with pytest.raises(m.Guard):
        m.verify_ticket(SimpleNamespace(**(order | bad)), "42", sig.limit, "funder")


def test_timeout_consumes_sole_attempt(tmp_path, probe):
    m, sig, order = probe
    sent = []

    def create(**kw):
        assert kw == dict(
            asset_id="42",
            side="BUY",
            amount="1.00",
            max_spend="1.05",
            max_price="0.60",
            order_type="FAK",
        )
        return SimpleNamespace(**order)

    def post(ticket):
        assert (tmp_path / "BUILD.json").is_file()
        sent.append(ticket)
        raise TimeoutError("not for logs")

    sdk = SimpleNamespace(create_market_order=create, post_order=post)
    args = (tmp_path, m.START, sig, "42", "c", sdk, "funder", lambda: None)
    m.dispatch(*args)
    result = (tmp_path / "result.json").read_text()
    assert "not for logs" not in result
    assert json.loads(result)["state"] == "unconfirmed"
    with pytest.raises(FileExistsError):
        m.dispatch(*args)
    assert len(sent) == 1


def test_failed_checks_never_post(tmp_path, probe):
    m, sig, order = probe
    sdk = SimpleNamespace(create_market_order=lambda **kw: SimpleNamespace(**order))

    def check():
        raise m.Guard("late")

    with pytest.raises(m.Guard, match="late"):
        m.dispatch(tmp_path, m.START, sig, "42", "c", sdk, "funder", check)
    assert (tmp_path / "BUILD.json").exists()
    assert not (tmp_path / "result.json").exists()


def test_time_expiry_and_stop_file(tmp_path, probe):
    m, sig, _ = probe
    for start, delta in [(m.START, -1), (m.START, 501), (m.END, 0), (m.START - 300, 0)]:
        with pytest.raises(m.Guard):
            m.timely(start, sig, start * 1000 + 12300 + delta, tmp_path)
    (tmp_path / "HALT").touch()
    with pytest.raises(m.Guard, match="operator_stop"):
        m.timely(m.START, sig, m.now(), tmp_path)


def test_audit_requires_trade_identity_and_agreed_winner(tmp_path, probe, monkeypatch):
    import momentum_audit as audit

    m, sig, _ = probe
    monkeypatch.setenv("POLYMARKET_FUNDER", "dummy")
    m.store_once(
        tmp_path / "BUILD.json",
        dict(condition="c", token="42", signal=m.asdict(sig), at=m.now(), s=m.START),
    )
    m.store_once(
        tmp_path / "result.json",
        dict(order_id="mine", sent=m.now(), ack=m.now() + 300, state="matched"),
    )
    events = [
        dict(
            id="a",
            market="c",
            asset_id="42",
            taker_order_id="mine",
            status="CONFIRMED",
            size="1.66",
            transaction_hash="aaa",
        ),
        dict(
            id="b",
            market="c",
            asset_id="42",
            taker_order_id="other",
            status="CONFIRMED",
            size="10",
            transaction_hash="bbb",
        ),
    ]

    def read(client, origin, path, params=None, auth=False):
        if path == "/data/orders":
            return dict(data=[], next_cursor="LTE=")
        if path == "/data/trades":
            return dict(data=events, next_cursor="LTE=")
        if path == "/v2/activity":
            return dict(
                pagination={"has_more": False},
                data=[
                    dict(
                        type="TRADE",
                        side="BUY",
                        outcome="Up",
                        condition_id="c",
                        transaction_hash=e["transaction_hash"],
                        size=e["size"],
                        usdc_size="1.02",
                    )
                    for e in events
                ],
            )
        if path == "/v2/resolutions":
            return dict(data=[dict(condition_id="c", status="resolved", payouts=[1, 0])])
        if path == "/markets":
            return [dict(conditionId="c", outcomes='["Up","Down"]', outcomePrices='["1","0"]')]
        raise AssertionError(path)

    monkeypatch.setattr(audit, "read", read)
    result = audit.inspect(None, tmp_path)
    assert result["matched"] == 1 and result["confirmed"] == 1 and result["related"] == 2
    assert result["net"] == "0.64" and result["cost"] == "1.02"
    events[0]["status"] = "PENDING"
    assert "net" not in audit.inspect(None, tmp_path)


@pytest.mark.parametrize("marker", ["signal.json", "BUILD.json", "result.json", "HALT"])
def test_supervised_final_window_cannot_restore_spent_quota(tmp_path, probe, marker):
    import momentum_last as last

    m, _, _ = probe
    with pytest.raises(FileNotFoundError):
        last.validate(tmp_path, last.FINAL - 20)
    m.store_once(
        tmp_path / "started.json", dict(start=m.START, end=m.END, at=m.START * 1000 - 30000)
    )
    last.validate(tmp_path, last.FINAL - 20)
    with pytest.raises(m.Guard):
        last.validate(tmp_path, last.FINAL)
    with pytest.raises(m.Guard):
        last.validate(tmp_path, last.FINAL - 301)
    (tmp_path / marker).touch()
    with pytest.raises(m.Guard):
        last.validate(tmp_path, last.FINAL - 20)
