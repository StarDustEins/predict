import pytest
from scripts.run_rgmm5_refill_paper import Feed, exit_fill, row_to_position, settle


def fixture(side="Up", restored=10):
    f = Feed("c", {"1": side, "2": "Down" if side == "Up" else "Up"})
    for i in range(101):
        size = 3 if 21 <= i < 30 else restored if i >= 30 else 10
        f.update(
            dict(event_type="book", market="c", asset_id="1", bids=[dict(price=".48", size=size)]),
            i * 100,
        )
        if i in (10, 20, 40):
            f.update(
                dict(
                    event_type="last_trade_price",
                    market="c",
                    asset_id="2",
                    side="BUY",
                    price=".52",
                    size="7",
                ),
                i * 100 + 2,
            )
    return f


@pytest.mark.parametrize("side", ["Up", "Down"])
def test_flow(side):
    f = fixture(side)
    assert f.classify(side, 10000)["reason"] == "refill"
    assert fixture(side, 9).classify(side, 10000)["reason"] == "filtered"
    assert f.classify(side, 9999)["reason"] == "missing_depth"
    row = (1, "c", side, 5, 0.49, 0.06248, 2.51248, 10.4, 400)
    assert row_to_position(row, f, 11000)["state"] == "open"
    assert row_to_position(row, f, 21000)["reason"] == "late_source"
    f.update(
        dict(
            event_type="price_change",
            market="c",
            price_changes=[dict(asset_id="1", side="BUY", price=".48", size="0", best_bid=".47")],
        ),
        10100,
    )
    assert f.quote(side, 10100) is None
    assert f.quote(side, 10000) == (4800, 10)


@pytest.mark.parametrize(
    ("bid", "sold"), [(None, 0), ((5700, 20), 0), ((5800, 2), 2), ((6000, 10), 5)]
)
def test_exit(bid, sold):
    p = dict(qty=5, side="Up", cost=2.51248)
    exit_fill(p, (6000, 5), bid)
    assert p["sold"] == sold and p["remaining"] == 5 - sold
    settle(p, "Up")
    price = bid[0] / 10000 if bid else 0
    assert p["net"] == pytest.approx(
        5 - sold + sold * price - round(sold * 0.05 * price * (1 - price), 5) - p["cost"]
    )
    assert p["hold_net"] == pytest.approx(5 - p["cost"])
