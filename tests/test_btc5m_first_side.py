from math import isclose

from scripts.btc5m_first_side import Signal, replay

from poly_mm.state_machine import BookTop


def pair(up, down, size=100):
    return BookTop(up - 0.01, up, size, size), BookTop(down - 0.01, down, size, size)


def test_direction_lock_allows_later_same_side_but_never_invents_first_fill():
    path = [Signal(t, s, 5, 0.5, 0.51) for t, s in [(0, "Down"), (14, "Up"), (16, "Down")]]
    book = {4: pair(0.35, 0.66), 18: pair(0.49, 0.52), 20: pair(0.52, 0.49)}
    baseline, locked, once = [replay(path, book, "Down", 4, 9, p) for p in ("base", "lock", "once")]
    assert baseline[:2] == (2, "Up") and baseline[3] < 0
    assert locked[:2] == (2, "Down") and locked[3] > 0
    assert once == (1, "", 0, 0)


def test_rejection_backoff_begins_at_reply_and_increases():
    path = [Signal(t, "Up", 5, 0.5, 0.51) for t in (0, 13, 14, 32, 33)]
    book = {
        4: pair(0.55, 0.46),
        17: pair(0.45, 0.56),
        18: pair(0.55, 0.46),
        36: pair(0.45, 0.56),
        37: pair(0.46, 0.55),
    }
    assert replay(path, book, "Up", 4, 9, "base")[:2] == (3, "Up")
    assert replay(path, book, "Up", 4, 22, "base")[:2] == (2, "Up")


def test_extra_price_does_not_raise_principal_or_ignore_depth():
    path = [Signal(0, "Up", 5, 0.50, 0.51)]
    book = {4: pair(0.51, 0.50)}
    assert replay(path, book, "Up", 4, 9, "base")[1] == ""
    n, side, cost, pnl = replay(path, book, "Up", 4, 9, "extra")
    assert (n, side) == (1, "Up")
    assert isclose(cost, 2.5 * (1 + 0.05 * 0.49))
    assert isclose(pnl, 2.5 / 0.51 - cost)
    book[4] = pair(0.51, 0.50, 2)
    assert isclose(replay(path, book, "Up", 4, 9, "extra")[2], 2 * 0.51 * (1 + 0.05 * 0.49))


def test_unavailable_quote_and_outcome_independence():
    path = [Signal(0, "Up", 5, 0.5, 0.5)]
    assert replay(path, {}, "Up", 4, 9, "base") == (1, "", 0, 0)
    book = {4: pair(0.49, 0.52)}
    assert (
        replay(path, book, "Up", 4, 9, "base")[:3] == replay(path, book, "Down", 4, 9, "base")[:3]
    )
