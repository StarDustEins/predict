"""Stateless, research-only BTC 5m signal. Only consumes data available to the decision."""

import math
from dataclasses import dataclass

from btc5m_buyonly.pricing import binary_fair_prob_up
from btc5m_buyonly.state_machine import BookTop


@dataclass(frozen=True)
class Context:
    anchor: float
    sigma: float

    @classmethod
    def at_open(cls, closes):
        """901 consecutive 1s closes, ending immediately before the window opens."""
        if len(closes) != 901 or not all(math.isfinite(px) and px > 0 for px in closes):
            raise ValueError("Need complete 900-second warm-up")
        rv = sum(math.log(closes[i] / closes[i - 15]) ** 2 for i in range(15, 901, 15))
        sigma = min(0.0055 / math.sqrt(60), max(0.001 / math.sqrt(60), math.sqrt(rv / 900)))
        return cls(math.fsum(closes[-60:]) / 60, sigma)

    def fair(self, closes, elapsed):
        # closes[0] is the last price before open. No price after the last second is used.
        second = int(elapsed)
        if not 0 <= elapsed < 300 or len(closes) != second + 1:
            raise ValueError("Price/event time mismatch")
        locked = closes[241:]
        return binary_fair_prob_up(
            closes[-1],
            self.anchor,
            300 - elapsed,
            self.sigma,
            twap_window_sec=60,
            locked_twap_sum=sum(locked),
            locked_twap_sec=len(locked),
        )


@dataclass(frozen=True)
class Intent:
    tick: int
    up: bool
    limit: float
    fair: float
    move: float


def decide(tick: int, prob_up: float, move: float, up: BookTop, down: BookTop):
    """Tick units are 100 ms. This function neither submits nor reserves orders."""
    if not 120 <= tick < 2700 or not math.isfinite(move) or abs(move) < 2 or not 0 <= prob_up <= 1:
        return None
    side = move > 0
    return priced(tick, prob_up, move, up, down, side)


def priced(tick, prob_up, move, up, down, side):
    book = up if side else down
    fair = prob_up if side else 1 - prob_up
    if not (0 < book.bid < book.ask and 0.53 <= book.ask <= 0.82 and book.ask_size > 0):
        return None
    if book.ask - book.bid > 0.030001 or fair - book.ask < 0.05:
        return None
    return Intent(tick, side, book.ask, fair, move)


def settle(book, order, qty=5.0):
    """Fill available top depth, with zero credit for price levels outside the limit."""
    if not 0 < book.ask <= order.limit + 1e-9 or not book.ask_size > 0:
        return 0.0, 0.0
    q = min(qty, book.ask_size)
    return q, q * (book.ask + 0.05 * book.ask * (1 - book.ask))
