"""The Pareto replay may not see a settlement label, or a later tick, when it enters."""

from __future__ import annotations

import sqlite3
import unittest
from datetime import UTC, datetime

from scripts.live_series import TapeRow
from scripts.pareto_live_replay import (
    MARKET_TICK_SQL,
    Entry,
    Tick,
    boot_diff,
    delayed_walk,
    execution,
    first_entry,
    hold_pnl,
    load_market_windows,
)
from scripts.reactive_paper_service import _calibrate_live_prob


def _raw_for(target: float, horizon: int = 15) -> float:
    lo, hi = 1e-4, 1.0 - 1e-4
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if _calibrate_live_prob(mid, horizon) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _tick(**overrides: object) -> Tick:
    fields: dict[str, object] = {
        "id": 1,
        "ts": datetime(2026, 11, 28, 5, 0, tzinfo=UTC).timestamp(),
        "slug": "s",
        "symbol": "BTC",
        "horizon": 15,
        "secs": 400.0,
        "p_raw": 0.70,
        "p_gate": 0.70,
        "ask_up": 0.60,
        "ask_down": 0.40,
        "slope": 0.0,
        "tbi": 0.0,
        "spread": 0.01,
        "ret3": None,
        "fee": 0.0,
        "depth": False,
        "fill_up": None,
        "fill_down": None,
    }
    fields.update(overrides)
    return Tick(**fields)  # type: ignore[arg-type]


def _tape(**overrides: object) -> TapeRow:
    fields: dict[str, object] = {
        "id": 1,
        "ts": 100.0,
        "slug": "s",
        "symbol": "BTC",
        "horizon_min": 15,
        "secs_to_end": 400.0,
        "spot_now": 100.0,
        "spot_open": 100.0,
        "open_source": "chainlink_twap60",
        "p_model": 0.70,
        "p_entry": 0.70,
        "taker_p": 0.70,
        "yes_bid": 0.53,
        "yes_ask": 0.54,
        "no_bid": 0.45,
        "no_ask": 0.46,
        "yes_bids": (),
        "yes_asks": ((0.54, 100.0),),
        "no_bids": (),
        "no_asks": ((0.46, 100.0),),
        "ret3_bps": 0.0,
        "d_slope_5s": 0.0,
        "eth_d_slope_5s": 0.0,
        "btc_tbi_15s": 0.0,
        "fee_rate": 0.0,
    }
    fields.update(overrides)
    return TapeRow(**fields)  # type: ignore[arg-type]


class ParetoReplayCausalityTest(unittest.TestCase):
    def test_tick_query_does_not_read_the_label_or_the_final_anchor(self) -> None:
        sql = MARKET_TICK_SQL.lower()
        self.assertNotIn("up_won", sql)
        self.assertNotIn("spot_open", sql)
        self.assertNotIn("spot_end", sql)
        self.assertNotIn("join", sql)

    def test_later_tick_does_not_change_an_earlier_entry(self) -> None:
        early = _tick(id=1, ts=1_000.0, secs=800.0, ask_up=0.60, p_gate=0.70)
        later = _tick(id=2, ts=1_100.0, secs=200.0, ask_up=0.50, p_gate=0.90)
        entry = first_entry([early, later], "ev", 0.0)
        alone = first_entry([early], "ev", 0.0)
        assert entry is not None and alone is not None
        self.assertEqual(entry.ts, early.ts)
        self.assertEqual(entry.side, alone.side)
        self.assertEqual(entry.ask, 0.60)

    def test_flipping_the_label_changes_pnl_not_the_entry(self) -> None:
        entry = first_entry([_tick()], "ev", 0.0)
        again = first_entry([_tick()], "ev", 0.0)
        assert entry is not None and again is not None
        self.assertEqual((entry.ts, entry.side, entry.ask), (again.ts, again.side, again.ask))
        quote = execution(entry, 0.0)
        assert quote is not None
        won = hold_pnl(quote[0], quote[1], entry.fee, entry.side, 1)
        lost = hold_pnl(quote[0], quote[1], entry.fee, entry.side, 0)
        self.assertNotEqual(won, lost)

    def test_v36_does_not_fall_through_to_the_other_side(self) -> None:
        # UP has the higher edge and fails the gate. DOWN would pass on its own.
        tick = _tick(p_gate=0.36, ask_up=0.25, ask_down=0.62)
        self.assertIsNone(first_entry([tick], "v36", 0.0))
        down_only = _tick(p_gate=0.36, ask_up=0.70, ask_down=0.615)
        entry = first_entry([down_only], "v36", 0.0)
        assert entry is not None
        self.assertEqual(entry.side, "DOWN")

    def test_v36_uses_the_calibrated_raw_probability(self) -> None:
        tick = _tick(
            p_gate=None,
            p_raw=_raw_for(0.70),
            ask_up=0.67,
            ask_down=0.40,
        )
        entry = first_entry([tick], "v36", 0.0)
        assert entry is not None
        self.assertEqual(entry.side, "UP")

    def test_stored_gate_prob_is_not_calibrated_again(self) -> None:
        tick = _tick(p_raw=0.99, p_gate=0.36, ask_up=0.25, ask_down=0.62)
        self.assertIsNone(first_entry([tick], "v36", 0.0))

    def test_ret3_blocks_only_the_side_it_opposes(self) -> None:
        up = _tick(p_gate=0.70, ask_up=0.67, ask_down=0.40, ret3=-9.0)
        self.assertIsNone(first_entry([up], "v36", 0.0))
        allowed = _tick(p_gate=0.70, ask_up=0.67, ask_down=0.40, ret3=-8.0)
        entry = first_entry([allowed], "v36", 0.0)
        assert entry is not None
        self.assertEqual(entry.side, "UP")

    def test_blackout_and_window_are_skipped(self) -> None:
        hour2 = datetime(2026, 11, 28, 2, 15, tzinfo=UTC).timestamp()
        hour4 = datetime(2026, 11, 28, 4, 15, tzinfo=UTC).timestamp()
        early = _tick(id=1, ts=hour2, secs=400.0, p_gate=0.90, ask_up=0.55)
        later = _tick(id=2, ts=hour4, secs=400.0, p_gate=0.70, ask_up=0.60)
        entry = first_entry([early, later], "ev", 0.0)
        assert entry is not None
        self.assertEqual(entry.ts, hour4)
        self.assertIsNone(first_entry([early], "ev", 0.0))
        outside = _tick(id=3, ts=hour4 - 100.0, secs=30.0, p_gate=0.95, ask_up=0.55)
        inside = _tick(id=4, ts=hour4, secs=400.0)
        chosen = first_entry([outside, inside], "ev", 0.0)
        assert chosen is not None
        self.assertEqual(chosen.ts, hour4)

    def test_two_ticks_are_required_when_confirm_is_two(self) -> None:
        first = _tick(id=1, ts=1_000.0)
        second = _tick(id=2, ts=1_001.0, ask_up=0.61)
        third = _tick(id=3, ts=1_002.0, ask_up=0.50, p_gate=0.95)
        self.assertIsNone(first_entry([first], "ev", 0.0, confirm=2))
        entry = first_entry([first, second, third], "ev", 0.0, confirm=2)
        assert entry is not None
        self.assertEqual(entry.ts, second.ts)
        self.assertEqual(entry.ask, 0.61)

    def test_a_gap_restarts_the_confirm(self) -> None:
        ticks = [
            _tick(id=1, ts=1_000.0),
            _tick(id=2, ts=1_010.0),
            _tick(id=3, ts=1_011.0),
        ]
        entry = first_entry(ticks, "ev", 0.0, confirm=2, max_gap=5.0)
        assert entry is not None
        self.assertEqual(entry.ts, 1_011.0)

    def test_walk_quote_does_not_change_the_side(self) -> None:
        quoted = _tick(depth=True, fill_up=(0.90, 10.0), fill_down=(0.10, 10.0))
        bare = _tick(depth=True, fill_up=None, fill_down=None)
        a = first_entry([quoted], "ev", 0.0)
        b = first_entry([bare], "ev", 0.0)
        assert a is not None and b is not None
        self.assertEqual((a.ts, a.side, a.ask), (b.ts, b.side, b.ask))

    def test_missing_depth_is_not_filled_at_the_decision_ask(self) -> None:
        entry = first_entry([_tick(depth=True)], "ev", 0.0)
        assert entry is not None
        self.assertIsNone(execution(entry, 0.0))
        bbo = first_entry([_tick(ask_up=0.75, p_gate=0.80)], "ev", 0.0)
        assert bbo is not None
        self.assertEqual(execution(bbo, 0.0), (0.75, 10.0))
        self.assertIsNone(execution(bbo, 0.04))

    def test_delayed_walk_uses_the_book_inside_the_live_window(self) -> None:
        signal = _tape(id=1, ts=100.0, yes_ask=0.54, yes_asks=((0.10, 100.0),))
        too_soon = _tape(id=2, ts=101.0, yes_asks=((0.10, 100.0),))
        on_time = _tape(id=3, ts=101.3, taker_p=0.70, yes_asks=((0.55, 100.0),))
        too_late = _tape(id=4, ts=104.0, yes_asks=((0.10, 100.0),))
        tick = _tick(id=1, ts=100.0, ask_up=0.54, fee=0.0)
        rows = [signal, too_soon, on_time, too_late]
        self.assertEqual(delayed_walk(rows, tick, "UP"), (0.55, 10.0))
        self.assertIsNone(delayed_walk([signal, too_soon, too_late], tick, "UP"))
        slipped = _tape(id=3, ts=101.3, taker_p=0.70, yes_asks=((0.70, 100.0),))
        self.assertIsNone(delayed_walk([signal, slipped], tick, "UP"))

    def test_hold_pnl_matches_shares_times_outcome_minus_spent(self) -> None:
        self.assertAlmostEqual(hold_pnl(0.50, 10.0, 0.0, "UP", 1) or 0.0, 10.0)
        self.assertAlmostEqual(hold_pnl(0.50, 10.0, 0.0, "UP", 0) or 0.0, -10.0)

    def test_bootstrap_of_identical_books_is_zero(self) -> None:
        low, high = boot_diff({"a": 1.0, "b": -2.0}, {"a": 1.0, "b": -2.0}, ["a", "b"], draws=200)
        self.assertEqual(low, 0.0)
        self.assertEqual(high, 0.0)

    def test_loaded_ticks_ignore_a_flipped_settlement(self) -> None:
        con = sqlite3.connect(":memory:")
        con.execute(
            """
            CREATE TABLE windows (
                slug TEXT, symbol TEXT, horizon_min INT, start_epoch REAL,
                taker_fee_rate REAL, up_won INT
            )
            """
        )
        con.execute(
            """
            CREATE TABLE market_ticks (
                id INT, ts REAL, slug TEXT, symbol TEXT, horizon_min INT, secs_to_end REAL,
                p_model REAL, yes_ask REAL, no_ask REAL, eth_d_slope_5s REAL,
                btc_tbi_15s REAL, spread_c REAL
            )
            """
        )
        raw = _raw_for(0.70)
        con.execute("INSERT INTO windows VALUES ('s','BTC',15,1000,0,1)")
        con.execute(
            "INSERT INTO market_ticks VALUES (1,1000,'s','BTC',15,800,?,0.60,0.40,0,0,1)",
            (raw,),
        )
        con.execute(
            "INSERT INTO market_ticks VALUES (2,1010,'s','BTC',15,200,?,0.50,0.40,0,1,1)",
            (raw,),
        )
        windows, labels = load_market_windows(con)
        first = first_entry(windows[0].ticks, "ev", 0.0)
        con.execute("UPDATE windows SET up_won=0 WHERE slug='s'")
        again_windows, again_labels = load_market_windows(con)
        second = first_entry(again_windows[0].ticks, "ev", 0.0)
        assert first is not None and second is not None
        self.assertEqual(labels["s"], 1)
        self.assertEqual(again_labels["s"], 0)
        self.assertEqual((first.ts, first.side, first.ask), (second.ts, second.side, second.ask))
        self.assertEqual(first.ts, 1000.0)
        self.assertNotIn("up_won", first.__dict__ if hasattr(first, "__dict__") else {})
        self.assertIsInstance(first, Entry)


if __name__ == "__main__":
    unittest.main()
