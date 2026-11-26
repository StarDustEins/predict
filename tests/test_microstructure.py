from __future__ import annotations

import unittest

from predict.training.microstructure import (
    aggressor_side,
    depth_bridges_snapshot,
    depth_contiguous,
)


class MicrostructureTests(unittest.TestCase):
    def test_aggtrade_maker_flag_maps_to_taker_side(self) -> None:
        self.assertEqual(aggressor_side({"m": True}), "SELL")
        self.assertEqual(aggressor_side({"m": False}), "BUY")

    def test_depth_snapshot_bridge_checks_update_range(self) -> None:
        self.assertTrue(depth_contiguous(100, {"U": 99, "u": 101}, "spot"))
        self.assertTrue(depth_contiguous(100, {"U": 101, "u": 101}, "spot"))
        self.assertFalse(depth_contiguous(100, {"U": 102, "u": 103}, "spot"))
        self.assertTrue(depth_bridges_snapshot(100, {"U": 100, "u": 101}, "perp"))
        self.assertFalse(depth_bridges_snapshot(100, {"U": 102, "u": 103}, "perp"))
        self.assertTrue(depth_contiguous(100, {"pu": 100, "U": 105, "u": 108}, "perp"))
        self.assertFalse(depth_contiguous(100, {"pu": 99, "U": 100, "u": 101}, "perp"))

    def test_depth_book_freezes_on_gap_until_synced_snapshot(self) -> None:
        from predict.training.microstructure_features import Book

        book = Book.empty()
        book.snapshot({"bids": [["99", "2"]], "asks": [["101", "3"]]})
        self.assertFalse(book.valid)
        book.valid = True
        book.update({"b": [["99", "0"]], "a": []})
        book.valid = False
        self.assertFalse(book.valid)
        book.snapshot({"bids": [["100", "2"]], "asks": [["101", "3"]]})
        self.assertFalse(book.valid)


if __name__ == "__main__":
    unittest.main()
