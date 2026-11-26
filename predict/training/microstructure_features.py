"""从 Binance 原始事件构造可审计的微观结构特征。"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from predict.training.microstructure import DATA_DIR

WINDOWS = (1, 5, 15, 30)
MARKOUTS = (5, 15, 30, 60)


def _levels(raw: Iterable[Iterable[str]]) -> dict[float, float]:
    return {float(price): float(size) for price, size in raw if float(size) > 0}


@dataclass
class Book:
    bids: dict[float, float]
    asks: dict[float, float]
    valid: bool = False

    @classmethod
    def empty(cls) -> Book:
        return cls({}, {})

    def snapshot(self, raw: dict) -> None:
        self.bids = _levels(raw.get("bids", []))
        self.asks = _levels(raw.get("asks", []))
        self.valid = False

    def update(self, raw: dict) -> tuple[float, float, float]:
        old_bid = max(self.bids, default=float("nan"))
        old_ask = min(self.asks, default=float("nan"))
        add_qty = cancel_qty = 0.0
        for side, changes in ((self.bids, raw.get("b", [])), (self.asks, raw.get("a", []))):
            for price_text, size_text in changes:
                price, new_size = float(price_text), float(size_text)
                old_size = side.get(price, 0.0)
                delta = new_size - old_size
                if delta > 0:
                    add_qty += delta
                elif delta < 0:
                    cancel_qty += -delta
                if new_size > 0:
                    side[price] = new_size
                else:
                    side.pop(price, None)
        new_bid = max(self.bids, default=float("nan"))
        new_ask = min(self.asks, default=float("nan"))
        bid_ofi = self._top_delta(old_bid, new_bid, self.bids, reverse=True)
        ask_ofi = self._top_delta(old_ask, new_ask, self.asks, reverse=False)
        return add_qty, cancel_qty, bid_ofi - ask_ofi

    @staticmethod
    def _top_delta(
        old_price: float, new_price: float, side: dict[float, float], *, reverse: bool
    ) -> float:
        if pd.isna(old_price) or pd.isna(new_price):
            return 0.0
        old_size = side.get(old_price, 0.0)
        new_size = side.get(new_price, 0.0)
        if reverse and new_price > old_price:
            return new_size
        if not reverse and new_price < old_price:
            return -new_size
        if new_price == old_price:
            return new_size - old_size
        return -old_size

    def top(self, depth: int = 5) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return (
            sorted(self.bids.items(), reverse=True)[:depth],
            sorted(self.asks.items())[:depth],
        )


def _read(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _trade_row(row: dict) -> dict:
    quantity = float(row["quantity"])
    signed = quantity if row["aggressor"] == "BUY" else -quantity
    return {"ts": pd.Timestamp(row["recv_ts_ns"], unit="ns", tz="UTC"), "signed": signed,
            "buy_qty": quantity if signed > 0 else 0.0, "sell_qty": quantity if signed < 0 else 0.0,
            "trade_qty": quantity}


def build_market_features(
    trade_path: Path,
    depth_path: Path,
    *,
    freq: str = "1s",
) -> pd.DataFrame:
    """按本地接收时间重放单一 symbol/market，输出严格因果的秒级特征。"""
    events = sorted(_read(trade_path) + _read(depth_path), key=lambda row: row["recv_ts_ns"])
    book = Book.empty()
    buckets: dict[pd.Timestamp, dict] = {}
    for row in events:
        ts = pd.Timestamp(row["recv_ts_ns"], unit="ns", tz="UTC")
        if row.get("kind") == "snapshot":
            raw = row["raw"]
            book.snapshot({"bids": raw.get("bids", raw.get("b", [])),
                           "asks": raw.get("asks", raw.get("a", []))})
            continue
        if row.get("kind") == "sync":
            book.valid = bool(row.get("synced"))
            continue
        if row.get("kind") == "gap":
            book.valid = False
            continue
        if row.get("kind") == "aggTrade":
            trade = _trade_row(row)
            buy_qty, sell_qty = trade["buy_qty"], trade["sell_qty"]
        elif row.get("kind") == "depthUpdate" and book.valid:
            add_qty, cancel_qty, ofi = book.update(row["raw"])
            buy_qty = sell_qty = 0.0
        else:
            continue
        bucket = ts.floor(freq)
        item = buckets.setdefault(bucket, {"buy_qty": 0.0, "sell_qty": 0.0,
                                           "add_qty": 0.0, "cancel_qty": 0.0, "ofi": 0.0})
        item["buy_qty"] += buy_qty
        item["sell_qty"] += sell_qty
        if row.get("kind") == "depthUpdate":
            item["add_qty"] += add_qty
            item["cancel_qty"] += cancel_qty
            item["ofi"] += ofi
        bid, ask = book.top()
        if book.valid and bid and ask and bid[0][0] < ask[0][0]:
            bid_qty, ask_qty = bid[0][1], ask[0][1]
            mid = (bid[0][0] + ask[0][0]) / 2
            item.update({"valid": True, "mid": mid,
                         "spread_bps": (ask[0][0] - bid[0][0]) / mid * 10000,
                         "imbalance_5": (sum(x[1] for x in bid) - sum(x[1] for x in ask)) /
                         max(sum(x[1] for x in bid) + sum(x[1] for x in ask), 1e-12),
                         "microprice": (ask[0][0] * bid_qty + bid[0][0] * ask_qty) /
                         max(bid_qty + ask_qty, 1e-12)})
        else:
            item.update({"valid": False, "mid": float("nan"), "spread_bps": float("nan"),
                         "imbalance_5": float("nan"), "microprice": float("nan")})
    rows = []
    for bucket, item in sorted(buckets.items()):
        row = {"ts": bucket, "valid": bool(item.get("valid")), "mid": item["mid"],
               "microprice": item["microprice"], "spread_bps": item["spread_bps"],
               "imbalance_5": item["imbalance_5"], "add_qty": item["add_qty"],
               "cancel_qty": item["cancel_qty"], "ofi": item["ofi"],
               "buy_qty": item["buy_qty"], "sell_qty": item["sell_qty"]}
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    flows = frame.set_index("ts")[["buy_qty", "sell_qty"]].resample(freq).sum()
    for window in WINDOWS:
        buy = flows["buy_qty"].rolling(f"{window}s", min_periods=1).sum()
        sell = flows["sell_qty"].rolling(f"{window}s", min_periods=1).sum()
        frame[f"net_flow_{window}s"] = frame["ts"].map((buy - sell).to_dict())
        ratio = buy / (buy + sell).clip(lower=1e-12)
        frame[f"buy_ratio_{window}s"] = frame["ts"].map(ratio.to_dict())
        frame[f"trade_qty_{window}s"] = frame["ts"].map((buy + sell).to_dict())
    ts_ns = frame["ts"].astype("int64").to_numpy()
    mid = frame["mid"].to_numpy()
    valid = frame["valid"].to_numpy()
    for horizon in MARKOUTS:
        target = ts_ns + horizon * 1_000_000_000
        positions = np.searchsorted(ts_ns, target, side="left")
        markout = np.full(len(frame), np.nan)
        in_range = positions < len(frame)
        rows_at_target = np.flatnonzero(in_range)
        matched = positions[in_range]
        timely = ts_ns[matched] - target[in_range] <= 1_000_000_000
        continuous = np.array([
            valid[i] and valid[j] and valid[i:j + 1].all()
            for i, j in zip(rows_at_target, matched, strict=True)
        ])
        keep = timely & continuous & np.isfinite(mid[rows_at_target]) & np.isfinite(mid[matched])
        markout[rows_at_target[keep]] = mid[matched[keep]] / mid[rows_at_target[keep]] - 1
        frame[f"markout_{horizon}s"] = markout
    return frame


def build_all(data_dir: Path = DATA_DIR) -> list[Path]:
    output_dir = data_dir / "features"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for trade_path in sorted((data_dir / "aggtrade").glob("*.jsonl.gz")):
        stem = trade_path.name.replace(".aggtrade.jsonl.gz", "")
        depth_path = data_dir / ".." / "binance_microstructure" / "depth" / f"{stem}.depth.jsonl.gz"
        if not depth_path.exists():
            continue
        frame = build_market_features(trade_path, depth_path)
        output = output_dir / f"{stem}.features.parquet"
        frame.to_parquet(output, index=False)
        outputs.append(output)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    for path in build_all(args.data_dir):
        print(path)


if __name__ == "__main__":
    main()
