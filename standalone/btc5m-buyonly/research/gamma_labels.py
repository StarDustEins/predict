"""Download only final binary BTC-5m results for the audit period. No private API."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx


def closed_labels(starts: list[int]) -> dict[str, str]:
    labels = {}
    with httpx.Client(timeout=30) as client:
        for i in range(0, len(starts), 50):
            slugs = [f"btc-updown-5m-{s}" for s in starts[i : i + 50]]
            resp = client.get(
                "https://gamma-api.polymarket.com/markets",
                params={"slug": slugs, "closed": "true", "limit": 100},
            )
            resp.raise_for_status()
            for market in resp.json():
                if market["slug"] not in slugs or market["closed"] is not True:
                    continue
                prices = list(map(float, json.loads(market["outcomePrices"])))
                sides = json.loads(market["outcomes"])
                if sorted(prices) == [0, 1] and sorted(sides) == ["Down", "Up"]:
                    labels[market["conditionId"]] = sides[prices.index(1)]
    return labels


def fetch(path: Path) -> None:
    starts = range(
        int(datetime(2026, 12, 6, 3, 35, tzinfo=UTC).timestamp()),
        int(datetime(2026, 12, 12, 2, 15, tzinfo=UTC).timestamp()),
        300,
    )
    labels = closed_labels(list(starts))
    path.write_text(json.dumps(labels, sort_keys=True))
    print(len(labels), "closed markets for", len(starts), "slots")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
