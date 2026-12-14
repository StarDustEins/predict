"""Cache historical public TWAP thresholds. Never pass closing metadata to the signal."""

import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/research"
OUT = ROOT / "endgame"
SOURCE = "https://data.chain.link/streams/btc-usd-twap-60s-streams"


def slug(iv, ws):
    return f"btc-updown-{'1h' if iv == 60 else str(iv) + 'm'}-{ws}"


def fetch(batch):
    base = "https://gamma-api.polymarket.com/events?closed=true&limit=100&slug="
    url = base + "&slug=".join(batch)
    rows = json.loads(
        subprocess.check_output(
            ["curl", "--compressed", "--retry", "2", "--max-time", "25", "-fsS", url]
        )
    )
    for row in rows:
        if row["slug"] not in batch:
            raise ValueError("unexpected market")
        market = row["markets"][0]
        meta = row.get("eventMetadata") or {}
        yield (
            row["slug"],
            dict(
                source=row.get("resolutionSource"),
                cid=market.get("conditionId"),
                strike=meta.get("priceToBeat"),
                final=meta.get("finalPrice"),
                rate=(market.get("feeSchedule") or {}).get("rate"),
            ),
        )


def main(folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "anchors.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    wanted = set()
    with (folder / "windows.csv").open() as f:
        for row in csv.DictReader(f):
            iv, ws = int(row["iv"]), int(row["ws"])
            wanted.add(slug(iv, ws))
            wanted.add(slug(5, ws + iv * 60 - 300))
            if iv == 60:
                wanted.add(slug(15, ws + 2700))
    todo = sorted(wanted - cache.keys(), key=lambda s: -int(s.split("-")[-1]))
    for i in range(0, len(todo), 80):
        batch = todo[i : i + 80]
        try:
            cache.update(fetch(batch))
        except (subprocess.CalledProcessError, ValueError) as exc:
            print("Retry by rerunning", i, type(exc).__name__, flush=True)
            continue
        if i % 800 == 0 or i + 80 >= len(todo):
            path.with_suffix(".tmp").write_text(json.dumps(cache))
            path.with_suffix(".tmp").replace(path)
            print(i, len(cache), len(wanted), flush=True)
    if wanted - cache.keys():
        raise SystemExit(f"{len(wanted - cache.keys())} market records missing. Rerun to resume.")


if __name__ == "__main__":
    main()
