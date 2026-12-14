"""Research only. Sample BTC 5m books independently of settlement or price moves."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

BASE = "https://huggingface.co/datasets/chitoyuuri/polymarket-l2-v3-1-archive/resolve/main/v3.1"
HOURS = (*range(13), 17, 18, 19, 20)


def sample_hours(batch=0):
    if batch not in (0, 1):
        raise ValueError("Choose batch 0 or 1")
    for i in range(15):
        day = datetime(2026, 11, 23, tzinfo=UTC) + timedelta(days=i)
        for j in range(batch * 5, batch * 5 + 5):
            yield day + timedelta(hours=HOURS[(i * 5 + j * 7) % len(HOURS)])


def download(root, hour, category="crypto.bitcoin"):
    prefix = hour.strftime("%Y-%m-%dT%H")
    target = root / (prefix + ".parquet")
    if target.is_file() or (
        target.with_suffix(".csv.gz").is_file() and target.with_suffix(".l1.gz").is_file()
    ):
        return
    url = f"{BASE}/{hour:%Y-%m-%d/%H}/{prefix}.{category}.parquet"
    tmp = target.with_suffix(".part")
    result = subprocess.run(
        ["curl", "-fsSL", "--http1.1", "--retry", "2", "--max-time", "180", "-o", str(tmp), url]
    )
    if result.returncode == 0:
        with tmp.open("rb") as f:
            f.seek(-4, 2)
            if f.read() == b"PAR1":
                tmp.replace(target)
                print(prefix, target.stat().st_size, flush=True)
                return
    raise RuntimeError(f"Missing {prefix}, rerun the download to resume")


def catalog(root, hours):
    path = root / "catalog.json"
    if path.is_file():
        expected = {str(int(h.timestamp()) + t) for h in hours for t in range(0, 3600, 300)}
        if set(json.loads(path.read_text())) != expected:
            raise ValueError("Choose a separate directory for each market sample")
        return
    slugs = {
        f"btc-updown-5m-{int(h.timestamp()) + offset}": int(h.timestamp()) + offset
        for h in hours
        for offset in range(0, 3600, 300)
    }
    rows = {}
    with httpx.Client(timeout=30) as client:
        for i in range(0, len(slugs), 50):
            batch = list(slugs)[i : i + 50]
            r = client.get(
                "https://gamma-api.polymarket.com/markets",
                params={"slug": batch, "closed": "true", "limit": 100},
            )
            r.raise_for_status()
            for m in r.json():
                if not m["closed"] or m["slug"] not in batch:
                    continue
                sides = json.loads(m["outcomes"])
                prices = list(map(float, json.loads(m["outcomePrices"])))
                tokens = json.loads(m["clobTokenIds"])
                if sorted(prices) != [0, 1] or sorted(sides) != ["Down", "Up"]:
                    continue
                rows[slugs[m["slug"]]] = [
                    m["conditionId"],
                    sides[prices.index(1)],
                    f"{int(tokens[sides.index('Up')]):064X}",
                    f"{int(tokens[sides.index('Down')]):064X}",
                ]
    if len(rows) != len(slugs):
        raise ValueError(f"Market coverage {len(rows)}/{len(slugs)}")
    path.write_text(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hours = list(sample_hours(batch))
    catalog(root, hours)
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(download, root, h) for h in hours]
        for job in jobs:
            job.result()
