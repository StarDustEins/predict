"""Download public Binance OI and official Polymarket 4h outcomes for the fixed study."""

import csv
import json
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from study import DATA, END, START


def download(url, path):
    if not path.exists():
        pending = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "30", url, "-o", str(pending)],
            check=True,
        )
        pending.replace(path)


def metrics(i):
    day = date(2026, 9, 12) + timedelta(days=i)
    f = DATA / "metrics" / f"BTCUSDT-metrics-{day}.zip"
    download("https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/" + f.name, f)
    with zipfile.ZipFile(f) as z:
        data = z.read(z.namelist()[0])
        assert len(data.splitlines()) == 289
        f.with_suffix(".csv").write_bytes(data)


def outcomes(i):
    day = date(2026, 9, 12) + timedelta(days=i * 4)
    slugs = []
    for d in range(4):
        for h in range(0, 24, 4):
            t = datetime.combine(
                day + timedelta(days=d), time(h), tzinfo=ZoneInfo("America/New_York")
            )
            slugs.append(f"btc-updown-4h-{int(t.timestamp())}")
    f = DATA / f"gh{i:02}.json"
    download(
        "https://gamma-api.polymarket.com/events?closed=true&limit=50&slug=" + "&slug=".join(slugs),
        f,
    )
    rows = []
    for a in json.loads(f.read_text()):
        ws = int(a["slug"].split("-")[-1])
        if not START <= ws <= END - 14400:
            continue
        if int(datetime.fromisoformat(a["endDate"]).timestamp()) - ws != 14400:
            continue
        m = a["markets"][0]
        idx = json.loads(m["outcomes"]).index("Up")
        win = float(json.loads(m["outcomePrices"])[idx])
        assert m["closed"] and win in (0, 1)
        rows.append([ws, m["conditionId"], int(win)])
    return rows


if __name__ == "__main__":
    (DATA / "metrics").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(metrics, range(91)))
        rows = [row for block in pool.map(outcomes, range(23)) for row in block]
    assert len({r[0] for r in rows}) == len(rows)
    with (DATA / "four_catalog.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["ws", "cid", "won"])
        w.writerows(sorted(rows))
