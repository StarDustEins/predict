"""Build fixed research samples independently of market moves, using the existing archive reader."""

import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from history_books import build
from sample_history import HOURS, catalog, download


def hours_for(name):
    if name == "btc5_dec6":
        return [datetime(2026, 12, 6, h, tzinfo=UTC) for h in range(3, 8)]
    if name == "btc5_dec11":
        return [datetime(2026, 12, 11, h, tzinfo=UTC) for h in range(13)]
    weeks = {"btc5_prior": 16, "btc5_ab6_holdout": 9, "btc5_late_holdout": 2}
    if name in weeks:
        first = datetime(2026, 11, weeks[name], tzinfo=UTC)
        return [
            first + timedelta(days=i, hours=HOURS[(i * 5 + j * 7) % len(HOURS)])
            for i in range(7)
            for j in range(5)
        ]
    raise ValueError(name)


def prepare(root, name):
    hours = hours_for(name)
    dest = root / name
    dest.mkdir(exist_ok=True)
    catalog(dest, hours)
    ids = json.loads((dest / "catalog.json").read_text())

    def collect(hour):
        key = hour.strftime("%Y-%m-%dT%H")
        out = dest / (key + ".l1.gz")
        path = dest / (key + ".parquet")
        for source in ("btc5_hist", "btc5_confirm"):
            src = root / source / out.name
            if not out.exists() and src.is_file():
                shutil.copyfile(src, out)
        if not out.exists():
            category = "crypto" if hour < datetime(2026, 11, 22, tzinfo=UTC) else "crypto.bitcoin"
            download(dest, hour, category)
            build(path, ids, 100)
        return key, hashlib.sha256(out.read_bytes()).hexdigest()

    with ThreadPoolExecutor(5) as pool:
        values = dict(pool.map(collect, hours))
    (dest / "l1_sha256.json").write_text(json.dumps(values, indent=2))


if __name__ == "__main__":
    for name in sys.argv[2:]:
        prepare(Path(sys.argv[1]), name)
