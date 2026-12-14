"""Fixed earlier-date test, three UTC hours a day across 14 full days."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from history_books import build
from sample_history import BASE, catalog, download


def hours():
    first = datetime(2026, 10, 18, tzinfo=UTC)
    return [
        first + timedelta(days=i, hours=(i * 5 + j * 8) % 24) for i in range(14) for j in range(3)
    ]


def prepare(root):
    path = root / "almach_oct"
    path.mkdir(exist_ok=True)
    catalog(path, hours())
    ids = json.loads((path / "catalog.json").read_text())

    def collect(h):
        name = h.strftime("%Y-%m-%dT%H")
        file = path / (name + ".parquet")
        if not file.exists():
            url = f"{BASE}/{h:%Y-%m-%d/%H}/{name}.crypto.parquet?download=true"
            tmp = file.with_suffix(".tmp")
            r = subprocess.run(["curl", "-fsSL", "--max-time", "85", url, "-o", str(tmp)])
            if r.returncode == 0 and tmp.stat().st_size > 4:
                with tmp.open("rb") as f:
                    f.seek(-4, 2)
                    if f.read() == b"PAR1":
                        tmp.replace(file)
            if not file.exists():
                download(path, h, "crypto")
        build(file, ids, 100)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(collect, hours()))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
