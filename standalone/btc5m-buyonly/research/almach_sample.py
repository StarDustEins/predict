"""Three fixed days, stratified by UTC hour, independently of Almach participation."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from history_books import build
from sample_history import catalog, download


def prepare(root):
    path = root / "almach_books"
    path.mkdir(exist_ok=True)
    hours = [datetime(2026, 12, d, h, tzinfo=UTC) for d in (8, 9, 10) for h in range(0, 24, 4)]
    catalog(path, hours)
    ids = json.loads((path / "catalog.json").read_text())

    def collect(hour):
        key = hour.strftime("%Y-%m-%dT%H")
        if not (path / (key + ".l1.gz")).exists():
            download(path, hour)
            build(path / (key + ".parquet"), ids, 100)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(collect, hours))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
