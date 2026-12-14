"""Additional preselected UTC hours for out-of-period print and queue diagnostics."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from history_books import build
from sample_history import catalog, download


def prepare(root, reserve=False):
    path = root / ("almach_reserve" if reserve else "almach_check")
    path.mkdir(exist_ok=True)
    hours = [datetime(2026, 12, d, h, tzinfo=UTC) for d in range(8, 11) for h in range(3, 24, 4)]
    if reserve:
        hours = [
            datetime(2026, 12, d, h, tzinfo=UTC) for d in range(6, 11) for h in (13, 14, 21, 22)
        ]
    catalog(path, hours)
    ids = json.loads((path / "catalog.json").read_text())

    def collect(hour):
        key = hour.strftime("%Y-%m-%dT%H")
        src = root / "almach_extra" / (key + ".parquet")
        file = path / (key + ".parquet")
        if src.exists() and not file.exists():
            file.hardlink_to(src)
        download(path, hour)
        build(file, ids, 100)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(collect, hours))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), "--reserve" in sys.argv)
