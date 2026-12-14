"""Build a separate verification sample after the frozen 90-day archive."""

import subprocess
from pathlib import Path

from . import anchors

NEW = anchors.ROOT / "endgame_new"
FRESH = NEW / "verification"
CUTOFF = 1796994000  # first market opening after 2026-12-11 12:45 UTC


def prepare():
    FRESH.mkdir(exist_ok=True, parents=True)
    sql = Path(__file__).with_name("tape.sql").read_text()
    sql = sql.replace("../historical_tape_90d/", "../").replace(
        "where symbol='BTC' and interval_mins",
        f"where window_start_sec>={CUTOFF} and symbol='BTC' and interval_mins",
    )
    subprocess.run(["duckdb", "-bail"], cwd=FRESH, input=sql, text=True, check=True)
    anchors.main(FRESH)


if __name__ == "__main__":
    prepare()
