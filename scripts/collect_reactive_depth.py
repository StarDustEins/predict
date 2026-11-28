"""Archive delayed public books for every new Reactive tick, including skipped signals."""

import argparse
import json
import logging
import sqlite3
import time
import zlib
from pathlib import Path

import httpx

from scripts.reactive_coverage_entry import STAKE, choose, entry_time, purchase

FILLED = "SELECT 1 FROM eth5_paper WHERE policy=? AND slug=? AND shares IS NOT NULL"
BOOKS = "https://clob.polymarket.com/books"


def collect(source: Path, output: Path, proxy: str | None):
    if source.resolve() == output.resolve():
        raise ValueError("The shadow database must be separate from the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True) as src,
        sqlite3.connect(output) as dst,
        httpx.Client(proxy=proxy, timeout=3.0) as http,
    ):
        dst.execute("PRAGMA journal_mode=WAL")
        dst.execute("""CREATE TABLE IF NOT EXISTS probes (
            tick_id INTEGER PRIMARY KEY, slug TEXT, tick_ts REAL, seen_ts REAL,
            request_ts REAL, received_ts REAL, status TEXT, books BLOB)""")
        dst.execute("CREATE TABLE IF NOT EXISTS inception (id INTEGER PRIMARY KEY, start INTEGER)")
        dst.execute(
            "INSERT OR IGNORE INTO inception VALUES(1,?)", ((int(time.time()) // 300 + 1) * 300,)
        )
        inception = dst.execute("SELECT start FROM inception WHERE id=1").fetchone()[0]
        dst.execute(
            "INSERT OR IGNORE INTO inception VALUES(2,?)", ((int(time.time()) // 300 + 1) * 300,)
        )
        cap_start = dst.execute("SELECT start FROM inception WHERE id=2").fetchone()[0]
        dst.execute("""CREATE TABLE IF NOT EXISTS eth5_paper (
            policy TEXT, tick_id INTEGER, slug TEXT, side TEXT, p REAL, signal_ask REAL,
            decision_ts REAL, fill_ts REAL, shares REAL, model_ev REAL, up_won INTEGER, pnl REAL,
            PRIMARY KEY(policy,tick_id))""")
        dst.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_fill ON eth5_paper(policy,slug)
                       WHERE shares IS NOT NULL""")
        dst.commit()
        src.row_factory = sqlite3.Row
        # 重启后从当下采集。历史信号不能用重启后的盘口补写。
        cursor = src.execute("SELECT coalesce(max(id),0) FROM market_ticks").fetchone()[0]
        while True:
            rows = src.execute(
                """SELECT m.*,w.yes_token_id,w.no_token_id,w.start_epoch,w.end_epoch,
                       w.taker_fee_rate
                FROM market_ticks m JOIN windows w USING(slug) WHERE id>? ORDER BY id""",
                (cursor,),
            ).fetchall()
            if not rows:
                time.sleep(0.2)
                continue
            seen = time.time()
            recent = [r for r in rows if 0 <= seen - r["ts"] <= 5]
            decisions = []
            for r in recent:
                if r["symbol"] != "ETH" or r["horizon_min"] != 5 or r["start_epoch"] < inception:
                    continue
                signal = choose(r, 5, r["taker_fee_rate"])
                for policy, wait in (("first30", False), ("first60", True), ("first60_cap", True)):
                    if (
                        signal
                        and (policy != "first60_cap" or r["start_epoch"] >= cap_start)
                        and entry_time(5, r["end_epoch"] - r["ts"], wait)
                        and not dst.execute(
                            FILLED,
                            (policy, r["slug"]),
                        ).fetchone()
                    ):
                        decisions.append((policy, r, signal))
                        i, ask, p = signal
                        dst.execute(
                            """INSERT INTO eth5_paper
                            (policy,tick_id,slug,side,p,signal_ask,decision_ts)
                            VALUES(?,?,?,?,?,?,?)""",
                            (
                                policy,
                                r["id"],
                                r["slug"],
                                "DOWN" if i else "UP",
                                p,
                                ask,
                                time.time(),
                            ),
                        )
            dst.commit()
            books = {}
            error = ""
            requested = received = None
            if recent:
                time.sleep(1.2)
                requested = time.time()
                ids = dict.fromkeys(r[k] for r in recent for k in ("yes_token_id", "no_token_id"))
                try:
                    response = http.post(BOOKS, json=[{"token_id": token} for token in ids])
                    received = time.time()
                    response.raise_for_status()
                    books = {str(b["asset_id"]): b for b in response.json()}
                except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
                    received = time.time()
                    error = type(exc).__name__
            for r in rows:
                payload = None
                status = "late_signal"
                if r in recent:
                    status = error or "missing_book"
                    if r["yes_token_id"] in books and r["no_token_id"] in books:
                        pair = [books[r["yes_token_id"]], books[r["no_token_id"]]]
                        payload = zlib.compress(json.dumps(pair, separators=(",", ":")).encode())
                        status = "ok"
                dst.execute(
                    "INSERT INTO probes VALUES(?,?,?,?,?,?,?,?)",
                    (r["id"], r["slug"], r["ts"], seen, requested, received, status, payload),
                )
                probe = dict(
                    status=status,
                    seen_ts=seen,
                    request_ts=requested,
                    received_ts=received,
                    books=payload,
                )
                for policy, row, signal in decisions:
                    if row["id"] != r["id"]:
                        continue
                    f = purchase(r, None, probe, True, *signal, r, policy == "first60_cap")
                    if (
                        f
                        and not dst.execute(
                            FILLED,
                            (policy, r["slug"]),
                        ).fetchone()
                    ):
                        dst.execute(
                            """UPDATE eth5_paper SET fill_ts=?,shares=?,model_ev=?
                            WHERE policy=? AND tick_id=?""",
                            (f["fill"], f["shares"], f["model_ev"], policy, r["id"]),
                        )
            for (slug,) in dst.execute("""SELECT DISTINCT slug FROM eth5_paper
                                         WHERE shares IS NOT NULL AND pnl IS NULL""").fetchall():
                (won,) = src.execute("SELECT up_won FROM windows WHERE slug=?", (slug,)).fetchone()
                if won is not None:
                    dst.execute(
                        """UPDATE eth5_paper SET up_won=?,pnl=shares*((side='UP')=?)-?
                                WHERE slug=? AND shares IS NOT NULL AND pnl IS NULL""",
                        (won, won, STAKE, slug),
                    )
            dst.commit()
            cursor = rows[-1][0]
            logging.info("tick=%s rows=%s books=%s error=%s", cursor, len(rows), len(books), error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--proxy")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    collect(args.source, args.output, args.proxy)
