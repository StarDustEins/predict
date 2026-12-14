"""Map printed taker direction to its complementary passive exposure, in venue time."""

import csv
import gzip
import json
import re
import sys
from pathlib import Path

from history_books import sql_csv


def extract(path):
    catalog = json.loads((path / "catalog.json").read_text())
    keys = []
    for s, (cid, _, up, dn) in catalog.items():
        if not all(re.fullmatch("[a-fA-F0-9]{64}", v) for v in (cid[2:], up, dn)):
            raise ValueError("Unexpected id")
        keys.append(f"({int(s)},from_hex('{cid[2:]}'),from_hex('{up}'),from_hex('{dn}'))")
    source = str(path.resolve()).replace("'", "''")
    hours = {f.stem for f in path.glob("2026-*.parquet")}
    if 12 * len(hours) != len(keys):
        raise ValueError("Missing print archive")
    prints = sql_csv(f"""
        WITH markets AS (FROM (VALUES {",".join(keys)}) AS t(s,cid,u,d))
        SELECT s, epoch_ms(timestamp)-1000*s::BIGINT as ms, recv_lag_ms, row_ordinal,
               lower(hex(transaction_hash)), (asset_id=u)::INT, side, price, size
        FROM '{source}/2026-*.parquet' JOIN markets ON market=cid
        WHERE event_type='last_trade_price' AND asset_id IN (u,d)
        ORDER BY s,ms,row_ordinal
    """)
    with gzip.open(path / "prints.csv.gz", "wt") as f:
        csv.writer(f).writerows(prints)


def read(path):
    with gzip.open(path / "prints.csv.gz", "rt") as f:
        for s, ms, lag, _seq, tx, is_up, side, p, q in csv.reader(f):
            if side not in ("BUY", "SELL"):
                raise ValueError("Missing side")
            buy = side == "BUY"
            yield (
                int(s),
                int(ms),
                int(lag),
                tx,
                int(bool(int(is_up)) != buy),
                round(1 - float(p) if buy else float(p), 4),
                float(q),
            )


if __name__ == "__main__":
    for dataset in sys.argv[2:]:
        extract(Path(sys.argv[1]) / dataset)
