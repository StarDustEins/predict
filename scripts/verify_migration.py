"""Post-migration data correctness verification: SQLite backup vs PostgreSQL.

Compares row counts, aggregate checksums, and field-level samples between the
pre-migration SQLite backup and the migrated PostgreSQL database. Exits 0 when
all checks pass. Run on the host that can read both (gcp-eu6) as polymm.
"""

import sqlite3
import sys

import psycopg

SQLITE_PATH = sys.argv[1] if len(sys.argv) > 1 else "/var/lib/poly-mm/backups/trades.db.pre-pg-latest"
PG_DSN = sys.argv[2]

failures: list[str] = []


def _close(a, b) -> bool:
    import math
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-6)
    return a == b


def check(name: str, sqlite_val, pg_val) -> None:
    if isinstance(sqlite_val, (tuple, list)) and isinstance(pg_val, (tuple, list)):
        ok = len(sqlite_val) == len(pg_val) and all(_close(a, b) for a, b in zip(sqlite_val, pg_val))
    else:
        ok = _close(sqlite_val, pg_val)
    print(f"  {'OK ' if ok else 'FAIL'} {name}: sqlite={sqlite_val!r} pg={pg_val!r}")
    if not ok:
        failures.append(name)


lite = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)
pg = psycopg.connect(PG_DSN, connect_timeout=10)

print("== 1. row counts ==")
TABLES = [
    "fills", "window_results", "capital_events", "market_tape", "order_events",
    "strategy_risk_state", "risk_tier_events", "open_positions_checkpoint",
    "maintenance_runs", "intel_snapshots", "strategy_config_deployments",
]
for t in TABLES:
    s = lite.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    p = pg.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    check(f"count {t}", s, p)

print("== 2. aggregate checksums ==")
AGG = {
    "fills": """
        SELECT COUNT(*), SUM(notional), SUM(fee),
               COUNT(DISTINCT order_id), MIN(id), MAX(id)
        FROM fills""",
    "window_results": """
        SELECT COUNT(*), SUM(net_pnl), SUM(payout),
               COUNT(DISTINCT condition_id), SUM(CASE WHEN winner='UP' THEN 1 ELSE 0 END)
        FROM window_results""",
    "market_tape": """
        SELECT COUNT(*), MIN(ts_ms), MAX(ts_ms),
               SUM(up_shares), SUM(dn_shares),
               COUNT(DISTINCT condition_id), SUM(eth_ready)
        FROM market_tape""",
    "order_events": """
        SELECT COUNT(*), SUM(CASE WHEN event_type='FILL' THEN 1 ELSE 0 END),
               SUM(CASE WHEN event_type='PLACE' THEN 1 ELSE 0 END),
               SUM(CASE WHEN event_type='CANCEL' THEN 1 ELSE 0 END),
               SUM(qty)
        FROM order_events""",
    "intel_snapshots": "SELECT COUNT(*), MIN(ts_ms), MAX(ts_ms) FROM intel_snapshots",
    "capital_events": """
        SELECT COUNT(*), SUM(amount_usdc),
               SUM(CASE WHEN event_type='RECYCLE' THEN 1 ELSE 0 END)
        FROM capital_events""",
    "risk_tier_events": "SELECT COUNT(*), COUNT(DISTINCT strategy_id) FROM risk_tier_events",
}
for t, sql in AGG.items():
    s = lite.execute(sql).fetchone()
    p = pg.execute(sql.replace("?", "%s")).fetchone()
    check(f"agg {t}", tuple(s), tuple(p))

print("== 3. small-table full dumps ==")
for t in ["strategy_risk_state", "maintenance_runs", "strategy_config_deployments"]:
    s = lite.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
    p = pg.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
    check(f"dump {t} ({len(s)} rows)", s, p)

print("== 4. field-level samples ==")
SAMPLES = {
    "fills": """
        SELECT order_id, strategy_id, outcome, side, qty, price, notional, fee, ts_utc
        FROM fills ORDER BY id DESC LIMIT 5""",
    "window_results": """
        SELECT condition_id, strategy_id, winner, net_pnl, payout, settled_at_utc
        FROM window_results ORDER BY id DESC LIMIT 5""",
    "market_tape": """
        SELECT ts_ms, strategy_id, symbol, condition_id, t_rel, up_bid, up_ask,
               p_fair_up, sigma_1m_bps, phase
        FROM market_tape ORDER BY ts_ms DESC LIMIT 5""",
    "order_events": """
        SELECT order_id, event_type, outcome, price, qty, ts_ms
        FROM order_events ORDER BY ts_ms DESC LIMIT 5""",
}
for t, sql in SAMPLES.items():
    s = lite.execute(sql).fetchall()
    p = pg.execute(sql.replace("?", "%s")).fetchall()
    check(f"sample {t}", s, p)

print("== 5. hypertable confirmation ==")
hypertables = pg.execute(
    "SELECT hypertable_name FROM timescaledb_information.hypertables"
).fetchall()
print(f"  hypertables: {hypertables}")
if ("market_tape",) not in hypertables:
    failures.append("market_tape hypertable")

pg.close()
lite.close()

if failures:
    print(f"\nRESULT: FAIL ({len(failures)} checks): {failures}")
    sys.exit(1)
print("\nRESULT: ALL CHECKS PASSED")
