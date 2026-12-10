"""Read-only summary of held-out Convex 15m remote snapshot."""

import csv
import os
from datetime import datetime

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

DB_DSN = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)
con = pg_connect(DB_DSN)
q = lambda s: con.execute(s).fetchall()
print("official labels")
for row in q(
    """select winner,resolution_source,count(*) from window_results where strategy_id='POLY-LIVE-CREV15M' and settled_at_utc>='2026-12-09T02:45:00' group by winner,resolution_source order by winner,resolution_source"""
):
    print(row)
print("convex trades")
for row in q(
    """select count(*),sum(case when w.net_pnl>0 then 1 else 0 end),sum(w.net_pnl),sum(w.total_cost),sum(w.total_fees),min(f.ts_utc),max(f.ts_utc) from window_results w join fills f on f.condition_id=w.condition_id and f.strategy_id=w.strategy_id where w.strategy_id='POLY-LIVE-CREV15M' and w.settled_at_utc>='2026-12-09T02:45:00'"""
):
    print(row)
print("entry rows")
for row in q(
    """select f.ts_utc,f.condition_id,f.outcome,f.price,f.qty,f.notional,f.fee,w.winner,w.net_pnl from fills f join window_results w on w.condition_id=f.condition_id and w.strategy_id=f.strategy_id where f.strategy_id='POLY-LIVE-CREV15M' and f.ts_utc>='2026-12-09T02:45:00' order by f.ts_utc"""
):
    print(row)
with open("/tmp/predict-horizon-dec09-official.csv") as source:
    labels = list(csv.DictReader(source))
official = {r["condition_id"]: r["winner"] for r in labels}
windows = q(
    "select condition_id,winner,payout,total_cost,net_pnl from window_results where strategy_id='POLY-LIVE-CREV15M'"
)
assert len({r[0] for r in windows}) == len(windows)
assert all(official[r[0]] == r[1] for r in windows)
assert all(abs(r[2] - r[3] - r[4]) < 1e-5 for r in windows)
print("Official agreement", len(windows), "/", len(windows))
print("Execution funnel: event, attempts, unique windows, latency min/mean/max ms")
for row in q(
    "select event_type,count(*),count(distinct condition_id),min(latency_ms),avg(latency_ms),max(latency_ms) from order_events where strategy_id='POLY-LIVE-CREV15M' group by event_type"
):
    print(row)
print("Fingerprint, windows, traded, pnl, cost, fees")
for row in q(
    "select config_fingerprint,count(*),sum((total_cost>0)::int),sum(net_pnl),sum(total_cost),sum(total_fees) from window_results where strategy_id='POLY-LIVE-CREV15M' group by config_fingerprint"
):
    print(row)
print("Fingerprint, UTC entry, price, seconds after opening")
for fingerprint, ts, price, opening in q(
    "select f.config_fingerprint,f.ts_utc,f.price,t.opening from fills f join (select condition_id,min(window_start_sec) opening from market_tape where strategy_id='POLY-LIVE-CREV15M' group by condition_id)t using(condition_id) where f.strategy_id='POLY-LIVE-CREV15M' order by f.ts_utc"
):
    print(fingerprint, ts, price, round(datetime.fromisoformat(ts).timestamp() - opening, 3))
print("Rejection evidence")
for row in q(
    "select reason,count(*),count(distinct condition_id) from order_events where strategy_id='POLY-LIVE-CREV15M' and event_type='REJECTED' group by reason"
):
    print(row)
