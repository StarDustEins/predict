#!/usr/bin/env bash
# Compare Control (dec6am_v42) vs Treatment (dec6am_v42_clean_ab) on gcp-eu6
# over their exact overlapping time window.
set -euo pipefail

HOST="${1:-gcp-eu6}"
ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" "sudo -u polymm python3 -" <<'PY'
import sqlite3, collections, os

DBS = [
    ("CONTROL   (dec6am_v42)",   "/var/lib/btc5m-buyonly/trades.db"),
    ("OPTIMIZED (v42_clean_ab)", "/var/lib/btc5m-buyonly-opt/trades.db"),
]

starts = []
for name, path in DBS:
    if not os.path.exists(path):
        continue
    c = sqlite3.connect(path)
    r = c.execute("SELECT MIN(settled_at_utc) FROM window_results").fetchone()
    if r and r[0]:
        starts.append(r[0])
    c.close()

since_utc = max(starts) if len(starts) == 2 else ""
print(f"=== BTC 5m A/B Parallel Report (aligned since UTC: {since_utc or 'ALL'}) ===")

for name, path in DBS:
    print()
    print(f"--- {name} ---")
    if not os.path.exists(path):
        print(f"  (no database yet: {path})")
        continue
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    where_w = "WHERE settled_at_utc >= ?" if since_utc else ""
    args_w = (since_utc,) if since_utc else ()
    w = conn.execute(
        f"""
        SELECT COUNT(*) n,
               SUM(CASE WHEN total_cost>0 THEN 1 ELSE 0 END) trd,
               SUM(CASE WHEN net_pnl>1e-6 THEN 1 ELSE 0 END) wins,
               SUM(CASE WHEN net_pnl<-1e-6 THEN 1 ELSE 0 END) losses,
               COALESCE(SUM(total_cost),0) cost,
               COALESCE(SUM(net_pnl),0) pnl,
               COALESCE(SUM(merged_shares),0) merged
        FROM window_results {where_w}
        """,
        args_w,
    ).fetchone()
    trd = w["trd"] or 0
    wins = w["wins"] or 0
    losses = w["losses"] or 0
    dec = wins + losses
    wr = (wins / dec * 100.0) if dec else 0.0
    cost_tot = float(w["cost"])
    pnl_tot = float(w["pnl"])
    roi = (pnl_tot / cost_tot * 100.0) if cost_tot > 0 else 0.0

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in conn.execute(
        f"SELECT net_pnl FROM window_results {where_w} ORDER BY settled_at_utc ASC",
        args_w,
    ):
        cum += float(r["net_pnl"])
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    print(
        f"  Windows: {w['n']} settled, {trd} traded | {wins}W/{losses}L ({wr:.1f}%) | "
        f"Cost=${cost_tot:.2f} | PnL={pnl_tot:+.2f} ({roi:+.1f}% ROI) | "
        f"MaxDD=${max_dd:.2f} | Merged={float(w['merged']):.1f}sh"
    )

    where_j = where_w.replace("settled_at_utc", "w.settled_at_utc")
    rows = conn.execute(
        f"""
        SELECT f.intent, f.outcome, f.qty, f.price, f.notional, f.adverse_inflight, w.winner
        FROM fills f
        JOIN window_results w ON w.condition_id = f.condition_id
        {where_j}
        """,
        args_w,
    ).fetchall()
    by_i = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0, 0.0])
    by_b = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])
    for r in rows:
        payout = float(r["qty"]) if r["outcome"] == r["winner"] else 0.0
        contrib = payout - float(r["notional"])
        ok = 1 if r["outcome"] == r["winner"] else 0
        st = by_i[r["intent"]]
        st[0] += 1
        st[1] += ok
        st[2] += int(r["adverse_inflight"] or 0)
        st[3] += float(r["notional"])
        st[4] += contrib
        st[5] += float(r["price"])
        if r["intent"] == "BUILD":
            p = float(r["price"])
            b = "0.53-0.65" if p < 0.65 else ("0.65-0.80" if p < 0.80 else "0.80-0.92")
            bk = by_b[b]
            bk[0] += 1
            bk[1] += ok
            bk[2] += float(r["notional"])
            bk[3] += contrib
            bk[4] += p
    for k in ("BUILD", "SOFT_SL", "HARD_SL", "TP_LOCK"):
        if k not in by_i:
            continue
        n, win, adv, cost, contrib, px_s = by_i[k]
        print(
            f"  {k:8s}: n={n:3d} ok={win:2d}/{n:<2d} ({win/n*100:5.1f}%) "
            f"avg_px={px_s/n:.3f} adv={adv:2d}/{n:<2d} ({adv/n*100:4.1f}%) contrib={contrib:+7.2f}"
        )
    for b in ("0.53-0.65", "0.65-0.80", "0.80-0.92"):
        if b not in by_b:
            continue
        n, win, cost, contrib, px_s = by_b[b]
        avg_p = px_s / n
        edge = (win / n - avg_p) * 100.0
        print(
            f"    BUILD [{b}]: n={n:2d} DirWR={win/n*100:5.1f}% vs px={avg_p*100:4.1f}% "
            f"(edge {edge:+5.1f}pp) contrib={contrib:+6.2f}"
        )
    conn.close()
PY
