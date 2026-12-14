"""Two follow-ups: out-of-band first signals and repricing plus one revalidation."""

import numpy as np
import pandas as pd
from alpha import DELAYS, OUT, load_inputs, settle, summary
from alpha_timing import follow_hour, timing
from frequency import DATA, FEE, SPLIT
from history_reprice import query
from retry import limit


def outside():
    raw = DATA.parent / "horizons_1544/signal.csv"
    root = DATA.parent / "historical_tape_90d"
    s = query(f"""
    with src as (
      select o.ws,o.cid,o.day,b.sec t,b.sigma,b.up=1 rev,b.cap,b.a0,b.fair
      from '{raw}' b join '{DATA}/opportunities_15.csv' o using(ws)
      where b.iv=15 and b.lag=0 and b.age between 0 and 1000 and b.b0<b.a0
      and (b.sigma<6 or b.sigma>10)
    ), tape as (
      select b.condition_id cid,b.t_rel as clock,b.up_ask ua,b.dn_ask da,
        b.up_ask_sz uq,b.dn_ask_sz dq,b.up_bid ub,b.dn_bid db
      from '{root}/tape/dt=*.parquet' b where b.interval_mins=15
    )
    select s.*,k,ua,da,uq,dq,ub,db,
       i.spot_ofi_15m as spot_flow,i.perp_ofi_15m as perp_flow,
       1e4*ln(h1.close/h0.close) as prior
    from src s cross join (values(0),(1),(2),(5)) d(k)
    left join tape b on b.cid=s.cid and b.clock=s.t+k
    left join '{root}/intel.parquet' i on i.symbol='BTC' and
       i.ts_ms=((s.ws+s.t-1)//60)*60000
    left join '{root}/spot_1m.parquet' h1 on h1.symbol='BTC' and h1.close_ms=s.ws*1000
    left join '{root}/spot_1m.parquet' h0 on h0.symbol='BTC' and h0.close_ms=(s.ws-900)*1000
    """)
    assert not s.duplicated(["cid", "k"]).any()
    return s


def add_orders(s, rev, delay):
    def at(k):
        return s[s.k == k].set_index("cid").sort_index()

    o = at(0).copy()
    arrival = at(delay)
    assert np.allclose(o.ua.where(o.rev, o.da), o.a0)
    o["up"] = o.rev if rev else ~o.rev
    o["ask"] = o.ua.where(o.up, o.da)
    bid = o.ub.where(o.up, o.db)
    depth = o.uq.where(o.up, o.dq)
    o["cap"] = limit(o, True) if rev else (o.ask + 0.02).clip(upper=0.94)
    min_ask, max_ask = (0.18, 0.45) if rev else (0.55, 0.94)
    valid = (
        o.ask.between(min_ask, max_ask)
        & bid.gt(0)
        & (o.ask - bid).between(0.00001, 0.040001)
        & (o.ua + o.da).between(0.999999, 1.040001)
        & depth.ge(5)
        & o.cap.ge(0.20)
    )
    sign = np.where(o.up, 1, -1)
    o["confirmation"] = (sign * o.spot_flow > 0) & (sign * o.perp_flow > 0) & (sign * o.prior > 0)
    a = arrival.ua.where(o.up, arrival.da)
    q = arrival.uq.where(o.up, arrival.dq)
    ok = a.gt(0) & a.le(o.cap + 1e-8) & q.gt(0)
    o["px"] = a.where(ok)
    o["qty"] = q.clip(upper=5).where(ok)
    o["cost"] = o.px * o.qty * (1 + FEE[15] * (1 - o.px))
    return o[valid].reset_index()


def candidates(s):
    for rev in [False, True]:
        orders = {d: add_orders(s, rev, d) for d in DELAYS}
        for band in ["low", "high"]:
            for confirm in [False, True]:

                def select(v, band=band, confirm=confirm):
                    part = v[v.sigma < 6] if band == "low" else v[v.sigma > 10]
                    return part[part.confirmation] if confirm else part

                name = f"{band}_{'reversal' if rev else 'leader'}_{'confirm' if confirm else 'all'}"
                yield name, {d: select(v) for d, v in orders.items()}


def select_extra(s, w):
    assert max(s.day.max(), w.day.max()) < SPLIT
    grid = []
    for name, orders in candidates(s):
        stats = dict(option=name)
        for d, o in orders.items():
            r = settle(w, o)
            stats[f"pnl{d}"] = r.pnl.sum()
            if d == 2:
                stats.update(
                    n=r.pnl.count(),
                    first=r.pnl[r.day < 30].sum(),
                    second=r.pnl[r.day >= 30].sum(),
                    win=r.win.mean(),
                    stress=r.pnl.sum() - 0.01 * r.qty.sum(),
                )
        grid.append(stats)
    z = pd.DataFrame(grid)
    z["floor"] = z[["pnl1", "pnl2", "pnl5", "stress"]].min(axis=1)
    z["passes"] = (z.floor > 0) & (z["first"] > 0) & (z.second > 0) & (z.n >= 30)
    return z.sort_values(["passes", "floor"], ascending=False)


def recover15():
    s = outside()
    ref = pd.read_csv(DATA / "opportunities_15.csv")
    assert ref.loc[ref.cid.isin(s.cid), "t"].isna().all()
    w = ref[["cid", "ws", "day", "won", "twap", "iv"]]
    z = select_extra(s[s.day < SPLIT], w[w.day < SPLIT])
    z.to_csv(OUT / "bands_train.csv", index=False)
    print(z.round(3).to_string(index=False))
    if not z.passes.any():
        return []
    key = z.option.iloc[0]
    choice = dict(candidates(s))[key]
    rows = []
    for d, o in choice.items():
        test = settle(w[w.day >= SPLIT], o[o.day >= SPLIT])
        blank = test.assign(pnl=0)
        rows.append(summary(test, blank, 15, key, "test", d))
        if d == 2:
            base = ref[ref.day >= SPLIT].reset_index(drop=True)
            combined = base.copy()
            for c in ("pnl", "win", "qty", "px", "cost", "t", "ask", "cap", "up"):
                combined[c] = base[c].where(base.t.notna(), test[c])
            combined.to_csv(OUT / "15_augmented.csv", index=False)
            rows.append(summary(combined, base, 15, "augmented", "test", d))
    return rows


def recover60():
    h = pd.read_csv(DATA / "history/prices_60.csv")
    s, _ = load_inputs()
    o = s[(s.iv == 60) & ~s.late].merge(
        h[["ws", "t", "repriced"]], on=["ws", "t"], validate="one_to_one"
    )
    assert o.repriced.between(o.ask, o.orig_cap).all()
    orig = o.assign(cap=o.orig_cap)
    o["cap"] = o.repriced
    tape = query(f"select * from '{OUT}/timing.parquet'")
    w = pd.read_csv(DATA / "opportunities_60.csv")[["cid", "day", "ws", "twap", "won", "iv"]]
    no = o.t < 0
    nxt = follow_hour(o)
    rows = []
    for d in DELAYS:
        a = settle(w, timing(orig, tape, d, no, 0))
        b = settle(w, timing(o, tape, d, no, 0))
        c = settle(w, timing(o, tape, d, no, 10, nxt))
        for policy, v in [("reprice", b), ("both", c)]:
            if d == 2:
                v.to_csv(OUT / f"60_{policy}.csv", index=False)
            for name, mask in [("train", a.day < SPLIT), ("current", (a.day >= SPLIT) & a.twap)]:
                rows.append(summary(v[mask], a[mask], 60, policy, name, d))
    return rows


if __name__ == "__main__":
    out = pd.DataFrame(recover15() + recover60())
    out.to_csv(OUT / "recovery.csv", index=False)
    print(out.round(3).to_string(index=False))
