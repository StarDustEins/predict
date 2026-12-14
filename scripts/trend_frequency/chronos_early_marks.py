"""Ex post quotes for the originally bought token. No future quote is used to enter."""

import numpy as np
import pandas as pd
from chronos_calibration import OUT
from frequency import DATA, FEE
from history_reprice import query


def marks(iv):
    path = OUT / f"early_fills{iv}.csv"
    g = pd.read_csv(path)
    ticks = query(f"""with x as (
        select a.ws, w.cid, a.up, a.t+2+seconds as mark_t, seconds
        from '{path}' a join '{DATA}/windows.csv' w on a.ws=w.ws and w.iv={iv}
        cross join (values (0),(30),(60),(120)) h(seconds))
        select x.ws,seconds,if(x.up,b.up_ask,b.dn_ask) offer,
        if(x.up,b.up_bid,b.dn_bid) bid,if(x.up,b.up_bid_sz,b.dn_bid_sz) depth,
        b.ts_ms-b.last_book_change_ms age from x
        left join '{DATA.parent}/historical_tape_90d/tape/dt=*.parquet' b
        on b.condition_id=x.cid and b.t_rel::int=x.mark_t and b.interval_mins={iv}""")
    x = ticks.merge(g, on="ws", validate="many_to_one")
    assert len(x) == 4 * len(g) and not x.duplicated(["ws", "seconds"]).any()
    check = x[x.seconds.eq(0)]
    np.testing.assert_allclose(check.px, check.offer)
    x["edge"] = x.v1_prob - x.cap - FEE[iv] * x.cap * (1 - x.cap)
    x["paid"] = x.cost / x.qty
    x["sell_net"] = x.bid * (1 - FEE[iv] * (1 - x.bid))
    x.to_csv(OUT / f"early_marks{iv}.csv", index=False)
    rows = []
    for name, group in [
        ("all", x),
        ("2.5_to_5c", x[x.edge < 0.05]),
        ("5c_plus", x[x.edge >= 0.05]),
    ]:
        for seconds, a in group.groupby("seconds"):
            valid = a.age.between(0, 5000)
            b = a[valid & a.depth.ge(a.qty) & a.bid.gt(0)]
            q = a[valid & a.offer.gt(0)]
            rows.append(
                dict(
                    iv=iv,
                    band=name,
                    seconds=seconds,
                    n=len(a),
                    pred=100 * a.v1_prob.mean(),
                    wr=100 * a.win.mean(),
                    paid=100 * a.paid.mean(),
                    pnl=a.pnl.sum(),
                    roi=100 * a.pnl.sum() / a.cost.sum(),
                    asks=len(q),
                    ask_change_cents=100 * (q.offer - q.px).mean(),
                    bids=len(b),
                    bid_net_cents=100 * (b.sell_net - b.paid).mean(),
                )
            )
    return rows


if __name__ == "__main__":
    r = pd.DataFrame(marks(15) + marks(60))
    r.to_csv(OUT / "early_mark_summary.csv", index=False)
    print(r[r.seconds.eq(60)].round(3).to_string(index=False))
