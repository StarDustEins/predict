"""BTC historical analogues. Compare the same offer/clock with and without path information.

The quote study uses only earlier TWAP listings. The stress study uses earlier spot trajectories
at exactly the same elapsed second, even before TWAP listings existed. No exchange calls.
"""

import numpy as np
import pandas as pd
from alpha import OUT as ALPHA
from frequency import DATA, DAY, START
from history_reprice import query

ROOT = DATA.parent / "historical_tape_90d"
OUT = DATA / "analog"
MIN_DAYS = 8
K = {"quote": 32, "spot": 64}
LIMIT = {"quote": 4, "spot": 5}
CUT = {15: 0.05, 60: 0.02}


def panel(iv):
    """Prior listings sampled at 10s spacing. No settlement labels in the panel."""
    lo, hi = (0.14, 0.49) if iv == 15 else (0.66, 0.98)
    t0, t1 = (135, 765) if iv == 15 else (1205, 3505)
    code = "<" if iv == 15 else ">"
    return query(f"""
    with book as (
      select w.ws-{START} as start_sec,t_rel::int as t,
         if(up_ask {code} dn_ask,1,-1) as side,up_ask ua,dn_ask da,up_bid ub,dn_bid db,
         up_ask_sz uq,dn_ask_sz dq
      from '{ROOT}/tape/dt=*.parquet' b join '{DATA}/windows.csv' w
        on b.condition_id=w.cid
      where w.iv={iv} and w.twap and t_rel between {t0} and {t1}
        and t_rel::int%10=5 and b.ts_ms-b.last_book_change_ms between 0 and 5000
        and up_ask+dn_ask between 0.999999 and 1.040001
    ), offers as (
      select start_sec,t,side,if(side=1,ua,da) as ask,if(side=1,ub,db) bid,
         if(side=1,uq,dq) as depth
      from book
    )
    select start_sec,t,side,ask from offers where ask between {lo} and {hi}
      and bid>0 and ask-bid between .00001 and .040001 and depth>=5 and start_sec>={5 * 60 * iv}
    order by start_sec,t""")


class Archive:
    def __init__(self):
        check = query(f"""select min(ts_ms) lo, max(ts_ms) hi, count(distinct ts_ms) n,
            count(*) as total, countif(ts_ms%1000<>999 or btc_mid is null or btc_mid<=0) bad
            from '{ROOT}/spot_1s.parquet'""").iloc[0]
        assert check.lo == START * 1000 + 999 and check.bad == 0
        assert check.n == check.total == 90 * DAY and check.hi == (START + 90 * DAY) * 1000 - 1
        # Array index j is the close available at start+j seconds, observed just before j.
        raw = query(f"select btc_mid from '{ROOT}/spot_1s.parquet' order by ts_ms")
        self.p = np.r_[np.nan, raw.btc_mid.to_numpy()]
        self.pre = np.r_[np.nan, self.p[1:].reshape(-1, 60).mean(axis=1)]
        self.m = query(f"""
            with b as (
              select close_ms, sum(volume) over short / 5 as v5,
                     sum(volume) over longwin / 60 as v60
              from '{ROOT}/spot_1m.parquet' where symbol='BTC'
              window short as (order by close_ms rows between 4 preceding and current row),
                longwin as (order by close_ms rows between 59 preceding and current row)
            )
            select ts_ms,spot_rv_60m_bps rv,dvol_1m_bps dv,spot_ofi_5m sf,perp_ofi_5m pf,
                v5/greatest(v60,.001) as activity
            from '{ROOT}/intel.parquet' i join b on i.ts_ms=b.close_ms
            where symbol='BTC' order by ts_ms""")
        np.testing.assert_array_equal(
            self.m.ts_ms.to_numpy(), (START + np.arange(90 * 1440) * 60) * 1000
        )
        self.vol = np.maximum(2.0, 0.75 * self.m.rv.to_numpy() + 0.25 * self.m.dv.to_numpy())

    def features(self, iv, start, t, side):
        """Use t-1 or older. Positive moves favor the proposed side."""
        w = iv * 60
        j = start + t - 1
        assert np.all(start > 4 * w) and np.all(t > 120) and np.all(t < w)
        k = j // 60
        sig = self.vol[k]

        def r(a, b, secs):
            return side * 1e4 * np.log(self.p[a] / self.p[b]) / (sig * np.sqrt(secs / 60))

        z = (
            side
            * 1e4
            * np.log(self.p[j] / self.pre[start // 60])
            / (sig * np.sqrt((w - t + 1) / 60))
        )
        shape = np.column_stack(
            [
                r(j, j - 10, 10),
                r(j - 10, j - 30, 20),
                r(j - 30, j - 120, 90),
                r(start, start - w, w),
                r(start - w, start - 4 * w, 3 * w),
                np.log(sig / 6) * 1.5,
                np.log(self.m.activity.to_numpy()[k].clip(0.05, 20)),
                side * self.m.sf.to_numpy()[k] * 4,
                side * self.m.pf.to_numpy()[k] * 4,
            ]
        ).clip(-3, 3)
        return shape, z, sig

    def spot_pool(self, iv, start, t, side):
        # Complete UTC days only; the immediately preceding day is embargoed.
        w = iv * 60
        prior = np.arange(5 * w, embargo(start), w)
        shape, z, sig = self.features(iv, prior, t, side)
        valid = np.isfinite(shape).all(axis=1) & np.isfinite(z)
        return prior[valid], shape[valid], z[valid], sig[valid]


def embargo(start):
    return (start // DAY - 1) * DAY


def match_pool(q, iv, start, t, ask):
    """Choose one observation per prior window using the quote and clock only."""
    band = iv * 4
    dt = np.abs(q["t"] - t)
    da = np.abs(q["ask"] - ask)
    ids = np.flatnonzero((q["start_sec"] < embargo(start)) & (dt <= band) & (da <= 0.040001))
    cost = (dt[ids] / band) ** 2 + (da[ids] / 0.04) ** 2
    by_window = np.lexsort((ids, cost, q["start_sec"][ids]))
    ids = ids[by_window]
    return ids[np.r_[True, np.diff(q["start_sec"][ids]) != 0]] if len(ids) else ids


def nearest(dist, starts, k, per_day):
    """Limit calendar clustering; leave an unscored decision if overlap is inadequate."""
    if len(starts) < 2 * k or len(np.unique(starts // DAY)) < MIN_DAYS:
        return None
    counts = {}
    take = []
    for i in np.argsort(dist, kind="stable"):
        day = int(starts[i] // DAY)
        if counts.get(day, 0) >= per_day:
            continue
        counts[day] = counts.get(day, 0) + 1
        take.append(i)
        if len(take) == k:
            return np.array(take)
    return None


def analogues(archive, iv):
    w = iv * 60
    data = query(f"""select ws,cid,day,t,side,ask,orig_cap as cap
        from '{ALPHA}/signals.parquet' where iv={iv} and twap and orig is not null
        and day>=30 order by ws""")
    quotes = panel(iv)
    q = {key: v.to_numpy() for key, v in quotes.items()}
    shape, z, _ = archive.features(iv, q["start_sec"], q["t"], q["side"])
    valid = np.isfinite(shape).all(axis=1) & np.isfinite(z)
    shape, z = shape[valid], z[valid]
    q = {k: v[valid] for k, v in q.items()}
    labels = pd.read_csv(DATA / "windows.csv")
    labels = labels[(labels.iv == iv) & labels.twap].set_index("ws").won
    decisions = []
    audit = []
    for row in data.itertuples():
        start, t, side = row.ws - START, row.t, row.side
        now, z0, vol = archive.features(iv, np.array([start]), t, side)
        stats = dict(
            ws=row.ws,
            cid=row.cid,
            day=row.day,
            t=t,
            ask=row.ask,
            cap=row.cap,
            side=side,
            z=z0[0],
            vol=vol[0],
        )
        if not np.isfinite(now).all() or not np.isfinite(z0).all():
            decisions.append(stats)
            continue
        for key in ("quote", "spot"):
            if key == "quote":
                idx = match_pool(q, iv, start, t, row.ask)
                starts = q["start_sec"][idx]
                path = shape[idx]
                lead = z[idx]
                context = ((q["ask"][idx] - row.ask) / 0.04) ** 2 + (
                    (q["t"][idx] - t) / (iv * 4)
                ) ** 2
            else:
                starts, path, lead, sig = archive.spot_pool(iv, start, t, side)
                context = 0
            assert np.all(starts + w <= embargo(start))
            dist = (
                np.mean((path - now) ** 2, axis=1)
                + 0.5 * np.minimum(abs(lead - z0[0]), 3) ** 2
                + context
            )
            chosen = nearest(dist, starts, K[key], LIMIT[key])
            stats[f"{key}_pool"] = len(starts)
            if chosen is None:
                continue
            if key == "quote":
                # Historical edge relative to each own ask; shift to today's offer.
                won = labels.loc[starts + START].to_numpy() == (q["side"][idx] > 0)
                values = won.astype(float) - q["ask"][idx] + row.ask
                # Ablations use precisely the same candidate universe and weights as full matching.
                pieces = (path - now) ** 2 / path.shape[1]
                tape = context + 0.5 * np.minimum(abs(lead - z0[0]), 3) ** 2
                for name, ablated in {
                    "offer_time": context,
                    "current": tape + pieces[:, :3].sum(axis=1),
                    "preopen": tape + pieces[:, :5].sum(axis=1),
                    "without_pre": tape + pieces[:, :3].sum(axis=1) + pieces[:, 5:].sum(axis=1),
                }.items():
                    sub = nearest(ablated, starts, K[key], LIMIT[key])
                    assert sub is not None
                    stats[name] = np.clip(values[sub].mean(), 0, 1)
            else:
                # Apply normalized subsequent spot moves to the current signed lead.
                finish = archive.pre[(starts + w) // 60]
                move = (
                    side
                    * 1e4
                    * np.log(finish / archive.p[starts + t - 1])
                    / (sig * np.sqrt((w - t + 1) / 60))
                )
                values = (z0[0] + move >= 0 if side == 1 else z0[0] + move > 0).astype(float)
            stats[f"{key}_control"] = np.clip(values.mean(), 0, 1)
            stats[f"{key}_match"] = np.clip(values[chosen].mean(), 0, 1)
            stats[f"{key}_days"] = len(np.unique(starts[chosen] // DAY))
            for i in chosen:
                audit.append(
                    (
                        row.ws,
                        key,
                        starts[i] + START,
                        dist[i],
                        q["t"][idx[i]] if key == "quote" else t,
                        q["ask"][idx[i]] if key == "quote" else np.nan,
                    )
                )
        decisions.append(stats)
    pd.DataFrame(audit, columns=["ws", "method", "history_ws", "distance", "clock", "ask"]).to_csv(
        OUT / f"neighbors_{iv}.csv", index=False
    )
    df = pd.DataFrame(decisions)
    for key in K:
        for name in ("control", "match"):
            col = f"{key}_{name}"
            if col not in df:
                df[col] = np.nan
        df[f"{key}_shift"] = df[f"{key}_match"] - df[f"{key}_control"]
    df.to_csv(OUT / f"scores_{iv}.csv", index=False)
    print(
        iv,
        df.groupby(df.day >= 60)[["quote_pool", "spot_pool", "quote_shift", "spot_shift"]]
        .agg(["size", "count", "median"])
        .round(4)
        .to_string(),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    archive = Archive()
    for iv in (15, 60):
        analogues(archive, iv)
