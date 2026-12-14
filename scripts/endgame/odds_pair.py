"""Compare two BTC contracts with distinct strikes and one observed TWAP expiry."""

import json
import subprocess

import numpy as np
import pandas as pd

from .anchors import OUT, ROOT, SOURCE, slug
from .extension import FRESH
from .strategy import cost

DEST = ROOT / "odds_paths"
DATA = ROOT / "intraday"
HOUR = 3600
LOOK = 900
DELAYS = (1, 2, 3, 5, 8)


def listings():
    official = {}
    for folder in OUT, FRESH:
        official.update(json.loads((folder / "anchors.json").read_text()))
    m = pd.read_csv(DATA / "markets.csv")
    rows = []
    for row in m.itertuples():
        a = official[slug(row.iv, row.ws)]
        assert a["source"] == SOURCE and row.cid == a["cid"] and a["strike"] > 0
        rows.append((a["strike"], a["final"], a["rate"]))
    m[["strike", "final", "rate"]] = rows
    m["expiry"] = m.ws + m.iv * 60
    assert not m.duplicated(["iv", "expiry"]).any()
    return m


def read_books(query, **kwargs):
    cmd = ["duckdb", "-batch", "-bail", "-csv", "-c", query]
    with subprocess.Popen(cmd, cwd=DATA, stdout=subprocess.PIPE) as job:
        result = pd.read_csv(job.stdout, **kwargs)
        if job.wait():
            raise RuntimeError("Could not read local archive")
    return result


def paired():
    m = listings()
    both = m[m.iv == 15].merge(m[m.iv == 60], on="expiry", suffixes=("15", "60"))
    both = both.sort_values("expiry").reset_index(drop=True)
    assert (both.ws15 == both.ws60 + 2700).all()
    # Closing metadata is used only as an audit of the label definition.
    audit = both.final15 == both.final60
    assert audit.all() and (both.strike15 != both.strike60).all()
    for iv in (15, 60):
        assert ((both[f"final{iv}"] >= both[f"strike{iv}"]) == both[f"won{iv}"]).all()
    book = read_books("""
      with matched as (select a.ws s, b.ws h from 'markets.csv' a join 'markets.csv' b
        on a.ws=b.ws+2700 where a.iv=15 and b.iv=60)
      select p.iv,p.ws,p.r,age_ms,ub,ua,uq,db,da,dq from 'paths.parquet' p
      join (select 15 iv,s ws from matched union all select 60,h from matched)
      using (iv,ws) where r<=900 order by iv,ws,t""")
    low = (both.strike15 < both.strike60).to_numpy()
    legs = []
    for iv, up in [(15, low), (60, ~low)]:
        sub = book[book.iv == iv]
        assert np.array_equal(sub.ws, np.repeat(both[f"ws{iv}"].values, LOOK))
        assert np.array_equal(sub.r, np.tile(np.arange(LOOK, 0, -1), len(low)))
        b = {c: sub[c].to_numpy().reshape(-1, LOOK) for c in sub}
        chosen = [np.where(up[:, None], b["u" + k], b["d" + k]) for k in "abq"]
        legs.append([*chosen, b["age_ms"]])
    # Array order: contract, expiry, elapsed second of the last quarter-hour.
    quotes = np.stack(legs)
    wins = np.stack((both.won15.to_numpy() == low, both.won60.to_numpy() != low))
    assert wins.any(axis=0).all()
    return both, low, quotes, wins


def total(p):
    return cost(15, p[0]) + cost(60, p[1])


def first(quotes, floor=0, cadence=1, phase=0, age_cap=3000, start=30, confirm=1, min_ask=0):
    ask, bid, qty, age = quotes.transpose(1, 0, 2, 3)
    ok = (qty >= 5) & (ask > 0) & (ask < 1) & (age >= 0) & (age <= age_cap)
    edge = 1 - total(ask)
    valid = (ok & (ask >= min_ask)).all(0) & (edge > 1e-9) & (edge >= floor - 1e-9)
    good = valid.copy()
    for offset in range(1, confirm):
        good[:, :offset] = False
        good[:, offset:] &= valid[:, :-offset]
    t = np.arange(ask.shape[-1])
    good &= (t >= start) & (t <= LOOK - 10) & (t % cadence == phase)
    markets = np.flatnonzero(good.any(1))
    return markets, good[markets].argmax(1), valid


def simulate(quotes, markets, t, wins, delay, mode="partial"):
    ask, _, qty, age = quotes.transpose(1, 0, 2, 3)
    original = ask[:, markets, t]
    px = ask[:, markets, t + delay]
    depth = qty[:, markets, t + delay]
    fresh = age[:, markets, t + delay]
    known = (fresh >= 0) & (fresh <= 3000) & (px > 0) & (px < 1) & (depth >= 0)
    fillable = (px > 0) & (px <= original + 1e-9) & (depth > 0)
    size = np.where(fillable, np.minimum(depth, 5), 0)
    if mode == "full":
        size = np.where(size >= 5, 5, 0)
    elif mode == "fresh":
        size = np.where(known, size, 0)
    paid = np.stack([cost(iv, np.where(size[j] > 0, px[j], 0)) for j, iv in enumerate((15, 60))])
    net = size * (wins[:, markets] - paid)
    common = size.min(0)
    spend = (size * paid).sum(0)
    locked = common * (1 - paid.sum(0))
    bonus = common * (wins[:, markets].sum(0) - 1)
    result = pd.DataFrame(
        dict(
            delay=delay,
            mode=mode,
            ask15=original[0],
            ask60=original[1],
            edge=1 - total(original),
            px15=px[0],
            px60=px[1],
            qty15=size[0],
            qty60=size[1],
            win15=wins[0, markets],
            win60=wins[1, markets],
            net15=net[0],
            net60=net[1],
            uncertain=~known.all(0),
            common=common,
            locked=locked,
            bonus=bonus,
            unmatched=net.sum(0) - locked - bonus,
            worst=common - spend,
            spend=spend,
            pnl=net.sum(0),
        )
    )
    return result


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    both, low, quotes, wins = paired()
    print("pairs, double wins", len(low), wins.all(0).sum())
    both.to_csv(DEST / "expiry.csv", index=False)
    cases = {
        "base": {},
        "dollar": {"min_ask": 0.20},
        "cent": {"floor": 0.01},
        "two": {"floor": 0.02},
        "fresh": {"age_cap": 1000},
        "repeat": {"confirm": 3},
    }
    for phase in range(5):
        cases[f"poll{phase}"] = {"cadence": 5, "phase": phase}
    records = []
    for name, opts in cases.items():
        m, t, valid = first(quotes, **opts)
        if not len(t):
            continue
        for delay in DELAYS:
            for mode in ("partial", "full", "fresh") if name == "base" else ["partial"]:
                a = simulate(quotes, m, t, wins, delay, mode)
                a["rule"] = name
                a["expiry"] = both.expiry.values[m]
                a["r"] = LOOK - t
                a["up15"] = low[m]
                a["still"] = valid[m, t + delay]
                a["split"] = np.where(m < len(both) // 2, "early", "late")
                a["pair_ask_before"] = total(quotes[:, 0, m, t - 30])
                a["pair_ask_after"] = total(quotes[:, 0, m, t + delay])
                records.append(a)
    rolls = pd.concat(records)
    rolls.to_csv(DEST / "pairs.csv", index=False)
    summary = []
    for (rule, delay, mode), g in rolls.groupby(["rule", "delay", "mode"]):
        qty = g.qty15 + g.qty60
        summary.append(
            dict(
                rule=rule,
                delay=delay,
                mode=mode,
                signals=len(g),
                still=g.still.sum(),
                full=(g.common == 5).sum(),
                any_pair=(g.common > 0).sum(),
                naked=((qty > 0) & (g.common == 0)).sum(),
                empty=(qty == 0).sum(),
                unequal=(g.qty15 != g.qty60).sum(),
                uncertain=g.uncertain.sum(),
                locked=g.locked.sum(),
                bonus=g.bonus.sum(),
                unmatched=g.unmatched.sum(),
                worst=g.worst.sum(),
                net=g.pnl.sum(),
                early=g.pnl[g.split == "early"].sum(),
                late=g.pnl[g.split == "late"].sum(),
                spent=g.spend.sum(),
                stress=g.pnl.sum() - 0.01 * qty.sum(),
            )
        )
    s = pd.DataFrame(summary)
    s.to_csv(DEST / "pair_summary.csv", index=False)
    print(
        s[(s.delay == 2) | ((s.rule == "base") & (s["mode"] == "partial"))]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
