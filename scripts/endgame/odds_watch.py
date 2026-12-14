"""Replay one-second JSONL input. Outputs observations only, without accounts or orders."""

import json
import math
import sys
from collections import deque

from .strategy import cost

START = {15: 210, 60: 1830}
END = {15: 30, 60: 601}
KEYS = "spot age ub ua uq db da dq".split()


def valid(book, up):
    age, ub, ua, _, db, da, _ = book
    bid, ask = (ub, ua) if up else (db, da)
    return (
        0 <= age <= 3000
        and 0 < bid < ask
        and ask - bid <= 0.03000001
        and 0.99999999 <= ua + da <= 1.03000001
    )


class Watch:
    def __init__(self, iv, ws, proxy, sigma):
        self.iv, self.ws = iv, ws
        self.proxy, self.sigma = proxy, sigma
        self.next = START[iv]
        self.history = deque(maxlen=30)
        self.fixed = 0.0
        self.closed = False

    def observe(self, r, spot, *book):
        if self.next != r or not END[self.iv] <= r <= START[self.iv]:
            raise ValueError("Require every warmup and scan second once, in chronological order")
        self.next -= 1
        if self.closed:
            return None
        if not spot > 0:
            spot = math.nan
        s = r + 1
        if s < 60:
            self.fixed += spot
            projected = (self.fixed + s * spot) / 60
        else:
            projected = spot
        duration = s - 40 if s >= 60 else s**3 / 10800
        z = 10000 * math.log(projected / self.proxy) / math.sqrt(4 + self.sigma**2 * duration / 60)
        prev = self.history[0] if len(self.history) == 30 else None
        self.history.append((z, book))
        if prev is None or not math.isfinite(z) or z == 0:
            return None
        up = z > 0
        old, prior = prev
        if not valid(book, up) or not valid(prior, up):
            return None
        j = 2 if up else 5
        ask = book[j]
        old_signed = old if up else -old
        if not (0.55 <= ask <= 0.95 and book[j + 1] >= 5 and abs(z) - old_signed >= 0.25):
            return None
        diff = ask - prior[j]
        if self.iv == 15:
            if diff < 0.01999999:
                return None
            # The first qualifying move consumes this market even if it fails the final filter.
            self.closed = True
            if old_signed > 0 or ask >= 0.8:
                return None
        elif abs(diff) > 0.01000001:
            return None
        self.closed = True
        hurdle = cost(self.iv, ask)
        return dict(
            iv=self.iv,
            ws=self.ws,
            r=r,
            ts=self.ws + self.iv * 60 - r,
            up=bool(up),
            rule="flip" if self.iv == 15 else "mid_catch",
            ask=ask,
            z=abs(z),
            prior_z=old_signed,
            prior_ask=prior[j],
            break_even=hurdle,
            odds=1 / hurdle,
        )


def stream(lines):
    windows = {}
    for line in lines:
        d = json.loads(line)
        iv, ws, ts = d["iv"], d["ws"], d["ts"]
        if iv not in windows or windows[iv].ws < ws:
            if not (d["proxy"] > 0 and d["sigma"] >= 2):
                raise ValueError("Need positive pre-open reference and valid frozen volatility")
            windows[iv] = Watch(iv, ws, d["proxy"], d["sigma"])
        if windows[iv].ws != ws or d["spot_end"] != ts - 1:
            raise ValueError("Wrong market or unexpected close timestamp")
        values = [math.nan if d.get(k) is None else d[k] for k in KEYS]
        event = windows[iv].observe(ws + iv * 60 - ts, *values)
        if event:
            yield event


def verify():
    import numpy as np
    import pandas as pd

    from .odds_pair import DATA, DEST, read_books

    m = pd.read_csv(DATA / "markets.csv").sort_values(["iv", "ws"])
    expected = pd.read_csv(DEST / "watch.csv").set_index(["iv", "ws"])
    ticks = read_books("""
      select iv,ws,r,spot,age_ms,ub,ua,uq,db,da,dq from 'paths.parquet'
      where (iv=15 and r between 30 and 210) or (iv=60 and r between 601 and 1830)
      order by iv,ws,t""")
    count = 0
    for iv, g in ticks.groupby("iv"):
        width = START[iv] - END[iv] + 1
        markets = m[m.iv == iv]
        assert np.array_equal(g.ws, np.repeat(markets.ws.to_numpy(), width))
        assert np.array_equal(g.r, np.tile(np.arange(START[iv], END[iv] - 1, -1), len(markets)))
        sample = []
        values = g.iloc[:, 3:].to_numpy().reshape(len(markets), width, len(KEYS))
        for a, x in zip(markets.itertuples(), values, strict=True):
            w = Watch(iv, a.ws, a.proxy, a.sigma)
            event = None
            for k, row in enumerate(x):
                event = w.observe(START[iv] - k, *row)
                if w.closed:
                    break
            key = (iv, a.ws)
            if not event:
                assert key not in expected.index
                continue
            item = expected.loc[key]
            assert (
                item.r == event["r"]
                and item.up == event["up"]
                and abs(item.ask - event["ask"]) < 1e-8
            )
            count += 1
            if not sample:
                for k, row in enumerate(x):
                    ts = a.ws + iv * 60 - START[iv] + k
                    obj = dict(
                        iv=int(iv),
                        ws=a.ws,
                        ts=ts,
                        spot_end=ts - 1,
                        **{
                            key: float(v) if np.isfinite(v) else None
                            for key, v in zip(KEYS, row, strict=True)
                        },
                    )
                    if k == 0:
                        obj.update(proxy=a.proxy, sigma=a.sigma)
                    sample.append(json.dumps(obj, allow_nan=False))
                assert len(list(stream(sample))) == 1
                (DEST / f"sample{iv}.jsonl").write_text("\n".join(sample) + "\n")
    assert count == len(expected)
    print("Streaming replay matched", count, "signals in", len(m), "markets")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify()
    else:
        for event in stream(sys.stdin):
            print(json.dumps(event, allow_nan=False), flush=True)
