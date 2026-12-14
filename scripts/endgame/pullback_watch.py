"""Observe pullbacks from JSONL snapshots, matching BTC close times to buffered quotes."""

import argparse
import json
import math
import sys
from collections import deque

from .odds_watch import END, KEYS, START, Watch, valid
from .pullback import WAIT
from .strategy import cost


class Observer:
    """Fixed lag of 1 to 3 seconds within a simulated window. No exchange actions."""

    def __init__(self, iv, ws, proxy, sigma, lag=1, recheck=False):
        if lag not in (1, 2, 3) or not (proxy > 0 and sigma >= 2):
            raise ValueError("Need valid pre-open context and a tested BTC lag")
        self.iv, self.ws, self.lag = iv, ws, lag
        self.recheck = recheck
        self.signal = Watch(iv, ws, proxy, sigma)
        self.books = deque(maxlen=lag)
        self.initial = None
        self.ended = False
        self.next = ws + iv * 60 - START[iv]
        self.low = 0.0

    def observe(self, ts, spot_end, spot, *current):
        if ts != self.next or ts - spot_end != self.lag:
            raise ValueError("Gap, out-of-order input or changing BTC lag")
        self.next += 1
        self.books.append(current)
        if self.ended or len(self.books) < self.lag:
            return None
        ts0 = spot_end + 1
        r = self.ws + 60 * self.iv - ts0
        book = self.books[0]
        if self.initial is None:
            if r < END[self.iv]:
                self.ended = True
                return None
            anchor = self.signal.observe(r, spot, *book)
            if anchor:
                self.initial = anchor
                self.open_spot = spot
            elif self.signal.closed:
                self.ended = True
            return None
        anchor = self.initial
        wait = ts0 - anchor["ts"]
        if wait > WAIT[self.iv] or self.ws + 60 * self.iv - ts < 10 or not spot > 0:
            self.ended = True
            return None
        left = r + 1
        projected = spot
        if left < 60:
            self.signal.fixed += spot
            projected = (self.signal.fixed + spot * left) / 60
        duration = left - 40 if left >= 60 else left**3 / 10800
        orientation = 1 if anchor["up"] else -1
        move = orientation * 1e4 * math.log(spot / self.open_spot)
        self.low = min(self.low, move)
        z = (
            orientation
            * 1e4
            * math.log(projected / self.signal.proxy)
            / math.sqrt(4 + self.signal.sigma**2 * duration / 60)
        )
        if not z > 0:
            self.ended = True
            return None
        j = 2 if anchor["up"] else 5
        if not (z >= 0.75 * anchor["z"] and valid(book, anchor["up"]) and book[j + 1] >= 5):
            return None
        drop = anchor["ask"] - book[j]
        if self.iv == 15:
            if drop < 0.02 - 1e-8:
                return None
        elif not (
            self.low <= -3.5 + 1e-8 and move - self.low >= 1.5 - 1e-8 and drop >= 0.01 - 1e-8
        ):
            return None
        self.ended = True
        price = book[j]
        if self.recheck and not (
            valid(current, anchor["up"]) and current[j + 1] >= 5 and current[j] <= price + 1e-8
        ):
            return None
        if self.recheck:
            price = min(price, current[j])
        return dict(
            iv=self.iv,
            ws=self.ws,
            up=anchor["up"],
            anchor_ts=anchor["ts"],
            book_ts=ts0,
            received_ts=ts,
            wait=wait,
            spot_end=spot_end,
            anchor_ask=anchor["ask"],
            limit=price,
            z=z,
            move_bp=move,
            low_bp=self.low,
            decimal_odds=1 / cost(self.iv, price),
        )


def stream(lines, recheck=False):
    windows = {}
    for line in lines:
        x = json.loads(line)
        iv, ws, ts, end = x["iv"], x["ws"], x["ts"], x["spot_end"]
        if iv not in windows or ws > windows[iv].ws:
            windows[iv] = Observer(iv, ws, x["proxy"], x["sigma"], ts - end, recheck)
        w = windows[iv]
        if ws != w.ws:
            raise ValueError("Old window")
        vals = [math.nan if x.get(k) is None else x[k] for k in KEYS]
        event = w.observe(ts, end, *vals)
        if event:
            yield event


def verify():
    import numpy as np
    import pandas as pd

    from .pullback import DEST, load

    main = pd.read_csv(DEST / "candidates.csv")
    timing = pd.read_csv(DEST / "timing_orders.csv")
    for iv in (15, 60):
        m, g, spot = load(iv)
        for lag, recheck in [(1, False)] if iv == 15 else [(1, False), (3, False), (3, True)]:
            frame = (
                main
                if lag == 1
                else timing[
                    (timing.spot_lag == lag)
                    & (timing["mode"] == ("recheck" if recheck else "paired"))
                ]
            )
            rule = "intact" if iv == 15 else "spot"
            expected = frame[(frame.rule == rule) & (frame.offset >= 0)].set_index("ws")
            assert expected.index.is_unique
            matches = 0
            start = 60 * iv - START[iv]
            end = 60 * iv - max(10, END[iv] - WAIT[iv]) + lag - 1
            for row in m.itertuples():
                if not np.isfinite(row.sigma):
                    assert row.ws not in expected.index
                    continue
                w = Observer(iv, row.ws, row.proxy, row.sigma, lag, recheck)
                event = None
                books = g[row.Index, start : end + 1, :7]
                for j, book in enumerate(books):
                    ts = row.ws + start + j
                    event = w.observe(ts, ts - lag, spot[row.Index, start + j - lag + 1], *book)
                    if w.ended:
                        break
                if not event:
                    assert row.ws not in expected.index
                    continue
                a = expected.loc[row.ws]
                assert event["anchor_ts"] == row.ws + a.t and event["wait"] == a.offset
                assert event["up"] == a.up and abs(event["limit"] - a["limit"]) < 1e-8
                assert event["received_ts"] == row.ws + a.t + a.offset + lag - 1
                if matches == 0:
                    lines = []
                    for k, b in enumerate(books[: j + 1]):
                        v = [spot[row.Index, start + k - lag + 1], *b]
                        t = row.ws + start + k
                        d = dict(iv=iv, ws=row.ws, ts=t, spot_end=t - lag)
                        if not k:
                            d.update(proxy=row.proxy, sigma=row.sigma)
                        d.update(
                            {
                                key: float(val) if np.isfinite(val) else None
                                for key, val in zip(KEYS, v, strict=True)
                            }
                        )
                        lines.append(json.dumps(d, allow_nan=False))
                    assert len(list(stream(lines, recheck))) == 1
                    (DEST / f"sample{iv}_lag{lag}_{int(recheck)}.jsonl").write_text(
                        "\n".join(lines) + "\n"
                    )
                matches += 1
            assert matches == len(expected)
            print(iv, lag, recheck, len(m), matches, "matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--recheck", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        for e in stream(sys.stdin, args.recheck):
            print(json.dumps(e, allow_nan=False), flush=True)
