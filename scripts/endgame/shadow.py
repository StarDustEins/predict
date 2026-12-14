"""Read aligned one-second snapshots on stdin. Writes simulated observations only."""

import argparse
import json
import sys

import numpy as np

from .strategy import COLUMNS, WARMUP, Context, retry_allowed, signals, simulate

WATCH = {15: ("no_dip", "hold", "steady"), 60: ("no_dip", "one_cent", "fresh_fade")}


class Monitor:
    """One window per interval. Optional paired execution comparisons, without external orders."""

    def __init__(self, iv, ws, *, routes=False):
        self.routes = routes
        self.retry = None
        self.iv = iv
        self.ws = ws
        self.horizon = {15: 180, 60: 600}[iv]
        self.start = self.horizon + WARMUP
        self.rows = np.full((self.start, len(COLUMNS)), np.nan)
        self.rows[:, 0] = np.arange(self.start, 0, -1)
        self.context = None
        self.last = self.start + 1
        self.seen = set()
        self.pending = {}

    def observe(self, record):
        r = self.ws + self.iv * 60 - record["ts"]
        if not isinstance(r, int) or not 0 < r < self.last:
            raise ValueError("out of order or outside warmup/market")
        if (record["iv"], record["ws"]) != (self.iv, self.ws):
            raise ValueError("mixed markets")
        j = self.start - r
        self.rows[j, 1:] = [record.get(k) for k in COLUMNS[1:]]
        # A cached price with an older close time must not masquerade as a new observation.
        if record.get("spot_end", record["ts"]) != record["ts"]:
            self.rows[j, 1] = np.nan
        self.last = r
        events = []
        for name, order in list(self.pending.items()):
            arrival = order["remaining"] - 2
            if r > arrival:
                continue
            del self.pending[name]
            if r < arrival:
                events.append(dict(event="unknown", rule=name, arrival=arrival))
                continue
            f = simulate(self.rows[j], self.iv, order)
            events.append(dict(event="simulation", rule=name, **f))
            if self.routes and name == "one_cent" and not f["qty"]:
                self.retry = order
        if self.retry and j >= self.retry["index"] + 3:
            first, self.retry = self.retry, None
            if retry_allowed(self.context, self.rows[: j + 1], first):
                child = dict(index=j, remaining=r, up=first["up"], ask=first["ask"])
                self.pending["checked_retry"] = child
                events.append(dict(event="signal", rule="checked_retry", **child))
        if r == self.horizon and record.get("context"):
            # Lock inputs at the start of the scan. Do not retrofit missing references.
            self.context = Context(self.iv, self.ws, horizon=self.horizon, **record["context"])
        if self.context and r >= 10 and len(self.seen) < len(WATCH[self.iv]):
            prefix = signals(self.context, self.rows[: j + 1])
            for name in WATCH[self.iv]:
                if name in self.seen or name not in prefix:
                    continue
                order = prefix[name]
                self.seen.add(name)
                if order["index"] == j:
                    self.pending[name] = order
                    events.append(dict(event="signal", rule=name, **order))
                    if self.routes and name == "steady":
                        child = dict(
                            index=j, remaining=r, up=order["up"], ask=round(order["ask"] - 0.01, 6)
                        )
                        self.pending["save"] = child
                        events.append(dict(event="signal", rule="save", **child))
        return [dict(iv=self.iv, ws=self.ws, ts=record["ts"], **event) for event in events]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", action="store_true")
    args = parser.parse_args()
    active = {}
    for line in sys.stdin:
        item = json.loads(line)
        iv, ws = item["iv"], item["ws"]
        if iv not in active or ws > active[iv].ws:
            active[iv] = Monitor(iv, ws, routes=args.routes)
        for event in active[iv].observe(item):
            print(json.dumps(event, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
