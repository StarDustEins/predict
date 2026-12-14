"""Read one synchronized JSON tick per second from stdin. Print signals only."""

import argparse
import json
import math
import sys
from collections import deque

import numpy as np
import pandas as pd
from replay import LOOKBACK, signals


class Shadow:
    """One instance per market. No I/O, orders, positions or automatic restart."""

    def __init__(self, ws, iv, strike, *, recent=False):
        if iv not in (15, 60) or not math.isfinite(strike) or strike <= 0:
            raise ValueError("Invalid market")
        self.ws, self.iv, self.strike = ws, iv, strike
        self.last = -1
        self.recent = recent
        self.path = deque(maxlen=LOOKBACK[iv] + 1 if recent else 31)
        self.done = False

    def tick(self, t, spot, rv, dv, age, up, down):
        """spot is the one-second-lagged proxy. Book sides are [bid, ask, ask_size]."""
        if not isinstance(t, int) or t <= self.last or not 0 <= t < self.iv * 60:
            raise ValueError("Invalid tick time")
        if self.done:
            return None
        if t != self.last + 1:
            self.path.clear()
        self.last = t
        if spot is None or not math.isfinite(spot) or spot <= 0:
            self.path.clear()
            return None
        self.path.append(spot)
        if len(self.path) < self.path.maxlen:
            return None
        trail = list(self.path)[-31:]
        if min(trail) <= self.strike <= max(trail):
            return None
        if not self.iv * 20 <= t <= self.iv * 60 - 90:
            return None
        direction = spot > self.strike
        bid, ask, depth = up if direction else down
        if any(
            v is None or not math.isfinite(v)
            for v in (rv, dv, age, bid, ask, depth, up[1], down[1])
        ):
            return None
        row = dict(
            ws=self.ws,
            t=t,
            rv=rv,
            dv=dv,
            age=age,
            bid=bid,
            ask=ask,
            depth=depth,
            pair_ask=up[1] + down[1],
            distance=abs(1e4 * math.log(spot / self.strike)),
        )
        if self.recent:
            path = np.asarray(self.path, dtype=float)
            marks = path[::15]
            steps = 1e4 * np.log(marks[1:] / marks[:-1])
            row.update(
                recent_rv=float(2 * steps.std(ddof=1)),
                trend_bp=(1 if direction else -1) * 1e4 * math.log(spot / path[0]),
                pullback_bp=1e4 * math.log(path.max() / spot if direction else spot / path.min()),
            )
        match = signals(pd.DataFrame([row]), self.iv, recent=self.recent)
        if match.empty:
            return None
        self.done = True
        result = dict(
            ws=self.ws,
            iv=self.iv,
            t=t,
            side="Up" if direction else "Down",
            cap=round(float(match.cap.iloc[0]), 6),
            z=float(match.z.iloc[0]),
            max_qty=5,
        )
        if self.recent:
            for k in ("trend_bp", "recent_rv", "pullback_bp", "strength", "recent_sigma"):
                result[k] = float(match[k].iloc[0])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recent", action="store_true", help="Use the recent trend and risk rule")
    args = parser.parse_args()
    active = {}
    for line in sys.stdin:
        tick = json.loads(line)
        ws, iv, strike = (tick.pop(k) for k in ("ws", "iv", "strike"))
        if iv not in active or active[iv].ws < ws:
            active[iv] = Shadow(ws, iv, strike, recent=args.recent)
        market = active[iv]
        if market.ws != ws or market.strike != strike:
            raise ValueError("Out-of-order window or changed strike")
        signal = market.tick(**tick)
        if signal:
            print(json.dumps(signal), flush=True)


if __name__ == "__main__":
    main()
