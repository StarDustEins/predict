"""V2 entries with T60 exit monitoring. Paper orders only. One continuous market per interval."""

import json
import sys

import numpy as np
from replay import FEE
from shadow import Shadow
from t60 import FEATURES, ExitPreference, Window


class Paper:
    def __init__(self, ws, iv, strike, delay=2):
        self.scan = Shadow(ws, iv, strike, recent=True)
        self.rows = []
        self.delay = delay
        self.pending = None
        self.qty = self.cost = self.cash = 0.0
        self.side = 0
        self.bought = 0.0
        self.enabled = False

    def tick(self, t, spot, rv, dv, age, up, down):
        """Both sides use [bid, ask, ask_size, bid_size]. Input starts at t=0."""
        if t != len(self.rows) or t >= 60 * self.scan.iv or len(up) != 4 or len(down) != 4:
            raise ValueError("Need consecutive seconds and both book sizes")
        s = self.scan
        self.rows.append(
            [
                s.iv,
                s.ws,
                t,
                s.strike,
                spot,
                age,
                up[0],
                up[1],
                up[3],
                up[2],
                down[0],
                down[1],
                down[3],
                down[2],
            ]
        )
        if not self.side:
            order = s.tick(t, spot, rv, dv, age, up[:3], down[:3])
            if order:
                self.side = 1 if order["side"] == "Up" else -1
                self.pending = (t + self.delay, "buy", order["cap"])
                return dict(event="paper_buy", **order)
            return None
        b, a, aq, bq = up if self.side == 1 else down
        fee = FEE[s.iv]
        if self.pending:
            due, action, limit = self.pending
            if t < due:
                return None
            self.pending = None
            filled = 0.0
            if action == "buy" and a and 0 < a <= limit + 1e-9 and aq and aq > 0:
                self.qty = self.bought = filled = min(5, aq)
                self.cost = self.qty * a * (1 + fee * (1 - a))
            elif action == "sell" and b and b > 0 and b >= limit - 1e-9 and bq and bq > 0:
                filled = min(self.qty, bq)
                self.qty -= filled
                self.cash += filled * b * (1 - fee * (1 - b))
            return dict(
                event=action + "_result",
                t=t,
                filled=filled,
                remaining=self.qty,
                cash=self.cash,
                cost=self.cost,
            )
        if self.qty <= 0 or s.iv * 60 - t > 120:
            return None
        w = Window(np.asarray(self.rows, dtype=float), np.zeros((len(FEATURES), 2)))
        ids = w.exits(self.side)["tail_exit"]
        if not len(ids) or ids[-1] != t:
            return None
        turn, jump = w.events[-self.side]
        self.pending = (t + self.delay, "sell", b - 0.02)
        return dict(
            event="paper_sell",
            t=t,
            limit=max(0.001, b - 0.02),
            qty=self.qty,
            slope_event=bool(turn[t]),
            gap_event=bool(jump[t]),
            **{k: float(w.p[k][t]) for k in ("t60", "slope", "old", "gap", "shock", "roll")},
        )

    def settle(self, winner, pref):
        if winner not in ("Up", "Down") or len(self.rows) != self.scan.iv * 60:
            raise ValueError("Expected completed market and official result")
        win = self.side == (1 if winner == "Up" else -1)
        pref.settled(self.scan.ws, self.bought - self.qty, self.cash, win)
        held = self.bought * win - self.cost
        exited = self.qty * win + self.cash - self.cost
        return dict(
            event="settled", held=held, exited=exited, rolling=exited if self.enabled else held
        )


def main():
    active = {}
    completed = {}
    prefs = {iv: ExitPreference() for iv in FEE}
    for line in sys.stdin:
        tick = json.loads(line)
        iv, ws = (tick.pop(k) for k in ("iv", "ws"))
        if "winner" in tick:
            s = completed.pop((iv, ws))
            event = s.settle(tick["winner"], prefs[iv])
        else:
            strike = tick.pop("strike")
            if iv not in active or ws > active[iv].scan.ws:
                if iv in active and len(active[iv].rows) != iv * 60:
                    raise ValueError("Previous window incomplete")
                active[iv] = Paper(ws, iv, strike)
                active[iv].enabled = prefs[iv].enabled(ws)
            s = active[iv]
            if ws != s.scan.ws or strike != s.scan.strike:
                raise ValueError("Invalid window")
            event = s.tick(**tick)
            if len(s.rows) == iv * 60:
                completed[iv, ws] = s
        if event:
            print(
                json.dumps(dict(event, iv=iv, ws=ws, rolling_exits=s.enabled), allow_nan=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
