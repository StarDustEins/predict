"""Causal trailing averages, directional events and walk-forward BTC outcome estimates."""

from dataclasses import dataclass, field

import numpy as np
from replay import DAY, FEE

COLUMNS = "iv ws t strike spot age ub ua ubs uas db da dbs das".split()
FEATURES = "mid excess slope turn gap shock roll volatility late_slope late_gap".split()


def lag(a, k):
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k]
    return out


def total(a, k):
    """Strict trailing sum. Never fill through gaps."""
    acc = np.r_[0.0, np.cumsum(np.nan_to_num(a))]
    valid = np.r_[0, np.cumsum(np.isfinite(a))]
    out = np.full(len(a), np.nan)
    out[k - 1 :] = np.where(valid[k:] - valid[:-k] == k, acc[k:] - acc[:-k], np.nan)
    return out


def path(spot, strike, remaining):
    """Prices at observation time, already lagged. remaining includes that lag."""
    avg = total(spot, 60) / 60
    gap = 1e4 * np.log(spot / avg)
    slope = 1e4 * np.log(avg / lag(avg, 10))
    old = lag(slope, 10)
    shock = gap - lag(gap, 5)
    # Next ten samples held flat. Roll is the isolated effect of the ten departing prices.
    departing = lag(total(spot, 10), 50)
    roll = 1e4 * np.log((60 * avg - departing + 10 * spot) / (60 * avg))

    # Compare each change with the preceding two minutes, excluding the current shock.
    def scale(x, floor):
        return np.maximum(floor, np.sqrt(lag(total(x * x, 120), 5) / 120))

    noise = scale(shock, 0.35)
    speed = scale(slope, 0.20)
    sigma = scale(1e4 * np.log(spot / lag(spot, 5)), 0.58) * np.sqrt(12)
    # Only the last minute contains already fixed contributions to the terminal average.
    r = np.minimum(60, remaining).astype(int)
    acc = np.r_[0.0, np.cumsum(np.nan_to_num(spot))]
    end = np.arange(len(spot)) + 1
    known = acc[end] - acc[np.maximum(0, end - (60 - r))]
    frozen = (known + r * spot) / 60
    var = np.where(remaining >= 60, remaining - 40, remaining**3 / 10800)
    z = 1e4 * np.log(frozen / strike) / np.sqrt(sigma**2 * var / 60 + 4)
    return dict(
        t60=avg,
        slope=slope,
        old=old,
        gap=gap,
        shock=shock,
        roll=roll,
        noise=noise,
        speed=speed,
        sigma=sigma,
        z=z,
        frozen=frozen,
    )


@dataclass
class Learner:
    """Two targets: excess Up settlement and 30-second midpoint move. One vote per window."""

    history: dict = field(default_factory=dict)
    day: int = -1
    coef: np.ndarray = field(default_factory=lambda: np.zeros((len(FEATURES), 2)))
    count: int = 0

    def begin(self, ws):
        day = ws // DAY
        if day < self.day:
            raise ValueError("out of order")
        if day != self.day:
            self.day = day
            self.history = {d: v for d, v in self.history.items() if d >= day - 15}
            gram = 20 * np.eye(len(FEATURES))
            rhs = np.zeros_like(self.coef)
            self.count = 0
            for d, (xx, xy, n) in self.history.items():
                if d <= day - 2:
                    gram += xx
                    rhs += xy
                    self.count += n
            self.coef = np.linalg.solve(gram, rhs)
        return self.coef

    def observe(self, ws, x, y):
        if ws // DAY != self.day:
            raise ValueError("begin before observing a settled window")
        if len(x):
            xx, xy, n = self.history.get(self.day, (0.0, 0.0, 0))
            self.history[self.day] = xx + x.T @ x / len(x), xy + x.T @ y / len(x), n + 1


class Window:
    """A complete window or a stream prefix. Future quotes and labels are not signal inputs."""

    def __init__(self, rows, coef):
        self.iv = int(rows[0, 0])
        self.ws = int(rows[0, 1])
        t = rows[:, 2].astype(int)
        if not np.array_equal(t, np.arange(len(t))) or len(t) > self.iv * 60:
            raise ValueError("expected a continuous grid starting at t=0")
        self.t = t
        self.rem = self.iv * 60 - t
        self.rows = rows
        p = self.p = path(rows[:, 4], rows[0, 3], self.rem + 1)
        mid = self.mid = (rows[:, 6] + rows[:, 7]) / 2
        late = np.minimum(1, 120 / self.rem)
        s = p["slope"] / p["speed"]
        g = p["gap"] / p["sigma"]
        # Express both learned values in Up units, then flip their signs for Down.
        baseline = np.tanh(0.83 * p["z"]) / 2
        self.x = np.clip(
            np.column_stack(
                [
                    2 * mid - 1,
                    baseline - (mid - 0.5),
                    s,
                    (p["slope"] - p["old"]) / p["speed"],
                    g,
                    p["shock"] / p["noise"],
                    p["roll"] / p["speed"],
                    (2 * mid - 1) * np.log(p["sigma"] / 5),
                    late * s,
                    late * g,
                ]
            ),
            -3,
            3,
        )
        self.edge, self.move = (self.x @ coef).T
        self.valid = np.isfinite(self.x).all(axis=1) & (rows[:, 5] >= 0) & (rows[:, 5] <= 3000)
        self.side = np.sign(p["t60"] - rows[:, 3])
        self.events = {}
        for d in (1, -1):
            # A sign change or sharp loss of slope accompanied by a gap across the line.
            turn = (d * s > 0) & (d * p["old"] <= 0)
            brake = (d * (p["slope"] - p["old"]) >= p["speed"]) & (d * g > 0)
            jump = (d * p["shock"] >= 2 * p["noise"]) & (d * g > 0)
            self.events[d] = (turn | brake, jump)

    def learn(self, learner, won):
        """Called only after all decisions in a market. Never use terminal data in path()."""
        idx = np.flatnonzero(
            self.valid
            & (self.t % 10 == 0)
            & (self.t >= self.iv * 20)
            & (self.t + 30 < len(self.t))
            & (self.mid > 0.04)
            & (self.mid < 0.96)
        )
        idx = idx[np.isfinite(self.mid[idx + 30]) & self.valid[idx + 30]]
        learner.observe(
            self.ws,
            self.x[idx],
            np.column_stack([float(won) - self.mid[idx], self.mid[idx + 30] - self.mid[idx]]),
        )

    def book(self, d):
        a = self.rows
        return a[:, 6:10].T if d == 1 else a[:, 10:14].T

    def entry(self, adaptive, *, tail=False):
        p = self.p
        ok = np.zeros(len(self.t), bool)
        for d in (1, -1):
            b, a, _, q = self.book(d)
            turn, jump = self.events[d]
            pair = a + self.book(-d)[1]
            # If the projected slope comes only from old prices dropping out, wait.
            trigger = (turn | jump) & (d * p["gap"] > 0) & (d * p["roll"] > 0)
            valid = (
                self.valid
                & (self.side == d)
                & trigger
                & (self.t >= self.iv * 20)
                & (self.rem >= 35)
                & (d * p["z"] >= 1)
                & (a >= 0.60)
                & (a <= 0.90)
                & (q >= 5)
                & (b > 0)
                & (a > b)
                & (a - b <= 0.020001)
                & (pair >= 0.999999)
                & (pair <= 1.020001)
            )
            if tail:
                valid &= self.rem <= 120
            if adaptive:
                cap = np.minimum(0.90, a + 0.01)
                fair = np.clip(0.5 + d * (self.mid - 0.5 + self.edge), 0, 1)
                valid &= (fair > cap * (1 + FEE[self.iv] * (1 - cap))) & (d * self.move >= 0)
            ok |= valid
        ids = np.flatnonzero(ok)
        return int(ids[0]) if len(ids) else None

    def exits(self, d):
        b, a, q, _ = self.book(d)
        turn, jump = self.events[-d]
        valid = self.valid & (b > 0) & (q > 0) & (a > b) & (a - b <= 0.030001) & (self.rem > 5)
        net = b * (1 - FEE[self.iv] * (1 - b))
        fair = np.clip(0.5 + d * (self.mid - 0.5 + self.edge), 0, 1)
        adverse = (fair < net) | (d * self.move < net - (a + b) / 2)
        return {
            k: np.flatnonzero(valid & v)
            for k, v in dict(
                slope=turn,
                gap=jump,
                either=turn | jump,
                adaptive=(turn | jump) & adverse,
                tail_exit=(turn | jump) & (self.rem <= 120),
            ).items()
        }


@dataclass
class ExitPreference:
    """Track a counterfactual paper exit even when the chosen policy holds."""

    history: list = field(default_factory=list)

    def enabled(self, ws):
        day = ws // DAY
        prior = [(day - d, gain) for d, gain in self.history if 2 <= day - d <= 29]
        return len(prior) >= 10 and sum(gain * 2 ** (-age / 7) for age, gain in prior) > 0

    def settled(self, ws, sold, cash, win):
        if sold > 0:
            self.history.append((ws // DAY, cash - sold * int(win)))
