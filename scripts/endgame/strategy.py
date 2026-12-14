"""One-shot shadow signals. Inputs contain no settlement labels or terminal oracle prices."""

from dataclasses import dataclass

import numpy as np

FEE = {15: 0.05, 60: 0.01}
COLUMNS = "r spot age ub ua uq db da dq".split()
WARMUP = 121


@dataclass(frozen=True)
class Context:
    iv: int
    ws: int
    proxy: float  # Binance mean at the target open
    recent: float  # Binance mean at the reference open
    strike: float  # target priceToBeat
    short: float  # reference priceToBeat
    rv: float
    dv: float
    horizon: int = 180


def cost(iv, price):
    return price * (1 + FEE[iv] * (1 - price))


def project(ticks, base_vol, lag=1, horizon=180):
    """At r seconds to expiry, the last known close ends at expiry-r-lag."""
    if lag not in (1, 2, 3):
        raise ValueError("unsupported feed lag")
    r, raw = ticks[:, :2].T
    start = horizon + WARMUP
    if not np.array_equal(r, start - np.arange(len(r))) or len(r) > start:
        raise ValueError("expected a continuous countdown from warmup to at least 1")
    spot = np.full_like(raw, np.nan, dtype=float)
    spot[lag:] = raw[:-lag]
    valid = (spot > 0) & np.isfinite(spot)
    # Require a continuous trailing 111s, including the comparison point ten seconds ago.
    n = np.r_[0, np.cumsum(valid)]
    i = np.arange(len(r)) + 1
    ok = (n[i] - n[np.maximum(0, i - 111)]) == 111
    spot = np.where(valid, spot, np.nan)
    x = np.r_[0.0, np.cumsum(np.where(valid, spot, 0.0))]
    left = r.astype(int) + lag
    known = np.maximum(0, 60 - left)
    expected = (x[i] - x[i - known] + (60 - known) * spot) / 60
    # RMS of twenty non-overlapping five-second moves, ending on the last known tick.
    squared = np.zeros(len(r))
    squared[5:] = (1e4 * np.log(spot[5:] / spot[:-5])) ** 2
    acc = np.zeros(len(r) + 5)
    for phase in range(5):
        acc[phase + 5 :: 5] = np.cumsum(np.nan_to_num(squared[phase::5]))
    rv2 = (acc[i + 4] - acc[np.maximum(0, i + 4 - 100)]) * 12 / 20
    sigma2 = np.maximum(4.0, 0.5 * (base_vol**2 + rv2))
    duration = np.where(left >= 60, left - 40, left**3 / 10800)
    risk = np.sqrt(sigma2 * duration / 60 + 2**2)
    return expected, risk, ok


def trail(x, step=5):
    """Seven past samples. Values outside the supplied prefix are unavailable."""
    out = np.full((7, len(x)), np.nan)
    for k in range(7):
        offset = k * step
        if offset < len(x):
            out[k, offset:] = x[: len(x) - offset]
    return out


def path_quality(bid, ask, age, distance, risk):
    """Separate quote backtracking from one-way repricing on a thirty-second path."""
    good = (bid > 0) & (bid < ask) & (ask < 1) & (age >= 0) & (age <= 3000)
    mids = trail(np.where(good, (bid + ask) / 2, np.nan))
    noise = np.abs(np.diff(mids, axis=0)).sum(axis=0) - np.abs(mids[0] - mids[-1])
    # Use a common current risk unit so historical volatility needs no extra warmup.
    floor = trail(distance).min(axis=0) / risk
    return noise, floor


def signals(
    ctx, ticks, *, lag=1, top_z=2.5, fade_z=1.5, drop=0.02, research=False, cadence=1, phase=0
):
    """Return first signal per independent experiment for any prefix of the grid."""
    if cadence not in (1, 5, 10) or not 0 <= phase < cadence:
        raise ValueError("invalid polling cadence")
    if ctx.iv not in FEE or ctx.horizon not in ((180, 600) if ctx.iv == 60 else (180,)):
        raise ValueError("unsupported market or entry time")
    values = [ctx.proxy, ctx.recent, ctx.strike, ctx.short, ctx.rv, ctx.dv]
    if not np.isfinite(values).all() or min(values[:4]) <= 0 or min(values[4:]) < 0:
        return {}
    r, _, age, ub, ua, uq, db, da, dq = ticks.T
    expected, risk, ok = project(ticks, max(2.0, 0.75 * ctx.rv + 0.25 * ctx.dv), lag, ctx.horizon)
    distance = 1e4 * np.log(expected * ctx.short / ctx.recent / ctx.strike)
    z = distance / risk
    proxy = 1e4 * np.log(expected / ctx.proxy) / risk
    ok &= (r <= ctx.horizon) & (r >= 10) & (age >= 0) & (age <= 3000)
    ok &= (ua + da >= 1 - 1e-9) & (ua + da <= 1.02 + 1e-9)
    result = {}
    for up, bid, ask, size, sign in [(True, ub, ua, uq, 1), (False, db, da, dq, -1)]:
        valid = (
            ok & (bid > 0) & (bid < ask) & (ask - bid <= 0.020001) & np.isfinite(size) & (size >= 5)
        )
        rich = valid & (ask >= 0.80) & (ask <= 0.95)
        leader = rich & (sign * z >= 2)
        # Compare with the same side at t-10. Old quotes can precede the scan.
        confirmed = np.zeros(len(r), dtype=bool)
        confirmed[10:] = sign * distance[10:] >= sign * distance[:-10]
        old = np.full(len(r), np.nan)
        old[10:] = ask[:-10]
        fresh = np.zeros(len(r), dtype=bool)
        fresh[10:] = (age[:-10] >= 0) & (age[:-10] <= 3000) & (ask[:-10] > 0) & (ask[:-10] < 1)
        dip = confirmed & (ask <= old - drop + 1e-9)
        small_dip = confirmed & fresh & (ask <= old - 0.01 + 1e-9)
        steady = confirmed & fresh & (ask >= old)
        # Price cap and distance grow stricter as the remaining payout shrinks.
        top = valid & (ask >= 0.95) & (ask <= 0.985) & (sign * z >= top_z)
        penny = valid & (ask > 0.985) & (ask <= 0.99) & (sign * z >= 3)
        # A dislocation is interesting only if it persists for two snapshots.
        held = np.zeros(len(r), dtype=bool)
        held[1:] = top[1:] & top[:-1]
        masks = {
            "favorite": rich,
            "endgame": top,
            "hold": held,
            "penny": penny,
            "one_cent": rich & small_dip & (sign * z >= fade_z),
            "fade": rich & dip & (sign * z >= fade_z),
            "fresh_fade": rich & fresh & dip & (sign * z >= fade_z),
            "steady": rich & steady & (sign * z >= fade_z),
            "no_dip": rich & (sign * z >= fade_z),
            "final_minute": top & (r <= 60),
            "proxy": rich & (sign * proxy >= 2),
            "corrected": leader,
            "dip": leader & dip,
            "last60": leader & (r <= 60),
            "cheap": valid & (ask >= 0.20) & (ask <= 0.35) & (sign * z >= -0.25),
        }
        if research:
            # Last round's candidates stay fixed. Variants each get their own first attempt.
            base = masks["steady" if ctx.iv == 15 else "one_cent"]
            noise, floor = path_quality(bid, ask, age, sign * distance, risk)
            quiet = noise <= 0.04 + 1e-9
            sustained = floor >= 1.0
            masks = {
                "base": base,
                "quiet": base & quiet,
                "surge": base & (floor < 1),
                "no_chase": masks["no_dip"] & confirmed & fresh & (ask <= old),
                "sustained": base & sustained,
                "both": base & quiet & sustained,
                "calm_leader": masks["no_dip"] & quiet & sustained,
                "steady": masks["steady"],
                "one_cent": masks["one_cent"],
                "direct": masks["no_dip"],
            }
        for name, mask in masks.items():
            idx = np.flatnonzero(mask & (r % cadence == phase))
            if not len(idx):
                continue
            j = int(idx[0])
            if name in result and result[name]["index"] <= j:
                continue
            result[name] = dict(
                index=j,
                remaining=int(r[j]),
                up=up,
                ask=ask[j],
                z=sign * z[j],
                proxy_z=sign * proxy[j],
                risk=risk[j],
            )
            if research:
                result[name].update(
                    noise=noise[j],
                    floor=floor[j],
                    spread=ask[j] - bid[j],
                    depth=size[j],
                    change=ask[j] - old[j],
                )
    return result


def simulate(row, iv, order):
    """One limit attempt at arrival. All better prices, including crashes, are eligible."""
    p, q = row[4:6] if order["up"] else row[7:9]
    filled = 0 < p <= order["ask"] + 1e-9 and q > 0 and np.isfinite(q)
    qty = min(q, 5.0) if filled else 0.0
    value = cost(iv, p) * qty if filled else 0.0
    return dict(qty=qty, price=p if filled else None, cost=value)


def retry_allowed(ctx, ticks, order, lag=1):
    """At +3 only: require a visible unaffordable +2 ask and recheck the lead and book."""
    j = order["index"] + 3
    if len(ticks) != j + 1 or ticks[j, 0] < 10 or ticks[j, 0] != order["remaining"] - 3:
        return False
    col = 3 if order["up"] else 6
    old, old_size = ticks[j - 1, col + 1 : col + 3]
    bid, ask, qty = ticks[j, col : col + 3]
    if not (
        order["ask"] + 1e-9 < old < 1
        and np.isfinite(old_size)
        and old_size > 0
        and 0 <= ticks[j - 1, 2] <= 3000
        and 0 <= ticks[j, 2] <= 3000
        and 0 < bid < ask < 1
        and ask - bid <= 0.020001
        and np.isfinite(qty)
        and qty >= 5
        and 0.999999 <= ticks[j, 4] + ticks[j, 7] <= 1.020001
    ):
        return False
    p, risk, ok = project(ticks, max(2.0, 0.75 * ctx.rv + 0.25 * ctx.dv), lag, ctx.horizon)
    z = 1e4 * np.log(p[-1] * ctx.short / ctx.recent / ctx.strike) / risk[-1]
    return bool(ok[-1] and (z if order["up"] else -z) >= 1.5)
