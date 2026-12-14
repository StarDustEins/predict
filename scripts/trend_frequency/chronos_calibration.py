"""Fit continuation probabilities on minute history before the PM replay starts."""

import json
import subprocess
from math import sqrt

import numpy as np
import pandas as pd
from chronos_archive import ARCHIVE, LEGACY
from frequency import START
from kronos_native import OFFSET

OUT = ARCHIVE / "calibration"
VALID = int(pd.Timestamp("2025-12-01", tz="UTC").timestamp())
BASIC = ["intercept", "near", "far", "tail"]
REGIME = BASIC + [
    "log_rv",
    "burst",
    "trend",
    "efficiency",
    "impulse",
    "momentum",
    "hour",
    "liquidity",
    "vol_interact",
    "burst_interact",
]
CROSS = REGIME + ["spot_flow", "perp_flow", "basis_move", "eth_relative"]


def history():
    OUT.mkdir(exist_ok=True)
    path = OUT / "history.csv.gz"
    src = LEGACY.as_posix().replace("'", "''")
    subprocess.run(
        [
            "duckdb",
            "-bail",
            "-c",
            f"""
    copy (with a as (
      select epoch(b.open_time)::bigint stamp,b.close btc,e.close eth,b.volume volume_btc,
        b.taker_buy_base buy,p.volume perp_volume,p.taker_buy_base perp_buy,
        (p.close/b.close-1)*10000 basis
      from '{src}/btc_1m.parquet' b join '{src}/eth_1m.parquet' e using(open_time)
      join '{src}/btc_perp_1m.parquet' p using(open_time)
      where epoch(b.open_time)<{START})
    select stamp,btc,eth,volume_btc,basis,
           sum(buy) over k/nullif(sum(volume_btc) over k,0)-0.5 spot_flow,
           sum(perp_buy) over k/nullif(sum(perp_volume) over k,0)-0.5 perp_flow
    from a window k as (order by stamp rows between 4 preceding and current row)
    order by stamp) to '{path}' (header,compression gzip)""",
        ],
        check=True,
    )
    return pd.read_csv(path)


def minute_features(b):
    if not np.all(np.diff(b.stamp) == 60):
        raise ValueError("minute gap")
    p = np.log(b.btc) * 1e4
    r = p.diff()
    rv = r.pow(2).rolling(60).mean().pow(0.5).clip(lower=0.5)
    burst = r.pow(2).rolling(10).mean().pow(0.5) / rv
    f = pd.DataFrame(
        dict(
            clock=b.stamp + 60,
            btc=b.btc,
            vol=rv,
            burst=burst,
            trend=p.diff(60) / (rv * sqrt(60)),
            efficiency=p.diff(30).abs() / r.abs().rolling(30).sum(),
            impulse=r / rv,
            momentum=p.diff(5) / (rv * sqrt(5)),
            liquidity=np.log(
                (1 + b.volume_btc.rolling(5).mean()) / (1 + b.volume_btc.rolling(60).mean())
            ),
            spot_flow=b.spot_flow,
            perp_flow=b.perp_flow,
            basis_move=b.basis.diff(5),
            eth_relative=(np.log(b.eth).diff(5) * 1e4 - p.diff(5)) / (rv * sqrt(5)),
        )
    )
    return f.set_index("clock")


def features(s):
    sign = np.sign(s.distance)
    z = (s.distance.abs() / (s.vol * np.sqrt(s.minutes.clip(lower=0.5)))).clip(upper=7)
    a = pd.DataFrame(index=s.index)
    a["intercept"] = 1.0
    a["near"] = z.clip(upper=1)
    a["far"] = (z - 1).clip(0, 1)
    a["tail"] = (z - 2).clip(lower=0)
    a["log_rv"] = np.log(s.vol / 5).clip(-3, 3)
    a["burst"] = s.burst - 1
    a["efficiency"] = s.efficiency
    a["hour"] = np.log(s.minutes.clip(lower=0.5) / 3)
    a["liquidity"] = s.liquidity
    a["burst_interact"] = a.burst * z.clip(upper=3)
    a["vol_interact"] = a.log_rv * z.clip(upper=3)
    for c in (
        "trend",
        "impulse",
        "momentum",
        "spot_flow",
        "perp_flow",
        "basis_move",
        "eth_relative",
    ):
        a[c] = sign * s[c]
    return a[CROSS].clip(-5, 5)


def train_panel(iv, m):
    # Minute endpoints are available only after the corresponding bar is complete.
    width = 60 * iv
    t = m.index % width
    s = m.loc[(t >= OFFSET[iv]) & (t <= width - 120)].copy()
    s["ws"] = s.index // width * width
    s["minutes"] = (s.ws + width - s.index) / 60
    strike = s.ws.map(m.btc)
    end = (s.ws + width).map(m.btc)
    s["distance"] = 1e4 * np.log(s.btc / strike)
    s["y"] = ((end >= strike) == (s.distance > 0)).astype(float)
    return s.loc[end.notna() & strike.notna() & s.distance.ne(0) & (s.ws + width < START)].dropna()


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def fit(x, y):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("missing training input")
    beta = np.zeros(x.shape[1])
    penalty = np.eye(len(beta)) * 10
    penalty[0, 0] = 0
    for _ in range(40):
        p = logistic(x @ beta)
        step = np.linalg.solve((x.T * (p * (1 - p))) @ x + penalty, x.T @ (y - p) - penalty @ beta)
        beta += step
        if abs(step).max() < 1e-8:
            return beta
    raise ValueError("unconverged fit")


def train(iv, bars):
    s = train_panel(iv, minute_features(bars))
    valid = s.ws.ge(VALID)
    pre = s.ws + iv * 60 < VALID
    x = features(s)
    y = s.y.to_numpy()
    records = []
    models = {}
    for name, cols in [("distance", BASIC), ("regime", REGIME), ("cross", CROSS)]:
        a = x[cols].to_numpy(dtype=float)
        coeff = fit(a[pre], y[pre])
        val = logistic(a[valid] @ coeff)
        yy = y[valid]
        records.append(
            dict(
                iv=iv,
                name=name,
                train_windows=s[pre].ws.nunique(),
                val_windows=s[valid].ws.nunique(),
                val_rows=len(yy),
                brier=np.mean((val - yy) ** 2),
                logloss=-np.mean(yy * np.log(val) + (1 - yy) * np.log1p(-val)),
                pred=val.mean(),
                observed=yy.mean(),
            )
        )
        models[name] = dict(zip(cols, fit(a, y).tolist(), strict=True))
    with (OUT / f"frozen{iv}.json").open("w") as dst:
        json.dump(
            dict(
                latest_label=int((s.ws + iv * 60).max()), windows=int(s.ws.nunique()), models=models
            ),
            dst,
            indent=2,
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    old = history()
    results = pd.concat([train(iv, old) for iv in (15, 60)])
    results.to_csv(OUT / "validation.csv", index=False)
    print(results.round(6).to_string(index=False))
