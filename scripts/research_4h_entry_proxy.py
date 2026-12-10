"""Causal BTC 4h price-direction proxy audit from completed Binance 1m bars."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

DATA = Path("/Users/elysioneins/orca/workspaces/predict/predict/data/btc_1m.parquet")
OUTPUT = Path("/tmp/predict-horizon-dec09-4h-proxy.csv")
DECISIONS = (96, 120, 180)


def wilson(wins: int, total: int) -> tuple[float, float]:
    if not total:
        return math.nan, math.nan
    z = 1.959963984540054
    p = wins / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / den
    return center - half, center + half


def main() -> None:
    bars = pd.read_parquet(DATA, columns=["open_time", "open", "close"])
    bars = bars.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    times = pd.DatetimeIndex(bars["open_time"]).as_unit("ns")
    opens = bars["open"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    lookup = {int(ts.value // 60_000_000_000): i for i, ts in enumerate(times)}
    logret = np.r_[np.nan, np.diff(np.log(close))]
    rows: list[dict[str, object]] = []
    eastern = ZoneInfo("America/New_York")
    local_start = times[0].tz_convert(eastern).date()
    local_end = times[-1].tz_convert(eastern).date()
    for day in pd.date_range(local_start, local_end, freq="D"):
        for hour in (0, 4, 8, 12, 16, 20):
            local_open = datetime(day.year, day.month, day.day, hour, tzinfo=eastern)
            start = pd.Timestamp(local_open.astimezone(UTC))
            local_close = local_open + pd.Timedelta(hours=4)
            if local_close.utcoffset() != local_open.utcoffset():
                continue
            start_key = int(start.value // 60_000_000_000)
            end_key = start_key + 240
            i0, iend = lookup.get(start_key), lookup.get(end_key - 1)
            if i0 is None or iend is None or iend - i0 != 239:
                continue
            if not np.all(np.diff(times[i0 : iend + 1].asi8) == 60_000_000_000):
                continue
            start_px, end_px = opens[i0], close[iend]
            for minute in DECISIONS:
                idx = lookup.get(start_key + minute - 1)
                if idx is None or idx - i0 != minute - 1:
                    continue
                sigma = float(np.std(logret[idx - 59 : idx + 1], ddof=1))
                if not math.isfinite(sigma) or sigma <= 0:
                    continue
                elapsed_log_return = math.log(close[idx] / start_px)
                remaining = 240 - minute
                zscore = elapsed_log_return / (sigma * math.sqrt(remaining))
                p_up = 0.5 * (1 + math.erf(zscore / math.sqrt(2)))
                up = int(end_px >= start_px)
                rows.append(
                    {
                        "start_utc": start.isoformat(),
                        "start_et": start.tz_convert("America/New_York").isoformat(),
                        "dst": "EDT" if start.tz_convert("America/New_York").dst() else "EST",
                        "decision_min": minute,
                        "start_open": start_px,
                        "decision_close": close[idx],
                        "end_close": end_px,
                        "proxy_up": up,
                        "p_up": p_up,
                        "pred_correct": int((p_up >= 0.5) == bool(up)),
                        "eligible_72": int(p_up >= 0.72 or p_up <= 0.28),
                        "eligible_68": int(p_up >= 0.68 or p_up <= 0.32),
                    }
                )
    result = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print(f"source={DATA} rows={len(bars)} from={times[0]} to={times[-1]}")
    print(
        f"complete_windows={result.start_utc.nunique() if len(result) else 0} observations={len(result)} csv={OUTPUT}"
    )
    for minute, group in result.groupby("decision_min", sort=True):
        wins = int(group.pred_correct.sum())
        lo, hi = wilson(wins, len(group))
        outcome_rate = float(group.proxy_up.mean())
        p = group.p_up.to_numpy()
        y = group.proxy_up.to_numpy()
        brier = float(np.mean((p - y) ** 2))
        base_brier = float(np.mean((0.5 - y) ** 2))
        logloss = float(
            -np.mean(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
        )
        eligible = group[group.eligible_72 == 1]
        ewins = int(eligible.pred_correct.sum())
        elo, ehi = wilson(ewins, len(eligible))
        print(
            f"minute={minute} n={len(group)} up={outcome_rate:.4f} dir_acc={wins / len(group):.4f} wilson95=[{lo:.4f},{hi:.4f}] brier={brier:.5f} brier50={base_brier:.5f} logloss={logloss:.5f} p72_elig={len(eligible)} rate={len(eligible) / len(group):.4f} elig_acc={ewins / len(eligible) if len(eligible) else math.nan:.4f} elig_wilson95=[{elo:.4f},{ehi:.4f}]"
        )
        for dst, part in group.groupby("dst"):
            count = len(part)
            correct = int(part.pred_correct.sum())
            low, high = wilson(correct, count)
            ep = part[part.eligible_72 == 1]
            print(
                f"  {dst}: n={count} up={part.proxy_up.mean():.4f} acc={correct / count:.4f} wilson95=[{low:.4f},{high:.4f}] p72={len(ep)}"
            )
        bins = pd.cut(
            group.p_up, [0, 0.28, 0.32, 0.4, 0.5, 0.6, 0.68, 0.72, 1], include_lowest=True
        )
        print(
            "  calibration="
            + "; ".join(
                f"{interval}:{len(part)}/{part.proxy_up.mean():.3f}/{part.p_up.mean():.3f}"
                for interval, part in group.groupby(bins, observed=True)
                if len(part)
            )
        )


if __name__ == "__main__":
    main()
