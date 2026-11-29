"""Compare alt vs BTC 1m direction consistency across 1m/5m/15m windows.

Usage: .venv/bin/python scripts/compare_alt_btc_consistency.py
"""
import numpy as np
import pandas as pd

SYMS = ["eth", "sol", "bnb", "hype"]
RULES = [("1min", 1), ("5min", 5), ("15min", 15)]


def load(sym: str) -> pd.Series:
    df = pd.read_parquet(f"data/{sym}_1m.parquet", columns=["open_time", "close"])
    return df.set_index("open_time")["close"].sort_index()


def stats(alt: pd.Series, btc: pd.Series, rule: str, n_bars: int) -> dict | None:
    df = pd.concat({"alt": alt, "btc": btc}, axis=1, join="inner")
    if rule != "1min":
        g = df.resample(rule, origin="start_day")
        cnt = g.size()
        df = g.last()[cnt == n_bars]
    r = df.pct_change().dropna()
    if len(r) == 0:
        return None
    same = np.sign(r["alt"]) == np.sign(r["btc"])
    strict_rev = (np.sign(r["alt"]) == -np.sign(r["btc"])) & (r["alt"] != 0) & (r["btc"] != 0)
    d = (r.loc[~same, "alt"] - r.loc[~same, "btc"]) * 100
    ad = d.abs()
    return {
        "n": len(r),
        "same%": same.mean() * 100,
        "rev%": strict_rev.mean() * 100,
        "corr": r["alt"].corr(r["btc"]),
        "d_std": d.std(),
        "d_p99": d.abs().quantile(0.99),
        "le0.2%": (ad <= 0.2).mean() * 100,
        "le0.5%": (ad <= 0.5).mean() * 100,
        "alt|ret|": r.loc[~same, "alt"].abs().mean() * 100,
        "btc|ret|": r.loc[~same, "btc"].abs().mean() * 100,
    }


def main() -> None:
    btc = load("btc")
    rows = []
    for sym in SYMS:
        alt = load(sym)
        for rule, nb in RULES:
            s = stats(alt, btc, rule, nb)
            if s is None:
                continue
            rows.append({"symbol": sym.upper(), "window": rule, "from": str(alt.index[0].date()), **s})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print(out.to_string(index=False))
    out.to_csv("data/research/alt_btc_consistency.csv", index=False)


if __name__ == "__main__":
    main()
