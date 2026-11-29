"""Compare direction consistency and return-gap distribution between assets.

For each asset in ASSETS vs each reference in REFS, on aligned 1m/5m/15m
bars (clock-aligned windows, complete bins only), print one summary table.

Usage: .venv/bin/python scripts/compare_asset_correlation.py
"""
import numpy as np
import pandas as pd

ASSETS = ["eth", "sol", "bnb", "hype"]
REFS = ["btc"]
FREQS = {"1m": "1min", "5m": "5min", "15m": "15min"}


def load(sym: str) -> pd.DataFrame:
    df = pd.read_parquet(f"data/{sym}_1m.parquet")
    df = df.set_index("open_time").sort_index()
    return df


def returns_at(df: pd.DataFrame, rule: str, expect: int) -> pd.Series:
    last = df["close"].resample(rule, origin="start_day").last()
    ret = last.pct_change()
    cnt = df["close"].resample(rule, origin="start_day").count()
    return ret[cnt == expect]


def stats(a: pd.Series, b: pd.Series, label_a: str, label_b: str) -> dict:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    ra, rb = j["a"].to_numpy(), j["b"].to_numpy()
    agree = (np.sign(ra) == np.sign(rb)).mean()
    flat = (ra == 0) | (rb == 0)
    strict_reverse = ((np.sign(ra) == -np.sign(rb)) & ~flat & (ra != 0)).mean()
    corr = np.corrcoef(ra, rb)[0, 1]
    diff = ra - rb
    ad = np.abs(diff[diff != 0])
    pct = lambda q: np.percentile(ad, q)
    return {
        "pair": f"{label_a.upper()}/{label_b.upper()}",
        "n": len(j),
        "agree%": agree * 100,
        "strict_reverse%": strict_reverse * 100,
        "corr": corr,
        "gap_mean_bp": diff.mean() * 1e4,
        "gap_std_bp": diff.std() * 1e4,
        "ad<=0.1%": (ad <= 0.001).mean() * 100,
        "ad<=0.2%": (ad <= 0.002).mean() * 100,
        "ad<=0.3%": (ad <= 0.003).mean() * 100,
        "ad<=0.5%": (ad <= 0.005).mean() * 100,
        "ad<=1.0%": (ad <= 0.01).mean() * 100,
        "ad_p95_bp": pct(95) * 1e4,
        "ad_p99_bp": pct(99) * 1e4,
        "abs_a_bp": np.abs(ra).mean() * 1e4,
        "abs_b_bp": np.abs(rb).mean() * 1e4,
    }


def main() -> None:
    data = {s: load(s) for s in set(ASSETS) | set(REFS)}
    rows = []
    for freq, rule in FREQS.items():
        expect = int(pd.Timedelta(rule).total_seconds() // 60)
        rets = {s: returns_at(df, rule, expect) for s, df in data.items()}
        for ref in REFS:
            for asset in ASSETS:
                if asset == ref:
                    continue
                r = stats(rets[asset], rets[ref], asset, ref)
                r["freq"] = freq
                rows.append(r)
    cols = ["freq", "pair", "n", "agree%", "strict_reverse%", "corr",
            "gap_mean_bp", "gap_std_bp", "ad<=0.1%", "ad<=0.2%", "ad<=0.3%",
            "ad<=0.5%", "ad<=1.0%", "ad_p95_bp", "ad_p99_bp", "abs_a_bp", "abs_b_bp"]
    out = pd.DataFrame(rows)[cols]
    out = out.sort_values(["freq", "pair"]).reset_index(drop=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print(out.round(3).to_string(index=False))
    out.to_csv("data/research/asset_correlation_table.csv", index=False)
    print("\n-> data/research/asset_correlation_table.csv")


if __name__ == "__main__":
    main()
