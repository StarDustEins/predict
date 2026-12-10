# Verified BTC 4h entry evidence

Read-only sources were checked on 2026-12-09. `/tmp/predict-horizon-dec09-remote.sqlite3` is a coherent GCP snapshot extracted at `2026-12-09 12:42:56 UTC`; SQLite quick-check was reported OK. It contains 17,010 `POLY-HAR-BTC4H` market-tape rows over 9 condition IDs. The supplied `/tmp/predict-horizon-dec09-official.csv` contains 12 settled 4h labels. Seven of the nine tape IDs match that official-label file. All matched labels are used by condition ID. No executable ROI is inferred from these observations.

The actual-book audit uses the last tape row at or before each target clock, never a future nearest quote. Of the 9 tape IDs, 8 have a quote by 96 and 120 minutes, and all 9 by 150 minutes. No row has finite `p_fair_up` through 120 minutes. First finite fair probability appears in 8/9 markets at median `t_rel=7,204.4s` (range 7,200.6–7,565.1s), so none first appears by 96 or 120 minutes. At 150 minutes, six officially labeled quotes have finite fair probability and direction accuracy 4/6, with 3/6 meeting favorite probability >=0.72 and 2/3 correct. The small denominators make this descriptive only.

Across the full 17,010-row tape, finite fair probabilities number 0/7,072 in 0–96m, 0/1,849 in 96–120m, 2,180/2,487 in 120–150m, and 3,749/5,602 in 150–240m. Of finite rows, favorite probability >=0.72 occurs in 852 (39.08%) at 120–150m and 1,886 (50.31%) at 150–240m. These are row-level opportunity counts, not independent trades. Depth sizes are missing in many observations. ETH readiness is not treated as a HAR entry gate in this audit.

The longer Binance proxy uses completed BTCUSDT 1-minute candles from the sibling workspace, 1,055,606 rows covering 2024-11-26 through 2026-11-29. It anchors each window to the first bar's open and uses the last completed bar at each decision. Four windows crossing a New York daylight-saving transition are omitted. The remaining 4,393 complete windows produced these Gaussian direction scores.

| decision minute | n | direction accuracy | p>=0.72 eligible | eligible accuracy |
|---:|---:|---:|---:|---:|
| 96 | 4,393 | 70.48% (95% Wilson 69.11–71.81%) | 1,980 / 4,393 = 45.07% | 82.58% (80.84–84.18%) |
| 120 | 4,393 | 74.19% (72.87–75.46%) | 2,322 / 4,393 = 52.86% | 84.71% (83.19–86.12%) |
| 180 | 4,393 | 82.56% (81.41–83.66%) | 3,188 / 4,393 = 72.57% | 91.28% (90.25–92.21%) |

EDT and EST proxy accuracy was 70.67% / 70.11% at 96 minutes, 73.90% / 74.72% at 120, and 82.87% / 82.00% at 180. These are fixed-time observations on the same Binance windows. Wilson intervals assume independent windows. The platform requires separate market-settlement calibration and contemporaneous asks and depth to assess trade economics.

Reproducible commands

```sh
uv run --with pandas --with pyarrow --with numpy python scripts/research_4h_entry_proxy.py
uv run --with pandas python scripts/research_4h_entry_actual.py
```

Outputs are `/tmp/predict-horizon-dec09-4h-proxy.csv` and `docs/research/entry_4h_verified_actual.csv`.
