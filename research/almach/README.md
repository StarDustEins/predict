# `@almach` Research Archive

Target Polymarket wallet: `0x3725d52f3c252e8374999cc8617292ea2608ad88` (`https://polymarket.com/zh/profile/0x3725d52f3c252e8374999cc8617292ea2608ad88`)

## Key Report
- [REPORT.md](REPORT.md) — 完整 190 天数据复盘、策略逆向工程、典型战役回放、8 大风险漏洞评估及对 `predict/strategies/almach/` 的升级建议。

## Dataset (`data/`)
All raw files fetched from Polymarket Gamma API & Data API v2 on 2026-11-29:
- `profile.json`, `value.json`, `leaderboard.json`
- `user_pnl_all.json` (4,571 hourly PnL snapshots, 2026-05-23 → 2026-11-29)
- `positions_open.jsonl` (435 records)
- `positions_closed.jsonl` (168,715 closed positions across 114,513 unique markets)
- `trades_taker.jsonl` (60,644 all-time taker fills)
- `activity_merge.jsonl` (34,535 all-time on-chain MERGE events)
- `activity_redeem.jsonl` (139,244 all-time REDEEM events)
- `activity_maker_rebate.jsonl` (191 daily maker rebates) & `activity_reward.jsonl` (32 liquidity rewards)
- `activity_trade_14d.jsonl` (65,672 full Maker+Taker fills over the latest 14 days)

## Analysis Scripts (`scripts/`)
Run from repo root via `.venv/bin/python research/almach/scripts/<script>.py`:
1. `fetch_almach_data.py` — full cursor-paginated data downloader
2. `analyze_full_history_168k.py` — 6-month 114k-market universe, monthly evolution, worst/best markets & drawdown forensics
3. `analyze_microstructure_7d.py` — exact Maker vs Taker split, price/timing calibration, dual-sided sequencing
4. `forensic_case_studies_and_spot.py` — working capital simulation, correlated 15m blowups, tick-by-tick case studies, Binance 1s spot alignment
5. `deep_dive_hypotheses.py` — 6-month Taker alpha curve, 189-day BTC volatility/chop regime regressions, 14-day Maker 5-context breakdown
