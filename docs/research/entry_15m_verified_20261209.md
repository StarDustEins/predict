# BTC 15m entry timing verification — 2026-12-09

Read-only replay of the local GCP-EU6 tape. This is an extension of `horizon_15m_alpha_uplift_20261209.md`, not a fresh holdout. The 112 chronologically ordered windows in `/tmp/orch_15m1h_w1/market_tape_15m_1h.jsonl.gz` overlap the previously inspected 227-window book archive and are reported as an old regime. They are a mixed-source diagnostic rather than a Pure-only sample. The replay selects the best-covered tape per market and uses 85 Pure-owned and 23 Sniper-owned tapes. Four of the 112 outcomes are Binance price-direction fallbacks because no stored binary winner was available.

## Sources and gates

- Primary tape: `/tmp/orch_15m1h_w1/market_tape_15m_1h.jsonl.gz`, with settlement and strategy records from `/tmp/orch_15m1h_w1/dump_15m_1h.json`.
- Binance 1m spot used only for the causal replay's existing stress filters: `/tmp/orch_15m1h_w1/binance_1m.json`.
- The enabled manifest has `POLY-PURE-BTC15M` in paper mode using `config/research/btc_15m_pure_poly_paper_start240.json`. Its production-relevant Pure gates are taker FAK, ask 0.90–0.96, 30s lead hold, at most one lead flip, 4c spread, complement desync rejection, 2c taker slip cap, and no TP lock. The state machine also contains book-shock, whipsaw, stale-intel, OBI, IV/RV, volatility-regime, and max-inventory gates. This L1 tape has no depth sizes and no complete production latency or stale-intel snapshots, so those gates cannot be measured faithfully.

## Replay results

All results use 10 shares, taker fee `0.05*p*(1-p)`, 2c capped taker slip, chronological first-trigger execution, and stored `window_results.winner` where present. Four missing winners are replaced with Binance 1m close-versus-open direction. These outcomes are not official settlement labels. The 360s and 240s clocks are compared on identical windows, but the source tape is mixed across Pure and Sniper. Treat the table as exploratory diagnostics, not Pure performance or an official-label profitability estimate.

| Replay | Trades | W/L | Win rate | Net USD | Max drawdown |
|---|---:|---:|---:|---:|---:|
| 240s baseline, no TP lock, 15s hold | 41 | 38/3 | 92.7% | +14.26 | 17.99 |
| 360s + TP lock 0.03, 30s hold | 36 | 35/1 | 97.2% | +11.95 | 9.24 |
| 240s + TP lock 0.03, 30s hold | 40 | 39/1 | 97.5% | +17.72 | 9.24 |
| 240s + TP lock 0.03, 45s hold | 36 | 35/1 | 97.2% | +15.40 | 8.95 |
| 240s + TP lock 0.03, 30s hold, max ask 0.94 | 38 | 37/1 | 97.4% | +17.33 | 9.24 |

ROI is net PnL divided by replay notional and is approximately 3.5% for the 240s baseline and 4.4% for the 240s TP-lock/30s variant. TP lock generated 30 locks. Relative to the 240s baseline it displaced one winner, removed two losses, added 3.46 USD, and reduced max drawdown by 8.75 USD. Relative to 360s with the same new gates it added four trades and 5.77 USD, with one additional winner and unchanged loss count.

The remaining loss under every TP-lock variant is the 2026-12-07 21:15Z window. The tape shows a 1m climax before the 0.90 Down entry, so the existing Pure production gates do not observe the spot-volume shock. No tape-level depth is available to test whether a larger displayed book would have prevented the fill.

## Fresh versus old regime

For the archived 112-window replay, no fresh post-report cohort was available. Its local tape spans December 6–8, 2026 and overlaps the earlier 227-window archive, so that replay is old-regime evidence only. The separate Dec 9 remote snapshot is a later held-out cohort and is reported below. Replaying the Dec 6–8 data does not create a fresh holdout.

## Verification limits

- Tape rows were deduplicated by condition ID and ordered by market start time. The 112-window count contains 108 stored binary winners and 4 Binance-direction fallbacks. Of these, 85 windows use Pure-owned tape and 23 use Sniper-owned tape. The fallback and mixed strategy sources limit settlement and attribution claims.
- The replay is prefix-causal for book state and first trigger. It does not reconstruct exchange queue position, partial depth fills, websocket sequence gaps, or actual submit/ack/fill latency. The 2c taker cap is a stress assumption from the harness.
- Production gates requiring Binance freshness, OBI/depth, IV/RV, and volatility snapshots are unobservable in this tape. The current manifest's `use_binance_feed: false` means Pure itself does not consume Binance, while the live Convex slot does. Convex 15m was not re-run because its current GCP database was not present in the workspace.

## Reproduction

```sh
uv run python /tmp/orch_15m1h_w1/final_checks.py
```

The command is read-only and produced the table above. No strategy, config, database, dependency, live process, order, or deployment was changed.

## Held-out remote snapshot, Dec 9 02:45–12:42 UTC

The read-only snapshot `/tmp/predict-horizon-dec09-remote.sqlite3` passes SQLite `quick_check` and ends at 2026-12-09 12:42 UTC. This interval is held out from the earlier Dec 6–8 tape. The running Pure baseline is the GCP manifest `btc_15m_pure_poly_live.json`, PAPER mode, nested 360s clock, 30s lead hold, ask 0.90–0.96, and TP lock off. The local 240s paper copy is therefore treated as a candidate comparator only.

Official label provenance for the 40 Convex windows is 30 `twap_close`, 9 `onchain_position_closed`, and 1 `book_bid_override`. Label counts by winner and source are Up `18/5/1` and Down `12/4/0` for twap/onchain/book respectively. The single book override is retained and not silently converted to a TWAP label.

`POLY-LIVE-CREV15M` recorded 12 actual taker entries across 40 windows, with 8 winning entries and 4 losing entries. Aggregate database PnL was **+$24.101985 net USD**, with **$26.1405** total entry cost including **$0.8205** fees. The accounting identity is payout $50.242485 minus total cost $26.1405 equals net PnL $24.101985. The previous $23.281485 statement deducted fees twice and is corrected here. Entries occurred from 2026-12-09 02:50:52 to 11:33:00 UTC. Individual quantities ranged from 6.0 to 6.774194 shares and prices from 0.18 to 0.47. The four losses were Down at 0.18, Down at 0.34, Down at 0.42, and Up at 0.31. Net ROI on fee-inclusive cost is 92.20%.

Actual L1 sizes are present in `market_tape` for Convex and Pure. Convex held-out rows average approximately 849 Up bid, 801 Up ask, 801 Down bid, and 850 Down ask shares. These are displayed sizes, not guaranteed executable queue depth. Pure is not given a derived spot entry in this extension. Its historical rows remain separate from the Convex held-out measurement.

The prior table's 240s baseline figures were an old-regime 15s-hold replay. They must not be described as the running production baseline. The production comparator is 360s, 30s hold, TP off. The remote snapshot contains no actual Pure fills after the Dec 9 holdout start, so a realized held-out Pure-vs-candidate PnL comparison cannot be computed. The 360s baseline remains a replay specification, while Convex results above are realized database outcomes.

## Reproduction

```sh
sqlite3 /tmp/predict-horizon-dec09-remote.sqlite3 'pragma quick_check;'
uv run python scripts/research_15m_entry_remote_snapshot.py
```

The harness performs only SELECT queries and prints official label provenance, Convex trade counts, aggregate realized PnL, and every actual entry. It does not derive Pure spot, alter the database, place orders, or change deployment files.

## Official payouts and execution bottleneck audit

The downloaded `/tmp/predict-horizon-dec09-official.csv` covers all 40 Convex windows. All 40 stored winners agree with official payouts, including the one `book_bid_override` window. The initial database sources above describe preliminary provenance. The CSV supplies the subsequent independent outcome check. The harness asserts agreement, unique strategy-window rows, and the fee-inclusive accounting identity.

Of 40 windows, 19 had `SUBMIT_TAKER` events (47.5% participation at submission), with 27 attempts. Twelve windows had one accepted and filled order each (30.0% filled participation, 63.2% conversion of submitted windows). Fifteen attempts were rejected across nine windows, including two windows that eventually filled. Seven submitted windows ended with rejection only. Twenty-one windows had no submit. Attempt rejection rate was 55.6%, while 44.4% of attempts filled. The recorded rejection reason for every rejected attempt was `no orders found to match with FAK order. FAK orders are partially filled or killed if no match is found.` This demonstrates a matching/execution bottleneck after signal acceptance. The database contains no per-tick strategy blocked-reason counters, so the causes of the 21 no-submit windows remain unquantified. Source branches record `spot_stale`, `price_out_of_band`, `no_snapback_impulse`, `insufficient_ev`, `signal_confirming`, and other gates in `src/poly_mm/convex_reversal.py` around lines 773–942, but branch existence alone supplies no observed gate frequencies.

Recorded FILLED latency ranged 213–3863ms, averaging 612.6ms. ACCEPTED latency ranged 207–3849ms, averaging 605.8ms. Rejections ranged 194–749ms, averaging 356.1ms. These are recorded order-event latencies. They omit upstream feed and signal computation delay.

| Fingerprint | Settled windows | Filled windows | W/L | Net USD | Fee-inclusive cost | Fees |
|---|---:|---:|---:|---:|---:|---:|
| `52f4800c129c` | 17 | 3 | 2/1 | +7.564850 | 5.222250 | 0.182250 |
| `86120e3f3733` | 23 | 9 | 6/3 | +16.537135 | 20.918250 | 0.638250 |

| UTC fill time on Dec 9 | Fingerprint | Price | Seconds after opening |
|---|---|---:|---:|
| 02:50:52.669 | `52f4800c129c` | 0.30 | 352.669 |
| 04:57:21.517 | `52f4800c129c` | 0.18 | 741.517 |
| 06:04:33.275 | `52f4800c129c` | 0.31 | 273.275 |
| 07:23:03.216 | `86120e3f3733` | 0.34 | 483.216 |
| 07:39:37.953 | `86120e3f3733` | 0.37 | 577.953 |
| 08:19:11.720 | `86120e3f3733` | 0.38 | 251.720 |
| 09:36:33.985 | `86120e3f3733` | 0.47 | 393.985 |
| 10:39:27.012 | `86120e3f3733` | 0.24 | 567.012 |
| 10:57:31.409 | `86120e3f3733` | 0.42 | 751.409 |
| 11:12:02.528 | `86120e3f3733` | 0.31 | 722.528 |
| 11:21:07.490 | `86120e3f3733` | 0.32 | 367.490 |
| 11:33:00.813 | `86120e3f3733` | 0.39 | 180.813 |

The 0.47 fill belongs to the later observed fingerprint `86120e3f3733`. For condition `0x011dea683b49f263036e87a3764377d5c5000000000000000000000000000000`, SUBMIT_TAKER at 09:36:33.427 UTC recorded Down ask 0.43 and limit 0.47. ACCEPTED at 09:36:33.973 and FILLED at 09:36:33.984 recorded Down ask 0.47. Current local source gates the trigger ask within 0.18–0.45 at line 883, then permits an EV-preserving capped limit up to `entry_max_price + taker_slip_cap` at lines 948–972. Current local config specifies slip cap 0.04. The observed 0.43 trigger ask plus 0.04 cap explains the 0.47 fill. The snapshot includes fingerprint values and order evidence, while exact deployed source/config contents for each hash require the deployment archive.

Reproduce the audit with `uv run python scripts/research_15m_entry_remote_snapshot.py`. The harness opens SQLite explicitly with `mode=ro`. The coordinator owns the newer-tape Pure 240/360 replay.
