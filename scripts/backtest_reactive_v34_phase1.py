#!/usr/bin/env python3
"""Backtest Phase 1 optimization on v3.3 historical data.

Simulates what would have happened if MIN_ASK_THRESHOLD=0.35 and BLACKOUT_HOURS={2,3}
filters were applied during the v3.3 period (2026-11-28 00:30-02:48).
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path

# Phase 1 parameters
MIN_ASK_THRESHOLD = 0.35
BLACKOUT_HOURS_UTC = {2, 3}

def analyze_phase1_impact():
    """Analyze how Phase 1 filters would have changed v3.3 performance."""

    db_path = Path("data/research/macmini-audit-20261128-JVlMfK/reactive.sqlite3")
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return

    db = sqlite3.connect(db_path)

    # Load v3.3 trades
    taker = pd.read_sql(
        "SELECT * FROM taker_trades WHERE settled=1 AND run_tag='v3.3'",
        db
    )

    if len(taker) == 0:
        print("No v3.3 trades found")
        db.close()
        return

    taker['ts'] = pd.to_datetime(taker['trigger_ts'], unit='s')
    taker['hour_utc'] = taker['ts'].dt.hour
    taker['won'] = ((taker['side']=='UP') & (taker['up_won']==1)) | \
                   ((taker['side']=='DOWN') & (taker['up_won']==0))

    print("=" * 80)
    print("PHASE 1 OPTIMIZATION BACKTEST: V3.3 HISTORICAL DATA")
    print("=" * 80)
    print()

    # Original v3.3 performance
    print("BASELINE (v3.3 without filters):")
    print(f"  Total trades: {len(taker)}")
    print(f"  Win rate: {taker['won'].mean():.3f}")
    print(f"  Hold PnL: {taker['hold_pnl_usd'].sum():.2f} USD")
    print(f"  Dynamic PnL: {taker['exit_pnl_usd'].fillna(taker['hold_pnl_usd']).sum():.2f} USD")
    print()

    # Apply MIN_ASK_THRESHOLD filter
    cheap_filter = taker['ask_t0'] < MIN_ASK_THRESHOLD
    filtered_cheap = taker[cheap_filter]
    kept_after_price = taker[~cheap_filter]

    print(f"FILTER 1: MIN_ASK_THRESHOLD = {MIN_ASK_THRESHOLD}")
    print(f"  Filtered out: {len(filtered_cheap)} trades ({len(filtered_cheap)/len(taker)*100:.1f}%)")
    if len(filtered_cheap) > 0:
        print(f"    Filtered win rate: {filtered_cheap['won'].mean():.3f}")
        print(f"    Filtered hold PnL: {filtered_cheap['hold_pnl_usd'].sum():.2f} USD")
        print(f"    Avg ask: {filtered_cheap['ask_t0'].mean():.3f}")
    print(f"  Remaining: {len(kept_after_price)} trades")
    if len(kept_after_price) > 0:
        print(f"    Win rate: {kept_after_price['won'].mean():.3f}")
        print(f"    Hold PnL: {kept_after_price['hold_pnl_usd'].sum():.2f} USD")
    print()

    # Apply BLACKOUT_HOURS filter
    blackout_filter = kept_after_price['hour_utc'].isin(BLACKOUT_HOURS_UTC)
    filtered_blackout = kept_after_price[blackout_filter]
    kept_final = kept_after_price[~blackout_filter]

    print(f"FILTER 2: BLACKOUT_HOURS = {BLACKOUT_HOURS_UTC}")
    print(f"  Filtered out: {len(filtered_blackout)} additional trades")
    if len(filtered_blackout) > 0:
        print(f"    Filtered win rate: {filtered_blackout['won'].mean():.3f}")
        print(f"    Filtered hold PnL: {filtered_blackout['hold_pnl_usd'].sum():.2f} USD")
        print(f"    Hours: {sorted(filtered_blackout['hour_utc'].unique())}")
    print(f"  Final remaining: {len(kept_final)} trades")
    print()

    # Final performance after both filters
    print("=" * 80)
    print("FINAL PERFORMANCE (v3.4 with Phase 1 filters):")
    print("=" * 80)
    if len(kept_final) > 0:
        final_dyn_pnl = kept_final['exit_pnl_usd'].fillna(kept_final['hold_pnl_usd']).sum()
        print(f"  Trades: {len(kept_final)} (from {len(taker)}, filtered {len(taker)-len(kept_final)})")
        print(f"  Win rate: {kept_final['won'].mean():.3f}")
        print(f"  Hold PnL: {kept_final['hold_pnl_usd'].sum():.2f} USD")
        print(f"  Dynamic PnL: {final_dyn_pnl:.2f} USD")
        print()
        print("IMPROVEMENT:")
        orig_hold = taker['hold_pnl_usd'].sum()
        orig_dyn = taker['exit_pnl_usd'].fillna(taker['hold_pnl_usd']).sum()
        new_hold = kept_final['hold_pnl_usd'].sum()
        print(f"  Hold PnL: {orig_hold:.2f} → {new_hold:.2f} USD ({new_hold - orig_hold:+.2f})")
        print(f"  Dynamic PnL: {orig_dyn:.2f} → {final_dyn_pnl:.2f} USD ({final_dyn_pnl - orig_dyn:+.2f})")
        print(f"  Win rate: {taker['won'].mean():.3f} → {kept_final['won'].mean():.3f} ({kept_final['won'].mean() - taker['won'].mean():+.3f})")
        print(f"  Trade count reduction: {len(taker)} → {len(kept_final)} ({-(len(taker)-len(kept_final))})")
    else:
        print("  WARNING: All trades filtered out!")
    print()

    # Breakdown by symbol
    print("BREAKDOWN BY SYMBOL:")
    for sym in ['BTC', 'ETH']:
        orig_sym = taker[taker['symbol']==sym]
        kept_sym = kept_final[kept_final['symbol']==sym] if len(kept_final)>0 else pd.DataFrame()

        print(f"  {sym}:")
        print(f"    Original: n={len(orig_sym)}, win={orig_sym['won'].mean():.3f}, pnl={orig_sym['hold_pnl_usd'].sum():.1f}")
        if len(kept_sym) > 0:
            print(f"    After filters: n={len(kept_sym)}, win={kept_sym['won'].mean():.3f}, pnl={kept_sym['hold_pnl_usd'].sum():.1f}")
        else:
            print(f"    After filters: n=0 (all filtered)")
    print()

    # Total filtered breakdown
    total_filtered = len(taker) - len(kept_final)
    total_filtered_pnl = taker['hold_pnl_usd'].sum() - (kept_final['hold_pnl_usd'].sum() if len(kept_final)>0 else 0)
    print(f"TOTAL FILTERED: {total_filtered} trades, PnL impact: {-total_filtered_pnl:+.2f} USD")
    print()

    db.close()


if __name__ == "__main__":
    analyze_phase1_impact()
