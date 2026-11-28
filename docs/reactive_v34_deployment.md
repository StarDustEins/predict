# Reactive v3.4 Phase 1 - Quick Deployment Guide

## Overview
Phase 1 optimization adds 3 filters to improve trade quality:
1. `MIN_ASK_THRESHOLD = 0.35` - Filter cheap price traps
2. `BLACKOUT_HOURS_UTC = {2, 3}` - Avoid low-liquidity hours
3. `MAX_MODEL_AGE_HOURS = 18` - Warn on stale models

**Backtest result**: -113.94 USD → +7.71 USD on v3.3 data

---

## Pre-deployment Checklist

### 1. Verify Code Changes
```bash
cd /Users/elysioneins/orca/workspaces/predict/predict
grep "RUN_TAG = \"v3.4\"" scripts/reactive_paper_service.py
grep "MIN_ASK_THRESHOLD = 0.35" scripts/reactive_paper_service.py
grep "BLACKOUT_HOURS_UTC = {2, 3}" scripts/reactive_paper_service.py
```

### 2. Run Syntax Check
```bash
python3 -c "import ast; ast.parse(open('scripts/reactive_paper_service.py').read()); print('✓ Syntax OK')"
```

### 3. Run Backtest
```bash
uv run python scripts/backtest_reactive_v34_phase1.py
```
Expected: "Hold PnL: -113.94 → 7.71 USD (+121.65)"

### 4. Check Model Freshness
```bash
uv run python -c "
from pathlib import Path
import json
from datetime import datetime, UTC

for f in Path('data/reactive_models').glob('*_meta.json'):
    meta = json.loads(f.read_text())
    val_end = datetime.fromisoformat(meta['val_end'].replace('+00:00', '+00:00'))
    age_h = (datetime.now(UTC) - val_end).total_seconds() / 3600
    status = '⚠️ STALE' if age_h > 18 else '✓ Fresh'
    print(f'{status} {f.stem}: {age_h:.1f}h old')
"
```

---

## Deployment Options

### Option A: Shadow Mode (Recommended First)
Run v3.4 in read-only mode alongside production:

```bash
# On macmini or deployment machine
cd /Users/elysioneins/orca/workspaces/predict/predict

# Copy current reactive DB to shadow
cp data/live_archive/latest/live/reactive.sqlite3 data/live_archive/latest/live/reactive_v34_shadow.sqlite3

# Run v3.4 in shadow mode (modify script to use shadow DB)
uv run python scripts/reactive_paper_service.py \
  --model-dir data/reactive_models \
  --db-path data/live_archive/latest/live/reactive_v34_shadow.sqlite3 \
  --stake-usd 10.0 \
  --taker-min-ev 0.012 \
  --telegram
```

**Shadow monitoring**: After 24h, compare v3.4 shadow trades vs v3.3 production

### Option B: Direct Deployment
Deploy v3.4 as new production version:

```bash
# Stop current service
pkill -f reactive_paper_service

# Backup current DB
cp data/live_archive/latest/live/reactive.sqlite3 \
   data/live_archive/latest/live/reactive_v33_backup_$(date +%Y%m%d_%H%M%S).sqlite3

# Start v3.4
uv run python scripts/reactive_paper_service.py \
  --model-dir data/reactive_models \
  --db-path data/live_archive/latest/live/reactive.sqlite3 \
  --stake-usd 10.0 \
  --taker-min-ev 0.012 \
  --telegram \
  > logs/reactive_v34_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# Save PID
echo $! > /tmp/reactive_v34.pid
```

---

## Monitoring

### Key Metrics to Watch

1. **Trade count**: Should be ~74% lower than v3.3
2. **Win rate**: Target ≥40% (vs 21.7% in v3.3)
3. **Avg trade PnL**: Target ≥+1 USD
4. **Filtered trades**: Check logs for "blackout" and "ask_too_cheap" reasons

### Monitor Commands

```bash
# Check if service is running
ps aux | grep reactive_paper_service

# Tail logs
tail -f logs/reactive_v34_*.log

# Check recent trades
sqlite3 data/live_archive/latest/live/reactive.sqlite3 \
  "SELECT symbol, side, trigger_ts, ask_t0, run_tag FROM taker_trades ORDER BY id DESC LIMIT 10"

# Count trades by run_tag
sqlite3 data/live_archive/latest/live/reactive.sqlite3 \
  "SELECT run_tag, COUNT(*) FROM taker_trades GROUP BY run_tag"
```

### Telegram Alerts
Service should send:
- Trade entries: "BTC 15m 买入 UP @0.45"
- Model staleness warnings: "Model BTC 15m is stale: age=24.3h"
- Filter notifications: Optional (can add if needed)

---

## Rollback Procedure

If v3.4 underperforms, rollback to v3.3:

```bash
# 1. Stop v3.4 service
kill $(cat /tmp/reactive_v34.pid)

# 2. Edit reactive_paper_service.py
sed -i.bak 's/RUN_TAG = "v3.4"/RUN_TAG = "v3.3"/' scripts/reactive_paper_service.py
sed -i.bak 's/MIN_ASK_THRESHOLD = 0.35/MIN_ASK_THRESHOLD = 0.25/' scripts/reactive_paper_service.py
sed -i.bak 's/BLACKOUT_HOURS_UTC = {2, 3}/BLACKOUT_HOURS_UTC = set()/' scripts/reactive_paper_service.py

# 3. Restart with v3.3 parameters
uv run python scripts/reactive_paper_service.py \
  --model-dir data/reactive_models \
  --db-path data/live_archive/latest/live/reactive.sqlite3 \
  --stake-usd 10.0 \
  --taker-min-ev 0.012 \
  --telegram \
  > logs/reactive_v33_rollback_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

---

## Model Retraining (Recommended)

Current models are trained up to 2026-11-27 00:45. Retrain to include latest data:

```bash
# Check current data freshness
ls -lh data/*_1m.parquet

# Update Binance data (if needed)
# [Add data collection command here]

# Retrain all models
uv run python scripts/train_reactive_models.py \
  --train-days 540 \
  --val-ratio 0.15 \
  --output data/reactive_models/ \
  --verbose

# Backup old models
mkdir -p data/models_archive/reactive_v33_$(date +%Y%m%d)
cp data/reactive_models/*.{txt,json} data/models_archive/reactive_v33_$(date +%Y%m%d)/

# Verify new models loaded
grep "val_end" data/reactive_models/*_meta.json
```

---

## Success Criteria (First 24h)

### Minimum Acceptable Performance
- Win rate ≥ 35%
- PnL ≥ 0 USD (break-even)
- No unexpected errors in logs

### Target Performance
- Win rate ≥ 40%
- PnL ≥ +5 USD/day
- 5-10 trades/day (vs 23 in original v3.3 period)

### Red Flags (Trigger Rollback)
- Win rate < 25% after 10+ trades
- PnL < -20 USD
- Service crashes or repeated errors
- Zero trades (all filtered - too aggressive)

---

## Post-Deployment Analysis

After 24h, run analysis:

```bash
# Generate report
uv run python scripts/reactive_report.py \
  --db-path data/live_archive/latest/live/reactive.sqlite3 \
  --run-tag v3.4

# Compare v3.3 vs v3.4
sqlite3 data/live_archive/latest/live/reactive.sqlite3 <<EOF
SELECT 
  run_tag,
  COUNT(*) as n,
  AVG(CASE WHEN (side='UP' AND up_won=1) OR (side='DOWN' AND up_won=0) THEN 1.0 ELSE 0.0 END) as win_rate,
  SUM(hold_pnl_usd) as hold_pnl,
  AVG(ask_t0) as avg_ask
FROM taker_trades
WHERE settled=1
GROUP BY run_tag;
EOF
```

---

## Phase 2 Preparation

If Phase 1 succeeds, prepare Phase 2 (Maker strategy):

1. **Analyze maker opportunities**:
   - Check v3.2 maker performance from audit data
   - Identify optimal d5c tier parameters
   
2. **Design spread-aware EV adjustment**:
   - When spread_c > 2.0, increase EV threshold
   
3. **Implement cross-asset divergence filter**:
   - Use `x_div_1m` and `x_tbi_1m` features

---

## Questions & Support

**Common Issues**:

Q: Service shows "Model stale" warning?
A: This is expected if models are >18h old. Retrain with `train_reactive_models.py`

Q: No trades for several hours?
A: Check if currently in BLACKOUT_HOURS {2,3} UTC. Also check market conditions.

Q: All trades filtered by MIN_ASK_THRESHOLD?
A: This suggests market is very one-sided. Monitor if this persists.

**Contact**: 
- Check logs first
- Review docs/reactive_v34_phase1_results.md
- Telegram: reactive-strategy channel

---

## Checklist

- [ ] Code changes verified
- [ ] Syntax check passed
- [ ] Backtest completed (+121 USD improvement)
- [ ] Model freshness checked
- [ ] Deployment method chosen (Shadow/Direct)
- [ ] Monitoring setup ready
- [ ] Rollback procedure understood
- [ ] Team notified via Telegram
- [ ] Success criteria defined

---

Generated: 2026-11-28
Version: v3.4 Phase 1
Status: Ready for deployment
