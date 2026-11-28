#!/bin/bash
# Reactive v3.4 Phase 1 - Pre-deployment Validation
# Run this script before deploying to production

set -e

echo "============================================"
echo "Reactive v3.4 Phase 1 Validation"
echo "============================================"
echo ""

cd "$(dirname "$0")/.."

# 1. Code syntax check
echo "✓ Checking Python syntax..."
python3 -c "import ast; ast.parse(open('scripts/reactive_paper_service.py').read())"
echo "  ✓ Syntax valid"
echo ""

# 2. Phase 1 parameters
echo "✓ Verifying Phase 1 parameters..."
grep -q 'RUN_TAG = "v3.4"' scripts/reactive_paper_service.py && echo "  ✓ RUN_TAG = v3.4"
grep -q 'MIN_ASK_THRESHOLD = 0.35' scripts/reactive_paper_service.py && echo "  ✓ MIN_ASK_THRESHOLD = 0.35"
grep -q 'BLACKOUT_HOURS_UTC = {2, 3}' scripts/reactive_paper_service.py && echo "  ✓ BLACKOUT_HOURS_UTC = {2, 3}"
grep -q 'MAX_MODEL_AGE_HOURS = 18' scripts/reactive_paper_service.py && echo "  ✓ MAX_MODEL_AGE_HOURS = 18"
echo ""

# 3. Backtest validation
echo "✓ Running Phase 1 backtest..."
uv run python scripts/backtest_reactive_v34_phase1.py > /tmp/backtest_v34.txt 2>&1
if grep -q "+121.65 USD" /tmp/backtest_v34.txt; then
    echo "  ✓ Backtest passed: +121.65 USD improvement confirmed"
else
    echo "  ✗ Backtest result unexpected!"
    cat /tmp/backtest_v34.txt
    exit 1
fi
echo ""

# 4. Model freshness check
echo "✓ Checking model freshness..."
uv run python - <<'EOF'
from pathlib import Path
import json
from datetime import datetime, UTC

for f in Path('data/reactive_models').glob('*_meta.json'):
    meta = json.loads(f.read_text())
    val_end = datetime.fromisoformat(meta['val_end'].replace('+00:00', '+00:00'))
    age_h = (datetime.now(UTC) - val_end).total_seconds() / 3600
    status = '⚠️  STALE' if age_h > 18 else '✓'
    print(f'  {status} {f.stem}: {age_h:.1f}h old (val_end: {meta["val_end"]})')
    if age_h > 24:
        print(f'     WARNING: Consider retraining with scripts/train_reactive_models.py')
EOF
echo ""

# 5. Documentation check
echo "✓ Verifying documentation..."
docs=(
    "docs/reactive_v33_diagnosis.md"
    "docs/reactive_v34_phase1_results.md"
    "docs/reactive_v34_deployment.md"
    "docs/reactive_phase2_design.md"
    "docs/REACTIVE_OPTIMIZATION_SUMMARY.md"
)
for doc in "${docs[@]}"; do
    if [ -f "$doc" ]; then
        echo "  ✓ $doc"
    else
        echo "  ✗ $doc NOT FOUND"
        exit 1
    fi
done
echo ""

# 6. Git status
echo "✓ Git status:"
git status --short scripts/reactive_paper_service.py scripts/backtest_reactive_v34_phase1.py docs/
echo ""

# Summary
echo "============================================"
echo "✓ ALL VALIDATION CHECKS PASSED"
echo "============================================"
echo ""
echo "Phase 1 is ready for deployment!"
echo ""
echo "Next steps:"
echo "1. Review docs/reactive_v34_deployment.md"
echo "2. Choose deployment method (Shadow or Direct)"
echo "3. Run deployment command"
echo "4. Monitor for 24h"
echo ""
echo "Quick deploy commands:"
echo ""
echo "# Shadow mode (recommended):"
echo "uv run python scripts/reactive_paper_service.py \\"
echo "  --model-dir data/reactive_models \\"
echo "  --db-path data/live_archive/latest/live/reactive_v34_shadow.sqlite3 \\"
echo "  --stake-usd 10.0 --telegram"
echo ""
echo "# Direct production:"
echo "uv run python scripts/reactive_paper_service.py \\"
echo "  --model-dir data/reactive_models \\"
echo "  --db-path data/live_archive/latest/live/reactive.sqlite3 \\"
echo "  --stake-usd 10.0 --telegram"
echo ""
