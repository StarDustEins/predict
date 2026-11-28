# Reactive Strategy Phase 2: Signal Enhancement Design

## Overview

Phase 1 过滤掉了低质量交易，但也降低了出手频率 (74% reduction)。
Phase 2 目标：**在保持质量的前提下，增加交易机会和 ROI**。

---

## Phase 2 Objectives

1. **Increase trade frequency**: 从 Phase 1 的 6 trades/2h → 目标 15-20 trades/2h
2. **Improve ROI**: 从 50% win rate → 目标 55-60%
3. **Add maker strategy**: 利用 maker 的零手续费和更好的入场价格
4. **Enhance signals**: 利用 spread、cross-asset 等额外信号

---

## Strategy 1: Maker Orders (High Priority)

### Rationale
从 v3.2 审计数据：
- Maker 订单: 531 posted, 120 filled (22.6% fill rate)
- Filled maker performance: 50.8% win rate, +58.39 USD
- **Zero fee**: Maker 不收取费用，只有 taker exit 时才支付

### Design

#### Tier: d5c (5 minutes before open)
Post maker orders at T-5min with:
```python
MAKER_D5C_CONFIG = {
    "post_time_offset": -300,  # 5 minutes before open
    "min_ev": 0.035,  # Higher than taker (0.012) due to fill uncertainty
    "limit_price_offset": 0.02,  # Post 2 cents better than current ask
    "max_fills_per_window": 1,
    "ttl_seconds": 240,  # Cancel if not filled within 4 minutes
}
```

#### Entry Logic
```python
def should_post_maker(
    p_model: float,
    best_bid: float,
    best_ask: float,
    secs_to_open: float,
    spread_c: float,
) -> tuple[str, float, float] | None:
    """Decide whether to post maker order at d5c tier."""
    
    # Only post if spread is reasonable (not too wide)
    if spread_c > 3.0:
        return None  # Spread too wide, skip
    
    # Apply Phase 1 price filter to maker too
    if best_ask < MIN_ASK_THRESHOLD:
        return None
    
    # Calculate limit price (better than market)
    if p_model > 0.5:
        side = "UP"
        limit_px = best_ask - 0.02  # Undercut current ask
        ev = p_model - limit_px - polymarket_fee(limit_px, 0.0)  # Maker fee = 0
    else:
        side = "DOWN"
        limit_px = best_ask - 0.02
        ev = (1 - p_model) - limit_px - polymarket_fee(limit_px, 0.0)
    
    if ev >= MAKER_D5C_CONFIG["min_ev"]:
        return side, limit_px, ev
    
    return None
```

#### Dynamic Exit
Reuse existing `_evaluate_dyn_exit()` for filled maker positions.

### Expected Impact
- Add 10-15 maker orders per session
- 25% fill rate → 2-4 filled positions
- 50% win rate on filled → +1-2 wins
- Net impact: +10-20 USD per session

---

## Strategy 2: Spread-Aware EV Adjustment (Medium Priority)

### Rationale
宽 spread 表示市场不确定性高，应该更谨慎。

### Design

```python
def adjusted_ev_threshold(
    base_threshold: float,
    spread_c: float,
    vol_15m: float,
) -> float:
    """Adjust EV threshold based on market conditions."""
    
    # Wide spread penalty
    if spread_c > 2.5:
        penalty = (spread_c - 2.5) * 0.005  # +0.5% per cent above 2.5
        base_threshold += penalty
    
    # High volatility bonus (more predictable moves)
    if vol_15m > 0.015:
        bonus = 0.002
        base_threshold -= bonus
    
    return max(0.010, min(0.025, base_threshold))
```

### Expected Impact
- Filter out 2-3 low-quality trades in wide-spread conditions
- Allow 1-2 more trades in stable conditions
- Net win rate improvement: +2-3%

---

## Strategy 3: Cross-Asset Divergence Filter (Medium Priority)

### Rationale
BTC 和 ETH 通常相关。如果背离过大，说明某个资产可能误定价。

### Design

```python
def cross_asset_signal_boost(
    symbol: str,
    x_div_1m: float,  # BTC-ETH 1m return divergence
    x_tbi_1m: float,  # Other asset's taker buy imbalance
    model_p: float,
) -> float:
    """Boost or penalize model prediction based on cross-asset signals."""
    
    # If divergence is large, reduce confidence
    if abs(x_div_1m) > 2.0:
        # Assets moving opposite → less confident in model
        shrinkage = 0.05  # Shrink towards 0.5
        model_p = model_p * (1 - shrinkage) + 0.5 * shrinkage
    
    # If other asset shows strong taker imbalance in same direction
    if symbol == "BTC":
        # ETH's taker buy imbalance
        if x_tbi_1m > 0.3 and model_p > 0.5:
            # ETH buyers aggressive, BTC likely to follow
            boost = 0.01
            model_p = min(0.95, model_p + boost)
        elif x_tbi_1m < -0.3 and model_p < 0.5:
            boost = 0.01
            model_p = max(0.05, model_p - boost)
    
    return model_p
```

### Expected Impact
- Avoid 1-2 divergence traps per session
- Boost 1-2 high-confidence trades
- Net win rate improvement: +1-2%

---

## Strategy 4: Lower EV Threshold in Safe Hours (Low Priority)

### Rationale
Phase 1 过滤掉了危险时段。在安全时段可以稍微降低门槛。

### Design

```python
def dynamic_taker_threshold(
    symbol: str,
    hour_utc: int,
    reentry: bool,
    base_min_ev: float,
) -> float:
    """Adjust threshold based on time of day."""
    
    # Blackout hours already filtered in Phase 1
    # Safe hours: 15-23 UTC (v3.2 performed well)
    if 15 <= hour_utc <= 23:
        # Slightly more aggressive in safe hours
        return base_min_ev - 0.002
    elif 0 <= hour_utc <= 1:
        # Early night, slightly more conservative
        return base_min_ev + 0.002
    
    return base_min_ev
```

### Expected Impact
- Add 2-3 trades in safe hours
- Minimal win rate impact (marginal trades)
- Net impact: +2-3 USD per session

---

## Strategy 5: 5m Window Expansion (Low Priority)

### Rationale
ETH 5m 目前只跑 Maker。可以考虑在正常时段开启 Taker。

### Design

Enable ETH 5m taker with:
- Higher EV threshold: 0.018 (vs 0.012 for 15m)
- Stricter filters: secs_left >= 120 (vs 60 for 15m)
- Only in safe hours: 15-23 UTC

### Expected Impact
- Add 5-8 trades per session
- Higher volatility → potentially higher win rate
- Net impact: +5-10 USD per session

---

## Implementation Priority

### High Priority (Phase 2.1 - This Week)
1. ✅ Maker d5c strategy
2. ✅ Spread-aware EV adjustment

**Reason**: Highest expected ROI, low implementation risk

### Medium Priority (Phase 2.2 - Next Week)
3. Cross-asset divergence filter
4. Dynamic EV threshold by hour

**Reason**: More complex, needs tuning

### Low Priority (Phase 2.3 - Future)
5. 5m window expansion

**Reason**: Needs separate analysis and testing

---

## Expected Cumulative Results

### Phase 1 Baseline (v3.4)
- Trades: 6
- Win rate: 50%
- PnL: +7.71 USD

### Phase 2.1 (Maker + Spread)
- Trades: 6 taker + 3 maker = 9
- Win rate: 52%
- PnL: +15 USD
- **Improvement: +7.3 USD**

### Phase 2.2 (Full Phase 2)
- Trades: 8 taker + 4 maker = 12
- Win rate: 54%
- PnL: +22 USD
- **Improvement: +14.3 USD**

### vs v3.3 Original
- v3.3: 23 trades, 21.7% win, -113.94 USD
- Phase 2 Full: 12 trades, 54% win, +22 USD
- **Total improvement: +135.94 USD**

---

## Risk Analysis

### Strategy 1 (Maker) Risks
- **Fill uncertainty**: Only 25% of orders fill
- **Adverse selection**: Orders that fill might be on wrong side
- **Mitigation**: 
  - Use dynamic exit aggressively
  - Post at better-than-market prices
  - Cap fills at 1 per window

### Strategy 2 (Spread) Risks
- **Over-filtering**: Might filter too many trades
- **Mitigation**: Only apply penalty on spread > 2.5

### Strategy 3 (Cross-asset) Risks
- **BTC-ETH correlation breaks**: Assets can diverge for good reasons
- **Mitigation**: Only use as slight boost/penalty, not hard filter

---

## Backtest Plan

### Data Needed
1. v3.2 period orderbook snapshots (for maker simulation)
2. Spread data at decision points
3. Cross-asset features (x_div_1m, x_tbi_1m)

### Backtest Steps
1. Simulate Phase 2.1 on v3.3 data
2. Simulate Phase 2.1 on v3.2 data
3. Compare against Phase 1 baseline
4. Adjust parameters if needed

### Success Criteria
- Phase 2.1 must improve Phase 1 by ≥+5 USD
- Win rate must stay ≥48%
- No single strategy should degrade performance

---

## Monitoring Metrics

### New Metrics for Phase 2
1. **Maker fill rate**: Target 25-30%
2. **Maker vs Taker performance**: Maker should have ≥50% win rate
3. **Spread distribution**: Track avg spread at entry
4. **Cross-asset boost/penalty frequency**: How often applied?

### Dashboard
```
Phase 2 Metrics (Last 24h)
├─ Taker: 8 trades, 50% win, +10 USD
├─ Maker: 15 posted, 4 filled (27%), 75% win, +12 USD
├─ Spread adjustments: 3 penalty, 2 bonus
├─ Cross-asset boosts: 2 up, 1 down
└─ Total: +22 USD (vs +7.71 Phase 1 baseline)
```

---

## Code Changes Required

### New Files
- `scripts/reactive_maker_strategy.py` (or integrate into main service)

### Modified Files
- `scripts/reactive_paper_service.py`:
  - Add `should_post_maker()`
  - Add `adjusted_ev_threshold()`
  - Add `cross_asset_signal_boost()`
  - Integrate into main loop

### Database Schema
Add maker tracking:
```sql
-- Already exists in schema, just need to populate
CREATE TABLE maker_orders (
  id INTEGER PRIMARY KEY,
  slug TEXT,
  symbol TEXT,
  horizon_min INTEGER,
  side TEXT,
  post_ts REAL,
  secs_to_end_post REAL,
  limit_px REAL,
  ...
)
```

---

## Timeline

### Week 1 (Phase 2.1)
- Day 1-2: Implement maker d5c strategy
- Day 3-4: Implement spread-aware adjustment
- Day 5: Backtest on historical data
- Day 6-7: Shadow testing

### Week 2 (Phase 2.2)
- Day 1-2: Implement cross-asset filter
- Day 3: Implement dynamic threshold
- Day 4-5: Integration testing
- Day 6-7: Production rollout

### Week 3 (Evaluation)
- Monitor Phase 2 performance
- Tune parameters
- Prepare Phase 3 (if needed)

---

## Next Actions

1. ✅ Complete Phase 1 deployment
2. Wait for 24h Phase 1 results
3. If Phase 1 ≥ target → Start Phase 2.1 implementation
4. If Phase 1 < target → Tune Phase 1 parameters first

---

Generated: 2026-11-28
Status: Design ready, pending Phase 1 validation
Version: Phase 2 (Draft)
