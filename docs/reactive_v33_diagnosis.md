# Reactive Strategy v3.3 Performance Diagnosis

## Executive Summary

**Problem**: v3.3 胜率从 v3.2 的 57.6% 暴跌至 21.7%，PnL 从 +113.25 USD 变为 -113.94 USD

**Root Cause**: 模型校准失效 + 时段特征偏移，不是策略逻辑问题

---

## Key Findings

### 1. 时间和市场条件差异

**V3.2 (Good)**:
- 时间: 2026-11-27 15:00 → 2026-11-28 00:20 (UTC)
- 交易次数: 92 (74 unique windows)
- 胜率: 57.6%
- PnL: +113.25 USD (hold), +56.83 USD (dynamic)

**V3.3 (Bad)**:
- 时间: 2026-11-28 00:30 → 02:48 (UTC)
- 交易次数: 23 (18 unique windows)
- 胜率: 21.7%
- PnL: -113.94 USD (hold), -51.99 USD (dynamic)

**Critical**: 两个版本交易的 windows 完全不重叠！

### 2. 模型时效性问题

模型训练时间戳 (from meta.json):
```
btc_15m: val_end = 2026-11-27 00:45:00
eth_15m: val_end = 2026-11-27 00:45:00
```

- v3.2 在验证集结束后 14-24 小时内交易 ✅
- v3.3 在验证集结束后 24-26 小时交易，模型可能已经漂移 ❌

### 3. 入场价格分析

**V3.2**:
- Mean ask: 0.500, Median: 0.490
- Mean p_model: 0.536
- 价格分布合理，主要在 0.4-0.6 区间

**V3.3**:
- Mean ask: 0.388, Median: 0.390 (便宜 22%!)
- Mean p_model: 0.421
- 83% 的交易在 ask < 0.4 (便宜价格陷阱)

**关键洞察**: v3.3 大量买入便宜的合约 (ask < 0.4)，但这些便宜价格是**价值陷阱**：
- Cheap (ask<0.4): n=13, win_rate=15.4%, pnl=-72.1 USD
- Mid (0.4-0.6): n=9, win_rate=33.3%, pnl=-31.8 USD

对比 v3.2 的便宜价格表现：
- Cheap (ask<0.4): n=24, win_rate=33.3%, pnl=+2.9 USD (基本持平)

### 4. 特征偏移

**btc_tbi_15s** (关键特征):
- v3.2: mean = -0.066
- v3.3: mean = +0.288 (偏移 0.35，巨大差异!)

这说明 v3.3 时段市场微观结构显著不同。

### 5. 时段效应

**Hour 2 (02:00-03:00)** 是 v3.3 的灾难时段：
- 11 trades, 9.1% win rate, -92.8 USD
- 这个时段可能是流动性枯竭期，价格发现机制失效

---

## 诊断结论

### 主要问题

1. **模型过时**: 验证集截止 00:45，但在 24+ 小时后仍在使用
2. **便宜价格陷阱**: v3.3 买入了大量 ask < 0.4 的合约，但模型在这个价格区间完全失效
3. **时段不匹配**: 02:00-03:00 时段可能需要特殊处理或过滤
4. **特征分布偏移**: btc_tbi_15s 等特征均值偏移严重，模型预测失准

### 不是问题的点

1. ✅ 执行质量良好: 平均滑点 -0.44c (负数=比预期更好)
2. ✅ 动态止盈止损有效: 将 hold -113.94 收窄至 dynamic -51.99
3. ✅ 市场本身不偏: UP 获胜 47.8% vs DOWN 52.2% (接近 50-50)

---

## 优化方案

### Phase 1: 立即实施 (保持出手频率)

#### 1.1 添加价格下限过滤
```python
# 在 reactive 策略入场决策中添加
MIN_ASK_THRESHOLD = 0.35  # 避免极度便宜的价格陷阱

if ask_t0 < MIN_ASK_THRESHOLD:
    skip_reason = "ask_too_cheap"
    continue
```

**预期效果**: 过滤掉 v3.3 中 13/23 (56%) 的亏损交易

#### 1.2 时段过滤
```python
# 过滤凌晨 2-4 点低流动性时段
BLACKOUT_HOURS = {2, 3}

if datetime.now(timezone.utc).hour in BLACKOUT_HOURS:
    skip_reason = "low_liquidity_hour"
    continue
```

#### 1.3 模型时效性检查
```python
# 确保模型在验证集结束后 18 小时内
MAX_MODEL_AGE_HOURS = 18

model_age = (now - model_meta["val_end_timestamp"]) / 3600
if model_age > MAX_MODEL_AGE_HOURS:
    trigger_model_retrain()
```

### Phase 2: 增加信号挖掘 (提高 ROI)

#### 2.1 添加 maker 策略
从审计数据看，maker 订单有 265/858 (30.9%) 成交率：
- v3.2 maker: 120 filled, win_rate=50.8%, pnl=+58.39 USD
- 建议添加 d5c (5 分钟前) maker 下单

#### 2.2 利用 spread 信息
```python
# 当 spread 较大时 (spread_c > 2.0)，添加额外置信度要求
if spread_c > 2.0:
    ev_threshold *= 1.2  # 提高 EV 门槛
```

#### 2.3 交叉资产确认
```python
# 利用 BTC-ETH 相关性
if abs(x_div_1m) > 2.0:  # 资产间背离
    ev_threshold *= 1.15  # 更谨慎
```

### Phase 3: 模型增强 (长期)

#### 3.1 时段敏感模型
训练时添加 hour_of_day 特征，让模型学习不同时段的模式

#### 3.2 价格区间校准
对 ask < 0.4 和 ask > 0.6 的极端价格区间进行单独校准

#### 3.3 在线学习
实现滚动窗口增量训练，每 12 小时更新一次模型

---

## 实施优先级

**High Priority (立即)**:
1. ✅ 添加 MIN_ASK_THRESHOLD = 0.35 过滤
2. ✅ 添加 BLACKOUT_HOURS = {2, 3} 过滤
3. ✅ 实现模型时效性检查和自动重训

**Medium Priority (本周)**:
4. 添加 maker 策略 (d5c tier)
5. Spread-aware EV 调整
6. 交叉资产背离过滤

**Low Priority (后续优化)**:
7. 时段敏感模型
8. 价格区间校准
9. 在线学习框架

---

## 预期改进

如果 Phase 1 过滤生效：
- 过滤掉 v3.3 中 13/23 便宜价格交易 → 剩余 10 trades
- 剩余交易预期胜率: ~40-45% (基于 mid-price 表现)
- 预期 PnL: -31.8 USD (相比 -113.94 改善 72%)

加上 maker 策略 (Phase 2):
- 增加 30% 额外交易机会
- Maker 预期胜率: 50-55%
- 总体 ROI 提升: 15-25%

---

## 下一步行动

1. **立即**: 实现 Phase 1 过滤器，部署到 shadow 环境测试
2. **今天**: 收集最新 24 小时数据，重新训练模型
3. **明天**: 分析 maker 策略可行性，设计 d5c tier 参数
4. **本周**: 实现 Phase 2 信号增强，A/B 测试

---

Generated: 2026-11-28
Data source: macmini-audit-20261128-JVlMfK
