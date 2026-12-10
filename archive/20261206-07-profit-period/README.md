# 2026-12-06 ~ 12-07 直线盈利期策略代码快照

> 目的：找回 12.6 08:00 – 12.7 23:00 两段直线盈利期**当时实际运行的策略代码原貌**。
> 未做任何适配/重构，不兼容当前（12-10 之后）框架，仅供比对、回滚参考与研究。

## 盈利段认定（实盘 LIVE 逐窗结算数据，来源：gcp-eu6 `/var/lib/poly-mm/trades.db`）

| 段 | 时间（北京） | 策略 | 权益轨迹 | 形态 |
|---|---|---|---|---|
| 直线段 1 | 12.6 11:45 → 14:55 | BTC 5m Buy-Only MM（`btc_5m_compounding_ma_merge.json` 启动） | 0 → **+65.76 USDC** | 38 个 5 分钟窗口 89% 单调上行，接近直线 |
| 直线段 2 | 12.7 12:30 → 23:45 | BTC 15m 零 Binance Champion（`POLY-PURE-BTC15M`）为主，BTC 1h HAR-Merton+MR（`POLY-HAR-BTC60M`，15:00→19:00 +3.93→+18.13）叠加 | +2.94 → **+20.33 USDC** | 近 12 小时单调阶梯上行 |

- 12.6 14:55 达到峰值 +65.76 后，15:56 服务器发生一次热升级，曲线回落 —— 说明直线段 1 的代码**就是升级前那一版**。
- 12.7 09:37 起 `POLY-PURE-BTC15M` 上线（commit `89dcd08` "wire zero-Binance Champion BTC 15m/1h engine" 当晨部署）。

## 快照内容与出处

### `segment1_20261206-btc5m-buyonly/` —— 直线段 1 的原始部署代码
- **出处**：gcp-eu6 服务器 `/opt/poly-mm/backups/pre-mtf-sniper-20261206/`，即 12.6 11:45 生产部署、15:56 被替换前的现场备份（字节级原样，非 git 重建）。
- 当时 systemd 启动命令（见 `poly-mm.service.bak`）：
  `poly-mm live --config config/btc_5m_compounding_ma_merge.json --backend auto --db-path /var/lib/poly-mm/trades.db`
- 架构为**扁平模块**时代：`state_machine.py`（Buy-Only Favorite-Side MM 状态机）、`strategy.py`、`node.py`、`ma_regime.py`，共 15 个模块约 1.2 万行。尚无 `strategies/` 包、无 NautilusTrader 2.0 策略层级、无 PG 存储。
- 注意：git 中不存在与此完全等同的提交（deploy 走 rsync 工作区），**此快照是该代码唯一幸存副本**。

### `segment2_20261207-end-of-day/` —— 直线段 2 当日的全量代码
- **出处**：git 归档 `git archive 1b1e0e0`（12.7 21:00 最后一笔提交，即当日全部策略工作的累计状态）。
- 包含直线段 2 的引擎：`pure_mm.py`（零 Binance 纯订单簿买-only 状态机）、`har_mr_1h.py`（HAR-Parkinson + Merton + Pre-Open MR）、`mtf_trend.py`、`sniper_state_machine.py`、`twap_*.py`，及 12.7 运行时配置 `config/research/live_service_btc_hybrid_1h_har.json`、`live_service_btc_multi.json` 等。
- 局限：12.7 当天多次 rsync 热部署以工作区为准，工作区相对提交的未提交差异已不可考；但当日策略引擎均已在 12.7 内提交，重建保真度高。

## 数据缺口说明
- 用户所述窗口起点 12.6 08:00：gcp-eu6 实例 12.6 11:45 才创建（生产自 macmini 迁入），macmini 旧库仅幸存 10:50 之后的记录。**08:00–11:45 区段无幸存遥测库**，直线段 1 的实际起点可能早于 11:45。
- 12.7 盘中 17:00 / 21:00 两次部署引入了 per-strategy TradeStore 隔离，`window_results.cumulative_pnl` 出现序列重置，上文权益数字已按重启缝合校正。

## 与当前代码的关系（为何单独归档）
12.9–12.10 的 PG/TimescaleDB 迁移、`strategies/` 平台化、`PolyStrategyBase` 共性抽象（`39d354f`）等重构把上述扁平模块大幅改写/搬迁。本目录保存重构前原貌，供 diff 比对两段直线盈利期的行为差异（如入场门槛、库存管理、结算处理在重构中是否被改变）。
