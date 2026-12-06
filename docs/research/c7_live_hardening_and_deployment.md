# `C7` 策略演化、实盘加固与欧洲低延迟部署总结

> 记录 `poly-mm` 从 `v4.2` 演进至 `C7`（`btc_5m_compounding_ma_merge.json`）的全部因果研究、实盘日志取证修复、已否证假设以及 2026 欧洲机房合规与部署经验。

---

## 1. 预言机物理确认

实盘查询 Polymarket Gamma API 活跃 BTC 5m 合约元数据确认：
- **官方结算源**：`https://data.chain.link/streams/btc-usd-twap-60s-streams`
- **结算规则**：收盘时刻 60s Chainlink TWAP `>=` 开盘时刻 60s Chainlink TWAP 即判 `Up`。
- **工程含义**：策略的 `twap_window_sec = 60.0` 定价模型与末段低 Gamma 窗口捕获（`entry_cutoff_sec = 30.0`, `entry_cutoff_pct = 0.90`）与真实结算机制 100% 物理对齐，不存在“猜结算公式”的错配。

---

## 2. 策略演化与 420 窗口严格因果基准

全部策略升级均在 **420 个真实 BTC 5m 窗口（35 小时：219 主样本 + 201 副样本）** 上通过未修改的生产 `WindowStateMachine` 跑严格因果回测，并跨 `120ms`（常规）、`600ms`（高延迟代理压力）与 `Harsh`（恶劣逆向选择）三套环境联合校验：

| 版本 | 核心改动 | `120ms` 420w PnL (`Max DD` / `Calmar`) | `600ms` 420w PnL (`Max DD`) | `Harsh 120ms` |
| :--- | :--- | :---: | :---: | :---: |
| **`C5`** | `v4.2` + 严格因果多周期 MA 体制 + Buffett-Kelly 复利 | `+$92.12` | `+$73.73` | — |
| **`C6-Tiered`** | 分层折价（`0.81 / -0.035 / -0.005`）+ `EQBAND_12_to_10` 复利梯度 | `+$123.12` (`$12.47`) | `+$117.50` | `+$76.54` |
| **`C6-Live-Hardened`** | 反接飞刀 `entry_min_signed_30s_bps=0.0` + `spot_shock_pre_submit_guard=true` + `add_cooldown_sec=10s` | `+$125.7` 档 | 高延迟实盘撤单风暴清零 | — |
| **`C7` Passive (`$100` 档)** | `min_open_sec=12s`、`early_min_fair_sec=30s/0.65`、`entry_cutoff_sec=30s/0.90`、`0.5bp` 挂撤滞回、关闭 `0.05–0.08` 普通 TP、仅保留 `<= 0.02` 极尾锁仓 | **`+$159.00`** (**`$9.33`** / **`11.16`**) | **`+$148.42`** | **`+$94.20`** |
| **`C7` Taker (`$300+` 档)** | 名义金额 `>= $1.02`（`>= 51 sh @ 0.02`）自动升级为 `< 0.1¢` 手续费 IOC Taker 极尾扫平 | **`+$158.02`** | **`+$157.90`** (`$13.66`) | **`+$101.26`** |

### 核心机制取证要点

1. **为什么关闭 `0.05–0.08` 普通 `TP_LOCK`，只保留 `<= 0.02` 极尾锁仓？**
   - 对 57 笔实盘 Merge 与 420 窗口消融审计发现：`0.05–0.08` 价位锁仓面对的真实反转概率仅 ~`2.5%`，实盘却支付了 `2.5×–3.2×` 的溢价保险费；
   - 改为 `tp_max_opp_price = 0.0`、`tp_dust_opp_price = 0.02` 并按名义金额阈值（`$1.02`）在 Maker 与 IOC Taker 之间自动切换后，14 日 Block-6 复利中位净值较 `C6` 提升 **`+21.3%`**（对 `C6` 胜率 `100%`，合并率仍保持 `90.7%`，且避免完全不锁仓在 `600ms` 压力下触发 40% DD 熔断）。
2. **为什么引入 `early_min_fair_sec = 30s / 0.65` 与 `entry_cutoff_sec = 30s`？**
   - 5m 窗口前 12s 盘口定价噪声极高，12–30s 若公平概率不足 `0.65` 极易遭遇反向穿仓；
   - 而在末 60s → 30s 区间（Chainlink 60s TWAP 已锁定过半权重），允许高确信度低 Gamma 机会进入（注意需同步将 `entry_cutoff_pct` 从 `0.80` 提至 `0.90`，否则会被比例门槛静默屏蔽）。
3. **防过拟合纪律**：
   - `C7` 全部改动均位于平滑参数高原上且同时通过主/副样本与多延迟检验；
   - 为避免对同一批 420 窗口重复调参引入隐性过拟合，**策略参数已冻结**，须在欧洲低延迟实盘收集 `200+` 个全新窗口样本后再开展下一轮评估。

---

## 3. 实盘执行与资金记账漏洞修复清单

以下全部漏洞均由真实实盘日志与数据库取证定位并已通过确定性单元测试锁定（见 [`tests/test_live_hardening_c6.py`](../../tests/test_live_hardening_c6.py) 与 [`tests/test_timing_and_merge_c7.py`](../../tests/test_timing_and_merge_c7.py)）：

| 编号 | 实盘现象 / 根因 | 修复方案 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **`FIX-1`** | `HARD_SL` 1s 超时重试在高延迟下触发 4×–5× 过冲对冲 | 5.0s `taker_inflight` 锁 + 排除 `SOFT_SL`/`TP_LOCK` 干扰 + `taker_slip_cap=0.02` | [`state_machine.py`](../../src/poly_mm/state_machine.py), [`strategy.py`](../../src/poly_mm/strategy.py) |
| **`FIX-2`** | Relayer 合并回款早于/晚于 `AccountState` 更新导致重复计账或误判提现 | 入队余额快照 + 净流入核销 + 180s 提现变基保护 | [`strategy.py`](../../src/poly_mm/strategy.py) |
| **`FIX-3`** | Post-Only 拒单退避过慢或 `SOFT_SL` 被退避拖慢 | 分级退避（`150/350/600ms`），`SOFT_SL` 保持 `0ms`，`TP_LOCK < $1` 1-tick 缓冲 | [`strategy.py`](../../src/poly_mm/strategy.py) |
| **`FIX-4`** | `0.8ms` 发单即撤自激风暴 | `spot_shock_pre_submit_guard=true` + `entry_signed_30s_cancel_hyst_bps=0.5` | [`state_machine.py`](../../src/poly_mm/state_machine.py) |
| **`M3-BUG-1`** | `HARD_SL` 成交花销未扣账即合并，造成 `confirm_merge()` 虚增 `_recycled_cash_credit` | 追踪 `_unsettled_fill_spend`，入队快照先扣除未结算成交支出 | [`strategy.py`](../../src/poly_mm/strategy.py) |
| **`M3-BUG-2`** | 尾单小额配对份数低于 `min_merge_shares` 导致粉尘滞留无法合并 | `_check_merge()` 将新增配对尾单并入在途合并请求 | [`state_machine.py`](../../src/poly_mm/state_machine.py) |
| **`M3-BUG-3`** | 多窗口连续成交触发合并拆单或链上尚未落账导致提前重试 | 按 `condition_id` 独立 `merge_settle_debounce_sec=2.5s` 防抖 + 精确等待计算 | [`merge_worker.py`](../../src/poly_mm/merge_worker.py) |
| **`M3-BUG-4`** | Polymarket v2 自动结算（`67–107s`）前提前调用 `redeem_batch` 产生大量 423 告警 | `redeem_grace_sec=120s` 宽限 + 零余额自动结算降级为 INFO 并回调 `on_redeem_dropped` | [`merge_worker.py`](../../src/poly_mm/merge_worker.py), [`cli.py`](../../src/poly_mm/cli.py) |
| **`LIVE-ACCT-SYNC`** | Relayer 链上合并/自动结算不触发 CLOB 成交，Nautilus 缓存连续 8+ 分钟停留在旧 `AccountState`，credit 过期后**盈利反被误判回撤缩仓** | 新增 `_request_live_account_refresh()` 调用原生 `self.query_account(account_id)`（合并/赎回/自动结算清理立即触发、空仓心跳周期触发），恢复 `120s` 兜底 TTL，并在所有 `evaluate()` 入口统一加 `_allow_hwm_update()` 守卫 + 空仓心跳即时刷新 `sz/hwm/dd` | [`strategy.py`](../../src/poly_mm/strategy.py) |

---

## 4. 已否证假设清单（避免重复踩坑）

以下方向均已在 420 窗口多延迟/副样本回测中被严格证伪，**请勿重复尝试**：
- 提高 `min_sigma_1m_bps` 至 `12.5–13.5`（低波副样本收益从 `+$38` 暴跌至 `+$4`）；
- `overpriced_hold` / `min_requote_life_ms = 1500ms`（反转期死扛陈旧买单，副样本与 AskCross 崩盘）；
- `passive_-1tick`、`deltaCap = 1.5/1.8`、`tightShock(2/3/2)`、`entry_max_price = 0.78`；
- 完全关闭 `TP_LOCK`（`HOLD_TO_EXPIRY_OFF` 在 600ms 压力下触发 40% DD 熔断）；
- `max_tp_cycles = 2`（600ms 净亏 `-$7`）；
- `post_open_cross_cooldown`、`1m_candle_blackouts`、`min_open_sec >= 20s`（全部削弱净值与 Calmar）。

---

## 5. 2026 欧洲低延迟合规部署参考

1. **合规优先于极限物理距离**：Polymarket 2026 地理合规将英国、法国、德国、比利时、意大利、波兰列入网站+API 双封（Close-Only），且荷兰（`NL`）`/api/geoblock` 已返回 `blocked: true`。
2. **推荐机房**：
   - **首选**：GCP **`europe-west6`（瑞士苏黎世 `CH`）** — 实测 `/api/geoblock` 为 `blocked: false`，CLOB `/time` 热 RTT **~29ms**，Relayer v2 **~29ms**，Binance Spot `HTTP 200` + WS `101`（~238ms，受限于东京撮合光速），Telegram 直连 **~20ms**；
   - **备选**：GCP **`europe-north2`（瑞典斯德哥尔摩 `SE`）** — 实测 `blocked: false`，CLOB 热 RTT **~41ms**，Binance `HTTP 200`。
3. **无中断切机规程**：
   - 新机先通过 `UV_PYTHON_INSTALL_DIR=/opt/poly-mm/python` 完成依赖安装与 `sudo -u polymm ... poly-mm live --dry-run` 校验；
   - 在整点 `:00/:05` 窗口 `0–12s`（`pre_open` 零成交静默期）先 `stop + disable` 旧机服务，确认零持仓与零新成交后再同步 `trades.db*`（`PRAGMA wal_checkpoint(TRUNCATE)`）并拉起新机，杜绝同私钥双开与孤儿仓。

### 5.1 瑞士实盘延迟与多所行情源对比实测

- **CLOB 撮合延迟真相**：瑞士机房 `QueryAccount` 纯网络 RTT 仅 `31ms`，但美盘活跃期 Polymarket CLOB 服务器端 `SubmitOrder → OrderAccepted` 中位数达 **`592ms`**、`CancelOrder → OrderCanceled` 中位数达 **`628ms`**。因此实盘参数必须按 **`600ms + Harsh 600ms`** 校准：
  - 将 `entry_max_price` 从 `0.85` 收紧至 **`0.82`**（`600ms` MaxDD `-24.5%`，Calmar `7.05 → 9.29`，`Harsh 600ms` 收益 `+79.17 → +98.62`）；
  - 将 `dynamic_max_risk_pct` 从 `12% → 10%` 降档至 **`8% → 7%`**（14 天 Harsh 复利中位净值 `+26%`，40% 熔断率从 `7.6%` 降至 `0.0%`）；
  - 修复极端单边行情（`|st5| >= 2.5A`）单向封顺势却放行逆势抄顶的缺陷：新增 `ma5_5m_max_counter_trend_atr = 2.5`（不受滞后波动率门控约束）、设 `early_ramp_override_fair_prob = 1.0`（前 60 秒严禁双倍满仓，`DD600` 再降至 `$13.11`，`Calmar` 达 `11.30`）、关闭冗余 `ma_wall_caution_atr = 0.0`（`600ms` `+156.19`、`Harsh 600ms` `+108.26`）。
- **现货行情源实测（从瑞士 `europe-west6` 实测单程事件到达延迟与 4 秒 tick 密度）**：
  - `Deribit Perp`：`53.6ms`（仅 `14 ticks/4s`，且价格发现滞后 Binance 约 `~1,000ms`）；
  - `Coinbase USD`：`69.8ms`（`453 ticks/4s`，原生 USD 零 USDT 基差，适合作为未来双源辅助，但不宜单源替换）；
  - **`Binance Spot`（保留主源）**：`126.6ms`（**`1,508 ticks/4s`**，流动性与价格发现领先全球 `~500–1,000ms`，且当前主要延迟瓶颈在 Polymarket `600ms` 撮合队列而非 Binance `126ms`）；
  - `Bybit Spot`（`131.2ms`）与 `OKX Spot`（`198.7ms`）均慢于 Binance。
