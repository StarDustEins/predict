# `poly-mm` Zero-Binance Pure-Poly 生产架构与运维手册

> 更新日期：`2026-12-07` · 生产节点：`gcp-eu6`（GCP `europe-west6` 瑞士苏黎世）· 主清单：[`config/research/live_service_btc_multi.json`](../config/research/live_service_btc_multi.json)

---

## 1. 第一性原理结论：为什么必须移除 Binance 并分周期施策

1. **真实 CLOB 延迟天花板**：2026-12-07 实盘逐单取证表明，即使部署在欧洲合规低延迟节点（HTTP `/time` RTT `~29ms`），Polymarket CLOB 的真实下单/撤单队列延迟仍高达 **`p50 ≈ 1.0s`、`p90 ≈ 2.9–3.3s`**（`BTC 5m` 窗口因拥堵 `OrderAccepted` 可达 `0.8s–2.5s`，而 `BTC 15m` 仅 `~49ms`）。
2. **Binance 高频微撤单是负 Alpha**：在 `1–3s` 真实排队延迟下，由 Binance 现货驱动的微幅撤改单（`overpriced_vs_fair`）反复清空 FIFO 排位，将撤单在途被砸率（`adverse_inflight`）从 `17–20%` 推高至 `62–64%`，成为 `16:00 BJ` 后系统回撤的主因。
3. **周期微结构二元分治**：
   - **`BTC 15m` / `BTC 1h`（被动粘性 Maker）**：盘口队列稳定，采用 `PurePolyStateMachine(entry_mode="maker")` 配合 `sticky=true`、`lazy_requote_ticks=4`、`min_order_rest_sec=10s`、`hold_sec=15s` 与双档止损（`SOFT_SL 0.28` / `HARD_SL 0.36`），在 `0s → 5s` 全延迟压测下保持正期望（`45.7%` 严格参数高原通过率）。
   - **`BTC 5m`（强势尾 Capped-FAK Taker）**：5m 被动挂单承受 `-0.63¢ ~ -1.94¢` Glosten-Milgrom 逆向成交税，跨时段 `0s → 5s` 存活率不足 `1%`；但在 `[0.88, 0.96]` 强势尾部存在跨 494 窗口普适的 `+2.1¢ ~ +4.4¢` 强势长尾偏差（FLB）与提前止盈砸盘溢价，且 Polymarket 5% 动态 Taker 费率在 `0.90+` 价区仅 `0.19¢ ~ 0.53¢`。使用 `entry_mode="taker_fak"` 进场 + Maker `TP_LOCK <= 0.04` 锁尾，彻底消除撤单竞态（`Adv = 0.0%`），在 **400 窗口 × 4 个独立时段 × 6 档延迟（`0s→5s`）** 全部盈利（`ROI +2.92% .. +3.67%`，`WR 96.1%–96.7%`，Bootstrap `P(ROI>0)=99.3%`）。

---

## 2. 生产运行矩阵（`$72.00` 总分配，`Zero-Binance`）

主服务清单：[`config/research/live_service_btc_multi.json`](../config/research/live_service_btc_multi.json)（`use_binance_feed: false`、`paper_monitors: []`、`tg_include_paper_monitors: false`）。

| 策略 ID | 别名 | 配置文件 | 分配本金 | 仓位模型 | 核心参数摘要 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `POLY-PURE-BTC15M` | `Pure-15m` | [`btc_15m_pure_poly_live.json`](../config/research/btc_15m_pure_poly_live.json) | `$45.0` | 动态 `14%`（cap `30/30 sh`） | `maker`, `start=360s`, `cut=120s`, `[0.70, 0.92]`, `offset=1t`, `lazy=4t`, `rest=10s`, `hold=15s`, `sticky`, `TP<=0.04@90s`, `2SL=0.28/0.36`, `slip=0.04` |
| `POLY-PURE-BTC5M` | `Pure-5m-FAK` | [`btc_5m_pure_taker_canary.json`](../config/research/btc_5m_pure_taker_canary.json) | `$15.0` | 静态 `5/5 sh`（微仓灰度） | `taker_fak`, `start=120s`, `cut=60s`, `[0.88, 0.96]`, `spread<=0.03`, `flips<=1`, `desync_guard=true`, `TP<=0.04@25s`, `sl_enabled=false`, `slip=0.04` |
| `POLY-PURE-BTC60M` | `Pure-1h` | [`btc_1h_pure_poly_canary.json`](../config/research/btc_1h_pure_poly_canary.json) | `$12.0` | 静态 `5/5 sh`（金丝雀） | `maker`, `start=1440s`, `cut=480s`, `[0.70, 0.92]`, `offset=1t`, `lazy=4t`, `rest=30s`, `hold=45s`, `TP<=0.04@360s`, `2SL=0.28/0.36`, `theta=0.01` |

### 退役与隔离清单

- **Binance 喂价与预热**：默认关闭（`include_binance_client=False`、`use_binance_feed=False`）；无现货模式结算顺序为 `InstrumentClose` → 盘口 `bid >= 0.85` → 相对 `bid/mid` → `unresolved`。
- **`ETH-Paper` 模拟盘**：`poly-mm-eth-paper.service` 已在 `gcp-eu6` 停机并 `disable`，清单 `paper_monitors` 清空。
- **顶层 17 份历史配置（`config/*.json`）**：全部冻结只读，保留向后兼容与单测覆盖。

---

## 3. 代码关键接入点

- **状态机核心**：[`src/poly_mm/pure_mm.py`](../src/poly_mm/pure_mm.py) — `PurePolyParams`、`PurePolyStateMachine`（含 `_pending_taker_intent` 追踪，避免 `BUILD` FAK 无匹配拒单误触发 `HARD_SL` 冷却）。
- **策略接线**：[`src/poly_mm/strategy.py`](../src/poly_mm/strategy.py) — `_create_state_machine()` 按 `strategy_type="pure_poly"` 构造零 Binance 状态机；`query_account()` 主动同步 Relayer 回款余额。
- **多策略编排**：[`src/poly_mm/service.py`](../src/poly_mm/service.py) — `MultiStrategyLiveService` 按 `condition_id` 精确路由 Merge/Redeem 回调并聚合 30 分钟 Telegram 战报。
- **测试防线**：[`tests/test_pure_mm.py`](../tests/test_pure_mm.py)、[`tests/test_zero_binance_runtime.py`](../tests/test_zero_binance_runtime.py)、[`tests/test_service_orchestration.py`](../tests/test_service_orchestration.py)。

---

## 4. `gcp-eu6` 安全发版与日常巡检命令

### 发版前空仓核验（必须确认 `locked=0.000000 pUSD`）

```bash
ssh gcp-eu6 "sudo journalctl -u poly-mm.service -n 30 --no-pager | grep -E 'AccountState|FILL|ORDER|MERGE|ERROR' | tail -n 15"
```

### 同步代码、离线 `--dry-run` 校验并重启

```bash
COPYFILE_DISABLE=1 tar --exclude='__pycache__' -czf - \
  src/poly_mm \
  config/research/btc_5m_pure_taker_canary.json \
  config/research/btc_15m_pure_poly_live.json \
  config/research/btc_1h_pure_poly_canary.json \
  config/research/live_service_btc_multi.json | \
ssh gcp-eu6 "sudo tar --no-same-owner -xzf - -C /opt/poly-mm/app/ && \
  sudo chown -R polymm:polymm /opt/poly-mm/app/src /opt/poly-mm/app/config && \
  cd /opt/poly-mm/app && \
  sudo -u polymm /opt/poly-mm/app/.venv/bin/poly-mm service --manifest config/research/live_service_btc_multi.json --dry-run && \
  sudo systemctl restart poly-mm.service"
```

### 实盘健康巡检与 TG 美化周期卡片

```bash
# 查看服务状态与近期日志
ssh gcp-eu6 "systemctl is-active poly-mm.service poly-mm-eth-paper.service; sudo journalctl -u poly-mm.service -n 40 --no-pager"

# 终端预览美化周期汇总卡片（加 --send 立即推送至 Telegram）
ssh gcp-eu6 "cd /opt/poly-mm/app && sudo -u polymm /opt/poly-mm/app/.venv/bin/poly-mm tg-summary --manifest config/research/live_service_btc_hybrid_1h_har.json --db-path /var/lib/poly-mm/trades.db --no-send"
```

### Telegram 交互指令（仅授权 `TELEGRAM_CHAT_ID` 响应）

- `/summary`（别名 `/s`、`/周期`、`/汇总`）：立即返回美化周期汇总卡片（实盘策略 + 同进程 ETH/SOL 模拟纸盘分区展示）。
- `/paper`（别名 `/p`、`/纸盘`）：查看 ETH 5m / SOL 5m 模拟纸盘独立明细（纸盘严禁推送实时开仓/结算）。
- `/status`（别名 `/状态`）：查看服务运行时长、余额、策略数与 `1h 锁利：关闭` 状态。
- `/help`（别名 `/start`、`/帮助`）：显示全部可用指令菜单。

---

## 5. `BTC 5m` 金丝雀晋级门槛（5sh → 动态复利）

`POLY-PURE-BTC5M` 当前以固定 `5 sh`（单笔约 `$4.50`）运行微仓灰度，须满足以下实盘门槛后方可升级仓位：
1. 累计实盘样本 **`>= 50` 笔成交**（跨越至少 `3` 个独立交易日 / 亚欧美时段）；
2. 实盘胜率 **`WR >= 93%`**，净 `ROI > +1.5%`（计入全部 Taker 费率与滑点）；
3. `BUILD` FAK 平均真实滑点 **`<= 1.5¢`**，无异常连续拒单或 `complement_desync` 漏判；
4. 若实盘回撤触及 `$15` 分配池的熔断线或 30 笔后净 `ROI < -1.0%`，立即从 `live_service_btc_multi.json` 下线 `POLY-PURE-BTC5M`，保留 `Pure-15m` + `Pure-1h`。
