# BTC/ETH 5m PreOpen Alpha 深入审计与验证（2026-12-09）

## 结论

本轮没有发现能在**生产一致参数、双资产、双标签和配对置信区间**下稳定提高准确率的新 alpha。最终决策是：

- 保留 **V2 Full + 生产 frozen P05/P95 cutoff** 作为主研究基线；V3 MA 继续作为独立 shadow，不将两者混为一组统计。
- 不部署非线性反转、下行半方差、peer-OFI、4h 区间位置、趋势效率或成交量门控。
- 不删除 V2 的 `basis_chg_5m`，不提高 V2 cutoff；所有消融和更严格阈值的收益都未通过预设门槛。
- 已落地两项确定性改进：V2 BTC/ETH 5m paper 的入场上限统一为 `0.51`，以及生产 `-65s` 因果边界回归测试。
- 跨周期均线的斜率、排列、压缩门控及成分消融均未通过双资产、双标签和跨切分验收；不删除 fast-MA 或 VWAP。
- 未修改 live slot、未重启服务、未提交代码。

本轮最重要的收获不是新增复杂因子，而是消除原回测中的前视与生产/研究非同工，避免把虚高胜率用于部署。

## 1. 原回测的关键问题

### 1.1 一根 1m bar 的系统性前视

目标窗口首根 1m bar 记为 `idx`，其开盘时间为 `T`：

- `idx-2` 覆盖 `[T-120s, T-60s)`，到 **T-60s** 才收盘；
- 生产最晚在 **T-65s** 进场，因此此时最后可用的是 `idx-3`，即 `[T-180s, T-120s)`；
- 原 V2 报告使用 `ref=idx-2`，比生产 cutoff 晚 5 秒，且相对 `[-70s,-65s]` 的实际触发时点晚 5–55 秒。

修正前原报告值：BTC `57.26%`、ETH `58.29%`。改为生产一致的 `idx-3` 后，同一 OOS、同一 `twap4` 代理标签、51.75¢ 成本口径下降为：

| 策略 | 资产 | n | 覆盖率 | WR（95% CI） | EV/股 |
|---|---|---:|---:|---:|---:|
| V2 Full | BTC | 10,070 | 9.8% | 55.89% [54.92, 56.86] | +4.14¢ |
| V2 Full | ETH | 10,381 | 10.0% | 56.71% [55.75, 57.66] | +4.96¢ |
| V3 MA | BTC | 24,549 | 24.8% | 54.38% [53.76, 55.00] | +2.63¢ |
| V3 MA | ETH | 18,845 | 17.8% | 56.32% [55.61, 57.03] | +4.57¢ |

更保守的 Binance close 标签下，V2 BTC/ETH 分别为 `54.51% / 55.48%`，V3 分别为 `52.87% / 55.11%`。这说明严格时点下仍有正 edge，但原报告高估约 1.4–1.6pp 的 V2 准确率。

### 1.2 Binance OHLC4 不是 Chainlink 60s TWAP

703 个真实链上结算窗口的审计结果：

- Binance 1m OHLC4 代理与真实 winner 一致率：**96.16%**；
- 服务自建 Chainlink TWAP60 重建与真实 winner 一致率：98.72%，这是另一项测量；
- 1m OHLC 均值与秒级 tick 均值的价格 MAE 为 9.3bps。

因此所有 `twap4` 数字都只是代理标签结果，不能称为真实 Chainlink 结算回测。新信号必须同时报告 close 标签，并用真实结算/CLOB tape 做外部检查。

### 1.3 V3 的验证与 warmup 缺口

- 工作区不存在 V3 docstring 所称“60d、40d/20d、12/12 扰动”的可复现脚本或数据级测试。
- 同等规模的 20d OOS 只有约 84–122 笔，Wilson CI 半宽约 8–10pp，无法证明升级。
- 生产 tracker 保留 1500 根 1m bar，intel map 保留 300 根；60m EMA50 需要至少 50 小时，当前生产缓冲下不能完整出现。
- 启动 REST warmup 为 1500 根，而 V3 最短约 245/260 根就出信号，导致成分集合随 uptime 改变。V3 继续 shadow 时，应单独修复这一同工性问题。

## 2. 新 alpha 的实际检验结果

### 2.1 Microstructure：有弱信号，但没有可交易增量

34 组候选中，仅以下候选通过 Train/Validation 初筛：

1. `nl_rev_15m`：15m 波动标准化收益超过 ±1.5 后的非线性尾部反转；
2. `dvol_z_60m` / `semi_ratio_60m`：ETH 下行半方差占比；
3. `peer_p_ofi_15m`：ETH 对 BTC/SOL 永续订单流 aggression 做反向 fade。

但加入 V2+V3 后，holdout 增量仅为：

- BTC：`+0.02pp`，配对 CI95 `[-0.11,+0.15]`；
- ETH：`+0.11pp`，配对 CI95 `[-0.20,+0.43]`。

均在噪声内，且没有模型在准确率上稳定超过 V2。**不进入生产。**

被否决的类别包括：OFI 变化/加速度、perp lead、basis 单因子、相对成交量、wick/close-location climax、5m 非线性反转、peer return 和多数 spot/perp taker imbalance。

### 2.2 慢变量：独立结果转正，但生产配对验证全部失败

修正因果性、VWAP/ATR 和 perp NaN 后，以下信号在批量 post-hoc 研究中看似有效：

- `pos_240m_fade`：价格贴近 4h 区间上/下极值时反向交易；
- `er_60m_gate`：只保留趋势效率高于 Train 中位数的 V3 信号；
- `qv_z_5m_gate`：只保留 5m quote-volume 相对过去 24h 中位数较高的 V3 信号。

但这些实验使用了 Train P05/P95，并在门控子集内重新估计 cutoff；这与当前 V3 的固定 `±1.15 + climax gate` 不一致。

最后用固定生产参数重新做配对消融后：

- ER/qv 门控在 Train+Val 的 8 个资产×标签格子中，增量 CI 全部跨零，点估计约 ±0.4¢；此前增益主要是门内重估 cutoff 的伪影。
- `pos_240m × V2` 并集在 Train 双资产显著为负，ΔEV 约 `-0.96¢`；同向确认交集跨切分符号不一致，覆盖率仅约 3–4%。

**三个候选全部不达标，只保留为 shadow 研究对象，不进入生产。**

### 2.3 V2 自身消融与阈值

- 11 个 leave-one-out 零权重实验均未通过噪声门槛；`basis_chg_5m` 接近中性，不能因单因子结果为负就删除。
- 当前 P05/P95 与 P02/P98 等档位比较中，满足覆盖率 ≥2%、每天至少 5 笔的档位里，生产 cutoff 在双资产、双标签 Validation 标准下最好。
- 真实标签外部检查只有 BTC 8 笔、ETH 53 笔，统计功效不足，未用于调参。

## 3. 生产一致基线与解释边界

在 micro lab 的生产 frozen 参数、2026-06..11 holdout、0.51 ask + θ=0.05 动态费口径下：

| 资产 | 模型 | n | 覆盖率 | WR（95% CI） | EV/股 |
|---|---|---:|---:|---:|---:|
| BTC | V2 | 5,256 | 10.1% | 55.46% [54.11, 56.80] | +3.21¢ |
| BTC | V3 | 12,337 | 23.6% | 54.30% [53.42, 55.18] | +2.05¢ |
| ETH | V2 | 5,377 | 10.3% | 56.05% [54.72, 57.38] | +3.80¢ |
| ETH | V3 | 9,498 | 18.2% | 55.60% [54.60, 56.60] | +3.35¢ |

V2 相对 V3 的 holdout ΔWR：BTC `+1.18pp`（CI95 `[+0.01,+2.33]`），ETH `+0.46pp`（CI95 `[-0.74,+1.72]`）。即 BTC 有微弱优势，ETH 不能排除打平；不应宣称 V2 在所有场景显著优于 V3。

这些是信号级结果，不含真实 CLOB 可用性、排队、部分成交和滑点；也不是从未被历史研究接触过的 pristine 数据。

## 4. 已落地改动

### 配置

- `config/research/btc_5m_preopen_v2_paper.json`
- `config/research/eth_5m_preopen_v2_paper.json`

两者的 `entry_max_price` 与 `preopen_mr_5m.max_ask` 统一为 `0.51`。0.51 处的动态费后成本为 **52.2495¢/股**。其余 frozen cutoff、peer/perp 开关和执行参数不变；15m 配置未改。

### 测试

`tests/test_preopen_v2.py` 新增：

- 真实 tracker/intel/`_compute_score`/`on_book_update` 路径的 `-65s` 因果边界测试；
- 用极端 `idx-2` bar 证明其在 `-65s` 不影响分数、到 `-60s` 才可见；
- V2 5m paper 配置的 `v2_5m`、peer/perp、frozen cutoff 和 0.51 上限断言。

验证：`.venv/bin/python -m pytest tests/test_preopen_v2.py tests/test_service_orchestration.py -q` → **23 passed**；相关 ruff check 通过。

用户并发新增的 V2 BTC/ETH 5m/15m paper slots 与原 V3 shadow 均保留。本轮未修改 manifest；组合分析必须按 slot 分开，避免重复合并同一信号族。

### 可复现研究脚本

- `scripts/preopen_micro_alpha_lab.py`：生产 parity、34 组 micro 候选、集成与消融；
- `scripts/preopen_slow_alpha_lab.py`：修正后的慢变量、跨资产、状态研究；
- scratch 中还保留基线复现、真实标签审计、V2 阈值消融、生产门控配对验证脚本和 JSON。

## 5. 后续验收要求

1. 信号只能使用 `close_time <= signal_ts` 的数据；研究向量化实现必须直接对生产函数做数值 parity。
2. 同时报告 `twap4` 代理与 close 标签；最终用真实 Chainlink winner 和真实 CLOB 回放验证。
3. 新门控不得重估 cutoff；必须与当前生产配置做同样本配对比较。
4. 报告 WR、coverage、trades/day、费用后 EV、月稳定性和 paired block-bootstrap CI，不能只报胜率。
5. 60d/20d 的小样本不能作为升级依据；批量扫描后的 holdout 必须标记 post-hoc。
6. V3 若继续长期 shadow，先修复高周期 EMA 的缓冲区/warmup 同工性，再比较 alpha。

详细审计材料位于 Orca scratch 的 `baseline-audit/`、`micro-alpha/`、`slow-alpha/`、`live-audit/` 目录。

## 6. 联网文献复核与第二轮候选检验

### 6.1 官方结算机制已核实

Polymarket 官方 changelog 记录：2026-08-07 起 crypto up/down 改用 Chainlink TWAP；2026-08-14 00:00 UTC 起，5m 市场也由 30s 改为 **60s TWAP**。官方 Resolution 文档明确：开盘价和收盘价来自同一条 Chainlink TWAP stream，分别为窗口开始和结束时的 TWAP，`final >= opening` 判 Up。当前 PolyBolt 的 Chainlink subscription 也只保留 60s window。

因此研究目标应理解为两个未来 TWAP 锚的差，而非单一瞬时收盘价。官方迁移文档只描述订阅 snapshot 中的近期点，没有提供完整历史 TWAP 拉取接口；精确历史标签仍需已有 tape 或持续采集。

### 6.2 文献中真正可迁移的结论

- **短周期符号反转**：2026 年跨市场研究在 15m BTC/ETH 上得到 OOS AUC 约 0.533/0.538，核心是 `sign/tanh(return)` 路径，而不是收益幅度；3 个 lag 后增益趋于饱和。taker imbalance 主要起条件作用，加入价格符号后没有额外 AUC。论文同时指出 5m 线性交易毛 edge 很薄，不能覆盖普通现货手续费；这里的二元合约经济性必须单独验证。
- **跳跃与订单流**：经典高频 BTC 论文中的 absolute OFI、spread、whale ratio 预测的是“是否发生跳跃”，不是方向；正/负跳跃后的价格反转证据是更长的事件窗口，且数据来自早期 Mt. Gox，不能直接转成当前 5m 信号。
- **Drift burst**：Kolokolov 使用 tick 数据、30s 检测网格和约 20m 局部 drift 带宽；约 75%–83% 的事件没有显著后续反转。因此“爆涨暴跌后必然反转”并不是文献结论，且原检测器不能由 1m OHLCV 精确重建。
- **跨资产 lead-lag**：2026 年 BTC→altcoin 研究的滞后交易收益主要来自小币；ETH 与 BTC 在 1m 上主要同步，不能把低流动性小币结论套到 ETH。
- **Perp basis / signed variance**：前者原文是小时到月频套利，后者是跨币种周频收益预测，均没有证明 5m 方向可预测性；本轮不把不同期限的系数或符号硬搬过来。
- **结算操纵**：相关论文研究的是收盘前最后几秒，而非 `T-65s` preopen；官方改成 60s TWAP 后，该论文报告操纵足迹大幅下降，不能作为当前 preopen alpha 依据。

### 6.3 固定公式的新回测

新增 `scripts/preopen_literature_alpha_lab.py`，候选仅为：

1. `sign_path_N = -sum(tanh(150*r_lag)/lag)`，`N=1/3/12`，其中 `r` 是已收盘 1m bar 的 open-to-close return；
2. 最后一根 bar 的 return 与 taker imbalance 同向时，增强反向信号；
3. 因果的 20m 左指数加权 tempered drift，及其事后反向版本；
4. 对上述候选做 `zV2 + zCandidate`（权重固定为 1）和 V2 同向确认门控。

所有特征继续使用 `ref=idx-3`。增强模型的 cutoff 只是把生产 V2 cutoff 转换到 Train-z 坐标，零新信号时逐笔等同生产 V2；没有在门内重估 cutoff。成本仍为 52.2495¢，同时报告 `twap4` 与 close 标签。由于 holdout 已被前序研究反复使用，本轮是批量 post-hoc 检查，不是 pristine 验证。

**结果：没有候选提高 V2 准确率。** Holdout 上，符号路径增强相对 V2 的 ΔWR 为：

| 候选 | BTC twap4 | BTC close | ETH twap4 | ETH close |
|---|---:|---:|---:|---:|
| sign_path_1 | -2.23pp | -1.78pp | -0.68pp | -0.92pp |
| sign_path_3 | -1.77pp | -1.41pp | -0.47pp | -0.72pp |
| sign_path_12 | -2.03pp | -1.63pp | -0.85pp | -0.91pp |
| flow_reversal | -2.50pp | -1.88pp | -2.18pp | -2.25pp |

BTC 的多数降幅配对 CI 不跨零；ETH 虽有个别 CI 跨零，但没有任何双资产、双标签正增益。同向确认门控也未通过：BTC 全部点估计不为正，ETH 仅约 0–0.4pp 且 CI 跨零。

`sign_path_12` 独立交易在 holdout 看似尚可，但 BTC Train 只有约 51.7%–51.9%，低于成本线，因此不能凭后段样本反推部署。Tempered drift 顺势独立胜率仅约 44%–48%；事后改成反转后与 V2 高度冗余，确认门控保留了全部 V2 交易，增强组合反而降低胜率。

结论不变：**不修改生产信号，不新增 live slot。** 原始结果位于 scratch `literature-alpha/`。

### 6.4 数据来源优先级

1. **真实 Chainlink TWAP60 + 实际 CLOB fill/quote**：先消除标签与成交误差，预期价值高于继续扫描 1m 技术指标。
2. **多交易所现货与 perp 数据**：Chainlink 不是 Binance 单场所价格；跨 venue 偏离和开盘 TWAP 预测是下一类可检验信号。
3. **逐笔 aggTrades / liquidations**：可研究 forced-flow exhaustion、count-based OFI 与 Hawkes 状态，但必须重建成 `T-65s` 当时可见的事件序列；现有 1m taker volume 无法精确复现。
4. 暂不优先投入盘口抢跑、最后秒级结算流或跨小币 lag，它们分别受延迟、机制改变和资产适用性限制。

文献与官方来源：

- Polymarket Predictions Changelog: https://docs.polymarket.com/changelog/predictions.md
- Polymarket Resolution: https://docs.polymarket.com/concepts/resolution.md
- Polymarket RTDS→PolyBolt migration: https://docs.polymarket.com/migrate/rtds-to-polybolt.md
- Short-horizon mean reversion: https://arxiv.org/html/2608.21888v1
- High-Frequency Jump Analysis of the Bitcoin Market: https://arxiv.org/html/1704.08175v2
- Criptocrashes: http://wp.lancs.ac.uk/fofi2024/files/2024/04/FoFI-2024-112-Aleksey-Kolokolov.pdf
- Price Transmission from Bitcoin to Altcoins: http://t2r2.star.titech.ac.jp/rrws/file/CTT100941776/ATD100000413/Kurihara_et_al-2026-Asia-Pacific_Financial_Markets.pdf
- Fundamentals of Perpetual Futures: https://arxiv.org/html/2212.06888v4
- Variance Decomposition and Cryptocurrency Return Prediction: https://www.scheller.gatech.edu/directory/research/finance/lee/pdf/crypto_variance_leewang_5feb2024.pdf
- Settlement Manipulation in Prediction Markets: https://arxiv.org/html/2606.31675

## 7. 跨周期均线体系审计

### 7.1 实验口径

新增 `scripts/preopen_mtf_ma_lab.py`，分别计算两套 V3：

- `production_1500`：每个时点只使用最近 1500 根已收盘 1m bar，复现生产 tracker 的稳态口径；
- `full_history`：使用完整历史，单独估计延长 warmup 的潜在影响，不与生产结果混报。

两者都固定生产 `±1.15` cutoff 和 `direction * ret_1m_atr <= -0.15` climax gate，使用 `ref=idx-3`、52.2495¢ 成本，并同时报告 `twap4` 与 close 标签。新增门控为 fast/structural 同向、MA 多数一致、多周期斜率同向、EMA20/50 排列同向和低压缩状态；另做 fast、structural、stretch、VWAP 四项零权重消融。所有变体均不重新估计 cutoff。

生产 parity 使用真实 `compute_preopen_v3_ma_score` 随机检查 24 个窗口：BTC 最大绝对分数误差 `6.80e-13`，ETH 为 `2.20e-6`；后者来自卷积加权求和与生产逐项递推的浮点路径差异，予以保留披露。holdout 已被多轮研究使用，以下全部是 batch post-hoc 证据。

生产口径 V3 的 holdout 基线为：

| 资产 | 标签 | n | 覆盖率 | WR | EV/股 |
|---|---|---:|---:|---:|---:|
| BTC | twap4 | 7,871 | 15.05% | 54.30% | +2.05¢ |
| BTC | close | 7,871 | 15.05% | 52.47% | +0.22¢ |
| ETH | twap4 | 6,234 | 11.92% | 55.79% | +3.54¢ |
| ETH | close | 6,234 | 11.92% | 54.38% | +2.13¢ |

BTC 的 close 标签几乎只覆盖成本，说明其 V3 edge 对结算代理敏感；ETH 较稳健，但这仍不是 Chainlink 真实成交回放。

### 7.2 新增跨周期门控没有稳定增益

- `slope_align` 的 holdout TWAP 点估计为 BTC `+2.15pp`、ETH `+3.77pp`，但只剩 287/183 笔，配对 CI95 分别为 `[-3.11,+7.62]` / `[-3.75,+11.36]pp`；BTC close 反而为 `-0.21pp`，且 Train/Validation 不稳定。
- `fan_align` 的 TWAP 点估计为 BTC `+1.09pp`、ETH `+2.08pp`，但 Validation 存在负增量，ETH close holdout 仅 `+0.04pp`，配对 CI 全部跨零。
- `fast_struct_agree`、`ma_consensus` 基本无效；`compressed` 在资产、标签和时间切分之间符号不一致。

因此不能把少数高胜率子样本解释为“均线斜率/排列已确认有效”。

### 7.3 成分消融：单笔质量线索不等于组合改进

`no_fast` 是最强的 post-hoc 线索：生产口径 holdout 上，BTC TWAP/close 分别提高 `+1.41/+1.67pp`，ETH 提高 `+1.14/+1.28pp`。但它没有通过跨切分验收：BTC Train 为 `-0.04/-0.25pp`，ETH Validation close 为 `-0.43pp`；full-history 口径下 ETH 的增益也缩至约 `+0.4pp`。

更重要的是覆盖率与总收益恶化：BTC 覆盖率由 `15.05%` 降至 `4.99%`，ETH 由 `11.92%` 降至 `2.99%`。ETH holdout 的每日总 PnL 配对变化 CI95 在 TWAP/close 下分别为 `[-1.14,-0.48]` / `[-0.77,-0.11]` 股，显著为负。也就是说，固定 cutoff 下删除 fast-MA 只是留下更少、更极端的交易，并未提高整体赚钱能力。

`no_vwap` 的胜率增量通常只有约 `0–1.3pp`，Train/Validation 与两种 warmup 口径不完全一致，且同样降低覆盖率和总 PnL。`no_structural` 在 ETH holdout 转负；`no_stretch` 接近零或符号混合。

**最终判断：跨周期体系值得审计，但本轮没有稳健升级。** 当前数据支持“V3 是一个仍有正 EV 的均值回归组合”，不支持“继续堆更多 EMA 会提高准确率”，也不支持据此删除 fast-MA 或 VWAP。保留现有 V3 shadow，不新增门控、不改生产公式；若继续研究，应先积累未被扫描的新数据，并优先修复高周期 EMA 的 warmup/缓冲同工性。原始结果位于 scratch `mtf-ma/`。
