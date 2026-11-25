//! BTC 5 分钟 v3 全自动套利纯决策层。
//!
//! 这里不做网络请求或下单，也没有人工或大模型问询审批环节。
//! 行情、深度与经验统计由外层注入，保证离线回放与实盘执行使用完全一致的门槛与仓位计算。

use crate::math::norm_cdf;

const WILSON_Z: f64 = 1.959_963_984_540_054;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Up,
    Down,
}

impl Side {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Up => "Up",
            Self::Down => "Down",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthLevel {
    pub price: f64,
    pub usdt: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmpiricalStats {
    pub observations: u32,
    pub rounds: u32,
    pub wins: u32,
}

impl EmpiricalStats {
    /// 95% Wilson 下界（保留作统计诊断指标）。
    pub fn wilson_lower(self) -> Option<f64> {
        if self.observations < 30 || self.rounds < 8 || self.wins > self.observations {
            return None;
        }
        Some(wilson_lower(self.wins, self.observations))
    }

    /// Beta-Binomial 贝叶斯收缩后验胜率。
    ///
    /// 以理论胜率 `p_model` 作为先验均值、等效先验样本量 `prior_strength`，
    /// 当历史实证弱于模型时平滑下调 `p_lead`，同时避免 100% 胜率格被 Wilson 下界误杀。
    pub fn bayesian_posterior(self, p_model: f64, prior_strength: f64) -> Option<f64> {
        if self.observations == 0
            || self.wins > self.observations
            || !p_model.is_finite()
            || !prior_strength.is_finite()
            || prior_strength <= 0.0
        {
            return None;
        }
        let n = self.observations as f64;
        let wins = self.wins as f64;
        Some(((prior_strength * p_model + wins) / (prior_strength + n)).clamp(0.001, 0.999))
    }
}

#[derive(Clone, Debug)]
pub struct Input {
    pub slug: String,
    pub now_secs: i64,
    pub secs_left: f64,
    /// 最新一条 Chainlink 报价时间戳距当前决策时刻的延迟（秒）。
    pub cl_lag_secs: f64,
    pub open_ref: f64,
    pub live_px: f64,
    /// 60 秒 TWAP 估计或现价。上层必须保证它只使用决策时刻之前的数据。
    pub reference_px: f64,
    /// `reference_px` 是否真正锁定了最后 60 秒已知 TWAP 样本（而非退化为现价）。
    pub reference_locked: bool,
    pub sig_sec: f64,
    pub mom10: f64,
    pub cl_binance_diff: f64,
    pub up_ask: f64,
    pub down_ask: f64,
    pub up_bid: f64,
    pub down_bid: f64,
    pub up_depth: Vec<DepthLevel>,
    pub down_depth: Vec<DepthLevel>,
    pub open_ref_reliable: bool,
    pub empirical: Option<EmpiricalStats>,
    pub available_cash: f64,
    pub uptime_secs: f64,
    pub already_ordered: bool,
    pub has_inflight: bool,
    pub seconds_since_attempt: Option<f64>,
    pub risk_paused: bool,
    pub min_shares: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub min_net: f64,
    pub min_ev: f64,
    pub sd_floor: f64,
    pub min_secs: f64,
    pub max_secs: f64,
    pub min_ask: f64,
    pub max_ask: f64,
    pub max_divergence: f64,
    pub walk_max: f64,
    pub prior_strength: f64,
    /// 分数 Kelly 系数；设为 `0.0` 时退化为固定市场最小股数。
    pub kelly_fraction: f64,
    /// 单笔名义本金上限（USDT）。
    pub max_order_usdt: f64,
    /// 超过最小股数后，最多消耗合格盘口深度的比例，降低 FOK 竞争失败率。
    pub max_depth_fraction: f64,
    pub fee_rate: f64,
    pub tick_size: f64,
    pub execution_buffer: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            min_net: 0.01,
            min_ev: 0.005,
            sd_floor: 2.0,
            min_secs: 3.0,
            max_secs: 240.0,
            min_ask: 0.70,
            max_ask: 0.97,
            max_divergence: 0.25,
            walk_max: 0.05,
            prior_strength: 20.0,
            kelly_fraction: 0.25,
            max_order_usdt: 30.0,
            max_depth_fraction: 0.50,
            fee_rate: 0.05,
            tick_size: 0.01,
            execution_buffer: 0.005,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub slug: String,
    pub side: Side,
    pub amount: f64,
    pub shares: f64,
    pub max_cost: f64,
    pub limit_price: f64,
    pub ask: f64,
    pub secs_left: f64,
    pub open_ref: f64,
    pub live_px: f64,
    pub gap: f64,
    pub z: f64,
    pub mom10: f64,
    pub sig_sec: f64,
    pub p_model: f64,
    pub p_lead: f64,
    pub ev: f64,
    pub ask_up: f64,
    pub ask_down: f64,
    pub bid_up: f64,
    pub bid_down: f64,
    pub cl_binance_diff: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    Ready(Candidate),
    Skip(String),
}

pub fn time_bucket(secs_left: f64) -> Option<&'static str> {
    if !secs_left.is_finite() || !(0.0..=300.0).contains(&secs_left) {
        return None;
    }
    Some(match secs_left {
        s if s > 60.0 => "300-60",
        s if s > 30.0 => "60-30",
        s if s > 15.0 => "30-15",
        s if s > 10.0 => "15-10",
        s if s > 6.0 => "10-6",
        s if s > 3.0 => "6-3",
        _ => "3-0",
    })
}

pub fn z_bucket(z: f64) -> Option<&'static str> {
    if !z.is_finite() {
        return None;
    }
    let z = z.abs();
    Some(match z {
        z if z < 0.5 => "0-0.5",
        z if z < 1.0 => "0.5-1",
        z if z < 1.5 => "1-1.5",
        z if z < 2.0 => "1.5-2",
        z if z < 3.0 => "2-3",
        z if z < 4.0 => "3-4",
        z if z < 6.0 => "4-6",
        z if z < 10.0 => "6-10",
        _ => "10+",
    })
}

pub fn wilson_lower(wins: u32, observations: u32) -> f64 {
    let n = observations as f64;
    let p = wins as f64 / n;
    let z2 = WILSON_Z * WILSON_Z;
    let denominator = 1.0 + z2 / n;
    let margin = WILSON_Z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((p + z2 / (2.0 * n) - margin) / denominator).clamp(0.0, 1.0)
}

pub fn fee(price: f64) -> f64 {
    0.05 * price * (1.0 - price)
}

impl Config {
    fn z_need(self, bucket: &str) -> f64 {
        // 早于 60 秒保持严格 2.5，最后 60 秒保持 2.0，防止高胜率赔率下的胜者诅咒。
        if bucket == "300-60" {
            2.5
        } else {
            2.0
        }
    }

    /// 计算与决策层完全一致的有符号 z 值，供观测记录与经验桶查询复用。
    pub fn z_signed(self, input: &Input) -> Option<f64> {
        if !input.reference_px.is_finite()
            || input.reference_px <= 0.0
            || !input.open_ref.is_finite()
            || input.open_ref <= 0.0
            || !input.sig_sec.is_finite()
            || input.sig_sec <= 0.0
            || !input.secs_left.is_finite()
        {
            return None;
        }
        let lag = if input.cl_lag_secs.is_finite() {
            (input.cl_lag_secs - 0.5).clamp(0.0, 10.0)
        } else {
            0.0
        };
        let t_eff = (input.secs_left + lag).max(0.5);
        let horizon = if t_eff < 60.0 && input.reference_locked {
            (t_eff.powi(3) / (3.0 * 3600.0)).sqrt()
        } else {
            (t_eff - 40.0).max(8.0).sqrt()
        };
        let sd = (input.reference_px * input.sig_sec * horizon).max(self.sd_floor);
        Some((input.reference_px - input.open_ref) / sd)
    }

    pub fn evaluate(self, input: &Input) -> Decision {
        if !(0.8..=299.0).contains(&input.secs_left) {
            return Decision::Skip("回合时间不在判断窗口".to_owned());
        }
        if input.already_ordered || input.has_inflight {
            return Decision::Skip("本回合已有下单或在途订单".to_owned());
        }
        if input
            .seconds_since_attempt
            .is_some_and(|seconds| seconds < 1.5)
        {
            return Decision::Skip("距上次尝试不足 1.5 秒".to_owned());
        }
        if input.secs_left < self.min_secs {
            return Decision::Skip("剩余时间不足".to_owned());
        }
        if input.secs_left > self.max_secs {
            return Decision::Skip("开盘初期噪点窗口跳过".to_owned());
        }
        if input.risk_paused {
            return Decision::Skip("风控暂停".to_owned());
        }
        if !input.open_ref_reliable {
            return Decision::Skip("开盘基准不可靠".to_owned());
        }
        let bucket = time_bucket(input.secs_left).expect("时间已在窗口内");
        let reference = match finite_positive(input.reference_px, "结算参考价") {
            Ok(value) => value,
            Err(decision) => return decision,
        };
        let open_ref = match finite_positive(input.open_ref, "开盘基准") {
            Ok(value) => value,
            Err(decision) => return decision,
        };
        let live_px = match finite_positive(input.live_px, "现货现价") {
            Ok(value) => value,
            Err(decision) => return decision,
        };
        let sig_sec = match finite_positive(input.sig_sec, "秒级波动") {
            Ok(value) => value,
            Err(decision) => return decision,
        };
        let z_signed = match self.z_signed(input) {
            Some(value) if value.is_finite() => value,
            _ => return Decision::Skip("z值计算无效".to_owned()),
        };
        let z = z_signed.abs();
        let z_bucket = z_bucket(z).expect("z 已通过有限值检查");
        let side = if z_signed >= 0.0 {
            Side::Up
        } else {
            Side::Down
        };
        // 现货方向必须与参考价一致，防止最后 60 秒 TWAP 残余惯性撞上现货反转。
        let spot_agrees = match side {
            Side::Up => live_px > open_ref,
            Side::Down => live_px < open_ref,
        };
        if !spot_agrees {
            return Decision::Skip("现货与参考价方向背离".to_owned());
        }
        let p_model_up = norm_cdf(z_signed).clamp(0.001, 0.999);
        let p_model = if side == Side::Up {
            p_model_up
        } else {
            1.0 - p_model_up
        };
        let p_lead = input
            .empirical
            .and_then(|stats| stats.bayesian_posterior(p_model, self.prior_strength))
            .map_or(p_model, |posterior| p_model.min(posterior));
        let ask = match side {
            Side::Up => input.up_ask,
            Side::Down => input.down_ask,
        };
        if !ask.is_finite() || ask < self.min_ask || ask > self.max_ask {
            return Decision::Skip("卖一价格不在安全区间".to_owned());
        }
        if p_model - ask > self.max_divergence {
            return Decision::Skip("模型与盘口分歧过大（防逆向选择）".to_owned());
        }
        let unit = ask + self.fee_rate * ask * (1.0 - ask) + self.execution_buffer;
        let net = 1.0 - unit;
        let ev = p_lead - unit;
        let z_need = self.z_need(bucket);
        if z < z_need || net < self.min_net || ev < self.min_ev {
            return Decision::Skip(format!(
                "门槛未满足 z={z:.3}/{z_need:.3} net={net:.4} ev={ev:.4} ({bucket}/{z_bucket})"
            ));
        }
        let levels = match side {
            Side::Up => input.up_depth.as_slice(),
            Side::Down => input.down_depth.as_slice(),
        };
        let target_usdt = self.target_notional(input, ask, unit, p_lead);
        let Some(fill) = walk_depth(
            levels,
            ask,
            target_usdt,
            input.min_shares,
            input.available_cash,
            p_lead,
            self,
        ) else {
            return Decision::Skip("盘口深度不足或净利不合格".to_owned());
        };
        if fill.max_cost > input.available_cash + 1e-9 {
            return Decision::Skip("可用现金不足下单成本".to_owned());
        }
        Decision::Ready(Candidate {
            slug: input.slug.clone(),
            side,
            amount: fill.amount,
            shares: fill.shares,
            max_cost: fill.max_cost,
            limit_price: fill.limit_price,
            ask,
            secs_left: input.secs_left,
            open_ref,
            live_px,
            gap: (reference - open_ref).abs(),
            z,
            mom10: input.mom10,
            sig_sec,
            p_model,
            p_lead,
            ev: p_lead - fill.unit_cost,
            ask_up: input.up_ask,
            ask_down: input.down_ask,
            bid_up: input.up_bid,
            bid_down: input.down_bid,
            cl_binance_diff: input.cl_binance_diff,
        })
    }

    fn target_notional(self, input: &Input, ask: f64, unit_top: f64, p_lead: f64) -> Option<f64> {
        if !self.kelly_fraction.is_finite() || self.kelly_fraction <= 0.0 {
            return None;
        }
        let bankroll = input.available_cash.max(0.0);
        let f_star = (p_lead - unit_top).max(0.0) / (1.0 - unit_top).max(0.03);
        let kelly_usdt = bankroll * self.kelly_fraction * f_star;
        let min_notional = input.min_shares * ask;
        let cap = self.max_order_usdt.max(min_notional);
        Some(kelly_usdt.clamp(min_notional, cap))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Fill {
    amount: f64,
    shares: f64,
    max_cost: f64,
    limit_price: f64,
    unit_cost: f64,
}

fn floor_2dp(value: f64) -> f64 {
    ((value + 1e-12) * 100.0).floor() / 100.0
}

fn ceil_2dp(value: f64) -> f64 {
    ((value - 1e-12) * 100.0).ceil() / 100.0
}

fn walk_depth(
    levels: &[DepthLevel],
    ask: f64,
    target_usdt: Option<f64>,
    min_shares: f64,
    available_cash: f64,
    p_lead: f64,
    config: Config,
) -> Option<Fill> {
    if levels.is_empty()
        || !min_shares.is_finite()
        || min_shares <= 0.0
        || !available_cash.is_finite()
        || available_cash <= 0.05
    {
        return None;
    }
    let min_shares = ceil_2dp(min_shares);
    // 第一遍：收集连续合格档位，确保每一档的最坏限价均满足 min_net 与 min_ev。
    let mut eligible: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut total_eligible_usdt = 0.0;
    let mut total_eligible_shares = 0.0;
    for level in levels {
        if !level.price.is_finite()
            || !level.usdt.is_finite()
            || level.usdt <= 0.0
            || level.price < ask
            || level.price > ask + config.walk_max
            || level.price > config.max_ask
        {
            break;
        }
        let level_limit = (((level.price / config.tick_size).round() + 1.0) * config.tick_size)
            .min(0.99)
            .min(1.0 - config.tick_size);
        let worst_cost = level_limit
            + config.fee_rate * level_limit * (1.0 - level_limit)
            + config.execution_buffer;
        if level_limit + 1e-9 < level.price
            || p_lead - worst_cost < config.min_ev
            || 1.0 - worst_cost < config.min_net
        {
            break;
        }
        total_eligible_usdt += level.usdt;
        total_eligible_shares += level.usdt / level.price;
        eligible.push((level.price, level.usdt, level_limit, worst_cost));
    }
    if eligible.is_empty() || total_eligible_shares + 1e-9 < min_shares {
        return None;
    }

    // 计算目标份额（向下取整到 0.01 股，确保与实盘下单精度完全一致）。
    let desired_shares = match target_usdt {
        None => min_shares,
        Some(target) => {
            if !target.is_finite() || target <= 0.0 {
                return None;
            }
            let depth_cap_usdt = (total_eligible_usdt * config.max_depth_fraction.clamp(0.05, 1.0))
                .max(min_shares * ask);
            let effective_usdt = target.min(depth_cap_usdt).min(total_eligible_usdt);
            // 先按目标名义本金遍历合格档位得到原始可吃份额，并受现金约束。
            let mut acc_usdt = 0.0;
            let mut acc_shares = 0.0;
            let mut max_worst = eligible[0].3;
            for &(price, usdt, _, worst_cost) in &eligible {
                let take_usdt = (effective_usdt - acc_usdt).max(0.0).min(usdt);
                if take_usdt <= 0.0 {
                    break;
                }
                acc_usdt += take_usdt;
                acc_shares += take_usdt / price;
                max_worst = worst_cost;
                if acc_usdt + 1e-9 >= effective_usdt {
                    break;
                }
            }
            let cash_capped_shares = ((available_cash - 0.05).max(0.0)) / max_worst;
            let shares = floor_2dp(acc_shares.min(cash_capped_shares));
            if shares < min_shares {
                min_shares
            } else {
                shares
            }
        }
    };
    if desired_shares > total_eligible_shares + 1e-9 {
        return None;
    }

    // 第二遍：按精确 `desired_shares` 核算吃单成本、手续费与最坏限价。
    let mut remaining = desired_shares;
    let mut amount = 0.0;
    let mut total_fee = 0.0;
    let mut limit_price = eligible[0].2;
    let mut worst_cost = eligible[0].3;
    for &(price, usdt, level_limit, level_worst) in &eligible {
        if remaining <= 1e-9 {
            break;
        }
        let take_shares = remaining.min(usdt / price);
        let take_usdt = take_shares * price;
        amount += take_usdt;
        total_fee += take_usdt * config.fee_rate * (1.0 - price);
        remaining -= take_shares;
        limit_price = level_limit;
        worst_cost = level_worst;
    }
    if remaining > 1e-9 {
        return None;
    }
    let unit_cost = (amount + total_fee) / desired_shares + config.execution_buffer;
    if p_lead - worst_cost < config.min_ev
        || 1.0 - worst_cost < config.min_net
        || p_lead - unit_cost < config.min_ev
    {
        return None;
    }
    Some(Fill {
        amount,
        shares: desired_shares,
        max_cost: desired_shares * worst_cost + 0.05,
        limit_price,
        unit_cost,
    })
}

fn finite_positive(value: f64, name: &str) -> Result<f64, Decision> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(Decision::Skip(format!("{name}无效")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> Input {
        Input {
            slug: "btc-updown-5m-1000".to_owned(),
            now_secs: 1200,
            secs_left: 120.0,
            cl_lag_secs: 0.5,
            open_ref: 100.0,
            live_px: 110.0,
            reference_px: 110.0,
            reference_locked: false,
            sig_sec: 0.0001,
            mom10: 1.0,
            cl_binance_diff: 0.0,
            up_ask: 0.78,
            down_ask: 0.22,
            up_bid: 0.77,
            down_bid: 0.21,
            up_depth: vec![DepthLevel {
                price: 0.78,
                usdt: 200.0,
            }],
            down_depth: vec![DepthLevel {
                price: 0.22,
                usdt: 200.0,
            }],
            open_ref_reliable: true,
            empirical: None,
            available_cash: 1000.0,
            uptime_secs: 300.0,
            already_ordered: false,
            has_inflight: false,
            seconds_since_attempt: Some(2.0),
            risk_paused: false,
            min_shares: 5.0,
        }
    }

    #[test]
    fn calculates_prompt_buckets_and_fee() {
        assert_eq!(time_bucket(60.0), Some("60-30"));
        assert_eq!(time_bucket(60.1), Some("300-60"));
        assert_eq!(z_bucket(4.0), Some("4-6"));
        assert!((fee(0.8) - 0.008).abs() < 1e-12);
    }

    #[test]
    fn bayesian_posterior_never_suffocates_perfect_cells_but_discounts_losing_cells() {
        let perfect = EmpiricalStats {
            observations: 30,
            rounds: 30,
            wins: 30,
        };
        let post_perfect = perfect.bayesian_posterior(0.995, 20.0).unwrap();
        assert!(post_perfect >= 0.995);

        let weak = EmpiricalStats {
            observations: 20,
            rounds: 20,
            wins: 14,
        };
        let post_weak = weak.bayesian_posterior(0.99, 20.0).unwrap();
        assert!(post_weak < 0.85, "got {post_weak}");
    }

    #[test]
    fn automated_kelly_scales_order_within_cap_and_depth_limit() {
        let decision = Config::default().evaluate(&input());
        let Decision::Ready(candidate) = decision else {
            panic!("expected ready candidate: {decision:?}");
        };
        assert_eq!(candidate.side, Side::Up);
        assert!(candidate.shares > 5.0);
        assert!(candidate.amount <= 30.0 + 1e-6);
        assert!((candidate.shares * 100.0 - (candidate.shares * 100.0).round()).abs() < 1e-9);
    }

    #[test]
    fn zero_kelly_mode_places_exact_min_shares() {
        let cfg = Config {
            kelly_fraction: 0.0,
            ..Config::default()
        };
        let Decision::Ready(candidate) = cfg.evaluate(&input()) else {
            panic!("expected min-share candidate");
        };
        assert!((candidate.shares - 5.0).abs() < 1e-12);
    }

    #[test]
    fn anti_toxic_blocks_low_ask_high_divergence_early_window_and_spot_disagreement() {
        // 1. 低卖一逆向选择（ask < 0.70）
        let mut low_ask = input();
        low_ask.up_ask = 0.43;
        low_ask.up_depth = vec![DepthLevel {
            price: 0.43,
            usdt: 200.0,
        }];
        assert!(matches!(
            Config::default().evaluate(&low_ask),
            Decision::Skip(_)
        ));

        // 2. 模型与盘口分歧过大（p_model=0.999, ask=0.72 -> diff=0.279 > 0.25）
        let mut high_div = input();
        high_div.up_ask = 0.72;
        high_div.up_depth = vec![DepthLevel {
            price: 0.72,
            usdt: 200.0,
        }];
        assert!(matches!(
            Config::default().evaluate(&high_div),
            Decision::Skip(_)
        ));

        // 3. 过高卖一（ask > 0.97）
        let mut high_ask = input();
        high_ask.up_ask = 0.98;
        high_ask.up_depth = vec![DepthLevel {
            price: 0.98,
            usdt: 200.0,
        }];
        assert!(matches!(
            Config::default().evaluate(&high_ask),
            Decision::Skip(_)
        ));

        // 4. 开盘前 60 秒（secs_left > 240）
        let mut early = input();
        early.secs_left = 250.0;
        assert!(matches!(
            Config::default().evaluate(&early),
            Decision::Skip(_)
        ));

        // 5. 现货方向与 TWAP 参考价背离
        let mut diverge = input();
        diverge.secs_left = 20.0;
        diverge.reference_locked = true;
        diverge.reference_px = 105.0;
        diverge.live_px = 99.0;
        assert!(matches!(
            Config::default().evaluate(&diverge),
            Decision::Skip(_)
        ));
    }

    #[test]
    fn graceful_depth_walk_scales_down_instead_of_skipping_when_depth_above_min_shares() {
        let mut row = input();
        row.up_depth = vec![DepthLevel {
            price: 0.78,
            usdt: 16.0,
        }];
        let Decision::Ready(candidate) = Config::default().evaluate(&row) else {
            panic!("should gracefully size down to available depth");
        };
        assert!(candidate.shares >= 5.0);
        // 16 * 0.50 = 8.0 USDT -> 10.25 shares
        assert!(candidate.amount <= 8.0 + 1e-6);
    }

    #[test]
    fn minimum_shares_require_cash_for_worst_limit_and_fee() {
        let mut row = input();
        row.available_cash = 3.90;
        assert!(matches!(
            Config::default().evaluate(&row),
            Decision::Skip(_)
        ));
        row.available_cash = 4.20;
        let Decision::Ready(candidate) = Config::default().evaluate(&row) else {
            panic!("minimum-share order should fit the cash reserve");
        };
        assert!((candidate.shares - 5.0).abs() < 1e-9);
        assert!(candidate.max_cost <= row.available_cash);
    }

    #[test]
    fn unlocked_reference_in_last_minute_does_not_shrink_variance_by_t_cubed() {
        let cfg = Config::default();
        let mut locked = input();
        locked.secs_left = 20.0;
        locked.sig_sec = 0.01;
        locked.reference_px = 105.0;
        locked.reference_locked = true;
        let mut unlocked = locked.clone();
        unlocked.reference_locked = false;
        assert!(cfg.z_signed(&locked).unwrap() > cfg.z_signed(&unlocked).unwrap());
    }

    #[test]
    fn perfect_empirical_cell_allows_high_ask_trades() {
        let mut row = input();
        row.secs_left = 30.0;
        row.reference_locked = true;
        row.up_ask = 0.94;
        row.up_depth = vec![DepthLevel {
            price: 0.94,
            usdt: 300.0,
        }];
        row.empirical = Some(EmpiricalStats {
            observations: 30,
            rounds: 30,
            wins: 30,
        });
        let Decision::Ready(candidate) = Config::default().evaluate(&row) else {
            panic!("30/30 cell must not be suffocated at ask=0.94");
        };
        assert!(candidate.p_lead > 0.99);
    }
}
