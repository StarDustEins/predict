use rust_decimal::Decimal;
use rust_decimal::RoundingStrategy;

use crate::math::{all_in_cost, norm_cdf};

pub const STRATEGY_NAME: &str = "twap-settlement-live";
pub const DECISION_LO: i64 = 120;
pub const DECISION_HI: i64 = 180;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Yes,
    No,
}

impl Side {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yes => "YES",
            Self::No => "NO",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub slug: String,
    pub second: i64,
    pub z: f64,
    pub fee_rate: f64,
    pub up_ask: f64,
    pub down_ask: f64,
    pub up_quote_event_ms: i64,
    pub down_quote_event_ms: i64,
    pub up_quote_age_ms: i64,
    pub down_quote_age_ms: i64,
    pub strike: f64,
    pub opening_twap: f64,
    pub mean_final: f64,
    pub sigma_final: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Signal {
    pub slug: String,
    pub second: i64,
    pub side: Side,
    pub p_up: f64,
    pub p_side: f64,
    pub entry_cost: f64,
    pub expected_roi: f64,
    pub quote_event_ms: i64,
    pub shares: f64,
    pub z: f64,
    pub reason: String,
    pub strike: f64,
    pub opening_twap: f64,
    pub fee_rate: f64,
    pub mean_final: f64,
    pub sigma_final: f64,
}

#[derive(Clone, Debug)]
pub struct SettlementStrategy {
    pub min_p: f64,
    pub max_cost: f64,
    pub slippage: f64,
    pub vol_multiplier: f64,
    pub shares: f64,
    pub max_quote_age_ms: i64,
}

impl Default for SettlementStrategy {
    fn default() -> Self {
        Self {
            min_p: 0.955,
            max_cost: 0.95,
            slippage: 0.0,
            vol_multiplier: 2.0,
            shares: 5.0,
            max_quote_age_ms: 250,
        }
    }
}

impl SettlementStrategy {
    /// 单秒判断。实盘用第一次 `Ok`，回测才在多秒之间挑最高期望。
    pub fn evaluate(&self, row: &Row) -> Result<Signal, String> {
        if !(DECISION_LO..=DECISION_HI).contains(&row.second) {
            return Err("窗口外".to_owned());
        }
        let age = row.up_quote_age_ms.max(row.down_quote_age_ms);
        if row.up_quote_event_ms != row.down_quote_event_ms {
            return Err("盘口不同步".to_owned());
        }
        if age > self.max_quote_age_ms {
            return Err(format!("报价过期 {age}ms"));
        }
        if !row.z.is_finite() {
            return Err("z无效".to_owned());
        }
        let p_up = norm_cdf(row.z / self.vol_multiplier);
        let side = if p_up >= 0.5 { Side::Yes } else { Side::No };
        let p_side = p_up.max(1.0 - p_up);
        let ask = match side {
            Side::Yes => row.up_ask,
            Side::No => row.down_ask,
        };
        let cost = all_in_cost(ask, row.fee_rate) + self.slippage;
        if p_side < self.min_p || cost > self.max_cost || cost >= 1.0 || p_side <= cost {
            return Err(format!(
                "未通过 p={p_side:.4} cost={cost:.4} z={:.2} age={age}ms",
                row.z
            ));
        }
        let expected_roi = p_side / cost - 1.0;
        Ok(Signal {
            reason: format!(
                "sec={} p={p_side:.4} cost={cost:.4} ev={expected_roi:.2}% z={:.3}",
                row.second, row.z
            ),
            slug: row.slug.clone(),
            second: row.second,
            side,
            p_up,
            p_side,
            entry_cost: cost,
            expected_roi,
            quote_event_ms: row.up_quote_event_ms,
            shares: self.shares,
            z: row.z,
            strike: row.strike,
            opening_twap: row.opening_twap,
            fee_rate: row.fee_rate,
            mean_final: row.mean_final,
            sigma_final: row.sigma_final,
        })
    }

    /// 回测口径：每个市场只留期望收益最高的一秒。实盘执行不要调用它。
    pub fn select_best(&self, rows: &[Row]) -> Vec<Signal> {
        let mut best: Vec<Signal> = Vec::new();
        for row in rows {
            let Ok(signal) = self.evaluate(row) else {
                continue;
            };
            if let Some(previous) = best.iter_mut().find(|item| item.slug == signal.slug) {
                if signal.expected_roi > previous.expected_roi {
                    *previous = signal;
                }
            } else {
                best.push(signal);
            }
        }
        best.sort_by(|left, right| {
            left.slug
                .cmp(&right.slug)
                .then(left.second.cmp(&right.second))
        });
        best
    }
}

/// 买入限价：卖一加 1 分，四舍五入到分，并且不超过 0.99。
pub fn limit_price(ask: Decimal) -> Decimal {
    let tick = Decimal::new(1, 2);
    let cap = Decimal::new(99, 2);
    let bumped = (ask + tick).round_dp_with_strategy(2, RoundingStrategy::MidpointAwayFromZero);
    if bumped < cap {
        bumped
    } else {
        cap
    }
}

/// 官方结算。价格必须是 (1, 0) 或 (0, 1)，并且有一个状态是 resolved。
pub fn official_up(
    closed: bool,
    yes_price: Decimal,
    no_price: Decimal,
    resolution_status: Option<&str>,
    uma_status: Option<&str>,
) -> Option<bool> {
    if !closed {
        return None;
    }
    let up = if yes_price == Decimal::ONE && no_price == Decimal::ZERO {
        true
    } else if yes_price == Decimal::ZERO && no_price == Decimal::ONE {
        false
    } else {
        return None;
    };
    let resolved = [resolution_status, uma_status]
        .into_iter()
        .flatten()
        .any(|status| status.eq_ignore_ascii_case("resolved"));
    resolved.then_some(up)
}

/// 未成交的 FAK 不占预算。其他异常仍占预算。
pub fn status_reserves_budget(status: &str) -> bool {
    !matches!(status, "no_ask" | "price_blocked" | "rejected")
}

pub fn order_error_status(message: &str) -> &'static str {
    if message
        .to_ascii_lowercase()
        .contains("no orders found to match")
    {
        "rejected"
    } else {
        "error"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> Row {
        Row {
            slug: "btc-updown-5m-1000".to_owned(),
            second: 120,
            z: 5.0,
            fee_rate: 0.07,
            up_ask: 0.90,
            down_ask: 0.90,
            up_quote_event_ms: 123,
            down_quote_event_ms: 123,
            up_quote_age_ms: 100,
            down_quote_age_ms: 100,
            strike: 100.0,
            opening_twap: 100.0,
            mean_final: 101.0,
            sigma_final: 1.0,
        }
    }

    #[test]
    fn evaluates_fee_only_cost_and_rejects_the_python_cases() {
        let strategy = SettlementStrategy::default();
        assert!((strategy.min_p - 0.955).abs() < 1e-12);
        assert!((strategy.max_cost - 0.95).abs() < 1e-12);
        let signal = strategy.evaluate(&row()).unwrap();
        assert_eq!(signal.side, Side::Yes);
        assert!((signal.entry_cost - 0.9063).abs() < 1e-12);
        assert!((signal.expected_roi - (signal.p_side / 0.9063 - 1.0)).abs() < 1e-12);
        assert_eq!(signal.shares, 5.0);
        assert!(strategy
            .evaluate(&{
                let mut row = row();
                row.second = 195;
                row
            })
            .is_err());
        assert!(strategy
            .evaluate(&{
                let mut row = row();
                row.down_quote_event_ms = 124;
                row
            })
            .is_err());
        assert!(strategy
            .evaluate(&{
                let mut row = row();
                row.up_quote_age_ms = 251;
                row
            })
            .is_err());
        assert!(strategy
            .evaluate(&{
                let mut row = row();
                row.up_ask = 0.985;
                row
            })
            .is_err());
        assert!(strategy
            .evaluate(&{
                let mut row = row();
                row.z = 1.0;
                row
            })
            .is_err());
    }

    #[test]
    fn backtest_select_keeps_the_highest_roi_but_live_evaluate_does_not() {
        let strategy = SettlementStrategy::default();
        let mut early = row();
        early.z = 4.8;
        let mut later = row();
        later.second = 150;
        later.up_ask = 0.85;
        let mut other = row();
        other.slug = "btc-updown-5m-1300".to_owned();
        other.second = 180;
        other.z = -5.0;
        let selected = strategy.select_best(&[early.clone(), later, other]);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].second, 150);
        assert_eq!(selected[1].side, Side::No);
        assert_eq!(strategy.evaluate(&early).unwrap().second, 120);
    }

    #[test]
    fn limit_price_stays_on_the_cent_and_caps_at_99() {
        let ask = Decimal::from_str_exact("0.93").unwrap();
        assert_eq!(limit_price(ask), Decimal::from_str_exact("0.94").unwrap());
        let noisy = Decimal::from_f64_retain(0.93).unwrap();
        assert_eq!(limit_price(noisy), Decimal::from_str_exact("0.94").unwrap());
        assert_eq!(
            limit_price(Decimal::from_str_exact("0.985").unwrap()),
            Decimal::from_str_exact("0.99").unwrap()
        );
    }

    #[test]
    fn unmatched_fak_does_not_reserve_budget() {
        assert_eq!(
            order_error_status("no orders found to match with FAK order"),
            "rejected"
        );
        assert!(!status_reserves_budget("rejected"));
        assert!(status_reserves_budget("error"));
        assert!(status_reserves_budget("filled"));
        assert!(status_reserves_budget("submitting"));
    }

    #[test]
    fn official_result_needs_a_resolved_status() {
        assert_eq!(
            official_up(true, Decimal::ONE, Decimal::ZERO, None, Some("resolved")),
            Some(true)
        );
        assert_eq!(
            official_up(true, Decimal::ZERO, Decimal::ONE, Some("Resolved"), None),
            Some(false)
        );
        assert_eq!(
            official_up(true, Decimal::ONE, Decimal::ZERO, None, None),
            None
        );
        assert_eq!(
            official_up(false, Decimal::ONE, Decimal::ZERO, None, Some("resolved")),
            None
        );
    }
}
