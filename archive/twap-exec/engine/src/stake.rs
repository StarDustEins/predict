use rust_decimal::Decimal;
use rust_decimal::RoundingStrategy;

/// 赢的一边收回份额，亏的一边失去实际付出的 USDC。
pub fn cash_pnl(side_yes: bool, spent: Decimal, shares: Decimal, up: bool) -> Decimal {
    let win = side_yes == up;
    if win {
        shares - spent
    } else {
        -spent
    }
}

/// 每笔固定为基础投入。已实现盈亏只用于记录，不改变下单金额。
pub fn next_stake(base: Decimal, _realized_pnl: Decimal) -> Decimal {
    base
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StakePlan {
    pub amount: Decimal,
    /// 计划金额高于余额。为真时按下单余额封顶，并让交易所把手续费算进这笔余额。
    pub full_balance: bool,
}

/// 余额达到计划金额就按这个固定金额下。不够就跳过，不把余额拆碎下出去。
pub fn sized_stake(planned: Decimal, collateral: Decimal) -> Option<StakePlan> {
    if planned <= Decimal::ZERO || collateral < planned {
        return None;
    }
    Some(StakePlan {
        amount: planned,
        full_balance: false,
    })
}

/// 市价买单的付出金额最多两位小数。计划金额四舍五入到分；全额下单则截断，避免超出余额。
pub fn order_usdc(amount: Decimal, full_balance: bool) -> Option<Decimal> {
    let cents = if full_balance {
        amount.trunc_with_scale(2)
    } else {
        amount.round_dp_with_strategy(2, RoundingStrategy::MidpointAwayFromZero)
    };
    if cents <= Decimal::ZERO {
        None
    } else {
        Some(cents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dec(text: &str) -> Decimal {
        Decimal::from_str_exact(text).unwrap()
    }

    #[test]
    fn profit_and_loss_leave_the_stake_fixed() {
        let fills = [
            (true, "0.999996", "1.166042", true),
            (false, "0.999998", "1.204817", false),
            (false, "0.999989", "1.075257", false),
            (false, "0.999994", "1.086950", false),
        ];
        let pnl = fills
            .into_iter()
            .map(|(side_yes, spent, shares, up)| cash_pnl(side_yes, dec(spent), dec(shares), up))
            .sum::<Decimal>();
        assert_eq!(pnl, dec("0.533089"));
        assert_eq!(next_stake(dec("5"), pnl), dec("5"));
        let loss = cash_pnl(true, dec("5"), dec("4"), false);
        assert_eq!(loss, dec("-5"));
        assert_eq!(next_stake(dec("5"), loss), dec("5"));
    }

    #[test]
    fn balance_below_the_fixed_amount_skips() {
        let planned = dec("5");
        assert_eq!(
            sized_stake(planned, dec("13.106198")),
            Some(StakePlan {
                amount: planned,
                full_balance: false
            })
        );
        assert_eq!(
            sized_stake(planned, dec("5")),
            Some(StakePlan {
                amount: planned,
                full_balance: false
            })
        );
        assert_eq!(sized_stake(planned, dec("4.99")), None);
        assert_eq!(sized_stake(planned, dec("2.795118")), None);
        assert_eq!(sized_stake(planned, Decimal::ZERO), None);
    }

    #[test]
    fn market_buy_amount_uses_cents() {
        assert_eq!(order_usdc(dec("10.266545"), false), Some(dec("10.27")));
        assert_eq!(order_usdc(dec("10.264"), false), Some(dec("10.26")));
        assert_eq!(order_usdc(dec("9.123456"), true), Some(dec("9.12")));
        assert_eq!(order_usdc(dec("8.5"), true), Some(dec("8.50")));
        assert_eq!(order_usdc(dec("0.004"), true), None);
    }
}
