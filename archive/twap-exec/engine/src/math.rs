/// 标准正态 CDF，与 Python `math.erf` 同一公式。
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x / std::f64::consts::SQRT_2))
}

/// 剩余 m 个未知报告的布朗方差因子。m <= 0 时为 0。
pub fn brownian_variance_factor(m: i64) -> f64 {
    if m <= 0 {
        0.0
    } else {
        let m = m as f64;
        (m + 1.0) * (2.0 * m + 1.0) / (6.0 * m)
    }
}

/// 成交价加上实测手续费：费率 × 价格 × (1 − 价格)。没有额外滑点。
pub fn all_in_cost(price: f64, fee_rate: f64) -> f64 {
    price + fee_rate * price * (1.0 - price)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_golden_values() {
        let cdf = norm_cdf(2.5);
        assert!((cdf - 0.993_790_334_674_223_8).abs() < 1e-15, "{cdf}");
        assert!((brownian_variance_factor(60) - 20.502_777_777_777_776).abs() < 1e-12);
        assert_eq!(brownian_variance_factor(0), 0.0);
        assert_eq!(brownian_variance_factor(-3), 0.0);
        let cost = all_in_cost(0.90, 0.07);
        assert!((cost - 0.9063).abs() < 1e-12, "{cost}");
    }
}
