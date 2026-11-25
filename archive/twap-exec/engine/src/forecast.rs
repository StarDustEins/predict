use crate::book::PricePoint;
use crate::math::brownian_variance_factor;

#[derive(Clone, Debug, PartialEq)]
pub struct Forecast {
    pub mean_final: f64,
    pub sigma_final: f64,
    pub z: f64,
    pub current_spot: f64,
    pub current_twap: f64,
    pub twap_reconstruction_delta: f64,
    pub vol1s: f64,
    pub known_reports: usize,
    pub unknown_reports: i64,
    pub latest_feed_second: i64,
    pub feed_lag_seconds: i64,
}

/// 因果 60 秒 TWAP 预测。`spot` 和 `twap` 必须已经按 feed 时间排序，并且只含决策前收到的点。
pub fn settlement_forecast(
    spot: &[&PricePoint],
    twap: &[&PricePoint],
    end: i64,
    decision: i64,
    strike: f64,
) -> Option<Forecast> {
    if spot.len() < 120 || twap.is_empty() {
        return None;
    }
    let common = (spot.last()?.feed_ms / 1000).min(twap.last()?.feed_ms / 1000);
    let common_ms = common * 1000;
    let spot_aligned = spot.iter().any(|point| point.feed_ms == common_ms);
    let twap_aligned = twap
        .iter()
        .rev()
        .find(|point| point.feed_ms == common_ms)
        .map(|point| point.value);
    let (true, Some(twap_aligned)) = (spot_aligned, twap_aligned) else {
        return None;
    };
    let mut through = Vec::new();
    for point in spot {
        if point.feed_ms <= common_ms {
            through.push(point.value);
        }
    }
    if through.len() < 60 {
        return None;
    }
    let reconstruction = mean(&through[through.len() - 60..])?;
    let delta = twap_aligned - reconstruction;
    let tail: Vec<f64> = spot
        .iter()
        .rev()
        .take(301)
        .map(|point| point.value)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut log_returns = Vec::with_capacity(tail.len().saturating_sub(1));
    for pair in tail.windows(2) {
        if pair[0] <= 0.0 || pair[1] <= 0.0 {
            return None;
        }
        log_returns.push((pair[1] / pair[0]).ln());
    }
    if log_returns.len() < 120 {
        return None;
    }
    let vol = sample_std(&log_returns)?;
    let known: Vec<f64> = if decision >= end - 59 {
        spot.iter()
            .filter(|point| point.feed_ms >= (end - 59) * 1000 && point.feed_ms <= end * 1000)
            .map(|point| point.value)
            .collect()
    } else {
        Vec::new()
    };
    let known_sum: f64 = known.iter().sum();
    let unknown = 60 - known.len() as i64;
    let current_spot = spot.last()?.value;
    let mean_final = (known_sum + unknown as f64 * current_spot) / 60.0 + delta;
    let sigma = current_spot * vol * brownian_variance_factor(unknown).sqrt();
    let difference = mean_final - strike;
    let z = if sigma > 0.0 {
        difference / sigma
    } else if difference == 0.0 {
        0.0
    } else {
        difference.copysign(f64::INFINITY)
    };
    Some(Forecast {
        mean_final,
        sigma_final: sigma,
        z,
        current_spot,
        current_twap: twap.last()?.value,
        twap_reconstruction_delta: delta,
        vol1s: vol,
        known_reports: known.len(),
        unknown_reports: unknown,
        latest_feed_second: common,
        feed_lag_seconds: decision - common,
    })
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

fn sample_std(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut acc = 0.0;
    for value in values {
        let delta = value - mean;
        acc += delta * delta;
    }
    Some((acc / (values.len() - 1) as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(end_second: i64) -> Vec<PricePoint> {
        (0..=end_second)
            .map(|second| PricePoint {
                feed_ms: second * 1000,
                recv_ms: second * 1000,
                value: 100.0 + 0.01 * second as f64,
            })
            .collect()
    }

    #[test]
    fn matches_the_linear_python_fixture() {
        let points = line(399);
        let refs: Vec<&PricePoint> = points
            .iter()
            .filter(|point| point.recv_ms <= 200_000)
            .collect();
        let forecast = settlement_forecast(&refs, &refs, 400, 200, 101.0).unwrap();
        assert_eq!(forecast.known_reports, 0);
        assert_eq!(forecast.unknown_reports, 60);
        assert_eq!(forecast.latest_feed_second, 200);
        assert!((forecast.current_spot - 102.0).abs() < 1e-12);
        assert!(
            (forecast.mean_final - 102.295_000_000_000_02).abs() < 1e-9,
            "{}",
            forecast.mean_final
        );
        // numpy.std 与两遍求和的 f64 舍入差大约 1e-17，公式本身仍锁在这里。
        assert!(
            (forecast.vol1s - 5.674_281_497_625_346e-7).abs() < 1e-16,
            "{}",
            forecast.vol1s
        );
        assert!(
            (forecast.sigma_final - 0.000_262_070_055_769_967_3).abs() < 1e-12,
            "{}",
            forecast.sigma_final
        );
        assert!(
            (forecast.z - 4941.426_811_221_446).abs() < 1e-6,
            "{}",
            forecast.z
        );
    }

    #[test]
    fn missing_exact_second_refuses_the_forecast() {
        let mut points = line(200);
        points.retain(|point| point.feed_ms != 200_000);
        points.push(PricePoint {
            feed_ms: 200_500,
            recv_ms: 200_500,
            value: 102.0,
        });
        let refs: Vec<&PricePoint> = points.iter().collect();
        assert!(settlement_forecast(&refs, &refs, 400, 200, 101.0).is_none());
    }
}
