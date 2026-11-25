use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use twap_engine::{V3DepthLevel, V3Input};

/// Chainlink 1 秒回报在 60 秒窗口上的方差比开方（实测 VR60=2.184 -> sqrt≈1.48）。
const CHAINLINK_VR60_SQRT: f64 = 1.48;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Market {
    pub slug: String,
    pub start: i64,
    pub end: i64,
    pub tokens: [String; 2],
    pub fee_rate: f64,
    pub tick: f64,
    pub min_size: f64,
    #[serde(default)]
    pub neg_risk: bool,
}

#[derive(Clone, Default)]
pub struct Book {
    pub bids: BTreeMap<rust_decimal::Decimal, f64>,
    pub asks: BTreeMap<rust_decimal::Decimal, f64>,
    pub received_ms: i64,
    pub event_ms: i64,
    pub initialized: bool,
}

impl Book {
    pub fn update(&mut self, row: &Value, now_ms: i64) {
        if row["event_type"] == "book" {
            self.bids.clear();
            self.asks.clear();
            for (key, levels) in [("bids", &mut self.bids), ("asks", &mut self.asks)] {
                for level in row[key].as_array().into_iter().flatten() {
                    if let (Some(price), Some(size)) =
                        (decimal(&level["price"]), numeric(&level["size"]))
                    {
                        if size > 0.0 {
                            levels.insert(price, size);
                        }
                    }
                }
            }
            self.initialized = true;
        } else if self.initialized {
            if let (Some(price), Some(size)) = (decimal(&row["price"]), numeric(&row["size"])) {
                let levels = if row["side"] == "BUY" {
                    &mut self.bids
                } else {
                    &mut self.asks
                };
                if size == 0.0 {
                    levels.remove(&price);
                } else if size > 0.0 {
                    levels.insert(price, size);
                }
            }
        }
        self.received_ms = now_ms;
        self.event_ms = row["timestamp"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .unwrap_or(now_ms);
    }

    pub fn ask(&self) -> f64 {
        self.asks
            .first_key_value()
            .map_or(0.0, |(p, _)| p.to_string().parse().unwrap_or(0.0))
    }

    pub fn bid(&self) -> f64 {
        self.bids
            .last_key_value()
            .map_or(0.0, |(p, _)| p.to_string().parse().unwrap_or(0.0))
    }

    pub fn depth(&self) -> Vec<V3DepthLevel> {
        self.asks
            .iter()
            .map(|(p, size)| {
                let price = p.to_string().parse::<f64>().unwrap_or(0.0);
                V3DepthLevel {
                    price,
                    usdt: price * size,
                }
            })
            .collect()
    }
}

pub fn numeric(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .filter(|n| n.is_finite())
}

fn decimal(value: &Value) -> Option<rust_decimal::Decimal> {
    value.as_str()?.parse().ok()
}

#[derive(Clone, Default)]
pub struct Prices {
    pub chainlink: BTreeMap<i64, f64>,
    pub twap60: BTreeMap<i64, f64>,
    pub received_ms: i64,
    pub twap60_received_ms: i64,
    pub binance_mid: f64,
    pub binance_ms: i64,
    pub binance_history: VecDeque<(i64, f64)>,
    pub aligned_binance: Option<f64>,
    pub binance_vol: f64,
    pub basis: Option<f64>,
}

impl Prices {
    pub fn update_binance(&mut self, mid: f64, now_ms: i64) {
        if !mid.is_finite() || mid <= 0.0 {
            return;
        }
        self.binance_mid = mid;
        self.binance_ms = now_ms;
        if let Some(last) = self.binance_history.back_mut() {
            if last.0 == now_ms {
                last.1 = mid;
            } else if now_ms > last.0 {
                self.binance_history.push_back((now_ms, mid));
            }
        } else {
            self.binance_history.push_back((now_ms, mid));
        }
        while self
            .binance_history
            .front()
            .is_some_and(|(ts, _)| now_ms - *ts > 15_000)
        {
            self.binance_history.pop_front();
        }
    }

    /// 查找不晚于 `target_ms` 且间隔不超过 3 秒的最新 Binance 中间价，用于对齐 Chainlink 报价时刻。
    pub fn binance_at(&self, target_ms: i64) -> Option<f64> {
        self.binance_history
            .iter()
            .rev()
            .find(|(ts, _)| *ts <= target_ms && target_ms - *ts <= 3000)
            .map(|(_, mid)| *mid)
    }

    pub fn insert_spot(&mut self, feed_ms: i64, price: f64, now_ms: i64) {
        if feed_ms > now_ms + 1000 || price <= 0.0 || !price.is_finite() {
            return;
        }
        let second = feed_ms / 1000;
        // 按 feed 时间判新旧，迟到的历史点只能补历史，不能替换当前对齐价格。
        let latest = self.chainlink.last_key_value().map(|(s, _)| *s);
        self.chainlink.insert(second, price);
        if latest.is_none_or(|s| second >= s) {
            self.received_ms = now_ms;
            let aligned = self.binance_at(feed_ms).or_else(|| {
                (now_ms - self.binance_ms < 3000 && self.binance_mid > 0.0)
                    .then_some(self.binance_mid)
            });
            self.aligned_binance = aligned;
            if let Some(b_at_feed) = aligned {
                let sample = price - b_at_feed;
                self.basis = Some(
                    self.basis
                        .map_or(sample, |prev| prev * 0.9 + sample * 0.1),
                );
            }
        }
        self.chainlink.retain(|s, _| *s >= now_ms / 1000 - 1500);
    }

    pub fn insert_twap60(&mut self, feed_ms: i64, price: f64, now_ms: i64) {
        if feed_ms > now_ms + 1000 || price <= 0.0 || !price.is_finite() {
            return;
        }
        let second = feed_ms / 1000;
        self.twap60.insert(second, price);
        self.twap60_received_ms = now_ms;
        self.twap60.retain(|s, _| *s >= now_ms / 1000 - 1500);
    }

    /// 优先使用官方 60 秒 TWAP 精确开盘点；仅当允许回退时才退回到前 1 秒 TWAP 或 60 秒现货均值。
    pub fn opening(&self, start: i64, allow_fallback: bool) -> Option<(f64, usize, &'static str)> {
        if let Some(&exact) = self.twap60.get(&start) {
            return Some((exact, 60, "twap60_exact"));
        }
        if !allow_fallback {
            return None;
        }
        if let Some(&prev) = self.twap60.get(&(start - 1)) {
            return Some((prev, 60, "twap60_prev1s"));
        }
        let points: Vec<_> = self
            .chainlink
            .range(start - 60..start)
            .map(|(_, p)| *p)
            .collect();
        (points.len() >= 40).then(|| {
            (
                points.iter().sum::<f64>() / points.len() as f64,
                points.len(),
                "spot_mean",
            )
        })
    }

    /// 计算官方 60 秒 TWAP 与本地 60 点现货均值的重建残差，消除结算口径微差。
    pub fn twap_reconstruction_delta(&self) -> f64 {
        let Some((&last_twap_sec, _)) = self.twap60.last_key_value() else {
            return 0.0;
        };
        let Some((&last_cl_sec, _)) = self.chainlink.last_key_value() else {
            return 0.0;
        };
        let common = last_twap_sec.min(last_cl_sec);
        if (last_cl_sec - common).abs() > 10 {
            return 0.0;
        }
        let Some(&twap_val) = self.twap60.get(&common) else {
            return 0.0;
        };
        let mut sum = 0.0;
        let mut count = 0usize;
        for (_, &p) in self.chainlink.range(common - 59..=common) {
            sum += p;
            count += 1;
        }
        if count < 60 {
            return 0.0;
        }
        let delta = twap_val - sum / count as f64;
        if delta.is_finite() && delta.abs() < 50.0 {
            delta
        } else {
            0.0
        }
    }

    pub fn input(
        &self,
        market: &Market,
        books: [&Book; 2],
        opening: f64,
        clob_alive_ms: i64,
        now_ms: i64,
    ) -> Option<V3Input> {
        let (&last_sec, &chainlink) = self.chainlink.last_key_value()?;
        let live = if now_ms - last_sec * 1000 < 6000 && now_ms - self.received_ms < 6000 {
            if now_ms - self.binance_ms < 3000 {
                chainlink
                    + self
                        .aligned_binance
                        .map_or(0.0, |aligned| self.binance_mid - aligned)
            } else {
                chainlink
            }
        } else if now_ms - self.binance_ms < 10_000 {
            self.binance_mid + self.basis?
        } else {
            return None;
        };
        // CLOB WS 是增量推送，静默盘口不会每 3 秒产生变更；只要完成初始快照且 WS 链路存活即有效。
        if now_ms - clob_alive_ms > 25_000
            || books
                .iter()
                .any(|b| !b.initialized || b.received_ms - b.event_ms > 5000)
        {
            return None;
        }
        let now_sec = now_ms / 1000;
        let now = now_ms as f64 / 1000.0;
        let left = market.end as f64 - now;
        let cl_lag_secs = ((now_ms - last_sec * 1000) as f64 / 1000.0).max(0.0);

        let (reference, reference_locked) = if left < 60.0 {
            let observed_end = last_sec.min(market.end);
            let window_start = market.end - 59;
            let elapsed_expected = (observed_end - window_start + 1).max(0) as usize;
            let observed: Vec<f64> = if elapsed_expected > 0 {
                self.chainlink
                    .range(window_start..=observed_end)
                    .map(|(_, p)| *p)
                    .collect()
            } else {
                Vec::new()
            };
            if elapsed_expected > 0 && observed.len() as f64 >= elapsed_expected as f64 * 0.8 {
                let obs_mean = observed.iter().sum::<f64>() / observed.len() as f64;
                let known_weight = elapsed_expected.min(60) as f64;
                let unknown_weight = (60.0 - known_weight).max(0.0);
                let delta = self.twap_reconstruction_delta();
                (
                    (obs_mean * known_weight + live * unknown_weight) / 60.0 + delta,
                    true,
                )
            } else {
                (live, false)
            }
        } else {
            (live, false)
        };

        let points: Vec<(i64, f64)> = self
            .chainlink
            .range(now_sec - 300..=now_sec)
            .map(|(&s, &p)| (s, p))
            .collect();
        let cl_vol300 = realized_vol(&points);
        let short_start = now_sec - 60;
        let short_points: Vec<(i64, f64)> = points
            .iter()
            .copied()
            .filter(|(s, _)| *s >= short_start)
            .collect();
        let cl_vol60_vr = if short_points.len() >= 11 {
            realized_vol(&short_points) * CHAINLINK_VR60_SQRT
        } else {
            0.0
        };
        let binance_vol = if self.binance_vol > 0.0 {
            self.binance_vol
        } else {
            0.0008 / 60_f64.sqrt()
        };
        let sig_sec = binance_vol.max(cl_vol300).max(cl_vol60_vr) * 1.10;
        let mom10 = if points.len() >= 11 {
            points.last()?.1 - points[points.len() - 11].1
        } else {
            0.0
        };
        Some(V3Input {
            slug: market.slug.clone(),
            now_secs: now_sec,
            secs_left: left,
            cl_lag_secs,
            open_ref: opening,
            live_px: live,
            reference_px: reference,
            reference_locked,
            sig_sec,
            mom10,
            cl_binance_diff: chainlink - self.binance_mid,
            up_ask: books[0].ask(),
            down_ask: books[1].ask(),
            up_bid: books[0].bid(),
            down_bid: books[1].bid(),
            up_depth: books[0].depth(),
            down_depth: books[1].depth(),
            open_ref_reliable: true,
            empirical: None,
            available_cash: 0.0,
            uptime_secs: 0.0,
            already_ordered: false,
            has_inflight: false,
            seconds_since_attempt: None,
            risk_paused: false,
            min_shares: market.min_size,
        })
    }
}

fn realized_vol(points: &[(i64, f64)]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for pair in points.windows(2) {
        let dt = (pair[1].0 - pair[0].0) as f64;
        if dt > 0.0 && pair[0].1 > 0.0 && pair[1].1 > 0.0 {
            sum += (pair[1].1 / pair[0].1).ln().powi(2) / dt;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn depth_updates_delete_zero_sizes() {
        let mut book = Book::default();
        book.update(
            &json!({"event_type":"book","bids":[],"asks":[{"price":"0.75","size":"8"}]}),
            1000,
        );
        assert_eq!(book.depth()[0].usdt, 6.0);
        book.update(&json!({"side":"SELL","price":"0.75","size":"0"}), 1001);
        assert!(book.depth().is_empty());
    }

    #[test]
    fn aligns_binance_at_chainlink_feed_timestamp_and_updates_ewma_basis() {
        let mut prices = Prices::default();
        prices.update_binance(100.0, 2000);
        prices.update_binance(105.0, 3500);
        // Chainlink feed_ms=2000 晚 1.5 秒在 now_ms=3500 才到达
        prices.insert_spot(2000, 101.0, 3500);
        assert_eq!(prices.aligned_binance, Some(100.0));
        assert_eq!(prices.basis, Some(1.0));
        // 晚到的旧点不应覆盖当前对齐值
        prices.update_binance(108.0, 3600);
        prices.insert_spot(1000, 99.0, 3600);
        assert_eq!(prices.aligned_binance, Some(100.0));
    }

    #[test]
    fn opening_prefers_exact_twap60_and_falls_back_only_when_allowed() {
        let mut prices = Prices::default();
        for s in 240..300 {
            prices.insert_spot(s * 1000, 100.0, s * 1000 + 500);
        }
        assert!(prices.opening(300, false).is_none());
        let (fallback_px, n, src) = prices.opening(300, true).unwrap();
        assert!((fallback_px - 100.0).abs() < 1e-12);
        assert_eq!(n, 60);
        assert_eq!(src, "spot_mean");

        prices.insert_twap60(300_000, 101.25, 301_500);
        let (exact_px, _, exact_src) = prices.opening(300, false).unwrap();
        assert!((exact_px - 101.25).abs() < 1e-12);
        assert_eq!(exact_src, "twap60_exact");
    }

    #[test]
    fn last_minute_reference_applies_twap_delta_and_sets_locked_flag() {
        let mut prices = Prices::default();
        for s in 180..=270 {
            prices.insert_spot(s * 1000, 100.0, s * 1000 + 200);
        }
        // 官方 TWAP 比本地 60 点均值高 0.5
        prices.insert_twap60(270_000, 100.5, 270_300);
        let mut up = Book::default();
        let mut down = Book::default();
        up.update(
            &json!({"event_type":"book","bids":[{"price":"0.79","size":"10"}],"asks":[{"price":"0.80","size":"50"}],"timestamp":"270500"}),
            270_500,
        );
        down.update(
            &json!({"event_type":"book","bids":[{"price":"0.19","size":"10"}],"asks":[{"price":"0.20","size":"50"}],"timestamp":"270500"}),
            270_500,
        );
        let market = Market {
            slug: "btc-updown-5m-0".into(),
            start: 0,
            end: 300,
            tokens: ["u".into(), "d".into()],
            fee_rate: 0.05,
            tick: 0.01,
            min_size: 5.0,
            neg_risk: false,
        };
        let input = prices
            .input(&market, [&up, &down], 99.0, 270_500, 270_500)
            .unwrap();
        assert!(input.reference_locked);
        assert!((input.reference_px - 100.5).abs() < 1e-9);
        assert!((input.cl_lag_secs - 0.5).abs() < 1e-9);
    }
}
