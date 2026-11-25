use std::collections::{BTreeMap, HashMap, VecDeque};

#[derive(Clone, Debug, PartialEq)]
pub struct PricePoint {
    pub feed_ms: i64,
    pub recv_ms: i64,
    pub value: f64,
}

/// Chainlink 现货或 TWAP。按 feed 时间键保留，超过 4000 条时丢掉 20 分钟以前的点。
#[derive(Clone, Debug, Default)]
pub struct PriceBook {
    points: BTreeMap<i64, PricePoint>,
}

impl PriceBook {
    pub fn insert(&mut self, point: PricePoint) {
        let feed_ms = point.feed_ms;
        self.points.insert(feed_ms, point);
        if self.points.len() > 4000 {
            let cutoff = feed_ms - 20 * 60 * 1000;
            self.points.retain(|key, _| *key >= cutoff);
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// 精确时刻，否则取 `[feed_ms - tolerance, feed_ms)` 里最晚的一点。
    pub fn value_at(&self, feed_ms: i64, tolerance_ms: i64) -> Option<f64> {
        if let Some(point) = self.points.get(&feed_ms) {
            return Some(point.value);
        }
        self.points
            .range(feed_ms - tolerance_ms..feed_ms)
            .next_back()
            .map(|(_, point)| point.value)
    }

    /// 决策时刻已经收到的点，按 feed 时间升序。
    pub fn visible(&self, decision_ms: i64) -> Vec<&PricePoint> {
        self.points
            .values()
            .filter(|point| point.recv_ms <= decision_ms)
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quote {
    pub event_ms: i64,
    pub recv_ms: i64,
    pub bid: f64,
    pub ask: f64,
    /// 交易所原始十进制，限价用它，避免 f64 的 0.9400000000000001。
    pub ask_text: String,
}

#[derive(Clone, Debug, Default)]
pub struct QuoteBook {
    rows: HashMap<String, VecDeque<Quote>>,
}

impl QuoteBook {
    pub fn insert(&mut self, asset_id: &str, quote: Quote) {
        let rows = self.rows.entry(asset_id.to_owned()).or_default();
        rows.push_back(quote);
        while rows.len() > 4096 {
            rows.pop_front();
        }
    }

    pub fn latest(&self, asset_id: &str, decision_ms: i64) -> Option<&Quote> {
        self.rows
            .get(asset_id)?
            .iter()
            .filter(|quote| quote.recv_ms <= decision_ms)
            .max_by_key(|quote| (quote.recv_ms, quote.event_ms))
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_hides_quotes_received_after_the_decision() {
        let mut book = PriceBook::default();
        book.insert(PricePoint {
            feed_ms: 1_000,
            recv_ms: 10_000,
            value: 100.0,
        });
        book.insert(PricePoint {
            feed_ms: 2_000,
            recv_ms: 20_000,
            value: 200.0,
        });
        let visible: Vec<f64> = book
            .visible(15_000)
            .iter()
            .map(|point| point.value)
            .collect();
        assert_eq!(visible, vec![100.0]);
    }

    #[test]
    fn opening_twap_looks_back_one_second_and_rejects_four() {
        let mut book = PriceBook::default();
        book.insert(PricePoint {
            feed_ms: 1_000,
            recv_ms: 1_000,
            value: 10.0,
        });
        book.insert(PricePoint {
            feed_ms: 2_000,
            recv_ms: 2_000,
            value: 20.0,
        });
        assert_eq!(book.value_at(2_000, 1_000), Some(20.0));
        assert_eq!(book.value_at(2_500, 1_000), Some(20.0));
        assert_eq!(book.value_at(4_000, 1_000), None);
    }

    #[test]
    fn retention_is_by_age_not_by_count_alone() {
        let mut book = PriceBook::default();
        for index in 0..=4000 {
            let feed_ms = index * 1000;
            book.insert(PricePoint {
                feed_ms,
                recv_ms: feed_ms,
                value: index as f64,
            });
        }
        assert!(book.len() <= 4000);
        assert!(book.value_at(0, 1_000).is_none());
        assert!(book.value_at(4_000_000, 1_000).is_some());
    }

    #[test]
    fn latest_quote_respects_receive_time() {
        let mut book = QuoteBook::default();
        book.insert(
            "up",
            Quote {
                event_ms: 10_000,
                recv_ms: 10_100,
                bid: 0.8,
                ask: 0.9,
                ask_text: "0.9".to_owned(),
            },
        );
        book.insert(
            "up",
            Quote {
                event_ms: 20_000,
                recv_ms: 20_100,
                bid: 0.6,
                ask: 0.7,
                ask_text: "0.7".to_owned(),
            },
        );
        assert_eq!(book.latest("up", 15_000).unwrap().ask, 0.9);
        assert_eq!(book.latest("up", 25_000).unwrap().ask, 0.7);
    }
}
