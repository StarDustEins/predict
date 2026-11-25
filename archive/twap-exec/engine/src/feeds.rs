use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde_json::Value;

use crate::book::PricePoint;

/// RTDS 线路名。Python 显示名 `prices.crypto.chainlink` 对应这一条。
pub const CHAINLINK_TOPIC: &str = "crypto_prices_chainlink";
/// 60 秒 Chainlink TWAP。30 秒窗口是另一条线路，不能混进来。
pub const TWAP60_TOPIC: &str = "crypto_prices_twap_sixty";

const E18: &str = "1000000000000000000";

#[derive(Clone, Debug, PartialEq)]
pub struct FeedTick {
    pub topic: &'static str,
    pub symbol: String,
    pub point: PricePoint,
}

/// 实盘交易的 Chainlink 交易对。现货和 60 秒 TWAP 都要放行，否则对应市场没有开盘价。
pub const TRADED_SYMBOLS: &[&str] = &["btc/usd", "eth/usd"];

pub fn traded_symbol(symbol: &str) -> bool {
    TRADED_SYMBOLS.contains(&symbol)
}

/// 解析一条 RTDS JSON。TWAP 必须用 `full_accuracy_value / 10^18`，不用浮点 `value`。
pub fn parse_feed(topic: &str, payload: &Value, recv_ms: i64) -> Option<FeedTick> {
    let symbol = payload.get("symbol")?.as_str()?.trim().to_ascii_lowercase();
    if !traded_symbol(&symbol) {
        return None;
    }
    let feed_ms = payload.get("timestamp")?.as_i64()?;
    let (topic, value) = if topic == CHAINLINK_TOPIC {
        (CHAINLINK_TOPIC, json_f64(payload.get("value")?)?)
    } else if topic == TWAP60_TOPIC {
        if payload.get("window_s")?.as_u64()? != 60 {
            return None;
        }
        let raw = payload.get("full_accuracy_value")?.as_str()?;
        (TWAP60_TOPIC, e18_price(raw)?)
    } else {
        return None;
    };
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    Some(FeedTick {
        topic,
        symbol,
        point: PricePoint {
            feed_ms,
            recv_ms,
            value,
        },
    })
}

fn json_f64(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
}

fn e18_price(raw: &str) -> Option<f64> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let scaled = Decimal::from_str_exact(raw).ok()?;
    let unit = Decimal::from_str_exact(E18).ok()?;
    (scaled / unit).to_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn spot_uses_the_decimal_value() {
        let tick = parse_feed(
            CHAINLINK_TOPIC,
            &json!({"symbol": "BTC/USD", "timestamp": 1753314064213i64, "value": 3456.78}),
            99,
        )
        .unwrap();
        assert_eq!(tick.topic, CHAINLINK_TOPIC);
        assert_eq!(tick.point.feed_ms, 1753314064213);
        assert!((tick.point.value - 3456.78).abs() < 1e-9);
        assert_eq!(tick.point.recv_ms, 99);
        assert_eq!(tick.symbol, "btc/usd");
    }

    #[test]
    fn eth_spot_is_kept_and_other_coins_are_dropped() {
        let tick = parse_feed(
            CHAINLINK_TOPIC,
            &json!({"symbol": "ETH/USD", "timestamp": 10, "value": 1700.5}),
            11,
        )
        .unwrap();
        assert_eq!(tick.symbol, "eth/usd");
        assert!((tick.point.value - 1700.5).abs() < 1e-9);
        assert!(parse_feed(
            CHAINLINK_TOPIC,
            &json!({"symbol": "sol/usd", "timestamp": 10, "value": 70.0}),
            11,
        )
        .is_none());
    }

    #[test]
    fn twap_prefers_full_accuracy_over_the_float() {
        let tick = parse_feed(
            TWAP60_TOPIC,
            &json!({
                "symbol": "btc/usd",
                "timestamp": 200000,
                "value": 1,
                "full_accuracy_value": "102295000000000000000",
                "window_s": 60
            }),
            7,
        )
        .unwrap();
        assert!((tick.point.value - 102.295).abs() < 1e-9);
    }

    #[test]
    fn twap_without_full_accuracy_is_dropped() {
        let tick = parse_feed(
            TWAP60_TOPIC,
            &json!({"symbol": "btc/usd", "timestamp": 1, "value": 100, "window_s": 60}),
            0,
        );
        assert!(tick.is_none());
    }
}
