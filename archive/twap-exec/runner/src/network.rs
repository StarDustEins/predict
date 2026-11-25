use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use futures::{SinkExt, StreamExt};
use polymarket_client_sdk_v2::auth::{state::Authenticated, Normal};
use polymarket_client_sdk_v2::clob::types::request::{BalanceAllowanceRequest, OrdersRequest};
use polymarket_client_sdk_v2::clob::types::{AssetType, Side};
use polymarket_client_sdk_v2::clob::Client as ClobClient;
use reqwest::Client;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch, Notify};
use tokio::time::{interval, sleep, timeout};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use crate::model::{numeric, Market};

pub enum Event {
    Prepared {
        slug: String,
        order_id: String,
        persisted: tokio::sync::oneshot::Sender<()>,
    },
    Feed(&'static str, Value),
    Market(Market),
    Account {
        cash: f64,
        reserved: f64,
        read_ms: i64,
    },
    Volatility(f64),
    Outcome(Market, bool, Value),
    ClobAlive(i64),
    ResetBooks,
    Order(Value),
}

pub fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

pub async fn json_get(client: &Client, url: &str) -> anyhow::Result<Value> {
    Ok(client
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

pub async fn websocket(
    source: &'static str,
    url: &'static str,
    subscribe: Option<Value>,
    tx: mpsc::Sender<Event>,
    mut tokens: Option<watch::Receiver<Vec<String>>>,
) {
    loop {
        let result = timeout(Duration::from_secs(8), connect_async(url)).await;
        if let Ok(Ok((mut socket, _))) = result {
            let request = tokens.as_ref().map(|r| json!({"type":"market","assets_ids":r.borrow().clone(),"initial_dump":true})).or_else(||subscribe.clone());
            if let Some(request) = request {
                if socket
                    .send(Message::Text(request.to_string().into()))
                    .await
                    .is_err()
                {
                    continue;
                }
            }
            if source == "clob" {
                let _ = tx.send(Event::ResetBooks).await;
            }
            logln!("行情推送已连接 {source}");
            let mut heartbeat = interval(Duration::from_secs(10));
            let mut last = now_ms();
            loop {
                tokio::select! {
                    message = socket.next() => match message {
                        Some(Ok(Message::Text(text))) => {
                            last=now_ms();
                            if source=="clob" {
                                let _=tx.send(Event::ClobAlive(last)).await;
                            }
                            if let Ok(row)=serde_json::from_str::<Value>(&text) {
                                if tx.send(Event::Feed(source,row)).await.is_err() { return; }
                            }
                        }
                        Some(Ok(Message::Ping(payload))) => { if socket.send(Message::Pong(payload)).await.is_err() { break; } }
                        Some(Ok(Message::Close(frame))) => {
                            if let Some(frame)=frame {logln!("行情WS关闭 {source} code={} reason={}",frame.code,frame.reason);}
                            break;
                        }
                        Some(Err(error)) => {logln!("行情WS错误 {source} {error}");break;}
                        None => {logln!("行情WS EOF {source}");break;}
                        _=>{}
                    },
                    _ = heartbeat.tick() => {
                        let ping=if source=="binance" {Message::Ping(Vec::new().into())}else{Message::Text("PING".into())};
                        if now_ms()-last>30_000 {logln!("行情WS超时 {source}");break;}
                        if let Err(error)=socket.send(ping).await {logln!("行情WS心跳发送失败 {source} {error}");break;}
                    }
                    _ = async { match tokens.as_mut() { Some(r)=> { let _=r.changed().await; }, None=>std::future::pending::<()>().await } } => break,
                }
            }
        }
        logln!("行情推送重连 {source}");
        sleep(Duration::from_secs(1)).await;
    }
}

pub async fn market_loop(
    http: Client,
    tx: mpsc::Sender<Event>,
    order_client: Option<ClobClient<Authenticated<Normal>>>,
) {
    let clob = ClobClient::new("https://clob.polymarket.com", Default::default())
        .expect("固定CLOB地址有效");
    let mut known = std::collections::HashSet::new();
    loop {
        let start = now_ms() / 1000 / 300 * 300;
        for epoch in [start, start + 300] {
            if known.contains(&epoch) {
                continue;
            }
            let slug = format!("btc-updown-5m-{epoch}");
            let result = async {
                let row = json_get(
                    &http,
                    &format!("https://gamma-api.polymarket.com/markets/slug/{slug}"),
                )
                .await?;
                anyhow::ensure!(
                    row["closed"] != true && row["acceptingOrders"] != false,
                    "市场关闭"
                );
                let labels: Vec<String> =
                    serde_json::from_str(row["outcomes"].as_str().context("结果名称缺失")?)?;
                anyhow::ensure!(labels == ["Up", "Down"], "结果名称异常");
                let tokens: Vec<String> =
                    serde_json::from_str(row["clobTokenIds"].as_str().context("token缺失")?)?;
                let condition = row["conditionId"].as_str().context("condition缺失")?;
                let info = if let Some(order_client) = &order_client {
                    timeout(
                        Duration::from_secs(6),
                        order_client.clob_market_info(condition),
                    )
                    .await??
                } else {
                    timeout(Duration::from_secs(6), clob.clob_market_info(condition)).await??
                };
                let fee = info.fee_details.context("费率缺失")?;
                anyhow::ensure!(fee.exponent == 1, "手续费公式指数异常");
                let fee_rate = fee.rate.to_f64().context("费率无效")?;
                let tokens: [String; 2] = tokens
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("token数量异常"))?;
                Ok::<_, anyhow::Error>(Market {
                    slug: slug.clone(),
                    start: epoch,
                    end: epoch + 300,
                    tokens,
                    fee_rate,
                    tick: numeric(&row["orderPriceMinTickSize"]).unwrap_or(0.01),
                    min_size: (numeric(&row["orderMinSize"]).unwrap_or(5.0) * 100.0).ceil() / 100.0,
                    neg_risk: info.neg_risk,
                })
            }
            .await;
            match result {
                Ok(market) => {
                    known.insert(epoch);
                    let _ = tx.send(Event::Market(market)).await;
                }
                Err(_) => logln!("市场元数据暂不可用 {slug}，稍后重读"),
            }
        }
        known.retain(|s| *s >= start);
        sleep(Duration::from_secs(5)).await;
    }
}

pub async fn account_loop(
    client: ClobClient<Authenticated<Normal>>,
    tx: mpsc::Sender<Event>,
    notify: Arc<Notify>,
) {
    loop {
        let result = timeout(Duration::from_secs(6), async {
            let balance = client
                .balance_allowance(
                    BalanceAllowanceRequest::builder()
                        .asset_type(AssetType::Collateral)
                        .build(),
                )
                .await?;
            let mut cursor = None;
            let mut reserved = Decimal::ZERO;
            loop {
                let page = client.orders(&OrdersRequest::default(), cursor).await?;
                for order in page.data {
                    if order.side == Side::Buy {
                        reserved += (order.original_size - order.size_matched).max(Decimal::ZERO)
                            * order.price;
                    }
                }
                if page.next_cursor == "LTE=" || page.next_cursor.is_empty() {
                    break;
                }
                cursor = Some(page.next_cursor);
            }
            Ok::<_, polymarket_client_sdk_v2::error::Error>((
                balance.balance / Decimal::from(1_000_000u32),
                reserved,
            ))
        })
        .await;
        if let Ok(Ok((cash, reserved))) = result {
            let _ = tx
                .send(Event::Account {
                    cash: cash.to_f64().unwrap_or(0.0),
                    reserved: reserved.to_f64().unwrap_or(0.0),
                    read_ms: now_ms(),
                })
                .await;
        } else {
            logln!("账户刷新失败，旧现金过期后暂停下单");
        }
        tokio::select! {
            _ = sleep(Duration::from_secs(3)) => {}
            _ = notify.notified() => {}
        }
    }
}

pub async fn volatility_loop(http: Client, tx: mpsc::Sender<Event>) {
    loop {
        if let Ok(rows) = json_get(
            &http,
            "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1m&limit=62",
        )
        .await
        {
            let prices: Vec<_> = rows
                .as_array()
                .into_iter()
                .flatten()
                .filter(|r| r[6].as_i64().is_some_and(|ts| ts < now_ms()))
                .filter_map(|r| numeric(&r[4]))
                .collect();
            let returns: Vec<_> = prices.windows(2).map(|p| (p[1] / p[0]).ln()).collect();
            if returns.len() >= 30 {
                let vol = [10, 30, returns.len()]
                    .into_iter()
                    .map(|n| {
                        (returns[returns.len() - n..]
                            .iter()
                            .map(|r| r * r)
                            .sum::<f64>()
                            / n as f64)
                            .sqrt()
                    })
                    .fold(0.0, f64::max)
                    / 60_f64.sqrt();
                let _ = tx.send(Event::Volatility(vol)).await;
            }
        }
        sleep(Duration::from_secs(30)).await;
    }
}

pub async fn settlement_loop(
    http: Client,
    user: String,
    mut pending: watch::Receiver<Vec<Market>>,
    tx: mpsc::Sender<Event>,
) {
    loop {
        let markets = pending.borrow_and_update().clone();
        for market in markets {
            let result = async {
                let row = json_get(
                    &http,
                    &format!("https://gamma-api.polymarket.com/markets/slug/{}", market.slug),
                )
                .await?;
                let prices = parse_outcome_prices(&row["outcomePrices"])?;
                anyhow::ensure!(
                    row["closed"] == true
                        && prices.len() == 2
                        && prices.iter().copied().fold(0.0, f64::max) > 0.99,
                    "官方未结算"
                );
                let condition = row["conditionId"].as_str().context("无市场id")?;
                let activity_url = format!(
                    "https://data-api.polymarket.com/v2/activity?user={user}&condition={condition}&type=TRADE&limit=500"
                );
                let activity = json_get(&http, &activity_url)
                    .await
                    .ok()
                    .and_then(|response| {
                        response["data"]
                            .as_array()
                            .filter(|rows| rows.len() < 500)
                            .cloned()
                    });
                Ok::<_, anyhow::Error>((prices[0] > prices[1], activity))
            }
            .await;
            if let Ok((up, activity)) = result {
                let _ = tx
                    .send(Event::Outcome(
                        market,
                        up,
                        activity.map_or(Value::Null, Value::Array),
                    ))
                    .await;
            }
        }
        sleep(Duration::from_secs(15)).await;
    }
}

fn parse_outcome_prices(raw: &Value) -> anyhow::Result<Vec<f64>> {
    let items: Vec<Value> = match raw {
        Value::String(text) => serde_json::from_str(text).context("结算价格JSON解析失败")?,
        Value::Array(arr) => arr.clone(),
        _ => anyhow::bail!("无结算价格"),
    };
    items
        .iter()
        .map(|v| numeric(v).context("结算价格非数字"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_gamma_string_and_numeric_outcome_prices() {
        assert_eq!(parse_outcome_prices(&json!("[\"0\", \"1\"]")).unwrap(), vec![0.0, 1.0]);
        assert_eq!(parse_outcome_prices(&json!("[\"1\", \"0\"]")).unwrap(), vec![1.0, 0.0]);
        assert_eq!(parse_outcome_prices(&json!([0.0, 1.0])).unwrap(), vec![0.0, 1.0]);
    }
}
