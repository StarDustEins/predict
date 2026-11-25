use std::time::{Duration, Instant};

use alloy::primitives::U256;
use alloy::signers::local::PrivateKeySigner;
use alloy::signers::Signer;
use alloy::sol_types::{Eip712Domain, SolStruct};
use anyhow::Context;
use polymarket_client_sdk_v2::auth::{state::Authenticated, Normal};
use polymarket_client_sdk_v2::clob::types::{
    Amount, OrderPayload, OrderStatusType, OrderType, Side, SignatureType, SignedOrder,
};
use polymarket_client_sdk_v2::clob::{Client, Config};
use polymarket_client_sdk_v2::types::Address;
use polymarket_client_sdk_v2::{contract_config, derive_proxy_wallet, derive_safe_wallet, POLYGON};
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::{Decimal, RoundingStrategy};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio::time::timeout;
use twap_engine::{V3Candidate, V3Side};

use crate::model::Market;
use crate::network::{now_ms, Event};

#[derive(Clone)]
pub struct Live {
    pub client: Client<Authenticated<Normal>>,
    pub signer: PrivateKeySigner,
    pub wallet: Address,
}

fn order_hash(order: &SignedOrder, neg_risk: bool) -> anyhow::Result<String> {
    let config = contract_config(POLYGON, neg_risk).context("CLOB合约参数缺失")?;
    let (version, exchange) = match &order.payload {
        OrderPayload::V1(_) => ("1", config.exchange),
        OrderPayload::V2(_) => ("2", config.exchange_v2.context("V2合约缺失")?),
        OrderPayload::V3(_) => ("3", config.exchange_v3.context("V3合约缺失")?),
        _ => anyhow::bail!("不支持的订单签名版本"),
    };
    // 与SDK签名采用同一个EIP-712域，发送之前先持久化可查询的订单ID。
    let domain = Eip712Domain {
        name: Some("Polymarket CTF Exchange".into()),
        version: Some(version.into()),
        chain_id: Some(alloy::primitives::U256::from(POLYGON)),
        verifying_contract: Some(exchange),
        ..Default::default()
    };
    let hash = match &order.payload {
        OrderPayload::V1(payload) => payload.order.eip712_signing_hash(&domain),
        OrderPayload::V2(payload) | OrderPayload::V3(payload) => {
            payload.order.eip712_signing_hash(&domain)
        }
        _ => anyhow::bail!("不支持的订单签名版本"),
    };
    Ok(format!("{hash:#x}"))
}

pub async fn check_account() -> anyhow::Result<()> {
    let live = authenticate().await?;
    let (tx, mut rx) = mpsc::channel(1);
    let notify = std::sync::Arc::new(tokio::sync::Notify::new());
    let task = tokio::spawn(crate::network::account_loop(
        live.client.clone(),
        tx,
        notify,
    ));
    let event = timeout(Duration::from_secs(10), rx.recv()).await;
    task.abort();
    match event {
        Ok(Some(Event::Account { cash, reserved, .. })) => {
            logln!(
                "账户核对成功，现金{cash:.6} USDT，全部买单占款{reserved:.6} USDT，可用{:.6} USDT",
                cash - reserved
            );
            anyhow::ensure!(cash - reserved >= 0.1, "可用现金不足");
            let http = reqwest::Client::builder()
                .timeout(Duration::from_secs(6))
                .build()?;
            let epoch = now_ms() / 1000 / 300 * 300;
            let market = crate::network::json_get(
                &http,
                &format!("https://gamma-api.polymarket.com/markets/slug/btc-updown-5m-{epoch}"),
            )
            .await?;
            let tokens: Vec<String> =
                serde_json::from_str(market["clobTokenIds"].as_str().context("检查市场无token")?)?;
            let min_shares =
                (crate::model::numeric(&market["orderMinSize"]).unwrap_or(5.0) * 100.0).ceil()
                    / 100.0;
            let min_shares = Decimal::from_str_exact(&format!("{min_shares:.2}"))?;
            let min_cash = min_shares.to_f64().unwrap_or(5.0) * 0.99 * 1.0005 + 0.05;
            anyhow::ensure!(cash - reserved >= min_cash, "可用现金不足最小股数最大成本");
            let token = tokens.first().context("检查市场无token")?.parse()?;
            // 只构建最小股数的签名订单，不发送到交易所。
            let order = timeout(
                Duration::from_secs(6),
                live.client
                    .market_order()
                    .token_id(token)
                    .side(Side::Buy)
                    .amount(Amount::shares(min_shares)?)
                    .price(Decimal::new(50, 2))
                    .order_type(OrderType::FOK)
                    .build(),
            )
            .await??;
            let signed = timeout(
                Duration::from_secs(3),
                live.client.sign(&live.signer, order),
            )
            .await??;
            let neg_risk = if matches!(&signed.payload, OrderPayload::V3(_)) {
                false
            } else {
                live.client.neg_risk(token).await?.neg_risk
            };
            let hash = order_hash(&signed, neg_risk)?;
            let version = match &signed.payload {
                OrderPayload::V1(_) => 1,
                OrderPayload::V2(_) => 2,
                OrderPayload::V3(_) => 3,
                _ => 0,
            };
            logln!("最小股数{min_shares} FOK构建签名检查通过，订单协议V{version}，本地哈希{hash}");
            Ok(())
        }
        _ => anyhow::bail!("账户现金或挂单核对失败"),
    }
}

pub async fn authenticate() -> anyhow::Result<Live> {
    let key = std::env::var("POLYMARKET_PRIVATE_KEY").context("缺少私钥环境变量")?;
    let wallet: Address = std::env::var("POLYMARKET_DEPOSIT_WALLET")
        .context("缺少资金钱包配置")?
        .parse()
        .map_err(|_| anyhow::anyhow!("资金钱包格式无效"))?;
    let signer: PrivateKeySigner = key
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("私钥格式无效"))?;
    let signer = signer.with_chain_id(Some(POLYGON));
    let signature = if signer.address() == wallet {
        SignatureType::Eoa
    } else if derive_proxy_wallet(signer.address(), POLYGON) == Some(wallet) {
        SignatureType::Proxy
    } else if derive_safe_wallet(signer.address(), POLYGON) == Some(wallet) {
        SignatureType::GnosisSafe
    } else {
        SignatureType::Poly1271
    };
    let client = Client::new("https://clob.polymarket.com", Config::default())?;
    let mut auth = client
        .authentication_builder(&signer)
        .signature_type(signature);
    if signer.address() != wallet {
        auth = auth.funder(wallet);
    }
    let client = timeout(Duration::from_secs(8), auth.authenticate())
        .await
        .map_err(|_| anyhow::anyhow!("交易所认证超时"))?
        .map_err(|_| anyhow::anyhow!("交易所认证失败"))?;
    let version = timeout(Duration::from_secs(3), client.version())
        .await
        .map_err(|_| anyhow::anyhow!("订单协议预热超时"))??;
    logln!("实盘认证完成，签名类型 {signature}，订单协议V{version}已预热");
    Ok(Live {
        client,
        signer,
        wallet,
    })
}

fn market_buy_amount(shares: f64, min_size: f64, price: Decimal) -> anyhow::Result<Amount> {
    anyhow::ensure!(
        shares.is_finite() && min_size.is_finite() && shares >= min_size - 1e-9,
        "市场最小股数异常"
    );
    anyhow::ensure!(price > Decimal::ZERO, "下单限价无效");
    // Polymarket FOK 市价买单要求 makerAmount(USDC) 最多 2 位小数、takerAmount(shares) 最多 4 位小数。
    // 当 tick 为 0.01 时，将股数向下取整为整数（不低于 min_size.ceil()），即可保证 shares * price 最多 2 位小数。
    let min_whole = min_size.ceil().max(1.0);
    let whole_shares = shares.floor().max(min_whole);
    let whole_dec = Decimal::from_str_exact(&format!("{whole_shares:.0}"))?;
    if (whole_dec * price).normalize().scale() <= 2 {
        return Ok(Amount::shares(whole_dec)?);
    }
    // 若 tick 更细（如 0.001）导致整数股数 * price 超过 2 位小数，则改用 2 位小数 USDC 金额下单。
    let min_dec = Decimal::from_str_exact(&format!("{min_size:.2}"))?;
    let mut usdc = (whole_dec * price).round_dp_with_strategy(2, RoundingStrategy::ToZero);
    if usdc / price < min_dec {
        usdc = (min_dec * price).round_dp_with_strategy(2, RoundingStrategy::AwayFromZero);
    }
    Ok(Amount::usdc(usdc)?)
}

pub async fn submit(
    live: Live,
    market: Market,
    candidate: V3Candidate,
    triggered_ms: i64,
    tx: mpsc::Sender<Event>,
) {
    let slug = market.slug.clone();
    let mut build_ms = 0_u128;
    let mut sign_ms = 0_u128;
    let mut phase = "参数校验";
    let result = async {
        anyhow::ensure!(
            candidate.shares >= market.min_size - 1e-9,
            "市场最小股数异常"
        );
        let token = market.tokens[usize::from(candidate.side == V3Side::Down)].parse()?;
        let price = Decimal::from_str_exact(&format!("{:.6}", candidate.limit_price))?.normalize();
        let amount = market_buy_amount(candidate.shares, market.min_size, price)?;
        phase = "构单";
        let build_started = Instant::now();
        let built_result = timeout(
            Duration::from_secs(3),
            live.client
                .market_order()
                .token_id(token)
                .side(Side::Buy)
                .amount(amount)
                .price(price)
                .order_type(OrderType::FOK)
                .build(),
        )
        .await;
        build_ms = build_started.elapsed().as_millis();
        let built = built_result??;
        phase = "签名";
        let sign_started = Instant::now();
        let signed_result = timeout(
            Duration::from_secs(1),
            live.client.sign(&live.signer, built),
        )
        .await;
        sign_ms = sign_started.elapsed().as_millis();
        let signed = signed_result??;
        phase = "信号时效校验";
        anyhow::ensure!(
            now_ms() - triggered_ms < 1500 && market.end * 1000 - now_ms() >= 2000,
            "签名后信号过期"
        );
        phase = "订单哈希";
        let neg_risk = if matches!(&signed.payload, OrderPayload::V3(_)) {
            false
        } else {
            market.neg_risk
        };
        let hash = order_hash(&signed, neg_risk)?;
        Ok::<_, anyhow::Error>((signed, hash))
    }
    .await;
    let (signed, order_id) = match result {
        Ok(order) => order,
        Err(error) => {
            let _ = tx
                .send(Event::Order(
                    json!({"slug":slug,"status":"build_error","reason":format!("{error:#}"),
                        "phase":phase,"build_ms":build_ms,"sign_ms":sign_ms,
                        "event_to_error_ms":now_ms()-triggered_ms}),
                ))
                .await;
            return;
        }
    };
    let (persisted, wait_persisted) = tokio::sync::oneshot::channel();
    if tx
        .send(Event::Prepared {
            slug: slug.clone(),
            order_id: order_id.clone(),
            persisted,
        })
        .await
        .is_err()
    {
        return;
    }
    if !matches!(
        timeout(Duration::from_secs(2), wait_persisted).await,
        Ok(Ok(()))
    ) {
        return;
    }
    if now_ms() - triggered_ms >= 1500 || market.end * 1000 - now_ms() < 2000 {
        let _ = tx
            .send(Event::Order(
                json!({"slug":slug,"status":"build_error","reason":"落盘后信号过期，未发送"}),
            ))
            .await;
        return;
    }
    let start = now_ms();
    // 禁用 SDK 便捷方法的自动重签重试。每个已签订单只调用一次 POST。
    // SDK会等待链上成交哈希最多30秒，此等待在独立任务中，不阻塞行情主循环。
    let result = timeout(Duration::from_secs(40), live.client.post_order(signed)).await;
    let row = match result {
        Ok(Ok(response)) => {
            let cost = response.making_amount.to_f64().unwrap_or(0.0);
            let shares = response.taking_amount.to_f64().unwrap_or(0.0);
            let status = if response.success
                && response.status == OrderStatusType::Matched
                && cost > 0.0
                && shares > 0.0
            {
                "filled"
            } else if !response.success && cost == 0.0 && shares == 0.0 {
                "rejected"
            } else {
                "accepted_unmatched"
            };
            json!({"slug":slug,"status":status,"order_id":response.order_id,
                "cost":cost,"shares":shares,"post_ms":now_ms()-start,"event_to_response_ms":now_ms()-triggered_ms,
                "build_ms":build_ms,"sign_ms":sign_ms,
                "trade_ids":response.trade_ids,"signed_order_id":order_id,
                "p_model":candidate.p_model,"p_lead":candidate.p_lead,"ev":candidate.ev})
        }
        Ok(Err(error)) => {
            let status_err = error.downcast_ref::<polymarket_client_sdk_v2::error::Status>();
            let err_detail = status_err.map_or_else(
                || format!("{error:#}"),
                |s| format!("HTTP {} {}", s.status_code.as_u16(), s.message),
            );
            if let Some(s) = status_err.filter(|s| s.status_code.as_u16() == 400) {
                let is_fok = s.message.contains("FOK_ORDER_NOT_FILLED_ERROR")
                    || s.message.contains("couldn't be fully filled")
                    || s.message.contains("could not be fully filled");
                let reason = if is_fok {
                    "FOK整单未成交，交易所明确拒绝"
                } else {
                    "交易所HTTP 400明确拒绝订单"
                };
                json!({"slug":slug,"status":"rejected","order_id":order_id,"post_ms":now_ms()-start,
                    "reason":reason,"error":err_detail})
            } else {
                json!({"slug":slug,"status":"unknown_after_error","order_id":order_id,"post_ms":now_ms()-start,
                    "reason":"下单POST出错，不重试，核对成交","error":err_detail})
            }
        }
        Err(_) => json!({"slug":slug,"status":"unknown_after_error","order_id":order_id,"post_ms":now_ms()-start,
            "reason":"下单POST超时(40s)，不重试，核对成交"}),
    };
    let _ = tx.send(Event::Order(row)).await;
}

async fn check_order_trades(
    live: &Live,
    asset_id: U256,
    created_ms: i64,
    order_id: Option<&str>,
) -> Option<(Decimal, Decimal)> {
    let request = polymarket_client_sdk_v2::clob::types::request::TradesRequest::builder()
        .asset_id(asset_id)
        .after(created_ms / 1000 - 5)
        .build();
    let Ok(Ok(page)) = timeout(Duration::from_secs(6), live.client.trades(&request, None)).await
    else {
        return None;
    };
    if page.next_cursor != "LTE=" && !page.next_cursor.is_empty() {
        return None;
    }
    let trades: Vec<_> = page
        .data
        .iter()
        .filter(|r| {
            r.side == Side::Buy
                && match order_id {
                    Some(id) => r.taker_order_id == id,
                    None => true,
                }
        })
        .collect();
    let shares: Decimal = trades.iter().map(|t| t.size).sum();
    let cost: Decimal = trades.iter().map(|t| t.size * t.price).sum();
    Some((cost, shares))
}

pub async fn reconcile(live: Live, orders: Vec<Value>, tx: mpsc::Sender<Event>) {
    for order in orders {
        let slug = order["slug"].as_str().unwrap_or("");
        let created_ms = order["created_ms"].as_i64().unwrap_or(0);
        let age_ms = now_ms() - created_ms;
        let token_id = order["token"].as_str().and_then(|s| s.parse::<U256>().ok());
        let order_id = order["order_id"].as_str().filter(|s| !s.is_empty());

        let Some(id) = order_id else {
            // 若在落盘 order_id 前崩溃，等待 60s 后按 token 核对窗口内是否存在买入成交。
            if age_ms >= 60_000 {
                if let Some(asset_id) = token_id {
                    if let Some((cost, shares)) =
                        check_order_trades(&live, asset_id, created_ms, None).await
                    {
                        let event = if shares > Decimal::ZERO {
                            json!({"slug":slug,"status":"filled","cost":cost.to_f64(),
                                "shares":shares.to_f64(),"reconciled":true})
                        } else {
                            json!({"slug":slug,"status":"not_filled_verified","reconciled":true,
                                "reason":"无订单ID且核对无关联买入成交"})
                        };
                        let _ = tx.send(Event::Order(event)).await;
                    }
                }
            }
            continue;
        };

        let result = timeout(Duration::from_secs(6), live.client.order(id)).await;
        match result {
            Ok(Ok(receipt)) => {
                if receipt.size_matched > Decimal::ZERO {
                    if let Some((cost, shares)) =
                        check_order_trades(&live, receipt.asset_id, created_ms, Some(id)).await
                    {
                        if shares > Decimal::ZERO {
                            let _ = tx
                                .send(Event::Order(
                                    json!({"slug":slug,"status":"filled","order_id":id,
                                        "cost":cost.to_f64(),"shares":shares.to_f64(),"reconciled":true}),
                                ))
                                .await;
                        }
                    }
                } else if matches!(
                    receipt.status,
                    OrderStatusType::Canceled | OrderStatusType::Unmatched
                ) || age_ms >= 30_000
                {
                    if let Some((cost, shares)) =
                        check_order_trades(&live, receipt.asset_id, created_ms, Some(id)).await
                    {
                        let event = if shares > Decimal::ZERO {
                            json!({"slug":slug,"status":"filled","order_id":id,
                                "cost":cost.to_f64(),"shares":shares.to_f64(),"reconciled":true})
                        } else {
                            json!({"slug":slug,"status":"not_filled_verified","order_id":id,
                                "reconciled":true,"reason":"交易所回执确认未成交"})
                        };
                        let _ = tx.send(Event::Order(event)).await;
                    }
                }
            }
            Ok(Err(error)) => {
                let not_found = error
                    .downcast_ref::<polymarket_client_sdk_v2::error::Status>()
                    .is_some_and(|s| {
                        let code = s.status_code.as_u16();
                        code == 404
                            || (code == 400 && s.message.to_ascii_lowercase().contains("not found"))
                    });
                if not_found && age_ms >= 10_000 {
                    if let Some(asset_id) = token_id {
                        if let Some((cost, shares)) =
                            check_order_trades(&live, asset_id, created_ms, Some(id)).await
                        {
                            let event = if shares > Decimal::ZERO {
                                json!({"slug":slug,"status":"filled","order_id":id,
                                    "cost":cost.to_f64(),"shares":shares.to_f64(),"reconciled":true})
                            } else {
                                json!({"slug":slug,"status":"not_filled_verified","order_id":id,
                                    "reconciled":true,"reason":"交易所查无此单且无关联成交"})
                            };
                            let _ = tx.send(Event::Order(event)).await;
                        }
                    }
                }
            }
            Err(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn market_buy_amount_guarantees_2dp_maker_precision() {
        // 8.29 shares @ 0.75 previously produced makerAmount=6.2175 (4dp) -> rejected by CLOB 400.
        let amt = market_buy_amount(8.29, 5.0, Decimal::new(75, 2)).unwrap();
        assert_eq!(amt.as_inner(), Decimal::new(8, 0));
        assert!(amt.is_shares());
        assert!((amt.as_inner() * Decimal::new(75, 2)).normalize().scale() <= 2);

        // 5.00 shares @ 0.96 -> 5 shares, maker=4.80 (<=2dp)
        let amt2 = market_buy_amount(5.0, 5.0, Decimal::new(96, 2)).unwrap();
        assert_eq!(amt2.as_inner(), Decimal::new(5, 0));
        assert!(amt2.is_shares());

        // 5.00 shares @ 0.965 (3dp tick) -> falls back to 2dp USDC >= min_size * price
        let amt3 = market_buy_amount(5.0, 5.0, Decimal::new(965, 3)).unwrap();
        assert!(amt3.is_usdc());
        assert_eq!(amt3.as_inner(), Decimal::new(483, 2));
        assert!(amt3.as_inner().scale() <= 2);
    }
}
