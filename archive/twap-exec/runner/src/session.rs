use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::time::Duration;

use fs2::FileExt;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch, Notify};
use tokio::time::{interval, MissedTickBehavior};
use twap_engine::{
    parse_feed, V3Config, V3Decision, V3EmpiricalStats, CHAINLINK_TOPIC, TWAP60_TOPIC,
};

use crate::execution::{authenticate, reconcile, submit, Live};
use crate::model::{numeric, Book, Market, Prices};
use crate::network::{self, now_ms, Event};
use crate::store::{atomic_json, Store};
use crate::Args;

struct EvalState {
    markets: BTreeMap<i64, Market>,
    books: HashMap<String, Book>,
    empty_book: Book,
    opening_cache: HashMap<String, f64>,
    order_state_cache: HashMap<String, (bool, Option<i64>)>,
    empirical_cache: HashMap<(Option<&'static str>, Option<&'static str>), Option<V3EmpiricalStats>>,
    last_sample: HashMap<String, i64>,
    cash: f64,
    reserved: f64,
    account_ms: i64,
    clob_alive_ms: i64,
    filled_usdt: f64,
    risk_paused: bool,
    risk_reason: String,
    last_status: Value,
    started_ms: i64,
}

impl EvalState {
    fn new(started_ms: i64) -> Self {
        Self {
            markets: BTreeMap::new(),
            books: HashMap::new(),
            empty_book: Book::default(),
            opening_cache: HashMap::new(),
            order_state_cache: HashMap::new(),
            empirical_cache: HashMap::new(),
            last_sample: HashMap::new(),
            cash: 0.0,
            reserved: 0.0,
            account_ms: 0,
            clob_alive_ms: 0,
            filled_usdt: 0.0,
            risk_paused: false,
            risk_reason: String::new(),
            last_status: Value::Null,
            started_ms,
        }
    }

    fn available_cash(&self) -> f64 {
        (self.cash - self.reserved).max(0.0)
    }

    fn refresh_risk(&mut self, store: &Store, now: i64, daily_loss_limit: f64) -> anyhow::Result<()> {
        let (paused, reason) = store.risk(now, daily_loss_limit)?;
        self.risk_paused = paused;
        self.risk_reason = reason;
        Ok(())
    }

    fn refresh_filled_usdt(&mut self, store: &Store) -> anyhow::Result<()> {
        self.filled_usdt = store.summary()?["filled_usdt"].as_f64().unwrap_or(0.0);
        Ok(())
    }
}

pub async fn run(args: Args) -> anyhow::Result<()> {
    fs::create_dir_all(&args.data_dir)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(args.data_dir.join("runner.lock"))?;
    lock.try_lock_exclusive()
        .map_err(|_| anyhow::anyhow!("v3已有运行实例"))?;
    let mut store = Store::open(&args.data_dir)?;
    let live = if args.execute {
        Some(authenticate().await?)
    } else {
        None
    };
    let daily_loss_limit = args.effective_daily_loss_limit();
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(6))
        .build()?;
    let (tx, mut rx) = mpsc::channel(4096);
    let (tokens_tx, tokens_rx) = watch::channel(Vec::new());
    let (pending_tx, pending_rx) = watch::channel(Vec::new());
    let account_notify = Arc::new(Notify::new());

    // 同时订阅 Chainlink 现货与官方 60 秒 TWAP（结算口径），实现 0 误差开盘基准与重建残差修正。
    tokio::spawn(network::websocket(
        "chainlink",
        "wss://ws-live-data.polymarket.com",
        Some(json!({
            "action": "subscribe",
            "subscriptions": [
                {"topic": CHAINLINK_TOPIC, "type": "*", "filters": "{\"symbol\":\"btc/usd\"}"},
                {"topic": TWAP60_TOPIC, "type": "update"}
            ]
        })),
        tx.clone(),
        None,
    ));
    tokio::spawn(network::websocket(
        "binance",
        "wss://stream.binance.com:443/ws/btcusdt@bookTicker",
        None,
        tx.clone(),
        None,
    ));
    tokio::spawn(network::websocket(
        "clob",
        "wss://ws-subscriptions-clob.polymarket.com/ws/market",
        None,
        tx.clone(),
        Some(tokens_rx),
    ));
    tokio::spawn(network::market_loop(
        http.clone(),
        tx.clone(),
        live.as_ref().map(|live| live.client.clone()),
    ));
    tokio::spawn(network::volatility_loop(http.clone(), tx.clone()));
    if let Some(live) = &live {
        tokio::spawn(network::account_loop(
            live.client.clone(),
            tx.clone(),
            account_notify.clone(),
        ));
        tokio::spawn(network::settlement_loop(
            http,
            live.wallet.to_string(),
            pending_rx,
            tx.clone(),
        ));
    }

    let history_path = args.data_dir.join("chainlink_1s.jsonl");
    let mut prices = Prices::default();
    if history_path.exists() {
        for line in BufReader::new(std::fs::File::open(&history_path)?)
            .lines()
            .map_while(Result::ok)
        {
            if let Ok((sec, price)) = serde_json::from_str::<(i64, f64)>(&line) {
                if sec >= now_ms() / 1000 - 1500 {
                    prices.chainlink.insert(sec, price);
                }
            }
        }
    }
    let mut history = OpenOptions::new()
        .append(true)
        .create(true)
        .open(history_path)?;

    let started = now_ms();
    let mut state = EvalState::new(started);
    state.refresh_risk(&store, started, daily_loss_limit)?;
    state.refresh_filled_usdt(&store)?;
    let (mut last_snapshot, mut last_background, mut last_log) = (0_i64, 0_i64, 0_i64);
    let mut tick = interval(Duration::from_millis(250));
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

    logln!(
        "v3全自动启动，BTC 5分钟，kelly={:.2}，单笔上限={:.1} USDT，日亏损上限={:.1} USDT，FOK，实盘={}",
        args.kelly_fraction,
        args.max_order_usdt,
        daily_loss_limit,
        args.execute
    );

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                logln!("收到停止信号，已落盘订单保留供重启核对");
                break;
            }
            event = rx.recv() => if let Some(event) = event {
                match event {
                    Event::Feed(source, row) => {
                        let now = now_ms();
                        let updated = ingest(source, row, &mut prices, &mut state.books, &mut history, now)?;
                        if updated {
                            evaluate_current(
                                &args,
                                &live,
                                &mut store,
                                &prices,
                                &mut state,
                                &tx,
                                now,
                            )?;
                        }
                    }
                    Event::ClobAlive(ts) => state.clob_alive_ms = ts,
                    Event::ResetBooks => {
                        state.books.clear();
                        state.clob_alive_ms = 0;
                    }
                    Event::Market(market) => {
                        store.market(&market)?;
                        logln!(
                            "已订阅 {} 手续费率 {} tick {} neg_risk={}",
                            market.slug,
                            market.fee_rate,
                            market.tick,
                            market.neg_risk
                        );
                        state.markets.insert(market.start, market);
                        let start = now_ms() / 1000 / 300 * 300;
                        state.markets.retain(|s, _| *s >= start);
                        state.opening_cache.retain(|slug, _| state.markets.values().any(|m| &m.slug == slug));
                        state.order_state_cache.retain(|slug, _| state.markets.values().any(|m| &m.slug == slug));
                        let tokens = state.markets.values().flat_map(|m| m.tokens.clone()).collect();
                        let _ = tokens_tx.send(tokens);
                    }
                    Event::Account { cash, reserved, read_ms } => {
                        state.cash = cash;
                        state.reserved = reserved;
                        state.account_ms = read_ms;
                    }
                    Event::Volatility(vol) => prices.binance_vol = vol,
                    Event::Outcome(market, up, activity) => {
                        store.outcome(&market, up, &activity)?;
                        state.empirical_cache.clear();
                        state.refresh_risk(&store, now_ms(), daily_loss_limit)?;
                    }
                    Event::Prepared { slug, order_id, persisted } => {
                        store.finish(
                            &slug,
                            "inflight",
                            Some(&order_id),
                            None,
                            None,
                            &json!({"order_id": order_id, "phase": "signed_before_post"}),
                        )?;
                        let _ = persisted.send(());
                    }
                    Event::Order(row) => {
                        let now = now_ms();
                        let slug = row["slug"].as_str().unwrap_or("");
                        let status = row["status"].as_str().unwrap_or("unknown_after_error");
                        store.finish(
                            slug,
                            status,
                            row["order_id"].as_str(),
                            row["cost"].as_f64(),
                            row["shares"].as_f64(),
                            &row,
                        )?;
                        let reason = row["reason"].as_str().unwrap_or("");
                        let err = row["error"].as_str().unwrap_or("");
                        if reason.is_empty() && err.is_empty() {
                            logln!(
                                "下单结果 {slug} {status} 成交成本={:.4} USDT 份额={} POST={}ms",
                                row["cost"],
                                row["shares"],
                                row["post_ms"]
                            );
                        } else {
                            logln!(
                                "下单结果 {slug} {status} 成交成本={:.4} USDT 份额={} POST={}ms 原因={reason} {err}",
                                row["cost"],
                                row["shares"],
                                row["post_ms"]
                            );
                        }
                        state.order_state_cache.remove(slug);
                        state.refresh_risk(&store, now, daily_loss_limit)?;
                        state.refresh_filled_usdt(&store)?;
                        // 每次 POST 结果后立即触发账户余额刷新，防止跨回合使用旧余额。
                        state.account_ms = 0;
                        account_notify.notify_one();
                    }
                }
            },
            _ = tick.tick() => {
                let now = now_ms();
                let epoch = now / 1000 / 300 * 300;
                if now - last_background >= 15_000 {
                    let _ = pending_tx.send(store.pending_markets(now / 1000)?);
                    if let Some(live) = &live {
                        let unknown = store.unknown_orders()?;
                        if !unknown.is_empty() {
                            tokio::spawn(reconcile(live.clone(), unknown, tx.clone()));
                        }
                    }
                    last_background = now;
                }
                if now - last_snapshot >= 1000 {
                    state.refresh_risk(&store, now, daily_loss_limit)?;
                    let summary = store.summary()?;
                    state.filled_usdt = summary["filled_usdt"].as_f64().unwrap_or(0.0);
                    let available = state.available_cash();
                    let snapshot = json!({
                        "pid": std::process::id(),
                        "ts": now / 1000,
                        "strategy": "btc5m-v3-auto",
                        "mode": if args.execute { "real" } else { "observe" },
                        "kelly_fraction": args.kelly_fraction,
                        "max_order_usdt": args.max_order_usdt,
                        "daily_loss_limit": daily_loss_limit,
                        "min_shares": state.markets.get(&epoch).map(|m| m.min_size),
                        "available_cash": available,
                        "cash": state.cash,
                        "reserved_buy_orders": state.reserved,
                        "account_age_ms": now - state.account_ms,
                        "risk_paused": state.risk_paused,
                        "risk_reason": state.risk_reason,
                        "summary": summary,
                        "decision": state.last_status,
                        "feeds": {
                            "chainlink_age_ms": prices.chainlink.last_key_value().map(|(s, _)| now - s * 1000),
                            "twap60_age_ms": prices.twap60.last_key_value().map(|(s, _)| now - s * 1000),
                            "binance_age_ms": (prices.binance_ms > 0).then_some(now - prices.binance_ms),
                            "basis": prices.basis,
                            "book_tokens": state.books.values().filter(|b| b.initialized).count(),
                            "latest_book_age_ms": state.books.values().map(|b| now - b.received_ms).min()
                        }
                    });
                    atomic_json(&args.data_dir.join("status.json"), &snapshot)?;
                    fs::write(args.data_dir.join("heartbeat"), (now / 1000).to_string())?;
                    history.flush()?;
                    last_snapshot = now;
                    if args.target_fills > 0 && summary["filled"].as_u64().unwrap_or(0) >= args.target_fills {
                        break;
                    }
                    if state.filled_usdt + 0.1 > args.budget {
                        logln!("总预算已用完，停止下单");
                        break;
                    }
                }
                if args.markets > 0 && now - started >= args.markets as i64 * 300_000 {
                    break;
                }
                evaluate_current(&args, &live, &mut store, &prices, &mut state, &tx, now)?;
                if now - last_log >= 10_000 {
                    if let Some(market) = state.markets.get(&epoch) {
                        logln!(
                            "判断 {} 可用现金{:.3} USDT，{}",
                            market.slug,
                            state.available_cash(),
                            state.last_status
                        );
                    }
                    last_log = now;
                }
            }
        }
    }
    Ok(())
}

fn evaluate_current(
    args: &Args,
    live: &Option<Live>,
    store: &mut Store,
    prices: &Prices,
    state: &mut EvalState,
    tx: &mpsc::Sender<Event>,
    now: i64,
) -> anyhow::Result<()> {
    let epoch = now / 1000 / 300 * 300;
    let Some(market) = state.markets.get(&epoch).cloned() else {
        return Ok(());
    };
    if now < market.start * 1000 + 500 {
        return Ok(());
    }
    let opening = if let Some(&price) = state.opening_cache.get(&market.slug) {
        price
    } else if let Some(price) = store.opening(&market.slug)? {
        state.opening_cache.insert(market.slug.clone(), price);
        price
    } else {
        // 优先等待官方 TWAP60(start) 到来（实测 P99 延迟约 2.8s），满 5 秒后允许回退到现货均值，超 6 秒放弃本回合。
        if now > market.start * 1000 + 6000 {
            state.last_status = json!({"slug": market.slug, "reason": "启动太晚或开盘基准缺失"});
            return Ok(());
        }
        let allow_fallback = now >= market.start * 1000 + 5000;
        let Some((price, n, source)) = prices.opening(market.start, allow_fallback) else {
            return Ok(());
        };
        store.save_opening(&market.slug, price, n)?;
        state.opening_cache.insert(market.slug.clone(), price);
        logln!("开盘基准 {} {source}({n}点) {price:.3}", market.slug);
        price
    };

    let up_book = state.books.get(&market.tokens[0]).unwrap_or(&state.empty_book);
    let down_book = state.books.get(&market.tokens[1]).unwrap_or(&state.empty_book);
    let Some(mut input) =
        prices.input(&market, [up_book, down_book], opening, state.clob_alive_ms, now)
    else {
        state.last_status = json!({"slug": market.slug, "reason": "行情或深度暂缺/过期"});
        return Ok(());
    };
    let config = V3Config {
        tick_size: market.tick,
        fee_rate: market.fee_rate,
        kelly_fraction: args.kelly_fraction,
        max_order_usdt: args.max_order_usdt,
        ..V3Config::default()
    };
    let z = config.z_signed(&input).unwrap_or(0.0);
    let sample_step = if input.secs_left <= 61.0 { 1 } else { 2 };
    if input.now_secs - state.last_sample.get(&market.slug).copied().unwrap_or(0) >= sample_step {
        store.observe(&input, z)?;
        state.last_sample.insert(market.slug.clone(), input.now_secs);
    }

    let (already_ordered, last_attempt_ms) =
        if let Some(&cached) = state.order_state_cache.get(&market.slug) {
            cached
        } else {
            let fresh = store.order_state_raw(&market.slug)?;
            state.order_state_cache.insert(market.slug.clone(), fresh);
            fresh
        };
    let available = state.available_cash();
    input.already_ordered = already_ordered;
    input.seconds_since_attempt = last_attempt_ms.map(|ts| (now - ts) as f64 / 1000.0);
    input.available_cash = if now - state.account_ms < 10_000 {
        available
    } else {
        0.0
    };
    input.uptime_secs = (now - state.started_ms) as f64 / 1000.0;
    input.risk_paused = state.risk_paused;

    let cell = (
        twap_engine::v3_time_bucket(input.secs_left),
        twap_engine::v3_z_bucket(z),
    );
    if !state.empirical_cache.contains_key(&cell) {
        state
            .empirical_cache
            .insert(cell, store.empirical(input.secs_left, z)?);
    }
    input.empirical = state.empirical_cache[&cell];

    match config.evaluate(&input) {
        V3Decision::Ready(candidate) => {
            state.last_status = json!({
                "slug": market.slug,
                "side": candidate.side.as_str(),
                "z": candidate.z,
                "p_model": candidate.p_model,
                "p_lead": candidate.p_lead,
                "ev": candidate.ev,
                "limit_price": candidate.limit_price,
                "shares": candidate.shares,
                "amount": candidate.amount,
                "max_cost": candidate.max_cost,
                "secs_left": candidate.secs_left,
                "reason": "自动触发"
            });
            if !args.execute {
                return Ok(());
            }
            anyhow::ensure!(
                candidate.shares >= market.min_size - 1e-9,
                "市场最小股数校验失败"
            );
            if candidate.max_cost > available || candidate.max_cost + state.filled_usdt > args.budget
            {
                return Ok(());
            }
            store.begin(&market, &candidate, now)?;
            state
                .order_state_cache
                .insert(market.slug.clone(), (true, Some(now)));
            state.risk_paused = true;
            state.risk_reason = "在途或成交待核对".into();
            store.event(&market.slug, "candidate", &state.last_status)?;
            logln!(
                "全自动触发 {} {} 股数={:.2} 本金={:.2} 预计最大成本={:.4} USDT z={:.3} p={:.4} EV={:.4} 最坏限价={:.3}",
                market.slug,
                candidate.side.as_str(),
                candidate.shares,
                candidate.amount,
                candidate.max_cost,
                candidate.z,
                candidate.p_lead,
                candidate.ev,
                candidate.limit_price
            );
            tokio::spawn(submit(
                live.as_ref().unwrap().clone(),
                market,
                candidate,
                now,
                tx.clone(),
            ));
        }
        V3Decision::Skip(reason) => {
            state.last_status = json!({
                "slug": market.slug,
                "z": z,
                "secs_left": input.secs_left,
                "live_px": input.live_px,
                "open_ref": opening,
                "reason": reason
            });
        }
    }
    Ok(())
}

fn ingest(
    source: &str,
    row: Value,
    prices: &mut Prices,
    books: &mut HashMap<String, Book>,
    history: &mut std::fs::File,
    now: i64,
) -> anyhow::Result<bool> {
    let mut updated = false;
    match source {
        "binance" => {
            if let (Some(bid), Some(ask)) = (numeric(&row["b"]), numeric(&row["a"])) {
                prices.update_binance((bid + ask) / 2.0, now);
                updated = true;
            }
        }
        "chainlink" => {
            let topic = row["topic"].as_str().unwrap_or(CHAINLINK_TOPIC);
            let payload = &row["payload"];
            if topic == TWAP60_TOPIC {
                let rows = payload["data"]
                    .as_array()
                    .cloned()
                    .unwrap_or_else(|| vec![payload.clone()]);
                for point in rows {
                    if let Some(tick) = parse_feed(TWAP60_TOPIC, &point, now) {
                        if tick.symbol == "btc/usd" {
                            prices.insert_twap60(tick.point.feed_ms, tick.point.value, now);
                            updated = true;
                        }
                    } else if point["symbol"]
                        .as_str()
                        .is_some_and(|s| s.eq_ignore_ascii_case("btc/usd"))
                        && point["window_s"]
                            .as_u64()
                            .or_else(|| point["window_seconds"].as_u64())
                            .unwrap_or(60)
                            == 60
                    {
                        if let (Some(ts), Some(price)) =
                            (point["timestamp"].as_i64(), numeric(&point["value"]))
                        {
                            prices.insert_twap60(ts, price, now);
                            updated = true;
                        }
                    }
                }
                return Ok(updated);
            }
            if !payload["symbol"]
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("btc/usd"))
            {
                return Ok(false);
            }
            let rows = payload["data"]
                .as_array()
                .cloned()
                .unwrap_or_else(|| vec![payload.clone()]);
            for point in rows {
                if let (Some(ts), Some(price)) =
                    (point["timestamp"].as_i64(), numeric(&point["value"]))
                {
                    prices.insert_spot(ts, price, now);
                    writeln!(history, "{}", json!([ts / 1000, price]))?;
                    updated = true;
                }
            }
        }
        "clob" => {
            for message in row.as_array().cloned().unwrap_or_else(|| vec![row]) {
                if message["event_type"] == "price_change" {
                    for change in message["price_changes"].as_array().into_iter().flatten() {
                        if let Some(token) = change["asset_id"].as_str() {
                            let mut change = change.clone();
                            change["timestamp"] = message["timestamp"].clone();
                            books.entry(token.into()).or_default().update(&change, now);
                            updated = true;
                        }
                    }
                } else if message["event_type"] == "book" {
                    if let Some(token) = message["asset_id"].as_str() {
                        books.entry(token.into()).or_default().update(&message, now);
                        updated = true;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(updated)
}
