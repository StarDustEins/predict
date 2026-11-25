//! 本地 JSONL 回放桥接，只调用全自动 v3 决策，不连接交易所。

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};
use twap_engine::{V3Config, V3Decision, V3DepthLevel, V3EmpiricalStats, V3Input};

fn number(row: &Value, key: &str) -> f64 {
    row[key].as_f64().expect(key)
}

fn depth(row: &Value, key: &str) -> Vec<V3DepthLevel> {
    row[key]
        .as_array()
        .expect(key)
        .iter()
        .map(|level| V3DepthLevel {
            price: level[0].as_f64().expect("depth price"),
            usdt: level[1].as_f64().expect("depth nominal USDT"),
        })
        .collect()
}

fn build_config(row: &Value) -> V3Config {
    let mut config = V3Config::default();
    if let Some(cfg) = row.get("config").and_then(Value::as_object) {
        if let Some(v) = cfg.get("kelly_fraction").and_then(Value::as_f64) {
            config.kelly_fraction = v;
        }
        if let Some(v) = cfg.get("max_order_usdt").and_then(Value::as_f64) {
            config.max_order_usdt = v;
        }
        if let Some(v) = cfg.get("max_depth_fraction").and_then(Value::as_f64) {
            config.max_depth_fraction = v;
        }
        if let Some(v) = cfg.get("sd_floor").and_then(Value::as_f64) {
            config.sd_floor = v;
        }
        if let Some(v) = cfg.get("fee_rate").and_then(Value::as_f64) {
            config.fee_rate = v;
        }
        if let Some(v) = cfg.get("tick_size").and_then(Value::as_f64) {
            config.tick_size = v;
        }
        if let Some(v) = cfg.get("prior_strength").and_then(Value::as_f64) {
            config.prior_strength = v;
        }
        if let Some(v) = cfg.get("min_ask").and_then(Value::as_f64) {
            config.min_ask = v;
        }
        if let Some(v) = cfg.get("max_ask").and_then(Value::as_f64) {
            config.max_ask = v;
        }
        if let Some(v) = cfg.get("max_divergence").and_then(Value::as_f64) {
            config.max_divergence = v;
        }
        if let Some(v) = cfg.get("max_secs").and_then(Value::as_f64) {
            config.max_secs = v;
        }
    }
    config
}

fn evaluate(row: &Value) -> Value {
    let config = build_config(row);
    let secs_left = number(row, "secs_left");
    let input = V3Input {
        slug: row["slug"].as_str().expect("slug").to_owned(),
        now_secs: row["now_secs"].as_i64().expect("now_secs"),
        secs_left,
        cl_lag_secs: row["cl_lag_secs"].as_f64().unwrap_or(0.0),
        open_ref: number(row, "open_ref"),
        live_px: number(row, "live_px"),
        reference_px: number(row, "reference_px"),
        reference_locked: row["reference_locked"]
            .as_bool()
            .unwrap_or(secs_left < 60.0),
        sig_sec: number(row, "sig_sec"),
        mom10: number(row, "mom10"),
        cl_binance_diff: row["cl_binance_diff"].as_f64().unwrap_or(0.0),
        up_ask: number(row, "up_ask"),
        down_ask: number(row, "down_ask"),
        up_bid: number(row, "up_bid"),
        down_bid: number(row, "down_bid"),
        up_depth: depth(row, "up_depth"),
        down_depth: depth(row, "down_depth"),
        open_ref_reliable: row["open_ref_reliable"]
            .as_bool()
            .expect("open_ref_reliable"),
        empirical: row["empirical"].as_object().map(|stats| V3EmpiricalStats {
            observations: stats["observations"].as_u64().expect("observations") as u32,
            rounds: stats["rounds"].as_u64().expect("rounds") as u32,
            wins: stats["wins"].as_u64().expect("wins") as u32,
        }),
        available_cash: number(row, "available_cash"),
        uptime_secs: number(row, "uptime_secs"),
        already_ordered: row["already_ordered"].as_bool().expect("already_ordered"),
        has_inflight: false,
        seconds_since_attempt: None,
        risk_paused: row["risk_paused"].as_bool().expect("risk_paused"),
        min_shares: row["min_shares"].as_f64().unwrap_or(5.0),
    };
    let (status, candidate, reason) = match config.evaluate(&input) {
        V3Decision::Ready(candidate) => ("ready", Some(candidate), String::new()),
        V3Decision::Skip(reason) => ("skip", None, reason),
    };
    let candidate = candidate.map(|candidate| {
        json!({
            "side": candidate.side.as_str(),
            "amount": candidate.amount,
            "shares": candidate.shares,
            "max_cost": candidate.max_cost,
            "limit_price": candidate.limit_price,
            "ask": candidate.ask,
            "z": candidate.z,
            "p_model": candidate.p_model,
            "p_lead": candidate.p_lead,
            "ev": candidate.ev,
        })
    });
    json!({"status": status, "candidate": candidate, "reason": reason})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let row: Value = serde_json::from_str(&line?)?;
        writeln!(output, "{}", evaluate(&row))?;
        output.flush()?;
    }
    Ok(())
}
