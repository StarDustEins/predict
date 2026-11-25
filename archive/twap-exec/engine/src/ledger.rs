use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension};
use rust_decimal::Decimal;

use crate::strategy::{status_reserves_budget, Signal};

const RESERVE_NUMERATOR: Decimal = Decimal::from_parts(11, 0, 0, false, 1);

pub struct FilledOrder {
    pub slug: String,
    pub side: String,
    pub spent: Decimal,
    pub shares: Decimal,
}

pub struct Orders {
    connection: Connection,
    pub strategy: String,
}

impl Orders {
    pub fn open(path: &Path, strategy: &str) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            }
        }
        let connection = Connection::open(path).map_err(|err| err.to_string())?;
        connection
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    market_slug TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    amount_usdc TEXT NOT NULL,
                    max_price TEXT NOT NULL,
                    status TEXT NOT NULL,
                    order_id TEXT,
                    filled_amount TEXT,
                    filled_shares TEXT,
                    trade_count INTEGER NOT NULL DEFAULT 0,
                    response_json TEXT
                );",
            )
            .map_err(|err| err.to_string())?;
        Ok(Self {
            connection,
            strategy: strategy.to_owned(),
        })
    }

    pub fn filled_count(&self) -> Result<u32, String> {
        let count: i64 = self
            .connection
            .query_row(
                "SELECT count(*) FROM orders WHERE strategy = ?1 AND status = 'filled'",
                [&self.strategy],
                |row| row.get(0),
            )
            .map_err(|err| err.to_string())?;
        Ok(u32::try_from(count).unwrap_or(u32::MAX))
    }

    pub fn attempted(&self, slug: &str) -> Result<bool, String> {
        let found: Option<i64> = self
            .connection
            .query_row(
                "SELECT 1 FROM orders WHERE strategy = ?1 AND market_slug = ?2 LIMIT 1",
                rusqlite::params![self.strategy, slug],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| err.to_string())?;
        Ok(found.is_some())
    }

    pub fn filled_orders(&self) -> Result<Vec<FilledOrder>, String> {
        let mut statement = self
            .connection
            .prepare(
                "SELECT market_slug, outcome, filled_amount, filled_shares
                 FROM orders WHERE strategy = ?1 AND status = 'filled' ORDER BY id",
            )
            .map_err(|err| err.to_string())?;
        let rows = statement
            .query_map([&self.strategy], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                ))
            })
            .map_err(|err| err.to_string())?;
        let mut fills = Vec::new();
        for row in rows {
            let (slug, side, spent, shares) = row.map_err(|err| err.to_string())?;
            let spent = spent.ok_or_else(|| format!("{slug} 没有成交金额"))?;
            let shares = shares.ok_or_else(|| format!("{slug} 没有成交份额"))?;
            fills.push(FilledOrder {
                slug,
                side,
                spent: Decimal::from_str_exact(&spent)
                    .map_err(|_| format!("成交金额无法解析: {spent}"))?,
                shares: Decimal::from_str_exact(&shares)
                    .map_err(|_| format!("成交份额无法解析: {shares}"))?,
            });
        }
        Ok(fills)
    }

    pub fn remaining_budget(&self, budget: Decimal) -> Result<Decimal, String> {
        let mut statement = self
            .connection
            .prepare("SELECT amount_usdc, status FROM orders")
            .map_err(|err| err.to_string())?;
        let rows = statement
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|err| err.to_string())?;
        let mut reserved = Decimal::ZERO;
        for row in rows {
            let (amount, status) = row.map_err(|err| err.to_string())?;
            if status_reserves_budget(&status) {
                let amount = Decimal::from_str_exact(&amount)
                    .map_err(|_| format!("订单金额无法解析: {amount}"))?;
                reserved += amount * RESERVE_NUMERATOR;
            }
        }
        Ok(budget - reserved)
    }

    pub fn begin_order(
        &self,
        now: &str,
        slug: &str,
        outcome: &str,
        amount: Decimal,
        max_price: Decimal,
        budget: Decimal,
    ) -> Result<i64, String> {
        if amount <= Decimal::ZERO || budget <= Decimal::ZERO {
            return Err("下单金额和预算必须为正数".to_owned());
        }
        self.connection
            .execute_batch("BEGIN IMMEDIATE")
            .map_err(|err| err.to_string())?;
        let remaining = match self.remaining_budget(budget) {
            Ok(remaining) => remaining,
            Err(err) => {
                let _ = self.connection.execute_batch("ROLLBACK");
                return Err(err);
            }
        };
        if remaining < amount * RESERVE_NUMERATOR {
            let _ = self.connection.execute_batch("ROLLBACK");
            return Err("总预算不足，已停止下单（含历史订单与手续费预留）".to_owned());
        }
        let inserted = self.connection.execute(
            "INSERT INTO orders(
                created_at, updated_at, market_slug, strategy, outcome,
                amount_usdc, max_price, status
            ) VALUES (?1, ?1, ?2, ?3, ?4, ?5, ?6, 'submitting')",
            rusqlite::params![
                now,
                slug,
                self.strategy,
                outcome,
                amount.to_string(),
                max_price.to_string()
            ],
        );
        if let Err(err) = inserted {
            let _ = self.connection.execute_batch("ROLLBACK");
            return Err(err.to_string());
        }
        let id = self.connection.last_insert_rowid();
        self.connection
            .execute_batch("COMMIT")
            .map_err(|err| err.to_string())?;
        Ok(id)
    }

    pub fn finish_order(
        &self,
        now: &str,
        id: i64,
        status: &str,
        order_id: Option<&str>,
        filled_amount: Option<&str>,
        filled_shares: Option<&str>,
        trade_count: i64,
        response_json: &str,
    ) -> Result<(), String> {
        self.connection
            .execute(
                "UPDATE orders SET
                    updated_at = ?1, status = ?2, order_id = ?3, filled_amount = ?4,
                    filled_shares = ?5, trade_count = ?6, response_json = ?7
                 WHERE id = ?8",
                rusqlite::params![
                    now,
                    status,
                    order_id,
                    filled_amount,
                    filled_shares,
                    trade_count,
                    response_json,
                    id
                ],
            )
            .map_err(|err| err.to_string())?;
        Ok(())
    }
}

pub struct Signals {
    connection: Connection,
}

impl Signals {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            }
        }
        let connection = Connection::open(path).map_err(|err| err.to_string())?;
        connection
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS signals (
                    slug TEXT PRIMARY KEY,
                    selected_at TEXT NOT NULL,
                    second INTEGER NOT NULL,
                    side TEXT NOT NULL,
                    p_up REAL NOT NULL,
                    p_side REAL NOT NULL,
                    cost REAL NOT NULL,
                    expected_roi REAL NOT NULL,
                    shares REAL NOT NULL,
                    z REAL NOT NULL,
                    strike REAL NOT NULL,
                    opening_twap REAL NOT NULL,
                    fee_rate REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    trigger_mode TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS results (
                    slug TEXT PRIMARY KEY,
                    resolved_at TEXT NOT NULL,
                    up INTEGER NOT NULL,
                    final_twap REAL,
                    payload_json TEXT NOT NULL
                );",
            )
            .map_err(|err| err.to_string())?;
        Ok(Self { connection })
    }

    pub fn save_signal(
        &self,
        now: &str,
        signal: &Signal,
        payload_json: &str,
    ) -> Result<(), String> {
        self.connection
            .execute(
                "INSERT OR IGNORE INTO signals VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
                rusqlite::params![
                    signal.slug,
                    now,
                    signal.second,
                    signal.side.as_str(),
                    signal.p_up,
                    signal.p_side,
                    signal.entry_cost,
                    signal.expected_roi,
                    signal.shares,
                    signal.z,
                    signal.strike,
                    signal.opening_twap,
                    signal.fee_rate,
                    payload_json,
                    "first_ws_trigger"
                ],
            )
            .map_err(|err| err.to_string())?;
        Ok(())
    }

    pub fn save_result(
        &self,
        now: &str,
        slug: &str,
        up: bool,
        final_twap: Option<f64>,
    ) -> Result<(), String> {
        self.connection
            .execute(
                "INSERT OR REPLACE INTO results VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![slug, now, i64::from(up), final_twap, "{}"],
            )
            .map_err(|err| err.to_string())?;
        Ok(())
    }

    pub fn outcomes(&self) -> Result<Vec<(String, bool)>, String> {
        let mut statement = self
            .connection
            .prepare("SELECT slug, up FROM results")
            .map_err(|err| err.to_string())?;
        let rows = statement
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .map_err(|err| err.to_string())?;
        let mut outcomes = Vec::new();
        for row in rows {
            let (slug, up) = row.map_err(|err| err.to_string())?;
            outcomes.push((slug, up != 0));
        }
        Ok(outcomes)
    }

    pub fn report(&self) -> Result<String, String> {
        let mut statement = self
            .connection
            .prepare(
                "SELECT s.side, s.cost, s.shares, r.up
                 FROM signals s JOIN results r ON r.slug = s.slug
                 ORDER BY s.selected_at",
            )
            .map_err(|err| err.to_string())?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, f64>(1)?,
                    row.get::<_, f64>(2)?,
                    row.get::<_, i64>(3)?,
                ))
            })
            .map_err(|err| err.to_string())?;
        let mut n = 0.0;
        let mut wins = 0.0;
        let mut pnl = 0.0;
        let mut stake = 0.0;
        for row in rows {
            let (side, cost, shares, up) = row.map_err(|err| err.to_string())?;
            let win = (side == "YES" && up == 1) || (side == "NO" && up == 0);
            n += 1.0;
            wins += f64::from(u8::from(win));
            let trade_stake = shares * cost;
            stake += trade_stake;
            pnl += shares * (f64::from(u8::from(win)) - cost);
        }
        let unresolved: i64 = self
            .connection
            .query_row(
                "SELECT count(*) FROM signals s LEFT JOIN results r ON r.slug = s.slug WHERE r.slug IS NULL",
                [],
                |row| row.get(0),
            )
            .map_err(|err| err.to_string())?;
        let roi = if stake > 0.0 { pnl / stake } else { 0.0 };
        Ok(format!(
            "{{\"resolved\":{n},\"unresolved\":{unresolved},\"wins\":{wins},\"pnl\":{pnl},\"roi\":{roi}}}"
        ))
    }
}

pub fn now_rfc3339() -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let secs = (millis / 1000) as i64;
    let ms = (millis % 1000) as u32;
    format_unix(secs, ms)
}

fn format_unix(secs: i64, ms: u32) -> String {
    // 只用于日志和账本，不需要日历库。
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = tod / 3600;
    let minute = (tod % 3600) / 60;
    let second = tod % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{ms:03}Z")
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = if month <= 2 { y + 1 } else { y };
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::{Side, STRATEGY_NAME};
    use rust_decimal::Decimal;

    fn signal() -> Signal {
        Signal {
            slug: "btc-updown-5m-1000".to_owned(),
            second: 120,
            side: Side::Yes,
            p_up: 0.99,
            p_side: 0.99,
            entry_cost: 0.9063,
            expected_roi: 0.09,
            quote_event_ms: 1,
            shares: 5.0,
            z: 5.0,
            reason: "test".to_owned(),
            strike: 100.0,
            opening_twap: 100.0,
            fee_rate: 0.07,
            mean_final: 101.0,
            sigma_final: 1.0,
        }
    }

    #[test]
    fn rejected_order_releases_the_reserve_and_error_keeps_it() {
        let path = std::env::temp_dir().join(format!(
            "twap-exec-orders-{}-{}.sqlite3",
            std::process::id(),
            line!()
        ));
        let orders = Orders::open(&path, STRATEGY_NAME).unwrap();
        let budget = Decimal::from_str_exact("1.10").unwrap();
        let amount = Decimal::ONE;
        let price = Decimal::from_str_exact("0.94").unwrap();
        let first = orders
            .begin_order("t", "m1", "YES", amount, price, budget)
            .unwrap();
        assert!(orders
            .begin_order("t", "m2", "NO", amount, price, budget)
            .is_err());
        orders
            .finish_order("t", first, "rejected", None, None, None, 0, "{}")
            .unwrap();
        assert_eq!(orders.remaining_budget(budget).unwrap(), budget);
        let second = orders
            .begin_order("t", "m2", "NO", amount, price, budget)
            .unwrap();
        orders
            .finish_order("t", second, "error", None, None, None, 0, "{}")
            .unwrap();
        assert!(orders
            .begin_order("t", "m3", "YES", amount, price, budget)
            .is_err());
        assert_eq!(orders.filled_count().unwrap(), 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn signal_report_uses_shares_times_cost() {
        let path = std::env::temp_dir().join(format!(
            "twap-exec-signals-{}-{}.sqlite3",
            std::process::id(),
            line!()
        ));
        let signals = Signals::open(&path).unwrap();
        signals.save_signal("t", &signal(), "{}").unwrap();
        signals
            .save_result("t", "btc-updown-5m-1000", true, Some(101.0))
            .unwrap();
        let report = signals.report().unwrap();
        assert!(report.contains("\"wins\":1"));
        assert!(report.contains("\"resolved\":1"));
        let _ = std::fs::remove_file(path);
    }
}
