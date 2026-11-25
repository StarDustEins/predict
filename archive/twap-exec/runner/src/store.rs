use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use chrono::{FixedOffset, TimeZone, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use twap_engine::{V3Candidate, V3EmpiricalStats, V3Input, V3Side};

use crate::model::Market;

pub struct Store {
    db: Connection,
    journal: File,
}

impl Store {
    pub fn open(directory: &Path) -> anyhow::Result<Self> {
        fs::create_dir_all(directory)?;
        let db = Connection::open(directory.join("v3.sqlite3"))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
             CREATE TABLE IF NOT EXISTS markets(slug TEXT PRIMARY KEY, start INTEGER, end INTEGER, metadata TEXT, open_ref REAL, ref_points INTEGER);
             CREATE TABLE IF NOT EXISTS orders(slug TEXT PRIMARY KEY, side TEXT, token TEXT, created_ms INTEGER, attempts INTEGER, status TEXT, order_id TEXT, amount REAL, cost REAL, shares REAL, pnl REAL, final INTEGER DEFAULT 0, resolved_ms INTEGER, external_sell INTEGER DEFAULT 0, response TEXT);
             CREATE TABLE IF NOT EXISTS observations(slug TEXT, ts INTEGER, bucket TEXT, z_bucket TEXT, z REAL, side TEXT, ask REAL, PRIMARY KEY(slug,ts));
             CREATE TABLE IF NOT EXISTS outcomes(slug TEXT PRIMARY KEY, up INTEGER, known_ms INTEGER);
             CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts INTEGER, slug TEXT, kind TEXT, payload TEXT);
             CREATE INDEX IF NOT EXISTS observations_cell ON observations(bucket,z_bucket,slug);
             CREATE INDEX IF NOT EXISTS orders_final ON orders(final,resolved_ms);
             UPDATE orders SET status='unknown_after_error' WHERE status='inflight';"
        )?;
        let journal = OpenOptions::new()
            .append(true)
            .create(true)
            .open(directory.join("trades.jsonl"))?;
        Ok(Self { db, journal })
    }

    pub fn market(&self, market: &Market) -> anyhow::Result<()> {
        self.db.execute(
            "INSERT OR IGNORE INTO markets(slug,start,end,metadata) VALUES(?1,?2,?3,?4)",
            params![
                market.slug,
                market.start,
                market.end,
                serde_json::to_string(market)?
            ],
        )?;
        Ok(())
    }

    pub fn opening(&self, slug: &str) -> anyhow::Result<Option<f64>> {
        Ok(self
            .db
            .query_row("SELECT open_ref FROM markets WHERE slug=?1", [slug], |r| {
                r.get::<_, Option<f64>>(0)
            })
            .optional()?
            .flatten())
    }

    pub fn save_opening(&self, slug: &str, price: f64, points: usize) -> anyhow::Result<()> {
        self.db.execute(
            "UPDATE markets SET open_ref=?2,ref_points=?3 WHERE slug=?1 AND open_ref IS NULL",
            params![slug, price, points as i64],
        )?;
        Ok(())
    }

    pub fn observe(&self, input: &V3Input, z: f64) -> anyhow::Result<()> {
        let side = if z >= 0.0 { "Up" } else { "Down" };
        let ask = if z >= 0.0 {
            input.up_ask
        } else {
            input.down_ask
        };
        self.db.execute(
            "INSERT OR IGNORE INTO observations VALUES(?1,?2,?3,?4,?5,?6,?7)",
            params![
                input.slug,
                input.now_secs,
                twap_engine::v3_time_bucket(input.secs_left),
                twap_engine::v3_z_bucket(z),
                z.abs(),
                side,
                ask
            ],
        )?;
        Ok(())
    }

    pub fn empirical(&self, secs_left: f64, z: f64) -> anyhow::Result<Option<V3EmpiricalStats>> {
        // 一回合在同一格最多计一票，取该回合最差观察，避免重复采样夸大独立样本数。
        let result = self.db.query_row(
            "SELECT count(*),coalesce(sum(won),0) FROM (
             SELECT o.slug,min((o.side='Up')=r.up) AS won FROM observations o JOIN outcomes r USING(slug)
             WHERE o.bucket=?1 AND o.z_bucket=?2 GROUP BY o.slug)",
            params![
                twap_engine::v3_time_bucket(secs_left),
                twap_engine::v3_z_bucket(z)
            ],
            |r| Ok((r.get::<_, u32>(0)?, r.get::<_, u32>(1)?)),
        )?;
        Ok((result.0 > 0).then_some(V3EmpiricalStats {
            observations: result.0,
            rounds: result.0,
            wins: result.1,
        }))
    }

    #[cfg(test)]
    pub fn order_state(&self, slug: &str, now_ms: i64) -> anyhow::Result<(bool, Option<f64>)> {
        let (blocked, last_ms) = self.order_state_raw(slug)?;
        Ok((blocked, last_ms.map(|ts| (now_ms - ts) as f64 / 1000.0)))
    }

    pub fn order_state_raw(&self, slug: &str) -> anyhow::Result<(bool, Option<i64>)> {
        let row = self
            .db
            .query_row(
                "SELECT status,attempts,created_ms FROM orders WHERE slug=?1",
                [slug],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, u32>(1)?,
                        r.get::<_, i64>(2)?,
                    ))
                },
            )
            .optional()?;
        Ok(row.map_or((false, None), |(status, attempts, ts)| {
            let blocked = attempts >= 4
                || !matches!(
                    status.as_str(),
                    "rejected" | "build_error" | "not_filled_verified"
                );
            (blocked, Some(ts))
        }))
    }

    pub fn begin(
        &self,
        market: &Market,
        candidate: &V3Candidate,
        now_ms: i64,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            candidate.shares >= market.min_size - 1e-9,
            "订单股数低于市场最小值"
        );
        let token = &market.tokens[usize::from(candidate.side == V3Side::Down)];
        let changed = self.db.execute(
            "INSERT INTO orders(slug,side,token,created_ms,attempts,status,amount) VALUES(?1,?2,?3,?4,1,'inflight',?5)
             ON CONFLICT(slug) DO UPDATE SET side=excluded.side,token=excluded.token,created_ms=excluded.created_ms,attempts=orders.attempts+1,status='inflight',order_id=NULL,cost=NULL,shares=NULL,response=NULL
             WHERE orders.status IN ('rejected','build_error','not_filled_verified') AND orders.attempts<4 AND excluded.created_ms-orders.created_ms>=1500",
            params![market.slug,candidate.side.as_str(),token,now_ms,candidate.max_cost])?;
        anyhow::ensure!(changed == 1, "本回合已锁定或尝试次数已用完");
        Ok(())
    }

    pub fn finish(
        &mut self,
        slug: &str,
        status: &str,
        id: Option<&str>,
        cost: Option<f64>,
        shares: Option<f64>,
        payload: &Value,
    ) -> anyhow::Result<()> {
        self.db.execute("UPDATE orders SET status=?2,order_id=coalesce(?3,order_id),cost=?4,shares=?5,response=?6 WHERE slug=?1",
            params![slug,status,id,cost,shares,payload.to_string()])?;
        self.event(slug, status, payload)
    }

    pub fn event(&mut self, slug: &str, kind: &str, payload: &Value) -> anyhow::Result<()> {
        let ts = Utc::now().timestamp_millis();
        self.db.execute(
            "INSERT INTO events(ts,slug,kind,payload) VALUES(?1,?2,?3,?4)",
            params![ts, slug, kind, payload.to_string()],
        )?;
        writeln!(
            self.journal,
            "{}",
            json!({"ts":ts,"slug":slug,"status":kind,"mode":"real","payload":payload})
        )?;
        self.journal.sync_data()?;
        Ok(())
    }

    pub fn pending_markets(&self, now: i64) -> anyhow::Result<Vec<Market>> {
        let mut stmt = self.db.prepare("SELECT metadata FROM markets WHERE end+20<=?1 AND (slug NOT IN (SELECT slug FROM outcomes) OR EXISTS (SELECT 1 FROM orders o WHERE o.slug=markets.slug AND o.status='filled' AND o.final=0 AND o.external_sell=0)) ORDER BY end")?;
        let rows = stmt.query_map([now], |r| r.get::<_, String>(0))?;
        rows.map(|row| Ok(serde_json::from_str(&row?)?)).collect()
    }

    pub fn unknown_orders(&self) -> anyhow::Result<Vec<Value>> {
        let mut stmt = self.db.prepare("SELECT slug,token,created_ms,order_id FROM orders WHERE status IN ('unknown_after_error','accepted_unmatched')")?;
        let rows = stmt.query_map([], |r| Ok(json!({"slug":r.get::<_,String>(0)?,"token":r.get::<_,String>(1)?,"created_ms":r.get::<_,i64>(2)?,"order_id":r.get::<_,Option<String>>(3)?})))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn outcome(&mut self, market: &Market, up: bool, activity: &Value) -> anyhow::Result<()> {
        let now_ms = Utc::now().timestamp_millis();
        let tx = self.db.transaction()?;
        let outcome_inserted = tx.execute(
            "INSERT OR IGNORE INTO outcomes VALUES(?1,?2,?3)",
            params![market.slug, up, now_ms],
        )? == 1;
        let order = tx.query_row("SELECT side,cost,shares,token FROM orders WHERE slug=?1 AND status='filled' AND final=0",[&market.slug],|r| Ok((r.get::<_,String>(0)?,r.get::<_,f64>(1)?,r.get::<_,f64>(2)?,r.get::<_,String>(3)?))).optional()?;
        let mut final_result = None;
        if let Some((side, cost, shares, token)) = order {
            let external = activity.as_array().map(|rows| {
                rows.iter().any(|r| {
                    (r["token_id"] == token || r["asset"] == token) && r["side"] == "SELL"
                })
            });
            if external == Some(true) {
                tx.execute(
                    "UPDATE orders SET external_sell=1 WHERE slug=?1",
                    [&market.slug],
                )?;
            } else if external == Some(false) {
                let pnl = if (side == "Up") == up {
                    shares - cost
                } else {
                    -cost
                };
                tx.execute(
                    "UPDATE orders SET final=1,pnl=?2,resolved_ms=?3 WHERE slug=?1",
                    params![market.slug, pnl, now_ms],
                )?;
                final_result = Some(pnl);
            }
        }
        tx.commit()?;
        if outcome_inserted || final_result.is_some() {
            self.event(&market.slug,"official_resolution", &json!({"up":up,"pnl":final_result,"resolution_source":"polymarket","final":final_result.is_some()}))?;
            logln!(
                "官方结算 {} {} 盈亏 {:?} USDT 成交核验={}",
                market.slug,
                if up { "Up" } else { "Down" },
                final_result,
                activity.is_array()
            );
        }
        Ok(())
    }

    pub fn risk(&self, now_ms: i64, daily_loss_limit: f64) -> anyhow::Result<(bool, String)> {
        let unknown: i64 = self.db.query_row("SELECT count(*) FROM orders WHERE status IN ('inflight','unknown_after_error','accepted_unmatched')",[],|r|r.get(0))?;
        if unknown > 0 {
            return Ok((true, "在途或成交待核对".into()));
        }
        let unresolved: i64 = self.db.query_row(
            "SELECT count(*) FROM orders WHERE status='filled' AND final=0 AND external_sell=0 AND slug IN (SELECT slug FROM outcomes)",
            [],
            |r| r.get(0),
        )?;
        if unresolved > 0 {
            return Ok((true, "官方结果已出，成交活动尚未核验".into()));
        }
        let offset = FixedOffset::east_opt(8 * 3600).unwrap();
        let now = offset.timestamp_millis_opt(now_ms).unwrap();
        let midnight = now
            .date_naive()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_local_timezone(offset)
            .unwrap()
            .timestamp_millis();
        let daily: f64 = self.db.query_row(
            "SELECT coalesce(sum(-pnl),0) FROM orders WHERE final=1 AND pnl<0 AND resolved_ms>=?1",
            [midnight],
            |r| r.get(0),
        )?;
        if daily_loss_limit > 0.0 && daily >= daily_loss_limit {
            return Ok((
                true,
                format!("MYT当日已确认亏损{daily:.3}/{daily_loss_limit:.2} USDT，次日00:00恢复"),
            ));
        }
        let mut stmt = self.db.prepare("SELECT pnl,resolved_ms FROM orders WHERE final=1 AND external_sell=0 ORDER BY resolved_ms DESC LIMIT 3")?;
        let values = stmt
            .query_map([], |r| Ok((r.get::<_, f64>(0)?, r.get::<_, i64>(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        if values.len() == 3 && values.iter().all(|r| r.0 < 0.0) && now_ms - values[0].1 < 1800_000
        {
            return Ok((true, "连续3笔最终亏损，暂停30分钟".into()));
        }
        Ok((false, String::new()))
    }

    pub fn summary(&self) -> anyhow::Result<Value> {
        Ok(self.db.query_row("SELECT count(*),coalesce(sum(final),0),coalesce(sum(pnl),0),coalesce(sum(pnl>0),0),coalesce(sum(coalesce(cost,amount)),0) FROM orders WHERE status='filled'",[],|r|Ok(json!({"filled":r.get::<_,i64>(0)?,"settled":r.get::<_,i64>(1)?,"pnl_usdt":r.get::<_,f64>(2)?,"wins":r.get::<_,i64>(3)?,"filled_usdt":r.get::<_,f64>(4)?})))?)
    }
}

pub fn atomic_json(path: &Path, value: &Value) -> anyhow::Result<()> {
    let temporary = path.with_extension("json.tmp");
    let mut file = File::create(&temporary)?;
    file.write_all(serde_json::to_string(value)?.as_bytes())?;
    file.sync_all()?;
    fs::rename(temporary, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_store(test: impl FnOnce(&mut Store, &Path)) {
        static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "twap-v3-{}-{}-{}",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap(),
            SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let mut store = Store::open(&directory).unwrap();
        test(&mut store, &directory);
        drop(store);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn restart_keeps_order_id_and_blocks_unknown_submission() {
        with_store(|store, directory| {
            store.db.execute("INSERT INTO orders(slug,token,status,attempts,created_ms,order_id) VALUES('round','1','inflight',1,1000,'0x123')", []).unwrap();
            let reopened = Store::open(directory).unwrap();
            assert_eq!(reopened.unknown_orders().unwrap()[0]["order_id"], "0x123");
            assert!(reopened.order_state("round", 3000).unwrap().0);
            assert!(reopened.risk(3000, 4.0).unwrap().0);
        });
    }

    #[test]
    fn only_verified_failures_allow_a_fresh_attempt() {
        with_store(|store, _| {
            store.db.execute("INSERT INTO orders(slug,status,attempts,created_ms) VALUES('round','inflight',1,1000)", []).unwrap();
            for status in [
                "filled",
                "unknown_after_error",
                "accepted_unmatched",
                "inflight",
            ] {
                store
                    .finish("round", status, Some("id"), None, None, &json!({}))
                    .unwrap();
                assert!(store.order_state("round", 3000).unwrap().0, "{status}");
            }
            for status in ["rejected", "build_error", "not_filled_verified"] {
                store
                    .finish("round", status, None, None, None, &json!({}))
                    .unwrap();
                assert!(!store.order_state("round", 3000).unwrap().0, "{status}");
            }
            store
                .db
                .execute("UPDATE orders SET attempts=4", [])
                .unwrap();
            assert!(store.order_state("round", 3000).unwrap().0);
        });
    }

    #[test]
    fn official_result_without_verified_trade_activity_pauses_new_orders() {
        with_store(|store, _| {
            store.db.execute("INSERT INTO orders(slug,status,attempts,created_ms) VALUES('round','filled',1,1000)", []).unwrap();
            store
                .db
                .execute(
                    "INSERT INTO outcomes(slug,up,known_ms) VALUES('round',1,2000)",
                    [],
                )
                .unwrap();
            assert_eq!(
                store.risk(3000, 4.0).unwrap(),
                (true, "官方结果已出，成交活动尚未核验".into())
            );
        });
    }

    #[test]
    fn daily_loss_counts_final_losses_and_resets_at_myt_midnight() {
        with_store(|store, _| {
            let now = 1795507200000_i64;
            for (slug, pnl, final_result) in
                [("loss1", -2.0, 1), ("gain", 8.0, 1), ("pending", -2.0, 0)]
            {
                store.db.execute("INSERT INTO orders(slug,status,pnl,final,resolved_ms) VALUES(?1,'filled',?2,?3,?4)", params![slug,pnl,final_result,now]).unwrap();
            }
            assert!(!store.risk(now, 4.0).unwrap().0);
            store
                .db
                .execute("UPDATE orders SET final=1 WHERE slug='pending'", [])
                .unwrap();
            assert!(store.risk(now, 4.0).unwrap().0);
            assert!(!store.risk(now + 86_400_000, 4.0).unwrap().0);
        });
    }
}
