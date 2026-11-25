//! twap-settlement 的纯决策层。
//!
//! 实盘触发是 BTC 和 ETH 每个 5 分钟市场在第 120–180 秒的第一笔合格信号，
//! 不是回测里按期望收益挑最好的那一秒。阈值保持 min_p 0.955、max_cost 0.95、
//! 滑点 0。开盘 TWAP 只允许精确毫秒或向前 1 秒，不能放宽。

mod book;
mod feeds;
mod forecast;
mod ledger;
mod math;
mod stake;
mod strategy;
mod v3;

pub use book::{PriceBook, PricePoint, Quote, QuoteBook};
pub use feeds::{
    parse_feed, traded_symbol, FeedTick, CHAINLINK_TOPIC, TRADED_SYMBOLS, TWAP60_TOPIC,
};
pub use forecast::{settlement_forecast, Forecast};
pub use ledger::{now_rfc3339, FilledOrder, Orders, Signals};
pub use math::{all_in_cost, brownian_variance_factor, norm_cdf};
pub use stake::{cash_pnl, next_stake, order_usdc, sized_stake, StakePlan};
pub use strategy::{
    limit_price, official_up, order_error_status, Row, SettlementStrategy, Side, Signal,
    DECISION_HI, DECISION_LO, STRATEGY_NAME,
};
pub use v3::{
    fee as v3_fee, time_bucket as v3_time_bucket, wilson_lower as v3_wilson_lower,
    z_bucket as v3_z_bucket, Candidate as V3Candidate, Config as V3Config, Decision as V3Decision,
    DepthLevel as V3DepthLevel, EmpiricalStats as V3EmpiricalStats, Input as V3Input,
    Side as V3Side,
};
