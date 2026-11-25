//! BTC 5分钟 v3 全自动套利实盘入口，支持分数 Kelly 动态仓位与 FOK 执行。
#[macro_use]
mod log;
mod execution;
mod model;
mod network;
mod session;
mod store;

use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(about = "BTC 5分钟 v3 全自动套利执行器（分数 Kelly + FOK）")]
struct Args {
    /// 只验证认证与现金，不下单。
    #[arg(long)]
    check: bool,
    #[arg(long)]
    execute: bool,
    #[arg(long)]
    yes: bool,
    #[arg(long, default_value_t = 1000.0)]
    budget: f64,
    /// 分数 Kelly 仓位系数（默认 0.25；设为 0 则退化为固定市场最小股数）。
    #[arg(long, default_value_t = 0.25)]
    kelly_fraction: f64,
    /// 单笔名义本金上限（USDT）。
    #[arg(long, default_value_t = 30.0)]
    max_order_usdt: f64,
    /// MYT 单日已确认亏损熔断上限（USDT；0 表示按单笔上限与预算自动计算）。
    #[arg(long, default_value_t = 0.0)]
    daily_loss_limit: f64,
    #[arg(long, default_value_t = 0)]
    target_fills: u64,
    #[arg(long, default_value_t = 0)]
    markets: u64,
    #[arg(long, default_value = "data/v3")]
    data_dir: PathBuf,
    #[arg(long)]
    env_file: Option<PathBuf>,
    #[arg(long, default_value = "data/v3/bot.log")]
    log: PathBuf,
}

impl Args {
    pub fn effective_daily_loss_limit(&self) -> f64 {
        if self.daily_loss_limit > 0.0 {
            return self.daily_loss_limit;
        }
        let base = if self.kelly_fraction > 0.0 {
            (self.max_order_usdt * 2.0).max(10.0)
        } else {
            10.0
        };
        base.min((self.budget * 0.25).max(4.0))
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    if let Err(error) = run().await {
        logln!("v3 执行器停止 {error}");
        std::process::exit(1);
    }
}

async fn run() -> anyhow::Result<()> {
    let args = Args::parse();
    log::init(&args.log)?;
    anyhow::ensure!(
        args.budget.is_finite() && args.budget >= 0.1,
        "预算必须至少为0.1 USDT"
    );
    anyhow::ensure!(
        args.kelly_fraction.is_finite() && (0.0..=1.0).contains(&args.kelly_fraction),
        "kelly_fraction 必须在 [0.0, 1.0]"
    );
    anyhow::ensure!(
        args.max_order_usdt.is_finite() && args.max_order_usdt >= 1.0,
        "max_order_usdt 必须至少为 1.0 USDT"
    );
    anyhow::ensure!(
        args.daily_loss_limit.is_finite() && args.daily_loss_limit >= 0.0,
        "daily_loss_limit 必须为非负数"
    );
    anyhow::ensure!(!args.execute || args.yes, "实盘需要 --execute --yes");
    if let Some(path) = args.env_file.as_ref() {
        dotenvy::from_path(path).map_err(|_| anyhow::anyhow!("凭证文件读取失败"))?;
    } else {
        let _ = dotenvy::dotenv();
    }
    if args.check {
        return execution::check_account().await;
    }
    session::run(args).await
}
