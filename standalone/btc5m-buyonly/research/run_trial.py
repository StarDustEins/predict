"""Separate, fail-closed entrypoint for one approved BTC 5m AB5 submission."""

import argparse
import hashlib
import os
import subprocess
import time
from pathlib import Path

from live_account import check
from nautilus_trader.model import InstrumentId, StrategyId

from btc5m_buyonly.config import BuyOnlyMMConfig, load_params
from btc5m_buyonly.node import LiveCredentials, build_live_node
from btc5m_buyonly.storage import TradeStore
from btc5m_buyonly.strategy import BuyOnlyFavoriteMMStrategy
from btc5m_buyonly.trial import NS, Trial

ROOT = Path("/var/lib/btc5m-ab5-trial-1212")
CONFIG = Path(__file__).resolve().parents[1] / "configs/btc_5m_ab5_paper.json"
HASH = "28e19f850962d6a09442803c075955802fcb7799855dd050c58ebc101f8e6188"


def interrupted():
    unit = "btc5m-buyonly-opt-live.service"
    status = subprocess.check_output(
        ["systemctl", "show", unit, "-p", "ActiveState", "-p", "UnitFileState"],
        text=True,
        timeout=5,
    )
    return set(status.splitlines()) != {"ActiveState=inactive", "UnitFileState=disabled"}


def main(until):
    os.umask(0o077)
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != HASH:
        raise RuntimeError("AB5 configuration changed")
    if interrupted() or check() != 0 or interrupted():
        raise RuntimeError("Cannot establish exclusive flat start")
    params = load_params(CONFIG)
    creds = LiveCredentials.from_env(load_env_file=False)
    if creds.missing_live_fields():
        raise RuntimeError("Incomplete credentials")
    trial = Trial(ROOT, until * NS, time.time_ns())
    store = TradeStore(ROOT / "trades.db")
    try:
        cfg = BuyOnlyMMConfig(
            spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
            strategy_id=StrategyId("POLY-AB5-BTC5M"),
            params=params,
            store=store,
        )
        # No relayer, wallet sweeping, account-wide cancellation, alerts, or resubmission.
        strategy = BuyOnlyFavoriteMMStrategy(cfg)
        strategy._trial = trial
        node = build_live_node(
            credentials=creds,
            strategy=strategy,
            node_name="ab5-bounded",
            execution_retries=0,
            reconciliation=True,
        )
        node.run()
    finally:
        store.close(wait_sec=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", required=True, type=int)
    parser.add_argument("--one-build-5-shares-9-20-total", action="store_true", required=True)
    main(parser.parse_args().until)
