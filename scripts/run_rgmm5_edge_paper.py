"""Standalone, sandbox-only Regime-MM 5m paper node with live public volatility inputs."""

import argparse
import asyncio
from pathlib import Path

from poly_mm.config import load_params
from poly_mm.node import LiveCredentials
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.regime_mm import RegimeAdaptiveMMParams
from poly_mm.service import build_multi_strategy_runtime, load_service_manifest

MANIFEST = Path(__file__).resolve().parents[1] / "config/research/paper_service_rgmm5_edge.json"
STRATEGY = "POLY-PAPER-RGMM5EDGE"
TURN_MANIFEST = MANIFEST.with_name("paper_service_rgmm5_edge_turn.json")
TURN_STRATEGY = "POLY-PAPER-RGMM5TURN"


def build(path=MANIFEST, *, dry_run=False, turn=False):
    manifest = load_service_manifest(path)
    (slot,) = manifest.enabled_strategies
    if (
        manifest.mode != "paper"
        or slot.mode != "paper"
        or slot.id != (TURN_STRATEGY if turn else STRATEGY)
        or manifest.portfolio_risk.enabled
        or manifest.daily_maintenance.enabled
    ):
        raise ValueError("Expected the isolated Edge paper manifest")
    config = load_params(slot.config)
    model = RegimeAdaptiveMMParams.model_validate(config.regime_mm)
    if (
        config.strategy_type != "regime_mm"
        or config.symbol != "BTC"
        or config.interval_mins != 5
        or not model.chop_only
        or model.chop_turn_min_price != (0.45 if turn else None)
        or (turn and model.chop_turn_max_tau_sec != 120)
        or model.max_entries_per_window != 1
        or config.dynamic_sizing_enabled
        or model.execution_mode != "taker_only"
        or model.order_size != 5
        or model.max_net_shares != 5
    ):
        raise ValueError("Expected fixed 5-share BTC 5m Edge settings")
    runtime = build_multi_strategy_runtime(
        manifest,
        credentials=LiveCredentials(),
        dry_run=dry_run,
        tg_enabled=False,
        heartbeat_sec=30,
        data_dir="data/paper_rgmm5_turn" if turn else "data/paper",
    )
    if (
        runtime.include_exec_client
        or runtime.worker is not None
        or runtime.notifier.enabled
        or runtime.backend_label != "SandboxExecutionClient"
        or not runtime.use_binance_feed
        or not isinstance(runtime.strategies[0], PaperBuyOnlyMMStrategy)
        or runtime.intel_hub is None
    ):
        runtime.close()
        raise RuntimeError("Expected sandbox execution and public market data only")
    return runtime


async def run(runtime):
    # Keep the same public volatility inputs as the parent, without starting the
    # portfolio controller, global PG reconciliation or a Telegram poller.
    await runtime.warmup.warmup_async(proxy_url=None, logger=None)
    await runtime.intel_hub.warmup_async()
    async with asyncio.TaskGroup() as tasks:
        poll = tasks.create_task(runtime.intel_hub.run_loop())
        try:
            await runtime.node.run_async()
        finally:
            poll.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--turn", action="store_true", help="Use the isolated depth turn paper slot"
    )
    args = parser.parse_args()
    rt = build(TURN_MANIFEST if args.turn else MANIFEST, dry_run=args.dry_run, turn=args.turn)
    try:
        strategy = TURN_STRATEGY if args.turn else STRATEGY
        print(strategy, rt.mode, rt.backend_label, rt.base_latency_ms, "ms", flush=True)
        if not args.dry_run:
            asyncio.run(run(rt))
    finally:
        rt.close()
