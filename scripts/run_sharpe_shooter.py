#!/usr/bin/env python3
"""CLI entrypoint for running the @sharpe-shooter Split + Sell-Only Maker engine."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from poly_mm.sharpe_shooter import SharpeShooterConfig, SharpeShooterLiveEngine


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run @sharpe-shooter BTC 5m Split + Sell-Only Maker")
    p.add_argument(
        "--config",
        default="config/research/btc_5m_sharpe_shooter_live_5usd.json",
        help="Path to JSON config file",
    )
    p.add_argument("--env-file", default=None, help="Override .env file path")
    p.add_argument("--data-dir", default=None, help="Override runtime data/journal directory")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run mode (live WS, zero real orders/splits)",
    )
    p.add_argument("--live", action="store_true", help="Confirm live execution with real USDC")
    p.add_argument(
        "--approve-missing",
        action="store_true",
        help="Submit gasless approvals for any missing ERC20/ERC1155 allowances",
    )
    p.add_argument("--preflight-only", action="store_true", help="Run preflight checks and exit")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    # Never print full Telegram bot URLs containing bot tokens at INFO level
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    cfg = SharpeShooterConfig.from_json(Path(args.config))
    if args.env_file:
        cfg.env_file = args.env_file
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.dry_run:
        cfg.dry_run = True
    elif not args.live and not args.preflight_only and not cfg.dry_run:
        print(
            "Safety guard: config has dry_run=false. Pass `--live` explicitly to trade real USDC, "
            "or `--dry-run` for live-feed paper simulation, or `--preflight-only` to check feeds.",
            file=sys.stderr,
        )
        return 2

    engine = SharpeShooterLiveEngine(cfg)
    asyncio.run(
        engine.run(preflight_only=args.preflight_only, approve_missing=args.approve_missing)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
