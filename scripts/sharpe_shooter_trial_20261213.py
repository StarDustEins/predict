"""One-shot BTC 5m live trial. Fixed markets, original ledger and no reusable override."""

import argparse
import asyncio
import logging
import math
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from poly_mm.sharpe_shooter import SharpeShooterConfig, SharpeShooterLiveEngine

FIRST = int(datetime(2026, 12, 13, 2, 45, tzinfo=UTC).timestamp())
STARTS = (FIRST, FIRST + 300, FIRST + 600)
END = FIRST + 900
BASE = -30.274454
BUDGET = 4.5
SLUGS = frozenset(f"btc-updown-5m-{ws}" for ws in STARTS)
DATA_DIR = Path("/var/lib/poly-mm-sharpe-shooter")


class Trial(SharpeShooterLiveEngine):
    def __init__(self, cfg):
        if not (
            cfg.settlement_only
            and not cfg.dry_run
            and cfg.slug_prefix == "btc-updown-5m-"
            and cfg.interval_sec == 300
            and cfg.split_usdc == cfg.capital_limit_usdc == 10
            and cfg.max_concurrent_splits == 1
            and cfg.max_daily_loss_usdc == 10
            and cfg.effective_max_window_loss_usdc == 1.5
            and cfg.quote_shares == 5
            and cfg.paired_only
            and not cfg.preopen_enabled
            and cfg.high_min_price >= 0.95
            and cfg.latency_guard_enabled
        ):
            raise ValueError("Unapproved trial settings")
        # Apply only to this process. Never clear history or change normal service limits.
        super().__init__(replace(cfg, settlement_only=False, max_daily_loss_usdc=BUDGET - BASE))
        if not self._audit_wallet or self._utc_day != "2026-12-13":
            raise ValueError("Missing verified wallet history or wrong date")
        if self._persisted_splits.keys() - self._settled - SLUGS:
            raise ValueError("Unexpected outstanding inventory")
        if not (self._attempted & SLUGS) and not math.isclose(
            self.daily_realized_pnl, BASE, abs_tol=1e-6
        ):
            raise ValueError("Initial PnL differs from audited baseline")
        # Keep the trial local to the system journal.
        self.notifier = Quiet()

    async def preflight(self):
        report = await super().preflight()
        if (
            report.get("geoblock", {}).get("blocked") is not False
            or report.get("approvals_fully_approved") is not True
            or self.wallet.lower() != self._audit_wallet.lower()
        ):
            raise RuntimeError("Live preflight unsuccessful")
        self.journal.write(
            "trial_start",
            windows=list(STARTS),
            baseline=BASE,
            additional_limit=BUDGET,
            attempted=sorted(self._attempted & SLUGS),
        )
        return report

    async def _fetch_gamma_market(self, ws):
        if ws not in STARTS:
            return None
        result = await super()._fetch_gamma_market(ws)
        if result and result["slug"] != f"btc-updown-5m-{ws}":
            raise ValueError("Wrong market")
        return result

    def _risk_blocked(self):
        return time.time() >= END or super()._risk_blocked()

    def can_split(self, w, now):
        return (
            w.window_start_sec in STARTS
            and w.slug == f"btc-updown-5m-{w.window_start_sec}"
            and w.slug not in self._attempted
            and w.slug not in self._settled
            and w.slug not in self._persisted_splits
            and w.window_start_sec - 30 <= now < w.window_start_sec + 240
            and not self._risk_blocked()
        )

    async def _execute_split(self, win):
        if not self.can_split(win, time.time()):
            self._splitting_ws.discard(win.window_start_sec)
            return
        await super()._execute_split(win)

    async def _exec_place(self, win, act):
        if (
            win.slug not in SLUGS
            or (win.window_start_sec, 1 - act.side_idx) in self._in_flight_side
            or act.size != 5
            or win.slug not in self._attempted
            or win.split_shares != 10
            or not win.window_start_sec + 5 <= time.time() < win.window_start_sec + 270
        ):
            self._in_flight_side.discard((win.window_start_sec, act.side_idx))
            return
        await super()._exec_place(win, act)

    def finished(self, now):
        exhausted = now >= END or self.halted or SLUGS <= self._settled
        return (
            exhausted
            and not self._splitting_ws
            and not self._redeeming_ws
            and not self._in_flight_side
            and not any(w.split_confirmed for w in self.windows.values())
        )

    async def _lifecycle_loop(self):
        task = asyncio.create_task(super()._lifecycle_loop())
        try:
            while not self._stop_event.is_set():
                if self.finished(time.time()):
                    self.journal.write(
                        "trial_stop",
                        settled=sorted(self._settled & SLUGS),
                        pnl=round(self.daily_realized_pnl - BASE, 6),
                        reason=self.halt_reason or "complete",
                    )
                    self._request_stop()
                    return
                await asyncio.sleep(1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class Quiet:
    async def send(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = SharpeShooterConfig.from_json("config/research/btc_5m_sharpe_shooter_live_10usd.json")
    cfg.data_dir = str(DATA_DIR)
    asyncio.run(Trial(cfg).run())
