"""One-shot BTC 5m live trial. Fixed markets, original ledger and no reusable override."""

import argparse
import asyncio
import json
import logging
import math
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from poly_mm.sharpe_shooter import SharpeShooterConfig, SharpeShooterLiveEngine
from poly_mm.sharpe_shooter.engine import DATA_API

FIRST = int(datetime(2026, 12, 13, 3, 25, tzinfo=UTC).timestamp())
STARTS = tuple(FIRST + k * 300 for k in range(6))
END = FIRST + 1800
BASE = -30.524454
BUDGET = 1.50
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
        super().__init__(
            replace(
                cfg,
                settlement_only=False,
                max_daily_loss_usdc=BUDGET - BASE,
                split_usdc=5.0,
                capital_limit_usdc=5.0,
                max_window_loss_usdc=0.25,
                high_min_price=0.95,
                high_max_price=0.99,
                high_min_edge_cents=3.0,
                intraday_start_sec=5,
                intraday_cutoff_sec=150,
                low_wing_enabled=False,
            )
        )
        self._samples = {}
        self._submitted = set(self._orders)
        self._confirmed_cancel = set()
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
            or report["collateral_usdc"] < 10
            or self.wallet.lower() != self._audit_wallet.lower()
        ):
            raise RuntimeError("Live preflight unsuccessful")
        self.journal.write(
            "micro_start",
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
            and w.window_start_sec - 30 <= now < w.window_start_sec + 110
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
            or win.slug in self._submitted
            or act.phase != "high_endgame"
            or not 0.95 <= act.price <= 0.99
            or win.split_shares != 5
            or not win.window_start_sec + 5 <= time.time() < win.window_start_sec + 150
        ):
            self._in_flight_side.discard((win.window_start_sec, act.side_idx))
            return
        # Count attempted submissions before the network call, including uncertain outcomes.
        self._submitted.add(win.slug)
        self.journal.write(
            "micro_order_intent", slug=win.slug, side=act.side_idx, price=act.price, size=act.size
        )
        await super()._exec_place(win, act)

    def _handle_user_event(self, event):
        super()._handle_user_event(event)
        order = getattr(event, "payload", None)
        if (
            getattr(event, "type", "") == "order"
            and str(getattr(order, "status", "")).upper() in ("CANCELED", "CANCELLED")
            and str(getattr(order, "size_matched", ""))
            and float(order.size_matched) == 0
        ):
            self._confirmed_cancel.add(str(order.id))

    async def _exec_cancel(self, win, act):
        # There can never be a replacement order. A WS zero-fill cancel is final
        # only for local cleanup. Verify again against settled wallet activity.
        try:
            start = time.monotonic()
            await self.client.cancel_order(order_id=act.order_id)
            ms = (time.monotonic() - start) * 1000
            self.metrics.cancel_ms.append(ms)
            tr = self.latency_guard.on_exec_latency(time.time(), "cancel", ms)
            if tr:
                await self._handle_latency_transition(tr, time.time())
            for _ in range(5):
                if act.order_id in self._confirmed_cancel:
                    break
                await self._reconcile_single_order(win, act.side_idx, act.order_id)
                if win.active_orders[act.side_idx] is None:
                    break
                await asyncio.sleep(0.15)
            if (
                win.active_orders[act.side_idx] is not None
                and act.order_id not in self._confirmed_cancel
            ):
                raise RuntimeError("No terminal cancel evidence")
            win.on_order_closed(act.side_idx, act.order_id)
            self.journal.write(
                "cancel",
                slug=win.slug,
                order_id=act.order_id,
                reason=act.reason,
                rtt_ms=round(ms, 1),
            )
        except Exception as exc:
            self.journal.write("micro_cancel_error", slug=win.slug, reason=str(exc))
            await self._trigger_halt("Unverified micro cancel")
        finally:
            self._in_flight_side.discard((win.window_start_sec, act.side_idx))

    async def _verify_sales(self, win, *, cancel_open=False):
        if cancel_open:
            return await super()._verify_sales(win, cancel_open=True)
        try:
            return await super()._verify_sales(win)
        except Exception as exc:
            # Some canceled orders disappear from the CLOB index after expiry.
            if "not found" not in str(exc).lower() and "not terminal" not in str(exc).lower():
                raise
            orders = self._orders.get(win.slug, {})
            records = [
                json.loads(line)
                for line in self.journal._path.read_text().splitlines()
                if line.strip()
            ]
            terminal = {
                r["order_id"]
                for r in records
                if r.get("slug") == win.slug
                and (
                    r.get("event") == "cancel"
                    or (
                        r.get("event") == "order_closed"
                        and r.get("status") in ("CANCELED", "CANCELLED")
                    )
                )
            }
            if (
                not orders
                or not set(orders) <= terminal
                or any(r.get("slug") == win.slug and r.get("event") == "fill" for r in records)
            ):
                raise
            response = await self.http.get(
                DATA_API + "/activity",
                params={"user": self.wallet, "start": win.window_start_sec - 360, "limit": 500},
            )
            response.raise_for_status()
            page = response.json()
            rows = [r for r in page["data"] if r["condition_id"] == win.condition_id]
            if (
                page["pagination"]["has_more"]
                or any(r["type"] not in ("SPLIT", "REDEEM") for r in rows)
                or sum(r["usdc_size"] for r in rows if r["type"] == "SPLIT") != 5
            ):
                raise RuntimeError("Wallet does not confirm canceled order") from exc
            win.sold_shares[:] = [0.0, 0.0]
            win.sold_usdc[:] = [0.0, 0.0]
            win.fill_count = 0
            self.journal.write("micro_verified_no_sale", slug=win.slug)

    async def _evaluate_window(self, ws, now):
        if ws in STARTS and ws <= now < ws + 300 and self._samples.get(ws) != int(now):
            self._samples[ws] = int(now)
            win = self.windows.get(ws)
            if win:
                snap = self.spot.compute_fair(
                    now_ts=now,
                    window_start_sec=ws,
                    interval_sec=300,
                    twap_sec=60,
                    shock_window_sec=2,
                )
                books = [self.books.get(t) for t in (win.up_token_id, win.down_token_id)]
                self.journal.write(
                    "micro_sample",
                    slug=win.slug,
                    dt=round(now - ws, 2),
                    fair=round(snap.fair_up, 6) if snap else None,
                    spot=self.spot.last_price,
                    spot_age=round(now - self.spot.last_ts, 3),
                    books=[
                        [b.best_bid, b.best_ask, round(now - b.updated_ts, 3)] if b else None
                        for b in books
                    ],
                    funded=win.split_confirmed,
                    paused=self.latency_guard.paused,
                    halted=self.halted,
                )
        await super()._evaluate_window(ws, now)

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
                if time.time() > END + 300 and self.windows:
                    self.journal.write(
                        "micro_review_required",
                        pending=[w.slug for w in self.windows.values() if w.split_confirmed],
                    )
                    self._request_stop()
                    return
                if self.finished(time.time()):
                    self.journal.write(
                        "micro_stop",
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
