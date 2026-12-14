"""One-shot IOC pilot. The submission right is consumed on disk before any network I/O."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from btc5m_buyonly.state_machine import OrderIntent, PlaceTakerBuy

NS = 10**9
BUDGET = 9.20
SHARES = 5.0


class Trial:
    def __init__(self, directory: Path, until_ns: int, now: int) -> None:
        if not now < until_ns <= now + 7200 * NS:
            raise ValueError("Entry deadline must be within two hours")
        self.root = directory
        self.root.mkdir(parents=True, exist_ok=True)
        if any((self.root / name).exists() for name in ("BUILD.json", "HARD_SL.json", "HALT")):
            raise RuntimeError("Trial consumed or halted. Refusing to rearm.")
        self.until_ns = until_ns
        self.started_ns = now
        self.halted = ""
        self.condition = ""
        self.outcome = ""
        self.build_id = ""
        self.stop_id = ""
        self.build_terminal = False
        self.actual_qty = 0.0
        self.actual_cost = 0.0
        self.build_reserve = 0.0
        self.actual_hedged = 0.0
        self.seen = set()
        self.pending: dict[str, int] = {}
        self.timed_out = set()
        self.record("armed", until_ns=until_ns, budget=BUDGET)

    def record(self, kind: str, **fields) -> None:
        with (self.root / "execution.jsonl").open("a") as f:
            f.write(json.dumps(dict(kind=kind, local_ns=time.time_ns(), **fields)) + "\n")

    def halt(self, reason: str) -> None:
        if not self.halted:
            self.halted = reason
            (self.root / "HALT").write_text(reason)
            self.record("halt", reason=reason)

    def poll(self, now: int) -> None:
        if not self.halted and (self.root / "HALT").exists():
            self.halt("operator_stop")
        if now >= self.until_ns and not self.build_id:
            self.halt("deadline")
        for cid, t in self.pending.items():
            if now - t >= 1_200_000_000 and cid not in self.timed_out:
                self.timed_out.add(cid)
                self.halt("unresolved_ioc")
                self.record("timeout", cid=cid, lag_ms=(now - t) / 1e6)

    def limit(self, action, condition: str, now: int, free: float | None) -> PlaceTakerBuy | None:
        self.poll(now)
        if not isinstance(action, PlaceTakerBuy) or self.pending:
            return None
        if free is None or not math.isfinite(free):
            self.halt("unknown_balance")
            return None
        price = action.max_price
        if not 0 < price <= 0.99 or not math.isfinite(action.shares):
            self.halt("invalid_order")
            return None
        if action.intent == OrderIntent.BUILD:
            if self.halted or self.build_id or now >= self.until_ns:
                return None
            if action.shares != SHARES or price > 0.82 or free < BUDGET:
                self.halt("entry_budget")
                return None
        elif action.intent == OrderIntent.HARD_SL:
            if (
                not self.build_terminal
                or self.stop_id
                or condition != self.condition
                or self.actual_qty < SHARES
                or action.shares < SHARES
                or action.outcome == self.outcome
            ):
                return None
            # IOC BUY price improvement can return more shares than requested.
            # Bound both tickets by cash. Reserve the worst 5% fee on notional
            # plus rounding slack, even if all matched prices improve.
            price = min(
                price,
                math.floor(
                    (BUDGET - max(self.actual_cost, self.build_reserve) - 0.002)
                    / 1.05
                    / SHARES
                    * 100
                )
                / 100,
            )
        else:
            return None
        worst = SHARES * price * 1.05 + 0.002
        if price <= 0 or self.actual_cost + worst > BUDGET or free < worst:
            self.halt("cash_limit")
            return None
        return PlaceTakerBuy(action.outcome, SHARES, price, action.intent)

    def reserve(
        self, action, cid: str, condition: str, now: int, free: float | None, snapshot: dict
    ) -> bool:
        if (
            not isinstance(action, PlaceTakerBuy)
            or self.limit(action, condition, now, free) != action
        ):
            return False
        fields = dict(
            cid=cid,
            condition=condition,
            submitted_ns=now,
            side=action.outcome,
            intent=action.intent.value,
            qty=action.shares,
            limit=action.max_price,
            **snapshot,
        )
        # Never remove these markers on reject, no fill, timeout, crash, or restart.
        try:
            with (self.root / (action.intent.value + ".json")).open("x") as f:
                json.dump(fields, f)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            self.halt("consumed")
            return False
        fd = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if action.intent == OrderIntent.BUILD:
            self.condition = condition
            self.outcome = action.outcome
            self.build_id = cid
            self.build_reserve = SHARES * action.max_price * 1.05 + 0.002
        else:
            self.stop_id = cid
        self.pending[cid] = now
        self.record("reserved", **fields)
        return True

    def fill(self, cid, trade_id, qty, price, fee, now, event_ns, **meta):
        if cid not in (self.build_id, self.stop_id) or not cid:
            self.halt("unowned_fill")
            return False
        if (cid, trade_id) in self.seen:
            self.record("duplicate", cid=cid, trade=trade_id)
            return False
        self.seen.add((cid, trade_id))
        if not (
            qty > 0 and 0 < price < 1 and fee >= 0 and all(map(math.isfinite, (qty, price, fee)))
        ):
            self.halt("invalid_fill")
            return False
        self.actual_cost += qty * price + fee
        if cid == self.build_id:
            self.actual_qty += qty
        else:
            self.actual_hedged += qty
        self.record(
            "fill",
            cid=cid,
            trade=trade_id,
            qty=qty,
            px=price,
            fee=fee,
            cost=self.actual_cost,
            callback_ns=now,
            event_ns=event_ns,
            **meta,
        )
        if self.actual_cost > BUDGET or max(self.actual_qty, self.actual_hedged) > SHARES + 1e-6:
            self.halt("fill_deviation")
        return True

    def terminal(self, cid: str, now: int, status: str):
        if cid in self.pending:
            self.poll(now)
            submitted = self.pending.pop(cid)
            if cid == self.build_id:
                self.build_terminal = True
            self.record(
                "terminal",
                cid=cid,
                status=status,
                callback_ns=now,
                lag_ms=(now - submitted) / 1e6,
                cost=self.actual_cost,
            )
