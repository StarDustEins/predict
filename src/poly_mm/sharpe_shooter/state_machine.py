"""Pure deterministic state machine for @sharpe-shooter Split + Sell-Only Maker."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from poly_mm.sharpe_shooter.config import SharpeShooterConfig
from poly_mm.sharpe_shooter.pricing import FairSnapshot

UP = 0
DOWN = 1
SIDE_NAME = {UP: "Up", DOWN: "Down"}


@dataclass(frozen=True, slots=True)
class BookTop:
    best_bid: float
    best_ask: float
    updated_ts: float


@dataclass(slots=True)
class RestingAskOrder:
    order_id: str
    side_idx: int  # 0 = Up, 1 = Down
    token_id: str
    price: float
    original_size: float
    filled_size: float = 0.0
    placed_ts: float = 0.0
    cancel_requested: bool = False
    cancel_requested_ts: float = 0.0

    @property
    def remaining_size(self) -> float:
        return max(0.0, self.original_size - self.filled_size)


@dataclass(frozen=True, slots=True)
class CancelAction:
    side_idx: int
    order_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class PlaceSellAction:
    side_idx: int
    token_id: str
    price: float
    size: float
    fair_prob: float
    edge_cents: float
    phase: str


Action = CancelAction | PlaceSellAction


def _round_up_tick(value: float, tick: float) -> float:
    return round(math.ceil((value / tick) - 1e-9) * tick, 4)


def _round_tick(value: float, tick: float) -> float:
    return round(round(value / tick) * tick, 4)


@dataclass
class SharpeShooterWindowSM:
    """Single 5m market state machine for Split inventory, Post-Only SELL quotes, and risk cap."""

    slug: str
    condition_id: str
    window_start_sec: int
    up_token_id: str
    down_token_id: str
    config: SharpeShooterConfig

    # Inventory & execution state
    split_confirmed: bool = False
    split_shares: float = 0.0
    split_tx_hash: str = ""
    sold_shares: list[float] = field(default_factory=lambda: [0.0, 0.0])
    sold_usdc: list[float] = field(default_factory=lambda: [0.0, 0.0])
    fill_count: int = 0
    active_orders: list[RestingAskOrder | None] = field(default_factory=lambda: [None, None])
    cooldown_until: list[float] = field(default_factory=lambda: [0.0, 0.0])
    last_action_ts: list[float] = field(default_factory=lambda: [0.0, 0.0])
    fair_history: deque[tuple[float, float]] = field(default_factory=deque)

    # Settlement & redeem state
    redeemed: bool = False
    redeem_tx_hash: str = ""
    winning_side: int | None = None
    realized_pnl_usdc: float | None = None

    def token_id_for(self, side_idx: int) -> str:
        return self.up_token_id if side_idx == UP else self.down_token_id

    def available_inventory(self, side_idx: int) -> float:
        if not self.split_confirmed:
            return 0.0
        return max(0.0, self.split_shares - self.sold_shares[side_idx])

    def worst_case_loss(
        self, side_idx: int, *, add_shares: float = 0.0, add_price: float = 0.0
    ) -> float:
        """Exact settlement loss if `side_idx` wins (sold winning shares minus sale proceeds)."""
        tot_sh_side = self.sold_shares[side_idx] + add_shares
        tot_proceeds = self.sold_usdc[UP] + self.sold_usdc[DOWN] + add_shares * add_price
        return max(0.0, tot_sh_side - tot_proceeds)

    def max_sellable_shares(self, side_idx: int, price: float, *, phase: str = "") -> float:
        """Largest SELL order size allowed by inventory, risk cap, and preopen imbalance cap."""
        if self.config.paired_only:
            # One lot per side. Never re-open the first side after a partial fill.
            if self.sold_shares[side_idx] > 0 or self.active_orders[1 - side_idx] is not None:
                return 0.0
            other = 1 - side_idx
            if self.sold_shares[other] > 0:
                if phase != "low_flb":
                    return 0.0
                if self.sold_shares[other] < self.config.quote_shares - 1e-8:
                    return 0.0
                if (
                    price + self.sold_usdc[other] / self.sold_shares[other]
                    < self.config.min_pair_proceeds - 1e-9
                ):
                    return 0.0
            elif phase != "high_endgame":
                return 0.0
        inv = self.available_inventory(side_idx)
        if inv < self.config.min_order_shares - 1e-9:
            return 0.0

        # Current worst-case loss if `side_idx` wins:
        cur_wc = self.sold_shares[side_idx] - (self.sold_usdc[UP] + self.sold_usdc[DOWN])
        rem_risk = self.config.effective_max_window_loss_usdc - cur_wc
        if rem_risk <= 1e-6:
            return 0.0

        risk_per_share = max(1.0 - price, 1e-4)
        max_by_risk = rem_risk / risk_per_share
        # Polymarket sizes are quantized to 2 decimals (0.01) or whole shares
        raw = min(self.config.quote_shares, inv, max_by_risk)
        if phase == "preopen" and self.config.preopen_max_imbalance_shares > 0.0:
            other = DOWN if side_idx == UP else UP
            cur_imb = self.sold_shares[side_idx] - self.sold_shares[other]
            rem_imb = self.config.preopen_max_imbalance_shares - cur_imb
            if rem_imb < self.config.min_order_shares - 1e-9:
                return 0.0
            raw = min(raw, rem_imb)
        quant = math.floor(raw * 100.0 + 1e-9) / 100.0
        if quant < self.config.min_order_shares - 1e-9:
            return 0.0
        return quant

    def on_split_confirmed(self, shares: float, tx_hash: str = "") -> None:
        self.split_confirmed = True
        self.split_shares = float(shares)
        self.split_tx_hash = tx_hash

    def on_order_placed(self, order: RestingAskOrder) -> None:
        self.active_orders[order.side_idx] = order
        self.last_action_ts[order.side_idx] = order.placed_ts

    def on_cancel_requested(self, side_idx: int, now_ts: float, cooldown: bool = False) -> None:
        order = self.active_orders[side_idx]
        if order is not None:
            order.cancel_requested = True
            order.cancel_requested_ts = now_ts
        self.last_action_ts[side_idx] = now_ts
        if cooldown:
            self.cooldown_until[side_idx] = max(
                self.cooldown_until[side_idx], now_ts + self.config.cancel_cooldown_sec
            )

    def on_order_closed(self, side_idx: int, order_id: str) -> None:
        order = self.active_orders[side_idx]
        if order is not None and order.order_id == order_id:
            self.active_orders[side_idx] = None

    def on_fill(
        self,
        *,
        side_idx: int,
        order_id: str | None,
        filled_delta: float,
        price: float,
    ) -> None:
        if filled_delta <= 1e-9:
            return
        self.sold_shares[side_idx] += filled_delta
        self.sold_usdc[side_idx] += filled_delta * price
        self.fill_count += 1
        order = self.active_orders[side_idx]
        if order is not None and (order_id is None or order.order_id == order_id):
            order.filled_size += filled_delta
            if order.remaining_size < 0.01:
                self.active_orders[side_idx] = None

    def settle(self, winning_side: int) -> float:
        self.winning_side = winning_side
        total_proceeds = self.sold_usdc[UP] + self.sold_usdc[DOWN]
        pnl = total_proceeds - self.sold_shares[winning_side]
        self.realized_pnl_usdc = pnl
        return pnl

    def _classify_target_ask(
        self,
        *,
        dt: float,
        side_idx: int,
        book: BookTop,
        fair: FairSnapshot,
    ) -> tuple[float, float, str, float] | None:
        """Return `(target_ask, edge_cents, phase, fair_floor)` if quoting is permitted."""
        cfg = self.config
        if dt < cfg.preopen_start_sec or dt >= cfg.intraday_cutoff_sec:
            return None
        if 0.0 <= dt < cfg.intraday_start_sec:
            return None

        # Validate book sanity
        if book.best_bid <= 0 or book.best_ask <= 0 or book.best_ask <= book.best_bid:
            return None
        if (book.best_ask - book.best_bid) > cfg.max_book_spread + 1e-9:
            return None

        fair_p = fair.fair_up if side_idx == UP else fair.fair_down

        # Select active phase & price band
        if dt < 0.0:
            if not cfg.preopen_enabled:
                return None
            bands = [
                (
                    cfg.preopen_min_price,
                    cfg.preopen_max_price,
                    cfg.preopen_min_edge_cents,
                    "preopen",
                )
            ]
        else:
            bands = []
            if cfg.low_wing_enabled and dt < cfg.low_wing_cutoff_sec:
                bands.append(
                    (cfg.low_min_price, cfg.low_max_price, cfg.low_min_edge_cents, "low_flb")
                )
            if cfg.high_wing_enabled:
                bands.append(
                    (
                        cfg.high_min_price,
                        cfg.high_max_price,
                        cfg.high_min_edge_cents,
                        "high_endgame",
                    )
                )
            if not bands:
                return None

        tick = cfg.tick_size
        post_only_floor = _round_tick(
            max(book.best_ask + cfg.ask_offset_ticks * tick, book.best_bid + tick), tick
        )

        for lo, hi, min_edge_c, phase in bands:
            fair_floor = _round_up_tick(fair_p + min_edge_c / 100.0, tick)
            target = _round_tick(max(post_only_floor, fair_floor), tick)
            if target < 0.01 or target > 0.99:
                continue
            if not (lo - 1e-9 <= target <= hi + 1e-9):
                continue
            # Never rest far behind the book (avoids dead orders and pure sweep traps)
            if (target - book.best_ask) > (cfg.max_behind_best_ask_cents / 100.0) + 1e-9:
                continue
            edge_c = (target - fair_p) * 100.0
            if edge_c < min_edge_c - 1e-6:
                continue
            return target, edge_c, phase, fair_floor

        return None

    def evaluate(
        self,
        *,
        now_ts: float,
        books: tuple[BookTop | None, BookTop | None],
        fair: FairSnapshot | None,
        trading_halted: bool = False,
    ) -> list[Action]:
        """Compute atomic cancel / place actions for both Up and Down sides."""
        actions: list[Action] = []
        cfg = self.config
        dt = now_ts - float(self.window_start_sec)

        # If halted or past cutoff: cancel everything immediately
        if trading_halted or dt >= cfg.intraday_cutoff_sec or not self.split_confirmed:
            reason = (
                "halted"
                if trading_halted
                else ("cutoff" if dt >= cfg.intraday_cutoff_sec else "no_split")
            )
            for side_idx in (UP, DOWN):
                order = self.active_orders[side_idx]
                if order is not None and not order.cancel_requested:
                    actions.append(
                        CancelAction(side_idx=side_idx, order_id=order.order_id, reason=reason)
                    )
            return actions

        # Check spot freshness
        if fair is None:
            for side_idx in (UP, DOWN):
                order = self.active_orders[side_idx]
                if order is not None and not order.cancel_requested:
                    actions.append(
                        CancelAction(side_idx=side_idx, order_id=order.order_id, reason="no_fair")
                    )
            return actions

        # Update rolling fair_up history for Gamma-aware fair-jump shock detection
        self.fair_history.append((now_ts, fair.fair_up))
        cutoff_fair_ts = now_ts - max(cfg.fair_jump_window_sec, 0.5)
        while len(self.fair_history) > 1 and self.fair_history[0][0] < cutoff_fair_ts:
            self.fair_history.popleft()
        min_fair_up = min(v for _, v in self.fair_history)
        max_fair_up = max(v for _, v in self.fair_history)

        for side_idx in (UP, DOWN):
            order = self.active_orders[side_idx]
            book = books[side_idx]
            fair_p = fair.fair_up if side_idx == UP else fair.fair_down
            # Adverse spot move for a SELLER of `side_idx`:
            # - Selling Up: BTC rising (+bps) hurts us!
            # - Selling Down: BTC falling (-bps) hurts us!
            adverse_spot_bps = fair.adverse_up_bps if side_idx == UP else fair.adverse_down_bps
            # Gamma-aware adverse fair-probability jump over fair_jump_window_sec (in cents):
            adverse_fair_jump_c = (
                (fair.fair_up - min_fair_up) * 100.0
                if side_idx == UP
                else (max_fair_up - fair.fair_up) * 100.0
            )

            # 1. EMERGENCY TOXIC-FLOW CANCEL CHECKS (always bypass requote throttle!)
            if order is not None and not order.cancel_requested:
                # 1a. Spot shock cancel
                if cfg.spot_shock_cancel_bps > 0 and adverse_spot_bps >= cfg.spot_shock_cancel_bps:
                    actions.append(
                        CancelAction(
                            side_idx=side_idx,
                            order_id=order.order_id,
                            reason=f"spot_shock_{adverse_spot_bps:+.1f}bp",
                        )
                    )
                    continue
                # 1a-bis. Gamma-aware fair-prob jump cancel (catches tiny-bps endgame spikes)
                if (
                    cfg.fair_jump_cancel_cents > 0
                    and adverse_fair_jump_c >= cfg.fair_jump_cancel_cents
                ):
                    actions.append(
                        CancelAction(
                            side_idx=side_idx,
                            order_id=order.order_id,
                            reason=f"fair_jump_+{adverse_fair_jump_c:.1f}c",
                        )
                    )
                    continue
                # 1b. Fair value breach cancel (quote became stale/underpriced!)
                if fair_p > order.price - (cfg.fair_breach_cancel_cents / 100.0) + 1e-9:
                    actions.append(
                        CancelAction(
                            side_idx=side_idx,
                            order_id=order.order_id,
                            reason=f"fair_breach_{fair_p:.3f}_vs_{order.price:.2f}",
                        )
                    )
                    continue
                # 1c. Book stale or crossed into our resting ask
                if book is None or (now_ts - book.updated_ts) > cfg.stale_book_sec:
                    actions.append(
                        CancelAction(
                            side_idx=side_idx, order_id=order.order_id, reason="stale_book"
                        )
                    )
                    continue

            # If cancel is already in-flight, wait for confirmation before re-quoting
            if order is not None and order.cancel_requested:
                continue

            # Skip new quotes during post-shock cooldown or stale book
            if now_ts < self.cooldown_until[side_idx]:
                continue
            if book is None or (now_ts - book.updated_ts) > cfg.stale_book_sec:
                continue
            if cfg.spot_shock_cancel_bps > 0 and adverse_spot_bps >= cfg.spot_shock_cancel_bps:
                continue
            if cfg.fair_jump_cancel_cents > 0 and adverse_fair_jump_c >= cfg.fair_jump_cancel_cents:
                continue

            target_info = self._classify_target_ask(dt=dt, side_idx=side_idx, book=book, fair=fair)
            if target_info is None:
                if order is not None:
                    actions.append(
                        CancelAction(
                            side_idx=side_idx, order_id=order.order_id, reason="out_of_band"
                        )
                    )
                continue

            target_px, edge_c, phase, fair_floor = target_info
            desired_sz = self.max_sellable_shares(side_idx, target_px, phase=phase)
            if desired_sz < cfg.min_order_shares - 1e-9:
                if order is not None:
                    actions.append(
                        CancelAction(
                            side_idx=side_idx, order_id=order.order_id, reason="risk_or_inv_cap"
                        )
                    )
                continue

            # Throttle non-emergency reprices to eliminate 1-tick ping-pong & preserve FIFO priority
            elapsed_ms = (now_ts - self.last_action_ts[side_idx]) * 1000.0
            if order is not None:
                tick_diff = round(abs(target_px - order.price) / cfg.tick_size)
                order_age = now_ts - order.placed_ts
                if target_px > order.price + 1e-9:
                    # Cancel immediately ONLY if fair floor pushed above our resting price;
                    # voluntary book-follow upward repricing respects hysteresis + min age!
                    if fair_floor > order.price + 1e-9 or (
                        tick_diff >= cfg.reprice_hysteresis_ticks
                        and order_age >= cfg.reprice_min_age_sec
                        and elapsed_ms >= cfg.min_requote_interval_ms
                    ):
                        actions.append(
                            CancelAction(
                                side_idx=side_idx,
                                order_id=order.order_id,
                                reason=f"reprice_up_{order.price:.2f}_to_{target_px:.2f}",
                            )
                        )
                elif (
                    tick_diff >= cfg.reprice_hysteresis_ticks
                    and order_age >= cfg.reprice_min_age_sec
                    and elapsed_ms >= cfg.min_requote_interval_ms
                ):
                    actions.append(
                        CancelAction(
                            side_idx=side_idx,
                            order_id=order.order_id,
                            reason=f"reprice_dn_{order.price:.2f}_to_{target_px:.2f}",
                        )
                    )
                continue

            # No active order on this side -> place fresh Post-Only SELL!
            if elapsed_ms < cfg.min_requote_interval_ms:
                continue
            actions.append(
                PlaceSellAction(
                    side_idx=side_idx,
                    token_id=self.token_id_for(side_idx),
                    price=target_px,
                    size=desired_sz,
                    fair_prob=fair_p,
                    edge_cents=edge_c,
                    phase=phase,
                )
            )

        if cfg.paired_only and len(actions) > 1:
            cancels = [a for a in actions if isinstance(a, CancelAction)]
            return cancels or [max(actions, key=lambda a: a.edge_cents)]
        return actions
