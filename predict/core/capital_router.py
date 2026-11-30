"""Strictly causal asymmetric Page-CUSUM capital router for portfolio strategies.

Fed exclusively by settled paper windows (``PaperExecutionRuntime.on_window_settled``) so
strategies in ``PAPER_ONLY`` keep generating counterfactual outcomes to detect recovery.
Hard-capped at ``<= 1.0x`` (never procyclically levers up small wallets).
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass

LOG = logging.getLogger("capital_router")


@dataclass
class StrategyCusumState:
    cusum: float = 0.0
    tier: str = "FULL"  # "FULL" (1.0x) | "HALF" (0.5x) | "PAPER_ONLY" (0.0x)
    settled_count: int = 0
    last_settled_ts: float = 0.0


def _slug_utc_hour(slug: str) -> int | None:
    if not slug or "-" not in slug:
        return None
    try:
        epoch = int(slug.rsplit("-", 1)[-1])
    except ValueError:
        return None
    return (epoch // 3600) % 24


class StrategyCapitalRouter:
    """Asymmetric non-leveraging Page-CUSUM guard with hysteresis tiers."""

    def __init__(
        self,
        *,
        h_cut: float = 3.0,
        drift: float = 0.03,
        enabled: bool = False,
        skip_utc_hours: dict[str, set[int]] | None = None,
    ) -> None:
        self.h_cut = max(0.5, float(h_cut))
        self.drift = max(0.0, float(drift))
        self.enabled = bool(enabled)
        self.skip_utc_hours: dict[str, set[int]] = {
            str(k): {int(h) for h in v} for k, v in (skip_utc_hours or {}).items()
        }
        self.states: dict[str, StrategyCusumState] = {}

    def get_state(self, strategy_name: str) -> StrategyCusumState:
        return self.states.setdefault(strategy_name, StrategyCusumState())

    def on_paper_settled(
        self,
        *,
        strategy_name: str,
        entry_px: float,
        fee_per_share: float,
        won: bool,
        settled_ts: float,
        slug: str = "",
    ) -> tuple[str, str, float]:
        """Update CUSUM after window settlement; returns ``(prev_tier, new_tier, cusum)``."""
        st = self.get_state(strategy_name)
        if settled_ts <= st.last_settled_ts:
            return st.tier, st.tier, st.cusum
        skip_hrs = self.skip_utc_hours.get(strategy_name)
        if skip_hrs:
            utc_h = _slug_utc_hour(slug)
            if utc_h is not None and utc_h in skip_hrs:
                return st.tier, st.tier, st.cusum

        p_be = min(0.98, max(0.50, float(entry_px) + max(0.0, float(fee_per_share))))
        y = 1.0 if won else 0.0
        st.cusum = max(0.0, min(self.h_cut + 1.2, st.cusum + (p_be - y) - self.drift))
        st.settled_count += 1
        st.last_settled_ts = float(settled_ts)

        prev = st.tier
        if prev == "FULL":
            if st.cusum >= self.h_cut:
                st.tier = "PAPER_ONLY"
            elif st.cusum >= 0.68 * self.h_cut:
                st.tier = "HALF"
        elif prev == "HALF":
            if st.cusum >= self.h_cut:
                st.tier = "PAPER_ONLY"
            elif st.cusum <= 0.30 * self.h_cut:
                st.tier = "FULL"
        else:
            if st.cusum <= 0.50 * self.h_cut:
                st.tier = "HALF"
        return prev, st.tier, st.cusum

    def hydrate_from_db(
        self,
        con: sqlite3.Connection,
        *,
        lookback_hours: float = 48.0,
        now_ts: float | None = None,
    ) -> int:
        """Replay recent paper settlements in strict chronological order to survive restarts."""
        cutoff = (time.time() if now_ts is None else float(now_ts)) - float(lookback_hours) * 3600.0
        try:
            rows = con.execute(
                """
                SELECT
                    s.strategy_name,
                    s.slug,
                    s.settled_ts,
                    s.net_pnl_usdc,
                    COALESCE(f.sum_cost, 0.0),
                    COALESCE(f.sum_fee, 0.0),
                    COALESCE(f.sum_shares, 0.0)
                FROM strategy_settlements s
                LEFT JOIN (
                    SELECT
                        strategy_name,
                        slug,
                        SUM(usdc_cost) AS sum_cost,
                        SUM(fee_usdc) AS sum_fee,
                        SUM(shares) AS sum_shares
                    FROM strategy_fills
                    GROUP BY strategy_name, slug
                ) f
                  ON f.strategy_name = s.strategy_name AND f.slug = s.slug
                WHERE s.settled_ts >= ?
                ORDER BY s.settled_ts ASC, s.slug ASC
                """,
                (cutoff,),
            ).fetchall()
        except sqlite3.Error as exc:
            LOG.debug("StrategyCapitalRouter hydrate skipped: %s", exc)
            return 0

        replayed = 0
        for sname, slug, settled_ts, net_pnl, sum_cost, sum_fee, sum_sh in rows:
            sh = float(sum_sh or 0.0)
            if sh <= 1e-6:
                continue
            entry_px = float(sum_cost or 0.0) / sh
            fee_ps = float(sum_fee or 0.0) / sh
            prev_n = self.get_state(str(sname)).settled_count
            self.on_paper_settled(
                strategy_name=str(sname),
                entry_px=entry_px,
                fee_per_share=fee_ps,
                won=float(net_pnl or 0.0) > 0.0,
                settled_ts=float(settled_ts),
                slug=str(slug or ""),
            )
            if self.get_state(str(sname)).settled_count > prev_n:
                replayed += 1
        return replayed

    def shadow_multiplier(self, strategy_name: str) -> float:
        """Recommended asymmetric multiplier in ``{0.0, 0.5, 1.0}`` (always ``<= 1.0``)."""
        tier = self.states.get(strategy_name, StrategyCusumState()).tier
        if tier == "FULL":
            return 1.0
        if tier == "HALF":
            return 0.5
        return 0.0

    def live_multiplier(self, strategy_name: str) -> float:
        """Active live multiplier; returns ``1.0`` while ``enabled=False`` (shadow mode)."""
        if not self.enabled:
            return 1.0
        return self.shadow_multiplier(strategy_name)

    def summary_line(self) -> str:
        if not self.states:
            return "empty"
        parts = [
            f"{name}:{st.tier}(S={st.cusum:.2f},n={st.settled_count})"
            for name, st in sorted(self.states.items())
        ]
        return " ".join(parts)
