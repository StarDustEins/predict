"""Tests for Layer-1 Strategy Immutability Guardrail & BaseBuyOnlyStateMachine."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from poly_mm.config import StrategyParams
from poly_mm.promotion import (
    ImmutabilityViolation,
    canonical_trading_params,
    is_versioned_candidate_id,
    verify_existing_strategies_immutable,
)
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
)
from poly_mm.strategies.state_machine_base import BaseBuyOnlyStateMachine

_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000


@dataclass(frozen=True)
class _DummySizingDecision:
    clip_shares: float
    max_net_shares: float
    reason: str = "kelly_scaled"


# ---------------------------------------------------------------------------
# 1. Existing Strategy Immutability Guardrail
# ---------------------------------------------------------------------------


def test_is_versioned_candidate_id_patterns() -> None:
    assert is_versioned_candidate_id("POLY-PAPER-RGMM5M-V2") is True
    assert is_versioned_candidate_id("POLY-PAPER-RGMM5M-V3") is True
    assert is_versioned_candidate_id("POLY-RGMM-BTC5M_V2") is True
    assert is_versioned_candidate_id("rgmm_btc5m_v2") is True
    assert is_versioned_candidate_id("POLY-ALMACH-V10-PAPER") is True

    assert is_versioned_candidate_id("POLY-RGMM-BTC5M") is False
    assert is_versioned_candidate_id("POLY-PAPER-RGMM5M") is False
    assert is_versioned_candidate_id("POLY-RGMM-BTC5M-V1") is False
    assert is_versioned_candidate_id("") is False


def test_immutability_blocks_inplace_alpha_mutation_in_both_live_and_paper() -> None:
    base_live = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="almach_btc5m",
        clip_shares=10.0,
        max_net_shares=20.0,
        almach_btc5m={"regime_mode": "mode_a", "mode_b_enabled": False},
    )
    base_paper = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="regime_mm",
        clip_shares=8.0,
        max_net_shares=16.0,
        entry_min_price=0.60,
    )
    baseline = {
        "POLY-ALMACH-BTC5M": canonical_trading_params(base_live),
        "POLY-PAPER-RGMM5M": canonical_trading_params(base_paper),
    }

    mutated_live = base_live.model_copy(
        update={
            "almach_btc5m": {"regime_mode": "dual_band", "mode_b_enabled": True},
        }
    )
    mutated_paper = base_paper.model_copy(update={"entry_min_price": 0.45})

    violations = verify_existing_strategies_immutable(
        baseline,
        [
            ("POLY-ALMACH-BTC5M", "live", mutated_live),
            ("POLY-PAPER-RGMM5M", "paper", mutated_paper),
        ],
    )
    assert len(violations) == 2
    assert all(isinstance(v, ImmutabilityViolation) for v in violations)
    assert {v.strategy_id for v in violations} == {
        "POLY-ALMACH-BTC5M",
        "POLY-PAPER-RGMM5M",
    }
    for v in violations:
        assert v.change_kind == "structural"
        assert "禁止原地修改现有策略" in v.message
        assert "-V2" in v.message and "-V3" in v.message


def test_immutability_allows_risk_tightening_and_non_behavioral_edits() -> None:
    base = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="almach_btc5m",
        clip_shares=12.0,
        max_net_shares=30.0,
        almach_btc5m={"regime_mode": "dual_band", "mode_b_enabled": True},
    )
    baseline = {"POLY-ALMACH-BTC5M": canonical_trading_params(base)}

    # Pure risk tightening: disable mode_b, move dual_band -> mode_a, lower max_net_shares
    tightened = base.model_copy(
        update={
            "max_net_shares": 20.0,
            "almach_btc5m": {"regime_mode": "mode_a", "mode_b_enabled": False},
        }
    )
    # Non-behavioral metadata edit
    relabeled = base.model_copy(update={"strategy_label": "Almach-Relabeled"})

    assert (
        verify_existing_strategies_immutable(
            baseline,
            [
                ("POLY-ALMACH-BTC5M", "live", tightened),
                ("POLY-ALMACH-BTC5M", "live", relabeled),
            ],
            allow_risk_tightening=True,
        )
        == []
    )

    # Disallowing risk tightening rejects the tightened config as well
    strict_violations = verify_existing_strategies_immutable(
        baseline,
        [("POLY-ALMACH-BTC5M", "live", tightened)],
        allow_risk_tightening=False,
    )
    assert len(strict_violations) == 1
    assert strict_violations[0].change_kind == "risk_tightening"


def test_immutability_allows_new_v2_paper_slot_but_blocks_direct_v2_live_slot() -> None:
    base = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="regime_mm",
        entry_min_price=0.60,
    )
    baseline = {"POLY-RGMM-BTC5M": canonical_trading_params(base)}

    v2_params = base.model_copy(update={"entry_min_price": 0.48, "clip_shares": 15.0})

    # Cloning into a brand-new -V2 paper slot -> 0 violations
    ok_violations = verify_existing_strategies_immutable(
        baseline,
        [
            ("POLY-RGMM-BTC5M", "live", base),
            ("POLY-PAPER-RGMM5M-V2", "paper", v2_params),
        ],
    )
    assert ok_violations == []

    # Skipping paper and launching brand-new -V2 directly into live -> violation
    bad_violations = verify_existing_strategies_immutable(
        baseline,
        [("POLY-RGMM-BTC5M-V2", "live", v2_params)],
    )
    assert len(bad_violations) == 1
    assert bad_violations[0].strategy_id == "POLY-RGMM-BTC5M-V2"
    assert bad_violations[0].changed_keys == ["<new_live_strategy>"]


# ---------------------------------------------------------------------------
# 2. BaseBuyOnlyStateMachine Unit Tests
# ---------------------------------------------------------------------------


def _make_sm(
    *,
    order_size: float = 10.0,
    max_net_shares: float = 30.0,
    min_merge_shares: float = 2.0,
    max_entries_per_window: int | None = None,
) -> tuple[BaseBuyOnlyStateMachine, int, int]:
    t0 = 1_765_152_000 * _NS_PER_SEC
    t1 = t0 + 300 * _NS_PER_SEC
    sm = BaseBuyOnlyStateMachine(
        condition_id="0xcond_base_test",
        window_start_ns=t0,
        window_end_ns=t1,
        order_size=order_size,
        max_net_shares=max_net_shares,
        min_merge_shares=min_merge_shares,
        max_entries_per_window=max_entries_per_window,
    )
    return sm, t0, t1


def test_base_sm_inventory_ledger_and_merge_accounting() -> None:
    sm, t0, _ = _make_sm(order_size=10.0, max_net_shares=30.0, min_merge_shares=2.0)
    assert sm.duration_sec == pytest.approx(300.0)
    assert sm.effective_clip_shares == pytest.approx(10.0)
    assert sm.net_shares == 0.0
    assert sm.abs_net == 0.0
    assert sm.matched_shares == 0.0
    assert sm.dominant_side is None
    assert sm.opposite_side is None
    assert sm.dominant_vwap == 0.0
    assert sm.open_inventory_value_usdc() == 0.0

    # Fill 10 Up @ 0.60, then 10 Up @ 0.70 -> VWAP = 0.65
    sm.on_fill("Up", 10.0, 0.60, is_taker=False, ts_ns=t0 + 10 * _NS_PER_SEC, client_order_id="M1")
    sm.on_fill("Up", 10.0, 0.70, is_taker=True, ts_ns=t0 + 20 * _NS_PER_SEC, client_order_id="T1")
    assert sm.net_shares == pytest.approx(20.0)
    assert sm.abs_net == pytest.approx(20.0)
    assert sm.dominant_side == "Up"
    assert sm.opposite_side == "Down"
    assert sm.dominant_vwap == pytest.approx(0.65)
    assert sm.open_inventory_value_usdc() == pytest.approx(13.0)
    assert sm.entries_count == 2

    # Hedge 6 Down @ 0.25 -> matched = 6, open value = 6 * 1.0 + 14 * 0.65 = 15.10
    sm.on_fill(
        "Down",
        6.0,
        0.25,
        is_taker=False,
        ts_ns=t0 + 30 * _NS_PER_SEC,
        client_order_id="M2",
        intent=OrderIntent.TP_LOCK,
    )
    assert sm.matched_shares == pytest.approx(6.0)
    assert sm.net_shares == pytest.approx(14.0)
    assert sm.open_inventory_value_usdc() == pytest.approx(15.10)

    # Check merge emits RequestMerge once and skips immediate duplicate polls
    req1 = sm.check_merge(t0 + 31 * _NS_PER_SEC)
    assert req1 == RequestMerge(condition_id="0xcond_base_test", matched_shares=6.0)
    assert sm.check_merge(t0 + 35 * _NS_PER_SEC) is None
    # Re-polls after 15s if still pending
    req_repoll = sm.check_merge(t0 + 47 * _NS_PER_SEC)
    assert req_repoll == RequestMerge(condition_id="0xcond_base_test", matched_shares=6.0)

    # Confirm merge via alias on_merge_confirmed -> reduces both sides & preserves Up VWAP
    sm.on_merge_confirmed(6.0)
    assert sm.merged_shares == pytest.approx(6.0)
    assert sm.pending_merge_shares == pytest.approx(0.0)
    assert sm.up_shares == pytest.approx(14.0)
    assert sm.dn_shares == pytest.approx(0.0)
    assert sm.dominant_vwap == pytest.approx(0.65)
    assert sm.open_inventory_value_usdc() == pytest.approx(9.10)


def test_base_sm_dynamic_sizing_and_order_lifecycle() -> None:
    sm, t0, _ = _make_sm(order_size=10.0, max_net_shares=20.0)

    assert sm.set_dynamic_order_size(12.0, 24.0) is True
    assert sm.effective_clip_shares == pytest.approx(12.0)
    assert sm.effective_max_net_shares == pytest.approx(24.0)

    dec = _DummySizingDecision(clip_shares=8.0, max_net_shares=16.0)
    assert sm.set_unfrozen_sizing(dec) is True
    assert sm.effective_clip_shares == pytest.approx(8.0)
    assert sm.effective_max_net_shares == pytest.approx(16.0)
    assert sm.sizing_decision is dec

    # Active order locks dynamic sizing
    sm.on_order_acked("MK-1", "Up", 0.62, 8.0, OrderIntent.BUILD, t0 + 5 * _NS_PER_SEC)
    sm.on_order_venue_accepted("MK-1", t0 + 5 * _NS_PER_SEC + 50 * _NS_PER_MS)
    assert sm.active_order is not None
    assert sm.active_order.accepted_ns == t0 + 5 * _NS_PER_SEC + 50 * _NS_PER_MS
    assert sm.set_dynamic_order_size(5.0, 10.0) is False

    # Cancel clears active order & pending cancel; manual freeze still locks
    cancels = sm._cancel("requote")
    assert cancels == [CancelOrder(client_order_id="MK-1", reason="requote")]
    sm.clear_pending_cancel("MK-1")
    assert sm._pending_cancel_id is None
    sm.on_order_canceled("MK-1")
    assert sm.active_order is None

    sm.freeze_sizing()
    assert sm.sizing_frozen is True
    assert (
        sm.set_unfrozen_sizing(_DummySizingDecision(clip_shares=6.0, max_net_shares=12.0))
        is False
    )


def test_base_sm_exponential_fak_backoff_and_fill_reset() -> None:
    sm, t0, _ = _make_sm()
    expected_ms = (500, 1000, 2000, 4000, 8000, 8000)

    now = t0 + 10 * _NS_PER_SEC
    for idx, ms in enumerate(expected_ms):
        cid = f"TK-{idx}"
        sm.on_taker_submitted(cid, now, shares=10.0, intent=OrderIntent.BUILD)
        sm.on_order_rejected(
            cid,
            reason="no orders found to match",
            ts_ns=now + 10 * _NS_PER_MS,
            intent=OrderIntent.BUILD,
        )
        assert sm._fak_rej_count == idx + 1
        assert sm._fak_backoff_until_ns == now + 10 * _NS_PER_MS + ms * _NS_PER_MS
        now = sm._fak_backoff_until_ns

    # Any successful fill resets FAK backoff counter & deadline
    sm.on_taker_submitted("TK-OK", now, shares=10.0, intent=OrderIntent.BUILD)
    sm.on_fill("Up", 10.0, 0.72, is_taker=True, ts_ns=now + 5 * _NS_PER_MS, client_order_id="TK-OK")
    assert sm._fak_rej_count == 0
    assert sm._fak_backoff_until_ns == 0

    # PostOnly maker reject must NOT trigger FAK backoff
    sm.on_order_acked("MK-PO", "Down", 0.30, 5.0, OrderIntent.BUILD, now + 1_000_000)
    sm.on_order_rejected("MK-PO", reason="post_only_would_cross", ts_ns=now + 2_000_000)
    assert sm._fak_rej_count == 0
    assert sm._fak_backoff_until_ns == 0


def test_base_sm_split_blocked_reasons_and_entry_gates() -> None:
    class _AlphaOnlySM(BaseBuyOnlyStateMachine):
        def on_book_update(
            self,
            ts_ns: int,
            book_up: BookTop,
            book_dn: BookTop,
        ) -> list[CancelOrder | PlaceMakerBid | PlaceTakerBuy | RequestMerge]:
            allowed, acts = self._common_entry_gates(ts_ns, book_up, book_dn)
            if not allowed:
                return acts
            if book_up.ask > 0.80:
                self.record_blocked("price_out_of_band")
                return acts
            return acts + [
                PlaceTakerBuy(
                    outcome="Up",
                    shares=self.effective_clip_shares,
                    max_price=book_up.ask,
                    intent=OrderIntent.BUILD,
                )
            ]

    t0 = 1_765_152_000 * _NS_PER_SEC
    t1 = t0 + 300 * _NS_PER_SEC
    sm = _AlphaOnlySM(
        condition_id="0xalpha",
        window_start_ns=t0,
        window_end_ns=t1,
        order_size=10.0,
        max_net_shares=10.0,
        max_entries_per_window=1,
    )

    good_dn = BookTop(bid=0.29, ask=0.31, bid_size=20.0, ask_size=20.0)
    # 1. Invalid book -> mechanism block
    assert sm.on_book_update(t0 + 5 * _NS_PER_SEC, BookTop(0.0, 0.0), good_dn) == []
    # 2. Valid book, Alpha rejects price > 0.80 -> strategy block
    assert sm.on_book_update(t0 + 6 * _NS_PER_SEC, BookTop(0.84, 0.85, 20.0, 20.0), good_dn) == []

    # 3. Taker in-flight -> mechanism block
    sm.on_taker_submitted("T-INFLIGHT", t0 + 7 * _NS_PER_SEC, shares=10.0, intent=OrderIntent.BUILD)
    assert sm.on_book_update(t0 + 8 * _NS_PER_SEC, BookTop(0.68, 0.70, 20.0, 20.0), good_dn) == []

    # 4. FAK reject -> mechanism fak_backoff block
    sm.on_order_rejected("T-INFLIGHT", reason="FAK", ts_ns=t0 + 8 * _NS_PER_SEC)
    assert (
        sm.on_book_update(t0 + 8 * _NS_PER_SEC + 100 * _NS_PER_MS, BookTop(0.68, 0.70), good_dn)
        == []
    )

    # 5. After backoff expires -> Alpha fires PlaceTakerBuy
    acts = sm.on_book_update(t0 + 10 * _NS_PER_SEC, BookTop(0.68, 0.70, 20.0, 20.0), good_dn)
    assert acts == [
        PlaceTakerBuy(outcome="Up", shares=10.0, max_price=0.70, intent=OrderIntent.BUILD)
    ]

    # 6. Fill triggers max_entries (and max_inventory) mechanism block
    sm.on_fill("Up", 10.0, 0.70, is_taker=True, ts_ns=t0 + 11 * _NS_PER_SEC, client_order_id="T-2")
    assert sm.on_book_update(t0 + 12 * _NS_PER_SEC, BookTop(0.68, 0.70, 20.0, 20.0), good_dn) == []

    # 7. _record_blocked alias + split_blocked_reasons check
    sm._record_blocked("insufficient_ev")
    split = sm.split_blocked_reasons()
    assert split["mechanism"] == {
        "invalid_book": 1,
        "taker_inflight": 1,
        "fak_backoff": 1,
        "max_entries": 1,
    }
    assert split["strategy"] == {
        "price_out_of_band": 1,
        "insufficient_ev": 1,
    }

    # 8. on_timer at expiry cancels active order & sets EXPIRED phase
    sm.on_order_acked("MK-END", "Down", 0.28, 5.0, OrderIntent.TP_LOCK, t0 + 20 * _NS_PER_SEC)
    timer_acts = sm.on_timer(t1)
    assert sm.phase == WindowPhase.EXPIRED
    assert timer_acts == [CancelOrder(client_order_id="MK-END", reason="window_expired")]
