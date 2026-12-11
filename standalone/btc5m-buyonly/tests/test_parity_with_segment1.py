"""Tick-by-tick parity tests between btc5m_buyonly and archive/segment1 WindowStateMachine."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest

import btc5m_buyonly.ma_regime as standalone_ma_regime
import btc5m_buyonly.state_machine as standalone_sm
from btc5m_buyonly.config import StrategyParams, load_params

REPO_ROOT = Path(__file__).resolve().parents[3]
SEGMENT1_SRC = (
    REPO_ROOT
    / "archive"
    / "20261206-07-profit-period"
    / "segment1_20261206-btc5m-buyonly"
    / "src"
)
PKG_ROOT = Path(__file__).resolve().parents[1]


def _import_segment1() -> dict[str, Any]:
    """Import original archive/segment1 poly_mm modules cleanly."""
    # Ensure we don't accidentally pick up main repo src/poly_mm if already cached
    for mod_name in list(sys.modules):
        if mod_name == "poly_mm" or mod_name.startswith("poly_mm."):
            sys.modules.pop(mod_name, None)

    src_str = str(SEGMENT1_SRC)
    sys.path.insert(0, src_str)
    try:
        import poly_mm.config as seg1_cfg
        import poly_mm.ma_regime as seg1_ma
        import poly_mm.state_machine as seg1_sm

        return {
            "StrategyParams": seg1_cfg.StrategyParams,
            "MAEngine": seg1_ma.MultiTimeframeMAEngine,
            "OHLCBar": seg1_ma.OHLCBar,
            "BookTop": seg1_sm.BookTop,
            "CancelOrder": seg1_sm.CancelOrder,
            "OrderIntent": seg1_sm.OrderIntent,
            "PlaceMakerBid": seg1_sm.PlaceMakerBid,
            "PlaceTakerBuy": seg1_sm.PlaceTakerBuy,
            "RequestMerge": seg1_sm.RequestMerge,
            "WindowStateMachine": seg1_sm.WindowStateMachine,
        }
    finally:
        if src_str in sys.path:
            sys.path.remove(src_str)
        for mod_name in list(sys.modules):
            if mod_name == "poly_mm" or mod_name.startswith("poly_mm."):
                sys.modules.pop(mod_name, None)


def _normalize_actions(actions: list[Any], kinds: dict[str, Any]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = []
    for a in actions:
        if isinstance(a, kinds["CancelOrder"]):
            out.append(("CancelOrder", a.client_order_id, a.reason))
        elif isinstance(a, kinds["PlaceMakerBid"]):
            out.append(
                (
                    "PlaceMakerBid",
                    a.outcome,
                    round(a.price, 6),
                    round(a.size, 6),
                    a.intent.value,
                )
            )
        elif isinstance(a, kinds["PlaceTakerBuy"]):
            out.append(
                (
                    "PlaceTakerBuy",
                    a.outcome,
                    round(a.shares, 6),
                    round(a.max_price, 6),
                    a.intent.value,
                )
            )
        elif isinstance(a, kinds["RequestMerge"]):
            out.append(("RequestMerge", a.condition_id, round(a.matched_shares, 6)))
        else:
            raise AssertionError(f"Unexpected action type: {type(a)}")
    return out


def _seed_ma_bars(engine: Any, bar_cls: Any, base_ns: int, base_spot: float) -> None:
    ns_1m = 60_000_000_000
    bars_1m = []
    for i in range(60, 0, -1):
        o_ns = base_ns - i * ns_1m
        px = base_spot + math.sin(i * 0.25) * 18.0
        bars_1m.append(
            bar_cls(
                open_ns=o_ns,
                close_ns=o_ns + ns_1m,
                open=px - 4.0,
                high=px + 12.0,
                low=px - 12.0,
                close=px,
            )
        )
    engine.seed_klines("1m", bars_1m, now_ns=base_ns)
    engine.seed_partial_htf_from_1m(base_ns)


def _drive_pair(
    params_standalone: StrategyParams,
    seg1: dict[str, Any],
    *,
    with_ma: bool,
    scenario: str,
) -> tuple[standalone_sm.WindowStateMachine, Any]:
    ns_sec = 1_000_000_000
    win_start = 1_765_000_200 * ns_sec  # aligned to 300s
    win_end = win_start + 300 * ns_sec
    cid = f"0xparity_{scenario}"

    # Standalone may add newer params fields seg1 does not know; drop them
    # so the seg1 model (extra="forbid") validates on the shared subset.
    dump = params_standalone.model_dump()
    seg_fields = set(seg1["StrategyParams"].model_fields)
    params_seg1 = seg1["StrategyParams"].model_validate(
        {k: v for k, v in dump.items() if k in seg_fields}
    )

    ma_sa = (
        standalone_ma_regime.MultiTimeframeMAEngine.from_params(params_standalone)
        if with_ma
        else None
    )
    ma_s1 = seg1["MAEngine"].from_params(params_seg1) if with_ma else None
    if ma_sa is not None and ma_s1 is not None:
        _seed_ma_bars(ma_sa, standalone_ma_regime.OHLCBar, win_start, 98_000.0)
        _seed_ma_bars(ma_s1, seg1["OHLCBar"], win_start, 98_000.0)

    sm_sa = standalone_sm.WindowStateMachine(
        cid, win_start, win_end, params_standalone, ma_engine=ma_sa
    )
    sm_s1 = seg1["WindowStateMachine"](cid, win_start, win_end, params_seg1, ma_engine=ma_s1)

    sa_kinds = {
        "CancelOrder": standalone_sm.CancelOrder,
        "PlaceMakerBid": standalone_sm.PlaceMakerBid,
        "PlaceTakerBuy": standalone_sm.PlaceTakerBuy,
        "RequestMerge": standalone_sm.RequestMerge,
    }
    s1_kinds = {
        "CancelOrder": seg1["CancelOrder"],
        "PlaceMakerBid": seg1["PlaceMakerBid"],
        "PlaceTakerBuy": seg1["PlaceTakerBuy"],
        "RequestMerge": seg1["RequestMerge"],
    }

    order_seq = 0
    spot_open = 98_000.0

    # Pre-open TWAP warmup (-60s..0s)
    for sec in range(-60, 0, 5):
        ts = win_start + sec * ns_sec
        spot = spot_open + math.sin(sec * 0.1) * 3.0
        act_sa = sm_sa.on_spot_tick(spot, ts)
        act_s1 = sm_s1.on_spot_tick(spot, ts)
        assert _normalize_actions(act_sa, sa_kinds) == _normalize_actions(act_s1, s1_kinds)

    def step(
        t_rel_sec: float,
        spot: float,
        up_bid: float,
        up_ask: float,
        dn_bid: float,
        dn_ask: float,
    ) -> None:
        nonlocal order_seq
        ts = win_start + int(round(t_rel_sec * ns_sec))
        b_up_sa = standalone_sm.BookTop(bid=up_bid, ask=up_ask, bid_size=100.0, ask_size=100.0)
        b_dn_sa = standalone_sm.BookTop(bid=dn_bid, ask=dn_ask, bid_size=100.0, ask_size=100.0)
        b_up_s1 = seg1["BookTop"](bid=up_bid, ask=up_ask, bid_size=100.0, ask_size=100.0)
        b_dn_s1 = seg1["BookTop"](bid=dn_bid, ask=dn_ask, bid_size=100.0, ask_size=100.0)

        act_sa = sm_sa.on_spot_tick(spot, ts, b_up_sa, b_dn_sa)
        act_s1 = sm_s1.on_spot_tick(spot, ts, b_up_s1, b_dn_s1)
        norm_sa = _normalize_actions(act_sa, sa_kinds)
        norm_s1 = _normalize_actions(act_s1, s1_kinds)
        assert norm_sa == norm_s1, f"Spot tick mismatch at t={t_rel_sec}s: {norm_sa} != {norm_s1}"

        # Mirror execution feedback on both machines
        for a in act_sa:
            if isinstance(a, standalone_sm.PlaceMakerBid):
                order_seq += 1
                oid = f"O-{order_seq:04d}"
                sm_sa.on_order_acked(
                    oid,
                    a.outcome,
                    a.price,
                    a.size,
                    a.intent,
                    ts + 10_000_000,
                )
                sm_s1.on_order_acked(
                    oid,
                    a.outcome,
                    a.price,
                    a.size,
                    seg1["OrderIntent"](a.intent.value),
                    ts + 10_000_000,
                )
            elif isinstance(a, standalone_sm.CancelOrder):
                sm_sa.on_order_canceled(a.client_order_id)
                sm_s1.on_order_canceled(a.client_order_id)
            elif isinstance(a, standalone_sm.PlaceTakerBuy):
                order_seq += 1
                oid = f"T-{order_seq:04d}"
                sm_sa.on_taker_submitted(oid, ts, a.shares)
                sm_s1.on_taker_submitted(oid, ts, a.shares)
                opp_ask = up_ask if a.outcome == "Up" else dn_ask
                fee = a.shares * params_standalone.taker_fee_theta * opp_ask * (1.0 - opp_ask)
                sm_sa.on_fill(
                    a.outcome,
                    a.shares,
                    opp_ask,
                    True,
                    ts + 20_000_000,
                    fee=fee,
                    client_order_id=oid,
                    intent=a.intent,
                )
                sm_s1.on_fill(
                    a.outcome,
                    a.shares,
                    opp_ask,
                    True,
                    ts + 20_000_000,
                    fee=fee,
                    client_order_id=oid,
                    intent=seg1["OrderIntent"](a.intent.value),
                )
            elif isinstance(a, standalone_sm.RequestMerge):
                sm_sa.on_merge_confirmed(a.matched_shares)
                sm_s1.on_merge_confirmed(a.matched_shares)

        # Simulate maker fill whenever active order bid >= opposite ask or favorable cross
        if sm_sa.active_order is not None:
            ao = sm_sa.active_order
            mkt_ask = up_ask if ao.outcome == "Up" else dn_ask
            if mkt_ask <= ao.price + 0.01 + 1e-9:
                fill_qty = ao.size
                fill_px = ao.price
                fill_ts = ts + 50_000_000
                sm_sa.on_fill(
                    ao.outcome,
                    fill_qty,
                    fill_px,
                    False,
                    fill_ts,
                    client_order_id=ao.client_order_id,
                    intent=ao.intent,
                )
                sm_s1.on_fill(
                    ao.outcome,
                    fill_qty,
                    fill_px,
                    False,
                    fill_ts,
                    client_order_id=ao.client_order_id,
                    intent=seg1["OrderIntent"](ao.intent.value),
                )

    if scenario == "build_tp_merge":
        # Gradual uptrend -> BUILD fill -> strong continuation -> TP_LOCK -> Merge
        step(15.0, 98_040.0, 0.56, 0.58, 0.42, 0.44)
        step(35.0, 98_080.0, 0.62, 0.63, 0.37, 0.39)
        step(55.0, 98_110.0, 0.64, 0.64, 0.36, 0.38)  # triggers maker fill
        step(95.0, 98_140.0, 0.68, 0.70, 0.30, 0.32)
        step(150.0, 98_380.0, 0.92, 0.94, 0.06, 0.07)  # TP_LOCK eligible
        step(160.0, 98_420.0, 0.94, 0.96, 0.05, 0.05)  # TP_LOCK fills + merges
        step(295.0, 98_410.0, 0.95, 0.97, 0.03, 0.05)
    elif scenario == "com_and_hard_sl":
        # Entry, then sharp adverse shock triggers Cancel-on-Move, then reversal hits HARD_SL
        step(15.0, 98_060.0, 0.58, 0.59, 0.41, 0.43)
        step(25.0, 98_070.0, 0.60, 0.60, 0.40, 0.42)  # maker fill
        step(40.0, 98_080.0, 0.62, 0.64, 0.36, 0.38)
        # Sharp 500ms drop -> Cancel-on-Move if resting order present
        step(40.4, 98_020.0, 0.52, 0.54, 0.46, 0.48)
        # Reversal continues deeply -> triggers HARD_SL taker buy on Down
        step(80.0, 97_780.0, 0.22, 0.24, 0.75, 0.76)
        step(120.0, 97_740.0, 0.18, 0.20, 0.79, 0.80)
        step(295.0, 97_700.0, 0.10, 0.12, 0.88, 0.90)

    # Expiry step
    act_sa = sm_sa.on_book_update(
        win_end + ns_sec,
        standalone_sm.BookTop(bid=0.99, ask=0.99),
        standalone_sm.BookTop(bid=0.01, ask=0.01),
    )
    act_s1 = sm_s1.on_book_update(
        win_end + ns_sec,
        seg1["BookTop"](bid=0.99, ask=0.99),
        seg1["BookTop"](bid=0.01, ask=0.01),
    )
    assert _normalize_actions(act_sa, sa_kinds) == _normalize_actions(act_s1, s1_kinds)

    return sm_sa, sm_s1


@pytest.mark.parametrize("cfg_name", ["btc_5m_dec6_segment1.json", "btc_5m_dec6am_v42.json"])
@pytest.mark.parametrize("scenario", ["build_tp_merge", "com_and_hard_sl"])
def test_window_state_machine_100pct_parity_with_segment1(
    cfg_name: str,
    scenario: str,
) -> None:
    seg1 = _import_segment1()
    params = load_params(PKG_ROOT / "configs" / cfg_name)

    sm_sa, sm_s1 = _drive_pair(
        params,
        seg1,
        with_ma=params.ma_enabled,
        scenario=scenario,
    )

    assert sm_sa.phase.value == sm_s1.phase.value
    assert sm_sa.up_shares == pytest.approx(sm_s1.up_shares, abs=1e-9)
    assert sm_sa.dn_shares == pytest.approx(sm_s1.dn_shares, abs=1e-9)
    assert sm_sa.up_cost == pytest.approx(sm_s1.up_cost, abs=1e-9)
    assert sm_sa.dn_cost == pytest.approx(sm_s1.dn_cost, abs=1e-9)
    assert sm_sa.merged_shares == pytest.approx(sm_s1.merged_shares, abs=1e-9)
    assert sm_sa.total_fees == pytest.approx(sm_s1.total_fees, abs=1e-9)
    assert sm_sa.maker_fills == sm_s1.maker_fills
    assert sm_sa.taker_fills == sm_s1.taker_fills
    assert sm_sa.sl_exits == sm_s1.sl_exits
    assert sm_sa.flips == sm_s1.flips
    assert sm_sa.tp_cycles == sm_s1.tp_cycles
    assert sm_sa.cancels_by_reason == sm_s1.cancels_by_reason
    assert sm_sa.blocked_by_reason == sm_s1.blocked_by_reason

    # Verify identical settlement PnL under both Up and Down outcomes
    for winner in ("Up", "Down"):
        unmerged_sa = sm_sa.up_shares if winner == "Up" else sm_sa.dn_shares
        unmerged_s1 = sm_s1.up_shares if winner == "Up" else sm_s1.dn_shares
        pnl_sa = (
            sm_sa.merged_shares
            + unmerged_sa
            - (sm_sa.up_cost + sm_sa.dn_cost + sm_sa.total_fees)
        )
        pnl_s1 = (
            sm_s1.merged_shares
            + unmerged_s1
            - (sm_s1.up_cost + sm_s1.dn_cost + sm_s1.total_fees)
        )
        assert pnl_sa == pytest.approx(pnl_s1, abs=1e-9)
