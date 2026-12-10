"""Layer-2 Framework Guardrail: Canonical 1s L1 ``market_tape`` strict replay engine.

Replays the REAL production ``AlmachBtc5mStateMachine`` directly against recorded ``market_tape``
and ``intel_snapshots`` in SQLite with conservative CLOB execution physics:
- Post-Only crossing bids rejected on arrival (no free 0%-fee crossing fills).
- ``strict_cross=True`` (default): normal resting Maker bids fill ONLY on strict price-through
  (``book.ask <= limit_price - tick``), eliminating queue-back touch illusions.
- Asymmetric cancel-race sniping: while a cancel is in flight (``cancel_rtt_ms``), even an exact
  ask touch (``book.ask <= limit_price``) fills adversely (``adverse_inflight=True``).
- Per-``sub_mode`` (``mode_a`` / ``mode_b``) PnL attribution, payoff-ratio / breakeven-WR audit,
  and live ``intel_snapshots`` VolRegime trigger-rate audit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psycopg

from poly_mm.almach_btc5m import (
    AlmachBtc5mParams,
    AlmachBtc5mRegimeTracker,
    AlmachBtc5mStateMachine,
)
from poly_mm.config import load_params
from poly_mm.db import connect as pg_connect
from poly_mm.intel import MarketIntelSnapshot, VolRegimeGovernor
from poly_mm.pricing import RollingSubsampledVolEstimator, SpotTwapTracker
from poly_mm.promotion import compute_strategy_fingerprint
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
)

_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000


@dataclass
class _SimOrder:
    cid: str
    outcome: Outcome
    intent: OrderIntent
    is_taker: bool
    limit_price: float
    qty: float
    ready_ts_ns: int
    accepted: bool = False
    cancel_at_ns: int | None = None


@dataclass(frozen=True, slots=True)
class SubModeReplayStats:
    """PnL and fill attribution for one sub-mode (``mode_a`` or ``mode_b``)."""

    sub_mode: str
    windows_traded: int
    wins: int
    losses: int
    win_rate: float
    total_cost: float
    net_pnl: float
    roi: float
    max_dd_usdc: float
    maker_fills: int
    taker_fills: int
    adverse_cancel_fills: int
    worst_loss_usdc: float
    avg_win_usdc: float
    breakeven_wr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TapeReplayReport:
    """Full Go / No-Go diagnostic report returned by ``poly-mm ops replay``."""

    config_path: str
    config_fingerprint: str
    pg_dsn: str
    symbol: str
    interval_mins: int
    strict_cross: bool
    maker_rtt_ms: int
    cancel_rtt_ms: int
    windows_total: int
    windows_traded: int
    wins: int
    losses: int
    win_rate: float
    total_cost: float
    total_fees: float
    net_pnl: float
    roi: float
    max_dd_usdc: float
    maker_fills: int
    taker_fills: int
    po_rejects: int
    adverse_cancel_fills: int
    vol_regime_pct: dict[str, float]
    sub_modes: list[SubModeReplayStats]
    warnings: list[str]
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "sub_modes"},
            "sub_modes": [s.to_dict() for s in self.sub_modes],
        }


def _load_intel_timeline(
    conn: psycopg.Connection,
    symbol: str,
) -> list[tuple[int, MarketIntelSnapshot]]:
    """Reconstruct causal ``MarketIntelSnapshot`` + ``VolRegimeGovernor`` series from PG."""
    rows = conn.execute(
        """
        SELECT ts_ms, spot_close, perp_close, coinbase_close, spot_rv_60m_bps, btc_ret_5m_bps,
               spot_ofi_5m, spot_ofi_15m, spot_ofi_1h, perp_ofi_5m, perp_ofi_15m,
               perp_spot_basis_bps, dbasis_5m_bps, dvol_pct, dvol_1m_bps, iv_rv60_ratio,
               coinbase_prem_bps, cb_prem_z_4h
        FROM intel_snapshots
        WHERE UPPER(symbol) = %s
        ORDER BY ts_ms ASC
        """,
        (symbol.upper(),),
    ).fetchall()
    gov = VolRegimeGovernor()
    out: list[tuple[int, MarketIntelSnapshot]] = []
    for r in rows:
        ts_ms = int(r[0])
        rv60 = float(r[4]) if r[4] is not None else None
        dvol_1m = float(r[14]) if r[14] is not None else None
        eff_vol: float | None = None
        if rv60 is not None and dvol_1m is not None:
            eff_vol = 0.65 * rv60 + 0.35 * dvol_1m
        elif rv60 is not None:
            eff_vol = rv60
        elif dvol_1m is not None:
            eff_vol = dvol_1m
        regime = gov.update(eff_vol, None)
        ts_ns = ts_ms * _NS_PER_MS
        snap = MarketIntelSnapshot(
            symbol=symbol.upper(),
            binance_ts_ns=ts_ns if rv60 is not None else 0,
            dvol_ts_ns=ts_ns if dvol_1m is not None else 0,
            spot_close=r[1],
            perp_close=r[2],
            coinbase_close=r[3],
            spot_rv_60m_bps=rv60,
            btc_ret_5m_bps=r[5],
            spot_ofi_5m=r[6],
            spot_ofi_15m=r[7],
            spot_ofi_1h=r[8],
            perp_ofi_5m=r[9],
            perp_ofi_15m=r[10],
            perp_spot_basis_bps=r[11],
            dbasis_5m_bps=r[12],
            dvol_pct=r[13],
            dvol_1m_bps=dvol_1m,
            iv_rv60_ratio=r[15],
            coinbase_prem_bps=r[16],
            cb_prem_z_4h=r[17],
            eff_vol_bps=eff_vol,
            vol_regime=regime,
        )
        out.append((ts_ms, snap))
    return out


def _aggregate_sub_mode(name: str, rows: list[dict[str, Any]]) -> SubModeReplayStats:
    wins = sum(1 for r in rows if r["net_pnl"] > 1e-6)
    losses = sum(1 for r in rows if r["net_pnl"] < -1e-6)
    n = len(rows)
    total_cost = sum(r["total_cost"] for r in rows)
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in rows:
        cum += r["net_pnl"]
        if cum > peak:
            peak = cum
        max_dd = max(max_dd, peak - cum)
    win_pnls = [r["net_pnl"] for r in rows if r["net_pnl"] > 1e-6]
    loss_pnls = [r["net_pnl"] for r in rows if r["net_pnl"] < -1e-6]
    avg_win = (sum(win_pnls) / len(win_pnls)) if win_pnls else 0.0
    worst_loss = min(loss_pnls) if loss_pnls else 0.0
    if avg_win > 1e-9 and worst_loss < -1e-9:
        breakeven_wr = abs(worst_loss) / (abs(worst_loss) + avg_win)
    else:
        breakeven_wr = 0.0
    return SubModeReplayStats(
        sub_mode=name,
        windows_traded=n,
        wins=wins,
        losses=losses,
        win_rate=round(wins / n, 4) if n > 0 else 0.0,
        total_cost=round(total_cost, 4),
        net_pnl=round(cum, 4),
        roi=round(cum / total_cost, 6) if total_cost > 1e-9 else 0.0,
        max_dd_usdc=round(max_dd, 4),
        maker_fills=sum(r["maker_fills"] for r in rows),
        taker_fills=sum(r["taker_fills"] for r in rows),
        adverse_cancel_fills=sum(r["adverse_fills"] for r in rows),
        worst_loss_usdc=round(worst_loss, 4),
        avg_win_usdc=round(avg_win, 4),
        breakeven_wr=round(breakeven_wr, 4),
    )


def run_tape_replay(
    *,
    config_path: str | Path,
    dsn: str | None = None,
    symbol: str | None = None,
    interval_mins: int | None = None,
    maker_rtt_ms: int = 150,
    taker_rtt_ms: int = 250,
    cancel_rtt_ms: int = 800,
    strict_cross: bool = True,
    max_windows: int = 0,
) -> TapeReplayReport:
    """Replay an Almach config against recorded 1s ``market_tape`` + ``intel_snapshots``."""
    params = load_params(config_path)
    if params.strategy_type != "almach_btc5m":
        msg = (
            "ops replay currently supports strategy_type='almach_btc5m' "
            f"(got {params.strategy_type})"
        )
        raise ValueError(msg)
    alm = AlmachBtc5mParams.model_validate(params.almach_btc5m)
    fp = compute_strategy_fingerprint(params)
    eff_sym = (symbol or params.symbol).upper()
    eff_iv = int(interval_mins if interval_mins is not None else params.interval_mins)
    conn = pg_connect(dsn)
    try:
        intel_tl = _load_intel_timeline(conn, eff_sym)

        # Resolve known winners from window_results when available
        winner_map: dict[str, str] = {}
        for cid, win in conn.execute(
            """
            SELECT condition_id, winner FROM window_results
            WHERE UPPER(symbol) = %s AND interval_mins = %s AND winner IN ('Up', 'Down')
            """,
            (eff_sym, eff_iv),
        ).fetchall():
            winner_map[str(cid)] = str(win)

        # Deduplicate market_tape by (condition_id, ts_ms) across sibling strategies
        win_rows = conn.execute(
            """
            SELECT condition_id, MIN(window_start_sec) ws, MAX(window_end_sec) we, COUNT(*) n
            FROM market_tape
            WHERE UPPER(symbol) = %s AND interval_mins = %s
            GROUP BY condition_id
            HAVING COUNT(*) >= 10
            ORDER BY ws ASC
            """,
            (eff_sym, eff_iv),
        ).fetchall()
        if max_windows > 0:
            win_rows = win_rows[-max_windows:]

        vol_est = RollingSubsampledVolEstimator(
            default_sigma_1m_bps=params.default_sigma_1m_bps,
            lookback_sec=params.vol_lookback_sec,
            sample_sec=params.vol_sample_sec,
            iv_scale=params.vol_iv_scale,
            min_sigma_1m_bps=params.min_sigma_1m_bps,
            max_sigma_1m_bps=params.max_sigma_1m_bps,
            fast_lookback_sec=params.vol_fast_lookback_sec,
        )
        regime_tracker = AlmachBtc5mRegimeTracker()

        intel_idx = 0
        regime_counts: dict[str, int] = {"NORMAL": 0, "ELEVATED": 0, "EXTREME": 0}
        traded_records: list[dict[str, Any]] = []
        total_po_rejects = 0
        total_fees = 0.0
        order_seq = 0

        for cid, ws_sec, we_sec, _ in win_rows:
            ticks = conn.execute(
                """
                SELECT ts_ms, AVG(btc_mid), AVG(spot_open),
                       AVG(up_bid), AVG(up_ask), AVG(dn_bid), AVG(dn_ask)
                FROM market_tape
                WHERE condition_id = %s AND UPPER(symbol) = %s AND interval_mins = %s
                  AND up_bid IS NOT NULL AND up_ask IS NOT NULL
                  AND dn_bid IS NOT NULL AND dn_ask IS NOT NULL
                GROUP BY ts_ms
                ORDER BY ts_ms ASC
                """,
                (cid, eff_sym, eff_iv),
            ).fetchall()
            if len(ticks) < 5:
                continue

            ws_ns = int(ws_sec) * _NS_PER_SEC
            we_ns = int(we_sec) * _NS_PER_SEC
            twap = SpotTwapTracker(window_sec=max(1.0, alm.twap_window_sec))
            sm = AlmachBtc5mStateMachine(
                condition_id=str(cid),
                window_start_ns=ws_ns,
                window_end_ns=we_ns,
                params=alm,
                vol_estimator=vol_est,
                twap_tracker=twap,
                regime_tracker=regime_tracker,
            )

            active_orders: dict[str, _SimOrder] = {}
            pending_merges: list[tuple[int, float]] = []
            win_cost = 0.0
            win_adverse = 0
            first_sub_mode = ""
            last_spot: float | None = None
            first_spot_open: float | None = None
            last_book_up = BookTop(0.5, 0.5, 100.0, 100.0)
            last_book_dn = BookTop(0.5, 0.5, 100.0, 100.0)
            counted_regime = False

            for ts_ms, btc_mid, spot_open_col, ub, ua, db_px, da in ticks:
                ts_ns = int(ts_ms) * _NS_PER_MS
                book_up = BookTop(round(float(ub), 4), round(float(ua), 4), 100.0, 100.0)
                book_dn = BookTop(round(float(db_px), 4), round(float(da), 4), 100.0, 100.0)
                last_book_up, last_book_dn = book_up, book_dn

                # Advance causal intel timeline
                while intel_idx + 1 < len(intel_tl) and intel_tl[intel_idx + 1][0] <= ts_ms:
                    intel_idx += 1
                if intel_tl and intel_tl[intel_idx][0] <= ts_ms:
                    snap = intel_tl[intel_idx][1]
                    sm.set_intel_snapshot(snap)
                    if not counted_regime:
                        regime_counts[snap.vol_regime] = regime_counts.get(snap.vol_regime, 0) + 1
                        counted_regime = True

                if spot_open_col is not None and sm.spot_open is None and float(spot_open_col) > 0:
                    sm.set_spot_open(float(spot_open_col))
                    first_spot_open = float(spot_open_col)
                if btc_mid is not None and float(btc_mid) > 0:
                    px_s = float(btc_mid)
                    last_spot = px_s
                    vol_est.update(px_s, int(ts_ms))
                    sm.on_spot_tick(px_s, ts_ns)
                    if first_spot_open is None and sm.spot_open is not None:
                        first_spot_open = sm.spot_open

                # 1. Process scheduled merges
                still_m: list[tuple[int, float]] = []
                for m_ts, m_sh in pending_merges:
                    if ts_ns >= m_ts:
                        actual = min(m_sh, sm.matched_shares)
                        if actual > 0.0:
                            sm.on_merge_confirmed(actual)
                    else:
                        still_m.append((m_ts, m_sh))
                pending_merges = still_m

                # 2. Process resting/in-flight orders
                to_rm: list[str] = []
                for ocid, ord_obj in list(active_orders.items()):
                    bk = book_up if ord_obj.outcome == "Up" else book_dn
                    if ord_obj.is_taker:
                        if ts_ns < ord_obj.ready_ts_ns:
                            continue
                        to_rm.append(ocid)
                        if 0.0 < bk.ask <= ord_obj.limit_price + 1e-9:
                            fpx = bk.ask
                            fee = ord_obj.qty * alm.taker_fee_theta * fpx * max(0.0, 1.0 - fpx)
                            win_cost += ord_obj.qty * fpx + fee
                            total_fees += fee
                            if not first_sub_mode:
                                first_sub_mode = sm.window_mode
                            sm.on_fill(
                                ord_obj.outcome,
                                ord_obj.qty,
                                fpx,
                                True,
                                ts_ns,
                                fee=fee,
                                client_order_id=ocid,
                                intent=ord_obj.intent,
                                order_closed=True,
                            )
                        else:
                            sm.on_order_rejected(
                                ocid, "replay_fak_no_match", ts_ns, intent=ord_obj.intent
                            )
                        continue

                    if not ord_obj.accepted and ts_ns >= ord_obj.ready_ts_ns:
                        if 0.0 < bk.ask <= ord_obj.limit_price + 1e-9:
                            to_rm.append(ocid)
                            total_po_rejects += 1
                            sm.on_order_rejected(
                                ocid, "replay_po_crossed", ts_ns, intent=ord_obj.intent
                            )
                            continue
                        ord_obj.accepted = True
                        sm.on_order_venue_accepted(ocid, ts_ns)

                    in_cancel = ord_obj.cancel_at_ns is not None
                    thr = (
                        ord_obj.limit_price + 1e-9
                        if (in_cancel or not strict_cross)
                        else ord_obj.limit_price - params.tick_size + 1e-9
                    )
                    if ord_obj.accepted and 0.0 < bk.ask <= thr:
                        to_rm.append(ocid)
                        if in_cancel:
                            win_adverse += 1
                        win_cost += ord_obj.qty * ord_obj.limit_price
                        if not first_sub_mode:
                            first_sub_mode = sm.window_mode
                        sm.on_fill(
                            ord_obj.outcome,
                            ord_obj.qty,
                            ord_obj.limit_price,
                            False,
                            ts_ns,
                            fee=0.0,
                            client_order_id=ocid,
                            intent=ord_obj.intent,
                            order_closed=True,
                        )
                        continue

                    if ord_obj.cancel_at_ns is not None and ts_ns >= ord_obj.cancel_at_ns:
                        to_rm.append(ocid)
                        sm.on_order_canceled(ocid)

                for ocid in to_rm:
                    active_orders.pop(ocid, None)

                # 3. Evaluate state machine
                acts = sm.decide(ts_ns, book_up, book_dn)
                for act in acts:
                    if isinstance(act, CancelOrder):
                        o = active_orders.get(act.client_order_id)
                        if o is not None and o.cancel_at_ns is None:
                            o.cancel_at_ns = ts_ns + cancel_rtt_ms * _NS_PER_MS
                    elif isinstance(act, PlaceMakerBid):
                        order_seq += 1
                        ocid = f"RPL-{order_seq}"
                        sm.on_order_acked(ocid, act.outcome, act.price, act.size, act.intent, ts_ns)
                        active_orders[ocid] = _SimOrder(
                            cid=ocid,
                            outcome=act.outcome,
                            intent=act.intent,
                            is_taker=False,
                            limit_price=act.price,
                            qty=act.size,
                            ready_ts_ns=ts_ns + maker_rtt_ms * _NS_PER_MS,
                        )
                    elif isinstance(act, PlaceTakerBuy):
                        order_seq += 1
                        ocid = f"RPL-{order_seq}"
                        sm.on_taker_submitted(ocid, ts_ns, shares=act.shares, intent=act.intent)
                        active_orders[ocid] = _SimOrder(
                            cid=ocid,
                            outcome=act.outcome,
                            intent=act.intent,
                            is_taker=True,
                            limit_price=act.max_price,
                            qty=act.shares,
                            ready_ts_ns=ts_ns + taker_rtt_ms * _NS_PER_MS,
                        )
                    elif isinstance(act, RequestMerge):
                        pending_merges.append(
                            (ts_ns + int(params.merge_poll_sec * _NS_PER_SEC), act.matched_shares)
                        )

            # Settle window
            if win_cost <= 0.0:
                continue
            winner = winner_map.get(str(cid))
            if winner is None:
                close_px = twap.twap(we_ns) or last_spot
                if first_spot_open is not None and close_px is not None:
                    winner = "Up" if close_px >= first_spot_open else "Down"
                else:
                    up_mid = 0.5 * (last_book_up.bid + last_book_up.ask)
                    dn_mid = 0.5 * (last_book_dn.bid + last_book_dn.ask)
                    winner = "Up" if up_mid >= dn_mid else "Down"
            unmerged = sm.up_shares if winner == "Up" else sm.dn_shares
            payout = sm.merged_shares + unmerged
            net_pnl = payout - win_cost
            sm.on_window_settled(net_pnl=net_pnl, total_cost=win_cost, winner=winner, ts_ns=we_ns)
            traded_records.append(
                {
                    "cid": str(cid),
                    "sub_mode": first_sub_mode or sm.window_mode,
                    "total_cost": win_cost,
                    "net_pnl": net_pnl,
                    "maker_fills": sm.maker_fills,
                    "taker_fills": sm.taker_fills,
                    "adverse_fills": win_adverse,
                }
            )
    finally:
        conn.close()

    # Aggregate total + per sub-mode metrics
    tot_n = len(traded_records)
    tot_wins = sum(1 for r in traded_records if r["net_pnl"] > 1e-6)
    tot_losses = sum(1 for r in traded_records if r["net_pnl"] < -1e-6)
    tot_cost = sum(r["total_cost"] for r in traded_records)
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in traded_records:
        cum += r["net_pnl"]
        if cum > peak:
            peak = cum
        max_dd = max(max_dd, peak - cum)

    sub_names = sorted({r["sub_mode"] for r in traded_records})
    sub_stats = [
        _aggregate_sub_mode(sm_name, [r for r in traded_records if r["sub_mode"] == sm_name])
        for sm_name in sub_names
    ]

    reg_tot = sum(regime_counts.values())
    vol_regime_pct = (
        {k: round(v / reg_tot, 4) for k, v in regime_counts.items()} if reg_tot > 0 else {}
    )

    warnings: list[str] = []
    if alm.mode_b_enabled and alm.mode_b_vol_regimes and reg_tot > 0:
        gated_pct = sum(vol_regime_pct.get(r, 0.0) for r in alm.mode_b_vol_regimes)
        if gated_pct >= 0.70:
            warnings.append(
                f"Mode B vol_regime gate {alm.mode_b_vol_regimes} was OPEN on "
                f"{gated_pct:.0%} of windows (gate may be non-selective!)"
            )
    for st in sub_stats:
        if st.windows_traded >= 3 and st.breakeven_wr >= 0.78 and st.win_rate < st.breakeven_wr:
            warnings.append(
                f"{st.sub_mode}: adverse payoff ratio (worst=${st.worst_loss_usdc:.2f} vs "
                f"avg_win=${st.avg_win_usdc:.2f}, breakeven WR={st.breakeven_wr:.1%}, "
                f"actual={st.win_rate:.1%})"
            )
        if st.maker_fills > 0 and (st.adverse_cancel_fills / st.maker_fills) >= 0.30:
            warnings.append(
                f"{st.sub_mode}: high cancel-race adverse fill rate "
                f"({st.adverse_cancel_fills}/{st.maker_fills})"
            )

    if tot_n == 0:
        verdict = "NO_TRADES"
    elif cum > 0.0 and not any("adverse payoff ratio" in w for w in warnings):
        verdict = "GO" if tot_n >= 10 else "CAUTION_LOW_SAMPLE"
    else:
        verdict = "NO-GO"

    return TapeReplayReport(
        config_path=str(config_path),
        config_fingerprint=fp,
        pg_dsn=str(dsn or ""),
        symbol=eff_sym,
        interval_mins=eff_iv,
        strict_cross=strict_cross,
        maker_rtt_ms=maker_rtt_ms,
        cancel_rtt_ms=cancel_rtt_ms,
        windows_total=len(win_rows),
        windows_traded=tot_n,
        wins=tot_wins,
        losses=tot_losses,
        win_rate=round(tot_wins / tot_n, 4) if tot_n > 0 else 0.0,
        total_cost=round(tot_cost, 4),
        total_fees=round(total_fees, 4),
        net_pnl=round(cum, 4),
        roi=round(cum / tot_cost, 6) if tot_cost > 1e-9 else 0.0,
        max_dd_usdc=round(max_dd, 4),
        maker_fills=sum(r["maker_fills"] for r in traded_records),
        taker_fills=sum(r["taker_fills"] for r in traded_records),
        po_rejects=total_po_rejects,
        adverse_cancel_fills=sum(r["adverse_fills"] for r in traded_records),
        vol_regime_pct=vol_regime_pct,
        sub_modes=sub_stats,
        warnings=warnings,
        verdict=verdict,
    )
