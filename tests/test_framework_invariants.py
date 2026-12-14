"""Layer-5 Framework Guardrail: CI state-machine invariants, promotion gate, and paper parity.

Runs automatically on every ``pytest`` and ``./scripts/safe_deploy.sh`` to mathematically block
known production failure modes before they can ever reach live capital:
1. Manifest config redlines (unique order_id_tags, zero double IV discounting, paper TG isolation).
2. Hard-SL reachability proof across every live/paper Almach config with ``hard_sl_enabled=True``.
3. Multi-tick dual_band perturbation & in-flight cancel-race fill invariants.
4. Layer-1 Config-Fingerprint Shadow-Paper Promotion Gate (blocks unverified structural changes,
   auto-approves paper-verified fingerprints, and fast-tracks pure risk-tightening patches).
5. Layer-3 Conservative ShadowPaper & DEMOTED_PAPER strict price-through + cancel-race sniping.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm.almach_btc5m import AlmachBtc5mParams, AlmachBtc5mStateMachine
from poly_mm.config import BuyOnlyMMConfig, load_params
from poly_mm.ops.lifecycle import safe_upgrade_restart
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.pricing import RollingSubsampledVolEstimator
from poly_mm.promotion import (
    PromotionGatePolicy,
    classify_config_change,
    compute_strategy_fingerprint,
    evaluate_live_promotion_gate,
    record_live_deployments,
)
from poly_mm.service import load_service_manifest
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
)
from poly_mm.storage import TradeStore
from poly_mm.strategy import _WindowContext

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = REPO_ROOT / "config" / "research"
LIVE_MANIFEST_PATH = RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json"
_NS_PER_SEC = 1_000_000_000


def test_manifest_config_redlines_zero_double_iv_unique_tags_and_paper_isolation() -> None:
    """Enforce static redlines across every enabled strategy in the production manifest."""
    manifest = load_service_manifest(LIVE_MANIFEST_PATH)
    seen_order_tags: dict[str, str] = {}

    for slot in manifest.enabled_strategies:
        tag = slot.id.rsplit("-", 1)[-1]
        assert tag not in seen_order_tags, (
            f"Duplicate Nautilus order_id_tag '{tag}': {seen_order_tags[tag]} vs {slot.id}"
        )
        seen_order_tags[tag] = slot.id

        slot_mode = slot.mode or manifest.mode
        if slot_mode == "paper":
            assert slot.allocated_budget_pct is None, f"Paper slot {slot.id} has live budget pct"
            assert slot.tg_notify_fills is False
            assert slot.tg_notify_settlements is False
            assert slot.tg_notify_circuit_breakers is False

        params = load_params(slot.config)
        if params.strategy_type == "almach_btc5m":
            alm = AlmachBtc5mParams.model_validate(params.almach_btc5m)
            # Chainlink 60s TWAP settlement across all BTC timeframes
            assert params.twap_window_sec == pytest.approx(60.0)
            assert alm.twap_window_sec == pytest.approx(60.0)
            # Forbid silent double IV discounting (M-03 bug class)
            if params.vol_iv_scale < 0.999:
                assert alm.mode_a_vol_scale >= 0.999, (
                    f"{slot.id}: double IV discount (vol_iv_scale={params.vol_iv_scale}, "
                    f"mode_a_vol_scale={alm.mode_a_vol_scale})"
                )
                assert alm.mode_b_vol_scale >= 0.999, (
                    f"{slot.id}: double IV discount on mode_b ({slot.id})"
                )
            # Every enabled live Almach slot must have active stop-loss protection
            if slot_mode == "live":
                assert alm.sl_enabled is True
                assert alm.hard_sl_enabled or alm.soft_sl_enabled


def test_all_almach_hard_sl_configs_are_mathematically_reachable() -> None:
    """Prove every manifest Almach config with hard_sl_enabled=True triggers Hard-SL on a crash."""
    manifest = load_service_manifest(LIVE_MANIFEST_PATH)
    t0 = 1_765_152_000 * _NS_PER_SEC

    checked = 0
    for slot in manifest.enabled_strategies:
        params = load_params(slot.config)
        if params.strategy_type != "almach_btc5m":
            continue
        alm = AlmachBtc5mParams.model_validate(params.almach_btc5m)
        if not (alm.sl_enabled and alm.hard_sl_enabled):
            continue
        checked += 1

        # Static reachability redline: force_loss_cents must never be mathematically unreachable
        assert alm.hard_sl_force_loss_cents <= 0.70, (
            f"{slot.id}: hard_sl_force_loss_cents={alm.hard_sl_force_loss_cents} unreachable"
        )
        assert alm.hard_sl_opp_price < alm.hard_sl_max_taker_price, (
            f"{slot.id}: hard_sl_opp_price >= hard_sl_max_taker_price"
        )

        # Dynamic grid proof: simulate Mode A entry -> rapid adverse spot reversal -> Hard-SL fires
        dur_sec = params.interval_mins * 60
        vol = RollingSubsampledVolEstimator(
            default_sigma_1m_bps=12.0,
            lookback_sec=params.vol_lookback_sec,
            sample_sec=params.vol_sample_sec,
            iv_scale=params.vol_iv_scale,
        )
        sm = AlmachBtc5mStateMachine(
            condition_id=f"0xsl_proof_{slot.id}",
            window_start_ns=t0,
            window_end_ns=t0 + dur_sec * _NS_PER_SEC,
            params=alm,
            vol_estimator=vol,
        )
        sm.on_spot_tick(90_000.0, t0 + 1 * _NS_PER_SEC)
        entry_t = int(max(alm.mode_a_start_sec + 10.0, 70.0))
        entry_px = max(alm.mode_a_min_price, 0.86)
        sm.on_spot_tick(90_250.0, t0 + entry_t * _NS_PER_SEC)
        sm.on_fill("Up", 5.0, entry_px, False, t0 + entry_t * _NS_PER_SEC, intent=OrderIntent.BUILD)

        # Crash spot sharply over lookback window so velocity check is satisfied
        vel_lb = max(10, int(alm.hard_sl_vel_lookback_sec))
        crash_t = min(dur_sec - 15, entry_t + vel_lb + 5)
        sm.on_spot_tick(90_250.0, t0 + (crash_t - vel_lb) * _NS_PER_SEC)
        sm.on_spot_tick(89_200.0, t0 + crash_t * _NS_PER_SEC)

        triggered = False
        opp = round(alm.hard_sl_opp_price, 2)
        while opp <= alm.hard_sl_max_taker_price - 0.02 + 1e-9:
            up_px = round(max(0.02, 1.0 - opp), 2)
            acts = sm.decide(
                t0 + crash_t * _NS_PER_SEC,
                BookTop(bid=max(0.01, up_px - 0.01), ask=up_px, bid_size=50.0, ask_size=50.0),
                BookTop(bid=max(0.01, opp - 0.01), ask=opp, bid_size=50.0, ask_size=50.0),
            )
            if any(
                isinstance(a, PlaceTakerBuy)
                and a.intent == OrderIntent.HARD_SL
                and a.outcome == "Down"
                for a in acts
            ):
                triggered = True
                break
            opp = round(opp + 0.02, 2)

        assert triggered, f"{slot.id}: Hard-SL NEVER fired across crash grid!"

    assert checked >= 1


def test_almach_dual_band_multi_tick_perturbation_and_inflight_cancel_fill_invariants() -> None:
    """Multi-tick perturbation & in-flight cancel-fill invariants across all dual_band configs."""
    # 02:00 UTC (non-funding hour so 1h [0, 8, 16] UTC skip guard is not active)
    t0 = (1_765_152_000 + 2 * 3600) * _NS_PER_SEC
    for fname in (
        "btc_15m_almach_paper.json",
        "btc_1h_almach_paper.json",
        "btc_4h_almach_paper.json",
        "btc_1d_almach_paper.json",
    ):
        params = load_params(RESEARCH_DIR / fname)
        alm = AlmachBtc5mParams.model_validate(params.almach_btc5m)
        if alm.regime_mode != "dual_band" or not alm.mode_b_enabled:
            continue

        dur_sec = params.interval_mins * 60
        sm = AlmachBtc5mStateMachine(
            condition_id=f"0xinv_{fname}",
            window_start_ns=t0,
            window_end_ns=t0 + dur_sec * _NS_PER_SEC,
            params=alm,
        )
        t_b = int(alm.mode_b_start_sec + 15.0)
        sm.on_spot_tick(90_000.0, t0 + 1 * _NS_PER_SEC)
        sm.on_spot_tick(89_940.0, t0 + t_b * _NS_PER_SEC)

        # Simulate resting Mode B order already accepted on book (t_b < mode_a_start_sec)
        bid_px = round(min(alm.mode_b_max_price - 0.02, max(alm.mode_b_min_price + 0.02, 0.36)), 2)
        sm.on_order_acked("mb-1", "Up", bid_px, 5.0, OrderIntent.BUILD, t0 + t_b * _NS_PER_SEC)
        sm.on_order_venue_accepted("mb-1", t0 + t_b * _NS_PER_SEC)

        # Tick 1: momentary spread flash-widening (> max_book_spread) -> must NEVER fall through
        # into Mode A's early_open_toxicity_guard
        acts_wide = sm.decide(
            t0 + (t_b + 1) * _NS_PER_SEC,
            BookTop(bid=bid_px, ask=round(bid_px + 0.06, 2), bid_size=50.0, ask_size=50.0),
            BookTop(
                bid=round(1.0 - bid_px - 0.06, 2),
                ask=round(1.0 - bid_px, 2),
                bid_size=50.0,
                ask_size=50.0,
            ),
        )
        assert sm.blocked_by_reason.get("early_open_toxicity_guard", 0) == 0
        assert not any(isinstance(a, CancelOrder) for a in acts_wide)

        # Tick 2: adverse shock triggers cancel, then order fills IN-FLIGHT during cancel RTT
        sm.on_spot_tick(89_500.0, t0 + (t_b + 2) * _NS_PER_SEC)
        _ = sm.decide(
            t0 + (t_b + 2) * _NS_PER_SEC,
            BookTop(bid=bid_px - 0.04, ask=bid_px - 0.03, bid_size=50.0, ask_size=50.0),
            BookTop(
                bid=round(1.0 - bid_px + 0.03, 2),
                ask=round(1.0 - bid_px + 0.04, 2),
                bid_size=50.0,
                ask_size=50.0,
            ),
        )
        sm.on_fill(
            "Up",
            5.0,
            bid_px,
            False,
            t0 + (t_b + 3) * _NS_PER_SEC,
            client_order_id="mb-1",
            intent=OrderIntent.BUILD,
            order_closed=True,
        )
        assert sm.up_shares == pytest.approx(5.0)
        assert sm.dominant_side == "Up"
        assert sm.active_order is None
        # Subsequent tick must cleanly evaluate without error or orphan order state
        next_acts = sm.decide(
            t0 + (t_b + 5) * _NS_PER_SEC,
            BookTop(bid=0.45, ask=0.46, bid_size=50.0, ask_size=50.0),
            BookTop(bid=0.54, ask=0.55, bid_size=50.0, ask_size=50.0),
        )
        assert isinstance(next_acts, list)


def test_promotion_gate_blocks_unverified_structural_change_and_allows_risk_tightening(
    pg_dsn: str,
) -> None:
    """Layer-1 gate blocks unincubated Mode B/structural edits and passes paper-verified ones."""
    db_path = pg_dsn
    store = TradeStore(pg_dsn)

    base_params = load_params(RESEARCH_DIR / "btc_5m_almach_live.json")
    fp_base = compute_strategy_fingerprint(base_params)

    # Non-behavioral metadata edits (label/tape) must preserve the exact fingerprint
    renamed = base_params.model_copy(
        update={"strategy_label": "Renamed-Label", "record_market_tape": False}
    )
    assert compute_strategy_fingerprint(renamed) == fp_base

    # 1. Bootstrap on empty deployment history -> PASS & record baseline
    rep_boot = evaluate_live_promotion_gate(
        live_slots=[("POLY-ALMACH-BTC5M", base_params)],
        dsn=db_path,
    )
    assert rep_boot.ok is True
    assert rep_boot.decisions[0].change_kind == "bootstrap"
    assert record_live_deployments(dsn=db_path, report=rep_boot) == 1

    # 2. Structural change: enabling Mode B + dual_band without PAPER evidence -> BLOCKED!
    risky_alm = dict(base_params.almach_btc5m or {})
    risky_alm["regime_mode"] = "dual_band"
    risky_alm["mode_b_enabled"] = True
    risky_params = base_params.model_copy(update={"almach_btc5m": risky_alm})
    fp_risky = compute_strategy_fingerprint(risky_params)
    assert fp_risky != fp_base

    rep_blocked = evaluate_live_promotion_gate(
        live_slots=[("POLY-ALMACH-BTC5M", risky_params)],
        dsn=db_path,
        policy=PromotionGatePolicy(min_paper_trades=20, min_paper_roi=0.0),
    )
    assert rep_blocked.ok is False
    assert rep_blocked.decisions[0].change_kind == "structural"
    assert "BLOCKED" in rep_blocked.summary

    # 3. Record 19 profitable PAPER windows -> still BLOCKED (< 20)
    for i in range(19):
        store.record_window_result(
            mode="PAPER",
            symbol="BTC",
            interval_mins=5,
            condition_id=f"0xpaper_fp_{i}",
            winner="Up",
            resolution_source="twap_close",
            side_traded="Up",
            spot_open=90_000.0,
            spot_close=90_100.0,
            up_shares=5.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=4.40,
            total_fees=0.0,
            payout=5.00,
            net_pnl=0.60,
            cumulative_pnl=0.60 * (i + 1),
            maker_fills=1,
            taker_fills=0,
            flips=0,
            strategy_id="POLY-PAPER-ALMBTC5M-CANDIDATE",
            config_fingerprint=fp_risky,
            sub_mode="mode_b",
        )
    store.flush(timeout_sec=5.0)
    rep_19 = evaluate_live_promotion_gate(
        live_slots=[("POLY-ALMACH-BTC5M", risky_params)],
        dsn=db_path,
        policy=PromotionGatePolicy(min_paper_trades=20, min_paper_roi=0.0),
    )
    assert rep_19.ok is False
    assert rep_19.decisions[0].paper_trades == 19

    # 4. 20th profitable PAPER window -> AUTOMATICALLY PASSES promotion gate!
    store.record_window_result(
        mode="PAPER",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xpaper_fp_19",
        winner="Up",
        resolution_source="twap_close",
        side_traded="Up",
        spot_open=90_000.0,
        spot_close=90_100.0,
        up_shares=5.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=4.40,
        total_fees=0.0,
        payout=5.00,
        net_pnl=0.60,
        cumulative_pnl=12.0,
        maker_fills=1,
        taker_fills=0,
        flips=0,
        strategy_id="POLY-PAPER-ALMBTC5M-CANDIDATE",
        config_fingerprint=fp_risky,
        sub_mode="mode_b",
    )
    store.flush(timeout_sec=5.0)
    rep_20 = evaluate_live_promotion_gate(
        live_slots=[("POLY-ALMACH-BTC5M", risky_params)],
        dsn=db_path,
        policy=PromotionGatePolicy(min_paper_trades=20, min_paper_roi=0.0),
    )
    assert rep_20.ok is True
    assert "paper_verified" in rep_20.decisions[0].reason

    # 5. Pure risk-tightening (disabling Mode B / switching dual_band -> mode_a) passes immediately
    kind, changed = classify_config_change(
        risky_params.model_dump(mode="json"),
        base_params.model_dump(mode="json"),
    )
    assert kind == "risk_tightening"
    assert "almach_btc5m.mode_b_enabled" in changed
    store.close()


def test_safe_upgrade_restart_blocks_unverified_live_before_touching_systemd(
    pg_dsn: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ops upgrade enforces Layer-1 promotion gate before restarting systemd."""
    db_path = pg_dsn
    TradeStore(pg_dsn).close()

    base_params = load_params(RESEARCH_DIR / "btc_5m_almach_live.json")
    rep_boot = evaluate_live_promotion_gate(
        live_slots=[("POLY-ALMACH-BTC5M", base_params)],
        dsn=db_path,
    )
    record_live_deployments(dsn=db_path, report=rep_boot)

    # Create modified manifest enabling unverified Mode B on LIVE
    risky_alm = dict(base_params.almach_btc5m or {})
    risky_alm["regime_mode"] = "dual_band"
    risky_alm["mode_b_enabled"] = True
    risky_cfg = base_params.model_dump(mode="json")
    risky_cfg["almach_btc5m"] = risky_alm
    risky_cfg_path = tmp_path / "risky_5m.json"
    risky_cfg_path.write_text(json.dumps(risky_cfg), encoding="utf-8")

    manifest_data = {
        "service_name": "poly-mm-test",
        "mode": "live",
        "pg_dsn": db_path,
        "strategies": [
            {
                "id": "POLY-ALMACH-BTC5M",
                "label": "Almach-5m-Risky",
                "config": str(risky_cfg_path),
                "mode": "live",
                "risk_group": "low_risk",
                "enabled": True,
                "use_binance_feed": True,
                "allocated_budget_pct": 0.24,
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    res_blocked = safe_upgrade_restart(
        manifest_path=manifest_path,
        skip_dry_run=True,
        execute_restart=False,
        enforce_promotion_gate=True,
    )
    assert res_blocked.ok is False
    assert "Promotion gate FAILED" in res_blocked.message

    res_forced = safe_upgrade_restart(
        manifest_path=manifest_path,
        skip_dry_run=True,
        execute_restart=False,
        enforce_promotion_gate=True,
        force_unverified_live=True,
    )
    assert res_forced.ok is True


def test_shadow_paper_strict_maker_cross_and_asymmetric_cancel_race(pg_dsn: str) -> None:
    """Layer-3 ShadowPaper requires strict price-through on resting bids but snipes cancel races."""
    store = TradeStore(pg_dsn)
    p = load_params(RESEARCH_DIR / "btc_15m_almach_paper.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=p,
        store=store,
        strategy_id=StrategyId("POLY-PAPER-STRICT15M"),
    )
    strat = ShadowPaperBuyOnlyMMStrategy(
        cfg,
        maker_latency_ms=100,
        cancel_latency_ms=500,
        use_binance_feed=True,
        strict_maker_cross=True,
    )

    t0 = 1_765_152_000 * _NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id="0xstrict_test",
        window_start_ns=t0,
        window_end_ns=t0 + 900 * _NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xstrict_test",
        up_instrument_id=InstrumentId.from_str("UP-STRICT.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("DN-STRICT.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.38, ask=0.39, bid_size=100.0, ask_size=100.0),
        book_dn=BookTop(bid=0.61, ask=0.62, bid_size=100.0, ask_size=100.0),
    )
    strat._windows[ctx.condition_id] = ctx

    # 1. Submit non-crossing Maker bid @ 0.38 -> accepted after 100ms
    t1 = t0 + 60 * _NS_PER_SEC
    strat._execute_actions(
        ctx,
        [PlaceMakerBid(outcome="Up", price=0.38, size=5.0, intent=OrderIntent.BUILD)],
        ts_ns=t1,
    )
    strat._step_shadow_orders(t1 + 200_000_000)
    assert len(strat._shadow_orders) == 1
    cid = next(iter(strat._shadow_orders))
    assert strat._shadow_orders[cid].accepted is True

    # 2. Ask merely touches 0.38 (bid=0.37, ask=0.38) -> must NOT fill under strict_maker_cross!
    ctx.book_up = BookTop(bid=0.37, ask=0.38, bid_size=100.0, ask_size=100.0)
    strat._step_shadow_orders(t1 + 400_000_000)
    assert sm.maker_fills == 0
    assert len(strat._shadow_orders) == 1

    # 3. Now initiate cancel (500ms cancel RTT); during cancel-in-flight, touch at 0.38 SNIPES us!
    strat._execute_actions(
        ctx,
        [CancelOrder(client_order_id=cid, reason="test_cancel")],
        ts_ns=t1 + 500_000_000,
    )
    strat._step_shadow_orders(t1 + 700_000_000)  # 200ms into 500ms cancel RTT
    assert sm.maker_fills == 1
    assert sm.up_shares == pytest.approx(5.0)
    assert strat._shadow_adverse_fills == 1
    store.close()


def test_ops_cli_guardrails_fingerprints_promo_check_and_replay(
    pg_dsn: str, tmp_path: Path,
) -> None:
    """All 4 guardrail CLI subcommands (guardrails/fingerprints/promo-check/replay) work cleanly."""
    from typer.testing import CliRunner

    from poly_mm.cli import app

    runner = CliRunner()

    # 1. `poly-mm ops guardrails --json`
    res_g = runner.invoke(
        app,
        ["ops", "guardrails", "--manifest", str(LIVE_MANIFEST_PATH), "--json"],
    )
    assert res_g.exit_code == 0, res_g.output
    g_data = json.loads(res_g.output)
    assert g_data["ok"] is True
    assert len(g_data["checks"]) == 6

    # 2. `poly-mm ops fingerprints --json` & `poly-mm ops promo-check --json`
    db_path = pg_dsn
    TradeStore(pg_dsn).close()
    res_fp = runner.invoke(
        app,
        [
            "ops",
            "fingerprints",
            "--manifest",
            str(LIVE_MANIFEST_PATH),
            "--db-path",
            db_path,
            "--json",
        ],
    )
    assert res_fp.exit_code == 0, res_fp.output
    fp_rows = json.loads(res_fp.output)
    assert len(fp_rows) == 27

    res_pc = runner.invoke(
        app,
        [
            "ops",
            "promo-check",
            "--manifest",
            str(LIVE_MANIFEST_PATH),
            "--db-path",
            db_path,
            "--json",
        ],
    )
    assert res_pc.exit_code == 0, res_pc.output
    pc_data = json.loads(res_pc.output)
    assert pc_data["ok"] is True

    # 3. `poly-mm ops replay --json` against synthetic 1s market_tape
    import psycopg

    conn = psycopg.connect(db_path)
    ws = 1_765_152_000
    we = ws + 300
    for sec in range(0, 295, 5):
        ts_ms = (ws + sec) * 1000
        spot = 90_000.0 + sec * 1.5
        up_bid = 0.88 if sec >= 60 else 0.55
        up_ask = 0.87 if sec >= 110 else (0.89 if sec >= 60 else 0.56)
        dn_bid = round(1.0 - up_ask, 2)
        dn_ask = round(1.0 - up_bid, 2)
        conn.execute(
            """
            INSERT INTO market_tape (
                ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
                window_start_sec, window_end_sec, t_rel, btc_mid, spot_open,
                up_bid, up_ask, dn_bid, dn_ask
            ) VALUES (to_timestamp(%s / 1000.0), %s, '2026-12-08 00:00:00',
                      'POLY-ALMACH-BTC5M', 'BTC', 5, '0xrpl_win1',
                      %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (ts_ms, ts_ms, ws, we, float(sec), spot, 90_000.0, up_bid, up_ask, dn_bid, dn_ask),
        )
    conn.commit()
    conn.close()

    res_rpl = runner.invoke(
        app,
        [
            "ops",
            "replay",
            "--config",
            str(RESEARCH_DIR / "btc_5m_almach_live.json"),
            "--db-path",
            db_path,
            "--json",
        ],
    )
    assert res_rpl.exit_code == 0, res_rpl.output
    rpl_data = json.loads(res_rpl.output)
    assert rpl_data["windows_total"] == 1
    assert rpl_data["strict_cross"] is True
    assert rpl_data["verdict"] in ("GO", "CAUTION_LOW_SAMPLE", "NO-GO", "NO_TRADES")


def test_promoted_strategy_circuit_breaker_uses_evaluation_epoch_pnl(pg_dsn: str) -> None:
    """Promoting a circuit-broken strategy resets epoch PnL so first live signal can fire."""
    from datetime import UTC, datetime, timedelta

    from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

    store = TradeStore(pg_dsn)

    # Historical pre-promotion loss of -$20.00 (exceeds max_session_loss_usdc=$18.00)
    store.record_window_result(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xold_loss",
        winner="Down",
        resolution_source="twap_close",
        side_traded="Up",
        spot_open=90_000.0,
        spot_close=89_500.0,
        up_shares=22.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=20.0,
        total_fees=0.0,
        payout=0.0,
        net_pnl=-20.0,
        cumulative_pnl=-20.0,
        maker_fills=1,
        taker_fills=0,
        flips=0,
        strategy_id="POLY-ALMACH-BTC5M",
    )
    store.flush(timeout_sec=5.0)

    # Promote after historical loss -> evaluation_epoch_utc is strictly in the future of old_loss
    epoch_utc = (datetime.now(UTC) + timedelta(seconds=2)).isoformat()
    TradeStore.upsert_strategy_risk_state(
        pg_dsn,
        PersistedRiskState(
            strategy_id="POLY-ALMACH-BTC5M",
            tier=RiskTier.SMALL_LOSS,
            allocated_budget_pct=0.06,
            bet_size_mode=BetSizeMode.MIN_FLOOR,
            risk_scale=0.5,
            reason="manual_promote_probation",
            updated_at_utc=epoch_utc,
            demoted_at_utc=None,
            evaluation_epoch_utc=epoch_utc,
            manual_override="PROBATION",
        ),
    )

    p = load_params(RESEARCH_DIR / "btc_5m_almach_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=p,
        store=store,
        strategy_id=StrategyId("POLY-ALMACH-BTC5M"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    assert strat._live_cumulative_pnl == pytest.approx(-20.0)
    assert strat._live_epoch_pnl == pytest.approx(0.0)
    store.close()


# ======================================================================
# 9. Universal Live-Reality Invariants (All Registered Strategies)
# ======================================================================


def test_spot_twap_tracker_never_extrapolates_into_future_intervals() -> None:
    """SpotTwapTracker must return (0, 0) / None for future intervals (pre-registered windows)."""
    from poly_mm.pricing import SpotTwapTracker

    twap = SpotTwapTracker(window_sec=60.0)
    t0_ms = 1_796_700_000_000
    for dt in range(0, 65, 5):
        twap.update(47_200.0, t0_ms + dt * 1000)

    # Query 30 minutes in the future -> MUST NOT extrapolate 47_200.0
    future_end_ms = t0_ms + 1_800_000
    wsum, cov = twap.interval_stats(future_end_ms - 60_000, future_end_ms)
    assert wsum == 0.0
    assert cov == 0.0
    assert twap.twap(end_ms=future_end_ms, window_sec=60.0) is None


def test_all_registered_strategies_live_preregistration_and_rejection_invariants() -> None:
    """Every built-in strategy MUST pass live pre-registration & rejection invariants on CI.

    Prevents:
    1. Locking a 30m-stale spot_open when Polymarket pre-registers future windows early.
    2. Crashing with AttributeError when ShadowPaper rejects a post-only/FAK order.
    """
    from nautilus_trader.model import InstrumentId

    from poly_mm.config import StrategyParams
    from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
    from poly_mm.strategies import default_registry

    ns_per_sec = 1_000_000_000
    registry = default_registry()
    base_sec = 1_796_706_000  # future window start
    early_sec = base_sec - 1800  # registered 30 minutes early

    for spec in registry.list_specs():
        interval = {
            "btc_1h_har_mr": 60,
            "convex_ask495": 15,
            "apex_alpha": 15,
            "multi_horizon_15m": 15,
        }.get(spec.strategy_type, 5)
        params = StrategyParams(
            symbol="BTC",
            interval_mins=interval,
            strategy_type=spec.strategy_type,  # type: ignore[arg-type]
        )
        har = HarMr1hTracker()
        # Seed historical bars up to 30m BEFORE window_start_ns (at stale price 47_200)
        bars = [
            Closed1mBar(
                open_ms=(early_sec - 60 * (60 - i)) * 1000,
                open=47_200.0,
                high=47_220.0,
                low=47_180.0,
                close=47_200.0,
            )
            for i in range(60)
        ]
        har.seed_closed_1m_bars(bars, now_ns=early_sec * ns_per_sec)

        cfg = BuyOnlyMMConfig(
            spot_instrument_id=(
                InstrumentId.from_str("BTCUSDT.BINANCE")
                if spec.requires_binance_feed
                else None  # type: ignore[arg-type]
            ),
            params=params,
            har_mr_tracker=har,
            strategy_id=StrategyId(f"INV-{spec.strategy_type.upper().replace('_', '-')}-01"),
        )
        strat = registry.create_strategy(cfg, mode="paper", strategy_type=spec.strategy_type)
        # Pre-fill shared TWAP tracker with ticks from 30m before window open
        for dt in range(0, 65, 5):
            strat._spot_twap.update(47_200.0, (early_sec + dt) * 1000)

        sm = strat._create_state_machine(
            condition_id=f"0xinv_{spec.strategy_type}",
            window_start_ns=base_sec * ns_per_sec,
            window_end_ns=(base_sec + interval * 60) * ns_per_sec,
        )
        # Invariant A: Future window pre-registered 30m early MUST NEVER lock stale spot_open
        assert getattr(sm, "spot_open", None) is None, (
            f"{spec.strategy_type} locked stale spot_open={getattr(sm, 'spot_open', None)} "
            "30 minutes before window_start_ns!"
        )
        # Invariant B: Every state machine must safely handle ShadowPaper on_order_rejected
        assert hasattr(sm, "on_order_rejected") and callable(sm.on_order_rejected), (
            f"{spec.strategy_type} state machine {type(sm).__name__} missing on_order_rejected()"
        )
        sm.on_order_rejected(
            client_order_id="INV-REJ-1",
            reason="shadow_post_only_crossed",
            ts_ns=base_sec * ns_per_sec,
        )


def test_settlement_overrides_corrupted_spot_open_when_terminal_clob_contradicts() -> None:
    """If internal spot_open contradicts an unambiguous 0.98/0.02 terminal CLOB, CLOB wins."""
    from nautilus_trader.model import InstrumentId

    from poly_mm.state_machine import BookTop
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_paper.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-SETTLE-01"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    start_ns = 1_796_706_000 * 1_000_000_000
    end_ns = start_ns + 300 * 1_000_000_000
    sm = strat._create_state_machine(
        condition_id="0xconflict",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    # Simulate corrupted stale spot_open=47_200 while real close=47_433 (twap says Up)
    # yet Polymarket terminal CLOB resolved Down (dn_bid=0.98, up_bid=0.02)
    sm.spot_open = 47_200.0
    strat._last_spot_mid = 47_433.0
    ctx = _WindowContext(
        condition_id="0xconflict",
        up_instrument_id=InstrumentId.from_str("0xconflict-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xconflict-dn.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.02, ask=0.03, bid_size=100.0, ask_size=100.0),
        book_dn=BookTop(bid=0.98, ask=0.99, bid_size=100.0, ask_size=100.0),
    )
    winner, source, _, _ = strat._resolve_window_winner(ctx)
    assert winner == "Down"
    assert source == "book_bid_override"


def test_production_runtime_dedupes_market_tape_one_binance_recorder_per_market() -> None:
    """Each (symbol, interval_mins) must have exactly 1 market_tape recorder with Binance spot."""
    from poly_mm.service import build_multi_strategy_runtime

    manifest = load_service_manifest(LIVE_MANIFEST_PATH)
    rt = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        recorders_by_market: dict[tuple[str, int], list[tuple[str, bool, int]]] = {}
        for slot in rt.slots:
            if slot.params.record_market_tape:
                key = (slot.params.symbol.upper(), int(slot.params.interval_mins))
                recorders_by_market.setdefault(key, []).append(
                    (
                        str(slot.strategy_id),
                        bool(slot.strategy.use_binance_feed),
                        int(slot.params.record_market_tape_interval_ms),
                    )
                )
        # Tape recording policy (2026-12-12): BTC 1h/4h HAR configs no longer
        # record (history is sourced from PendulumFlow archive instead);
        # remaining recorders must still be unique per market.
        assert set(recorders_by_market) == {
            ("BTC", 5),
            ("BTC", 15),
            ("ETH", 5),
            ("ETH", 15),
        }
        for market, recs in recorders_by_market.items():
            assert len(recs) == 1, f"Duplicate market_tape recorders for {market}: {recs}"
            sid, has_binance, _ = recs[0]
            assert has_binance is True, f"Recorder {sid} for {market} lacks Binance spot feed!"
    finally:
        del rt


def test_anti_fake_paper_data_blocks_frozen_book_tiebreak_and_spot_open_drift(
    tmp_path: Path,
) -> None:
    """Engine-level anti-fake-paper invariants:

    1. Frozen 0.50/0.51 WS outage book MUST resolve as ``unresolved`` (zero fake ``book_mid``
       Up wins!) and ShadowPaper MUST void unresolved PnL (0W/0L, $0.00) instead of faking PnL.
    2. ShadowPaper MUST reject both Taker FAK and Maker fills on stale (>15s) or frozen 50/50
       (>45s) Polymarket WS books.
    3. Independent ``canonical_spot_open`` drift guard MUST override a corrupted strategy
       ``spot_open`` (>25 bps drift) at settlement.
    """
    from nautilus_trader.model import InstrumentId

    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
    from poly_mm.state_machine import BookTop, OrderIntent, PlaceMakerBid, PlaceTakerBuy
    from poly_mm.strategy import _WindowContext

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_paper.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-ANTIFAKE-01"),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(
        cfg,
        maker_latency_ms=100,
        taker_latency_ms=200,
        use_binance_feed=False,
    )
    start_ns = 1_796_706_000 * _NS_PER_SEC
    end_ns = start_ns + 300 * _NS_PER_SEC

    # 1. Frozen 0.50/0.51 book MUST return (None, "unresolved") -> zero fake book_mid wins!
    sm_frozen = shadow._create_state_machine(
        condition_id="0xfrozen5050",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    ctx_frozen = _WindowContext(
        condition_id="0xfrozen5050",
        up_instrument_id=InstrumentId.from_str("0xfrozen5050-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xfrozen5050-dn.POLYMARKET"),
        sm=sm_frozen,
        book_up=BookTop(bid=0.50, ask=0.51, bid_size=100.0, ask_size=100.0),
        book_dn=BookTop(bid=0.50, ask=0.51, bid_size=100.0, ask_size=100.0),
    )
    assert shadow._resolve_window_winner(ctx_frozen) == (None, "unresolved", None, None)
    # Even if a trade occurred before outage, unresolved settlement MUST void (0W/0L, $0 PnL)
    sm_frozen.up_shares = 5.0
    shadow._shadow_window_cost["0xfrozen5050"] = 2.60
    shadow._settle_window(ctx_frozen, end_ns + _NS_PER_SEC)
    assert shadow._live_wins == 0
    assert shadow._live_losses == 0
    assert shadow._live_cumulative_pnl == pytest.approx(0.0)

    # 2. ShadowPaper MUST reject Taker FAK & Maker orders when WS quotes are stale (>15s)
    sm_stale = shadow._create_state_machine(
        condition_id="0xstalews",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    t_quote = start_ns + 30 * _NS_PER_SEC
    ctx_stale = _WindowContext(
        condition_id="0xstalews",
        up_instrument_id=InstrumentId.from_str("0xstalews-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xstalews-dn.POLYMARKET"),
        sm=sm_stale,
        book_up=BookTop(bid=0.50, ask=0.51, bid_size=100.0, ask_size=100.0),
        book_dn=BookTop(bid=0.49, ask=0.50, bid_size=100.0, ask_size=100.0),
        last_poly_quote_ns=t_quote,
        last_poly_price_change_ns=t_quote,
    )
    shadow._windows["0xstalews"] = ctx_stale
    t_stale = t_quote + 20 * _NS_PER_SEC  # 20s without any Polymarket WS quote
    shadow._execute_actions(
        ctx_stale,
        [PlaceTakerBuy("Up", 5.0, 0.55, OrderIntent.BUILD)],
        t_stale,
    )
    shadow._step_shadow_orders(t_stale + 500_000_000)
    assert sm_stale.up_shares == 0.0
    assert shadow._shadow_stale_book_rejects == 1

    # Also test frozen 50/50 book (quotes keep arriving, but price static for 50s)
    ctx_stale.last_poly_quote_ns = t_quote + 50 * _NS_PER_SEC
    shadow._execute_actions(
        ctx_stale,
        [PlaceMakerBid("Up", 0.50, 5.0, OrderIntent.BUILD)],
        t_quote + 50 * _NS_PER_SEC,
    )
    shadow._step_shadow_orders(t_quote + 50 * _NS_PER_SEC + 200_000_000)
    assert sm_stale.active_order is None
    assert shadow._shadow_stale_book_rejects == 2

    # 3. Independent canonical_spot_open drift guard overrides corrupted sm.spot_open (>25bps)
    shadow_bin = ShadowPaperBuyOnlyMMStrategy(cfg, use_binance_feed=True)
    sm_drift = shadow_bin._create_state_machine(
        condition_id="0xdrift",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    sm_drift.spot_open = 47_200.0  # corrupted 30m-stale spot_open
    shadow_bin._last_spot_mid = 47_433.0  # true close
    ctx_drift = _WindowContext(
        condition_id="0xdrift",
        up_instrument_id=InstrumentId.from_str("0xdrift-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xdrift-dn.POLYMARKET"),
        sm=sm_drift,
        canonical_spot_open=47_510.0,  # true open -> close 47_433 < 47_510 => Down!
    )
    winner, source, used_open, used_close = shadow_bin._resolve_window_winner(ctx_drift)
    assert winner == "Down"
    assert source == "twap_close"
    assert used_open == pytest.approx(47_510.0)
    assert used_close == pytest.approx(47_433.0)


def test_regime_mm_evaluate_regime_caches_bars_within_minute() -> None:
    """RegimeAdaptiveMM.evaluate_regime must cache _causal_bars within the same minute/version."""
    from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
    from poly_mm.regime_mm import RegimeAdaptiveMMParams, RegimeAdaptiveMMStateMachine

    tracker = HarMr1hTracker()
    base_sec = 1_796_706_000
    bars = [
        Closed1mBar(
            open_ms=(base_sec - 60 * (90 - i)) * 1000,
            open=47_200.0 + i,
            high=47_220.0 + i,
            low=47_180.0 + i,
            close=47_205.0 + i,
        )
        for i in range(90)
    ]
    tracker.seed_closed_1m_bars(bars, now_ns=base_sec * _NS_PER_SEC)

    calls = 0
    orig_causal = tracker._causal_bars

    def _counting_causal(ts_ns: int) -> list[Closed1mBar]:
        nonlocal calls
        calls += 1
        return orig_causal(ts_ns)

    tracker._causal_bars = _counting_causal  # type: ignore[method-assign]
    sm = RegimeAdaptiveMMStateMachine(
        condition_id="0xcache",
        window_start_ns=base_sec * _NS_PER_SEC,
        window_end_ns=(base_sec + 300) * _NS_PER_SEC,
        params=RegimeAdaptiveMMParams(),
        tracker=tracker,
    )
    # 20 calls inside the same minute must invoke _causal_bars only ONCE
    for i in range(20):
        sm.evaluate_regime(base_sec * _NS_PER_SEC + i * 1_000_000_000)
    assert calls == 1
    # Advancing to the next minute triggers a fresh causal bar read
    sm.evaluate_regime((base_sec + 65) * _NS_PER_SEC)
    assert calls == 2


def test_event_loop_lag_circuit_breaker_blocks_stale_live_builds() -> None:
    """When LiveClock queue lag exceeds 3000ms, BUILD orders must be blocked."""
    from nautilus_trader.model import InstrumentId

    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-LAG-01"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    strat._is_live_clock = lambda: True  # type: ignore[method-assign]
    start_ns = 1_796_706_000 * _NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id="0xlag",
        window_start_ns=start_ns,
        window_end_ns=start_ns + 300 * _NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xlag",
        up_instrument_id=InstrumentId.from_str("0xlag-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xlag-dn.POLYMARKET"),
        sm=sm,
    )
    # Stale spot queue lag (4.5s) -> MUST block BUILD
    strat._last_spot_lag_ms = 4500.0
    ctx.last_poly_lag_ms = 50.0
    assert strat._check_build_circuit_breakers(ctx, 2.50) is False
    assert sm.blocked_by_reason.get("event_loop_lag", 0) == 1

    # Fresh spot + stale Polymarket queue lag (3.5s) -> MUST block BUILD
    strat._last_spot_lag_ms = 80.0
    ctx.last_poly_lag_ms = 3500.0
    assert strat._check_build_circuit_breakers(ctx, 2.50) is False
    assert sm.blocked_by_reason.get("event_loop_lag", 0) == 2

    # Fresh both (<3s) -> allowed (no event_loop_lag block)
    strat._last_spot_lag_ms = 80.0
    ctx.last_poly_lag_ms = 120.0
    assert strat._check_build_circuit_breakers(ctx, 2.50) is True


def test_on_position_closed_reconciles_corrupted_live_window_settlement(
    pg_dsn: str,
) -> None:
    """Official on-chain PositionClosed must overwrite wrong preliminary twap_close PnL."""
    from types import SimpleNamespace

    from nautilus_trader.model import InstrumentId

    from poly_mm.storage import TradeStore
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

    store = TradeStore(pg_dsn)
    sid = "POLY-LIVE-RGMM5M"
    cid = "0x0154692fdeadbeef"
    # Record a preliminary mis-settled win (+127.27 on 130 Down shares bought at $0.02)
    store.record_window_result(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id=cid,
        winner="Down",
        resolution_source="twap_close",
        side_traded="Down",
        spot_open=47_533.8,
        spot_close=47_516.2,
        up_shares=0.0,
        dn_shares=130.0,
        merged_shares=0.0,
        total_cost=2.7274,
        total_fees=0.0,
        payout=130.0,
        net_pnl=127.2726,
        cumulative_pnl=127.2726,
        maker_fills=0,
        taker_fills=1,
        flips=0,
        strategy_id=sid,
    )
    # Plus a subsequent real loss so we verify cumulative_pnl cascade
    store.record_window_result(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xsubsequent",
        winner="Up",
        resolution_source="twap_close",
        side_traded="Down",
        spot_open=47_550.0,
        spot_close=47_600.0,
        up_shares=0.0,
        dn_shares=5.0,
        merged_shares=0.0,
        total_cost=2.50,
        total_fees=0.0,
        payout=0.0,
        net_pnl=-2.50,
        cumulative_pnl=124.7726,
        maker_fills=0,
        taker_fills=1,
        flips=0,
        strategy_id=sid,
    )
    store.flush(timeout_sec=5.0)

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        store=store,
        strategy_id=StrategyId(sid),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    assert strat._live_wins == 1
    assert strat._live_losses == 1
    assert strat._live_cumulative_pnl == pytest.approx(124.7726)

    dn_inst = InstrumentId.from_str(f"{cid}-831731.POLYMARKET")
    # Simulate post-pruning state: removed from _inst_to_window, retained in _settled_inst_map
    strat._settled_inst_map[dn_inst] = (cid, "Down")
    strat._pending_redeem_usdc[cid] = (130.0, 0.0)

    # Nautilus emits official contract-expiration PositionClosed at 0.0000 (Down LOST -> Up WON)
    fake_event = SimpleNamespace(
        closing_order_id=None,
        avg_px_close=0.0,
        instrument_id=dn_inst,
    )
    strat.on_position_closed(fake_event)  # type: ignore[arg-type]

    assert strat._live_wins == 0
    assert strat._live_losses == 2
    assert strat._live_cumulative_pnl == pytest.approx(-5.2274, abs=1e-4)
    assert cid not in strat._pending_redeem_usdc

    w, lo, db_pnl = TradeStore.query_target_stats(
        pg_dsn,
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        strategy_id=sid,
    )
    assert (w, lo) == (0, 2)
    assert db_pnl == pytest.approx(-5.2274, abs=1e-4)
    store.close()


def test_live_taker_refuses_visible_dust_ask() -> None:
    """A live BUY whose ask is already under 0.40 must not be submitted."""
    from poly_mm.state_machine import PlaceTakerBuy
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-DUST-01"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    start_ns = 1_796_706_000 * _NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id="0xdust",
        window_start_ns=start_ns,
        window_end_ns=start_ns + 300 * _NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xdust",
        up_instrument_id=InstrumentId.from_str("0xdust-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xdust-dn.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.01, ask=0.02, bid_size=500.0, ask_size=500.0),
        book_dn=BookTop(bid=0.97, ask=0.99, bid_size=10.0, ask_size=10.0),
    )
    action = PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.55, intent=OrderIntent.BUILD)
    assert strat._live_taker_blocked_by_dust_ask(ctx, action) is True
    assert sm.blocked_by_reason.get("dust_ask") == 1

    ctx.book_up = BookTop(bid=0.50, ask=0.40, bid_size=10.0, ask_size=10.0)
    assert strat._live_taker_blocked_by_dust_ask(ctx, action) is False
    ctx.book_up = None
    assert strat._live_taker_blocked_by_dust_ask(ctx, action) is False


def test_shadow_twap_settlement_is_provisional_until_contract_close() -> None:
    """Shadow paper books TWAP off the decision counters and keeps contract grades on them."""
    from poly_mm.config import StrategyParams

    p = StrategyParams(symbol="BTC", interval_mins=5, twap_window_sec=0)
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-PROV-01"),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(cfg, use_binance_feed=True)
    start_ns = 1_796_706_000 * _NS_PER_SEC
    end_ns = start_ns + 300 * _NS_PER_SEC

    def _ctx(cid: str, *, winner: str | None = None) -> _WindowContext:
        sm = shadow._create_state_machine(
            condition_id=cid,
            window_start_ns=start_ns,
            window_end_ns=end_ns,
        )
        sm.spot_open = 100.0
        sm.up_shares = 5.0
        sm.taker_fills = 1
        return _WindowContext(
            condition_id=cid,
            up_instrument_id=InstrumentId.from_str(f"{cid}-up.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str(f"{cid}-dn.POLYMARKET"),
            sm=sm,
            book_up=BookTop(bid=0.55, ask=0.57, bid_size=20.0, ask_size=20.0),
            book_dn=BookTop(bid=0.43, ask=0.45, bid_size=20.0, ask_size=20.0),
            resolved_winner=winner,  # type: ignore[arg-type]
        )

    shadow._last_spot_mid = 110.0
    twap_ctx = _ctx("0xtwap")
    shadow._shadow_window_cost["0xtwap"] = 2.5
    shadow._settle_window(twap_ctx, end_ns)
    assert shadow._live_wins == 0
    assert shadow._live_cumulative_pnl == pytest.approx(0.0)
    assert shadow._shadow_volume_usdc == pytest.approx(0.0)
    assert shadow._provisional_wins == 1
    assert shadow._provisional_losses == 0
    assert shadow._provisional_pnl == pytest.approx(2.5)
    assert shadow._provisional_volume_usdc == pytest.approx(2.5)

    confirmed = _ctx("0xclose", winner="Up")
    shadow._shadow_window_cost["0xclose"] = 2.5
    shadow._settle_window(confirmed, end_ns)
    assert shadow._live_wins == 1
    assert shadow._live_cumulative_pnl == pytest.approx(2.5)
    assert shadow._shadow_volume_usdc == pytest.approx(2.5)
    assert shadow._provisional_wins == 1
    assert shadow._provisional_pnl == pytest.approx(2.5)


def test_on_instrument_close_moves_paper_twap_into_confirmed_counters(pg_dsn: str) -> None:
    """A later contract close rewrites a paper TWAP win into the confirmed loss."""
    from nautilus_trader.model import InstrumentClose, InstrumentCloseType, Price

    from poly_mm.storage import TradeStore

    store = TradeStore(pg_dsn)
    sid = "POLY-PAPER-RECON-5M"
    cid = "0xpaperreconcile"
    store.record_window_result(
        mode="PAPER",
        symbol="BTC",
        interval_mins=5,
        condition_id=cid,
        winner="Down",
        resolution_source="twap_close",
        side_traded="Down",
        spot_open=100.0,
        spot_close=99.0,
        up_shares=0.0,
        dn_shares=5.0,
        merged_shares=0.0,
        total_cost=2.5,
        total_fees=0.0,
        payout=5.0,
        net_pnl=2.5,
        cumulative_pnl=2.5,
        maker_fills=0,
        taker_fills=1,
        flips=0,
        strategy_id=sid,
    )
    store.flush(timeout_sec=5.0)
    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        store=store,
        strategy_id=StrategyId(sid),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(cfg, use_binance_feed=True)
    assert shadow._live_wins == 0
    assert shadow._provisional_wins == 1
    assert shadow._provisional_pnl == pytest.approx(2.5)
    assert shadow._provisional_volume_usdc == pytest.approx(2.5)
    assert shadow._shadow_volume_usdc == pytest.approx(0.0)

    dn_inst = InstrumentId.from_str(f"{cid}-831731.POLYMARKET")
    shadow._settled_inst_map[dn_inst] = (cid, "Down")
    shadow.on_instrument_close(
        InstrumentClose(
            instrument_id=dn_inst,
            close_price=Price.from_str("0.00"),
            close_type=InstrumentCloseType.SETTLEMENT,
            ts_event=1,
            ts_init=1,
        )
    )
    assert shadow._provisional_wins == 0
    assert shadow._provisional_losses == 0
    assert shadow._provisional_pnl == pytest.approx(0.0)
    assert shadow._provisional_volume_usdc == pytest.approx(0.0)
    assert shadow._live_wins == 0
    assert shadow._live_losses == 1
    assert shadow._live_cumulative_pnl == pytest.approx(-2.5)
    assert shadow._shadow_volume_usdc == pytest.approx(2.5)

    confirmed = TradeStore.query_target_stats(
        pg_dsn,
        mode="PAPER",
        symbol="BTC",
        interval_mins=5,
        strategy_id=sid,
        exclude_provisional=True,
    )
    provisional = TradeStore.query_target_stats(
        pg_dsn,
        mode="PAPER",
        symbol="BTC",
        interval_mins=5,
        strategy_id=sid,
        only_provisional=True,
    )
    assert confirmed[0:2] == (0, 1)
    assert confirmed[2] == pytest.approx(-2.5)
    assert provisional == (0, 0, 0.0)
    store.close()


def test_wall_clock_feed_silence_blocks_live_builds() -> None:
    """Wall-clock feed silence MUST block BUILD even if the last recorded lag was small."""
    import time

    from nautilus_trader.model import InstrumentId

    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-SIL-01"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=True)
    strat._is_live_clock = lambda: True  # type: ignore[method-assign]
    start_ns = 1_796_706_000 * _NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id="0xsilence",
        window_start_ns=start_ns,
        window_end_ns=start_ns + 300 * _NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xsilence",
        up_instrument_id=InstrumentId.from_str("0xsilence-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xsilence-dn.POLYMARKET"),
        sm=sm,
    )
    now_wall = time.time_ns()
    strat._last_spot_lag_ms = 25.0
    ctx.last_poly_lag_ms = 25.0
    # Spot WS went silent for 5s while last_spot_lag_ms stayed at 25ms -> MUST block
    strat._last_spot_wall_ns = now_wall - 5 * _NS_PER_SEC
    ctx.last_poly_wall_ns = now_wall - 200_000_000
    assert strat._check_build_circuit_breakers(ctx, 2.50) is False
    assert sm.blocked_by_reason.get("event_loop_lag", 0) == 1

    # Fresh spot + silent Polymarket WS for 12s -> MUST block
    strat._last_spot_wall_ns = now_wall - 200_000_000
    ctx.last_poly_wall_ns = now_wall - 12 * _NS_PER_SEC
    assert strat._check_build_circuit_breakers(ctx, 2.50) is False
    assert sm.blocked_by_reason.get("event_loop_lag", 0) == 2

    # Both fresh -> allowed
    strat._last_spot_wall_ns = now_wall - 100_000_000
    ctx.last_poly_wall_ns = now_wall - 500_000_000
    assert strat._check_build_circuit_breakers(ctx, 2.50) is True


def test_shadow_paper_taker_waits_for_fresh_poly_quote_and_rejects_repriced_book() -> None:
    """Shadow taker with fresh-quote guard must not fill on stale pre-submit ask."""
    from nautilus_trader.model import InstrumentId

    from poly_mm.state_machine import PlaceTakerBuy
    from poly_mm.strategy import _WindowContext

    p = load_params(RESEARCH_DIR / "btc_5m_regime_mm_paper.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=p,
        strategy_id=StrategyId("INV-SHDW-FRESH"),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(
        cfg,
        taker_latency_ms=400,
        use_binance_feed=True,
        require_fresh_poly_quote_for_taker=True,
        taker_fresh_quote_timeout_ms=1500,
    )
    start_ns = 1_796_706_000 * _NS_PER_SEC
    sm = shadow._create_state_machine(
        condition_id="0xfresh",
        window_start_ns=start_ns,
        window_end_ns=start_ns + 300 * _NS_PER_SEC,
    )
    t0 = start_ns + 30 * _NS_PER_SEC
    ctx = _WindowContext(
        condition_id="0xfresh",
        up_instrument_id=InstrumentId.from_str("0xfresh-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xfresh-dn.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.53, ask=0.54, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.46, ask=0.47, bid_size=50.0, ask_size=50.0),
        last_poly_quote_ns=t0,
        last_poly_price_change_ns=t0,
    )
    shadow._windows["0xfresh"] = ctx

    action = PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.56, intent=OrderIntent.BUILD)
    shadow._execute_actions(ctx, [action], t0)
    assert len(shadow._shadow_orders) == 1

    # At +450ms (past 400ms latency), book has NOT pushed a new quote yet -> MUST NOT fill
    shadow._step_shadow_orders(t0 + 450_000_000)
    assert len(shadow._shadow_orders) == 1
    assert sm.taker_fills == 0

    # At +600ms, real Polymarket WS pushes repriced ask 0.61 (> limit 0.56) -> MUST reject as FAK!
    ctx.book_up = BookTop(bid=0.60, ask=0.61, bid_size=50.0, ask_size=50.0)
    ctx.last_poly_quote_ns = t0 + 600_000_000
    shadow._step_shadow_orders(t0 + 600_000_000)
    assert len(shadow._shadow_orders) == 0
    assert sm.taker_fills == 0
    assert shadow._shadow_fak_rejects == 1




