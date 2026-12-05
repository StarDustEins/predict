"""Integration tests for MA bounce/hybrid strategies, chop filter, configs, and paper lifecycle."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from predict.strategies.reactive_inplay import MASnapshot, MASystemConfig
from scripts.reactive_framework import (
    HybridMAStrategy,
    Input,
    MABounceStrategy,
    V37Strategy,
    build_strategy,
    encode_extra,
)
from scripts.reactive_paper_service import (
    ActiveWindow,
    MarketFeedState,
    OrderbookLadder,
    ReactivePaperService,
    _init_db,
)
from scripts.reactive_platform import StrategySpec, load_strategies

ROOT = Path(__file__).resolve().parents[1]


def _make_input(**overrides: object) -> Input:
    data: dict[str, object] = dict(
        ts=2_000.0,
        symbol="ETH",
        horizon_min=15,
        slug="eth-updown-15m-1",
        secs_left=300.0,
        in_entry_window=True,
        p_entry=0.55,
        p_model_raw=0.55,
        taker_mm=0.52,
        taker_p=0.55,
        yes_bid=0.51,
        yes_ask=0.52,
        no_bid=0.47,
        no_ask=0.48,
        ret3_bps=1.0,
        slope_5s=0.1,
        fee_rate=0.01,
        hour_utc=14,
        taker_entries=0,
        taker_stopped=False,
        last_close_ts=0.0,
        pending_taker=False,
        open_taker_side=None,
        open_taker_cost=0.0,
        open_taker_held_s=0.0,
        taker_net_bid=None,
        pending_maker=False,
        open_maker_side=None,
        open_maker_cost=0.0,
        open_maker_held_s=0.0,
        maker_net_bid=None,
        maker_fills=0,
        maker_last_side=None,
        maker_last_px=None,
        last_maker_ts=0.0,
        maker_cooldown=15.0,
        dp_up=0.01,
        ob_up=0.15,
        dp_down=0.01,
        ob_down=0.15,
        extra={},
    )
    data.update(overrides)
    return Input(**data)  # type: ignore[arg-type]


def _ma_extra(
    *,
    spot: float = 3010.0,
    atr: float = 2.0,
    ma_levels: dict[str, float] | None = None,
    is_chop: bool = False,
    bounce_side: str | None = None,
    bounce_kind: str | None = None,
    bounce_strength: float = 0.0,
    touched_name: str | None = None,
    touched_value: float | None = None,
    **more: object,
) -> dict[str, object]:
    snap = MASnapshot(
        spot=spot,
        atr_1m=atr,
        ma_levels=ma_levels if ma_levels is not None else {"ema50_5m": 3005.0, "ema20_15m": 3000.0},
        trend_regime=(
            "up" if bounce_side == "UP" else ("down" if bounce_side == "DOWN" else "neutral")
        ),
        ribbon_spread_atr=0.25 if is_chop else 1.5,
        cross_count_recent=5 if is_chop else 0,
        nearest_ma_name=touched_name or "ema50_5m",
        nearest_ma_value=touched_value or 3005.0,
        nearest_ma_dist_atr=0.1,
        is_chop=is_chop,
        chop_score=0.80 if is_chop else 0.15,
        chop_reasons=("ma_whipsaw", "ribbon_compressed") if is_chop else (),
        bounce_side=bounce_side,  # type: ignore[arg-type]
        bounce_kind=bounce_kind,  # type: ignore[arg-type]
        bounce_strength=bounce_strength,
        touched_ma_name=touched_name,
        touched_ma_value=touched_value,
        prior_excursion_atr=2.8 if bounce_side else 0.0,
        rejection_score=0.72 if bounce_side else 0.0,
        target_ma_name=None,
        target_dist_atr=None,
        invalidation_breach_atr=0.0,
    )
    payload: dict[str, object] = dict(snap.to_extra_dict())
    payload.update(more)
    return payload


class TestV37ChopFilter(unittest.TestCase):
    def test_v37_default_backward_compatible_ignores_chop(self) -> None:
        spec = StrategySpec("eth-15m", "ETH", 15, p_model_min=0.62, max_ev=0.05)
        strat = build_strategy(spec)
        self.assertIsInstance(strat, V37Strategy)
        tick = _make_input(
            taker_p=0.65,
            p_entry=0.65,
            p_model_raw=0.65,
            yes_ask=0.61,
            no_ask=0.40,
            extra=_ma_extra(is_chop=True),
        )
        out = strat.decide(tick)
        self.assertIsNotNone(out.taker)
        assert out.taker is not None
        self.assertEqual(out.taker.side, "UP")
        self.assertNotIn("ma_chop_blocked", out.extra)

    def test_v37_opt_in_chop_filter_blocks_entry_but_allows_exit(self) -> None:
        spec = StrategySpec(
            "eth-15m",
            "ETH",
            15,
            maker=True,
            p_model_min=0.62,
            max_ev=0.05,
            extra={"ma_chop_filter": True},
        )
        strat = build_strategy(spec)
        tick_entry = _make_input(
            taker_p=0.65,
            p_entry=0.65,
            p_model_raw=0.65,
            yes_bid=0.58,
            yes_ask=0.61,
            no_bid=0.38,
            no_ask=0.40,
            extra=_ma_extra(is_chop=True),
        )
        out = strat.decide(tick_entry)
        self.assertIsNone(out.taker)
        self.assertIsNone(out.maker)
        self.assertTrue(out.extra.get("ma_chop_blocked"))

        # Open position exit must NOT be blocked by chop
        tick_exit = _make_input(
            open_taker_side="UP",
            open_taker_cost=0.50,
            open_taker_held_s=60.0,
            taker_net_bid=0.65,
            p_model_raw=0.60,
            extra=_ma_extra(is_chop=True),
        )
        out_exit = strat.decide(tick_exit)
        self.assertIsNotNone(out_exit.exit_taker)
        assert out_exit.exit_taker is not None
        self.assertEqual(out_exit.exit_taker.reason, "止盈")


class TestMABounceStrategy(unittest.TestCase):
    def test_support_pullback_up_and_resistance_touch_down(self) -> None:
        spec = StrategySpec("eth-15m-ma", "ETH", 15, kind="ma_bounce", max_taker_entries=1)
        strat = build_strategy(spec)
        self.assertIsInstance(strat, MABounceStrategy)

        # UP support pullback
        tick_up = _make_input(
            taker_p=0.54,
            taker_mm=0.52,
            yes_ask=0.52,
            no_ask=0.49,
            extra=_ma_extra(
                bounce_side="UP",
                bounce_kind="support_pullback",
                bounce_strength=0.68,
                touched_name="ema50_5m",
                touched_value=3005.0,
            ),
        )
        out_up = strat.decide(tick_up)
        self.assertIsNotNone(out_up.taker)
        assert out_up.taker is not None
        self.assertEqual(out_up.taker.side, "UP")
        self.assertEqual(out_up.taker.extra["entry_source"], "ma_bounce")
        self.assertEqual(out_up.taker.extra["ma_touched_name"], "ema50_5m")
        self.assertAlmostEqual(out_up.taker.extra["ma_touched_value"], 3005.0)
        self.assertEqual(out_up.taker.extra["ma_bounce_kind"], "support_pullback")
        self.assertEqual(out_up.taker.extra["note"], "均线回踩(ema50_5m)")
        # JSON-safe telemetry
        encoded = encode_extra(out_up.extra)
        assert encoded is not None
        json.loads(encoded)

        # DOWN resistance touch
        tick_dn = _make_input(
            taker_p=0.46,  # p_down = 0.54
            taker_mm=0.48,
            yes_ask=0.49,
            no_ask=0.52,
            extra=_ma_extra(
                bounce_side="DOWN",
                bounce_kind="resistance_touch",
                bounce_strength=0.62,
                touched_name="ema20_15m",
                touched_value=3020.0,
            ),
        )
        out_dn = strat.decide(tick_dn)
        self.assertIsNotNone(out_dn.taker)
        assert out_dn.taker is not None
        self.assertEqual(out_dn.taker.side, "DOWN")
        self.assertEqual(out_dn.taker.extra["entry_source"], "ma_bounce")
        self.assertEqual(out_dn.taker.extra["note"], "均线触顶(ema20_15m)")

    def test_chop_blackout_secs_left_and_guards_reject_entries(self) -> None:
        spec = StrategySpec("eth-15m-ma", "ETH", 15, kind="ma_bounce", max_taker_entries=1)
        strat = build_strategy(spec)
        base_ma = _ma_extra(
            bounce_side="UP",
            bounce_kind="support_pullback",
            bounce_strength=0.65,
            touched_name="ema50_5m",
            touched_value=3005.0,
        )

        # Chop blocks entry
        out_chop = strat.decide(_make_input(extra={**base_ma, "ma_is_chop": True}))
        self.assertIsNone(out_chop.taker)
        self.assertTrue(out_chop.extra.get("ma_chop_blocked"))

        # Blackout UTC hour 2 halts
        out_blk = strat.decide(_make_input(hour_utc=2, extra=base_ma))
        self.assertTrue(out_blk.halt)
        self.assertIsNone(out_blk.taker)

        # secs_left < 90s on 15m blocked
        self.assertIsNone(strat.decide(_make_input(secs_left=85.0, extra=base_ma)).taker)

        # Ask outside [0.25, 0.75] blocked
        self.assertIsNone(
            strat.decide(_make_input(yes_ask=0.22, taker_p=0.50, extra=base_ma)).taker
        )
        self.assertIsNone(
            strat.decide(_make_input(yes_ask=0.78, taker_p=0.82, extra=base_ma)).taker
        )

        # p_side < 0.45 blocked
        self.assertIsNone(
            strat.decide(_make_input(taker_p=0.42, yes_ask=0.40, extra=base_ma)).taker
        )

        # EV < -0.02 blocked
        self.assertIsNone(
            strat.decide(_make_input(taker_p=0.46, yes_ask=0.52, extra=base_ma)).taker
        )

        # Weak bounce strength blocked
        self.assertIsNone(
            strat.decide(_make_input(extra={**base_ma, "ma_bounce_strength": 0.20})).taker
        )

    def test_swing_exits_symbol_fee_aware_tp_and_hold_mode(self) -> None:
        # ETH default TP = +8c; BTC default TP = +10c
        eth_strat = build_strategy(StrategySpec("eth-15m-ma", "ETH", 15, kind="ma_bounce"))
        btc_strat = build_strategy(StrategySpec("btc-15m-ma", "BTC", 15, kind="ma_bounce"))

        # At +8.5c profit, ETH triggers 均线波段止盈 while BTC keeps holding (target +10c)
        open_extra = _ma_extra(
            spot=3010.0,
            atr=2.0,
            ma_levels={"ema50_5m": 3005.0},
            open_taker_entry_ma=3005.0,
            open_taker_peak_net_bid=0.585,
        )
        eth_tp = eth_strat.decide(
            _make_input(
                symbol="ETH",
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=20.0,
                taker_net_bid=0.585,
                extra=open_extra,
            )
        )
        self.assertIsNotNone(eth_tp.exit_taker)
        assert eth_tp.exit_taker is not None
        self.assertEqual(eth_tp.exit_taker.reason, "均线波段止盈")

        btc_hold = btc_strat.decide(
            _make_input(
                symbol="BTC",
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=20.0,
                taker_net_bid=0.585,
                extra=open_extra,
            )
        )
        self.assertIsNone(btc_hold.exit_taker)

        btc_tp = btc_strat.decide(
            _make_input(
                symbol="BTC",
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=20.0,
                taker_net_bid=0.605,
                extra=open_extra,
            )
        )
        self.assertIsNotNone(btc_tp.exit_taker)
        assert btc_tp.exit_taker is not None
        self.assertEqual(btc_tp.exit_taker.reason, "均线波段止盈")

        # Trailing TP (peak +8.5c, current +4.5c -> 4c drawdown >= 3.5c)
        btc_trail = btc_strat.decide(
            _make_input(
                symbol="BTC",
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=25.0,
                taker_net_bid=0.545,
                extra={**open_extra, "open_taker_peak_net_bid": 0.585},
            )
        )
        self.assertIsNotNone(btc_trail.exit_taker)
        assert btc_trail.exit_taker is not None
        self.assertEqual(btc_trail.exit_taker.reason, "均线移动止盈")

        # Opposing MA TP (overhead ema20_15m at 3010.3 while +5.5c in profit)
        opp_extra = _ma_extra(
            spot=3010.0,
            atr=2.0,
            ma_levels={"ema50_5m": 3005.0, "ema20_15m": 3010.3},
            open_taker_entry_ma=3005.0,
        )
        btc_opp = btc_strat.decide(
            _make_input(
                symbol="BTC",
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=25.0,
                taker_net_bid=0.555,
                extra=opp_extra,
            )
        )
        self.assertIsNotNone(btc_opp.exit_taker)
        assert btc_opp.exit_taker is not None
        self.assertEqual(btc_opp.exit_taker.reason, "均线遇阻止盈")

        # MA-break SL on 15m (spot=3003.0 breaks 1.0 ATR below entry_ma=3005.0)
        sl_extra = _ma_extra(
            spot=3003.0,
            atr=2.0,
            ma_levels={"ema50_5m": 3005.0},
            open_taker_entry_ma=3005.0,
        )
        eth_sl = eth_strat.decide(
            _make_input(
                symbol="ETH",
                horizon_min=15,
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=50.0,
                secs_left=300.0,
                taker_net_bid=0.42,
                extra=sl_extra,
            )
        )
        self.assertIsNotNone(eth_sl.exit_taker)
        assert eth_sl.exit_taker is not None
        self.assertEqual(eth_sl.exit_taker.reason, "均线破位止损")
        self.assertIn("止损", eth_sl.exit_taker.reason)

        # 5m default disables ma_break_sl (ma_break_atr=None)
        eth_5m = build_strategy(StrategySpec("eth-5m-ma", "ETH", 5, kind="ma_bounce"))
        self.assertIsNone(
            eth_5m.decide(
                _make_input(
                    symbol="ETH",
                    horizon_min=5,
                    open_taker_side="UP",
                    open_taker_cost=0.50,
                    open_taker_held_s=50.0,
                    secs_left=150.0,
                    taker_net_bid=0.42,
                    extra=sl_extra,
                )
            ).exit_taker
        )

        # exit_mode="hold" disables early exit completely
        hold_strat = build_strategy(
            StrategySpec(
                "eth-15m-hold",
                "ETH",
                15,
                kind="ma_bounce",
                extra={"exit_mode": "hold"},
            )
        )
        self.assertIsNone(
            hold_strat.decide(
                _make_input(
                    symbol="ETH",
                    open_taker_side="UP",
                    open_taker_cost=0.50,
                    open_taker_held_s=60.0,
                    taker_net_bid=0.70,
                    extra=open_extra,
                )
            ).exit_taker
        )


class TestHybridMAStrategy(unittest.TestCase):
    def test_chop_filter_priority_and_exit_routing(self) -> None:
        spec = StrategySpec(
            "eth-15m-hyb",
            "ETH",
            15,
            kind="ma_hybrid",
            p_model_min=0.62,
            max_ev=0.05,
        )
        strat = build_strategy(spec)
        self.assertIsInstance(strat, HybridMAStrategy)

        bounce_ma = _ma_extra(
            bounce_side="UP",
            bounce_kind="support_pullback",
            bounce_strength=0.70,
            touched_name="ema50_5m",
            touched_value=3005.0,
        )

        # 1. Chop blocks BOTH v37 and ma_bounce by default
        out_chop = strat.decide(
            _make_input(
                taker_p=0.65,
                yes_ask=0.61,
                no_ask=0.40,
                extra={**bounce_ma, "ma_is_chop": True},
            )
        )
        self.assertIsNone(out_chop.taker)
        self.assertTrue(out_chop.extra.get("ma_chop_blocked"))

        # 2. Priority 1: v37 fires over ma_bounce when both qualify
        out_v37 = strat.decide(
            _make_input(
                taker_p=0.65,
                yes_ask=0.61,
                no_ask=0.40,
                extra=bounce_ma,
            )
        )
        self.assertIsNotNone(out_v37.taker)
        assert out_v37.taker is not None
        self.assertEqual(out_v37.taker.extra["entry_source"], "v37")

        # 3. Priority 2: fallback to ma_bounce when v37 does not qualify (p_model < 0.62)
        out_ma = strat.decide(
            _make_input(
                taker_p=0.54,
                yes_ask=0.52,
                no_ask=0.49,
                extra=bounce_ma,
            )
        )
        self.assertIsNotNone(out_ma.taker)
        assert out_ma.taker is not None
        self.assertEqual(out_ma.taker.extra["entry_source"], "ma_bounce")
        self.assertEqual(out_ma.taker.extra["note"], "均线回踩(ema50_5m)")

        # 4. Exit routing by open_taker_entry_source:
        #    - "ma_bounce" uses MA early swing TP (+8.5c at 20s -> 均线波段止盈)
        #    - "v37" uses v37 dyn exit (20s < 45s min hold -> None; at 50s +12c -> 止盈)
        ex_ma = strat.decide(
            _make_input(
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=20.0,
                taker_net_bid=0.585,
                p_model_raw=0.58,
                extra={**bounce_ma, "open_taker_entry_source": "ma_bounce"},
            )
        )
        self.assertIsNotNone(ex_ma.exit_taker)
        assert ex_ma.exit_taker is not None
        self.assertEqual(ex_ma.exit_taker.reason, "均线波段止盈")

        ex_v37_early = strat.decide(
            _make_input(
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=20.0,
                taker_net_bid=0.585,
                p_model_raw=0.58,
                extra={**bounce_ma, "open_taker_entry_source": "v37"},
            )
        )
        self.assertIsNone(ex_v37_early.exit_taker)

        ex_v37_tp = strat.decide(
            _make_input(
                open_taker_side="UP",
                open_taker_cost=0.50,
                open_taker_held_s=50.0,
                taker_net_bid=0.63,
                p_model_raw=0.58,
                extra={**bounce_ma, "open_taker_entry_source": "v37"},
            )
        )
        self.assertIsNotNone(ex_v37_tp.exit_taker)
        assert ex_v37_tp.exit_taker is not None
        self.assertEqual(ex_v37_tp.exit_taker.reason, "止盈")


class TestExampleStrategyConfigs(unittest.TestCase):
    def test_load_and_build_ma_bounce_and_ma_hybrid_example_configs(self) -> None:
        expected_markets = {("BTC", 5), ("ETH", 5), ("BTC", 15), ("ETH", 15)}
        for fname, expected_kind, expected_cls in (
            ("reactive_strategies.ma_bounce.example.json", "ma_bounce", MABounceStrategy),
            ("reactive_strategies.ma_hybrid.example.json", "ma_hybrid", HybridMAStrategy),
        ):
            path = ROOT / "config" / fname
            specs = load_strategies(path)
            self.assertEqual(len(specs), 4)
            self.assertEqual({s.market for s in specs}, expected_markets)
            for spec in specs:
                self.assertEqual(spec.kind, expected_kind)
                strat = build_strategy(spec)
                self.assertIsInstance(strat, expected_cls)
                cfg = MASystemConfig.from_extra(spec.horizon_min, spec.extra, symbol=spec.symbol)
                self.assertNotIn("ema7_1m", cfg.candidate_ma_names())
                self.assertNotIn("ema21_1m", cfg.candidate_ma_names())
                if spec.symbol == "ETH":
                    self.assertAlmostEqual(cfg.exit_tp_target_gain, 0.08, places=9)
                else:
                    self.assertAlmostEqual(cfg.exit_tp_target_gain, 0.10, places=9)
                if spec.horizon_min == 5:
                    self.assertIsNone(cfg.invalidation_break_atr)
                else:
                    self.assertEqual(cfg.invalidation_break_atr, 0.75)


class TestPaperServiceMALifecycle(unittest.TestCase):
    def test_live_pair_frames_uses_up_to_600_bars(self) -> None:
        feed = MarketFeedState()
        base_ms = 1_760_000_040_000
        rows = [
            [
                base_ms + i * 60_000,
                "3000.0",
                "3001.0",
                "2999.0",
                "3000.5",
                "100",
                0,
                "0",
                0,
                "50",
            ]
            for i in range(650)
        ]
        for sym in ("BTCUSDT", "ETHUSDT"):
            feed.ingest_kline_rows(sym, False, rows)
            feed.ingest_kline_rows(sym, True, rows)
        now_sec = (base_ms // 1000) + 650 * 60 + 10
        frames = feed.build_live_pair_frames(now_sec)
        self.assertIsNotNone(frames)
        assert frames is not None
        self.assertEqual(len(frames[0]), 600)
        self.assertEqual(len(frames[1]), 600)

    def test_delayed_taker_entry_exit_tracking_and_ma_break_stop_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "paper.sqlite3"
            con = _init_db(db_path)
            svc = ReactivePaperService.__new__(ReactivePaperService)
            svc.con = con
            svc.stake_usd = 10.0
            svc.run_tag = "test-ma"
            svc.books = {}
            svc.latest_taker = {}
            svc.windows = {}
            sent_msgs: list[str] = []

            class _FakeTG:
                def enqueue(self, msg: str) -> None:
                    sent_msgs.append(msg)

            from scripts.reactive_framework import Push

            svc.tg = _FakeTG()  # type: ignore[assignment]
            svc.push = Push(svc.tg.enqueue)

            w = ActiveWindow(
                slug="eth-updown-15m-100",
                symbol="ETH",
                horizon_min=15,
                start_epoch=1_760_000_000,
                end_epoch=1_760_000_900,
                yes_token_id="tok_yes",
                no_token_id="tok_no",
                taker_fee_rate=0.01,
                pending_taker=True,
            )
            svc.windows[("ETH", 15)] = w
            lad = OrderbookLadder()
            lad.set_full(
                [{"price": "0.42", "size": "50.0"}],
                [{"price": "0.52", "size": "50.0"}],
                ts=1_000.0,
            )
            svc.books["tok_yes"] = lad
            # p_up=0.525 -> realized EV ~ +0.0025 (below v37's +0.008, above ma_bounce's -0.02)
            svc.latest_taker[("ETH", 15)] = (w.slug, 0.52, 0.525)

            async def _no_sleep(_s: float) -> None:
                return None

            with patch("scripts.reactive_paper_service.asyncio.sleep", side_effect=_no_sleep):
                asyncio.run(
                    svc._execute_delayed_taker_entry(
                        w,
                        "UP",
                        "tok_yes",
                        0.52,
                        0.525,
                        0.52,
                        0.0025,
                        300.0,
                        0.2,
                        0.1,
                        10.0,
                        {
                            "entry_source": "ma_bounce",
                            "ma_touched_name": "ema50_5m",
                            "ma_touched_value": 3005.0,
                            "ev_guard_min": -0.02,
                            "note": "均线回踩(ema50_5m)",
                        },
                    )
                )

            self.assertIsNotNone(w.open_taker_id)
            self.assertEqual(w.open_taker_entry_source, "ma_bounce")
            self.assertAlmostEqual(w.open_taker_entry_ma or 0.0, 3005.0)
            self.assertIsNone(w.open_taker_peak_net_bid)
            self.assertFalse(w.pending_taker)
            self.assertIn("均线回踩(ema50_5m)", sent_msgs[-1])

            # Simulate peak net bid tracking during open position
            w.open_taker_peak_net_bid = 0.59
            tid = int(w.open_taker_id or 0)
            w.pending_taker = True
            with patch("scripts.reactive_paper_service.asyncio.sleep", side_effect=_no_sleep):
                asyncio.run(
                    svc._execute_delayed_taker_exit(
                        w,
                        tid,
                        "tok_yes",
                        w.open_taker_shares,
                        w.open_taker_shares * w.open_taker_cost_px,
                        "均线破位止损",
                    )
                )

            self.assertIsNone(w.open_taker_id)
            self.assertIsNone(w.open_taker_peak_net_bid)
            self.assertIsNone(w.open_taker_entry_ma)
            self.assertEqual(w.open_taker_entry_source, "")
            self.assertTrue(w.taker_stopped_out)
            row = con.execute(
                "SELECT exit_reason, extra_json FROM taker_trades WHERE id=?", (tid,)
            ).fetchone()
            self.assertEqual(row[0], "均线破位止损")
            parsed_extra = json.loads(row[1])
            self.assertEqual(parsed_extra["entry_source"], "ma_bounce")
            self.assertEqual(parsed_extra["ma_touched_value"], 3005.0)
            con.close()

    def test_settle_clears_open_taker_ma_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "paper.sqlite3")
            svc = ReactivePaperService.__new__(ReactivePaperService)
            svc.con = con
            svc.run_tag = "test-settle"

            class _FakeSeries:
                def record_resolve(self, *args: object, **kwargs: object) -> None:
                    return None

            class _FakeTG:
                def enqueue(self, _msg: str) -> None:
                    return None

            svc.series = _FakeSeries()  # type: ignore[assignment]
            svc.tg = _FakeTG()  # type: ignore[assignment]
            svc.feed = MarketFeedState()
            w = ActiveWindow(
                slug="eth-updown-15m-200",
                symbol="ETH",
                horizon_min=15,
                start_epoch=1_000,
                end_epoch=1_900,
                yes_token_id="y",
                no_token_id="n",
                open_taker_id=1,
                open_taker_side="UP",
                open_taker_peak_net_bid=0.61,
                open_taker_entry_ma=3005.0,
                open_taker_entry_source="ma_bounce",
            )
            svc.windows = {("ETH", 15): w}
            con.execute(
                "INSERT INTO windows(slug, symbol, horizon_min, start_epoch, end_epoch, "
                "yes_token_id, no_token_id, taker_fee_rate, first_seen_at) "
                "VALUES('eth-updown-15m-200','ETH',15,1000,1900,'y','n',0.01,'2026-12-05T00:00:00Z')"
            )
            con.commit()

            class _FakeResp:
                def json(self) -> list[dict[str, object]]:
                    return [
                        {
                            "markets": [
                                {
                                    "closed": True,
                                    "outcomePrices": '["1.0", "0.0"]',
                                }
                            ]
                        }
                    ]

            class _FakeCli:
                async def get(self, *_args: object, **_kwargs: object) -> _FakeResp:
                    return _FakeResp()

            asyncio.run(svc._settle_windows(_FakeCli()))  # type: ignore[arg-type]
            self.assertIsNone(w.open_taker_id)
            self.assertIsNone(w.open_taker_peak_net_bid)
            self.assertIsNone(w.open_taker_entry_ma)
            self.assertEqual(w.open_taker_entry_source, "")
            con.close()


if __name__ == "__main__":
    unittest.main()
