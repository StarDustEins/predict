import json
import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path

from scripts.reactive_framework import (
    Forecast,
    Input,
    Output,
    Push,
    Strategy,
    TakerIntent,
    build_strategy,
    format_digest,
    format_entry,
    format_no_order,
    format_settle,
    format_startup,
    register,
    taker_entry_decision,
)
from scripts.reactive_paper_service import ActiveWindow, ReactivePaperService, _init_db, taker_entry_signal
from scripts.reactive_platform import (
    ProcessAlreadyRunning,
    ProcessLock,
    StrategyCatalog,
    StrategySpec,
    default_strategies,
    describe,
    load_strategies,
    strategy_from_obj,
    with_live_arm,
)


def _hold_lock(path: str, ready: str) -> None:
    lock = ProcessLock(Path(path))
    lock.acquire()
    Path(ready).write_text(str(os.getpid()))
    time.sleep(30)


class StrategyFileTests(unittest.TestCase):
    def test_example_file_matches_builtin_switches(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = root / "config" / "reactive_strategies.example.json"
        self.assertEqual(load_strategies(path), default_strategies())

    def test_partial_fields_use_current_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(
                json.dumps(
                    {"strategies": [{"name": "btc-15m", "symbol": "btc", "horizon_min": 15}]}
                ),
                encoding="utf-8",
            )
            spec = load_strategies(path)[0]
        self.assertEqual(spec.symbol, "BTC")
        self.assertEqual((spec.taker, spec.maker, spec.stake_usd), (True, False, 10.0))
        self.assertEqual(spec.p_model_min, 0.58)
        self.assertEqual(spec.max_ev, 0.20)
        self.assertEqual(spec.alpha_tilt_min, 0.003)
        self.assertEqual(spec.max_drawdown_30s, 0.05)
        self.assertEqual(spec.entry_policy, "first-hold")
        self.assertEqual(spec.kind, "v38")

    def test_bad_stake_and_duplicate_market_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(
                json.dumps(
                    {
                        "strategies": [
                            {"name": "btc-15m", "symbol": "BTC", "horizon_min": 15, "stake_usd": 0}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_strategies(path)
            path.write_text(
                json.dumps(
                    {
                        "strategies": [
                            {"name": "a", "symbol": "ETH", "horizon_min": 15},
                            {"name": "b", "symbol": "ETH", "horizon_min": 15, "taker": False},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_strategies(path)

    def test_enabled_off_is_not_the_same_as_watch_only(self) -> None:
        specs = default_strategies()
        self.assertEqual(
            [(s.name, s.taker, s.maker, s.maker_min_ev, s.live) for s in specs],
            [
                ("btc-15m", True, False, 0.035, False),
                ("eth-15m", True, False, 0.035, False),
                ("eth-5m", True, False, 0.055, False),
                ("sol-15m", True, False, 0.035, False),
            ],
        )
        self.assertIn("eth-5m:吃/", describe(specs))
        self.assertIn("sol-15m:吃/", describe(specs))
        watch = StrategySpec("eth-5m", "ETH", 5, taker=False, maker=False)
        self.assertIn("eth-5m:只看/", describe([watch]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(
                json.dumps(
                    {
                        "strategies": [
                            {
                                "name": "eth-5m",
                                "symbol": "ETH",
                                "horizon_min": 5,
                                "enabled": False,
                                "taker": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            off = load_strategies(path)[0]
        self.assertFalse(off.enabled)
        self.assertTrue(off.taker)
        self.assertIn("eth-5m:关/", describe([off]))

    def test_reload_keeps_the_last_good_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(
                json.dumps(
                    {"strategies": [{"name": "btc-15m", "symbol": "BTC", "horizon_min": 15}]}
                ),
                encoding="utf-8",
            )
            old = path.stat().st_mtime - 10
            os.utime(path, (old, old))
            catalog = StrategyCatalog(load_strategies(path), path)
            path.write_text("{", encoding="utf-8")
            self.assertFalse(catalog.maybe_reload())
            self.assertEqual(catalog.specs[0].stake_usd, 10.0)
            self.assertTrue(catalog.last_error)
            path.write_text(
                json.dumps(
                    {
                        "strategies": [
                            {
                                "name": "btc-15m",
                                "symbol": "BTC",
                                "horizon_min": 15,
                                "stake_usd": 25,
                                "taker": False,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(catalog.maybe_reload())
            self.assertEqual(catalog.specs[0].stake_usd, 25.0)
            self.assertFalse(catalog.specs[0].taker)
            self.assertEqual(catalog.last_error, "")

    def test_process_arm_is_the_only_way_a_live_flag_turns_on(self) -> None:
        armed = default_strategies(arm_live=True)
        self.assertEqual(with_live_arm(armed, armed=False), default_strategies())
        self.assertIn("btc-15m:实盘/", describe(armed))
        self.assertIn("eth-15m:实盘/", describe(armed))
        self.assertIn("eth-5m:吃/", describe(armed))
        self.assertIn("sol-15m:吃/", describe(armed))
        self.assertFalse(armed[2].live)
        self.assertFalse(armed[3].live)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(
                json.dumps(
                    {
                        "strategies": [
                            {
                                "name": "btc-15m",
                                "symbol": "BTC",
                                "horizon_min": 15,
                                "live": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            quiet = StrategyCatalog(load_strategies(path), path)
            self.assertFalse(quiet.specs[0].live)
            hot = StrategyCatalog(load_strategies(path), path, armed=True)
            self.assertTrue(hot.specs[0].live)


def _input(**overrides: object) -> Input:
    data: dict[str, object] = dict(
        ts=1_000.0,
        symbol="BTC",
        horizon_min=15,
        slug="btc-updown-15m-1",
        secs_left=200.0,
        in_entry_window=True,
        p_entry=0.60,
        p_model_raw=0.60,
        taker_mm=0.60,
        taker_p=0.60,
        yes_bid=0.57,
        yes_ask=0.58,
        no_bid=0.40,
        no_ask=0.45,
        ret3_bps=0.0,
        slope_5s=0.0,
        fee_rate=0.01,
        hour_utc=12,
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
        dp_up=None,
        ob_up=None,
        dp_down=None,
        ob_down=None,
    )
    data.update(overrides)
    return Input(**data)  # type: ignore[arg-type]


class FrameworkTests(unittest.TestCase):
    def test_unknown_keys_stay_on_the_strategy_and_in_the_output(self) -> None:
        spec = strategy_from_obj(
            {"name": "btc-15m", "symbol": "BTC", "horizon_min": 15, "sleeve": "pilot"}
        )
        self.assertEqual(spec.extra, {"sleeve": "pilot"})
        # Default _input has p_model_raw == taker_mm (alpha_tilt=0 < 0.003), so v38 blocks it
        self.assertIsNone(build_strategy(spec).decide(_input()).taker)
        loose = StrategySpec(
            "btc-15m",
            "BTC",
            15,
            p_model_min=0.55,
            alpha_tilt_min=0.0,
            alpha_gain=1.0,
            extra={"sleeve": "pilot"},
        )
        got = build_strategy(loose).decide(_input())
        assert got.taker is not None
        self.assertEqual(got.taker.side, "UP")
        self.assertEqual(got.extra["sleeve"], "pilot")

    def test_subclass_is_selected_by_kind(self) -> None:
        class AlwaysUp(Strategy):
            kind = "always-up-test"

            def on_tick(self, data: Input) -> Output:
                return Output(
                    taker=TakerIntent("UP", 0.58, 0.02, data.taker_mm, data.taker_p),
                    extra={"alpha": 1},
                )

        register(AlwaysUp)
        spec = strategy_from_obj(
            {
                "name": "btc-15m",
                "symbol": "BTC",
                "horizon_min": 15,
                "kind": "always-up-test",
                "sleeve": "pilot",
            }
        )
        got = build_strategy(spec).decide(_input())
        assert got.taker is not None
        self.assertEqual(got.taker.side, "UP")
        self.assertEqual(got.extra, {"sleeve": "pilot", "alpha": 1})
        with self.assertRaises(ValueError):
            strategy_from_obj(
                {"name": "btc-15m", "symbol": "BTC", "horizon_min": 15, "kind": "missing"}
            )

    def test_push_appends_only_the_note_and_rows_keep_extra(self) -> None:
        sent: list[str] = []
        Push(sent.append).send("吃单", {"note": "试点", "sleeve": "pilot"})
        self.assertEqual(sent, ["吃单 | 试点"])
        with tempfile.TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "paper.sqlite3")
            cols = {row[1] for row in con.execute("PRAGMA table_info(taker_trades)")}
            self.assertIn("extra_json", cols)
            con.execute(
                "INSERT INTO taker_trades(slug, symbol, horizon_min, side, trigger_ts, "
                "secs_to_end_entry, p_mm_entry, p_model_entry, ask_t0, ev_t0, extra_json) "
                "VALUES('s','BTC',15,'UP',1,100,0.6,0.6,0.58,0.02,?)",
                ('{"sleeve":"pilot"}',),
            )
            stored = con.execute("SELECT extra_json FROM taker_trades").fetchone()[0]
            self.assertEqual(json.loads(stored), {"sleeve": "pilot"})
            con.close()
        self.assertTrue(issubclass(type(build_strategy(default_strategies()[0])), Strategy))


class TelegramTextTests(unittest.TestCase):
    def test_messages_separate_the_last_half_hour_from_the_cumulative(self) -> None:
        specs = default_strategies()
        startup = format_startup("v3.7", specs)
        self.assertIn("🚀 纸盘 v3.7 已启动", startup)
        self.assertIn("🟢 BTC 15m 吃单 $10", startup)
        self.assertIn("🟢 ETH 5m 吃单 $10", startup)
        self.assertNotIn("挂单", startup)
        live_start = format_startup("v3.9.1", default_strategies(arm_live=True))
        self.assertIn("🚀 实盘 v3.9.1 已启动", live_start)
        self.assertIn("💵 BTC 15m 实盘 $10", live_start)
        self.assertIn("💵 ETH 15m 实盘 $10", live_start)
        self.assertIn("🟢 ETH 5m 吃单 $10", live_start)
        missed = format_no_order("BTC 15m 17:45-18:00", "UP 模型 56.0% < 58%")
        self.assertEqual(missed, "⚪ BTC 15m 17:45-18:00\n未下单 · UP 模型 56.0% < 58%")
        missed_fc = format_no_order(
            "BTC 15m 17:45-18:00",
            "UP 模型 56.0% < 60%",
            Forecast(side="UP", p_model=0.56, p_mm=0.55, alpha_tilt=0.008, ask=0.54, ev=0.007),
        )
        self.assertIn("预测 🟢 UP 56.0%", missed_fc)
        self.assertIn("卖价 54¢", missed_fc)
        self.assertIn("倾斜 +0.8¢", missed_fc)
        self.assertIn("未下单 · UP 模型 56.0% < 60%", missed_fc)
        entry = format_entry("BTC 15m 17:45-18:00", "UP", 0.70, 10, 0.73, 1.2, 0, 90)
        self.assertIn("🟢 BTC 15m 17:45-18:00", entry)
        self.assertIn("吃 UP @70.0¢ · $10", entry)
        self.assertIn("📊 模型 73%", entry)
        self.assertIn("⏱ 剩余 90s", entry)
        settle = format_settle(
            window="BTC 15m 17:45-18:00",
            outcome="UP",
            round_pnl=-0.73,
            taker_w=0,
            taker_l=1,
            taker_pnl=-0.73,
            taker_n=1,
            maker_w=0,
            maker_l=0,
            maker_pnl=0,
            maker_n=0,
            cum_w=2,
            cum_l=3,
            cum_pnl=-4.2,
        )
        self.assertNotIn("挂单", settle)
        self.assertIn("📈 收涨", settle)
        self.assertIn("❌", settle)
        self.assertIn("📊 累计 2胜3负 $-4.20", settle)
        quiet = format_digest(
            run_tag="v3.7",
            opened=0,
            period_w=0,
            period_l=0,
            period_pnl=0,
            cum_w=2,
            cum_l=3,
            cum_pnl=-4.2,
        )
        self.assertIn("💤 没有新开仓，也没有新结算", quiet)
        self.assertIn("📊 累计 2胜3负 $-4.20", quiet)


class TakerGateTests(unittest.TestCase):
    def test_p_model_min_is_per_call(self) -> None:
        args = (0.56, 0.54, 0.48, 0.01, 0.012, 0.0)
        self.assertIsNone(taker_entry_signal(*args))
        _signal, reason, passed = taker_entry_decision(*args)
        self.assertEqual(reason, "UP 模型 56.0% < 58%")
        self.assertEqual(passed, 1)
        signal = taker_entry_signal(*args, p_model_min=0.55)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal[0], "UP")
        self.assertIsNone(taker_entry_signal(*args, p_model_min=0.55, max_ev=0.01))

    def test_v38_alpha_tilt_and_anti_knife_gates(self) -> None:
        spec = StrategySpec("btc-15m", "BTC", 15, kind="v38")
        strat = build_strategy(spec)
        # Alpha agrees with UP (+0.005 >= 0.003) and no falling knife -> enters UP
        ok_in = _input(
            p_entry=0.61,
            p_model_raw=0.615,
            taker_mm=0.605,
            taker_p=0.61,
            yes_ask=0.58,
            extra={"dd_30s_up": -0.01, "dd_30s_down": 0.0},
        )
        out = strat.decide(ok_in)
        assert out.taker is not None
        self.assertEqual(out.taker.side, "UP")
        # Alpha disagrees with UP (-0.005 < 0.003) -> blocked
        bad_alpha = _input(
            p_entry=0.61,
            p_model_raw=0.600,
            taker_mm=0.605,
            taker_p=0.61,
            yes_ask=0.58,
            extra={"dd_30s_up": -0.01, "dd_30s_down": 0.0},
        )
        blocked = strat.decide(bad_alpha)
        self.assertIsNone(blocked.taker)
        self.assertIn("倾斜", blocked.skip_reason)
        # Falling knife (dd_30s_up = -0.08 < -0.05) -> blocked even with positive alpha
        knife = _input(
            p_entry=0.61,
            p_model_raw=0.615,
            taker_mm=0.605,
            taker_p=0.61,
            yes_ask=0.58,
            extra={"dd_30s_up": -0.08, "dd_30s_down": 0.0},
        )
        knifed = strat.decide(knife)
        self.assertIsNone(knifed.taker)
        self.assertIn("回撤", knifed.skip_reason)
        # Cross-book relative weakness (< -0.07 vs peer CLOB mid) -> blocked
        weak_rel = _input(
            p_entry=0.61,
            p_model_raw=0.615,
            taker_mm=0.605,
            taker_p=0.61,
            yes_ask=0.58,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "cross_rel_up": -0.09},
        )
        rel_blocked = strat.decide(weak_rel)
        self.assertIsNone(rel_blocked.taker)
        self.assertIn("相对强弱", rel_blocked.skip_reason)

    def test_v311_p_mm_min_and_v15_vol_gates(self) -> None:
        spec = StrategySpec(
            "eth-15m",
            "ETH",
            15,
            kind="v38",
            p_model_min=0.58,
            p_mm_min=0.56,
            v15_min_bps=2.0,
            alpha_gain=1.5,
        )
        strat = build_strategy(spec)
        # Coin-flip p_mm (0.52) boosted past 0.58 by large alpha_tilt -> blocked by p_mm_min
        coin_flip = _input(
            symbol="ETH",
            p_entry=0.59,
            p_model_raw=0.57,
            taker_mm=0.52,
            taker_p=0.59,
            yes_ask=0.50,
            no_ask=0.51,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "v15_bps": 3.0},
        )
        out_cf = strat.decide(coin_flip)
        self.assertIsNone(out_cf.taker)
        self.assertIn("先验", out_cf.skip_reason)
        self.assertIsNotNone(out_cf.forecast)
        # Low-vol regime (v15 = 1.5bp < 2.0bp) -> blocked with Forecast preserved
        low_vol = _input(
            symbol="ETH",
            p_entry=0.66,
            p_model_raw=0.67,
            taker_mm=0.65,
            taker_p=0.66,
            yes_ask=0.58,
            no_ask=0.43,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "v15_bps": 1.5},
        )
        out_lv = strat.decide(low_vol)
        self.assertIsNone(out_lv.taker)
        self.assertIn("低波动", out_lv.skip_reason)
        self.assertIsNotNone(out_lv.forecast)
        # Healthy vol (3.0bp) + strong p_mm (0.65) -> enters UP with v15_bps recorded
        ok = _input(
            symbol="ETH",
            p_entry=0.66,
            p_model_raw=0.67,
            taker_mm=0.65,
            taker_p=0.66,
            yes_ask=0.58,
            no_ask=0.43,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "v15_bps": 3.0},
        )
        out_ok = strat.decide(ok)
        assert out_ok.taker is not None
        self.assertEqual(out_ok.taker.side, "UP")
        self.assertEqual(out_ok.taker.extra.get("v15_bps"), 3.0)
        # Mild lag (-0.04 >= -0.07) -> passes and records cross_rel in extra
        ok_rel = _input(
            p_entry=0.61,
            p_model_raw=0.615,
            taker_mm=0.605,
            taker_p=0.61,
            yes_ask=0.58,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "cross_rel_up": -0.04},
        )
        rel_ok_out = strat.decide(ok_rel)
        assert rel_ok_out.taker is not None
        self.assertAlmostEqual(rel_ok_out.taker.extra["cross_rel"], -0.04, places=5)
        quiet = strat.decide(_input(hour_utc=2))
        self.assertTrue(quiet.halt)
        self.assertIn("不进场", quiet.skip_reason)
        self.assertIsNotNone(quiet.forecast)
        assert quiet.forecast is not None
        self.assertEqual(quiet.forecast.side, "UP")
        self.assertGreater(quiet.forecast.p_model, 0.59)
        self.assertLess(quiet.forecast.p_model, 0.60)
        # High EV (+0.08) is no longer capped out by old 0.04 max_ev
        high_ev = _input(
            p_entry=0.67,
            p_model_raw=0.680,
            taker_mm=0.670,
            taker_p=0.67,
            yes_ask=0.58,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0},
        )
        out_hi = strat.decide(high_ev)
        assert out_hi.taker is not None
        self.assertEqual(out_hi.taker.side, "UP")
        # Contrarian flip via alpha_gain=2.0: p_mm=0.41 looks slightly cheap on UP (yes_ask=0.39),
        # but strong negative alpha (-0.025) flips de-shrunk prob to DOWN (p_down > 0.63 vs no_ask=0.60)
        eth_strat = build_strategy(StrategySpec("eth-15m", "ETH", 15, alpha_gain=2.0, kind="v38"))
        bait = _input(
            symbol="ETH",
            p_entry=0.39,
            p_model_raw=0.385,
            taker_mm=0.410,
            taker_p=0.39,
            yes_ask=0.38,
            no_ask=0.60,
            extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0},
        )
        flip_out = eth_strat.decide(bait)
        assert flip_out.taker is not None
        self.assertEqual(flip_out.taker.side, "DOWN")


class NoOrderPushTests(unittest.TestCase):
    def test_a_finished_fifteen_minute_window_pushes_its_core_reason_once(self) -> None:
        sent: list[str] = []
        svc = ReactivePaperService.__new__(ReactivePaperService)
        svc.push = Push(sent.append)
        svc.start_ts = time.time() - 1000
        now = int(time.time())
        window = ActiveWindow(
            slug="btc-updown-15m-1",
            symbol="BTC",
            horizon_min=15,
            start_epoch=now - 900,
            end_epoch=now - 5,
            yes_token_id="yes",
            no_token_id="no",
        )
        svc._note_no_order(window, "没有盘口", 12)
        svc._note_no_order(window, "UP 模型 56.0% < 58%", 31)
        svc._note_no_order(window, "UP 滑点 +1.80¢ 超过 +1.05¢", 50)
        self.assertIn("滑点", window.no_order_reason)
        spec = default_strategies(arm_live=True)[0]
        svc._maybe_push_no_order(spec, window)
        svc._maybe_push_no_order(spec, window)
        self.assertEqual(len(sent), 1)
        self.assertIn("未下单", sent[0])
        self.assertIn("滑点", sent[0])
        five = ActiveWindow(
            slug="eth-updown-5m-1",
            symbol="ETH",
            horizon_min=5,
            start_epoch=now - 300,
            end_epoch=now - 5,
            yes_token_id="yes",
            no_token_id="no",
        )
        five.no_order_reason = "ETH 5m 不该推"
        svc._maybe_push_no_order(default_strategies()[2], five)
        filled = ActiveWindow(
            slug="eth-updown-15m-1",
            symbol="ETH",
            horizon_min=15,
            start_epoch=now - 900,
            end_epoch=now - 5,
            yes_token_id="yes",
            no_token_id="no",
        )
        filled.taker_entries_count = 1
        filled.no_order_reason = "不该再推"
        svc._maybe_push_no_order(default_strategies(arm_live=True)[1], filled)
        self.assertEqual(len(sent), 1)

    def test_no_order_persists_forecast_for_both_15m_and_5m_and_pushes_15m_with_pred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sent: list[str] = []
            svc = ReactivePaperService.__new__(ReactivePaperService)
            svc.push = Push(sent.append)
            svc.start_ts = time.time() - 1000
            svc.run_tag = "v3.9.1"
            svc.con = _init_db(Path(tmp) / "paper.sqlite3")
            try:
                now = int(time.time())
                w15 = ActiveWindow(
                    slug="btc-updown-15m-99",
                    symbol="BTC",
                    horizon_min=15,
                    start_epoch=now - 900,
                    end_epoch=now - 5,
                    yes_token_id="yes",
                    no_token_id="no",
                )
                fc15 = Forecast(
                    side="DOWN", p_model=0.575, p_mm=0.56, alpha_tilt=0.011, ask=0.55, ev=0.012
                )
                svc._note_forecast(w15, fc15, rank=32, passed=2, secs_left=400.0, ts=float(now - 400))
                svc._note_no_order(w15, "DOWN 模型 57.5% < 60%", 32)
                svc._maybe_push_no_order(default_strategies(arm_live=True)[0], w15)
                self.assertEqual(len(sent), 1)
                self.assertIn("预测 🔴 DOWN 57.5%", sent[0])
                self.assertIn("未下单 · DOWN 模型 57.5% < 60%", sent[0])

                w5 = ActiveWindow(
                    slug="eth-updown-5m-99",
                    symbol="ETH",
                    horizon_min=5,
                    start_epoch=now - 300,
                    end_epoch=now - 5,
                    yes_token_id="yes5",
                    no_token_id="no5",
                )
                fc5 = Forecast(
                    side="UP", p_model=0.54, p_mm=0.535, alpha_tilt=0.005, ask=0.53, ev=0.007
                )
                svc._note_forecast(w5, fc5, rank=31, passed=1, secs_left=150.0, ts=float(now - 150))
                svc._note_no_order(w5, "UP 模型 54.0% < 58%", 31)
                svc._maybe_push_no_order(default_strategies(arm_live=True)[2], w5)
                # 5m persists forecast to DB without spamming Telegram
                self.assertEqual(len(sent), 1)

                rows = svc.con.execute(
                    "SELECT slug, horizon_min, traded, pred_side, p_model, block_reason "
                    "FROM window_forecasts ORDER BY horizon_min DESC"
                ).fetchall()
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0][0], "btc-updown-15m-99")
                self.assertEqual((rows[0][1], rows[0][2], rows[0][3]), (15, 0, "DOWN"))
                self.assertEqual(rows[1][0], "eth-updown-5m-99")
                self.assertEqual((rows[1][1], rows[1][2], rows[1][3]), (5, 0, "UP"))
            finally:
                svc.con.close()


class ProcessLockTests(unittest.TestCase):
    def test_second_process_cannot_start_until_the_holder_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "reactive_paper.sqlite3.lock")
            ready = str(Path(tmp) / "ready")
            ctx = multiprocessing.get_context("spawn")
            proc = ctx.Process(target=_hold_lock, args=(path, ready))
            proc.start()
            try:
                deadline = time.time() + 8
                while not Path(ready).exists():
                    if time.time() > deadline:
                        raise AssertionError(f"holder did not start, exit={proc.exitcode}")
                    time.sleep(0.05)
                lock = ProcessLock(Path(path))
                with self.assertRaises(ProcessAlreadyRunning):
                    lock.acquire()
            finally:
                proc.terminate()
                proc.join(timeout=5)
            lock = ProcessLock(Path(path))
            lock.acquire()
            self.assertTrue(lock._held)
            lock.release()
            self.assertFalse(lock._held)
