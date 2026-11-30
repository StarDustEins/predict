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
    format_live_fill,
    format_live_redeem,
    format_live_settle,
    format_live_startup,
    format_no_order,
    format_settle,
    format_startup,
    register,
    taker_entry_decision,
)
from scripts.reactive_paper_service import (
    ActiveWindow,
    ReactivePaperService,
    _init_db,
    taker_entry_signal,
)
from scripts.reactive_platform import (
    ProcessAlreadyRunning,
    ProcessLock,
    StrategyCatalog,
    StrategySpec,
    default_strategies,
    describe,
    load_strategies,
    notifications_from_payload,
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

    def test_notification_hot_reload_and_master_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            strategy = {"name": "btc-15m", "symbol": "BTC", "horizon_min": 15}
            payload = {
                "strategies": [strategy],
                "notifications": {"enabled": False, "digest_minutes": 30, "no_order": True},
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            catalog = StrategyCatalog(load_strategies(path), path)
            svc = object.__new__(ReactivePaperService)
            svc.catalog = catalog
            svc._bundle_miss = set()
            sent: list[str] = []
            svc.push = Push(sent.append, enabled=catalog.notifications.enabled)
            svc.push.send("muted")
            self.assertEqual(sent, [])

            payload["notifications"] = {
                "enabled": True, "digest_minutes": 15, "no_order": False,
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            future = time.time() + 5
            os.utime(path, (future, future))
            svc._refresh_strategies()
            self.assertTrue(svc.push.enabled)
            self.assertEqual(catalog.notifications.digest_minutes, 15)
            self.assertFalse(catalog.notifications.no_order)
            svc.push.send("visible")
            self.assertEqual(sent, ["visible"])

            payload["notifications"]["digest_minutes"] = 0
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_strategies(path)
        defaults = notifications_from_payload({})
        self.assertEqual(
            (defaults.enabled, defaults.digest_minutes, defaults.no_order),
            (True, 30, True),
        )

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
        self.assertIn("🚀 🧪 纸盘持续运行 · v3.7", startup)
        self.assertIn("策略 ", startup)
        self.assertNotIn("BTC 15m 纸盘吃单", startup)
        live_start = format_startup("v3.9.1", default_strategies(arm_live=True))
        self.assertIn("🧪 纸盘持续运行 + 💰 实盘跟踪", live_start)
        self.assertIn("2实盘", live_start)
        missed = format_no_order("BTC 15m 17:45-18:00", "UP 模型 56.0% < 58%")
        self.assertEqual(missed, "🧪 纸盘 · ⚪ BTC 15m 17:45-18:00\n未下单 · UP 模型 56.0% < 58%")
        missed_fc = format_no_order(
            "BTC 15m 17:45-18:00",
            "UP 模型 56.0% < 60%",
            Forecast(side="UP", p_model=0.56, p_mm=0.55, alpha_tilt=0.008, ask=0.54, ev=0.007),
        )
        self.assertEqual(
            missed_fc,
            "🧪 纸盘 · ⚪ BTC 15m 17:45-18:00\n未下单 · UP 模型 56.0% < 60%",
        )
        self.assertNotIn("卖价", missed_fc)
        entry = format_entry("BTC 15m 17:45-18:00", "UP", 0.70, 10, 0.73, 1.2, 0, 90)
        self.assertIn("🧪 纸盘 · 🟢 BTC 15m 17:45-18:00", entry)
        self.assertIn("模拟吃 UP @70.0¢ · $10", entry)
        self.assertIn("模型 73% · EV +1.2¢", entry)
        self.assertNotIn("滑点", entry)
        self.assertNotIn("剩余", entry)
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
        self.assertIn("累计 2胜3负 $-4.20", settle)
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
        self.assertIn("没有新开仓或结算", quiet)
        self.assertIn("🧪 纸盘累计 2胜3负 $-4.20", quiet)

    def test_live_feedback_stays_separate_from_continuous_paper(self) -> None:
        specs = default_strategies(arm_live=True)
        startup = format_live_startup(
            specs=specs,
            collateral_usdc=42.5,
            available_usdc=40.5,
            stake_usdc=5.0,
        )
        self.assertIn("💰 实盘通道已连接", startup)
        self.assertIn("🧪 纸盘继续运行", startup)

        filled = format_live_fill(
            "BTC 15m 17:45-18:00",
            "UP",
            executed=True,
            status="filled",
            filled_usdc=5.0,
            avg_px=0.55,
        )
        rejected = format_live_fill(
            "BTC 15m 17:45-18:00",
            "UP",
            executed=False,
            status="fak_no_fill",
            reason="FAK 未成交",
        )
        self.assertTrue(filled.startswith("💰 实盘成交"))
        self.assertIn("💰⚠️ 实盘未成交", rejected)
        self.assertIn("🧪 纸盘继续运行", rejected)

        summary = {
            "wins": 2,
            "losses": 1,
            "realized_pnl_usdc": 3.2,
            "utc_daily_pnl_usdc": 1.4,
            "filled_open": 1,
            "open_exposure_usdc": 5.0,
            "collateral_usdc": 45.7,
        }
        settled = format_live_settle(
            window="BTC 15m 17:45-18:00",
            outcome="UP",
            pnl=4.4,
            summary=summary,
        )
        self.assertIn("💰 实盘结算", settled)
        self.assertIn("真实本单 $+4.40", settled)
        self.assertIn("实盘累计 2胜1负 $+3.20", settled)
        self.assertIn("💰 实盘赎回成功 · BTC", format_live_redeem("BTC", 45.7))

        digest = format_digest(
            run_tag="v3.11",
            opened=1,
            period_w=1,
            period_l=0,
            period_pnl=2.0,
            cum_w=8,
            cum_l=4,
            cum_pnl=9.0,
            live_summary=summary,
        )
        self.assertIn("🧪 纸盘累计 8胜4负 $+9.00", digest)
        self.assertIn("💰 实盘累计 2胜1负 $+3.20", digest)
        self.assertIn("💰 持仓 1笔/$5.00", digest)
        self.assertNotIn("纸盘累计 2胜1负", digest)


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
        # Strong negative alpha (-0.025) flips de-shrunk prob to DOWN
        # (p_down > 0.63 vs no_ask=0.60).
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
                svc._note_forecast(
                    w15, fc15, rank=32, passed=2, secs_left=400.0, ts=float(now - 400)
                )
                svc._note_no_order(w15, "DOWN 模型 57.5% < 60%", 32)
                svc._maybe_push_no_order(default_strategies(arm_live=True)[0], w15)
                self.assertEqual(len(sent), 1)
                self.assertIn("未下单 · DOWN 模型 57.5% < 60%", sent[0])
                self.assertNotIn("预测", sent[0])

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


class V312UntradedAlphaStrategyTests(unittest.TestCase):
    def test_bs_htf_5m_fires_on_bs_edge_and_15m_alignment(self) -> None:
        spec = StrategySpec(
            "eth-5m",
            "ETH",
            5,
            taker=True,
            taker_min_ev=0.015,
            p_mm_min=0.0,
            min_entry_price=0.45,
            max_entry_price=0.85,
            kind="bs-htf-5m",
            live=False,
        )
        strat = build_strategy(spec)

        # Aligned UP: p_bs=0.66 vs ask=0.60 (fee~0.24c -> ev~+5.76c >= 1.5c), htf_mid=0.60 >= 0.55
        # Notice p_model_raw is deliberately lower than taker_mm (negative alpha_tilt): ignored!
        ok_up = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=5,
                secs_left=50.0,  # allowed because bs-htf-5m min_secs_left=45s
                p_model_raw=0.40,
                taker_mm=0.50,
                taker_p=0.40,
                yes_ask=0.60,
                no_ask=0.41,
                fee_rate=0.01,
                extra={"p_bs": 0.66, "htf_mid": 0.60},
            )
        )
        self.assertIsNotNone(ok_up.taker)
        assert ok_up.taker is not None
        self.assertEqual(ok_up.taker.side, "UP")
        self.assertAlmostEqual(ok_up.taker.p_model, 0.66, places=4)
        self.assertEqual(ok_up.taker.extra["signal_kind"], "bs-htf-5m")

        # Unaligned 15m (htf_mid=0.50 neutral) blocks UP
        unaligned = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=5,
                secs_left=120.0,
                yes_ask=0.60,
                no_ask=0.41,
                fee_rate=0.01,
                extra={"p_bs": 0.66, "htf_mid": 0.50},
            )
        )
        self.assertIsNone(unaligned.taker)
        self.assertIn("未共振", unaligned.skip_reason)

        # Missing htf_mid blocks cleanly
        missing = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=5,
                secs_left=120.0,
                yes_ask=0.60,
                no_ask=0.41,
                fee_rate=0.01,
                extra={"p_bs": 0.66},
            )
        )
        self.assertIsNone(missing.taker)
        self.assertIn("15m", missing.skip_reason)

        # Aligned DOWN: p_bs=0.32 (p_down=0.68) vs no_ask=0.62, htf_mid=0.40 <= 0.45
        ok_dn = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=5,
                secs_left=150.0,
                yes_ask=0.39,
                no_ask=0.62,
                fee_rate=0.01,
                extra={"p_bs": 0.32, "htf_mid": 0.40},
            )
        )
        self.assertIsNotNone(ok_dn.taker)
        assert ok_dn.taker is not None
        self.assertEqual(ok_dn.taker.side, "DOWN")

        # Blackout UTC 2-3 still halts
        blackout = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=5,
                secs_left=150.0,
                hour_utc=2,
                yes_ask=0.60,
                no_ask=0.41,
                fee_rate=0.01,
                extra={"p_bs": 0.66, "htf_mid": 0.65},
            )
        )
        self.assertTrue(blackout.halt)
        self.assertIsNone(blackout.taker)

    def test_hi_fav_15m_gates_price_time_and_cross_rel(self) -> None:
        spec = StrategySpec(
            "eth-15m-hifav",
            "ETH",
            15,
            taker=True,
            min_entry_price=0.75,
            max_entry_price=0.85,
            cross_rel_min=-0.05,
            kind="hi-fav-15m",
            live=False,
            extra={"max_secs_left": 450.0},
        )
        strat = build_strategy(spec)

        # Early window (secs_left=600 > 450) does not fire
        early = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=15,
                secs_left=600.0,
                yes_ask=0.78,
                no_ask=0.23,
                extra={"p_bs": 0.80, "cross_rel_up": 0.01},
            )
        )
        self.assertIsNone(early.taker)

        # Mid-late [60-450s], ask=0.78, cross_rel=-0.02 >= -0.05 -> fires UP
        ok = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=15,
                secs_left=300.0,
                yes_ask=0.78,
                no_ask=0.23,
                extra={"p_bs": 0.80, "cross_rel_up": -0.02},
            )
        )
        self.assertIsNotNone(ok.taker)
        assert ok.taker is not None
        self.assertEqual(ok.taker.side, "UP")
        self.assertEqual(ok.taker.extra["signal_kind"], "hi-fav-15m")

        # Weak cross_rel (-0.08 < -0.05) blocks
        weak = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=15,
                secs_left=300.0,
                yes_ask=0.78,
                no_ask=0.23,
                extra={"p_bs": 0.80, "cross_rel_up": -0.08},
            )
        )
        self.assertIsNone(weak.taker)
        self.assertIn("相对强弱", weak.skip_reason)

        # Ask above 85c (0.87) blocks
        too_high = strat.decide(
            _input(
                symbol="ETH",
                horizon_min=15,
                secs_left=300.0,
                yes_ask=0.87,
                no_ask=0.14,
                extra={"p_bs": 0.90, "cross_rel_up": 0.02},
            )
        )
        self.assertIsNone(too_high.taker)

    def test_shadow_fallback_isolated_from_primary_and_mutex_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "paper.sqlite3")
            try:
                tables = {
                    r[0]
                    for r in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertIn("shadow_trades", tables)
            finally:
                con.close()

            svc = ReactivePaperService.__new__(ReactivePaperService)
            sh_spec = StrategySpec(
                "eth-15m-hifav",
                "ETH",
                15,
                taker=True,
                min_entry_price=0.75,
                max_entry_price=0.85,
                cross_rel_min=-0.05,
                kind="hi-fav-15m",
                live=False,
                extra={"max_secs_left": 450.0},
            )
            svc.shadow_strategies = {("ETH", 15): (sh_spec, build_strategy(sh_spec))}
            now = int(time.time())
            w_eth = ActiveWindow(
                slug="eth-updown-15m-100",
                symbol="ETH",
                horizon_min=15,
                start_epoch=now - 600,
                end_epoch=now + 300,
                yes_token_id="ey",
                no_token_id="en",
            )
            w_btc = ActiveWindow(
                slug="btc-updown-15m-100",
                symbol="BTC",
                horizon_min=15,
                start_epoch=now - 600,
                end_epoch=now + 300,
                yes_token_id="by",
                no_token_id="bn",
                open_taker_side="UP",
            )
            svc.windows = {("ETH", 15): w_eth, ("BTC", 15): w_btc}

            # Peer BTC already holds primary UP -> shadow ETH UP must see conflict
            self.assertEqual(svc._shadow_peer_conflict(w_eth, "UP"), "BTC")
            self.assertIsNone(svc._shadow_peer_conflict(w_eth, "DOWN"))

            # If primary ETH already entered, _evaluate_shadow_fallback resets streak and skips
            w_eth.taker_entries_count = 1
            w_eth.shadow_sig_side = "UP"
            w_eth.shadow_sig_streak = 1
            svc._evaluate_shadow_fallback(
                w_eth,
                _input(
                    symbol="ETH",
                    horizon_min=15,
                    secs_left=300.0,
                    yes_ask=0.78,
                    no_ask=0.23,
                    extra={"p_bs": 0.80, "cross_rel_up": 0.01},
                ),
                float(now),
                300.0,
            )
            self.assertIsNone(w_eth.shadow_sig_side)
            self.assertEqual(w_eth.shadow_sig_streak, 0)


class V313NonAlmachUpgradeTests(unittest.TestCase):
    def test_perp_bars_fallback_recovers_live_tbi_when_perp_1s_empty(self) -> None:
        from scripts.reactive_paper_service import MarketFeedState

        feed = MarketFeedState()
        base_min = 1_796_000_000 - (1_796_000_000 % 60)
        for sym in ("BTCUSDT", "ETHUSDT"):
            for i in range(320):
                t = base_min - (320 - i) * 60
                px = 100.0 + 0.01 * i
                feed.spot_bars[sym][t] = [px, px + 0.1, px - 0.1, px, 10.0, 5.0]
                feed.perp_bars[sym][t] = [px, px + 0.1, px - 0.1, px, 10.0, 5.0]
            # Current minute perp bar populated via REST, perp_1s intentionally empty
            feed.perp_bars[sym][base_min] = [103.2, 103.5, 103.1, 103.4, 250.0, 200.0]
            feed.last_spot[sym] = 103.4
            feed.last_perp[sym] = 103.4
        frames = feed.build_live_frames(base_min + 25)
        assert frames is not None
        self.assertAlmostEqual(float(frames["BTC"]["p_volume"].iloc[-1]), 250.0)
        self.assertAlmostEqual(float(frames["BTC"]["p_taker_buy_base"].iloc[-1]), 200.0)
        _, a_btc = ReactivePaperService._compute_all_features(frames)["BTC"]
        from predict.strategies.reactive_inplay.features import BAR_ALPHA_COLS

        tbi_1m = float(a_btc[-1, BAR_ALPHA_COLS.index("perp_tbi_1m")])
        # 2 * 200 / 250 - 1 = +0.6 (was hard-zeroed to 0.0 before v3.13.0!)
        self.assertAlmostEqual(tbi_1m, 0.6, places=5)

    def test_compute_all_features_intersects_misaligned_btc_eth_indices(self) -> None:
        import numpy as np
        import pandas as pd

        idx_btc = pd.date_range("2026-11-30", periods=320, freq="1min", tz="UTC")
        idx_eth = pd.date_range("2026-11-30 00:01:00", periods=320, freq="1min", tz="UTC")

        def _df(idx: pd.DatetimeIndex) -> pd.DataFrame:
            n = len(idx)
            px = np.linspace(100.0, 103.0, n)
            return pd.DataFrame(
                {
                    "open": px,
                    "high": px + 0.1,
                    "low": px - 0.1,
                    "close": px,
                    "volume": np.full(n, 10.0),
                    "p_volume": np.full(n, 10.0),
                    "p_taker_buy_base": np.full(n, 6.0),
                },
                index=idx,
            )

        out = ReactivePaperService._compute_all_features({"BTC": _df(idx_btc), "ETH": _df(idx_eth)})
        self.assertEqual(out["BTC"][0].shape[0], 319)
        self.assertEqual(out["ETH"][0].shape[0], 319)
        self.assertTrue(np.isfinite(out["BTC"][1]).all())
        self.assertTrue(np.isfinite(out["ETH"][1]).all())

    def test_paper_strategies_stay_unrestricted_by_peer_mutex_and_empty_blackout(self) -> None:
        svc = ReactivePaperService.__new__(ReactivePaperService)
        svc.catalog = StrategyCatalog(default_strategies(arm_live=False), armed=False)
        w_btc = ActiveWindow("btc-updown-15m-1000", "BTC", 15, 1000, 1900, "by", "bn")
        w_eth = ActiveWindow("eth-updown-15m-1000", "ETH", 15, 1000, 1900, "ey", "en")
        w_sol = ActiveWindow("sol-updown-15m-1000", "SOL", 15, 1000, 1900, "sy", "sn")
        w_eth.open_taker_side = "UP"
        svc.windows = {("BTC", 15): w_btc, ("ETH", 15): w_eth, ("SOL", 15): w_sol}
        self.assertIsNone(svc._same_epoch_peer_conflict(w_btc, "UP"))
        self.assertIsNone(svc._same_epoch_peer_conflict(w_sol, "UP"))

        no_blk = build_strategy(
            StrategySpec("eth-15m", "ETH", 15, kind="v38", extra={"blackout_utc_hours": []})
        )
        self.assertFalse(no_blk.decide(_input(symbol="ETH", hour_utc=2)).halt)
        self.assertFalse(no_blk.decide(_input(symbol="ETH", hour_utc=23)).halt)

    def test_v313_prob_temp_cur1m_and_blackout_gates(self) -> None:
        from scripts.reactive_live import live_max_price

        # v3.13 live_max_price gives +1c headroom when vwap <= ask_t0, still <= ask_t0 + SLIP_CAP
        self.assertEqual(live_max_price(0.56, 0.57), 0.57)
        self.assertEqual(live_max_price(0.56, 0.56), 0.57)
        self.assertEqual(live_max_price(0.57, 0.56), 0.57)

        spec = StrategySpec(
            "eth-15m",
            "ETH",
            15,
            min_entry_price=0.55,
            max_entry_price=0.85,
            kind="v38",
            extra={
                "prob_temp": 0.84,
                "cur1m_min_bps": -1.0,
                "blackout_utc_hours": [23, 0, 1, 2, 3],
            },
        )
        strat = build_strategy(spec)
        # Hour 23 is now blocked by per-strategy blackout_utc_hours
        self.assertTrue(strat.decide(_input(symbol="ETH", hour_utc=23)).halt)
        # Adverse cur_1m_ret_bps (-2.5bp < -1.0bp) blocks UP entry
        bad_c1m = strat.decide(
            _input(
                symbol="ETH",
                p_entry=0.68,
                p_model_raw=0.70,
                taker_mm=0.68,
                taker_p=0.68,
                yes_ask=0.60,
                extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "cur_1m_ret_bps": -2.5},
            )
        )
        self.assertIsNone(bad_c1m.taker)
        self.assertIn("当分1m动量", bad_c1m.skip_reason)
        # Healthy cur_1m_ret_bps (+1.0bp) passes and records prob_temp=0.84
        ok_c1m = strat.decide(
            _input(
                symbol="ETH",
                p_entry=0.68,
                p_model_raw=0.70,
                taker_mm=0.68,
                taker_p=0.68,
                yes_ask=0.60,
                extra={"dd_30s_up": 0.0, "dd_30s_down": 0.0, "cur_1m_ret_bps": 1.0},
            )
        )
        assert ok_c1m.taker is not None
        self.assertEqual(ok_c1m.taker.extra["prob_temp"], 0.84)

    def test_v313_macmini_config_invariants(self) -> None:
        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "macmini_multi_strategies.json")
        by_name = {s.name: s for s in specs}
        # Pruned dead strategies: sol-15m and btc-5m disabled; btc-15m is watch-only
        # and still feeds the hi-fav shadow.
        self.assertFalse(by_name["sol-15m"].enabled)
        self.assertFalse(by_name["btc-5m"].enabled)
        self.assertTrue(by_name["btc-15m"].enabled)
        self.assertFalse(by_name["btc-15m"].taker)
        self.assertFalse(by_name["btc-15m"].maker)
        self.assertEqual(by_name["btc-5m"].kind, "bs-htf-5m")
        self.assertEqual(by_name["eth-5m"].extra.get("min_secs_left"), 180.0)
        self.assertEqual(by_name["eth-15m"].extra.get("prob_temp"), 0.84)
        self.assertEqual(by_name["btc-15m"].extra.get("cur1m_min_bps"), -1.0)
        self.assertTrue(by_name["eth-15m"].enabled)
        self.assertTrue(by_name["eth-15m"].live)
        self.assertTrue(by_name["eth-5m"].enabled)
        self.assertFalse(by_name["eth-5m"].live)
        for name in ("btc-15m", "eth-15m", "eth-5m"):
            self.assertEqual(by_name[name].extra.get("blackout_utc_hours"), [])
        # Curated 3-strategy live roster: eth-15m + almach-eth-15m + almach-btc-5m
        self.assertTrue(by_name["almach-eth-15m"].live)
        self.assertTrue(by_name["almach-btc-5m"].live)
        self.assertFalse(by_name["almach-btc-15m"].live)
        self.assertFalse(by_name["almach-eth-5m"].live)


class V314FocusChannelsAndRetrainTests(unittest.TestCase):
    def test_star_focus_label_and_config_invariants(self) -> None:
        from scripts.reactive_framework import format_live_startup, format_startup
        from scripts.reactive_platform import is_starred, star_badge, star_tier, strategy_label

        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "macmini_multi_strategies.json")
        by_name = {s.name: s for s in specs}

        # Tier-2 (🌟🌟): curated 3-strategy orthogonal live roster
        for name in ("eth-15m", "almach-eth-15m", "almach-btc-5m"):
            self.assertEqual(star_tier(by_name[name]), 2)
            self.assertEqual(star_badge(by_name[name]), "🌟🌟")
            self.assertTrue(is_starred(by_name[name]))
            self.assertEqual(strategy_label(by_name[name]), f"🌟🌟{name}")

        # Tier-1 (⭐): watchlist / live reserve
        for name in ("almach-btc-15m", "almach-eth-5m"):
            self.assertEqual(star_tier(by_name[name]), 1)
            self.assertEqual(star_badge(by_name[name]), "⭐")
            self.assertTrue(is_starred(by_name[name]))
            self.assertEqual(strategy_label(by_name[name]), f"⭐{name}")

        self.assertTrue(by_name["eth-15m"].extra.get("maker3s_shadow"))
        self.assertTrue(by_name["eth-15m"].extra.get("maker_fak5s_shadow"))
        self.assertFalse(is_starred(by_name["btc-5m"]))
        self.assertFalse(is_starred(by_name["sol-15m"]))
        self.assertEqual(strategy_label(by_name["sol-15m"]), "sol-15m")
        # v3.16.0 W1/W2 causal parameter checks
        self.assertEqual(by_name["eth-15m"].min_entry_price, 0.50)
        self.assertEqual(by_name["eth-5m"].min_entry_price, 0.45)
        self.assertEqual(by_name["eth-5m"].extra.get("htf_mid_min"), 0.60)
        self.assertEqual(by_name["btc-5m"].min_entry_price, 0.65)
        self.assertEqual(by_name["btc-5m"].extra.get("htf_mid_min"), 0.65)
        self.assertEqual(by_name["almach-btc-5m"].extra.get("fav_min_px"), 0.78)
        self.assertEqual(by_name["almach-eth-5m"].extra.get("fav_min_px"), 0.78)
        self.assertEqual(by_name["almach-eth-5m"].extra.get("min_elapsed_5m"), 120.0)
        for name in ("almach-btc-5m", "almach-btc-15m", "almach-eth-5m", "almach-eth-15m"):
            self.assertEqual(by_name[name].stake_usd, 10.0)
            self.assertEqual(by_name[name].extra.get("cross_symbol_same_dir_scale"), 0.5)
        # DB strategy_name stays clean ASCII
        self.assertEqual(by_name["btc-5m"].name, "btc-5m")
        self.assertEqual(by_name["eth-15m"].name, "eth-15m")

        desc = describe(specs)
        self.assertIn("btc-15m:只看/$10", desc)
        self.assertIn("🌟🌟eth-15m:实盘/$10", desc)
        self.assertIn("🌟🌟almach-btc-5m:实盘/$10", desc)
        self.assertIn("🌟🌟almach-eth-15m:实盘/$10", desc)
        self.assertIn("⭐almach-btc-15m:吃+挂/$10", desc)
        self.assertIn("⭐almach-eth-5m:吃+挂/$10", desc)
        self.assertIn("btc-5m:关/$10", desc)
        self.assertIn("sol-15m:关/$10", desc)

        startup = format_startup("v3.16.0", specs)
        self.assertIn("策略 7启用 · 3实盘 · 2停用", startup)
        self.assertNotIn("almach-btc-5m", startup)
        live_banner = format_live_startup(
            specs=specs, collateral_usdc=20.0, available_usdc=18.0, stake_usdc=10.0
        )
        self.assertIn("[🌟🌟eth-15m]", live_banner)
        self.assertIn("[🌟🌟almach-eth-15m]", live_banner)
        self.assertIn("[🌟🌟almach-btc-5m]", live_banner)
        self.assertNotIn("[⭐almach-btc-15m]", live_banner)
        self.assertNotIn("[⭐almach-eth-5m]", live_banner)

        # ETH hi-fav blocks an early negative-EV trade (t=444s, p_bs=0.68 vs ask=0.77).
        eth_hifav = build_strategy(
            StrategySpec(
                "eth-15m-hifav",
                "ETH",
                15,
                min_entry_price=0.75,
                max_entry_price=0.85,
                cross_rel_min=-0.05,
                kind="hi-fav-15m",
                extra={
                    "max_secs_left": 360.0,
                    "p_bs_floor_gap": -0.02,
                    "cur1m_min_bps": -1.0,
                    "blackout_utc_hours": [],
                },
            )
        )
        # Blocked by max_secs_left=360
        self.assertIsNone(
            eth_hifav.decide(
                _input(
                    symbol="ETH",
                    secs_left=420.0,
                    yes_ask=0.77,
                    no_ask=0.24,
                    extra={"p_bs": 0.78, "cross_rel_up": 0.10, "cur_1m_ret_bps": 1.0},
                )
            ).taker
        )
        # Blocked by p_bs_floor_gap=-0.02 when p_bs=0.68 vs ask=0.77 (-9c neg-EV)
        self.assertIsNone(
            eth_hifav.decide(
                _input(
                    symbol="ETH",
                    secs_left=300.0,
                    yes_ask=0.77,
                    no_ask=0.24,
                    extra={"p_bs": 0.68, "cross_rel_up": 0.10, "cur_1m_ret_bps": 1.0},
                )
            ).taker
        )
        # Passes when <=360s and p_bs >= ask - 0.02
        self.assertIsNotNone(
            eth_hifav.decide(
                _input(
                    symbol="ETH",
                    secs_left=300.0,
                    yes_ask=0.77,
                    no_ask=0.24,
                    extra={"p_bs": 0.76, "cross_rel_up": 0.10, "cur_1m_ret_bps": 1.0},
                )
            ).taker
        )

    def test_maker3s_shadow_strict_fill_and_no_chase_miss(self) -> None:
        import asyncio
        import json

        from scripts.reactive_paper_service import ActiveWindow, OrderbookLadder, _init_db

        with tempfile.TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "p.sqlite3")
            svc = object.__new__(ReactivePaperService)
            svc.con = con
            svc.run_tag = "v3.14.0"
            svc.books = {}

            spec = StrategySpec(
                "eth-15m",
                "ETH",
                15,
                stake_usd=10.0,
                min_entry_price=0.55,
                max_entry_price=0.85,
                kind="v38",
                extra={"starred": True, "maker3s_shadow": True},
            )
            now = int(time.time())
            def _mk_lad(bid_px: float, ask_px: float) -> OrderbookLadder:
                lad = OrderbookLadder()
                lad.set_full(
                    [{"price": str(bid_px), "size": "50.0"}],
                    [{"price": str(ask_px), "size": "50.0"}],
                    float(now),
                )
                return lad

            # Case 1: strict penetration (ask 0.61 < bid_t0 0.62) -> fills @ 0.62 with 0% fee
            w1 = ActiveWindow(
                slug="eth-updown-15m-fill",
                symbol="ETH",
                horizon_min=15,
                start_epoch=now - 300,
                end_epoch=now + 600,
                yes_token_id="ty1",
                no_token_id="tn1",
            )
            svc.books["ty1"] = _mk_lad(0.60, 0.61)
            asyncio.run(
                svc._execute_maker3s_shadow(
                    spec,
                    w1,
                    "UP",
                    "ty1",
                    0.70,
                    0.64,
                    0.62,
                    600.0,
                    {"cur_1m_ret_bps": 1.2},
                    post_latency_s=0.0,
                    wait_s=0.05,
                    poll_s=0.01,
                )
            )
            self.assertTrue(w1.maker3s_filled)
            row = con.execute(
                "SELECT strategy_name, kind, fill_px_1200ms, fill_shares, fill_cost_usd, "
                "slip_1200ms_c, extra_json FROM shadow_trades WHERE slug=?",
                (w1.slug,),
            ).fetchone()
            assert row is not None
            self.assertEqual(row[0], "eth-15m-maker3s")
            self.assertEqual(row[1], "v38-maker3s")
            self.assertAlmostEqual(float(row[2]), 0.62)
            self.assertAlmostEqual(float(row[3]), 10.0 / 0.62, places=5)
            self.assertAlmostEqual(float(row[4]), 10.0)
            self.assertAlmostEqual(float(row[5]), -2.0, places=4)
            ex = json.loads(row[6])
            self.assertEqual(ex["role"], "MAKER")
            self.assertTrue(ex["starred"])

            # Case 2: book stays at 0.62 (touch only, not strictly < 0.62) -> miss, no FAK chase
            w2 = ActiveWindow(
                slug="eth-updown-15m-miss",
                symbol="ETH",
                horizon_min=15,
                start_epoch=now - 300,
                end_epoch=now + 600,
                yes_token_id="ty2",
                no_token_id="tn2",
            )
            svc.books["ty2"] = _mk_lad(0.61, 0.62)
            asyncio.run(
                svc._execute_maker3s_shadow(
                    spec,
                    w2,
                    "UP",
                    "ty2",
                    0.70,
                    0.64,
                    0.62,
                    600.0,
                    None,
                    post_latency_s=0.0,
                    wait_s=0.03,
                    poll_s=0.01,
                )
            )
            self.assertFalse(w2.maker3s_filled)
            cnt = con.execute(
                "SELECT COUNT(*) FROM shadow_trades WHERE slug=?", (w2.slug,)
            ).fetchone()[0]
            self.assertEqual(cnt, 0)
            con.close()

    def test_hifav_maker_fak_shadow_passive_and_fak_fallback(self) -> None:
        import asyncio
        import json

        from scripts.reactive_paper_service import ActiveWindow, OrderbookLadder, _init_db

        with tempfile.TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "p.sqlite3")
            svc = object.__new__(ReactivePaperService)
            svc.con = con
            svc.run_tag = "v3.14.0"
            svc.books = {}

            sh_spec = StrategySpec(
                "btc-15m-hifav",
                "BTC",
                15,
                stake_usd=10.0,
                min_entry_price=0.75,
                max_entry_price=0.85,
                kind="hi-fav-15m",
                extra={"starred": True},
            )
            now = int(time.time())
            def _mk_lad(bid_px: float, ask_px: float) -> OrderbookLadder:
                lad = OrderbookLadder()
                lad.set_full(
                    [{"price": str(bid_px), "size": "50.0"}],
                    [{"price": str(ask_px), "size": "50.0"}],
                    float(now),
                )
                return lad

            # Case 1: passive strict fill (ask 0.77 < bid_t0 0.78) -> MAKER 0% fee
            w1 = ActiveWindow(
                slug="btc-updown-15m-mf-maker",
                symbol="BTC",
                horizon_min=15,
                start_epoch=now - 500,
                end_epoch=now + 400,
                yes_token_id="by1",
                no_token_id="bn1",
            )
            svc.books["by1"] = _mk_lad(0.76, 0.77)
            asyncio.run(
                svc._execute_hifav_maker_fak_shadow(
                    sh_spec,
                    w1,
                    "UP",
                    "by1",
                    0.82,
                    0.79,
                    0.78,
                    400.0,
                    None,
                    post_latency_s=0.0,
                    wait_s=0.04,
                    poll_s=0.01,
                )
            )
            self.assertTrue(w1.shadow_mf_filled)
            r1 = con.execute(
                "SELECT strategy_name, kind, fill_px_1200ms, fill_shares, extra_json "
                "FROM shadow_trades WHERE slug=?",
                (w1.slug,),
            ).fetchone()
            assert r1 is not None
            self.assertEqual(r1[0], "btc-15m-hifav-mf")
            self.assertEqual(r1[1], "hi-fav-15m-mf")
            self.assertAlmostEqual(float(r1[2]), 0.78)
            self.assertAlmostEqual(float(r1[3]), 10.0 / 0.78, places=5)
            self.assertEqual(json.loads(r1[4])["role"], "MAKER")

            # Case 2: book runs up to 0.80 (within +1.5c slip of ask_t0=0.79) -> FAK TAKER fallback
            w2 = ActiveWindow(
                slug="btc-updown-15m-mf-fak",
                symbol="BTC",
                horizon_min=15,
                start_epoch=now - 500,
                end_epoch=now + 400,
                yes_token_id="by2",
                no_token_id="bn2",
            )
            svc.books["by2"] = _mk_lad(0.79, 0.80)
            asyncio.run(
                svc._execute_hifav_maker_fak_shadow(
                    sh_spec,
                    w2,
                    "UP",
                    "by2",
                    0.82,
                    0.79,
                    0.78,
                    400.0,
                    None,
                    post_latency_s=0.0,
                    wait_s=0.03,
                    poll_s=0.01,
                )
            )
            self.assertTrue(w2.shadow_mf_filled)
            r2 = con.execute(
                "SELECT fill_px_1200ms, fill_shares, slip_1200ms_c, extra_json "
                "FROM shadow_trades WHERE slug=?",
                (w2.slug,),
            ).fetchone()
            assert r2 is not None
            self.assertAlmostEqual(float(r2[0]), 0.80)
            self.assertLess(float(r2[1]), 10.0 / 0.80)  # taker fee deducted
            self.assertAlmostEqual(float(r2[2]), 1.0, places=4)
            self.assertEqual(json.loads(r2[3])["role"], "TAKER")
            con.close()

    def test_auto_retrain_helpers_and_hot_reload_detection(self) -> None:
        from unittest.mock import patch

        from scripts.auto_retrain_models import _parse_targets, _rows_to_frame

        self.assertEqual(
            _parse_targets("btc:15, eth:5, sol:15"),
            [("btc", 15), ("eth", 5), ("sol", 15)],
        )
        df = _rows_to_frame(
            [
                [
                    1_700_000_000_000,
                    "100.0",
                    "101.0",
                    "99.5",
                    "100.5",
                    "12.5",
                    1_700_000_059_999,
                    "1250.0",
                    42,
                    "7.0",
                    "700.0",
                    "0",
                ]
            ]
        )
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(float(df["close"].iloc[0]), 100.5)
        self.assertEqual(int(df["trades"].iloc[0]), 42)

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            meta = mdir / "eth_15m_meta.json"
            meta.write_text('{"val_end": "old"}', encoding="utf-8")
            svc = object.__new__(ReactivePaperService)
            svc.model_dir = mdir
            old_b = type("B", (), {"meta": {"val_end": "old", "val_dll_alpha": 0.001}})()
            new_b = type("B", (), {"meta": {"val_end": "new", "val_dll_alpha": 0.002}})()
            svc.bundles = {("ETH", 15): old_b}
            svc._bundle_mtimes = {("ETH", 15): meta.stat().st_mtime - 5.0}
            svc._last_model_check_ts = 0.0
            with patch(
                "scripts.reactive_paper_service.load_reactive_bundle", return_value=new_b
            ) as mock_load:
                reloaded = svc._refresh_models(1000.0, interval_sec=60.0)
            self.assertEqual(reloaded, 1)
            mock_load.assert_called_once_with(mdir, "eth", 15)
            self.assertIs(svc.bundles[("ETH", 15)], new_b)

    def test_v316_v38_mf5s_and_peer_same_dir_discount(self) -> None:
        import asyncio
        import json

        from scripts.reactive_paper_service import ActiveWindow, OrderbookLadder, _init_db
        from scripts.reactive_portfolio_runtime import LiveExecutionRuntime

        with tempfile.TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "p.sqlite3")
            svc = object.__new__(ReactivePaperService)
            svc.con = con
            svc.run_tag = "v3.16.0"
            svc.books = {}
            spec = StrategySpec(
                "eth-15m",
                "ETH",
                15,
                stake_usd=10.0,
                min_entry_price=0.50,
                max_entry_price=0.85,
                kind="v38",
                extra={"starred": True, "star_tier": 2, "maker_fak5s_shadow": True},
            )
            now = int(time.time())
            lad = OrderbookLadder()
            lad.set_full(
                [{"price": "0.60", "size": "50.0"}],
                [{"price": "0.62", "size": "50.0"}],
                float(now),
            )
            w = ActiveWindow(
                slug="eth-updown-15m-mf5s",
                symbol="ETH",
                horizon_min=15,
                start_epoch=now - 200,
                end_epoch=now + 700,
                yes_token_id="ey1",
                no_token_id="en1",
            )
            svc.books["ey1"] = lad
            # No strict cross at bid=0.61: fall back to FAK @0.62 within 1.5c slip.
            asyncio.run(
                svc._execute_v38_maker_fak5s_shadow(
                    spec,
                    w,
                    "UP",
                    "ey1",
                    0.70,
                    0.61,
                    0.60,
                    700.0,
                    None,
                    post_latency_s=0.0,
                    wait_s=0.03,
                    poll_s=0.01,
                    fak_slip_cap_c=1.50,
                )
            )
            self.assertTrue(w.maker_fak5s_filled)
            row = con.execute(
                "SELECT strategy_name, kind, fill_px_1200ms, extra_json "
                "FROM shadow_trades WHERE slug=?",
                (w.slug,),
            ).fetchone()
            assert row is not None
            self.assertEqual(row[0], "eth-15m-v38-mf5s")
            self.assertEqual(row[1], "v38-mf5s")
            self.assertAlmostEqual(float(row[2]), 0.62)
            self.assertEqual(json.loads(row[3])["role"], "TAKER")
            con.close()

        # Peer same-direction exposure is detected across symbol engines.
        rt = object.__new__(LiveExecutionRuntime)
        btc_eng = type("E", (), {"symbol": "BTC", "net_delta_usd": 10.0})()
        rt._engines = {("almach-btc-15m", "btc-updown-15m-100"): ("almach", btc_eng)}
        rt._open_orders = {}
        rt._win_meta = {"btc-updown-15m-100": {"end_epoch": 2000}}
        self.assertTrue(rt._has_peer_symbol_same_direction("ETH", "UP", 1500.0))
        self.assertFalse(rt._has_peer_symbol_same_direction("ETH", "DOWN", 1500.0))
        self.assertFalse(rt._has_peer_symbol_same_direction("BTC", "UP", 1500.0))
        self.assertFalse(rt._has_peer_symbol_same_direction("ETH", "UP", 2100.0))


class V316ClobStallFixTests(unittest.TestCase):
    def test_init_db_sets_wal_normal_busy_timeout_cache_and_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "paper.sqlite3"
            con = _init_db(db_path)
            try:
                jm = str(con.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
                sync = int(con.execute("PRAGMA synchronous;").fetchone()[0])
                busy = int(con.execute("PRAGMA busy_timeout;").fetchone()[0])
                cache = int(con.execute("PRAGMA cache_size;").fetchone()[0])
                temp_store = int(con.execute("PRAGMA temp_store;").fetchone()[0])
                auto_ckpt = int(con.execute("PRAGMA wal_autocheckpoint;").fetchone()[0])
                self.assertEqual(jm, "wal")
                self.assertEqual(sync, 1)  # NORMAL
                self.assertGreaterEqual(busy, 5000)
                self.assertLessEqual(cache, -65536)
                self.assertEqual(temp_store, 2)  # MEMORY
                self.assertEqual(auto_ckpt, 0)
                indexes = {
                    row[0]
                    for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='index'"
                    ).fetchall()
                }
                for expected in (
                    "idx_windows_unsettled",
                    "idx_windows_end_epoch",
                    "idx_taker_slug",
                    "idx_taker_run_tag",
                    "idx_maker_slug",
                    "idx_maker_run_tag",
                    "idx_forecasts_run_tag",
                    "idx_shadow_run_tag",
                ):
                    self.assertIn(expected, indexes)
                # Off-loop passive WAL checkpoint helper runs cleanly without locking
                res = ReactivePaperService._checkpoint_wal_passive(db_path)
                self.assertIsNotNone(res)
            finally:
                con.close()

    def test_log_digest_bounds_market_ticks_query_and_runs_fast(self) -> None:
        from scripts.reactive_paper_service import MarketFeedState

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "digest.sqlite3"
            con = _init_db(db_path)
            try:
                # Populate 50,000 market_ticks: old rows lambda_mm=0.10, latest 2000 lambda_mm=1.20
                old_rows = [
                    (
                        1_700_000_000.0 + i,
                        "btc-updown-15m-1700000000",
                        "BTC",
                        15,
                        300.0,
                        90000.0,
                        0.5,
                        0.5,
                        0.55,
                        0.50,
                        0.51,
                        0.49,
                        0.50,
                        0.505,
                        1.0,
                        0.10,
                        0.0,
                        0.0,
                    )
                    for i in range(48_000)
                ]
                recent_rows = [
                    (
                        1_700_050_000.0 + i,
                        "btc-updown-15m-1700050000",
                        "BTC",
                        15,
                        300.0,
                        90000.0,
                        0.5,
                        0.5,
                        0.55,
                        0.50,
                        0.51,
                        0.49,
                        0.50,
                        0.505,
                        1.0,
                        1.20,
                        0.0,
                        0.0,
                    )
                    for i in range(2_000)
                ]
                sql_ins = (
                    "INSERT INTO market_ticks(ts, slug, symbol, horizon_min, secs_to_end, "
                    "spot_now, p_bs_rt, p_mm_rt, p_model, yes_bid, yes_ask, no_bid, no_ask, "
                    "mid_yes, spread_c, lambda_mm, eth_d_slope_5s, btc_tbi_15s) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
                )
                con.executemany(sql_ins, old_rows)
                con.executemany(sql_ins, recent_rows)
                con.commit()

                # Verify query plan uses primary-key range seek (not full table scan)
                plan = " ".join(
                    str(r[-1])
                    for r in con.execute(
                        "EXPLAIN QUERY PLAN "
                        "SELECT AVG(lambda_mm) FROM market_ticks "
                        "WHERE id > (SELECT COALESCE(MAX(id), 0) - 2000 FROM market_ticks) "
                        "AND lambda_mm BETWEEN -1.0 AND 2.0"
                    ).fetchall()
                )
                self.assertIn("SEARCH MARKET_TICKS USING INTEGER PRIMARY KEY", plan.upper())

                svc = object.__new__(ReactivePaperService)
                svc.con = con
                svc.db_path = db_path
                svc.run_tag = "v3.16.0-test"
                svc.feed = MarketFeedState()
                svc.live = None
                svc.catalog = StrategyCatalog(default_strategies())
                sent: list[str] = []
                svc.push = Push(sent.append)

                with self.assertLogs("reactive_paper", level="INFO") as cm:
                    t0 = time.perf_counter()
                    svc._log_digest()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                self.assertLess(elapsed_ms, 150.0)
                self.assertEqual(len(sent), 1)
                # Tail 2000 rows all have lambda_mm=1.20 (full scan would average ~0.14)
                self.assertTrue(any("lam_mm=1.20" in line for line in cm.output))
            finally:
                con.close()

    def test_series_recorder_chunked_flush_and_rollback_safety(self) -> None:
        import sqlite3

        from scripts.live_series import SeriesRecorder, ensure_series_schema, load_feed

        con = sqlite3.connect(":memory:")
        try:
            ensure_series_schema(con)
            rec = SeriesRecorder()
            for i in range(10):
                rec.record_perp("BTCUSDT", 90000.0 + i, 1_700_000_000_000 + i * 1000, 100.0 + i)
            self.assertEqual(len(rec), 10)
            self.assertEqual(rec.flush_quiet(con, max_rows=4), 4)
            self.assertEqual(len(rec), 6)
            self.assertEqual(rec.flush_quiet(con, max_rows=4), 4)
            self.assertEqual(len(rec), 2)
            self.assertEqual(rec.flush_quiet(con, max_rows=4), 2)
            self.assertEqual(len(rec), 0)
            events = load_feed(con)
            self.assertEqual(len(events), 10)
            self.assertEqual([e.payload["price"] for e in events], [90000.0 + i for i in range(10)])

            # Rollback safety: failing flush restores buffer and leaves connection clean
            rec.record_perp("BTCUSDT", 91000.0, 1_700_000_020_000, 200.0)
            rec._buf.append(("INSERT INTO nonexistent_table VALUES (?)", (1,)))
            self.assertEqual(rec.flush_quiet(con), 0)
            self.assertFalse(con.in_transaction)
            self.assertEqual(len(rec), 2)
            # Remove bad statement and verify subsequent flush succeeds cleanly
            rec._buf.pop()
            self.assertEqual(rec.flush_quiet(con), 1)
            self.assertEqual(len(load_feed(con)), 11)
        finally:
            con.close()

    def test_numpy_d_slope_5s_matches_pandas_reference(self) -> None:
        import math

        import numpy as np
        import pandas as pd

        from scripts.reactive_paper_service import MarketFeedState

        feed = MarketFeedState()
        now_sec = 1_700_000_500
        rng = np.random.default_rng(42)
        px = 3000.0
        for s in range(now_sec - 300, now_sec + 1):
            px *= float(np.exp(rng.normal(0.0, 0.0005)))
            feed.spot_1s["ETHUSDT"][s] = [px, px, px, px, 1.0, 0.5]
        feed.last_spot["ETHUSDT"] = px

        got = feed.get_asset_d_slope_5s("ETH", now_sec)
        prices = [feed.spot_1s["ETHUSDT"][s][3] for s in range(now_sec - 300, now_sec + 1)]
        ser = pd.Series(prices, dtype=float)
        r1 = np.log(ser / ser.shift(1))
        v5m = max(float(r1.std()), 1e-6)
        ema5 = ser.ewm(span=5, adjust=False).mean()
        s5 = (np.log(ema5 / ema5.shift(1)) / v5m).clip(-6.0, 6.0)
        expected = float(np.clip(s5.iloc[-1] - s5.iloc[-4], -6.0, 6.0))
        self.assertTrue(math.isfinite(got))
        self.assertAlmostEqual(got, expected, places=11)
