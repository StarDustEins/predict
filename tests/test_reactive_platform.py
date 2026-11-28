import json
import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path

from scripts.reactive_framework import (
    Input,
    Output,
    Push,
    Strategy,
    TakerIntent,
    build_strategy,
    register,
)
from scripts.reactive_paper_service import _init_db, taker_entry_signal
from scripts.reactive_platform import (
    ProcessAlreadyRunning,
    ProcessLock,
    StrategyCatalog,
    StrategySpec,
    default_strategies,
    describe,
    load_strategies,
    strategy_from_obj,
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
        self.assertEqual(spec.p_model_min, 0.62)
        self.assertEqual(spec.max_ev, 0.04)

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
            [(s.name, s.taker, s.maker, s.maker_min_ev) for s in specs],
            [
                ("btc-15m", True, False, 0.035),
                ("eth-15m", True, False, 0.035),
                ("eth-5m", False, False, 0.055),
            ],
        )
        self.assertIn("eth-5m:只看/", describe(specs))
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
        self.assertIsNone(build_strategy(spec).decide(_input()).taker)
        loose = StrategySpec(
            "btc-15m", "BTC", 15, p_model_min=0.55, extra={"sleeve": "pilot"}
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


class TakerGateTests(unittest.TestCase):
    def test_p_model_min_is_per_call(self) -> None:
        args = (0.60, 0.58, 0.45, 0.01, 0.012, 0.0)
        self.assertIsNone(taker_entry_signal(*args))
        signal = taker_entry_signal(*args, p_model_min=0.55)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal[0], "UP")
        self.assertIsNone(taker_entry_signal(*args, p_model_min=0.55, max_ev=0.01))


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
