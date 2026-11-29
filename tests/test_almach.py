"""Unit and integration tests for the Almach replica strategy."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from polymarket import AcceptedOrder
from typer.testing import CliRunner

from predict.cli import app
from predict.strategies.almach import (
    AlmachConfig,
    AlmachTick,
    AlmachWindowEngine,
    estimate_flb_fair_prob,
    replay_live_series,
)
from predict.strategies.almach.engine import build_almach_engine, config_from_spec
from scripts.reactive_framework import (
    Input,
    Push,
    build_strategy,
    format_digest,
    format_entry,
    format_exit,
    format_live_fill,
    format_live_settle,
    format_maker_fill,
    format_no_order,
    format_settle,
    format_startup,
    format_strategy_fill,
    format_strategy_merge,
    format_strategy_settle,
    strategy_kinds,
)
from scripts.reactive_live import assert_live_config
from scripts.reactive_platform import StrategyCatalog, StrategySpec, load_strategies
from scripts.reactive_portfolio_runtime import (
    LiveExecutionRuntime,
    PaperExecutionRuntime,
    PortfolioTick,
    is_portfolio_kind,
    register_portfolio,
)


def _tick(**overrides: object) -> AlmachTick:
    base: dict[str, object] = dict(
        ts=1000.0,
        slug="btc-updown-5m-900",
        symbol="BTC",
        horizon_min=5,
        secs_left=200.0,
        spot_now=60_020.0,
        spot_open=60_000.0,
        p_bs_up=0.84,
        p_model_up=0.84,
        yes_bid=0.82,
        yes_ask=0.83,
        no_bid=0.17,
        no_ask=0.18,
        ret3_bps=1.0,
        slope_5s=0.15,
        fee_rate=0.05,
    )
    base.update(overrides)
    return AlmachTick(**base)  # type: ignore[arg-type]


class AlmachEngineTests(unittest.TestCase):
    def test_opening_blackout_blocks_early_entries(self) -> None:
        cfg = AlmachConfig(min_elapsed_5m=30.0)
        eng = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        # 5m 窗口刚开盘 10 秒（secs_left=290），必须拒绝挂单和吃单
        actions = eng.on_tick(_tick(secs_left=290.0, ret3_bps=6.0, slope_5s=0.4))
        self.assertEqual(actions, [])
        self.assertEqual(eng.active_quotes, {})

    def test_favorite_maker_posts_and_cancels_on_adverse_move(self) -> None:
        cfg = AlmachConfig(enable_mom_taker=False, cancel_ret3_bps=4.0)
        eng = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        actions = eng.on_tick(_tick(ts=1000.0, secs_left=200.0))
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].kind, "POST_MAKER_BUY")
        self.assertEqual(actions[0].side, "UP")
        self.assertEqual(actions[0].tag, "fav_maker")
        self.assertIn("UP", eng.active_quotes)

        # 现货 3 秒反向急跌 -5bp，应立即撤单防逆向选择
        cancel_actions = eng.on_tick(_tick(ts=1003.0, secs_left=197.0, ret3_bps=-5.0))
        self.assertTrue(any(a.kind == "CANCEL_MAKER" and a.side == "UP" for a in cancel_actions))
        self.assertNotIn("UP", eng.active_quotes)

    def test_buy_only_take_profit_and_mid_window_merge_conservation(self) -> None:
        cfg = AlmachConfig(enable_mom_taker=False, tp_opp_max_px=0.04, min_merge_shares=5.0)
        eng = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        # 先在 0.80 买入 25 股 Up（成本 $20）
        eng.apply_fill(
            ts=1050.0,
            elapsed_sec=150.0,
            side="UP",
            role="MAKER",
            tag="fav_maker",
            price=0.80,
            shares=25.0,
            fee_rate=0.05,
            fair_prob=0.85,
            ev=0.05,
        )
        # 对侧 Down 跌至 0.03，触发锁利挂单买 Down（永不 SELL）
        actions = eng.on_tick(
            _tick(
                ts=1100.0,
                secs_left=100.0,
                p_bs_up=0.97,
                p_model_up=0.97,
                yes_bid=0.96,
                yes_ask=0.97,
                no_bid=0.03,
                no_ask=0.04,
            )
        )
        tp_acts = [a for a in actions if a.kind == "POST_MAKER_BUY" and a.tag == "tp_opp_maker"]
        self.assertEqual(len(tp_acts), 1)
        self.assertEqual(tp_acts[0].side, "DOWN")
        self.assertLessEqual(tp_acts[0].price, 0.04)

        # 模拟 25 股 Down 在 0.03 成交（成本 $0.75）
        eng.apply_fill(
            ts=1105.0,
            elapsed_sec=155.0,
            side="DOWN",
            role="MAKER",
            tag="tp_opp_maker",
            price=0.03,
            shares=25.0,
            fee_rate=0.05,
            fair_prob=0.03,
            ev=0.17,
        )
        # 下一 tick 立即触发盘中 MERGE
        merge_acts = eng.on_tick(_tick(ts=1106.0, secs_left=94.0))
        self.assertTrue(any(a.kind == "MERGE" for a in merge_acts))
        m_evt = eng.apply_merge(ts=1106.0, elapsed_sec=156.0)
        self.assertIsNotNone(m_evt)
        assert m_evt is not None
        self.assertAlmostEqual(m_evt.matched_shares, 25.0, places=4)
        self.assertAlmostEqual(m_evt.pair_cost, 0.83, places=4)
        self.assertAlmostEqual(m_evt.realized_pnl_usdc, 25.0 * 0.17, places=4)
        self.assertAlmostEqual(eng.current_tied_capital, 0.0, places=6)

        # 无论最终谁赢，Merge 锁定的利润严格守恒！
        s_up = eng.settle(up_won=True)
        self.assertAlmostEqual(s_up.net_pnl_usdc, 4.25, places=4)
        self.assertAlmostEqual(s_up.recycled_usdc, 25.0, places=4)

    def test_flip_hedge_and_strict_risk_cap(self) -> None:
        cfg = AlmachConfig(
            enable_mom_taker=False,
            flip_min_px=0.74,
            flip_max_px=0.95,
            flip_min_prob=0.78,
            max_window_usdc=60.0,
        )
        eng = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        eng.apply_fill(
            ts=1040.0,
            elapsed_sec=140.0,
            side="UP",
            role="MAKER",
            tag="fav_maker",
            price=0.76,
            shares=25.0,
            fee_rate=0.05,
            fair_prob=0.80,
            ev=0.04,
        )
        # 行情反转，现货跌破开盘 -5bp，Down 涨至 0.82
        actions = eng.on_tick(
            _tick(
                ts=1110.0,
                secs_left=90.0,
                spot_now=59_960.0,
                spot_open=60_000.0,
                p_bs_up=0.14,
                p_model_up=0.14,
                yes_bid=0.17,
                yes_ask=0.18,
                no_bid=0.82,
                no_ask=0.83,
                ret3_bps=-1.0,
            )
        )
        flips = [a for a in actions if a.tag == "flip_maker"]
        self.assertEqual(len(flips), 1)
        self.assertEqual(flips[0].side, "DOWN")
        # 严格校验单场资金上限
        self.assertLessEqual(
            eng.current_tied_capital + flips[0].shares * flips[0].price,
            cfg.max_window_usdc + 0.01,
        )

    def test_momentum_taker_fires_only_on_strong_confluence(self) -> None:
        cfg = AlmachConfig(enable_fav_maker=False, taker_min_ev=0.02, taker_min_ret3_bps=3.5)
        eng = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        # 动量不足时不吃单
        quiet = eng.on_tick(_tick(p_bs_up=0.82, p_model_up=0.82, yes_ask=0.75, ret3_bps=1.0))
        self.assertEqual(quiet, [])
        # 强动量 + 正边际时触发 Taker
        fire = eng.on_tick(
            _tick(p_bs_up=0.84, p_model_up=0.84, yes_ask=0.75, ret3_bps=5.0, slope_5s=0.3)
        )
        takers = [a for a in fire if a.kind == "TAKER_BUY"]
        self.assertEqual(len(takers), 1)
        self.assertEqual(takers[0].side, "UP")
        self.assertEqual(takers[0].tag, "mom_taker")

    def test_flb_calibration_is_bounded_and_symmetric(self) -> None:
        cfg = AlmachConfig(flb_strength=0.20, flb_max_boost=0.035)
        p_up = estimate_flb_fair_prob(
            p_base_up=0.82, market_mid_up=0.84, elapsed_ratio=0.7, cfg=cfg
        )
        p_dn = estimate_flb_fair_prob(
            p_base_up=0.18, market_mid_up=0.16, elapsed_ratio=0.7, cfg=cfg
        )
        self.assertGreater(p_up, 0.82)
        self.assertLessEqual(p_up - 0.82, 0.035 + 1e-9)
        self.assertAlmostEqual(p_up + p_dn, 1.0, places=6)

    def test_v3_utc_toxic_hour_filter_and_late_window_expiry_cancel(self) -> None:
        cfg = AlmachConfig.preset("v3")
        eng = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        # UTC 00:10 (ts=600) 位于毒流时段 (23, 0, 1, 2)，必须阻止新开仓
        blocked = eng.on_tick(_tick(ts=600.0, secs_left=120.0))
        self.assertEqual(blocked, [])
        # UTC 16:00 (ts=16*3600 + 100) 正常美盘时段且 5m 在 0.82 >= 0.80 允许挂单
        ok = eng.on_tick(_tick(ts=16 * 3600.0 + 100.0, secs_left=10.0))
        self.assertTrue(any(a.kind == "POST_MAKER_BUY" and a.tag == "fav_maker" for a in ok))
        # secs_left=2.0 < cancel_all_secs_left=3.0 强制全撤防 >=300s 毒流
        cancels = eng.on_tick(_tick(ts=16 * 3600.0 + 108.0, secs_left=2.0))
        self.assertTrue(any(a.kind == "CANCEL_MAKER" for a in cancels))
        self.assertEqual(eng.active_quotes, {})

    def test_v3_horizon_5m_band_and_flip_loss_merge_lock(self) -> None:
        cfg = AlmachConfig.preset("v3")
        eng5 = AlmachWindowEngine("btc-updown-5m-900", "BTC", 5, cfg)
        ts_us = 16 * 3600.0 + 100.0
        # 5m 在 0.76 (< fav_min_px_5m=0.80) 必须拒绝开仓；15m 在 0.76 则允许
        res5 = eng5.on_tick(
            _tick(
                ts=ts_us,
                secs_left=150.0,
                p_bs_up=0.79,
                p_model_up=0.79,
                yes_bid=0.76,
                yes_ask=0.77,
            )
        )
        self.assertEqual(res5, [])
        eng15 = AlmachWindowEngine("btc-updown-15m-900", "BTC", 15, cfg)
        res15 = eng15.on_tick(
            _tick(
                ts=ts_us,
                slug="btc-updown-15m-900",
                horizon_min=15,
                secs_left=600.0,
                p_bs_up=0.79,
                p_model_up=0.79,
                yes_bid=0.76,
                yes_ask=0.77,
            )
        )
        self.assertTrue(any(a.kind == "POST_MAKER_BUY" and a.tag == "fav_maker" for a in res15))

        # 模拟一次亏损 Merge（pair_cost = 0.82 + 0.80 = 1.62 > 1.0），窗口应立即锁死防连环拉锯
        eng5.apply_fill(
            ts=ts_us, elapsed_sec=100.0, side="UP", role="MAKER", tag="fav_maker",
            price=0.82, shares=15.0, fee_rate=0.05, fair_prob=0.84, ev=0.02,
        )
        eng5.apply_fill(
            ts=ts_us + 20.0, elapsed_sec=120.0, side="DOWN", role="MAKER", tag="flip_maker",
            price=0.80, shares=15.0, fee_rate=0.05, fair_prob=0.82, ev=0.02,
        )
        self.assertEqual(eng5.flip_count, 1)
        evt = eng5.apply_merge(ts=ts_us + 21.0, elapsed_sec=121.0)
        self.assertIsNotNone(evt)
        self.assertTrue(eng5.window_locked)
        # 锁仓后即使出现强信号也不得再次新开仓
        after_lock = eng5.on_tick(_tick(ts=ts_us + 40.0, secs_left=100.0))
        self.assertEqual(after_lock, [])

    def test_v3_replay_market_ticks_and_delta_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "ticks.sqlite3"
            con = sqlite3.connect(str(db))
            con.execute(
                """CREATE TABLE windows (
                    slug TEXT, symbol TEXT, horizon_min INTEGER,
                    end_epoch REAL, taker_fee_rate REAL, spot_open REAL, up_won INTEGER
                )"""
            )
            con.execute(
                """CREATE TABLE market_ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, slug TEXT,
                    symbol TEXT, horizon_min INTEGER, secs_to_end REAL, spot_now REAL,
                    p_bs_rt REAL, p_model REAL, yes_bid REAL, yes_ask REAL,
                    no_bid REAL, no_ask REAL, eth_d_slope_5s REAL
                )"""
            )
            base_ts = 16 * 3600.0  # UTC 16:00 (non-toxic)
            con.execute(
                "INSERT INTO windows VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("btc-updown-15m-1", "BTC", 15, base_ts + 900.0, 0.05, 60000.0, 1),
            )
            insert_sql = (
                "INSERT INTO market_ticks (ts,slug,symbol,horizon_min,secs_to_end,"
                "spot_now,p_bs_rt,p_model,yes_bid,yes_ask,no_bid,no_ask,eth_d_slope_5s) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
            )
            # Tick 1 posts maker bid @ 0.80; Tick 2 penetrates @ 0.79 to fill
            con.execute(
                insert_sql,
                (
                    base_ts + 120.0, "btc-updown-15m-1", "BTC", 15, 780.0,
                    60050.0, 0.84, 0.84, 0.80, 0.81, 0.19, 0.20, 0.0,
                ),
            )
            con.execute(
                insert_sql,
                (
                    base_ts + 125.0, "btc-updown-15m-1", "BTC", 15, 775.0,
                    60045.0, 0.83, 0.83, 0.79, 0.80, 0.20, 0.21, 0.0,
                ),
            )
            con.commit()
            con.close()

            res = replay_live_series(
                db, AlmachConfig.preset("v3"), fill_mode="strict", source="market_ticks"
            )
            self.assertEqual(res.summary["source"], "market_ticks")
            self.assertEqual(res.summary["traded_windows"], 1)
            self.assertEqual(res.summary["maker_fills"], 1)
            self.assertGreater(res.summary["net_pnl_usdc"], 0.0)


class AlmachIntegrationTests(unittest.TestCase):
    def test_reactive_framework_registers_almach_and_loads_example_config(self) -> None:
        self.assertIn("almach", strategy_kinds())
        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "almach_strategies.example.json")
        self.assertGreaterEqual(len(specs), 2)
        for spec in specs:
            self.assertEqual(spec.kind, "almach")
            strat = build_strategy(spec)
            out = strat.decide(
                Input(
                    ts=1000.0,
                    symbol=spec.symbol,
                    horizon_min=spec.horizon_min,
                    slug=f"{spec.symbol.lower()}-updown-{spec.horizon_min}m-900",
                    secs_left=150.0,
                    in_entry_window=True,
                    p_entry=0.85,
                    p_model_raw=0.86,
                    taker_mm=0.84,
                    taker_p=0.86,
                    yes_bid=0.82,
                    yes_ask=0.83,
                    no_bid=0.17,
                    no_ask=0.18,
                    ret3_bps=1.0,
                    slope_5s=0.1,
                    fee_rate=0.05,
                    hour_utc=10,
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
                    maker_cooldown=10.0,
                    dp_up=0.0,
                    ob_up=0.1,
                    dp_down=0.0,
                    ob_down=-0.1,
                    extra={"p_bs": 0.85},
                )
            )
            self.assertIsNotNone(out.maker)
            assert out.maker is not None
            self.assertEqual(out.maker.side, "UP")

    def test_replay_on_synthetic_sqlite_tape_and_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "tape.sqlite3"
            con = sqlite3.connect(str(db))
            con.executescript(
                """
                CREATE TABLE windows (
                    slug TEXT PRIMARY KEY, symbol TEXT, horizon_min INTEGER, up_won INTEGER
                );
                CREATE TABLE decision_tape (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL, slug TEXT, symbol TEXT, horizon_min INTEGER, secs_to_end REAL,
                    spot_now REAL, spot_open REAL, p_bs REAL, p_model REAL,
                    yes_bid REAL, yes_ask REAL, no_bid REAL, no_ask REAL,
                    yes_asks TEXT, no_asks TEXT, ret3_bps REAL, d_slope_5s REAL, fee_rate REAL
                );
                """
            )
            con.execute("INSERT INTO windows VALUES ('btc-updown-5m-1000', 'BTC', 5, 1)")
            # tick 1 (t=+60s): 强侧 Maker 挂 UP @ 0.80
            con.execute(
                "INSERT INTO decision_tape VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    1060.0,
                    "btc-updown-5m-1000",
                    "BTC",
                    5,
                    240.0,
                    60030.0,
                    60000.0,
                    0.84,
                    0.84,
                    0.80,
                    0.81,
                    0.19,
                    0.20,
                    json.dumps([[0.81, 100.0]]),
                    json.dumps([[0.20, 100.0]]),
                    1.0,
                    0.1,
                    0.05,
                ),
            )
            # tick 2 (t=+62s): 卖一跌到 0.80，严格穿透成交
            con.execute(
                "INSERT INTO decision_tape VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    1062.0,
                    "btc-updown-5m-1000",
                    "BTC",
                    5,
                    238.0,
                    60025.0,
                    60000.0,
                    0.83,
                    0.83,
                    0.79,
                    0.80,
                    0.20,
                    0.21,
                    json.dumps([[0.80, 100.0]]),
                    json.dumps([[0.21, 100.0]]),
                    0.0,
                    0.0,
                    0.05,
                ),
            )
            con.commit()
            con.close()

            res = replay_live_series(db, AlmachConfig(enable_mom_taker=False), fill_mode="strict")
            self.assertEqual(res.summary["traded_windows"], 1)
            self.assertEqual(res.summary["maker_fills"], 1)
            self.assertEqual(res.summary["taker_fills"], 0)
            self.assertGreater(res.summary["net_pnl_usdc"], 0.0)

            runner = CliRunner()
            for args in (
                ["almach", "--help"],
                ["almach", "show-config", "--preset", "enhanced"],
                ["almach", "replay", "--db", str(db), "--preset", "maker-only"],
                ["almach", "compare", "--db", str(db)],
            ):
                r = runner.invoke(app, args)
                self.assertEqual(r.exit_code, 0, f"CLI failed for {args}: {r.output}")

    def test_multi_strategy_catalog_and_shared_host_with_tg_strategy_names(self) -> None:
        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "macmini_multi_strategies.json")
        catalog = StrategyCatalog(specs, armed=False)
        # 同一 BTC 15m 市场同时允许主策略 btc-15m (v38) 与 almach-btc-15m (almach) 共存
        self.assertEqual(len(catalog.for_market("BTC", 15)), 2)
        self.assertEqual(catalog.get("BTC", 15).name, "btc-15m")  # type: ignore[union-attr]
        self.assertIn(("BTC", 5), catalog.all_markets())
        self.assertEqual(len(catalog.portfolio_specs()), 4)

        # 验证 TG 输出携带清晰策略名称
        startup = format_startup("v3.12", specs)
        self.assertIn("[btc-15m/v38]", startup)
        self.assertIn("[almach-btc-5m/almach]", startup)
        self.assertIn(
            "[btc-15m]",
            format_entry("BTC 15m", "UP", 0.7, 10, 0.75, 2.0, 0.1, 90, strategy="btc-15m"),
        )
        self.assertIn(
            "[almach-btc-5m]",
            format_maker_fill("BTC 5m", "UP", 0.82, 20, 3.0, strategy="almach-btc-5m"),
        )
        self.assertIn(
            "[eth-15m]", format_exit("ETH 15m", "吃单", "UP", "止盈", 2.5, 0.85, strategy="eth-15m")
        )
        self.assertIn("[btc-15m]", format_no_order("BTC 15m", "边际不足", strategy="btc-15m"))
        self.assertIn(
            "[btc-15m]",
            format_settle(
                window="BTC 15m",
                outcome="UP",
                round_pnl=3.0,
                taker_w=1,
                taker_l=0,
                taker_pnl=3.0,
                taker_n=1,
                maker_w=0,
                maker_l=0,
                maker_pnl=0.0,
                maker_n=0,
                cum_w=1,
                cum_l=0,
                cum_pnl=3.0,
                strategy="btc-15m",
            ),
        )
        self.assertIn(
            "[btc-15m]",
            format_live_fill(
                "BTC 15m",
                "UP",
                executed=True,
                status="filled",
                filled_usdc=10,
                avg_px=0.6,
                strategy="btc-15m",
            ),
        )
        self.assertIn(
            "[btc-15m]",
            format_live_settle(
                window="BTC 15m",
                outcome="UP",
                pnl=4.0,
                summary={"wins": 1, "losses": 0},
                strategy="btc-15m",
            ),
        )
        self.assertIn(
            "[almach-btc-5m]",
            format_strategy_fill(
                strategy="almach-btc-5m",
                window="BTC 5m",
                side="UP",
                role="MAKER",
                tag="fav_maker",
                px=0.82,
                shares=24.3,
                usdc=20.0,
                ev_c=3.2,
            ),
        )
        self.assertIn(
            "[almach-btc-5m]",
            format_strategy_merge(
                strategy="almach-btc-5m",
                window="BTC 5m",
                matched_shares=20.0,
                pair_cost=0.85,
                released_usdc=20.0,
                pnl=3.0,
            ),
        )
        self.assertIn(
            "[almach-btc-5m]",
            format_strategy_settle(
                strategy="almach-btc-5m",
                window="BTC 5m",
                outcome="UP",
                fills_n=2,
                maker_n=2,
                taker_n=0,
                merges_n=1,
                recycled_usdc=20.0,
                round_pnl=3.0,
                cum_w=1,
                cum_l=0,
                cum_pnl=3.0,
            ),
        )

        # 验证框架层通用 PaperExecutionRuntime：单 DB + 单 Push 驱动多策略
        sent: list[str] = []
        con = sqlite3.connect(":memory:")
        host = PaperExecutionRuntime(con=con, push=Push(sent.append), run_tag="test")
        spec_a = StrategySpec(
            "almach-btc-5m",
            "BTC",
            5,
            taker=False,
            maker=True,
            stake_usd=20.0,
            maker_min_ev=0.005,
            kind="almach",
            extra={"preset": "maker-only"},
        )
        self.assertFalse(config_from_spec(spec_a).enable_mom_taker)
        # tick 1: 挂出强侧 Maker
        host.on_market_tick(
            spec=spec_a,
            tick=PortfolioTick(
                ts=1000.0,
                slug="btc-updown-5m-900",
                symbol="BTC",
                horizon_min=5,
                secs_left=200.0,
                spot_now=60_020.0,
                spot_open=60_000.0,
                p_bs_up=0.84,
                p_model_up=0.84,
                yes_bid=0.82,
                yes_ask=0.83,
                no_bid=0.17,
                no_ask=0.18,
                ret3_bps=1.0,
                slope_5s=0.15,
                fee_rate=0.05,
            ),
            win_lbl="BTC 5m",
        )
        # tick 2: 卖一穿透，触发 Maker 成交并推送带策略名消息
        host.on_market_tick(
            spec=spec_a,
            tick=PortfolioTick(
                ts=1002.0,
                slug="btc-updown-5m-900",
                symbol="BTC",
                horizon_min=5,
                secs_left=198.0,
                spot_now=60_020.0,
                spot_open=60_000.0,
                p_bs_up=0.84,
                p_model_up=0.84,
                yes_bid=0.81,
                yes_ask=0.82,
                no_bid=0.17,
                no_ask=0.18,
                ret3_bps=1.0,
                slope_5s=0.15,
                fee_rate=0.05,
            ),
            win_lbl="BTC 5m",
        )
        # 结算窗口并核对通用框架账本与简报
        host.on_window_settled(
            slug="btc-updown-5m-900",
            up_won=True,
            win_lbl="BTC 5m",
            settled_ts=1205.0,
        )
        self.assertEqual(
            con.execute(
                "SELECT count(*) FROM strategy_fills WHERE strategy_name='almach-btc-5m'"
            ).fetchone()[0],
            1,
        )
        self.assertTrue(any("[almach-btc-5m]" in m and "MAKER" in m for m in sent))
        self.assertTrue(any("[almach-btc-5m]" in m and "收涨" in m for m in sent))
        digest = format_digest(
            run_tag="test",
            opened=1,
            period_w=1,
            period_l=0,
            period_pnl=4.0,
            cum_w=1,
            cum_l=0,
            cum_pnl=4.0,
            strategy_lines=host.digest_lines(),
        )
        self.assertIn("📊 分策略战绩", digest)
        self.assertIn("[almach-btc-5m]", digest)

        # 验证框架层真正通用：注册第二个自定义 portfolio 策略，不改一行框架代码即可直接运行
        register_portfolio("custom-mm", build_almach_engine)
        self.assertTrue(is_portfolio_kind("custom-mm"))
        spec_custom = StrategySpec(
            "custom-mm-btc-5m",
            "BTC",
            5,
            taker=False,
            maker=True,
            stake_usd=10.0,
            maker_min_ev=0.005,
            kind="custom-mm",
            extra={"preset": "maker-only"},
        )
        cat_custom = StrategyCatalog([spec_a, spec_custom], armed=False)
        self.assertEqual(len(cat_custom.portfolio_specs()), 2)
        host.on_market_tick(
            spec=spec_custom,
            tick=_tick(ts=2000.0, slug="btc-updown-5m-1900", secs_left=200.0),
            win_lbl="BTC 5m",
        )
        host.on_market_tick(
            spec=spec_custom,
            tick=_tick(
                ts=2002.0, slug="btc-updown-5m-1900", secs_left=198.0, yes_bid=0.81, yes_ask=0.82
            ),
            win_lbl="BTC 5m",
        )
        host.on_window_settled(
            slug="btc-updown-5m-1900",
            up_won=True,
            win_lbl="BTC 5m",
            settled_ts=2205.0,
        )
        self.assertEqual(
            con.execute(
                "SELECT count(*) FROM strategy_settlements WHERE strategy_kind='custom-mm'"
            ).fetchone()[0],
            1,
        )
        con.close()

    def test_framework_live_runtime_order_fill_cancel_merge_settle_redeem(self) -> None:
        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "macmini_multi_strategies.json")
        # 校验最新 MacMini 配置已升级至 v3-maker（BTC 5m/15m + ETH 15m 实盘，ETH 5m 仅纸盘）
        almach_names = {s.name for s in specs if s.kind == "almach"}
        self.assertEqual(
            almach_names,
            {"almach-btc-5m", "almach-btc-15m", "almach-eth-5m", "almach-eth-15m"},
        )
        live_almach = {s.name for s in specs if s.kind == "almach" and s.live}
        self.assertEqual(live_almach, {"almach-btc-5m", "almach-btc-15m", "almach-eth-15m"})
        base_almach = [s for s in specs if s.name == "almach-btc-15m"][0]
        v3_cfg = config_from_spec(base_almach, live=False)
        self.assertEqual(v3_cfg.fav_min_px, 0.74)
        self.assertEqual(v3_cfg.fav_max_px, 0.95)
        self.assertEqual(v3_cfg.flb_strength, 0.20)
        self.assertEqual(v3_cfg.max_maker_fills, 2)
        self.assertEqual(v3_cfg.max_window_usdc, 20.0)
        self.assertFalse(v3_cfg.enable_tp_opp_maker)
        self.assertTrue(v3_cfg.enable_flip_hedge)
        self.assertEqual(v3_cfg.max_flips_per_window, 1)
        self.assertTrue(v3_cfg.lock_after_loss_merge)
        self.assertEqual(v3_cfg.toxic_utc_hours, (23, 0, 1, 2))
        self.assertEqual(v3_cfg.max_symbol_net_delta_usd, 30.0)

        # 用带 live=True + 启用 tp_opp_maker 的 spec 检验实盘下单/Merge/结算/Redeem 全链路
        almach_spec = replace(
            base_almach,
            live=True,
            max_maker_fills=4,
            extra={
                **base_almach.extra,
                "preset": "maker-only",
                "toxic_utc_hours": (),
                "fav_max_px": 0.95,
                "flb_strength": 0.2,
                "enable_tp_opp_maker": True,
                "enable_flip_hedge": True,
                "max_window_usdc": 30,
                "max_window_shares": 50,
            },
        )
        assert_live_config(
            [almach_spec if s.name == "almach-btc-15m" else s for s in specs],
            live_stake=10.0,
            paper_stake=10.0,
            max_order=10.0,
            min_reserve=2.0,
            daily_loss=45.0,
        )
        self.assertTrue(almach_spec.live)
        pcfg = config_from_spec(almach_spec, live=False)
        lcfg = config_from_spec(almach_spec, live=True)
        # 纸盘与实盘严格 1:1 同口径（单笔 $10 / 单场 $30）
        self.assertEqual(pcfg.maker_clip_usd, 10.0)
        self.assertEqual(lcfg.maker_clip_usd, 10.0)
        self.assertEqual(pcfg.max_window_usdc, 30.0)
        self.assertEqual(lcfg.max_window_usdc, 30.0)
        self.assertFalse(lcfg.enable_mom_taker)

        class _FakeHandle:
            transaction_hash = "0xdeadbeef1234567890"

            def wait(self) -> SimpleNamespace:
                return SimpleNamespace(transaction_hash=self.transaction_hash)

        class _FakeClient:
            def __init__(self) -> None:
                self.merges: list[tuple[str, int | str]] = []

            def merge_positions(self, *, condition_id: str, amount: int | str) -> _FakeHandle:
                self.merges.append((condition_id, amount))
                return _FakeHandle()

        class _FakeTrader:
            def __init__(self) -> None:
                self.client = _FakeClient()
                self.posted: list[dict[str, object]] = []
                self.canceled: list[str] = []
                self.redeemed: list[str] = []
                self.order_states: dict[str, SimpleNamespace] = {}

            def place_limit(self, **kwargs: object) -> AcceptedOrder:
                oid = f"oid-{len(self.posted) + 1}"
                self.posted.append(dict(kwargs))
                self.order_states[oid] = SimpleNamespace(
                    status="LIVE",
                    size_matched="0",
                )
                return AcceptedOrder(
                    ok=True,
                    order_id=oid,
                    status="live",
                    making_amount="0",
                    taking_amount="0",
                    trade_ids=[],
                    transactions_hashes=[],
                )

            def get_order(self, order_id: str) -> SimpleNamespace:
                return self.order_states[order_id]

            def cancel_order(self, order_id: str) -> SimpleNamespace:
                self.canceled.append(order_id)
                return SimpleNamespace(canceled=[order_id])

            def redeem(self, *, condition_id: str) -> _FakeHandle:
                self.redeemed.append(condition_id)
                return _FakeHandle()

        class _FakeExec:
            def __init__(self) -> None:
                self.trader = _FakeTrader()
                self.has_relayer = True
                self.collateral_usdc = 30.0
                self.min_cash_reserve_usdc = 2.0

            def risk_check(self) -> tuple[bool, None]:
                return True, None

            def available_cash_for_sizing(self) -> float:
                return self.collateral_usdc - self.min_cash_reserve_usdc

            async def refresh_collateral(self) -> float:
                return self.collateral_usdc

        async def _scenario() -> None:
            sent: list[str] = []
            con = sqlite3.connect(":memory:")
            ex = _FakeExec()
            host = LiveExecutionRuntime(
                executor=ex,  # type: ignore[arg-type]
                con=con,
                push=Push(sent.append),
                run_tag="test",
                poll_interval_sec=0.0,
            )
            # 1) 触发强侧 post_only BUY 挂单
            await host.on_market_tick(
                spec=almach_spec,
                tick=_tick(slug="btc-updown-15m-900", horizon_min=15, ts=1000.0, secs_left=800.0),
                yes_token_id="tok-yes",
                no_token_id="tok-no",
                condition_id="0xcond1",
                end_epoch=1800,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="BTC 15m",
            )
            self.assertEqual(len(ex.trader.posted), 1)
            self.assertTrue(ex.trader.posted[0]["post_only"])
            self.assertEqual(ex.trader.posted[0]["side"], "BUY")

            # 2) 模拟 CLOB 回报真实成交 12.2 股 UP @ 0.82 ($10.00)
            ex.trader.order_states["oid-1"] = SimpleNamespace(
                status="MATCHED",
                size_matched="12.20",
            )
            await host.on_market_tick(
                spec=almach_spec,
                tick=_tick(slug="btc-updown-15m-900", horizon_min=15, ts=1003.0, secs_left=797.0),
                yes_token_id="tok-yes",
                no_token_id="tok-no",
                condition_id="0xcond1",
                end_epoch=1800,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="BTC 15m",
            )
            self.assertEqual(
                con.execute("SELECT count(*) FROM strategy_live_fills").fetchone()[0], 1
            )
            self.assertTrue(any("💰 实盘成交 [almach-btc-15m]" in m for m in sent))

            # 2b) 反边跌至 0.04（12.2 * 0.04 = $0.49 < $1），验证低价锁利单不再被拦并触发链上 MERGE
            await host.on_market_tick(
                spec=almach_spec,
                tick=_tick(
                    slug="btc-updown-15m-900",
                    horizon_min=15,
                    ts=1100.0,
                    secs_left=700.0,
                    p_bs_up=0.97,
                    p_model_up=0.97,
                    yes_bid=0.96,
                    yes_ask=0.97,
                    no_bid=0.03,
                    no_ask=0.04,
                ),
                yes_token_id="tok-yes",
                no_token_id="tok-no",
                condition_id="0xcond1",
                end_epoch=1800,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="BTC 15m",
            )
            self.assertEqual(len(ex.trader.posted), 2)
            self.assertEqual(ex.trader.posted[1]["asset_id"], "tok-no")
            ex.trader.order_states["oid-2"] = SimpleNamespace(
                status="MATCHED",
                size_matched="12.20",
            )
            await host.on_market_tick(
                spec=almach_spec,
                tick=_tick(
                    slug="btc-updown-15m-900",
                    horizon_min=15,
                    ts=1105.0,
                    secs_left=695.0,
                    p_bs_up=0.97,
                    p_model_up=0.97,
                    yes_bid=0.96,
                    yes_ask=0.97,
                    no_bid=0.03,
                    no_ask=0.04,
                ),
                yes_token_id="tok-yes",
                no_token_id="tok-no",
                condition_id="0xcond1",
                end_epoch=1800,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="BTC 15m",
            )
            await host.wait_inflight_merges()
            self.assertEqual(len(ex.trader.client.merges), 1)
            self.assertEqual(ex.trader.client.merges[0][0], "0xcond1")
            self.assertIsInstance(ex.trader.client.merges[0][1], int)
            self.assertEqual(ex.trader.client.merges[0][1], 12_199_900)
            self.assertEqual(
                con.execute("SELECT count(*) FROM strategy_live_merges").fetchone()[0], 1
            )
            self.assertTrue(any("💰🔄 实盘 MERGE [almach-btc-15m]" in m for m in sent))

            # 3) 窗口结算 UP 胜出，合并同窗纸盘 PnL 到同一条实盘结算消息
            await host.on_window_settled(
                slug="btc-updown-15m-900",
                up_won=True,
                win_lbl="BTC 15m",
                settled_ts=2000.0,
                paper_pnls={"almach-btc-15m": 1.71},
            )
            self.assertTrue(
                any("💰 实盘结算 [almach-btc-15m]" in m and "🧪 同窗纸盘 $+1.71" in m for m in sent)
            )
            # 验证 PaperExecutionRuntime(notify=False) 只写库不发重复纸盘 TG
            paper_sent: list[str] = []
            paper_rt = PaperExecutionRuntime(con=con, push=Push(paper_sent.append), run_tag="test")
            paper_rt.on_market_tick(
                spec=almach_spec,
                tick=_tick(slug="btc-updown-15m-999", horizon_min=15, ts=1000.0, secs_left=800.0),
                win_lbl="BTC 15m",
                notify=False,
            )
            paper_rt.on_market_tick(
                spec=almach_spec,
                tick=_tick(
                    slug="btc-updown-15m-999",
                    horizon_min=15,
                    ts=1002.0,
                    secs_left=798.0,
                    yes_bid=0.81,
                    yes_ask=0.82,
                ),
                win_lbl="BTC 15m",
                notify=False,
            )
            settled_map = paper_rt.on_window_settled(
                slug="btc-updown-15m-999",
                up_won=True,
                win_lbl="BTC 15m",
                settled_ts=1905.0,
                suppress_strategies={"almach-btc-15m"},
            )
            self.assertEqual(paper_sent, [])
            self.assertIn("almach-btc-15m", settled_map)
            # 验证启动/开仓合并格式
            merged_start = format_startup(
                "v3.12",
                specs,
                collateral_usdc=56.0,
                available_usdc=54.0,
                live_stake_usdc=10.0,
            )
            self.assertIn("💳 实盘余额 56.00u · 可用 54.00u", merged_start)
            merged_fill = format_live_fill(
                "BTC 15m",
                "UP",
                executed=True,
                status="filled",
                filled_usdc=10.0,
                avg_px=0.60,
                strategy="btc-15m",
                paper_px=0.60,
                paper_spent=10.0,
                p_model=0.72,
                ev_c=3.2,
                slip_c=0.1,
                secs_left=120.0,
            )
            self.assertIn("🧪纸盘 $10 @60.0¢", merged_fill)
            self.assertIn("📊 模型 72%", merged_fill)
            # 模拟尚有未 Merge 胜出股触发 Relayer redeem_due
            con.execute(
                "UPDATE strategy_live_settlements "
                "SET end_epoch = 100, winning_shares = 5.0, redeem_status = 'pending'"
            )
            con.commit()
            redeemed = await host.redeem_due()
            self.assertEqual(redeemed, 1)
            self.assertEqual(ex.trader.redeemed, ["0xcond1"])
            con.close()

        asyncio.run(_scenario())

    def test_p0_p1_regressions_orphan_cancel_hydration_cross_error_and_risk_view(self) -> None:
        from predict.strategies.preopen_alpha.live.risk import _SharedWalletRiskView
        from scripts.reactive_portfolio_runtime import _is_post_only_cross_error

        self.assertTrue(
            _is_post_only_cross_error(
                RuntimeError("invalid amount for a marketable BUY order ($0.3705), min size: $1")
            )
        )

        # 1) P1-4: config_from_spec 必须尊重配置中的 max_maker_fills（不得静默放大成 8）
        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "macmini_multi_strategies.json")
        base_spec = [s for s in specs if s.name == "almach-btc-15m"][0]
        base_5m = [s for s in specs if s.name == "almach-btc-5m"][0]
        self.assertEqual(config_from_spec(base_spec, live=True).max_maker_fills, 2)
        self.assertEqual(config_from_spec(base_5m, live=True).max_maker_fills, 1)
        almach_spec = replace(
            base_spec,
            live=True,
            max_maker_fills=4,
            extra={
                **base_spec.extra,
                "preset": "maker-only",
                "toxic_utc_hours": (),
                "fav_max_px": 0.95,
                "flb_strength": 0.2,
                "enable_tp_opp_maker": True,
                "enable_flip_hedge": True,
                "max_window_usdc": 30,
                "max_window_shares": 50,
            },
        )
        self.assertEqual(config_from_spec(almach_spec, live=True).max_maker_fills, 4)

        # 2) P1-2: 满单场 $30 预算后，低价锁利反边单 tp_opp_maker 仍必须放行
        cfg_full = config_from_spec(almach_spec, live=True)
        eng_full = AlmachWindowEngine("btc-updown-15m-900", "BTC", 15, cfg_full)
        for i, px in enumerate((0.77, 0.80, 0.84)):
            eng_full.apply_fill(
                ts=1000.0 + i * 10,
                elapsed_sec=100.0 + i * 10,
                side="UP",
                role="MAKER",
                tag="fav_maker",
                price=px,
                shares=round(10.0 / px, 4),
                fee_rate=0.05,
                fair_prob=px + 0.02,
                ev=0.02,
            )
        self.assertLessEqual(eng_full.remaining_usdc_budget, 0.05)
        tp_acts = [
            a
            for a in eng_full.on_tick(
                _tick(
                    slug="btc-updown-15m-900",
                    horizon_min=15,
                    ts=1200.0,
                    secs_left=600.0,
                    p_bs_up=0.97,
                    p_model_up=0.97,
                    yes_bid=0.96,
                    yes_ask=0.97,
                    no_bid=0.03,
                    no_ask=0.04,
                )
            )
            if a.tag == "tp_opp_maker"
        ]
        self.assertEqual(len(tp_acts), 1)
        self.assertAlmostEqual(tp_acts[0].shares, eng_full.up_shares, places=2)

        # 3) P0-1/2/3 + P1-1: 撤单重报无孤儿单 + 越盘不熔断 + 重启水合 + 共享风控熔断
        class _FakeTrader2:
            def __init__(self) -> None:
                self.posted: list[dict[str, object]] = []
                self.canceled: list[str] = []
                self.order_states: dict[str, SimpleNamespace] = {}
                self.raise_cross = False

            def place_limit(self, **kwargs: object) -> AcceptedOrder:
                if self.raise_cross:
                    raise RuntimeError("invalid post-only order: order crosses book")
                oid = f"oid-{len(self.posted) + 1}"
                self.posted.append(dict(kwargs))
                self.order_states[oid] = SimpleNamespace(status="LIVE", size_matched="0")
                return AcceptedOrder(
                    ok=True,
                    order_id=oid,
                    status="live",
                    making_amount="0",
                    taking_amount="0",
                    trade_ids=[],
                    transactions_hashes=[],
                )

            def get_order(self, order_id: str) -> SimpleNamespace:
                return self.order_states[order_id]

            def cancel_order(self, order_id: str) -> SimpleNamespace:
                self.canceled.append(order_id)
                return SimpleNamespace(canceled=[order_id])

        class _FakeExec2:
            def __init__(self, risk_view: _SharedWalletRiskView) -> None:
                self.trader = _FakeTrader2()
                self.has_relayer = True
                self.collateral_usdc = 50.0
                self.min_cash_reserve_usdc = 2.0
                self._risk_view = risk_view

            def risk_check(self) -> tuple[bool, str | None]:
                m = self._risk_view.metrics()
                if m["daily_pnl_usdc"] <= -25.0:
                    return False, "daily_loss_limit"
                return True, None

            def available_cash_for_sizing(self) -> float:
                return self.collateral_usdc - self.min_cash_reserve_usdc

            async def refresh_collateral(self) -> float:
                return self.collateral_usdc

        async def _run_regressions() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                live_ledger = tmp_p / "live" / "reactive" / "live.sqlite3"
                live_ledger.parent.mkdir(parents=True, exist_ok=True)
                paper_db = tmp_p / "reactive_paper" / "reactive_paper.sqlite3"
                paper_db.parent.mkdir(parents=True, exist_ok=True)

                rv = _SharedWalletRiskView(live_ledger)
                ex = _FakeExec2(rv)
                con = sqlite3.connect(str(paper_db))
                host = LiveExecutionRuntime(
                    executor=ex,  # type: ignore[arg-type]
                    con=con,
                    push=Push(lambda _m: None),
                    run_tag="test",
                    poll_interval_sec=0.0,
                )

                # P1-1: 连续 5 次 post-only crosses book 拒单绝不触发 _halted_reason
                ex.trader.raise_cross = True
                for i in range(5):
                    await host.on_market_tick(
                        spec=almach_spec,
                        tick=_tick(
                            slug="btc-updown-15m-900",
                            horizon_min=15,
                            ts=1000.0 + i * 7.0,
                            secs_left=800.0 - i * 7.0,
                        ),
                        yes_token_id="tok-yes",
                        no_token_id="tok-no",
                        condition_id="0xcond1",
                        end_epoch=1800,
                        min_shares=5.0,
                        tick_size=0.01,
                        win_lbl="BTC 15m",
                    )
                self.assertIsNone(host._halted_reason)
                self.assertEqual(host._consecutive_errors, 0)
                ex.trader.raise_cross = False

                # P0-1: 挂出 oid-1 -> 22s 后 TTL 触发同 tick 撤单+重报 -> 挂出 oid-2
                await host.on_market_tick(
                    spec=almach_spec,
                    tick=_tick(
                        slug="btc-updown-15m-900", horizon_min=15, ts=1100.0, secs_left=700.0
                    ),
                    yes_token_id="tok-yes",
                    no_token_id="tok-no",
                    condition_id="0xcond1",
                    end_epoch=1800,
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 15m",
                )
                self.assertEqual(len(ex.trader.posted), 1)
                await host.on_market_tick(
                    spec=almach_spec,
                    tick=_tick(
                        slug="btc-updown-15m-900", horizon_min=15, ts=1122.0, secs_left=678.0
                    ),
                    yes_token_id="tok-yes",
                    no_token_id="tok-no",
                    condition_id="0xcond1",
                    end_epoch=1800,
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 15m",
                )
                self.assertEqual(ex.trader.canceled, ["oid-1"])
                self.assertEqual(len(ex.trader.posted), 2)
                # 关键断言：oid-2 仍在 eng.active_quotes 受控，6s 后不会重复下单覆盖
                eng = host._engines[("almach-btc-15m", "btc-updown-15m-900")][1]
                self.assertIn("UP", eng.active_quotes)
                self.assertEqual(eng.active_quotes["UP"].quote_id, "oid-2")
                await host.on_market_tick(
                    spec=almach_spec,
                    tick=_tick(
                        slug="btc-updown-15m-900", horizon_min=15, ts=1130.0, secs_left=670.0
                    ),
                    yes_token_id="tok-yes",
                    no_token_id="tok-no",
                    condition_id="0xcond1",
                    end_epoch=1800,
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 15m",
                )
                self.assertEqual(len(ex.trader.posted), 2)

                # 部分成交 2 次只计 1 笔 maker_fill_count，并验证重启后新实例水合持仓与结算
                ex.trader.order_states["oid-2"] = SimpleNamespace(status="LIVE", size_matched="5.0")
                await host.on_market_tick(
                    spec=almach_spec,
                    tick=_tick(
                        slug="btc-updown-15m-900", horizon_min=15, ts=1132.0, secs_left=668.0
                    ),
                    yes_token_id="tok-yes",
                    no_token_id="tok-no",
                    condition_id="0xcond1",
                    end_epoch=1800,
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 15m",
                )
                ex.trader.order_states["oid-2"] = SimpleNamespace(
                    status="MATCHED", size_matched="12.20"
                )
                await host.on_market_tick(
                    spec=almach_spec,
                    tick=_tick(
                        slug="btc-updown-15m-900", horizon_min=15, ts=1134.0, secs_left=666.0
                    ),
                    yes_token_id="tok-yes",
                    no_token_id="tok-no",
                    condition_id="0xcond1",
                    end_epoch=1800,
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 15m",
                )
                self.assertEqual(eng.maker_fill_count, 1)

                # P0-2: 模拟进程重启（新 LiveExecutionRuntime 内存全空），结算仍补录真实盈亏
                host_restarted = LiveExecutionRuntime(
                    executor=ex,  # type: ignore[arg-type]
                    con=con,
                    push=Push(lambda _m: None),
                    run_tag="test",
                    poll_interval_sec=0.0,
                )
                # 验证重启后水合恢复了 12.20 UP 仓位并阻止同侧低价接飞刀
                eng_re = host_restarted._get_engine(almach_spec, "btc-updown-15m-900")
                self.assertAlmostEqual(eng_re.up_shares, 12.20, places=2)
                self.assertEqual(eng_re.maker_fill_count, 1)
                # 再清空内存，验证 on_window_settled 也能直接从 DB 水合补结
                host_restarted._engines.clear()
                import time as _time

                await host_restarted.on_window_settled(
                    slug="btc-updown-15m-900",
                    up_won=False,
                    win_lbl="BTC 15m",
                    settled_ts=_time.time(),
                )
                row = con.execute(
                    "SELECT total_usdc_spent, net_pnl_usdc FROM strategy_live_settlements "
                    "WHERE slug='btc-updown-15m-900'"
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertAlmostEqual(float(row[0]), 10.004, places=2)
                self.assertAlmostEqual(float(row[1]), -10.004, places=2)

                # P0-3: 验证 _SharedWalletRiskView 汇总 strategy_live_settlements 并触发熔断
                m = rv.metrics()
                self.assertAlmostEqual(m["daily_pnl_usdc"], -10.004, places=2)
                self.assertEqual(m["consecutive_losses"], 1)
                con.execute(
                    """
                    INSERT INTO strategy_live_settlements(
                        strategy_name, strategy_kind, slug, run_tag, symbol, horizon_min,
                        condition_id, end_epoch, settled_ts, up_won, fills_count,
                        maker_fills, taker_fills, merges_count, total_usdc_spent,
                        recycled_usdc, total_fees_usdc, net_pnl_usdc, winning_shares, redeem_status
                    ) VALUES ('almach-btc-15m','almach','btc-updown-15m-999','test','BTC',15,
                              '0xc2',1900,?,0,2,2,0,0,20.0,0.0,0.0,-20.0,0.0,'skipped')
                    """,
                    (_time.time(),),
                )
                con.commit()
                ok_r, r_reason = ex.risk_check()
                self.assertFalse(ok_r)
                self.assertEqual(r_reason, "daily_loss_limit")
                con.close()

        asyncio.run(_run_regressions())


if __name__ == "__main__":
    unittest.main()
