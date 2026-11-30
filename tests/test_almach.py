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

        # 启动消息只保留汇总；策略名称仍出现在各事件消息中
        startup = format_startup("v3.12", specs)
        self.assertIn("策略 7启用 · 3实盘 · 2停用", startup)
        self.assertNotIn("almach-btc-5m", startup)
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
        # 校验最新 MacMini 配置已升级至 v4.3（聚焦 ETH 5m + BTC 15m 负相关双核实盘）
        almach_names = {s.name for s in specs if s.kind == "almach"}
        self.assertEqual(
            almach_names,
            {"almach-btc-5m", "almach-btc-15m", "almach-eth-5m", "almach-eth-15m"},
        )
        live_almach = {s.name for s in specs if s.kind == "almach" and s.live}
        self.assertEqual(
            live_almach,
            {"almach-eth-15m", "almach-btc-5m"},
        )
        base_almach = [s for s in specs if s.name == "almach-btc-15m"][0]
        v4_cfg = config_from_spec(base_almach, live=False)
        self.assertEqual(v4_cfg.fav_min_px, 0.66)
        self.assertEqual(v4_cfg.fav_max_px, 0.92)
        self.assertEqual(v4_cfg.flb_strength, 0.20)
        self.assertEqual(v4_cfg.min_spot_lead_bps, 3.0)
        self.assertEqual(v4_cfg.min_lead_z, 0.55)
        self.assertEqual(v4_cfg.max_ret5_pullback_bps, 1.0)
        self.assertEqual(v4_cfg.high_vol_pullback_sigma_bps, 0.75)
        self.assertEqual(v4_cfg.high_vol_pullback_min_px, 0.66)
        self.assertEqual(v4_cfg.max_maker_fills, 1)
        self.assertEqual(v4_cfg.max_total_entries, 1)
        self.assertEqual(v4_cfg.max_window_usdc, 10.0)
        self.assertEqual(v4_cfg.quote_ttl_sec, 25.0)
        self.assertEqual(v4_cfg.max_bid_lag_on_post, 0.03)
        self.assertTrue(v4_cfg.smart_reprice)
        self.assertEqual(v4_cfg.reprice_step, 0.04)
        self.assertTrue(v4_cfg.enable_mom_taker)
        self.assertEqual(v4_cfg.taker_min_tbi, 0.20)
        self.assertEqual(v4_cfg.taker_min_vel60_bps, 3.0)
        self.assertEqual(v4_cfg.taker_max_vel60_bps, 20.0)
        self.assertFalse(v4_cfg.enable_tp_opp_maker)
        self.assertFalse(v4_cfg.enable_flip_hedge)
        self.assertEqual(v4_cfg.toxic_utc_hours, (23, 0, 1, 2))
        self.assertEqual(v4_cfg.max_symbol_net_delta_usd, 20.0)
        self.assertEqual(v4_cfg.max_portfolio_net_delta_usd, 30.0)

        # 用带 live=True + 启用 tp_opp_maker 的 spec 检验实盘下单/Merge/结算/Redeem 全链路
        almach_spec = replace(
            base_almach,
            live=True,
            taker=False,
            stake_usd=10.0,
            max_maker_fills=4,
            extra={
                **base_almach.extra,
                "preset": "maker-only",
                "live_allow_taker": False,
                "min_spot_lead_bps": 1.0,
                "min_lead_z": None,
                "max_total_entries": None,
                "max_ret5_pullback_bps": None,
                "toxic_utc_hours": (),
                "fav_max_px": 0.95,
                "flb_strength": 0.2,
                "enable_tp_opp_maker": True,
                "enable_flip_hedge": True,
                "max_window_usdc": 30,
                "max_window_shares": 50,
                "max_symbol_net_delta_usd": 35,
                "max_portfolio_net_delta_usd": 50,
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
            self.assertTrue(any("💰 实盘成交 [⭐almach-btc-15m]" in m for m in sent))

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
            self.assertTrue(any("💰🔄 实盘 MERGE [⭐almach-btc-15m]" in m for m in sent))

            # 3) 窗口结算 UP 胜出，合并同窗纸盘 PnL 到同一条实盘结算消息
            await host.on_window_settled(
                slug="btc-updown-15m-900",
                up_won=True,
                win_lbl="BTC 15m",
                settled_ts=2000.0,
                paper_pnls={"almach-btc-15m": 1.71},
            )
            self.assertTrue(
                any(
                    "💰 实盘结算 [⭐almach-btc-15m]" in m and "🧪 同窗纸盘 $+1.71" in m
                    for m in sent
                )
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
            self.assertIn("🟢 UP $10.00 @0.600", merged_fill)
            self.assertIn("模型 72% · EV +3.2¢", merged_fill)
            self.assertNotIn("纸盘", merged_fill)
            self.assertNotIn("滑点", merged_fill)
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
        self.assertEqual(config_from_spec(base_spec, live=True).max_maker_fills, 1)
        self.assertEqual(config_from_spec(base_5m, live=True).max_maker_fills, 1)
        almach_spec = replace(
            base_spec,
            live=True,
            taker=False,
            max_maker_fills=4,
            extra={
                **base_spec.extra,
                "preset": "maker-only",
                "live_allow_taker": False,
                "min_spot_lead_bps": 1.0,
                "max_ret5_pullback_bps": None,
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

                # P0-1: 挂出 oid-1 -> 36s 后 TTL(35s) 触发同 tick 撤单+重报 -> 挂出 oid-2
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
                        slug="btc-updown-15m-900", horizon_min=15, ts=1136.0, secs_left=664.0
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
                # 关键断言：oid-2 仍在 eng.active_quotes 受控，8s 后不会重复下单覆盖
                eng = host._engines[("almach-btc-15m", "btc-updown-15m-900")][1]
                self.assertIn("UP", eng.active_quotes)
                self.assertEqual(eng.active_quotes["UP"].quote_id, "oid-2")
                await host.on_market_tick(
                    spec=almach_spec,
                    tick=_tick(
                        slug="btc-updown-15m-900", horizon_min=15, ts=1144.0, secs_left=656.0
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
                        slug="btc-updown-15m-900", horizon_min=15, ts=1146.0, secs_left=654.0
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

    def test_v4_hybrid_knee_pullback_and_sweetspot_taker_gates(self) -> None:
        cfg = AlmachConfig.preset("v4-hybrid-knee")
        self.assertEqual(cfg.fav_min_px, 0.66)
        self.assertEqual(cfg.fav_max_px, 0.92)
        self.assertEqual(cfg.fav_min_px_5m, 0.70)
        self.assertFalse(cfg.enable_flip_hedge)
        self.assertEqual(cfg.min_spot_lead_bps, 3.0)
        self.assertEqual(cfg.max_ret5_pullback_bps, 1.0)
        self.assertEqual(cfg.taker_min_tbi, 0.20)
        self.assertEqual(cfg.taker_min_vel60_bps, 3.0)
        self.assertEqual(cfg.taker_max_vel60_bps, 20.0)

        eng = AlmachWindowEngine("btc-updown-15m-900", "BTC", 15, cfg)
        ts_us = 16 * 3600.0 + 120.0  # UTC 16:02 (non-toxic)

        # 1) 高位 bid=0.82 >= 0.78 且 ret5_bps=+2.5 > 1.0 时，必须拦截微回踩未出现的挂单
        blocked_spike = eng.on_tick(
            _tick(
                ts=ts_us,
                slug="btc-updown-15m-900",
                horizon_min=15,
                secs_left=780.0,
                spot_now=60_030.0,
                spot_open=60_000.0,
                p_bs_up=0.85,
                p_model_up=0.85,
                yes_bid=0.82,
                yes_ask=0.83,
                ret3_bps=1.0,
                ret5_bps=2.5,
                ret60_bps=1.0,
                btc_tbi_15s=0.05,
            )
        )
        self.assertEqual(blocked_spike, [])

        # 2) 同价位出现 5s 微停顿/小回踩 (ret5_bps=+0.4 <= 1.0) 且位移 >= 3bp，立即允许挂单
        ok_pullback = eng.on_tick(
            _tick(
                ts=ts_us + 2.0,
                slug="btc-updown-15m-900",
                horizon_min=15,
                secs_left=778.0,
                spot_now=60_030.0,
                spot_open=60_000.0,
                p_bs_up=0.85,
                p_model_up=0.85,
                yes_bid=0.82,
                yes_ask=0.83,
                ret3_bps=0.5,
                ret5_bps=0.4,
                ret60_bps=1.0,
                btc_tbi_15s=0.05,
            )
        )
        self.assertTrue(any(a.kind == "POST_MAKER_BUY" and a.side == "UP" for a in ok_pullback))

        # 3) Sweet-Spot Taker：tbi 不足或 vel60>20bp 必须拒；[3,20]bp+tbi>=0.20 触发
        eng_t = AlmachWindowEngine(
            "btc-updown-15m-901", "BTC", 15, replace(cfg, enable_fav_maker=False)
        )
        # 3a) tbi 太低 -> 拒
        self.assertEqual(
            eng_t.on_tick(
                _tick(
                    ts=ts_us,
                    slug="btc-updown-15m-901",
                    horizon_min=15,
                    secs_left=700.0,
                    spot_now=60_040.0,
                    spot_open=60_000.0,
                    p_bs_up=0.86,
                    p_model_up=0.86,
                    yes_ask=0.76,
                    ret3_bps=5.0,
                    slope_5s=0.30,
                    ret60_bps=8.0,
                    btc_tbi_15s=0.05,
                )
            ),
            [],
        )
        # 3b) vel60=25bp > 20bp（衰竭追高）-> 拒
        self.assertEqual(
            eng_t.on_tick(
                _tick(
                    ts=ts_us + 1.0,
                    slug="btc-updown-15m-901",
                    horizon_min=15,
                    secs_left=699.0,
                    spot_now=60_040.0,
                    spot_open=60_000.0,
                    p_bs_up=0.86,
                    p_model_up=0.86,
                    yes_ask=0.76,
                    ret3_bps=5.0,
                    slope_5s=0.30,
                    ret60_bps=25.0,
                    btc_tbi_15s=0.45,
                )
            ),
            [],
        )
        # 3c) 甜蜜区 vel60=10bp + tbi=0.35 + ev>=2.5c -> 触发 TAKER_BUY
        fired = eng_t.on_tick(
            _tick(
                ts=ts_us + 2.0,
                slug="btc-updown-15m-901",
                horizon_min=15,
                secs_left=698.0,
                spot_now=60_040.0,
                spot_open=60_000.0,
                p_bs_up=0.86,
                p_model_up=0.86,
                yes_ask=0.76,
                ret3_bps=5.0,
                slope_5s=0.30,
                ret60_bps=10.0,
                btc_tbi_15s=0.35,
            )
        )
        takers = [a for a in fired if a.kind == "TAKER_BUY"]
        self.assertEqual(len(takers), 1)
        self.assertEqual(takers[0].side, "UP")
        self.assertEqual(takers[0].tag, "mom_taker")

    def test_v4_live_taker_execution_and_macmini_config_loading(self) -> None:
        from decimal import Decimal

        # 验证 macmini_multi_strategies.json 所有 almach 策略正确映射为 v4-hybrid-knee
        root = Path(__file__).resolve().parents[1]
        specs = load_strategies(root / "config" / "macmini_multi_strategies.json")
        almach_specs = [s for s in specs if s.kind == "almach"]
        self.assertEqual(len(almach_specs), 4)
        for sp in almach_specs:
            cfg_live = config_from_spec(sp, live=True)
            self.assertTrue(cfg_live.enable_mom_taker)
            self.assertFalse(cfg_live.enable_flip_hedge)
            self.assertEqual(cfg_live.min_spot_lead_bps, 3.0)
            self.assertEqual(cfg_live.max_ret5_pullback_bps, 1.0)
            self.assertEqual(cfg_live.taker_min_tbi, 0.20)
            self.assertEqual(cfg_live.taker_min_vel60_bps, 3.0)
            self.assertEqual(cfg_live.taker_max_vel60_bps, 20.0)

        async def _run_live_taker() -> None:
            class _FakeTrader:
                def __init__(self) -> None:
                    self.market_calls: list[dict[str, object]] = []

                def place_market(self, **kwargs: object) -> object:
                    self.market_calls.append(kwargs)
                    amt = float(kwargs["amount"])  # type: ignore[arg-type]
                    return SimpleNamespace(
                        ok=True,
                        order_id="tkr-oid-1",
                        status="matched",
                        making_amount=Decimal(f"{amt:.2f}"),
                        taking_amount=Decimal(f"{amt / 0.77:.4f}"),
                        code="",
                        message="",
                    )

                def place_limit(self, **kwargs: object) -> object:
                    return AcceptedOrder(
                        ok=True, order_id="mk-oid-1", status="LIVE", raw={}
                    )

            class _FakeExec:
                def __init__(self) -> None:
                    self.trader = _FakeTrader()
                    self.max_order_usdc = 10.0
                    self.wallet_address = "0xtest"
                    self.has_relayer = False
                    self._reservations = None
                    self._risk_view = None

                def risk_check(self, side: str | None = None) -> tuple[bool, str | None]:
                    return True, None

                def available_cash_for_sizing(self) -> float:
                    return 40.0

                async def refresh_collateral(self) -> float:
                    return 30.0

            with tempfile.TemporaryDirectory() as td:
                con = sqlite3.connect(str(Path(td) / "live_tkr.sqlite3"))
                ex = _FakeExec()
                pushed: list[str] = []
                host = LiveExecutionRuntime(
                    executor=ex,  # type: ignore[arg-type]
                    con=con,
                    push=Push(pushed.append),
                    run_tag="test-v4",
                    poll_interval_sec=0.0,
                )
                spec = StrategySpec(
                    name="almach-btc-15m",
                    symbol="BTC",
                    horizon_min=15,
                    enabled=True,
                    taker=True,
                    maker=False,
                    stake_usd=10.0,
                    taker_min_ev=0.025,
                    maker_min_ev=0.005,
                    max_taker_entries=1,
                    max_maker_fills=1,
                    kind="almach",
                    live=True,
                    extra={
                        "preset": "v4-hybrid-knee",
                        "live_allow_taker": True,
                        "taker_size_mult": 1.5,
                        "max_window_usdc": 25.0,
                        "max_window_shares": 40.0,
                    },
                )
                ts_us = 16 * 3600.0 + 180.0
                await host.on_market_tick(
                    spec=spec,
                    tick=PortfolioTick(
                        ts=ts_us,
                        slug="btc-updown-15m-900",
                        symbol="BTC",
                        horizon_min=15,
                        secs_left=720.0,
                        spot_now=60_040.0,
                        spot_open=60_000.0,
                        p_bs_up=0.86,
                        p_model_up=0.86,
                        yes_bid=0.75,
                        yes_ask=0.76,
                        no_bid=0.24,
                        no_ask=0.25,
                        ret3_bps=5.0,
                        slope_5s=0.30,
                        fee_rate=0.05,
                        ret5_bps=5.0,
                        ret60_bps=9.0,
                        btc_tbi_15s=0.35,
                    ),
                    yes_token_id="tok-yes",
                    no_token_id="tok-no",
                    condition_id="0xcond",
                    end_epoch=int(ts_us + 720),
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 15m",
                )
                self.assertEqual(len(ex.trader.market_calls), 1)
                call = ex.trader.market_calls[0]
                # 即使 taker_size_mult=1.5 请求 $15，必须被 max_order_usdc=10 严格封顶
                self.assertEqual(call["amount"], Decimal("10.00"))
                self.assertEqual(call["order_type"], "FAK")
                self.assertEqual(call["max_price"], Decimal("0.78"))
                fill_row = con.execute(
                    "SELECT role, tag, shares, usdc_cost FROM strategy_live_fills"
                ).fetchone()
                self.assertIsNotNone(fill_row)
                self.assertEqual(fill_row[0], "TAKER")
                self.assertEqual(fill_row[1], "mom_taker")
                self.assertAlmostEqual(float(fill_row[3]), 10.0, places=2)
                self.assertTrue(any("TAKER" in m or "吃单" in m or "成交" in m for m in pushed))
                con.close()

        asyncio.run(_run_live_taker())

    def test_v41_engine_fixes_bid_lag_smart_reprice_age_weight_and_taker_exclusivity(self) -> None:
        cfg = AlmachConfig.preset("v4-hybrid-knee")
        self.assertEqual(cfg.quote_ttl_sec, 25.0)
        self.assertEqual(cfg.max_bid_lag_on_post, 0.03)
        self.assertEqual(cfg.min_lead_z, 0.55)
        self.assertEqual(cfg.max_total_entries, 1)
        self.assertTrue(cfg.smart_reprice)
        self.assertEqual(cfg.reprice_step, 0.04)

        ts_us = 16 * 3600.0 + 180.0
        eng = AlmachWindowEngine("btc-updown-15m-910", "BTC", 15, cfg)

        # 1) MaxBidLag=0.03: fair_up=0.77, bid=0.83 -> 落后 bid 7c > 3c，放弃挂单防自撤循环
        no_post = eng.on_tick(
            _tick(
                ts=ts_us,
                slug="btc-updown-15m-910",
                horizon_min=15,
                secs_left=720.0,
                spot_now=60_030.0,
                spot_open=60_000.0,
                p_bs_up=0.77,
                p_model_up=0.77,
                yes_bid=0.83,
                yes_ask=0.84,
                ret3_bps=0.5,
                ret5_bps=0.4,
            )
        )
        self.assertEqual(no_post, [])

        # 2) bid=0.81, fair=0.82 -> limit_px=0.81 紧跟盘口，正常挂单
        posted = eng.on_tick(
            _tick(
                ts=ts_us + 2.0,
                slug="btc-updown-15m-910",
                horizon_min=15,
                secs_left=718.0,
                spot_now=60_030.0,
                spot_open=60_000.0,
                p_bs_up=0.82,
                p_model_up=0.82,
                yes_bid=0.81,
                yes_ask=0.82,
                ret3_bps=0.5,
                ret5_bps=0.4,
            )
        )
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0].kind, "POST_MAKER_BUY")
        orig_lim = posted[0].price

        # 3) SmartReprice: bid 涨至 orig_lim+0.05，fair 仅 +0.02 (< 0.04)，绝不自撤
        hold = eng.on_tick(
            _tick(
                ts=ts_us + 4.0,
                slug="btc-updown-15m-910",
                horizon_min=15,
                secs_left=716.0,
                spot_now=60_032.0,
                spot_open=60_000.0,
                p_bs_up=orig_lim + 0.02,
                p_model_up=orig_lim + 0.02,
                yes_bid=min(0.91, orig_lim + 0.05),
                yes_ask=min(0.92, orig_lim + 0.06),
                ret3_bps=0.5,
                ret5_bps=0.4,
            )
        )
        self.assertFalse(any(a.kind == "CANCEL_MAKER" for a in hold))

        # 4) 当 fair 真正抬升 >= reprice_step (0.04) 时，SmartReprice 主动撤旧追价
        reprice = eng.on_tick(
            _tick(
                ts=ts_us + 6.0,
                slug="btc-updown-15m-910",
                horizon_min=15,
                secs_left=714.0,
                spot_now=60_060.0,
                spot_open=60_000.0,
                p_bs_up=min(0.95, orig_lim + 0.08),
                p_model_up=min(0.95, orig_lim + 0.08),
                yes_bid=min(0.91, orig_lim + 0.06),
                yes_ask=min(0.92, orig_lim + 0.07),
                ret3_bps=0.5,
                ret5_bps=0.4,
            )
        )
        self.assertTrue(any(a.kind == "CANCEL_MAKER" for a in reprice))

        # 5) v4.2 修复: 始终保持 w_bs=0.50 融合，绝不因模型超期退化为滞后纯 BS
        eng_age = AlmachWindowEngine(
            "btc-updown-15m-911", "BTC", 15, replace(cfg, flb_strength=0.0)
        )
        p_fresh = eng_age._fair_up(
            _tick(p_bs_up=0.80, p_model_up=0.60, model_age_hours=6.0)
        )
        p_mid = eng_age._fair_up(
            _tick(p_bs_up=0.80, p_model_up=0.60, model_age_hours=15.0)
        )
        p_stale = eng_age._fair_up(
            _tick(p_bs_up=0.80, p_model_up=0.60, model_age_hours=25.0)
        )
        self.assertAlmostEqual(p_fresh, 0.70, places=4)
        self.assertAlmostEqual(p_mid, 0.70, places=4)
        self.assertAlmostEqual(p_stale, 0.70, places=4)

        # 5b) v4.2 波动率归一化 lead_z=0.55 与单窗口 Maker/Taker 严格互斥
        eng_z = AlmachWindowEngine("btc-updown-15m-913", "BTC", 15, cfg)
        # +8bp, secs_left=400 (sqrt=20), sigma=1.2 -> lead_z=0.33 < 0.55，必须拦截
        low_z = eng_z.on_tick(
            _tick(
                ts=ts_us,
                slug="btc-updown-15m-913",
                horizon_min=15,
                secs_left=400.0,
                spot_now=60_048.0,
                spot_open=60_000.0,
                p_bs_up=0.82,
                p_model_up=0.82,
                yes_bid=0.80,
                yes_ask=0.81,
                ret3_bps=0.5,
                ret5_bps=0.4,
                spot_sigma_1s_bps=1.2,
            )
        )
        self.assertEqual(low_z, [])
        # 低波期 sigma=0.5 -> z=8/(0.5*20)=0.80 >= 0.55，正常放行挂单
        high_z = eng_z.on_tick(
            _tick(
                ts=ts_us + 2.0,
                slug="btc-updown-15m-913",
                horizon_min=15,
                secs_left=398.0,
                spot_now=60_048.0,
                spot_open=60_000.0,
                p_bs_up=0.82,
                p_model_up=0.82,
                yes_bid=0.80,
                yes_ask=0.81,
                ret3_bps=0.5,
                ret5_bps=0.4,
                spot_sigma_1s_bps=0.5,
            )
        )
        self.assertEqual([a.kind for a in high_z], ["POST_MAKER_BUY"])
        # Maker 成交 1 笔后，即使后续出现强 Taker 动量也必须被 max_total_entries=1 严格拦截
        eng_z.apply_fill(
            ts=ts_us + 3.0,
            elapsed_sec=503.0,
            side="UP",
            role="MAKER",
            tag="fav_maker",
            price=0.80,
            shares=8.0,
            fee_rate=0.05,
            fair_prob=0.82,
            ev=0.02,
        )
        blocked_tkr = eng_z.on_tick(
            _tick(
                ts=ts_us + 10.0,
                slug="btc-updown-15m-913",
                horizon_min=15,
                secs_left=390.0,
                spot_now=60_100.0,
                spot_open=60_000.0,
                p_bs_up=0.90,
                p_model_up=0.90,
                yes_bid=0.82,
                yes_ask=0.83,
                ret3_bps=5.0,
                ret5_bps=0.4,
                ret60_bps=10.0,
                slope_5s=0.30,
                btc_tbi_15s=0.40,
                spot_sigma_1s_bps=0.5,
            )
        )
        self.assertEqual(blocked_tkr, [])

        # 5c) v4.3 高波自适应防假突破: 静默期 (sigma=0.4) 0.72 处 ret5=+2.5bp 允许挂单;
        # 高波期 (sigma=1.0 >= 0.85) 0.72 处 ret5=+2.5bp 自动切回踩防线拦截诱多挂单
        eng_hv = AlmachWindowEngine("btc-updown-15m-914", "BTC", 15, cfg)
        hv_blocked = eng_hv.on_tick(
            _tick(
                ts=ts_us,
                slug="btc-updown-15m-914",
                horizon_min=15,
                secs_left=200.0,
                spot_now=60_080.0,
                spot_open=60_000.0,
                p_bs_up=0.76,
                p_model_up=0.76,
                yes_bid=0.72,
                yes_ask=0.73,
                ret3_bps=1.0,
                ret5_bps=2.5,
                spot_sigma_1s_bps=1.0,
            )
        )
        self.assertEqual(hv_blocked, [])
        calm_ok = eng_hv.on_tick(
            _tick(
                ts=ts_us + 2.0,
                slug="btc-updown-15m-914",
                horizon_min=15,
                secs_left=198.0,
                spot_now=60_080.0,
                spot_open=60_000.0,
                p_bs_up=0.76,
                p_model_up=0.76,
                yes_bid=0.72,
                yes_ask=0.73,
                ret3_bps=1.0,
                ret5_bps=2.5,
                spot_sigma_1s_bps=0.4,
            )
        )
        self.assertEqual([a.kind for a in calm_ok], ["POST_MAKER_BUY"])

        # 6) TAKER_BUY 触发时必须先撤掉所有挂单并立即返回，严禁同 tick 再下 fav_maker 双倍叠加
        eng_excl = AlmachWindowEngine("btc-updown-15m-912", "BTC", 15, cfg)
        post_first = eng_excl.on_tick(
            _tick(
                ts=ts_us,
                slug="btc-updown-15m-912",
                horizon_min=15,
                secs_left=720.0,
                spot_now=60_030.0,
                spot_open=60_000.0,
                p_bs_up=0.82,
                p_model_up=0.82,
                yes_bid=0.80,
                yes_ask=0.81,
                ret3_bps=0.5,
                ret5_bps=0.4,
            )
        )
        self.assertEqual([a.kind for a in post_first], ["POST_MAKER_BUY"])
        self.assertIn("UP", eng_excl.active_quotes)
        taker_tick = eng_excl.on_tick(
            _tick(
                ts=ts_us + 2.0,
                slug="btc-updown-15m-912",
                horizon_min=15,
                secs_left=718.0,
                spot_now=60_045.0,
                spot_open=60_000.0,
                p_bs_up=0.88,
                p_model_up=0.88,
                yes_bid=0.79,
                yes_ask=0.80,
                ret3_bps=5.0,
                ret5_bps=0.4,
                ret60_bps=9.0,
                slope_5s=0.30,
                btc_tbi_15s=0.35,
            )
        )
        kinds = [a.kind for a in taker_tick]
        self.assertIn("CANCEL_MAKER", kinds)
        self.assertIn("TAKER_BUY", kinds)
        self.assertNotIn("POST_MAKER_BUY", kinds)
        self.assertEqual(eng_excl.active_quotes, {})

    def test_v41_live_runtime_delta_cap_size_adapt_cross_retry_and_safe_reject(self) -> None:
        from decimal import Decimal

        async def _scenario() -> None:
            class _FakeTrader:
                def __init__(self) -> None:
                    self.posted: list[dict[str, object]] = []
                    self.canceled: list[str] = []
                    self.mode = "normal"

                def place_limit(self, **kwargs: object) -> AcceptedOrder:
                    self.posted.append(dict(kwargs))
                    if self.mode == "cross_once" and len(self.posted) == 1:
                        raise RuntimeError("invalid post-only order: order crosses book")
                    if self.mode == "safe_balance":
                        raise RuntimeError("not enough balance / allowance")
                    oid = f"v41-oid-{len(self.posted)}"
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
                    return SimpleNamespace(status="LIVE", size_matched="0")

                def cancel_order(self, order_id: str) -> SimpleNamespace:
                    self.canceled.append(order_id)
                    return SimpleNamespace(canceled=[order_id])

            class _FakeExec:
                def __init__(self) -> None:
                    self.trader = _FakeTrader()
                    self.max_order_usdc = 10.0
                    self.wallet_address = "0xtest"
                    self.has_relayer = False
                    self._reservations = None
                    self._risk_view = None
                    self.avail = 5.5

                def risk_check(self, side: str | None = None) -> tuple[bool, str | None]:
                    return True, None

                def available_cash_for_sizing(self) -> float:
                    return self.avail

                async def refresh_collateral(self) -> float:
                    return self.avail

            with tempfile.TemporaryDirectory() as td:
                con = sqlite3.connect(str(Path(td) / "v41.sqlite3"))
                ex = _FakeExec()
                pushed: list[str] = []
                host = LiveExecutionRuntime(
                    executor=ex,  # type: ignore[arg-type]
                    con=con,
                    push=Push(pushed.append),
                    run_tag="test-v41",
                    poll_interval_sec=999.0,
                )
                spec_btc = StrategySpec(
                    name="almach-btc-5m",
                    symbol="BTC",
                    horizon_min=5,
                    enabled=True,
                    taker=False,
                    maker=True,
                    stake_usd=7.0,
                    kind="almach",
                    live=True,
                    extra={
                        "preset": "v4-hybrid-knee",
                        "live_allow_taker": False,
                        "max_symbol_net_delta_usd": 10.0,
                        "max_portfolio_net_delta_usd": 10.0,
                    },
                )
                spec_eth = StrategySpec(
                    name="almach-eth-5m",
                    symbol="ETH",
                    horizon_min=5,
                    enabled=True,
                    taker=False,
                    maker=True,
                    stake_usd=7.0,
                    kind="almach",
                    live=True,
                    extra={
                        "preset": "v4-hybrid-knee",
                        "live_allow_taker": False,
                        "max_symbol_net_delta_usd": 10.0,
                        "max_portfolio_net_delta_usd": 10.0,
                    },
                )
                ts_us = 16 * 3600.0 + 180.0
                # 1) 余额 $5.50 (< $7*1.02) 且首单触发 post-only cross -> 自动缩量并 px-1t 重试
                ex.trader.mode = "cross_once"
                await host.on_market_tick(
                    spec=spec_btc,
                    tick=PortfolioTick(
                        ts=ts_us,
                        slug="btc-updown-5m-900",
                        symbol="BTC",
                        horizon_min=5,
                        secs_left=120.0,
                        spot_now=60_040.0,
                        spot_open=60_000.0,
                        p_bs_up=0.86,
                        p_model_up=0.86,
                        yes_bid=0.80,
                        yes_ask=0.81,
                        no_bid=0.19,
                        no_ask=0.20,
                        ret3_bps=0.5,
                        ret5_bps=0.3,
                        fee_rate=0.05,
                    ),
                    yes_token_id="tok-yes-btc",
                    no_token_id="tok-no-btc",
                    condition_id="0xcond-btc",
                    end_epoch=int(ts_us + 120),
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="BTC 5m",
                )
                self.assertEqual(len(ex.trader.posted), 2)
                self.assertEqual(ex.trader.posted[0]["price"], Decimal("0.80"))
                self.assertEqual(ex.trader.posted[1]["price"], Decimal("0.79"))
                # 下单规模已被自适应缩至 <= $5.50/1.02
                self.assertLessEqual(float(ex.trader.posted[0]["size"]) * 0.80, 5.45)

                # 2) 验证 tuple 解包 + 含在途挂单，且跨标的组合上限拦截 ETH 同向叠加
                self.assertGreater(host._symbol_net_delta_usd("BTC", ts_us + 1.0), 4.0)
                self.assertGreater(host._portfolio_net_delta_usd(ts_us + 1.0), 4.0)
                ex.avail = 30.0
                ex.trader.mode = "normal"
                before_cnt = len(ex.trader.posted)
                await host.on_market_tick(
                    spec=spec_eth,
                    tick=PortfolioTick(
                        ts=ts_us + 1.0,
                        slug="eth-updown-5m-900",
                        symbol="ETH",
                        horizon_min=5,
                        secs_left=120.0,
                        spot_now=2_004.0,
                        spot_open=2_000.0,
                        p_bs_up=0.86,
                        p_model_up=0.86,
                        yes_bid=0.80,
                        yes_ask=0.81,
                        no_bid=0.19,
                        no_ask=0.20,
                        ret3_bps=0.5,
                        ret5_bps=0.3,
                        fee_rate=0.05,
                    ),
                    yes_token_id="tok-yes-eth",
                    no_token_id="tok-no-eth",
                    condition_id="0xcond-eth",
                    end_epoch=int(ts_us + 120),
                    min_shares=5.0,
                    tick_size=0.01,
                    win_lbl="ETH 5m",
                )
                # BTC 已占 ~$5.3，ETH 再加 $7 = $12.3 > port_cap $10 -> 必须被拦截
                self.assertEqual(len(ex.trader.posted), before_cnt)

                # 3) 余额不足异常属于 _SAFE_REJECT_SUBSTRINGS，绝不触发永久停机
                ex.trader.mode = "safe_balance"
                spec_eth_open = replace(
                    spec_eth,
                    name="almach-eth-5m-open",
                    extra={
                        **spec_eth.extra,
                        "max_symbol_net_delta_usd": 50.0,
                        "max_portfolio_net_delta_usd": 50.0,
                    },
                )
                for step in range(5):
                    await host.on_market_tick(
                        spec=spec_eth_open,
                        tick=PortfolioTick(
                            ts=ts_us + 10.0 + step * 2.0,
                            slug="eth-updown-5m-901",
                            symbol="ETH",
                            horizon_min=5,
                            secs_left=100.0 - step * 2.0,
                            spot_now=2_004.0,
                            spot_open=2_000.0,
                            p_bs_up=0.86,
                            p_model_up=0.86,
                            yes_bid=0.80,
                            yes_ask=0.81,
                            no_bid=0.19,
                            no_ask=0.20,
                            ret3_bps=0.5,
                            ret5_bps=0.3,
                            fee_rate=0.05,
                        ),
                        yes_token_id="tok-yes-eth2",
                        no_token_id="tok-no-eth2",
                        condition_id="0xcond-eth2",
                        end_epoch=int(ts_us + 120),
                        min_shares=5.0,
                        tick_size=0.01,
                        win_lbl="ETH 5m",
                    )
                self.assertEqual(host._consecutive_errors, 0)
                self.assertIsNone(host._halted_reason)

                # 4) v4.3 WS 亚秒级急撤: 挂单后现货 WS 瞬时反向 -3.8bp -> 立即异步撤单
                host.on_spot_ws_tick("BTC", -3.8, ts_us + 2.0)
                await asyncio.sleep(0.05)
                self.assertIn("v41-oid-2", ex.trader.canceled)
                st_row = con.execute(
                    "SELECT status FROM strategy_live_orders WHERE order_id='v41-oid-2'"
                ).fetchone()
                self.assertIsNotNone(st_row)
                self.assertEqual(st_row[0], "CANCELED")
                host.cancel_all_open_sync()

                # 5) v4.2 redeem_due 指数退避: 首次失败后立刻再调不重复消耗重试次数
                class _FailRedeemTrader(_FakeTrader):
                    def __init__(self) -> None:
                        super().__init__()
                        self.redeem_calls = 0

                    def redeem(self, *, condition_id: str) -> object:
                        self.redeem_calls += 1
                        raise RuntimeError("No market found for condition")

                ex.trader = _FailRedeemTrader()  # type: ignore[assignment]
                ex.has_relayer = True
                con.execute(
                    """
                    INSERT INTO strategy_live_settlements(
                        strategy_name, strategy_kind, slug, run_tag, symbol, horizon_min,
                        condition_id, end_epoch, settled_ts, up_won,
                        fills_count, maker_fills, taker_fills, merges_count,
                        total_usdc_spent, recycled_usdc, total_fees_usdc,
                        net_pnl_usdc, winning_shares, redeem_status, redeem_attempts
                    ) VALUES (
                        'almach-btc-5m','almach','btc-updown-5m-700','test','BTC',5,
                        '0xcid700',1000,1010.0,1,1,1,0,0,7.0,0.0,0.0,3.0,10.0,'pending',0
                    )
                    """
                )
                con.commit()
                await host.redeem_due()
                await host.redeem_due()
                self.assertEqual(ex.trader.redeem_calls, 1)
                att_row = con.execute(
                    "SELECT redeem_attempts FROM strategy_live_settlements "
                    "WHERE slug='btc-updown-5m-700'"
                ).fetchone()
                self.assertEqual(att_row[0], 1)
                con.close()

        asyncio.run(_scenario())

    def test_v44_capital_router_and_cur1m_shadow(self) -> None:
        from predict.core.capital_router import StrategyCapitalRouter

        # 1) Page-CUSUM 非对称状态机: 严禁 >1.0x，连亏降级 FULL -> HALF -> PAPER_ONLY，连胜恢复
        router = StrategyCapitalRouter(h_cut=3.0, drift=0.03, enabled=False)
        self.assertEqual(router.live_multiplier("almach-btc-5m"), 1.0)
        self.assertEqual(router.shadow_multiplier("almach-btc-5m"), 1.0)
        # 3 连亏 @ 0.80 -> S = 3 * (0.80 - 0.03) = 2.31 >= 0.68*3.0 (2.04) -> HALF
        for i in range(3):
            router.on_paper_settled(
                strategy_name="almach-btc-5m",
                entry_px=0.80,
                fee_per_share=0.0,
                won=False,
                settled_ts=1000.0 + i * 300.0,
            )
        self.assertEqual(router.get_state("almach-btc-5m").tier, "HALF")
        self.assertEqual(router.shadow_multiplier("almach-btc-5m"), 0.5)
        # shadow 模式下 live_multiplier 保持 1.0
        self.assertEqual(router.live_multiplier("almach-btc-5m"), 1.0)
        # 第 4 笔亏损 -> S = 3.08 >= 3.0 -> PAPER_ONLY
        router.on_paper_settled(
            strategy_name="almach-btc-5m",
            entry_px=0.80,
            fee_per_share=0.0,
            won=False,
            settled_ts=2000.0,
        )
        self.assertEqual(router.get_state("almach-btc-5m").tier, "PAPER_ONLY")
        self.assertEqual(router.shadow_multiplier("almach-btc-5m"), 0.0)
        # 重复旧 settled_ts 必须幂等忽略
        prev_s = router.get_state("almach-btc-5m").cusum
        router.on_paper_settled(
            strategy_name="almach-btc-5m",
            entry_px=0.80,
            fee_per_share=0.0,
            won=False,
            settled_ts=1999.0,
        )
        self.assertEqual(router.get_state("almach-btc-5m").cusum, prev_s)
        # 启用 live 路由后严格返回 0.0（<=1.0x）
        router.enabled = True
        self.assertEqual(router.live_multiplier("almach-btc-5m"), 0.0)
        # 连赢恢复: 每次赢 @ 0.80 降低 (0.20 + 0.03) = 0.23
        for j in range(8):
            router.on_paper_settled(
                strategy_name="almach-btc-5m",
                entry_px=0.80,
                fee_per_share=0.0,
                won=True,
                settled_ts=2300.0 + j * 300.0,
            )
        self.assertIn(router.get_state("almach-btc-5m").tier, ("HALF", "FULL"))
        self.assertLessEqual(router.live_multiplier("almach-btc-5m"), 1.0)

        # 2) DB 重启恢复 + Paper cur_1m 影子遥测表写入验证
        con = sqlite3.connect(":memory:")
        sent: list[str] = []
        r_live = StrategyCapitalRouter(h_cut=3.0, drift=0.03, enabled=False)
        paper_rt = PaperExecutionRuntime(
            con=con, push=Push(sent.append), run_tag="v44-test", capital_router=r_live
        )
        spec = StrategySpec(
            name="almach-eth-5m",
            symbol="ETH",
            horizon_min=5,
            enabled=True,
            taker=False,
            maker=True,
            stake_usd=7.0,
            kind="almach",
            live=False,
            extra={"preset": "v4-hybrid-knee", "toxic_utc_hours": (), "min_lead_z": None},
        )
        # t=100s 正常顺势挂单
        paper_rt.on_market_tick(
            spec=spec,
            tick=PortfolioTick(
                ts=1000.0,
                slug="eth-updown-5m-900",
                symbol="ETH",
                horizon_min=5,
                secs_left=200.0,
                spot_now=2005.0,
                spot_open=2000.0,
                p_bs_up=0.85,
                p_model_up=0.85,
                yes_bid=0.78,
                yes_ask=0.79,
                no_bid=0.21,
                no_ask=0.22,
                ret3_bps=0.5,
                ret5_bps=0.2,
                cur_1m_ret_bps=1.2,
            ),
            win_lbl="ETH 5m",
            notify=False,
        )
        # t=101s 当前 1m 翻绿 -1.8bp（未触及 ret3=-4bp）-> 应写入两条 cur1m 影子事件（-1.0 / -1.5）
        paper_rt.on_market_tick(
            spec=spec,
            tick=PortfolioTick(
                ts=1001.0,
                slug="eth-updown-5m-900",
                symbol="ETH",
                horizon_min=5,
                secs_left=199.0,
                spot_now=2004.5,
                spot_open=2000.0,
                p_bs_up=0.84,
                p_model_up=0.84,
                yes_bid=0.78,
                yes_ask=0.79,
                no_bid=0.21,
                no_ask=0.22,
                ret3_bps=-1.2,
                ret5_bps=-1.2,
                cur_1m_ret_bps=-1.8,
            ),
            win_lbl="ETH 5m",
            notify=False,
        )
        sh_events = {
            r[0]
            for r in con.execute(
                "SELECT event_type FROM strategy_shadow_events WHERE slug='eth-updown-5m-900'"
            ).fetchall()
        }
        self.assertEqual(sh_events, {"cur1m_cancel_10", "cur1m_cancel_15"})
        # 成交并连续结算 3 笔亏损，验证重启 hydrate_from_db 能还原 HALF 档位
        for k in range(1, 4):
            sl = f"eth-updown-5m-{900 + k * 300}"
            t0 = 1000.0 + k * 300.0
            paper_rt.on_market_tick(
                spec=spec,
                tick=PortfolioTick(
                    ts=t0,
                    slug=sl,
                    symbol="ETH",
                    horizon_min=5,
                    secs_left=200.0,
                    spot_now=2005.0,
                    spot_open=2000.0,
                    p_bs_up=0.85,
                    p_model_up=0.85,
                    yes_bid=0.80,
                    yes_ask=0.81,
                    no_bid=0.19,
                    no_ask=0.20,
                    ret3_bps=0.5,
                    ret5_bps=0.2,
                ),
                win_lbl="ETH 5m",
                notify=False,
            )
            paper_rt.on_market_tick(
                spec=spec,
                tick=PortfolioTick(
                    ts=t0 + 2.0,
                    slug=sl,
                    symbol="ETH",
                    horizon_min=5,
                    secs_left=198.0,
                    spot_now=2005.0,
                    spot_open=2000.0,
                    p_bs_up=0.85,
                    p_model_up=0.85,
                    yes_bid=0.79,
                    yes_ask=0.80,
                    no_bid=0.20,
                    no_ask=0.21,
                    ret3_bps=0.0,
                    ret5_bps=0.0,
                ),
                win_lbl="ETH 5m",
                notify=False,
            )
            paper_rt.on_window_settled(
                slug=sl,
                up_won=False,
                win_lbl="ETH 5m",
                settled_ts=t0 + 210.0,
            )
        self.assertEqual(r_live.get_state("almach-eth-5m").tier, "HALF")
        # 模拟重启：全新 router 从 DB hydrate 应得到完全相同的 HALF 档位与 CUSUM 值
        r_restarted = StrategyCapitalRouter(h_cut=3.0, drift=0.03, enabled=False)
        n_rep = r_restarted.hydrate_from_db(con, lookback_hours=48.0, now_ts=2500.0)
        self.assertEqual(n_rep, 3)
        self.assertEqual(r_restarted.get_state("almach-eth-5m").tier, "HALF")
        self.assertAlmostEqual(
            r_restarted.get_state("almach-eth-5m").cusum,
            r_live.get_state("almach-eth-5m").cusum,
            places=6,
        )
        con.close()

    def test_v44_paper_always_on_and_live_fail_fallback_push(self) -> None:
        """纸盘在毒时段照常采集不污染 CUSUM；实盘余额不足/未成交时自动回退推送纸盘。"""
        from predict.core.capital_router import StrategyCapitalRouter

        class _FakeLowCashExec:
            def __init__(self, collateral: float = 4.95) -> None:
                self.trader = object()
                self.has_relayer = False
                self.collateral_usdc = collateral
                self.min_cash_reserve_usdc = 2.0

            def risk_check(self, side: str | None = None) -> tuple[bool, None]:
                _ = side
                return True, None

            def available_cash_for_sizing(self) -> float:
                return max(0.0, self.collateral_usdc - self.min_cash_reserve_usdc)

        async def _run() -> None:
            con = sqlite3.connect(":memory:")
            sent: list[str] = []
            router = StrategyCapitalRouter(
                h_cut=3.0,
                drift=0.03,
                enabled=False,
                skip_utc_hours={"almach-eth-5m": {23, 0, 1, 2}},
            )
            paper_rt = PaperExecutionRuntime(
                con=con,
                push=Push(sent.append),
                run_tag="test_v44_fb",
                capital_router=router,
                ignore_toxic_hours=True,
            )
            ex = _FakeLowCashExec(collateral=4.95)
            live_rt = LiveExecutionRuntime(
                executor=ex,  # type: ignore[arg-type]
                con=con,
                push=Push(sent.append),
                run_tag="test_v44_fb",
                capital_router=router,
            )
            spec = StrategySpec(
                name="almach-eth-5m",
                symbol="ETH",
                horizon_min=5,
                taker=False,
                maker=True,
                stake_usd=7.0,
                maker_min_ev=0.005,
                max_maker_fills=1,
                kind="almach",
                live=True,
                extra={
                    "preset": "v4-hybrid-knee",
                    "toxic_utc_hours": [23, 0, 1, 2],
                    "toxic_hour_scale": 0.0,
                    "min_lead_z": None,
                },
            )
            # 1) 毒时段（UTC 01:00 -> epoch=3600）：纸盘照常采集、实盘暂停、回退推送、不污染 CUSUM
            slug_tox = "eth-updown-5m-3600"
            t_post = PortfolioTick(
                ts=3700.0,
                slug=slug_tox,
                symbol="ETH",
                horizon_min=5,
                secs_left=200.0,
                spot_now=2005.0,
                spot_open=2000.0,
                p_bs_up=0.85,
                p_model_up=0.85,
                yes_bid=0.80,
                yes_ask=0.81,
                no_bid=0.19,
                no_ask=0.20,
                ret3_bps=0.5,
                ret5_bps=0.2,
            )
            d0 = paper_rt.on_market_tick(spec=spec, tick=t_post, win_lbl="ETH 5m", notify=False)
            await live_rt.on_market_tick(
                spec=spec,
                tick=t_post,
                yes_token_id="ty",
                no_token_id="tn",
                condition_id="0xc1",
                end_epoch=3900,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="ETH 5m",
            )
            self.assertEqual(d0, [])
            t_fill = PortfolioTick(
                ts=3702.0,
                slug=slug_tox,
                symbol="ETH",
                horizon_min=5,
                secs_left=198.0,
                spot_now=2005.0,
                spot_open=2000.0,
                p_bs_up=0.85,
                p_model_up=0.85,
                yes_bid=0.79,
                yes_ask=0.80,
                no_bid=0.20,
                no_ask=0.21,
                ret3_bps=0.0,
                ret5_bps=0.0,
            )
            d1 = paper_rt.on_market_tick(spec=spec, tick=t_fill, win_lbl="ETH 5m", notify=False)
            await live_rt.on_market_tick(
                spec=spec,
                tick=t_fill,
                yes_token_id="ty",
                no_token_id="tn",
                condition_id="0xc1",
                end_epoch=3900,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="ETH 5m",
            )
            self.assertEqual(len(d1), 1)
            self.assertFalse(live_rt.has_window_order_or_fill(spec.name, slug_tox))
            self.assertEqual(live_rt.last_skip_reason(spec.name, slug_tox), "毒时段实盘暂停")
            # 结算：毒时段亏损不进入 CUSUM，且返回暂缓的纸盘结算文案
            paper_pnls = paper_rt.on_window_settled(
                slug=slug_tox,
                up_won=False,
                win_lbl="ETH 5m",
                settled_ts=3905.0,
                suppress_strategies={"almach-eth-5m"},
            )
            self.assertIn("almach-eth-5m", paper_pnls)
            self.assertEqual(router.get_state("almach-eth-5m").settled_count, 0)
            live_settled = await live_rt.on_window_settled(
                slug=slug_tox,
                up_won=False,
                win_lbl="ETH 5m",
                settled_ts=3905.0,
                paper_pnls=paper_pnls,
            )
            self.assertEqual(live_settled, set())
            fb_settle = paper_rt.pop_deferred_settle_msgs(slug_tox, exclude_strategies=live_settled)
            self.assertEqual(len(fb_settle), 1)
            self.assertIn("🧪 纸盘 [almach-eth-5m]", fb_settle[0][1])

            # 2) 非毒时段（UTC 04:00 -> epoch=14400）余额不足 $2.95 < $7.00 -> 触发余额不足回退
            slug_cash = "eth-updown-5m-14400"
            t_c1 = PortfolioTick(
                ts=14500.0,
                slug=slug_cash,
                symbol="ETH",
                horizon_min=5,
                secs_left=200.0,
                spot_now=2005.0,
                spot_open=2000.0,
                p_bs_up=0.85,
                p_model_up=0.85,
                yes_bid=0.80,
                yes_ask=0.81,
                no_bid=0.19,
                no_ask=0.20,
                ret3_bps=0.5,
                ret5_bps=0.2,
            )
            paper_rt.on_market_tick(spec=spec, tick=t_c1, win_lbl="ETH 5m", notify=False)
            await live_rt.on_market_tick(
                spec=spec,
                tick=t_c1,
                yes_token_id="ty",
                no_token_id="tn",
                condition_id="0xc2",
                end_epoch=14700,
                min_shares=5.0,
                tick_size=0.01,
                win_lbl="ETH 5m",
            )
            self.assertFalse(live_rt.has_window_order_or_fill(spec.name, slug_cash))
            self.assertIn("余额不足", live_rt.last_skip_reason(spec.name, slug_cash) or "")
            con.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
