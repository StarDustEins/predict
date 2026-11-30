"""Real-money gate for the 15-minute reactive taker. No network, no keys."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from predict.strategies.preopen_alpha.live.executor import LiveOrderExecutor
from predict.strategies.preopen_alpha.live.store import LiveOrderStore
from predict.strategies.preopen_alpha.paper.market import MarketMeta
from scripts.reactive_framework import Push, encode_extra
from scripts.reactive_live import (
    ReactiveLiveBroker,
    assert_live_config,
    default_live_paths,
    live_entry_allowed,
    live_max_price,
    live_retryable,
    public_live_result,
)
from scripts.reactive_paper_service import ActiveWindow, ReactivePaperService, _init_db
from scripts.reactive_platform import StrategyCatalog, StrategySpec, default_strategies


class _Balance:
    def __init__(self, raw: str) -> None:
        self.balance = raw


class _Fill:
    ok = True
    making_amount = Decimal("5")
    taking_amount = Decimal("10")
    order_id = "oid-1"
    status = "matched"
    trade_ids = ()
    transactions_hashes = ()
    code = ""
    message = ""


class _Trader:
    def __init__(self, balance_raw: str) -> None:
        self.client = self
        self.balance_raw = balance_raw
        self.calls: list[dict] = []

    def get_balance_allowance(self, asset_type: str = "COLLATERAL") -> _Balance:
        del asset_type
        return _Balance(self.balance_raw)

    def place_market(self, **kwargs: object) -> _Fill:
        self.calls.append(kwargs)
        return _Fill()

    def __exit__(self, *_exc: object) -> None:
        return None


def _executor(tmp: Path, trader: _Trader, *, stake: float = 5.0) -> LiveOrderExecutor:
    ledger = LiveOrderStore(tmp / "live" / "reactive" / "live.sqlite3")
    return LiveOrderExecutor(
        trader=trader,  # type: ignore[arg-type]
        ledger=ledger,
        wallet_address="0xb78300000000000000000000000000000000Ae45",
        max_order_usdc=10.0,
        sizing_mode="fixed",
        fixed_stake_usdc=stake,
        min_cash_reserve_usdc=2.0,
        daily_loss_limit_usdc=20.0,
        order_type="FAK",
        reservation_path=tmp / ".wallet_reservations.json",
    )


def _meta() -> MarketMeta:
    return MarketMeta(
        symbol="ETH",
        slug="eth-updown-15m-1",
        start_epoch=1,
        end_epoch=901,
        condition_id="0xcond",
        up_token="yes-token",
        down_token="no-token",
        fee_rate=0.01,
        min_shares=5.0,
        tick_size=0.01,
    )


class LiveGateTests(unittest.TestCase):
    def test_max_price_stays_inside_slip_cap_and_ask_band(self) -> None:
        self.assertEqual(live_max_price(0.551, 0.55), 0.56)
        capped = live_max_price(0.566, 0.55)
        self.assertLessEqual(capped, 0.55 + 0.0105)
        self.assertEqual(capped, 0.56)
        top = live_max_price(0.7804, 0.77)
        self.assertLessEqual(top, 0.78)
        self.assertLessEqual(top, 0.77 + 0.0105)

    def test_live_follows_each_strategy_switch(self) -> None:
        btc, eth, five, sol = default_strategies(arm_live=True)
        self.assertTrue(live_entry_allowed(btc))
        self.assertTrue(live_entry_allowed(eth))
        self.assertFalse(live_entry_allowed(five))
        self.assertFalse(live_entry_allowed(sol))
        self.assertFalse(live_entry_allowed(StrategySpec("btc-15m", "BTC", 15, live=False)))
        self.assertFalse(
            live_entry_allowed(StrategySpec("btc-15m", "BTC", 15, live=True, taker=False))
        )
        self.assertFalse(
            live_entry_allowed(
                StrategySpec("btc-15m", "BTC", 15, live=True, entry_policy="first-dyn")
            )
        )

    def test_config_keeps_reserve_and_requires_a_live_strategy(self) -> None:
        armed = default_strategies(arm_live=True)
        self.assertFalse(armed[2].live)
        assert_live_config(
            armed,
            live_stake=5.0,
            paper_stake=10.0,
            max_order=10.0,
            min_reserve=2.0,
            daily_loss=20.0,
        )
        with self.assertRaises(SystemExit):
            assert_live_config(
                default_strategies(),
                live_stake=5.0,
                paper_stake=10.0,
                max_order=10.0,
                min_reserve=2.0,
                daily_loss=20.0,
            )
        with self.assertRaises(SystemExit):
            assert_live_config(
                armed,
                live_stake=5.0,
                paper_stake=10.0,
                max_order=10.0,
                min_reserve=0.0,
                daily_loss=20.0,
            )
        with self.assertRaises(SystemExit):
            assert_live_config(
                [StrategySpec("eth-5m", "ETH", 5, taker=True, live=True, entry_policy="first-dyn")],
                live_stake=5.0,
                paper_stake=10.0,
                max_order=10.0,
                min_reserve=2.0,
                daily_loss=20.0,
            )

    def test_ledger_sits_beside_the_preopen_book(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            db = Path(raw) / "data" / "reactive_paper" / "reactive_paper.sqlite3"
            ledger, reservation = default_live_paths(db)
            self.assertEqual(
                ledger, (Path(raw) / "data" / "live" / "reactive" / "live.sqlite3").resolve()
            )
            self.assertEqual(
                reservation, (Path(raw) / "data" / ".wallet_reservations.json").resolve()
            )


class SubmitBuyTests(unittest.TestCase):
    def test_buy_uses_yes_token_and_blocks_a_second_order(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Trader("20000000")
            ex = _executor(tmp, trader)

            async def _both() -> tuple[dict, dict, dict]:
                first = await ex.submit_buy(
                    meta=_meta(),
                    side="YES",
                    amount_usdc=5.0,
                    limit_price=0.56,
                    ask=0.551,
                )
                second = await ex.submit_buy(
                    meta=_meta(),
                    side="YES",
                    amount_usdc=5.0,
                    limit_price=0.56,
                    ask=0.551,
                )
                third = await ex.submit_buy(
                    meta=_meta(),
                    side="YES",
                    amount_usdc=5.0,
                    limit_price=0.56,
                    ask=0.551,
                    replace_no_fill=True,
                )
                return first, second, third

            try:
                first, second, third = asyncio.run(_both())
                self.assertTrue(first["executed"])
                self.assertEqual(trader.calls[0]["asset_id"], "yes-token")
                self.assertEqual(trader.calls[0]["side"], "BUY")
                self.assertEqual(trader.calls[0]["order_type"], "FAK")
                self.assertEqual(trader.calls[0]["max_price"], Decimal("0.56"))
                self.assertEqual(trader.calls[0]["amount"], Decimal("5.00"))
                self.assertEqual(second["status"], "duplicate")
                self.assertEqual(third["status"], "ledger_blocked")
                self.assertEqual(len(trader.calls), 1)
                slugs = [
                    row[0]
                    for row in ex.ledger.conn.execute("SELECT slug FROM live_orders").fetchall()
                ]
                self.assertEqual(slugs, ["eth-updown-15m-1"])
            finally:
                ex.ledger.close()

    def test_confirmed_miss_can_be_sent_again(self) -> None:
        self.assertTrue(live_retryable("fak_no_fill"))
        self.assertFalse(live_retryable("filled"))
        self.assertFalse(live_retryable("unknown_after_error"))
        self.assertFalse(live_retryable("insufficient_balance"))

        class _Miss(_Trader):
            def place_market(self, **kwargs: object) -> _Fill:
                self.calls.append(kwargs)
                raise RuntimeError("no orders found to match")

        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Miss("20000000")
            ex = _executor(tmp, trader)

            async def _both() -> tuple[dict, dict, dict]:
                first = await ex.submit_buy(
                    meta=_meta(),
                    side="YES",
                    amount_usdc=5.0,
                    limit_price=0.56,
                    ask=0.551,
                    replace_no_fill=True,
                )
                second = await ex.submit_buy(
                    meta=_meta(),
                    side="YES",
                    amount_usdc=5.0,
                    limit_price=0.57,
                    ask=0.56,
                    replace_no_fill=True,
                )
                held = await ex.submit_buy(
                    meta=_meta(),
                    side="YES",
                    amount_usdc=5.0,
                    limit_price=0.56,
                    ask=0.551,
                )
                return first, second, held

            try:
                first, second, held = asyncio.run(_both())
                self.assertEqual(first["status"], "fak_no_fill")
                self.assertEqual(second["status"], "fak_no_fill")
                self.assertEqual(len(trader.calls), 2)
                rows = ex.ledger.conn.execute(
                    "SELECT slug, status FROM live_orders ORDER BY slug"
                ).fetchall()
                slugs = {row[0] for row in rows}
                self.assertEqual(len(rows), 2)
                self.assertIn("eth-updown-15m-1", slugs)
                self.assertTrue(any(str(slug).endswith("#miss-1") for slug in slugs))
                self.assertEqual(held["status"], "duplicate")
                self.assertEqual(len(trader.calls), 2)
            finally:
                ex.ledger.close()

    def test_low_balance_does_not_place(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Trader("1900000")
            ex = _executor(tmp, trader)
            try:
                result = asyncio.run(
                    ex.submit_buy(
                        meta=_meta(),
                        side="NO",
                        amount_usdc=5.0,
                        limit_price=0.56,
                        ask=0.50,
                    )
                )
                self.assertFalse(result["executed"])
                self.assertEqual(result["status"], "insufficient_balance")
                self.assertEqual(trader.calls, [])
                self.assertFalse(ex.hard_halted)
            finally:
                ex.ledger.close()

    def test_submit_decision_reaches_the_same_buy(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Trader("20000000")
            ex = _executor(tmp, trader)
            decision = SimpleNamespace(
                side="NO",
                ask=0.5,
                fill=SimpleNamespace(amount_usdc=5.0, limit_price=0.56),
            )
            meta = _meta()
            try:
                result = asyncio.run(ex.submit_decision(meta=meta, decision=decision))
                self.assertTrue(result["executed"])
                self.assertEqual(trader.calls[0]["asset_id"], "no-token")
            finally:
                ex.ledger.close()


class SharedRiskTests(unittest.TestCase):
    def test_nested_reactive_book_sees_preopen_loss(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            parent = LiveOrderStore(root / "live" / "live.sqlite3")
            child = LiveOrderStore(root / "live" / "reactive" / "live.sqlite3")
            try:
                parent.begin_order(
                    slug="eth-updown-5m-1",
                    symbol="ETH",
                    condition_id="cond",
                    token_id="token",
                    side="YES",
                    start_epoch=1,
                    end_epoch=301,
                    requested_usdc=5.0,
                    max_price=0.5,
                    fee_rate=0.01,
                )
                parent.finish_order(
                    "eth-updown-5m-1",
                    status="filled",
                    filled_usdc=5.0,
                    filled_shares=10.0,
                    avg_fill_price=0.5,
                )
                parent.settle_order(
                    "eth-updown-5m-1",
                    up_won=False,
                    is_win=False,
                    realized_pnl_usdc=-5.0,
                )
                ex = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=child,
                    daily_loss_limit_usdc=20.0,
                    reservation_path=root / ".wallet_reservations.json",
                )
                self.assertEqual(ex.risk_metrics()["daily_pnl_usdc"], -5.0)
                self.assertEqual(ex.risk_metrics()["orders_total"], 1)
            finally:
                parent.close()
                child.close()


class TelegramFeedbackTests(unittest.TestCase):
    def test_redeem_due_returns_public_real_money_outcomes(self) -> None:
        class Executor:
            ledger = SimpleNamespace(
                pending_redemptions=lambda _now: [
                    {"slug": "btc-15m-1", "symbol": "BTC", "condition_id": "condition"}
                ]
            )

            async def redeem_winning_position(self, *, slug: str, condition_id: str) -> bool:
                self.last_redeem = (slug, condition_id)
                return True

        executor = Executor()
        broker = ReactiveLiveBroker(executor, stake_usdc=5.0)  # type: ignore[arg-type]
        outcomes = asyncio.run(broker.redeem_due())
        self.assertEqual(
            outcomes,
            [{"slug": "btc-15m-1", "symbol": "BTC", "redeemed": True}],
        )
        self.assertEqual(executor.last_redeem, ("btc-15m-1", "condition"))


class PaperHookTests(unittest.TestCase):
    def test_paper_row_records_live_result_and_skips_five_minute(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Trader("20000000")
            ex = _executor(tmp, trader)
            broker = ReactiveLiveBroker(ex, stake_usdc=5.0)

            sent: list[str] = []
            svc = ReactivePaperService.__new__(ReactivePaperService)
            svc.live = broker
            svc.catalog = StrategyCatalog(default_strategies(arm_live=True), armed=True)
            svc.con = _init_db(tmp / "paper.sqlite3")
            svc.push = Push(sent.append)
            try:
                cur = svc.con.execute(
                    """
                    INSERT INTO taker_trades(
                        slug, symbol, horizon_min, side, trigger_ts, secs_to_end_entry,
                        p_mm_entry, p_model_entry, ask_t0, ev_t0, extra_json
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        "eth-updown-15m-1",
                        "ETH",
                        15,
                        "UP",
                        1.0,
                        800.0,
                        0.6,
                        0.66,
                        0.55,
                        0.02,
                        encode_extra({"alpha_tilt": 0.01}),
                    ),
                )
                svc.con.commit()
                window = ActiveWindow(
                    slug="eth-updown-15m-1",
                    symbol="ETH",
                    horizon_min=15,
                    start_epoch=1,
                    end_epoch=901,
                    yes_token_id="yes-token",
                    no_token_id="no-token",
                    condition_id="0xcond",
                )
                window.open_taker_id = int(cur.lastrowid)
                asyncio.run(
                    svc._maybe_live_buy(
                        window, "UP", 0.551, 0.55, {"alpha_tilt": 0.01}, "ETH", notify=True
                    )
                )
                row = svc.con.execute(
                    "SELECT extra_json FROM taker_trades WHERE id=?",
                    (window.open_taker_id,),
                ).fetchone()
                self.assertIn("oid-1", row[0])
                self.assertIn("alpha_tilt", row[0])
                self.assertEqual(len(trader.calls), 1)
                self.assertTrue(sent[0].startswith("💰 实盘成交"))
                self.assertIn("🟢 UP", sent[0])

                asyncio.run(
                    svc._maybe_live_buy(window, "UP", 0.551, 0.55, None, "ETH", notify=False)
                )
                row = svc.con.execute(
                    "SELECT extra_json FROM taker_trades WHERE id=?",
                    (window.open_taker_id,),
                ).fetchone()
                self.assertIn("alpha_tilt", row[0])
                self.assertEqual(len(trader.calls), 1)
                self.assertEqual(len(sent), 1)
                self.assertFalse(window.live_retry)

                window.horizon_min = 5
                window.symbol = "ETH"
                asyncio.run(
                    svc._maybe_live_buy(window, "UP", 0.551, 0.55, None, "ETH 5m", notify=True)
                )
                self.assertEqual(len(trader.calls), 1)
                pnl = broker.settle("eth-updown-15m-1", 1)
                self.assertIsNotNone(pnl)
                self.assertGreater(float(pnl or 0.0), 0.0)
                self.assertIsNone(broker.settle("eth-updown-15m-1", 1))
            finally:
                svc.con.close()
                broker.close()

    def test_public_result_drops_exception_text(self) -> None:
        note = public_live_result(
            {
                "executed": False,
                "status": "rejected",
                "reason": "x" * 400,
                "error": "secret-looking body",
            }
        )
        self.assertNotIn("error", note)
        self.assertEqual(len(str(note["reason"])), 160)


class V39HardeningTests(unittest.TestCase):
    def test_loss_settle_deducts_entry_taker_fee(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Trader("20000000")
            ex = _executor(tmp, trader)
            broker = ReactiveLiveBroker(ex, stake_usdc=5.0)
            try:
                res = asyncio.run(
                    broker.submit_entry(
                        slug="btc-updown-15m-99",
                        symbol="BTC",
                        side="UP",
                        start_epoch=1,
                        end_epoch=901,
                        yes_token_id="yes-token",
                        no_token_id="no-token",
                        condition_id="0xcond",
                        fee_rate=0.05,
                        min_shares=5.0,
                        tick_size=0.01,
                        vwap=0.50,
                        ask_t0=0.50,
                    )
                )
                self.assertTrue(res["executed"])
                # Estimated fee = 10 shares * 0.05 fee rate * 0.25 = 0.125.
                pnl = broker.settle("btc-updown-15m-99", 0)
                self.assertEqual(pnl, -5.125)
            finally:
                broker.close()

    def test_orderbook_ladder_lazy_delta_sorting(self) -> None:
        from scripts.reactive_paper_service import OrderbookLadder

        lad = OrderbookLadder()
        lad.set_full(
            [{"price": "0.48", "size": "10"}, {"price": "0.50", "size": "20"}],
            [{"price": "0.52", "size": "15"}, {"price": "0.55", "size": "25"}],
            ts=1.0,
        )
        self.assertEqual(lad.best_bid, 0.50)
        self.assertEqual(lad.best_ask, 0.52)
        lad.apply_delta("BUY", 0.51, 30.0, None, None, ts=2.0)
        lad.apply_delta("SELL", 0.52, 0.0, None, None, ts=2.1)
        self.assertEqual(lad.best_bid, 0.51)
        self.assertEqual(lad.best_ask, 0.55)
        self.assertEqual(lad.bids, [(0.51, 30.0), (0.50, 20.0), (0.48, 10.0)])
        self.assertEqual(lad.asks, [(0.55, 25.0)])

    def test_zero_volume_perp_tbi_is_neutral_not_minus_one(self) -> None:
        import numpy as np
        import pandas as pd

        from predict.strategies.reactive_inplay.features import (
            BAR_ALPHA_COLS,
            compute_asset_feature_frame,
        )

        n = 80
        idx = pd.date_range("2026-11-29", periods=n, freq="1min", tz="UTC")
        df = pd.DataFrame(
            {
                "open": np.linspace(100.0, 101.0, n),
                "high": np.linspace(100.2, 101.2, n),
                "low": np.linspace(99.8, 100.8, n),
                "close": np.linspace(100.0, 101.0, n),
                "volume": np.full(n, 10.0),
                "p_volume": np.zeros(n),
                "p_taker_buy_base": np.zeros(n),
            },
            index=idx,
        )
        _, alpha = compute_asset_feature_frame(df, df)
        for col in ("perp_tbi_1m", "perp_tbi_5m", "perp_tbi_60m", "x_tbi_1m"):
            pos = BAR_ALPHA_COLS.index(col)
            self.assertEqual(float(alpha[-1, pos]), 0.0, f"{col} must stay neutral on 0 volume")

    def test_same_epoch_direction_mutex(self) -> None:
        svc = ReactivePaperService.__new__(ReactivePaperService)
        w_eth = ActiveWindow(
            slug="eth-updown-15m-1000",
            symbol="ETH",
            horizon_min=15,
            start_epoch=1000,
            end_epoch=1900,
            yes_token_id="ey",
            no_token_id="en",
        )
        w_btc = ActiveWindow(
            slug="btc-updown-15m-1000",
            symbol="BTC",
            horizon_min=15,
            start_epoch=1000,
            end_epoch=1900,
            yes_token_id="by",
            no_token_id="bn",
        )
        svc.windows = {("ETH", 15): w_eth, ("BTC", 15): w_btc}
        self.assertIsNone(svc._same_epoch_peer_conflict(w_btc, "UP"))
        w_eth.pending_taker = True
        w_eth.pending_taker_side = "UP"
        self.assertEqual(svc._same_epoch_peer_conflict(w_btc, "UP"), "ETH")
        self.assertIsNone(svc._same_epoch_peer_conflict(w_btc, "DOWN"))
        w_eth.pending_taker = False
        w_eth.pending_taker_side = None
        w_eth.open_taker_side = "UP"
        self.assertEqual(svc._same_epoch_peer_conflict(w_btc, "UP"), "ETH")

        # Paper-only sol-15m must never block live BTC/ETH or be blocked by them
        svc.catalog = StrategyCatalog(default_strategies(arm_live=True), armed=True)
        w_sol = ActiveWindow(
            slug="sol-updown-15m-1000",
            symbol="SOL",
            horizon_min=15,
            start_epoch=1000,
            end_epoch=1900,
            yes_token_id="sy",
            no_token_id="sn",
        )
        w_sol.open_taker_side = "DOWN"
        svc.windows[("SOL", 15)] = w_sol
        self.assertIsNone(svc._same_epoch_peer_conflict(w_sol, "UP"))
        self.assertIsNone(svc._same_epoch_peer_conflict(w_btc, "DOWN"))
        self.assertEqual(svc._same_epoch_peer_conflict(w_btc, "UP"), "ETH")

    def test_coinbase_lead_lag_telemetry_is_causal(self) -> None:
        from scripts.reactive_paper_service import MarketFeedState

        feed = MarketFeedState()
        # Binance spot flat at 100.0 from t=995..1000
        for s in range(994, 1001):
            feed.spot_1s["BTCUSDT"][s] = [100.0, 100.0, 100.0, 100.0, 1.0, 0.5]
        feed.last_spot["BTCUSDT"] = 100.0
        # Coinbase leads upward +10bp (100.0 -> 100.1)
        feed.ingest_coinbase("BTC", 100.0, 995.0)
        feed.ingest_coinbase("BTC", 100.1, 1000.0)
        cb_px, prem_bps, lead_bps = feed.get_coinbase_telemetry("BTC", 1000, lookback_s=5)
        self.assertEqual(cb_px, 100.1)
        self.assertAlmostEqual(float(prem_bps or 0.0), 10.0, places=3)
        self.assertAlmostEqual(float(lead_bps or 0.0), 10.0, places=3)
        # Stale Coinbase (>15s) returns None
        self.assertEqual(feed.get_coinbase_telemetry("BTC", 1020), (None, None, None))

    def test_live_retry_disabled_by_default_on_fak_miss(self) -> None:
        class _Miss(_Trader):
            def place_market(self, **kwargs: object) -> _Fill:
                self.calls.append(kwargs)
                raise RuntimeError("no orders found to match")

        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _Miss("20000000")
            ex = _executor(tmp, trader)
            broker = ReactiveLiveBroker(ex, stake_usdc=5.0)
            svc = ReactivePaperService.__new__(ReactivePaperService)
            svc.live = broker
            svc.live_retry_enabled = False
            svc.catalog = StrategyCatalog(default_strategies(arm_live=True), armed=True)
            svc.con = _init_db(tmp / "paper.sqlite3")
            svc.push = Push(lambda _msg: None)
            try:
                cur = svc.con.execute(
                    """
                    INSERT INTO taker_trades(
                        slug, symbol, horizon_min, side, trigger_ts, secs_to_end_entry,
                        p_mm_entry, p_model_entry, ask_t0, ev_t0
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)
                    """,
                    ("eth-updown-15m-2", "ETH", 15, "UP", 1.0, 800.0, 0.6, 0.66, 0.55, 0.02),
                )
                svc.con.commit()
                w = ActiveWindow(
                    slug="eth-updown-15m-2",
                    symbol="ETH",
                    horizon_min=15,
                    start_epoch=1,
                    end_epoch=901,
                    yes_token_id="yes-token",
                    no_token_id="no-token",
                    condition_id="0xcond",
                )
                w.open_taker_id = int(cur.lastrowid)
                asyncio.run(svc._maybe_live_buy(w, "UP", 0.551, 0.55, None, "ETH", notify=False))
                self.assertFalse(w.live_retry)
            finally:
                svc.con.close()
                broker.close()

    def test_v311_cached_collateral_skips_pre_submit_rpc_and_poison_drop_aborts(self) -> None:
        import json

        from scripts.reactive_paper_service import OrderbookLadder

        class _CountingTrader(_Trader):
            def __init__(self, balance: str) -> None:
                super().__init__(balance)
                self.bal_calls = 0

                orig_get = self.client.get_balance_allowance

                def _counted(**kwargs: object) -> SimpleNamespace:
                    self.bal_calls += 1
                    return orig_get(**kwargs)

                self.client.get_balance_allowance = _counted  # type: ignore[assignment]

        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader = _CountingTrader("20000000")
            ex = _executor(tmp, trader)
            # Pre-warm cache just like _live_maintain_loop does
            asyncio.run(ex.refresh_collateral())
            self.assertEqual(trader.bal_calls, 1)
            try:
                res = asyncio.run(
                    ex.submit_buy(
                        meta=_meta(),
                        side="YES",
                        amount_usdc=5.0,
                        limit_price=0.56,
                        ask=0.55,
                    )
                )
                self.assertTrue(res["executed"])
                # Only 1 post-order refresh (no pre-submit blocking RPC!)
                self.assertEqual(trader.bal_calls, 2)
            finally:
                ex.ledger.close()

        # Poison-drop guard: CLOB ask plunged -8c (0.72 -> 0.64) right before submit
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trader2 = _Trader("20000000")
            ex2 = _executor(tmp, trader2)
            broker2 = ReactiveLiveBroker(ex2, stake_usdc=5.0)
            svc = ReactivePaperService.__new__(ReactivePaperService)
            svc.live = broker2
            svc.live_retry_enabled = False
            svc.catalog = StrategyCatalog(default_strategies(arm_live=True), armed=True)
            svc.con = _init_db(tmp / "paper.sqlite3")
            svc.push = Push(lambda _msg: None)
            lad = OrderbookLadder()
            lad.set_full(
                [{"price": "0.63", "size": "100"}],
                [{"price": "0.64", "size": "100"}],
                100.0,
            )
            svc.books = {"yes-token": lad}
            try:
                cur = svc.con.execute(
                    "INSERT INTO taker_trades(slug, symbol, horizon_min, side, trigger_ts, "
                    "secs_to_end_entry, p_mm_entry, p_model_entry, ask_t0, ev_t0) "
                    "VALUES('btc-updown-15m-9','BTC',15,'UP',1.0,640.0,0.76,0.75,0.72,0.02)"
                )
                svc.con.commit()
                w = ActiveWindow(
                    slug="btc-updown-15m-9",
                    symbol="BTC",
                    horizon_min=15,
                    start_epoch=1,
                    end_epoch=901,
                    yes_token_id="yes-token",
                    no_token_id="no-token",
                    condition_id="0xcond",
                )
                w.open_taker_id = int(cur.lastrowid)
                asyncio.run(svc._maybe_live_buy(w, "UP", 0.72, 0.72, None, "BTC", notify=False))
                self.assertEqual(trader2.calls, [])
                row = svc.con.execute(
                    "SELECT extra_json FROM taker_trades WHERE id=?", (w.open_taker_id,)
                ).fetchone()
                self.assertEqual(json.loads(row[0])["live"]["status"], "poison_drop")
            finally:
                svc.con.close()
                broker2.close()

    def test_v311_ancient_legacy_losses_do_not_inflate_24h_streak(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            parent = LiveOrderStore(root / "live" / "live.sqlite3")
            child = LiveOrderStore(root / "live" / "reactive" / "live.sqlite3")
            try:
                # Insert an ancient 4-day-old NO loss in parent ledger
                parent.begin_order(
                    slug="old-5m-1",
                    symbol="BTC",
                    condition_id="c1",
                    token_id="t1",
                    side="NO",
                    start_epoch=1,
                    end_epoch=301,
                    requested_usdc=5.0,
                    max_price=0.5,
                    fee_rate=0.01,
                )
                parent.finish_order(
                    "old-5m-1",
                    status="filled",
                    filled_usdc=5.0,
                    filled_shares=10.0,
                    avg_fill_price=0.5,
                )
                parent.conn.execute(
                    "UPDATE live_orders SET up_won=1, won=0, realized_pnl_usdc=-5.0, "
                    "settled_at='2026-11-25T10:00:00Z', settled_utc_day='2026-11-25' "
                    "WHERE slug='old-5m-1'"
                )
                parent.conn.commit()
                # Insert 1 fresh NO loss today in reactive ledger
                child.begin_order(
                    slug="new-15m-1",
                    symbol="ETH",
                    condition_id="c2",
                    token_id="t2",
                    side="NO",
                    start_epoch=10,
                    end_epoch=910,
                    requested_usdc=10.0,
                    max_price=0.5,
                    fee_rate=0.01,
                )
                child.finish_order(
                    "new-15m-1",
                    status="filled",
                    filled_usdc=10.0,
                    filled_shares=20.0,
                    avg_fill_price=0.5,
                )
                child.settle_order("new-15m-1", up_won=True, is_win=False, realized_pnl_usdc=-10.0)

                ex = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=child,
                    reservation_path=root / ".wallet_reservations.json",
                )
                m = ex.risk_metrics()
                self.assertEqual(m["side_consecutive_losses"]["NO"], 1)
                self.assertEqual(m["consecutive_losses"], 1)
            finally:
                parent.close()
                child.close()


if __name__ == "__main__":
    unittest.main()
