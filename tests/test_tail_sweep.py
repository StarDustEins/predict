"""Unit tests for Tail Certainty Sweep (尾盘确定性扫盘) strategy, whitelist, store, and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from predict.cli import app
from predict.strategies.tail_sweep import (
    AskLevel,
    TailSweepConfig,
    TailSweepStore,
    TailSweepTelegramClient,
    UserWhitelist,
    align_price_to_tick,
    classify_market_source,
    compute_pool_budget,
    evaluate_events_with_books,
    fetch_gamma_events_v1_v2,
    format_clob_buy_params,
    format_tail_candidate_msg,
    official_resolution_yes,
    parse_gamma_fee_schedule,
    plan_maker_limit_buy,
    polymarket_fee,
    status_reserves_budget,
    walk_tail_ask_depth,
)
from predict.strategies.tail_sweep.runner import handle_telegram_callback, revalidate_ticket


class _FakeHttpResp:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


class _FakeGammaClient:
    def __init__(self, v1_rows: list[dict[str, Any]], v2_rows: list[dict[str, Any]]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._v1 = v1_rows
        self._v2 = v2_rows

    def get(
        self, url: str, *, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> _FakeHttpResp:
        _ = (url, kwargs)
        p = dict(params or {})
        self.calls.append(p)
        if p.get("version") == "v2":
            return _FakeHttpResp(self._v2 if p.get("offset", 0) == 0 else [])
        return _FakeHttpResp(self._v1 if p.get("offset", 0) == 0 else [])


class _FakeTgHttp:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def post(self, url: str, *, json: dict[str, Any], timeout: float = 10.0) -> _FakeHttpResp:
        _ = timeout
        method = url.rsplit("/", 1)[-1]
        self.posts.append((method, dict(json)))
        if method == "sendMessage":
            return _FakeHttpResp({"ok": True, "result": {"message_id": 42}})
        return _FakeHttpResp({"ok": True, "result": True})


class TailSweepMathAndExecutionTests(unittest.TestCase):
    def test_config_rejects_high_fee_cap(self) -> None:
        with self.assertRaises(ValueError):
            TailSweepConfig(max_fee_rate=0.05)
        with self.assertRaises(ValueError):
            TailSweepConfig(min_hours_to_expiry=72.0, max_hours_to_expiry=6.0)
        with self.assertRaises(ValueError):
            TailSweepConfig(capital_allocation_pct=1.2)

    def test_polymarket_fee_and_clob_precision_for_001_and_0001_ticks(self) -> None:
        # 1% fee at 0.96 -> 0.01 * 0.96 * 0.04 = 0.000384
        self.assertAlmostEqual(polymarket_fee(0.96, 0.01), 0.000384, places=9)
        self.assertAlmostEqual(polymarket_fee(0.96, 0.05), 0.00192, places=9)

        # Tick 0.01: 8.29 shares @ 0.96 -> 8 whole shares, 8 * 0.96 = 7.68 (2dp)
        kind1, val1 = format_clob_buy_params(8.29, 5.0, Decimal("0.96"))
        self.assertEqual(kind1, "shares")
        self.assertEqual(val1, Decimal("8"))

        # Tick 0.001: 5 shares @ 0.965 -> 5 * 0.965 = 4.825 (3dp -> fallback to 2dp USDC >= 4.83)
        kind2, val2 = format_clob_buy_params(5.0, 5.0, Decimal("0.965"))
        self.assertEqual(kind2, "usdc")
        self.assertEqual(val2, Decimal("4.83"))
        self.assertGreaterEqual(val2.as_tuple().exponent, -2)

        # Tick alignment caps at max_price
        self.assertEqual(align_price_to_tick(0.985, 0.001, cap=0.985), Decimal("0.985"))
        self.assertEqual(align_price_to_tick(0.989, 0.01, cap=0.985), Decimal("0.98"))

    def test_pool_budget_enforces_60_percent_cap_and_open_exposure(self) -> None:
        cfg = TailSweepConfig(
            capital_allocation_pct=0.60,
            max_single_market_pct=0.25,
            max_order_usdc=200.0,
            min_cash_reserve_usdc=2.0,
        )
        # Equity 1000 -> 60% pool = 600, open exposure 500 -> remaining = 100
        # Single market cap = 600 * 0.25 = 150 -> target = min(100, cash-2, 150) = 100
        bud = compute_pool_budget(
            total_equity_usdc=1000.0,
            available_cash_usdc=300.0,
            open_exposure_usdc=500.0,
            config=cfg,
        )
        self.assertEqual(bud.pool_cap_usdc, 600.0)
        self.assertEqual(bud.pool_remaining_usdc, 100.0)
        self.assertEqual(bud.single_market_cap_usdc, 150.0)
        self.assertEqual(bud.suggested_target_usdc, 100.0)

    def test_walk_tail_ask_depth_respects_50_pct_depth_cap_and_min_net(self) -> None:
        cfg = TailSweepConfig(
            min_price=0.95,
            max_price=0.985,
            min_net_profit=0.010,
            execution_buffer=0.002,
            max_depth_fraction=0.50,
            min_depth_usdc=25.0,
        )
        levels = [
            AskLevel(price=0.965, size=60.0),  # 57.90 USDC
            AskLevel(price=0.975, size=60.0),  # 58.50 USDC
            AskLevel(price=0.990, size=200.0),  # above max_price -> must stop here
        ]
        plan = walk_tail_ask_depth(
            levels,
            target_usdc=100.0,
            available_cash_usdc=500.0,
            min_shares=5.0,
            fee_rate=0.01,
            tick_size=0.001,
            hours_to_expiry=24.0,
            config=cfg,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        # Total eligible = 57.9 + 58.5 = 116.4; 50% cap = 58.2 USDC
        self.assertLessEqual(plan.amount_usdc, 58.5)
        self.assertLessEqual(plan.limit_price, Decimal("0.985"))
        self.assertGreaterEqual(plan.net_profit_per_share, 0.010)
        self.assertGreater(plan.annualized_apr, 5.0)  # >500% APR for ~2.5% in 24h

        # At 0.985 with 1% fee + 0.002 buffer: net = 1 - 0.985 - 0.000148 - 0.002 = 0.01285 >= 0.010
        tight_plan = walk_tail_ask_depth(
            [AskLevel(price=0.985, size=100.0)],
            target_usdc=30.0,
            available_cash_usdc=100.0,
            min_shares=5.0,
            fee_rate=0.01,
            tick_size=0.001,
            hours_to_expiry=12.0,
            config=cfg,
        )
        self.assertIsNotNone(tight_plan)

        # If min_net_profit is raised to 0.02, 0.985 must be rejected
        stricter = TailSweepConfig(min_net_profit=0.020)
        self.assertIsNone(
            walk_tail_ask_depth(
                [AskLevel(price=0.985, size=100.0)],
                target_usdc=30.0,
                available_cash_usdc=100.0,
                min_shares=5.0,
                fee_rate=0.01,
                tick_size=0.001,
                hours_to_expiry=12.0,
                config=stricter,
            )
        )

    def test_maker_limit_buy_zero_fee_below_ask(self) -> None:
        cfg = TailSweepConfig(order_mode="limit_maker")
        plan = plan_maker_limit_buy(
            best_bid=0.960,
            best_ask=0.975,
            eligible_depth_usdc=200.0,
            target_usdc=50.0,
            available_cash_usdc=100.0,
            min_shares=5.0,
            tick_size=0.001,
            hours_to_expiry=24.0,
            config=cfg,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.order_mode, "limit_maker")
        self.assertEqual(plan.fee_rate, 0.0)
        self.assertEqual(plan.limit_price, Decimal("0.96"))

    def test_official_resolution_and_budget_reservation_match_rust(self) -> None:
        self.assertTrue(
            official_resolution_yes(closed=True, yes_price=1, no_price=0, uma_status="resolved")
        )
        self.assertFalse(
            official_resolution_yes(
                closed=True, yes_price=0, no_price=1, resolution_status="Resolved"
            )
        )
        self.assertIsNone(
            official_resolution_yes(closed=True, yes_price=1, no_price=0, uma_status=None)
        )
        self.assertIsNone(
            official_resolution_yes(closed=False, yes_price=1, no_price=0, uma_status="resolved")
        )
        self.assertFalse(status_reserves_budget("rejected"))
        self.assertFalse(status_reserves_budget("not_filled_verified"))
        self.assertTrue(status_reserves_budget("filled"))
        self.assertTrue(status_reserves_budget("submitting"))
        self.assertTrue(status_reserves_budget("unknown_after_error"))


class TailSweepWhitelistAndScannerTests(unittest.TestCase):
    def test_whitelist_allows_objective_sources_and_blocks_uma_risks(self) -> None:
        # 1. Objective crypto expiry on Binance -> ALLOWED
        v_crypto = classify_market_source(
            event_slug="eth-above-nov-26",
            market_slug="ethereum-above-1800-on-november-26-2026",
            event_title="Ethereum above ___ on November 26?",
            question="Will the price of Ethereum be above $1,800 on November 26?",
            description="Resolves using the Binance ETH/USDT 1m candle close.",
            resolution_source="https://www.binance.com/en/trade/ETH_USDT",
            uma_status=None,
            tags=("ethereum", "crypto-prices"),
            allowed_categories=("macro_econ", "sports_official", "crypto_expiry"),
        )
        self.assertTrue(v_crypto.allowed)
        self.assertEqual(v_crypto.category, "crypto_expiry")

        # 2. Objective macro release on BLS -> ALLOWED
        v_macro = classify_market_source(
            event_slug="us-cpi-november",
            market_slug="us-cpi-below-3pct",
            event_title="US CPI YoY in November",
            question="Will US CPI be below 3.0%?",
            description="Official Bureau of Labor Statistics CPI release.",
            resolution_source="https://www.bls.gov/cpi/",
            uma_status=None,
            tags=("economy", "cpi"),
            allowed_categories=("macro_econ", "sports_official", "crypto_expiry"),
        )
        self.assertTrue(v_macro.allowed)
        self.assertEqual(v_macro.category, "macro_econ")

        # 3. Politics / election -> REJECTED by default objective whitelist
        v_pol = classify_market_source(
            event_slug="next-premier-victoria",
            market_slug="will-jess-wilson-be-premier",
            event_title="Next Premier of Victoria",
            question="Will Jess Wilson be the next Premier of Victoria?",
            description="Official election result.",
            resolution_source="https://www.vic.gov.au/premier",
            uma_status=None,
            tags=("politics", "elections"),
            allowed_categories=("macro_econ", "sports_official", "crypto_expiry"),
        )
        self.assertFalse(v_pol.allowed)

        # 4. Subjective UMA red flag -> REJECTED even with a domain
        v_subj = classify_market_source(
            event_slug="fed-rumor",
            market_slug="fed-rumor-market",
            event_title="Fed statement",
            question="Will Fed Chair say inflation is defeated?",
            description="Resolves according to a consensus of credible reporting.",
            resolution_source="https://www.federalreserve.gov/",
            uma_status=None,
            tags=("fed",),
            allowed_categories=("macro_econ",),
        )
        self.assertFalse(v_subj.allowed)
        self.assertIn("主观表述", v_subj.reason)

        # 5. UMA disputed status -> HARD REJECT even if manually whitelisted
        wl = UserWhitelist(approved_slugs={"ethereum-above-1800-on-november-26-2026"})
        v_disp = classify_market_source(
            event_slug="eth-above-nov-26",
            market_slug="ethereum-above-1800-on-november-26-2026",
            event_title="Ethereum above ___ on November 26?",
            question="Will the price of Ethereum be above $1,800 on November 26?",
            description="Binance ETH/USDT",
            resolution_source="https://www.binance.com/en/trade/ETH_USDT",
            uma_status="disputed",
            tags=("crypto-prices",),
            allowed_categories=("crypto_expiry",),
            user_whitelist=wl,
        )
        self.assertFalse(v_disp.allowed)
        self.assertIn("UMA", v_disp.reason)

    def test_gamma_dual_version_fetch_and_full_filter_funnel(self) -> None:
        now = datetime(2026, 11, 26, 8, 0, 0, tzinfo=UTC)
        end_ok = (now + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
        end_too_soon = (now + timedelta(hours=3)).isoformat().replace("+00:00", "Z")

        v1_events = [
            {
                "slug": "eth-expiry-v1",
                "title": "Ethereum above ___ on Nov 27?",
                "tags": [{"slug": "crypto-prices"}, {"slug": "ethereum"}],
                "markets": [
                    # PASS: 1% fee, 24h left, NO side at 0.960 / 0.972, Binance source
                    {
                        "id": "m_pass_no",
                        "slug": "eth-above-2500-nov-27",
                        "question": "Will Ethereum be above $2,500 on Nov 27?",
                        "description": "Resolves via Binance ETH/USDT 1m close.",
                        "conditionId": "0xcond1",
                        "endDate": end_ok,
                        "closed": False,
                        "acceptingOrders": True,
                        "enableOrderBook": True,
                        "feesEnabled": True,
                        "feeType": "crypto_fees_v2",
                        "feeSchedule": {"rate": 0.01, "exponent": 1, "takerOnly": True},
                        "liquidityNum": 5000.0,
                        "bestBid": 0.028,
                        "bestAsk": 0.040,
                        "outcomes": '["Yes", "No"]',
                        "clobTokenIds": '["tok_yes_1", "tok_no_1"]',
                        "resolutionSource": "https://www.binance.com/en/trade/ETH_USDT",
                    },
                    # REJECT: 5% high fee (e.g. BTC 5% market)
                    {
                        "id": "m_high_fee",
                        "slug": "btc-high-fee-5pct",
                        "question": "Will Bitcoin be above $50,000 on Nov 27?",
                        "description": "Binance BTC/USDT",
                        "conditionId": "0xcond2",
                        "endDate": end_ok,
                        "closed": False,
                        "acceptingOrders": True,
                        "enableOrderBook": True,
                        "feesEnabled": True,
                        "feeType": "btc_5pct",
                        "feeSchedule": {"rate": 0.05, "exponent": 1, "takerOnly": True},
                        "liquidityNum": 9000.0,
                        "bestBid": 0.965,
                        "bestAsk": 0.975,
                        "outcomes": '["Yes", "No"]',
                        "clobTokenIds": '["tok_yes_2", "tok_no_2"]',
                        "resolutionSource": "https://www.binance.com/en/trade/BTC_USDT",
                    },
                    # REJECT: < 6h left
                    {
                        "id": "m_too_soon",
                        "slug": "eth-too-soon",
                        "question": "Will Ethereum be above $1,500?",
                        "description": "Binance ETH/USDT",
                        "conditionId": "0xcond3",
                        "endDate": end_too_soon,
                        "closed": False,
                        "acceptingOrders": True,
                        "enableOrderBook": True,
                        "feesEnabled": True,
                        "feeSchedule": {"rate": 0.01, "exponent": 1, "takerOnly": True},
                        "liquidityNum": 5000.0,
                        "bestBid": 0.965,
                        "bestAsk": 0.975,
                        "outcomes": '["Yes", "No"]',
                        "clobTokenIds": '["tok_yes_3", "tok_no_3"]',
                        "resolutionSource": "https://www.binance.com/en/trade/ETH_USDT",
                    },
                ],
            }
        ]
        v2_events = [
            {
                "slug": "sol-expiry-v2",
                "title": "Solana above ___ on Nov 27?",
                "tags": [{"slug": "crypto-prices"}, {"slug": "solana"}],
                "markets": [
                    # PASS: V2 market using positionIds, 0% fee, YES side at 0.955 / 0.968
                    {
                        "id": "m_v2_pass",
                        "slug": "sol-above-60-nov-27",
                        "question": "Will Solana be above $60 on Nov 27?",
                        "description": "Resolves via Binance SOL/USDT.",
                        "conditionId": "0xcond_v2",
                        "endDate": end_ok,
                        "closed": False,
                        "acceptingOrders": True,
                        "enableOrderBook": True,
                        "feesEnabled": False,
                        "liquidityNum": 3000.0,
                        "bestBid": 0.955,
                        "bestAsk": 0.968,
                        "outcomes": ["Yes", "No"],
                        "positionIds": ["pos_v2_yes", "pos_v2_no"],
                        "resolutionSource": "https://www.binance.com/en/trade/SOL_USDT",
                    }
                ],
            }
        ]

        fake_http = _FakeGammaClient(v1_events, v2_events)
        cfg = TailSweepConfig(max_fee_rate=0.02, min_depth_usdc=25.0)
        tagged, v1_cnt, v2_cnt = fetch_gamma_events_v1_v2(fake_http, config=cfg, now_utc=now)  # type: ignore[arg-type]
        self.assertEqual(v1_cnt, 1)
        self.assertEqual(v2_cnt, 1)
        # Verify both default (no version) and version=v2 calls were executed
        versions_called = [c.get("version") for c in fake_http.calls]
        self.assertIn(None, versions_called)
        self.assertIn("v2", versions_called)

        fake_books = {
            "tok_no_1": {
                "asset_id": "tok_no_1",
                "tick_size": "0.001",
                "min_order_size": "5",
                "bids": [{"price": "0.960", "size": "120"}],
                "asks": [{"price": "0.972", "size": "150"}],
            },
            "pos_v2_yes": {
                "asset_id": "pos_v2_yes",
                "tick_size": "0.001",
                "min_order_size": "5",
                "bids": [{"price": "0.955", "size": "100"}],
                "asks": [{"price": "0.968", "size": "100"}],
            },
        }
        res = evaluate_events_with_books(
            tagged,
            config=cfg,
            book_fetcher=lambda aids: {k: fake_books[k] for k in aids if k in fake_books},
            now_utc=now,
            v1_events_count=v1_cnt,
            v2_events_count=v2_cnt,
        )
        self.assertEqual(res.unique_markets, 4)
        self.assertEqual(res.funnel.get("drop_high_fee"), 1)
        self.assertEqual(res.funnel.get("drop_time_window"), 1)
        self.assertEqual(len(res.candidates), 2)
        # V2 0%-fee at 0.968 has higher net profit & APR than V1 1%-fee at 0.972 -> ranked #1
        self.assertEqual(res.candidates[0].protocol_version, "v2")
        self.assertEqual(res.candidates[0].side, "YES")
        self.assertEqual(res.candidates[1].protocol_version, "v1")
        self.assertEqual(res.candidates[1].side, "NO")

    def test_parse_gamma_fee_schedule_rejects_missing_schedule_when_enabled(self) -> None:
        self.assertEqual(parse_gamma_fee_schedule({"feesEnabled": False}), (0.0, 1, True))
        self.assertEqual(parse_gamma_fee_schedule({"feesEnabled": True}), (None, None, True))
        self.assertEqual(
            parse_gamma_fee_schedule(
                {"feesEnabled": True, "feeSchedule": {"rate": 0.01, "exponent": 1}}
            ),
            (0.01, 1, True),
        )


class TailSweepStoreNotifyAndCliTests(unittest.TestCase):
    def _sample_scan(self) -> Any:
        now = datetime(2026, 11, 26, 8, 0, 0, tzinfo=UTC)
        end_ok = (now + timedelta(hours=18)).isoformat().replace("+00:00", "Z")
        ev = (
            "v2",
            {
                "slug": "sol-above-nov-27",
                "title": "Solana above ___ on Nov 27?",
                "tags": [{"slug": "crypto-prices"}],
                "markets": [
                    {
                        "id": "m1",
                        "slug": "sol-above-60-nov-27",
                        "question": "Will Solana be above $60 on Nov 27?",
                        "description": "Binance SOL/USDT official close.",
                        "conditionId": "0xcond1",
                        "endDate": end_ok,
                        "closed": False,
                        "acceptingOrders": True,
                        "enableOrderBook": True,
                        "feesEnabled": True,
                        "feeSchedule": {"rate": 0.01, "exponent": 1},
                        "liquidityNum": 5000.0,
                        "bestBid": 0.958,
                        "bestAsk": 0.968,
                        "outcomes": ["Yes", "No"],
                        "positionIds": ["pos_yes", "pos_no"],
                        "resolutionSource": "https://www.binance.com/en/trade/SOL_USDT",
                    }
                ],
            },
        )
        book = {
            "pos_yes": {
                "asset_id": "pos_yes",
                "tick_size": "0.001",
                "min_order_size": "5",
                "bids": [{"price": "0.958", "size": "200"}],
                "asks": [{"price": "0.968", "size": "200"}],
            }
        }
        return evaluate_events_with_books(
            [ev],
            config=TailSweepConfig(),
            book_fetcher=lambda _: book,
            now_utc=now,
            v1_events_count=0,
            v2_events_count=1,
        )

    def test_store_crash_recovery_idempotency_and_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "tail_sweep.sqlite3"
            wl_path = Path(tmp) / "whitelist.json"
            cfg = TailSweepConfig(daily_loss_limit_usdc=20.0)
            store = TailSweepStore(db_path)
            rows = store.record_scan(self._sample_scan())
            self.assertEqual(len(rows), 1)
            row = rows[0]
            tid = row["ticket_id"]

            # Notification formatting & throttling
            msg = format_tail_candidate_msg(row)
            for kw in (tid, "买 YES", "1.0%", "年化", "binance.com", "predict tail-sweep buy"):
                self.assertIn(kw, msg)
            self.assertTrue(store.should_notify(row, config=cfg, now_ts=1000.0))
            store.mark_notified(tid, 0.968, now_ts=1000.0)
            refreshed = store.get_candidate(tid)
            assert refreshed is not None
            self.assertFalse(store.should_notify(refreshed, config=cfg, now_ts=1200.0))
            self.assertTrue(store.should_notify(refreshed, config=cfg, now_ts=5000.0))

            # Telegram two-step callback: read-only mode blocks buy, blk adds to whitelist
            tg = TailSweepTelegramClient(token="123:abc", chat_id="999")
            tg_http = _FakeTgHttp()
            wl = UserWhitelist()
            res_ask = handle_telegram_callback(
                callback={"id": "cb1", "data": f"ts:ask:{tid}"},
                http=tg_http,  # type: ignore[arg-type]
                tg=tg,
                store=store,
                user_whitelist=wl,
                wl_path=wl_path,
                config=cfg,
                execute=False,
                env_file=None,
            )
            self.assertIn("只读模式", res_ask or "")

            handle_telegram_callback(
                callback={"id": "cb2", "data": f"ts:blk:{tid}"},
                http=tg_http,  # type: ignore[arg-type]
                tg=tg,
                store=store,
                user_whitelist=wl,
                wl_path=wl_path,
                config=cfg,
                execute=False,
                env_file=None,
            )
            self.assertIn("sol-above-60-nov-27", UserWhitelist.load(wl_path).blocked_slugs)

            # Begin order -> simulates crash before finish -> reopen marks unknown_after_error
            store.begin_order(
                candidate_key=row["candidate_key"],
                ticket_id=tid,
                slug=row["slug"],
                event_slug=row["event_slug"],
                question=row["question"],
                condition_id=row["condition_id"],
                side=row["side"],
                outcome_label=row["outcome_label"],
                asset_id=row["asset_id"],
                protocol_version=row["protocol_version"],
                order_mode="fak",
                requested_usdc=40.0,
                requested_shares=41.0,
                limit_price="0.968",
                fee_rate=0.01,
                now_ts=2000.0,
            )
            store.close()

            reopened = TailSweepStore(db_path)
            paused, reason = reopened.risk_status(cfg, now_ts=2010.0)
            self.assertTrue(paused)
            self.assertIn("待核对", reason)
            # Mark rejected -> unblocks risk and releases budget
            reopened.finish_order(
                candidate_key=row["candidate_key"], status="rejected", now_ts=2020.0
            )
            paused2, _ = reopened.risk_status(cfg, now_ts=2030.0)
            self.assertFalse(paused2)
            self.assertEqual(reopened.open_exposure_usdc(), 0.0)

            # Re-attempt -> filled -> settle win
            reopened.begin_order(
                candidate_key=row["candidate_key"],
                ticket_id=tid,
                slug=row["slug"],
                event_slug=row["event_slug"],
                question=row["question"],
                condition_id=row["condition_id"],
                side=row["side"],
                outcome_label=row["outcome_label"],
                asset_id=row["asset_id"],
                protocol_version=row["protocol_version"],
                order_mode="fak",
                requested_usdc=40.0,
                requested_shares=41.32,
                limit_price="0.968",
                fee_rate=0.01,
                now_ts=2040.0,
            )
            reopened.finish_order(
                candidate_key=row["candidate_key"],
                status="filled",
                order_id="0xord1",
                filled_usdc=40.0,
                filled_shares=41.32,
                avg_fill_price=0.968,
                now_ts=2045.0,
            )
            self.assertEqual(reopened.open_exposure_usdc(), 40.0)
            pnl = reopened.settle_order(
                candidate_key=row["candidate_key"], yes_won=True, now_ts=3000.0
            )
            self.assertAlmostEqual(pnl or 0.0, 1.32, places=2)
            self.assertEqual(reopened.open_exposure_usdc(), 0.0)
            reopened.close()

    def test_revalidate_ticket_blocks_fee_hike_or_price_drift(self) -> None:
        now = datetime(2026, 11, 26, 8, 0, 0, tzinfo=UTC)
        end_ok = (now + timedelta(hours=18)).isoformat().replace("+00:00", "Z")
        with tempfile.TemporaryDirectory() as tmp:
            store = TailSweepStore(Path(tmp) / "ts.sqlite3")
            rows = store.record_scan(self._sample_scan())
            ticket = rows[0]

            class _HikedFeeHttp:
                def get(self, url: str, **kwargs: Any) -> _FakeHttpResp:
                    _ = (url, kwargs)
                    return _FakeHttpResp(
                        {
                            "slug": ticket["slug"],
                            "closed": False,
                            "acceptingOrders": True,
                            "endDate": end_ok,
                            "feesEnabled": True,
                            "feeSchedule": {"rate": 0.05, "exponent": 1},
                        }
                    )

            rev = revalidate_ticket(
                ticket=ticket,
                store=store,
                config=TailSweepConfig(max_fee_rate=0.02),
                http=_HikedFeeHttp(),  # type: ignore[arg-type]
                total_equity_usdc=1000.0,
                available_cash_usdc=800.0,
                now_utc=now,
            )
            self.assertFalse(rev.ok)
            self.assertIn("手续费率", rev.reason)
            store.close()

    def test_cli_help_whitelist_and_execute_guard(self) -> None:
        runner = CliRunner()
        for args in (
            ["tail-sweep", "--help"],
            ["tail-sweep", "scan", "--help"],
            ["tail-sweep", "watch", "--help"],
            ["tail-sweep", "buy", "--help"],
        ):
            res = runner.invoke(app, args)
            self.assertEqual(res.exit_code, 0, f"failed for {args}: {res.output}")

        with tempfile.TemporaryDirectory() as tmp:
            # --execute without --yes must fail cleanly
            res_guard = runner.invoke(
                app, ["tail-sweep", "buy", "TS-123456", "--execute", "--data-dir", tmp]
            )
            self.assertNotEqual(res_guard.exit_code, 0)

            res_wl = runner.invoke(
                app,
                [
                    "tail-sweep",
                    "whitelist",
                    "--add-domain",
                    "bls.gov",
                    "--block-keyword",
                    "btc-updown-5m",
                    "--data-dir",
                    tmp,
                ],
            )
            self.assertEqual(res_wl.exit_code, 0, res_wl.output)
            self.assertIn("bls.gov", res_wl.output)
            self.assertIn("btc-updown-5m", res_wl.output)

            res_st = runner.invoke(app, ["tail-sweep", "status", "--data-dir", tmp])
            self.assertEqual(res_st.exit_code, 0, res_st.output)


if __name__ == "__main__":
    unittest.main()
