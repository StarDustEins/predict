"""Paper copy-follow tests. No network."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from poly_mm.copy_follow.config import CopyFollowConfig, WalletConfig, load_config  # noqa: E402
from poly_mm.copy_follow.events import ActivityEvent, normalize_activity_row  # noqa: E402
from poly_mm.copy_follow.execution import clip_live_order, plan_buy, plan_sell  # noqa: E402
from poly_mm.copy_follow.feed import parse_book, parse_positions_payload  # noqa: E402
from poly_mm.copy_follow.live import (  # noqa: E402
    LiveSubmit,
    collateral_to_usdc,
    resolve_api_creds,
)
from poly_mm.copy_follow.notify import format_fill, send_telegram  # noqa: E402
from poly_mm.copy_follow.paper import PaperRunner, main  # noqa: E402
from poly_mm.copy_follow.risk import (  # noqa: E402
    evaluate_drawdown,
    evaluate_wallet_health,
    next_api_error_state,
    utc_day,
)
from poly_mm.copy_follow.signals import Aggregator  # noqa: E402
from poly_mm.copy_follow.sizing import size_buy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "research" / "copy_follow_paper.json"
NOW = 1_700_000_000


def _wallet(**overrides: object) -> WalletConfig:
    payload: dict[str, object] = {
        "alias": "ndb1",
        "address": "0xndb1",
        "enabled": True,
        "weight": 1.0,
        "max_market_cap": 0.50,
        "min_trigger_usd": 100.0,
        "max_slippage": 0.02,
        "min_entry_price": 0.15,
        "max_entry_price": 0.92,
        "reference_equity_usdc": 1000.0,
    }
    payload.update(overrides)
    return WalletConfig.model_validate(payload)


def _config(*wallets: WalletConfig, **overrides: object) -> CopyFollowConfig:
    payload: dict[str, object] = {
        "execution": "paper",
        "total_equity_usdc": 1000,
        "cash_buffer": 0.15,
        "min_order_usdc": 10,
        "min_shares": 5,
        "aggregate_window_sec": 600,
        "daily_drawdown_halt": 0.05,
        "max_consecutive_api_errors": 5,
        "title_blocklist": ["up or down"],
        "wallets": list(wallets) or [_wallet()],
    }
    payload.update(overrides)
    return CopyFollowConfig.model_validate(payload)


def _row(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "TRADE",
        "slug": "election",
        "title": "Election winner",
        "timestamp": NOW,
        "outcome": "Yes",
        "price": 0.50,
        "size": 400,
        "usdc_size": 200,
        "transaction_hash": "0xabc",
        "condition_id": "cond",
        "asset": "tok",
        "side": "BUY",
    }
    payload.update(overrides)
    return payload


def _book(bid: str = "0.49", ask: str = "0.51", tick: str | None = "0.01") -> dict[str, object]:
    payload: dict[str, object] = {
        "bids": [{"price": bid, "size": "20"}],
        "asks": [{"price": ask, "size": "20"}],
    }
    if tick is not None:
        payload["tick_size"] = tick
    return payload


def _runner(tmp_path: Path, config: CopyFollowConfig, **transports: object) -> PaperRunner:
    return PaperRunner(
        config,
        tmp_path / "copy.sqlite3",
        clock=lambda: NOW,
        activity_transport=transports.get("activity"),
        positions_transport=transports.get("positions"),
        book_transport=transports.get("book"),
        leaderboard_transport=transports.get("leaderboard"),
    )


def test_idempotency_key_includes_alias() -> None:
    left = normalize_activity_row(_row(), alias="ndb1")
    right = normalize_activity_row(_row(), alias="hobits")
    assert left is not None and right is not None
    assert left.idempotency_key()[0] == "ndb1"
    assert left.idempotency_key() != right.idempotency_key()


def test_same_chain_fill_is_stored_for_each_alias(tmp_path: Path) -> None:
    def activity(_url: str) -> list[dict[str, object]]:
        return [_row()]

    def positions(_url: str) -> list[dict[str, object]]:
        return [{"currentValue": 1000, "size": 10, "asset": "tok", "conditionId": "cond"}]

    config = _config(
        _wallet(alias="ndb1", weight=0.5),
        _wallet(alias="hobits", address="0xhobits", weight=0.5),
    )
    with _runner(
        tmp_path,
        config,
        activity=activity,
        positions=positions,
        book=lambda _url: _book(),
    ) as runner:
        runner.run_once()
        assert runner.ledger.count_events() == 2


def test_duplicate_activity_row_is_stored_once(tmp_path: Path) -> None:
    row = _row()
    urls: list[str] = []

    def activity(url: str) -> list[dict[str, object]]:
        urls.append(url)
        return [row, dict(row)]

    def positions(url: str) -> list[dict[str, object]]:
        urls.append(url)
        return [{"currentValue": 1000, "size": 10, "asset": "tok", "conditionId": "cond"}]

    def book(url: str) -> dict[str, object]:
        urls.append(url)
        return _book()

    leaderboard_urls: list[str] = []

    def leaderboard(url: str) -> dict[str, int]:
        leaderboard_urls.append(url)
        return {"pnl": 1}

    with _runner(
        tmp_path,
        _config(),
        activity=activity,
        positions=positions,
        book=book,
        leaderboard=leaderboard,
    ) as runner:
        first = runner.run_once()
        second = runner.run_once()
        assert runner.ledger.count_events() == 1
        assert len(runner.ledger.list_intents()) == 1

    assert len(first.intents) == 1
    assert second.intents == []
    assert first.intents[0].status == "would_rest"
    assert first.intents[0].limit_price < first.intents[0].best_ask
    assert leaderboard_urls == []
    assert urls
    assert all("/order" not in url for url in urls)
    assert all("offset" not in url for url in urls)


def test_non_trades_do_not_signal_and_redeem_needs_a_position(tmp_path: Path) -> None:
    rows = [
        _row(type=kind, transaction_hash=f"0x{kind}", side="", asset=kind.lower())
        for kind in ("SPLIT", "CONVERSION", "MERGE", "REWARD", "YIELD")
    ]
    rows.append(
        _row(
            type="REDEEM",
            transaction_hash="0xheld",
            condition_id="held",
            asset="held-token",
            side="",
            title="Held market",
        )
    )
    rows.append(
        _row(
            type="REDEEM",
            transaction_hash="0xother",
            condition_id="other",
            asset="other-token",
            side="",
            title="Other market",
        )
    )

    def activity(_url: str) -> list[dict[str, object]]:
        return rows

    def positions(_url: str) -> list[dict[str, object]]:
        return [{"currentValue": 1000, "size": 1, "asset": "unused", "conditionId": "unused"}]

    with _runner(tmp_path, _config(), activity=activity, positions=positions, book=_book) as runner:
        runner.ledger.set_position("ndb1", "held-token", "held", "Yes", 4, 4)
        summary = runner.run_once()
        assert summary.signals == []
        assert runner.ledger.count_redeems(alias="ndb1", condition_id="held") == 1
        assert runner.ledger.count_redeems(alias="ndb1", condition_id="other") == 0
        assert runner.ledger.token_shares("ndb1", "held-token") == 4


def test_up_or_down_title_is_skipped(tmp_path: Path) -> None:
    def activity(_url: str) -> list[dict[str, object]]:
        return [_row(title="Bitcoin Up or Down", slug="btc-up-or-down-15m")]

    def positions(_url: str) -> list[dict[str, object]]:
        return [{"currentValue": 1000, "size": 1, "asset": "tok", "conditionId": "cond"}]

    with _runner(tmp_path, _config(), activity=activity, positions=positions, book=_book) as runner:
        summary = runner.run_once()
    assert summary.signals == []
    assert "title_blocklist" in summary.skip_reasons


def test_sports_skip_requires_end_timestamp_and_marker(tmp_path: Path) -> None:
    rows = [
        _row(
            title="NBA finals live",
            slug="nba-finals",
            transaction_hash="0xnear",
            condition_id="near",
            asset="near-token",
            end_timestamp=NOW + 100,
        ),
        _row(
            title="NBA finals open",
            slug="nba-open",
            transaction_hash="0xmissing",
            condition_id="missing",
            asset="missing-token",
        ),
        _row(
            title="NBA finals later",
            slug="nba-later",
            transaction_hash="0xfar",
            condition_id="far",
            asset="far-token",
            end_timestamp=NOW + 5_000,
        ),
        _row(
            title="Senate election",
            slug="senate",
            transaction_hash="0xelection",
            condition_id="election",
            asset="election-token",
            end_timestamp=NOW + 100,
        ),
    ]

    def activity(_url: str) -> list[dict[str, object]]:
        return rows

    def positions(_url: str) -> list[dict[str, object]]:
        return [{"currentValue": 5000, "size": 1, "asset": "other", "conditionId": "other"}]

    with _runner(tmp_path, _config(), activity=activity, positions=positions, book=_book) as runner:
        summary = runner.run_once()

    assert "near_settlement" in summary.skip_reasons
    emitted = {signal.condition_id for signal in summary.signals}
    assert "near" not in emitted
    assert emitted == {"missing", "far", "election"}


def test_vwap_threshold_and_cooldown() -> None:
    def event(timestamp: int, price: float, size: float, usdc: float) -> ActivityEvent:
        return ActivityEvent(
            event_type="TRADE",
            slug="market",
            title="Market",
            timestamp=timestamp,
            outcome="Yes",
            price=price,
            size=size,
            usdc_size=usdc,
            transaction_hash=f"0x{timestamp}",
            condition_id="c",
            token_id="t",
            side="BUY",
            end_ts=None,
            alias="ndb1",
        )

    signals = Aggregator(600).ingest_all(
        [
            event(1_000, 0.40, 100, 1_000),
            event(1_100, 0.60, 300, 1_000),
            event(1_300, 0.20, 1_000, 9_000),
        ],
        min_trigger_usd=2_000,
    )
    assert len(signals) == 1
    assert signals[0].vwap == pytest.approx(0.55)
    assert signals[0].window_usdc == pytest.approx(2_000)
    assert signals[0].window_size == pytest.approx(400)


def test_sizing_respects_weight_cap_buffer_and_floors() -> None:
    common = {
        "baseline": 50_000.0,
        "total_equity_usdc": 1_000.0,
        "cash_buffer": 0.15,
        "weight": 0.40,
        "max_market_cap": 0.10,
        "local_market_exposure": 0.0,
        "capital_in_positions": 0.0,
        "target_price": 0.50,
        "min_order_usdc": 10.0,
        "min_shares": 5.0,
    }
    def buy(window_buy_usdc: float, **overrides: float | None) -> object:
        params: dict[str, float | None] = dict(common)
        params["window_buy_usdc"] = window_buy_usdc
        params.update(overrides)
        return size_buy(**params)  # type: ignore[arg-type]

    weighted = buy(5_000)
    assert weighted.ok
    assert weighted.order_usdc == pytest.approx(40)
    assert weighted.shares == pytest.approx(80)

    capped = buy(50_000, local_market_exposure=50)
    assert capped.order_usdc == pytest.approx(50)

    buffered = buy(50_000, capital_in_positions=820)
    assert buffered.order_usdc == pytest.approx(30)

    small = buy(1_000)
    assert small.reason == "min_order_usdc"

    few_shares = buy(1_500, target_price=4.0)
    assert few_shares.reason == "min_shares"

    blocked = buy(5_000, baseline=None)
    assert blocked.reason == "no_position_baseline"


def test_incomplete_position_page_blocks_alias(tmp_path: Path) -> None:
    book_urls: list[str] = []

    def activity(_url: str) -> list[dict[str, object]]:
        return [_row(usdc_size=5_000, size=10_000)]

    def positions(_url: str) -> list[dict[str, object]]:
        return [
            {"currentValue": 10, "size": 1, "asset": f"a{index}", "conditionId": "c"}
            for index in range(100)
        ]

    def book(url: str) -> dict[str, object]:
        book_urls.append(url)
        return _book()

    with _runner(tmp_path, _config(), activity=activity, positions=positions, book=book) as runner:
        summary = runner.run_once()
    assert summary.signals
    assert summary.intents == []
    assert "no_position_baseline" in summary.skip_reasons
    assert book_urls == []


def test_ndb1_sell_does_not_change_hobits_shares(tmp_path: Path) -> None:
    def activity(_url: str) -> list[dict[str, object]]:
        return [
            _row(
                side="SELL",
                size=40,
                usdc_size=500,
                price=0.50,
                transaction_hash="0xsell",
                asset="shared",
                condition_id="shared-market",
            )
        ]

    def positions(_url: str) -> list[dict[str, object]]:
        return [
            {
                "currentValue": 5_000,
                "size": 100,
                "asset": "shared",
                "conditionId": "shared-market",
            }
        ]

    with _runner(
        tmp_path,
        _config(),
        activity=activity,
        positions=positions,
        book=lambda _url: _book(),
    ) as runner:
        runner.ledger.set_position("ndb1", "shared", "shared-market", "Yes", 100, 50)
        runner.ledger.set_position("hobits", "shared", "shared-market", "Yes", 80, 40)
        summary = runner.run_once()
        assert runner.ledger.token_shares("hobits", "shared") == 80
        assert runner.ledger.token_shares("ndb1", "shared") == 100

    assert len(summary.intents) == 1
    assert summary.intents[0].alias == "ndb1"
    assert summary.intents[0].side == "SELL"
    assert summary.intents[0].status == "would_rest"


def test_sell_without_token_baseline_is_skipped(tmp_path: Path) -> None:
    def activity(_url: str) -> list[dict[str, object]]:
        return [_row(side="SELL", size=40, usdc_size=500, asset="missing", condition_id="mkt")]

    def positions(_url: str) -> list[dict[str, object]]:
        return [{"currentValue": 5_000, "size": 10, "asset": "other", "conditionId": "else"}]

    with _runner(
        tmp_path,
        _config(),
        activity=activity,
        positions=positions,
        book=lambda _url: _book(),
    ) as runner:
        runner.ledger.set_position("ndb1", "missing", "mkt", "Yes", 50, 25)
        summary = runner.run_once()
        assert runner.ledger.token_shares("ndb1", "missing") == 50

    assert summary.intents == []
    assert "no_position_baseline" in summary.skip_reasons


def test_tight_book_is_post_only_below_the_ask() -> None:
    result = plan_buy(
        alias="ndb1",
        condition_id="c",
        token_id="t",
        target_price=0.50,
        shares=20,
        order_usdc=10,
        min_entry_price=0.15,
        max_entry_price=0.92,
        max_slippage=0.02,
        best_bid=0.49,
        best_ask=0.51,
        tick=0.01,
        tick_source="payload",
    )
    assert result.skip_reason is None
    intent = result.intents[0]
    assert intent.kind == "resting"
    assert intent.ttl_sec == 120
    assert intent.status == "would_rest"
    assert intent.limit_price < 0.51
    assert intent.tick_source == "payload"


def test_wide_book_pulls_back_below_the_ask() -> None:
    quote = parse_book(
        {"bids": [{"price": "0.40", "size": "5"}], "asks": [{"price": "0.80", "size": "5"}]}
    )
    assert quote is not None
    assert quote.tick == pytest.approx(0.01)
    assert quote.tick_source == "default"
    result = plan_buy(
        alias="ndb1",
        condition_id="c",
        token_id="t",
        target_price=0.50,
        shares=20,
        order_usdc=10,
        min_entry_price=0.15,
        max_entry_price=0.92,
        max_slippage=0.02,
        best_bid=quote.best_bid,
        best_ask=quote.best_ask,
        tick=quote.tick,
        tick_source=quote.tick_source,
    )
    intent = result.intents[0]
    assert intent.kind == "pullback"
    assert intent.ttl_sec == 300
    assert intent.limit_price < quote.best_ask
    assert intent.status == "would_rest"


def test_one_tick_market_does_not_cross() -> None:
    best_bid = 0.50
    best_ask = 0.51
    tick = 0.01
    assert best_bid + tick >= best_ask
    result = plan_buy(
        alias="ndb1",
        condition_id="c",
        token_id="t",
        target_price=0.50,
        shares=20,
        order_usdc=10,
        min_entry_price=0.15,
        max_entry_price=0.92,
        max_slippage=0.02,
        best_bid=best_bid,
        best_ask=best_ask,
        tick=tick,
        tick_source="default",
    )
    assert result.skip_reason is None
    intent = result.intents[0]
    assert intent.limit_price < best_ask
    assert intent.status == "would_rest"
    assert intent.kind == "resting"


def test_price_outside_wallet_band_is_skipped() -> None:
    result = plan_buy(
        alias="ndb1",
        condition_id="c",
        token_id="t",
        target_price=0.10,
        shares=100,
        order_usdc=10,
        min_entry_price=0.15,
        max_entry_price=0.92,
        max_slippage=0.02,
        best_bid=0.09,
        best_ask=0.11,
        tick=0.01,
        tick_source="default",
    )
    assert result.skip_reason == "price_band"
    assert result.intents == ()


def test_wallet_health_rules() -> None:
    week = evaluate_wallet_health(-1.0, 5.0, 0.0)
    assert week.status == "paused"
    assert week.reason == "week_pnl"

    mild_week = evaluate_wallet_health(-5.0, 5.0, 100.0)
    assert mild_week.status == "ok"

    month = evaluate_wallet_health(1.0, -0.01, 50.0)
    assert month.status == "paused"
    assert month.reason == "month_pnl"

    hot_month = evaluate_wallet_health(1.0, 121.0, 100.0)
    assert hot_month.status == "paused"
    assert hot_month.reason == "month_exceeds_all"

    inside = evaluate_wallet_health(1.0, 120.0, 100.0)
    assert inside.status == "ok"


def test_drawdown_halts_new_buys_and_still_allows_a_sell(tmp_path: Path) -> None:
    def activity(_url: str) -> list[dict[str, object]]:
        return [
            _row(
                side="BUY",
                transaction_hash="0xbuy",
                condition_id="buy-market",
                asset="buy-token",
                usdc_size=500,
                size=1_000,
            ),
            _row(
                side="SELL",
                transaction_hash="0xsell",
                condition_id="sell-market",
                asset="sell-token",
                usdc_size=500,
                size=40,
                price=0.50,
            ),
        ]

    def positions(_url: str) -> list[dict[str, object]]:
        return [
            {"currentValue": 40, "size": 100, "asset": "sell-token", "conditionId": "sell-market"}
        ]

    with _runner(
        tmp_path,
        _config(),
        activity=activity,
        positions=positions,
        book=lambda _url: _book(),
    ) as runner:
        runner.ledger.set_flag("day_start_utc", utc_day(NOW))
        runner.ledger.set_flag("day_start_equity", "1000")
        runner.ledger.set_flag("paper_equity", "940")
        runner.ledger.set_position("ndb1", "sell-token", "sell-market", "Yes", 100, 40)
        summary = runner.run_once()

    assert summary.halt_new_entries
    assert "HALT_NEW_ENTRIES" in summary.skip_reasons
    assert any(intent.side == "SELL" for intent in summary.intents)
    assert not any(intent.side == "BUY" for intent in summary.intents)
    assert all(intent.status == "would_rest" for intent in summary.intents)


def test_paused_wallet_still_plans_a_sell(tmp_path: Path) -> None:
    def activity(_url: str) -> list[dict[str, object]]:
        return [
            _row(
                side="BUY",
                transaction_hash="0xbuy",
                condition_id="buy-market",
                asset="buy-token",
                usdc_size=500,
                size=1_000,
            ),
            _row(
                side="SELL",
                transaction_hash="0xsell",
                condition_id="sell-market",
                asset="sell-token",
                usdc_size=500,
                size=40,
                price=0.50,
            ),
        ]

    def positions(_url: str) -> list[dict[str, object]]:
        return [
            {"currentValue": 40, "size": 100, "asset": "sell-token", "conditionId": "sell-market"}
        ]

    with _runner(
        tmp_path,
        _config(),
        activity=activity,
        positions=positions,
        book=lambda _url: _book(),
    ) as runner:
        runner.ledger.set_paused("ndb1", True, "week_pnl", NOW)
        runner.ledger.set_position("ndb1", "sell-token", "sell-market", "Yes", 100, 40)
        summary = runner.run_once()

    assert "paused" in summary.skip_reasons
    assert any(intent.side == "SELL" for intent in summary.intents)
    assert not any(intent.side == "BUY" for intent in summary.intents)


class _Gateway:
    def __init__(self, cash: float = 100.0, matched: float = 0.0) -> None:
        self.cash = cash
        self.matched_shares = matched
        self.calls: list[dict[str, object]] = []
        self.cancels: list[str] = []

    def submit(self, **kwargs: object) -> LiveSubmit:
        self.calls.append(kwargs)
        return LiveSubmit(accepted=True, order_id="oid-1", message="live")

    def cancel(self, order_id: str) -> None:
        self.cancels.append(order_id)

    def matched(self, order_id: str) -> float:
        return self.matched_shares

    def collateral_usdc(self) -> float:
        return self.cash


def _live_config() -> CopyFollowConfig:
    return _config(_wallet(live=True), execution="live", max_live_order_usdc=10)


def test_live_arm_clips_and_sends_post_only_buy(tmp_path: Path) -> None:
    gateway = _Gateway()
    with PaperRunner(
        _live_config(),
        tmp_path / "live.sqlite3",
        clock=lambda: NOW,
        activity_transport=lambda _url: [_row(usdc_size=2_000, size=4_000)],
        positions_transport=lambda _url: [
            {"currentValue": 1000, "size": 10, "asset": "tok", "conditionId": "cond"}
        ],
        book_transport=lambda _url: _book(),
        gateway=gateway,
        armed=True,
    ) as runner:
        summary = runner.run_once()

    assert summary.live_sent == 1
    assert "collateral_usdc=100.00" in summary.text
    assert len(gateway.calls) == 1
    call = gateway.calls[0]
    assert call["side"] == "BUY"
    assert float(call["shares"]) >= 5
    assert float(call["price"]) * float(call["shares"]) <= 10.05
    assert "LIVE_SUBMIT" in summary.text


def test_live_does_not_send_when_unarmed_or_cash_is_short(tmp_path: Path) -> None:
    quiet = _Gateway()
    with PaperRunner(
        _live_config(),
        tmp_path / "quiet.sqlite3",
        clock=lambda: NOW,
        activity_transport=lambda _url: [_row(usdc_size=2_000, size=4_000)],
        positions_transport=lambda _url: [
            {"currentValue": 1000, "size": 10, "asset": "tok", "conditionId": "cond"}
        ],
        book_transport=lambda _url: _book(),
        gateway=quiet,
        armed=False,
    ) as runner:
        summary = runner.run_once()
    assert quiet.calls == []
    assert summary.live_sent == 0

    poor = _Gateway(cash=5)
    with PaperRunner(
        _live_config(),
        tmp_path / "poor.sqlite3",
        clock=lambda: NOW,
        activity_transport=lambda _url: [_row(usdc_size=2_000, size=4_000)],
        positions_transport=lambda _url: [
            {"currentValue": 1000, "size": 10, "asset": "tok", "conditionId": "cond"}
        ],
        book_transport=lambda _url: _book(),
        gateway=poor,
        armed=True,
    ) as runner:
        summary = runner.run_once()
    assert poor.calls == []
    assert any("insufficient_cash" in note for note in summary.live_notes)


def test_expired_live_order_is_cancelled(tmp_path: Path) -> None:
    gateway = _Gateway()
    with PaperRunner(
        _live_config(),
        tmp_path / "expire.sqlite3",
        clock=lambda: NOW,
        activity_transport=lambda _url: [],
        positions_transport=lambda _url: [],
        gateway=gateway,
        armed=True,
    ) as runner:
        intent = plan_buy(
            alias="ndb1",
            condition_id="cond",
            token_id="tok",
            target_price=0.50,
            shares=20,
            order_usdc=10,
            min_entry_price=0.15,
            max_entry_price=0.92,
            max_slippage=0.02,
            best_bid=0.49,
            best_ask=0.51,
            tick=0.01,
            tick_source="default",
        ).intents[0]
        intent_id = runner.ledger.add_intent(intent, created_at=NOW - 1000)
        runner.ledger.insert_live_order(
            intent_id=intent_id,
            order_id="oid-old",
            status="submitted",
            token_id="tok",
            alias="ndb1",
            condition_id="cond",
            side="BUY",
            limit_price=0.50,
            shares=20,
            usdc=10,
            expire_at=NOW - 1,
        )
        summary = runner.run_once()
    assert gateway.cancels == ["oid-old"]
    assert any(note.startswith("LIVE_CANCEL") for note in summary.live_notes)


def test_fill_notifies_once_and_resting_fill_does_not_cancel(tmp_path: Path) -> None:
    notices: list[str] = []
    gateway = _Gateway(matched=4)
    with PaperRunner(
        _live_config(),
        tmp_path / "fill.sqlite3",
        clock=lambda: NOW,
        activity_transport=lambda _url: [],
        positions_transport=lambda _url: [],
        gateway=gateway,
        armed=True,
        notifier=notices.append,
    ) as runner:
        intent = plan_buy(
            alias="hobits",
            condition_id="cond",
            token_id="tok",
            target_price=0.50,
            shares=20,
            order_usdc=10,
            min_entry_price=0.15,
            max_entry_price=0.92,
            max_slippage=0.02,
            best_bid=0.49,
            best_ask=0.51,
            tick=0.01,
            tick_source="default",
        ).intents[0]
        intent_id = runner.ledger.add_intent(intent, created_at=NOW)
        runner.ledger.insert_live_order(
            intent_id=intent_id,
            order_id="oid-rest",
            status="submitted",
            token_id="tok",
            alias="hobits",
            condition_id="cond",
            side="BUY",
            limit_price=0.50,
            shares=20,
            usdc=10,
            expire_at=NOW + 120,
        )
        first = runner.run_once()
        second = runner.run_once()
    assert gateway.cancels == []
    assert len(notices) == 1
    assert "跟单 · hobits" in notices[0]
    assert "买" in notices[0]
    assert "$2.00" in notices[0]
    assert any(note.startswith("LIVE_FILL") for note in first.live_notes)
    assert not any(note.startswith("LIVE_FILL") for note in second.live_notes)


def test_send_telegram_without_credentials_does_not_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert send_telegram("copy-follow 成交") is False
    text = format_fill(
        alias="hobits",
        side="SELL",
        delta=1.5,
        price=0.4,
        matched=1.5,
        shares=10,
        order_id="oid",
    )
    assert "跟单 · hobits" in text
    assert "卖" in text


def test_clip_rejects_taker_exit_and_keeps_high_price_under_cap() -> None:
    buy = plan_buy(
        alias="hobits",
        condition_id="c",
        token_id="t",
        target_price=0.99,
        shares=100,
        order_usdc=80,
        min_entry_price=0.85,
        max_entry_price=0.99,
        max_slippage=0.02,
        best_bid=0.98,
        best_ask=0.99,
        tick=0.01,
        tick_source="default",
    ).intents[0]
    clipped = clip_live_order(buy, max_usdc=10, min_shares=5, min_usdc=10)
    assert clipped is not None
    assert clipped.usdc <= 10.05
    assert clipped.shares >= 5
    from dataclasses import replace

    taker = clip_live_order(
        replace(buy, kind="taker_exit", status="contingent"),
        max_usdc=10,
        min_shares=5,
        min_usdc=10,
    )
    assert taker is None
    assert collateral_to_usdc("5000000") == pytest.approx(5)
    assert collateral_to_usdc("12.5") == pytest.approx(12.5)


def test_drawdown_first_observation_does_not_halt() -> None:
    decision = evaluate_drawdown(
        day_start_equity=None,
        equity=900,
        daily_drawdown_halt=0.05,
        same_utc_day=False,
    )
    assert decision.is_first_observation
    assert decision.halt_new_entries is False
    halted = evaluate_drawdown(
        day_start_equity=1000,
        equity=950,
        daily_drawdown_halt=0.05,
        same_utc_day=True,
    )
    assert halted.halt_new_entries


def test_five_feed_failures_set_backoff(tmp_path: Path) -> None:
    errors = 0
    backoff = False
    for _ in range(4):
        errors, backoff = next_api_error_state(errors, ok=False, max_errors=5)
    assert errors == 4
    assert backoff is False
    errors, backoff = next_api_error_state(errors, ok=False, max_errors=5)
    assert errors == 5
    assert backoff is True
    errors, backoff = next_api_error_state(errors, ok=True, max_errors=5)
    assert errors == 0
    assert backoff is False

    urls: list[str] = []

    def fail(url: str) -> None:
        urls.append(url)
        raise RuntimeError("down")

    leaderboard_urls: list[str] = []

    def leaderboard(url: str) -> dict[str, int]:
        leaderboard_urls.append(url)
        return {"pnl": 1}

    with _runner(
        tmp_path,
        load_config(CONFIG_PATH),
        activity=fail,
        positions=fail,
        book=fail,
        leaderboard=leaderboard,
    ) as runner:
        summary = runner.run_once()

    assert summary.api_errors >= 5
    assert summary.backoff
    assert summary.intents == []
    assert "consecutive_feed_errors" in summary.text
    assert leaderboard_urls == []
    assert urls
    assert all("offset" not in url for url in urls)
    assert all("/order" not in url for url in urls)


def test_config_rejects_extra_enabled_weight_and_live_execution(tmp_path: Path) -> None:
    loaded = load_config(CONFIG_PATH)
    enabled = [wallet.weight for wallet in loaded.wallets if wallet.enabled]
    assert abs(sum(enabled) - 1.0) < 1e-9
    assert any(wallet.alias == "hauchn" and not wallet.enabled for wallet in loaded.wallets)

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    extra = dict(raw["wallets"][0])
    extra["alias"] = "extra"
    extra["address"] = "0xextra"
    extra["enabled"] = True
    extra["weight"] = 0.20
    raw["wallets"].append(extra)
    with pytest.raises(ValidationError):
        CopyFollowConfig.model_validate(raw)

    live = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    live["execution"] = "live"
    with pytest.raises(ValidationError):
        CopyFollowConfig.model_validate(live)

    armed = json.loads((ROOT / "config" / "research" / "copy_follow_live.json").read_text())
    loaded_live = CopyFollowConfig.model_validate(armed)
    assert loaded_live.max_live_order_usdc == 10
    assert {wallet.alias for wallet in loaded_live.wallets if wallet.live} == {
        "ndb1",
        "hobits",
        "r2d2rs",
        "eia",
    }
    armed["max_live_order_usdc"] = 11
    with pytest.raises(ValidationError):
        CopyFollowConfig.model_validate(armed)

    bad_path = tmp_path / "live.json"
    bad_path.write_text(json.dumps(live), encoding="utf-8")
    assert main(["--config", str(bad_path), "--once", "--db", str(tmp_path / "no.sqlite3")]) == 2
    assert main(["--config", str(tmp_path / "missing.json"), "--once"]) == 2
    assert main(["--config", str(CONFIG_PATH), "--once", "--execute"]) == 2


def test_position_value_and_missing_side_default() -> None:
    valued = parse_positions_payload(
        [{"size": 4, "curPrice": 2.5, "asset": "a", "conditionId": "c"}]
    )
    assert valued.value == pytest.approx(10)
    explicit = parse_positions_payload(
        [{"current_value": 7, "size": 4, "curPrice": 9, "asset": "a"}]
    )
    assert explicit.value == pytest.approx(7)

    inferred = normalize_activity_row(
        {
            "Type": "TRADE",
            "Title": "Election",
            "Slug": "election",
            "Timestamp": NOW,
            "Outcome": "Yes",
            "Price": 0.4,
            "Size": 10,
            "usdcSize": 20,
            "transactionHash": "0x1",
            "conditionId": "c",
            "asset": "token-1",
        },
        alias="ndb1",
    )
    assert inferred is not None
    assert inferred.side == "BUY"
    assert inferred.token_id == "token-1"
    assert inferred.condition_id == "c"
    dropped = normalize_activity_row(
        {"type": "TRADE", "timestamp": NOW, "size": 0, "usdc_size": 0, "price": 0.4},
        alias="ndb1",
    )
    assert dropped is None


def test_full_exit_records_contingent_intent_without_filling() -> None:
    result = plan_sell(
        alias="ndb1",
        condition_id="c",
        token_id="t",
        target_price=0.50,
        shares=10,
        order_usdc=5,
        best_bid=0.40,
        best_ask=0.55,
        tick=0.01,
        tick_source="default",
        remaining_shares=0,
    )
    assert [intent.kind for intent in result.intents] == ["resting", "taker_exit"]
    assert result.intents[0].status == "would_rest"
    assert result.intents[1].status == "contingent"
    assert result.intents[1].limit_price == pytest.approx(0.40)
    assert all(intent.status != "filled" for intent in result.intents)


def test_resolve_api_creds_needs_all_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLYMARKET_API_KEY", raising=False)
    monkeypatch.delenv("POLYMARKET_API_SECRET", raising=False)
    monkeypatch.delenv("POLYMARKET_PASSPHRASE", raising=False)
    path = tmp_path / "live.env"
    path.write_text("POLYMARKET_API_KEY=k\nPOLYMARKET_API_SECRET=s\n", encoding="utf-8")
    assert resolve_api_creds(path) is None
    path.write_text(
        'POLYMARKET_API_KEY="k"\nPOLYMARKET_API_SECRET=s\nPOLYMARKET_PASSPHRASE=p\n',
        encoding="utf-8",
    )
    assert resolve_api_creds(path) == ("k", "s", "p")


def test_eia_paper_with_large_v2_snapshot(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH.with_name("copy_follow_eia_paper.json"))
    assert config.paper_db == Path("data/paper/copy_follow/eia.sqlite3")
    (wallet,) = config.wallets
    assert config.execution == "paper" and wallet.enabled and not wallet.live
    assert wallet.address == "0x166a49699aba5d7a9ce3142450062deedf83d7ed"
    rows = [
        {"token_id": str(i), "current_size": 600, "current_value": 300}
        for i in range(106)
    ]
    page = {"data": rows, "pagination": {"offset": 0, "has_more": False}}
    assert parse_positions_payload(page, expanded=True).tokens["105"] == 600
    assert parse_positions_payload(page).blocked
    partial = {"data": rows[:10], "pagination": {"has_more": True}}
    assert parse_positions_payload(partial, expanded=True).blocked

    def positions(url: str) -> dict[str, object]:
        assert wallet.address in url and "limit=500" in url
        return page

    with _runner(
        tmp_path,
        config,
        positions=positions,
        activity=lambda _: [_row(usdc_size=300, size=600)],
        book=lambda _: _book(ask="0.50"),
    ) as runner:
        summary = runner.run_once()
        assert [intent.alias for intent in summary.intents] == ["eia"]
        assert not runner.run_once().intents


def test_live_large_wallet_only_follows_fresh_trades(tmp_path: Path) -> None:
    gateway = _Gateway()
    now = NOW
    rows = [_row(usdc_size=4000, size=8000)]
    config = load_config(CONFIG_PATH.with_name("copy_follow_live.json"))
    assert {w.alias: w.weight for w in config.wallets if w.enabled} == {
        "ndb1": 0.32, "hobits": 0.32, "r2d2rs": 0.16, "eia": 0.20,
    }
    wallet = next(w for w in config.wallets if w.alias == "eia")
    assert wallet.address == "0x166a49699aba5d7a9ce3142450062deedf83d7ed"

    def positions(url: str) -> dict[str, object]:
        if wallet.address not in url:
            return {"data": []}
        assert "limit=1000" in url
        return {
            "data": [{"token_id": str(i), "current_size": 10, "current_value": 5}
                     for i in range(106)],
            "pagination": {"has_more": False, "offset": 0},
        }

    with PaperRunner(
        config, tmp_path / "live.sqlite3", clock=lambda: now,
        activity_transport=lambda url: rows if wallet.address in url else [],
        positions_transport=positions,
        book_transport=lambda _: _book(), gateway=gateway, armed=True,
    ) as runner:
        assert not runner.run_once().signals
        now += 90
        rows.append(_row(timestamp=NOW + 1, transaction_hash="late", usdc_size=4000))
        assert not runner.run_once().signals
        rows.append(_row(timestamp=now, transaction_hash="fresh", usdc_size=4000, size=8000))
        assert runner.run_once().live_sent == 1
        assert not runner.run_once().signals
        assert len(gateway.calls) == 1
        runner.ledger.set_position("eia", "held", "cond", "Yes", 30, 15)
        rows.append(_row(timestamp=now, transaction_hash="other", asset="other",
                         outcome="No", usdc_size=4000, size=8000))
        assert "market_cap" in runner.run_once().skip_reasons
        assert len(gateway.calls) == 1


def test_ndb1_expanded_snapshot_obeys_proportional_sizing(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH.with_name("copy_follow_live.json"))
    wallet = next(w for w in config.wallets if w.alias == "ndb1")
    assert wallet.expanded_positions and wallet.fresh_only
    gateway = _Gateway()
    rows = []
    now = NOW
    pagination = {"offset": 0, "has_more": True}

    def positions(url: str) -> dict[str, object]:
        if wallet.address not in url:
            return {"data": []}
        assert "limit=1000" in url
        return {
            "data": [
                {"token_id": str(i), "current_size": 4000, "current_value": 2000}
                for i in range(525)
            ],
            "pagination": pagination,
        }

    with PaperRunner(
        config, tmp_path / "ndb.sqlite3", clock=lambda: now,
        activity_transport=lambda url: rows if wallet.address in url else [],
        positions_transport=positions, book_transport=lambda _: _book(),
        gateway=gateway, armed=True,
    ) as runner:
        for key, amount, expected in [
            ("partial", 40000, "no_position_baseline"),
            ("small", 17278, "min_order_usdc"),
            ("large", 40000, None),
        ]:
            now += 10
            pagination["has_more"] = key == "partial"
            rows.append(_row(timestamp=now, transaction_hash=key, condition_id=key,
                             usdc_size=amount, size=amount * 2))
            summary = runner.run_once()
            if expected:
                assert expected in summary.skip_reasons
                assert not gateway.calls
            else:
                assert summary.live_sent == 1


def test_fixed_forward_paper_depth_expiry_and_sale(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH.with_name("copy_follow_eia_fixed.json"))
    assert main(["--config", str(CONFIG_PATH.with_name("copy_follow_eia_fixed.json")),
                 "--once", "--execute", "--yes"]) == 2
    now = NOW
    rows = []
    book = _book()
    def runner() -> PaperRunner:
        return PaperRunner(
            config, tmp_path / "fixed.db", clock=lambda: now,
            activity_transport=lambda _: rows, positions_transport=lambda _: [],
            book_transport=lambda _: book,
        )

    with runner() as r:
        now += 1
        rows.append(_row(timestamp=now, usdc_size=249, size=498))
        assert not r.run_once().intents
        now += 1
        rows.append(_row(timestamp=now, transaction_hash="b", usdc_size=1, size=2))
        result = r.run_once()
        assert result.live_sent == 0 and result.intents[0].usdc == 10
        assert r.ledger.token_shares("eia", "tok") == 0
        now += 1
        book = _book(ask="0.50")
        book["asks"] = [{"price": "0.50", "size": "19"}]
        r.run_once()
        assert len(r.ledger.paper_orders()) == 1
        assert not r.ledger.open_live_orders()
        now += 1
        book = _book(ask="0.50")
        r.run_once()
        assert r.ledger.token_shares("eia", "tok") == 20
        book = _book(bid="0.59", ask="0.61")
        now += 1
        rows.append(_row(side="SELL", timestamp=now, transaction_hash="s", usdc_size=300,
                         price=.60, size=500))
        sell = r.run_once().intents[0]
        assert sell.shares == 16.66 and sell.usdc <= 10

    with runner() as r:
        now = r.started_at + 1
        book = _book(bid="0.60", ask="0.61")
        r.run_once()
        assert r.ledger.token_shares("eia", "tok") == pytest.approx(3.34)
        now += 1
        rows.append(_row(asset="new", condition_id="new", timestamp=now,
                         transaction_hash="new", size=600, usdc_size=300))
        book = _book()
        assert r.run_once().intents
        now += 400
        book = _book(ask="0.50")
        r.run_once()
        assert r.ledger.list_intents()[-1]["status"] == "paper_expired"
        assert r.ledger.token_shares("eia", "new") == 0


def test_fixed_paper_reserves_all_working_orders(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH.with_name("copy_follow_eia_fixed.json"))
    now = NOW
    rows = [_row(timestamp=NOW+1, transaction_hash=str(i), condition_id=str(i),
                 asset=str(i), size=600, usdc_size=300) for i in range(5)]
    with PaperRunner(config, tmp_path / "fixed.db", clock=lambda: now,
                     activity_transport=lambda _: rows, positions_transport=lambda _: [],
                     book_transport=lambda _: _book()) as r:
        now += 1
        result = r.run_once()
        assert len(result.intents) == 4
        assert "wallet_cap" in result.skip_reasons
        now += 1
        rows.append(_row(timestamp=now, transaction_hash="opp", condition_id="0",
                         asset="opp", outcome="No", size=600, usdc_size=300))
        assert "market_cap" in r.run_once().skip_reasons


def test_eia_live_budget_partial_and_cancel_confirmation(tmp_path: Path) -> None:
    class Gateway(_Gateway):
        confirmed = False

        def confirmed_cancel(self, order_id: str) -> float | None:
            return 4 if self.confirmed else None

    config = load_config(CONFIG_PATH.with_name("copy_follow_live.json"))
    w = next(w for w in config.wallets if w.alias == "eia")
    assert (w.min_trigger_usd, w.fixed_order_usdc, w.max_exposure_usdc) == (250, 10, 40)
    now = NOW
    gateway = Gateway()
    rows = [_row(timestamp=NOW+1, transaction_hash=str(i), condition_id=str(i),
                 asset=str(i), size=500, usdc_size=250) for i in range(5)]
    with PaperRunner(
        config, tmp_path / "live.db", clock=lambda: now,
        activity_transport=lambda url: rows if w.address in url else [],
        positions_transport=lambda _: [], gateway=gateway, armed=True,
        book_transport=lambda _: _book(bid="0.48", ask="0.50"),
    ) as r:
        now += 1
        result = r.run_once()
        assert result.live_sent == 4 and "wallet_cap" in result.skip_reasons
        assert all(9.99 <= call["price"] * call["shares"] <= 10 for call in gateway.calls)
        gateway.matched_shares = 4
        now += 400
        r.run_once()
        assert len(r.ledger.open_live_orders()) == 4
        assert r.ledger.alias_exposure("eia") == pytest.approx(4 * 4 * .49)
        now += 1
        rows.append(_row(timestamp=now, transaction_hash="5", condition_id="5",
                         asset="5", size=500, usdc_size=250))
        assert "wallet_cap" in r.run_once().skip_reasons
        gateway.confirmed = True
        now += 1
        assert r.run_once().live_sent == 0
        assert not r.ledger.open_live_orders()
        assert r.ledger.alias_exposure("eia") == pytest.approx(4 * 4 * .49)


def test_fixed_live_timeout_blocks_restart(tmp_path: Path) -> None:
    class TimeoutGateway(_Gateway):
        def submit(self, **kwargs: object) -> LiveSubmit:
            self.calls.append(kwargs)
            raise TimeoutError

    config = load_config(CONFIG_PATH.with_name("copy_follow_live.json"))
    w = next(w for w in config.wallets if w.alias == "eia")
    now = NOW
    gateway = TimeoutGateway()
    rows = []
    def clock() -> int:
        return now

    for i in range(2):
        with PaperRunner(
            config, tmp_path / "live.db", clock=clock,
            activity_transport=lambda url: rows if w.address in url else [],
            positions_transport=lambda _: [], gateway=gateway, armed=True,
            book_transport=lambda _: _book(),
        ) as r:
            now += 1
            rows.append(_row(timestamp=now, transaction_hash=str(i), condition_id=str(i),
                             asset=str(i), size=500, usdc_size=250))
            result = r.run_once()
            if i:
                assert "unconfirmed_submit" in result.skip_reasons
    assert len(gateway.calls) == 1


def test_eia_fixed_live_sell_uses_local_inventory(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH.with_name("copy_follow_live.json"))
    w = next(w for w in config.wallets if w.alias == "eia")
    now = NOW
    gateway = _Gateway(cash=1)
    rows = [_row(timestamp=NOW+1, side="SELL", size=500, usdc_size=300, price=.6)]
    with PaperRunner(
        config, tmp_path / "live.db", clock=lambda: now,
        activity_transport=lambda url: rows if w.address in url else [],
        positions_transport=lambda _: [], gateway=gateway, armed=True,
        book_transport=lambda _: _book(bid="0.59", ask="0.61"),
    ) as r:
        r.ledger.set_position("eia", "tok", "cond", "Yes", 20, 10)
        now += 1
        assert r.run_once().live_sent == 1
        assert gateway.calls[0]["side"] == "SELL"
        assert gateway.calls[0]["shares"] == 16.66
