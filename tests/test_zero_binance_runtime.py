"""Verification suite for 100% Polymarket-native (zero-Binance) live & paper runtime.

Proves:
1. ``build_live_node``, ``build_paper_node``, and ``build_multi_strategy_runtime``
   register ZERO ``BinanceDataClient`` instances, ZERO ``extra_spot_symbols``, ZERO
   Binance proxy settings, and execute ZERO Binance REST klines warmup calls.
2. ``config/research/live_service_btc_multi.json`` has ``ETH-Paper`` removed and
   defaults to ``use_binance_feed=False``.
3. ``BuyOnlyFavoriteMMStrategy`` and ``PaperBuyOnlyMMStrategy`` handle Polymarket
   ``QuoteTick``s end-to-end with ``spot_mid=None`` and ``spot_open=None`` via the
   ``_create_state_machine`` / ``state_machine_factory`` seam without blocking on
   spot or crashing in ``market_tape``, ``order_events``, ``TradeStore``, or
   ``TelegramNotifier``.
4. Window settlement resolves winners cleanly from native ``InstrumentClose`` /
   Polymarket last-tick orderbook (``up_bid >= 0.85 -> Up``, ``dn_bid >= 0.85 -> Down``,
   relative fallback, and unresolved safety) when ``spot_open`` / ``spot_close`` are ``None``.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from nautilus_trader.adapters.binance import BINANCE
from nautilus_trader.adapters.polymarket import POLYMARKET
from nautilus_trader.model import (
    BinaryOption,
    ClientOrderId,
    Currency,
    InstrumentClose,
    InstrumentCloseType,
    InstrumentId,
    LiquiditySide,
    OrderSide,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    Venue,
)

import poly_mm.node as node_mod
import poly_mm.service as service_mod
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.node import (
    LiveCredentials,
    build_live_node,
    build_paper_node,
)
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.service import (
    ServiceManifest,
    StrategySlotSpec,
    build_multi_strategy_runtime,
    load_service_manifest,
)
from poly_mm.state_machine import (
    Action,
    ActiveOrder,
    BookTop,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    WindowPhase,
    WindowStateMachine,
)
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext
from poly_mm.telegram import (
    format_fill_alert,
    format_service_lifecycle_alert,
    format_window_alert,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = REPO_ROOT / "config" / "research"
LIVE_MULTI_MANIFEST = RESEARCH_DIR / "live_service_btc_multi.json"
NS_PER_SEC = 1_000_000_000


def _clear_poly_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "POLYMARKET_FUNDER",
        "POLYMARKET_DEPOSIT_WALLET",
        "POLYMARKET_SIGNATURE_TYPE",
        "POLYMARKET_PRIVATE_KEY",
        "POLYMARKET_API_KEY",
        "POLYMARKET_API_SECRET",
        "POLYMARKET_PASSPHRASE",
    ):
        monkeypatch.delenv(key, raising=False)


def _dummy_live_credentials() -> LiveCredentials:
    b64_secret = base64.urlsafe_b64encode(b"0123456789abcdef0123456789abcdef").decode()
    return LiveCredentials(
        private_key="0x" + "11" * 32,
        api_key="11111111-1111-1111-1111-111111111111",
        api_secret=b64_secret,
        passphrase="test-passphrase",
        trader_id="POLY-ZERO-BINANCE",
        binance_proxy_url="http://127.0.0.1:7890",
        polymarket_proxy_url="http://127.0.0.1:7890",
    )


def _make_binary_option(
    *,
    condition_id: str,
    token_suffix: str,
    outcome: Outcome,
    activation_ns: int,
    expiration_ns: int,
    symbol: str = "BTC",
) -> BinaryOption:
    pusd = Currency.from_str("USDC")
    inst_id = InstrumentId(Symbol(f"{condition_id}-{token_suffix}"), Venue("POLYMARKET"))
    return BinaryOption(
        instrument_id=inst_id,
        raw_symbol=Symbol(f"{condition_id}-{token_suffix}"),
        asset_class=BinaryOption.asset_class if hasattr(BinaryOption, "asset_class") else 6,
        currency=pusd,
        activation_ns=activation_ns,
        expiration_ns=expiration_ns,
        price_precision=2,
        size_precision=2,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.01"),
        ts_event=activation_ns,
        ts_init=activation_ns,
        outcome=outcome,
        description=f"{symbol} Up or Down 5m",
        info={
            "condition_id": condition_id,
            "market_slug": f"{symbol.lower()}-updown-5m-{activation_ns // NS_PER_SEC}",
        },
    )


def _make_quote(inst_id: InstrumentId, bid: float, ask: float, ts_ns: int) -> QuoteTick:
    return QuoteTick(
        instrument_id=inst_id,
        bid_price=Price(bid, 2),
        ask_price=Price(ask, 2),
        bid_size=Quantity(50.0, 2),
        ask_size=Quantity(50.0, 2),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


class _PureBookStubStateMachine:
    """Minimal pure-orderbook state machine with ZERO spot attributes (simulates PurePoly)."""

    def __init__(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: StrategyParams,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self.phase = WindowPhase.IDLE
        self.up_shares = 0.0
        self.dn_shares = 0.0
        self.merged_shares = 0.0
        self.pending_merge_shares = 0.0
        self.total_fees = 0.0
        self.maker_fills = 0
        self.taker_fills = 0
        self.merge_requests = 0
        self.flips = 0
        self.tp_cycles = 0
        self.active_order: ActiveOrder | None = None
        self.sizing_frozen = False
        self.sizing_decision = None
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}
        self.book_updates_seen: int = 0
        self._submitted_once: bool = False

    @property
    def net_shares(self) -> float:
        return self.up_shares - self.dn_shares

    @property
    def matched_shares(self) -> float:
        return min(self.up_shares, self.dn_shares)

    @property
    def dominant_side(self) -> Outcome | None:
        if self.net_shares > self.params.dust_shares:
            return "Up"
        if self.net_shares < -self.params.dust_shares:
            return "Down"
        return None

    @property
    def dominant_vwap(self) -> float:
        return 0.62 if self.dominant_side is not None else 0.0

    def open_inventory_value_usdc(self) -> float:
        return self.matched_shares + abs(self.net_shares) * 0.62

    def on_book_update(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        _ = (ts_ns, book_dn)
        self.book_updates_seen += 1
        self.phase = WindowPhase.BUILDING
        if not self._submitted_once and book_up.bid >= 0.55:
            self._submitted_once = True
            return [
                PlaceMakerBid(
                    outcome="Up",
                    price=book_up.bid,
                    size=self.params.clip_shares,
                    intent=OrderIntent.BUILD,
                )
            ]
        return []

    def on_order_acked(
        self,
        *,
        client_order_id: str,
        outcome: Outcome,
        price: float,
        size: float,
        intent: OrderIntent,
        ts_ns: int,
    ) -> None:
        self.active_order = ActiveOrder(
            client_order_id=client_order_id,
            outcome=outcome,
            price=price,
            size=size,
            intent=intent,
            created_ns=ts_ns,
        )

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        _ = (client_order_id, ts_ns)

    def on_fill(
        self,
        *,
        outcome: Outcome,
        qty: float,
        price: float,
        is_taker: bool,
        ts_ns: int,
        fee: float = 0.0,
        client_order_id: str | None = None,
        intent: OrderIntent | None = None,
        order_closed: bool = True,
    ) -> None:
        _ = (price, ts_ns, intent)
        if outcome == "Up":
            self.up_shares += qty
        else:
            self.dn_shares += qty
        self.total_fees += fee
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1
        if (
            order_closed
            and self.active_order
            and self.active_order.client_order_id == client_order_id
        ):
            self.active_order = None

    def check_merge(self, ts_ns: int) -> Action | None:
        _ = ts_ns
        return None

    def on_order_canceled(self, client_order_id: str) -> None:
        if self.active_order and self.active_order.client_order_id == client_order_id:
            self.active_order = None

    def clear_pending_cancel(self, client_order_id: str) -> None:
        _ = client_order_id

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def set_unfrozen_sizing(self, decision: Any) -> bool:
        self.sizing_decision = decision
        return True

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def pricing_snapshot(self) -> dict[str, Any]:
        return {"engine": "pure_poly_stub"}


# ======================================================================
# 1. Node & Service Zero-Binance Construction & Zero REST Warmup
# ======================================================================


def test_build_live_and_paper_node_register_zero_binance_clients_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_live_node and build_paper_node default to Polymarket-only (ZERO Binance)."""
    _clear_poly_env(monkeypatch)
    recorded_data_clients: list[str] = []
    binance_factory_calls = 0
    binance_cfg_calls = 0

    real_builder_fn = node_mod.LiveNode.builder

    class _SpyBuilder:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def add_data_client(self, name: str, factory: Any, config: Any) -> _SpyBuilder:
            recorded_data_clients.append(name)
            self._inner = self._inner.add_data_client(name, factory, config)
            return self

        def __getattr__(self, item: str) -> Any:
            attr = getattr(self._inner, item)
            if not callable(attr):
                return attr

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                res = attr(*args, **kwargs)
                if type(res) is type(self._inner):
                    self._inner = res
                    return self
                return res

            return _wrapped

    def _spy_builder(*args: Any, **kwargs: Any) -> _SpyBuilder:
        return _SpyBuilder(real_builder_fn(*args, **kwargs))

    def _fail_binance_factory(*args: Any, **kwargs: Any) -> Any:
        nonlocal binance_factory_calls
        binance_factory_calls += 1
        return real_binance_factory(*args, **kwargs)

    def _spy_binance_cfg(*args: Any, **kwargs: Any) -> Any:
        nonlocal binance_cfg_calls
        binance_cfg_calls += 1
        return real_binance_cfg(*args, **kwargs)

    real_binance_factory = node_mod.BinanceDataClientFactory
    real_binance_cfg = node_mod.build_binance_data_config

    monkeypatch.setattr(node_mod.LiveNode, "builder", staticmethod(_spy_builder))
    monkeypatch.setattr(node_mod, "BinanceDataClientFactory", _fail_binance_factory)
    monkeypatch.setattr(node_mod, "build_binance_data_config", _spy_binance_cfg)

    creds = _dummy_live_credentials()

    gc.collect()
    live_node = build_live_node(
        symbol="BTC",
        extra_spot_symbols=("ETH",),
        interval_mins=5,
        credentials=creds,
        bypass_logging=True,
    )
    assert live_node is not None
    assert recorded_data_clients == [POLYMARKET]
    assert BINANCE not in recorded_data_clients
    assert binance_factory_calls == 0
    assert binance_cfg_calls == 0
    del live_node
    gc.collect()

    recorded_data_clients.clear()
    paper_node = build_paper_node(
        symbol="BTC",
        extra_spot_symbols=("ETH",),
        interval_mins=5,
        credentials=creds,
        bypass_logging=True,
    )
    assert paper_node is not None
    assert recorded_data_clients == [POLYMARKET]
    assert BINANCE not in recorded_data_clients
    assert binance_factory_calls == 0
    assert binance_cfg_calls == 0
    del paper_node
    gc.collect()

    # Opt-in include_binance_client=True still registers BINANCE when explicitly requested
    recorded_data_clients.clear()
    legacy_node = build_live_node(
        symbol="BTC",
        extra_spot_symbols=("ETH",),
        interval_mins=5,
        credentials=creds,
        bypass_logging=True,
        include_binance_client=True,
    )
    assert legacy_node is not None
    assert recorded_data_clients == [POLYMARKET, BINANCE]
    assert binance_factory_calls == 1
    assert binance_cfg_calls == 1
    del legacy_node
    gc.collect()


def test_multi_strategy_service_zero_binance_no_warmup_and_no_eth_paper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pg_dsn: str,
) -> None:
    """MultiStrategyRuntime defaults to zero-Binance: no client, no REST warmup, no ETH-Paper."""
    _clear_poly_env(monkeypatch)
    manifest = load_service_manifest(LIVE_MULTI_MANIFEST)
    assert manifest.use_binance_feed is False
    assert manifest.paper_monitors == []
    assert manifest.enabled_paper_monitors == []

    # Fail loudly if ANY Binance REST warmup or Binance client factory is touched
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Binance REST/WS path must NOT be invoked in zero-Binance mode")

    monkeypatch.setattr(node_mod, "BinanceDataClientFactory", _boom)
    monkeypatch.setattr(node_mod, "build_binance_data_config", _boom)
    monkeypatch.setattr(service_mod, "warmup_ma_engine_async", _boom)
    monkeypatch.setattr(service_mod, "warmup_ma_engine_sync", _boom)
    monkeypatch.setattr(service_mod, "fetch_binance_klines_async", _boom)
    monkeypatch.setattr(service_mod, "fetch_binance_klines_sync", _boom)

    gc.collect()
    runtime = build_multi_strategy_runtime(
        manifest,
        credentials=_dummy_live_credentials(),
        dry_run=True,
        pg_dsn=pg_dsn,
    )
    try:
        assert runtime.use_binance_feed is False
        assert runtime.extra_spot_symbols == ()
        assert runtime.credentials.binance_proxy_url is None
        assert runtime.warmup.ma_count == 0
        assert runtime.warmup.chop_count == 0
        assert runtime.warmup.symbols == ()
        assert runtime.paper_monitors == []
        for strat in runtime.strategies:
            assert strat.use_binance_feed is False
            assert strat.config.spot_instrument_id is None
            assert strat.config.cross_asset_instrument_id is None
            assert strat._ma_engine is None
            assert strat._chop_monitor is None
            assert strat._cross_asset_monitor is None

        # Verify run_async() executes ZERO Binance warmup calls
        fake_node = MagicMock()

        async def _fake_run_async() -> None:
            return None

        fake_node.run_async = _fake_run_async
        runtime.node = fake_node
        asyncio.run(runtime.run_async())
    finally:
        runtime.close()

    # Paper mode runtime also performs ZERO Binance warmup calls
    paper_manifest = ServiceManifest(
        service_name="paper-zero-binance",
        mode="paper",
        strategies=[
            StrategySlotSpec(
                id="POLY-PAPER-BTC5M",
                config=str(RESEARCH_DIR / "btc_5m_v5_live_canary.json"),
            )
        ],
    )
    paper_rt = build_multi_strategy_runtime(
        paper_manifest,
        credentials=_dummy_live_credentials(),
        dry_run=True,
        data_dir=tmp_path / "paper",
    )
    try:
        assert paper_rt.use_binance_feed is False
        assert paper_rt.extra_spot_symbols == ()
        assert paper_rt.warmup.ma_count == 0
        assert paper_rt.warmup.chop_count == 0
        fake_paper_node = MagicMock()
        paper_rt.node = fake_paper_node
        paper_rt.run_paper()
        fake_paper_node.run.assert_called_once()
    finally:
        paper_rt.close()


# ======================================================================
# 2. Strategy End-to-End with spot_mid=None & _create_state_machine Seam
# ======================================================================


def test_strategy_handles_polymarket_quotes_with_spot_none_and_state_machine_hook(
    monkeypatch: pytest.MonkeyPatch,
    pg_dsn: str,
) -> None:
    """Polymarket QuoteTicks run end-to-end with spot_mid=None, TradeStore, and TG alerts."""
    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    sent_tg: list[str] = []

    class _FakeNotifier:
        enabled = True

        def send(self, text: str) -> bool:
            sent_tg.append(text)
            return True

        def send_throttled(self, _key: str, text: str, **_kw: Any) -> bool:
            sent_tg.append(text)
            return True

        def stop(self, **_kw: Any) -> None:
            return None

    t0_ns = 1_760_000_000 * NS_PER_SEC
    t_end_ns = t0_ns + 300 * NS_PER_SEC
    cid = "0xZEROBINANCE01"
    up_id = InstrumentId.from_str(f"{cid}-UP.POLYMARKET")
    dn_id = InstrumentId.from_str(f"{cid}-DN.POLYMARKET")

    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=5.0,
        max_net_shares=10.0,
        record_market_tape=True,
        record_market_tape_interval_ms=200,
        cross_asset_enabled=True,
        ma_enabled=True,
        chop_regime_enabled=True,
        tg_notify_fills=True,
        tg_notify_settlements=True,
    )

    redeem_calls: list[tuple[str, float]] = []
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        condition_id=cid,
        window_start_ns=t0_ns,
        window_end_ns=t_end_ns,
        params=params,
        redeem_callback=lambda c, amt: redeem_calls.append((c, amt)),
        notifier=_FakeNotifier(),
        store=store,
        strategy_label="Pure-Poly",
        strategy_id=StrategyId("POLY-PURE-BTC5M"),
    )

    created_sms: list[_PureBookStubStateMachine] = []

    def _sm_factory(
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: StrategyParams,
    ) -> _PureBookStubStateMachine:
        sm = _PureBookStubStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=params,
        )
        created_sms.append(sm)
        return sm

    strat = BuyOnlyFavoriteMMStrategy(
        cfg,
        use_binance_feed=False,
        state_machine_factory=_sm_factory,
    )
    assert strat.use_binance_feed is False
    assert strat._last_spot_mid is None
    assert strat._ma_engine is None
    assert strat._chop_monitor is None
    assert strat._cross_asset_monitor is None

    # Mock Nautilus runtime hooks to verify zero Binance subscriptions and capture order submits
    subscribed_quotes: list[InstrumentId] = []
    submitted_orders: list[Any] = []
    order_seq = 0

    class _FakeOrder:
        def __init__(
            self,
            cid_str: str,
            inst_id: InstrumentId,
            price: Price,
            qty: Quantity,
        ) -> None:
            self.client_order_id = ClientOrderId(cid_str)
            self.instrument_id = inst_id
            self.price = price
            self.quantity = qty

    class _FakeOrderFactory:
        def limit(self, **kwargs: Any) -> _FakeOrder:
            nonlocal order_seq
            order_seq += 1
            return _FakeOrder(
                f"O-PURE-{order_seq}",
                kwargs["instrument_id"],
                kwargs["price"],
                kwargs["quantity"],
            )

    monkeypatch.setattr(strat, "subscribe_quotes", subscribed_quotes.append)
    monkeypatch.setattr(strat, "_safe_subscribe_instrument_close", lambda _id: None)
    monkeypatch.setattr(strat, "_safe_unsubscribe_quotes", lambda _id: None)
    monkeypatch.setattr(strat, "_safe_unsubscribe_instrument_close", lambda _id: None)
    monkeypatch.setattr(strat, "_safe_cancel_all_orders", lambda _id: None)
    monkeypatch.setattr(strat, "submit_order", submitted_orders.append)
    monkeypatch.setattr(strat, "_make_price", lambda _id, val: Price(val, 2))
    monkeypatch.setattr(strat, "_make_qty", lambda _id, val: Quantity(val, 2))
    monkeypatch.setattr(strat, "_is_order_closed", lambda _cid: True)
    monkeypatch.setattr(strat, "_account_balance_pair", lambda: (100.0, 100.0))

    # Exercise on_start() via monkeypatched clock/cache
    fake_clock = MagicMock()
    fake_clock.timestamp_ns.return_value = 0
    fake_cache = MagicMock()
    fake_cache.instrument.return_value = None
    monkeypatch.setattr(BuyOnlyFavoriteMMStrategy, "clock", property(lambda _self: fake_clock))
    monkeypatch.setattr(BuyOnlyFavoriteMMStrategy, "cache", property(lambda _self: fake_cache))
    monkeypatch.setattr(
        BuyOnlyFavoriteMMStrategy, "order_factory", property(lambda _self: _FakeOrderFactory())
    )

    strat.on_start()

    # ZERO Binance subscriptions; only Polymarket Up/Down quotes subscribed
    assert all(inst.venue != Venue("BINANCE") for inst in subscribed_quotes)
    assert subscribed_quotes == [up_id, dn_id]
    assert len(created_sms) == 1

    # Feed Polymarket QuoteTicks with spot_mid=None -> must NOT block waiting on spot!
    tick_ns = t0_ns + 15 * NS_PER_SEC
    strat.on_quote(_make_quote(up_id, 0.62, 0.64, tick_ns))
    strat.on_quote(_make_quote(dn_id, 0.35, 0.37, tick_ns + 10_000_000))

    assert strat._last_spot_mid is None
    assert created_sms[0].book_updates_seen == 1
    assert len(submitted_orders) == 1
    assert submitted_orders[0].instrument_id == up_id

    # Simulate a Maker fill with spot_mid=None
    fill_evt = MagicMock()
    fill_evt.client_order_id = submitted_orders[0].client_order_id
    fill_evt.instrument_id = up_id
    fill_evt.last_px = Price(0.62, 2)
    fill_evt.last_qty = Quantity(5.0, 2)
    fill_evt.commission = None
    fill_evt.liquidity_side = LiquiditySide.MAKER
    fill_evt.order_side = OrderSide.BUY
    fill_evt.ts_event = tick_ns + 50_000_000
    strat.on_order_filled(fill_evt)

    # Heartbeat & metrics must format cleanly with spot=None
    hb = strat.format_live_heartbeat_line(tick_ns + 1_000_000_000)
    assert "feed=poly-native" in hb
    assert "eth=" not in hb
    metrics = strat.get_metrics()
    assert metrics["ma_regime"] is None
    assert metrics["maker_fills"] == 1
    assert cid in metrics["windows"]

    # Terminal Polymarket book update: Up bid >= 0.85 -> resolves Up cleanly without spot
    strat.on_quote(_make_quote(up_id, 0.92, 0.94, t_end_ns - NS_PER_SEC))
    strat.on_quote(_make_quote(dn_id, 0.05, 0.07, t_end_ns - 500_000_000))

    # Expire and settle window (spot_open=None, spot_close=None)
    strat._prune_expired_windows(t_end_ns + 6 * NS_PER_SEC)

    assert cid not in strat._windows
    assert strat._live_wins == 1
    assert strat._live_losses == 0
    assert strat._live_cumulative_pnl == pytest.approx(5.0 - 5.0 * 0.62, abs=1e-4)
    assert redeem_calls == [(cid, pytest.approx(5.0))]

    # Verify Telegram fill & settlement cards emitted cleanly
    assert len(sent_tg) == 2
    assert "实盘开仓" in sent_tg[0]
    assert "实盘结算" in sent_tg[1]

    # Verify TradeStore committed fills, market_tape, order_events & window_results (NULL spot)
    store.flush()
    assert store.write_errors == 0
    from poly_mm import db as _db

    conn = _db.connect(db_path)
    try:
        tape_row = conn.execute(
            "SELECT btc_mid, eth_mid, spot_open, up_bid, dn_bid, sigma_1m_bps "
            "FROM market_tape LIMIT 1"
        ).fetchone()
        assert tape_row == (None, None, None, 0.62, 0.35, None)

        fill_row = conn.execute(
            "SELECT outcome, qty, price, spot_mid FROM fills LIMIT 1"
        ).fetchone()
        assert fill_row == ("Up", 5.0, 0.62, None)

        win_row = conn.execute(
            "SELECT winner, resolution_source, spot_open, spot_close, net_pnl FROM window_results"
        ).fetchone()
        assert win_row is not None
        assert win_row[0] == "Up"
        assert win_row[1] == "book_bid"
        assert win_row[2] is None
        assert win_row[3] is None
        assert win_row[4] == pytest.approx(1.9, abs=1e-4)
    finally:
        conn.close()

    summary = TradeStore.query_summary(db_path, mode="LIVE", symbol="BTC")
    assert summary["exists"] is True
    assert summary["windows"]["wins"] == 1
    assert summary["windows"]["total_pnl"] == pytest.approx(1.9, abs=1e-4)
    store.close()


# ======================================================================
# 3. Window Resolution Matrix & Paper Mode Without Spot
# ======================================================================


def test_window_resolution_without_spot_covers_book85_close_fallback_and_unresolved(
    tmp_path: Path,
) -> None:
    """_resolve_window_winner & _settle_window handle all zero-Binance settlement paths."""
    t0_ns = 1_760_000_000 * NS_PER_SEC
    t_end_ns = t0_ns + 300 * NS_PER_SEC
    params = StrategyParams(symbol="BTC", interval_mins=5)

    def _make_ctx(
        cid: str,
        *,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
        resolved_winner: Outcome | None = None,
    ) -> _WindowContext:
        sm = WindowStateMachine(cid, t0_ns, t_end_ns, params)
        return _WindowContext(
            condition_id=cid,
            up_instrument_id=InstrumentId.from_str(f"{cid}-UP.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str(f"{cid}-DN.POLYMARKET"),
            sm=sm,
            book_up=book_up,
            book_dn=book_dn,
            resolved_winner=resolved_winner,
        )

    strat = BuyOnlyFavoriteMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=None,  # type: ignore[arg-type]
            params=params,
            strategy_id=StrategyId("POLY-RESOLVE-TEST"),
        ),
        use_binance_feed=False,
    )

    # 1. up_bid >= 0.85 -> Up
    ctx_up85 = _make_ctx(
        "0xUP85",
        book_up=BookTop(bid=0.89, ask=0.91, bid_size=10.0, ask_size=10.0),
        book_dn=BookTop(bid=0.08, ask=0.10, bid_size=10.0, ask_size=10.0),
    )
    assert strat._resolve_window_winner(ctx_up85) == ("Up", "book_bid", None, None)

    # 2. dn_bid >= 0.85 even when book_up is None -> Down
    ctx_dn85 = _make_ctx(
        "0xDN85",
        book_up=None,
        book_dn=BookTop(bid=0.86, ask=0.88, bid_size=10.0, ask_size=10.0),
    )
    assert strat._resolve_window_winner(ctx_dn85) == ("Down", "book_bid", None, None)

    # 3. Native InstrumentClose / Gamma takes precedence over last-tick book
    ctx_close = _make_ctx(
        "0xCLOSE",
        book_up=BookTop(bid=0.90, ask=0.92, bid_size=10.0, ask_size=10.0),
        book_dn=BookTop(bid=0.08, ask=0.10, bid_size=10.0, ask_size=10.0),
    )
    strat._windows["0xCLOSE"] = ctx_close
    strat._inst_to_window[ctx_close.down_instrument_id] = ("0xCLOSE", "Down")
    strat.on_instrument_close(
        InstrumentClose(
            instrument_id=ctx_close.down_instrument_id,
            close_price=Price.from_str("1.00"),
            close_type=InstrumentCloseType.SETTLEMENT,
            ts_event=t_end_ns,
            ts_init=t_end_ns,
        )
    )
    assert strat._resolve_window_winner(ctx_close) == ("Down", "instrument_close", None, None)

    # 4. Relative book fallback when both bids < 0.85
    ctx_rel = _make_ctx(
        "0xREL",
        book_up=BookTop(bid=0.68, ask=0.70, bid_size=10.0, ask_size=10.0),
        book_dn=BookTop(bid=0.29, ask=0.31, bid_size=10.0, ask_size=10.0),
    )
    assert strat._resolve_window_winner(ctx_rel) == ("Up", "book_bid", None, None)

    # 5. Missing both book and spot -> unresolved, zero NoneType crash in live & paper settle
    ctx_empty = _make_ctx("0xEMPTY", book_up=None, book_dn=None)
    assert strat._resolve_window_winner(ctx_empty) == (None, "unresolved", None, None)
    strat._settle_window(ctx_empty, t_end_ns + NS_PER_SEC)

    # PaperBuyOnlyMMStrategy end-to-end settlement with spot=None (both book_bid & unresolved)
    paper_dir = tmp_path / "paper_zero"
    paper_strat = PaperBuyOnlyMMStrategy(
        BuyOnlyMMConfig(
            spot_instrument_id=None,  # type: ignore[arg-type]
            params=params,
            strategy_id=StrategyId("POLY-PAPER-ZERO"),
        ),
        data_dir=paper_dir,
        use_binance_feed=False,
    )
    ctx_p1 = _make_ctx(
        "0xP_DN85",
        book_up=BookTop(bid=0.06, ask=0.08, bid_size=10.0, ask_size=10.0),
        book_dn=BookTop(bid=0.92, ask=0.94, bid_size=10.0, ask_size=10.0),
    )
    ctx_p1.sm.dn_shares = 5.0
    ctx_p1.sm.maker_fills = 1
    paper_strat._window_cost["0xP_DN85"] = 3.0
    paper_strat._window_side["0xP_DN85"] = "Down"
    paper_strat._settle_window(ctx_p1, t_end_ns + NS_PER_SEC)

    ctx_p2 = _make_ctx("0xP_EMPTY", book_up=None, book_dn=None)
    paper_strat._settle_window(ctx_p2, t_end_ns + 2 * NS_PER_SEC)

    summary = paper_strat.get_paper_summary()
    assert summary["use_binance_feed"] is False
    assert summary["last_spot_mid"] is None
    assert summary["windows_settled"] == 2
    assert summary["winning_windows"] == 1
    assert summary["realized_pnl"] == pytest.approx(2.0)

    status_payload = json.loads((paper_dir / "paper_status.json").read_text(encoding="utf-8"))
    assert status_payload["last_spot_mid"] is None
    assert status_payload["recent_settled"][0]["winner"] == "Down"
    assert status_payload["recent_settled"][0]["spot_open"] is None
    assert status_payload["recent_settled"][0]["spot_close"] is None
    assert status_payload["recent_settled"][1]["winner"] == "Unknown"
    assert status_payload["recent_settled"][1]["resolution_source"] == "unresolved"
    if paper_strat._store is not None:
        paper_strat._store.flush()
        assert paper_strat._store.write_errors == 0
        paper_strat._store.close()

    # Telegram formatters stay clean with zero-Binance data
    fill_msg = format_fill_alert(
        mode="LIVE",
        time_bj="12-07 08:30:00",
        symbol="BTC",
        interval_mins=5,
        outcome="Up",
        amount_usdc=3.10,
        price=0.62,
        qty=5.0,
        intent="BUILD",
        strategy_label="Pure-Poly",
    )
    win_msg = format_window_alert(
        mode="LIVE",
        time_bj="12-07 08:35:00",
        symbol="BTC",
        interval_mins=5,
        side_label="Up",
        amount_usdc=3.10,
        net_pnl=1.90,
        cumulative_pnl=1.90,
        wins=1,
        losses=0,
        strategy_label="Pure-Poly",
    )
    sum_msg = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="12-07 09:00:00",
        service_name="poly-mm-btc-multi",
        strategies=[
            {
                "id": "POLY-PURE-BTC5M",
                "label": "Pure-Poly",
                "symbol": "BTC",
                "interval_mins": 5,
                "wins": 1,
                "losses": 0,
                "pnl": 1.90,
                "budget_usdc": 45.0,
            }
        ],
        free_usdc=46.90,
        total_pnl=1.90,
    )
    assert "Pure-Poly" in fill_msg
    assert "Pure-Poly" in win_msg
    assert "Pure-Poly" in sum_msg


# ======================================================================
# 4. Wave-2 P1 Rejection Delegation & Production Config Validation
# ======================================================================


def test_strategy_on_order_rejected_delegates_to_pure_mm_and_uses_short_fak_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """on_order_rejected delegates to PurePolyStateMachine and shortens BUILD FAK backoff."""
    t0_ns = 1_760_000_000 * NS_PER_SEC
    t_end_ns = t0_ns + 900 * NS_PER_SEC
    cid = "0xREJDELEG01"
    up_id = InstrumentId.from_str(f"{cid}-UP.POLYMARKET")
    dn_id = InstrumentId.from_str(f"{cid}-DN.POLYMARKET")

    params = StrategyParams(
        symbol="BTC",
        interval_mins=15,
        strategy_type="pure_poly",
        clip_shares=8.0,
        max_net_shares=8.0,
        pure_poly={"entry_mode": "taker_fak", "sl_enabled": True},
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        condition_id=cid,
        window_start_ns=t0_ns,
        window_end_ns=t_end_ns,
        params=params,
        strategy_id=StrategyId("POLY-PURE-REJ"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)
    sm = strat._create_state_machine(
        condition_id=cid, window_start_ns=t0_ns, window_end_ns=t_end_ns
    )
    ctx = _WindowContext(
        condition_id=cid,
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        sm=sm,
    )
    strat._windows[cid] = ctx
    strat._inst_to_window[up_id] = (cid, "Up")
    strat._inst_to_window[dn_id] = (cid, "Down")

    def _mk_reject(order_id: str, inst_id: InstrumentId, reason: str, ts_ns: int) -> Any:
        evt = MagicMock()
        evt.client_order_id = ClientOrderId(order_id)
        evt.instrument_id = inst_id
        evt.reason = reason
        evt.due_post_only = False
        evt.ts_event = ts_ns
        return evt

    # 1. BUILD FAK no_match / ioc rejections get unified exponential backoff: 500ms -> 1000ms -> 2000ms
    expected_ms = (500, 1000, 2000)
    reasons = ("FAK no_match", "IOC unfilled", "no orders found to match")
    for idx, (exp_ms, rsn) in enumerate(zip(expected_ms, reasons, strict=True), start=1):
        oid = f"O-BUILD-FAK-{idx}"
        now_ns = t0_ns + (300 + idx) * NS_PER_SEC
        strat._order_to_window[oid] = (cid, OrderIntent.BUILD)
        strat._order_outcome_map[oid] = "Up"
        sm.on_taker_submitted(oid, now_ns - 50_000_000, shares=8.0, intent=OrderIntent.BUILD)
        strat.on_order_rejected(_mk_reject(oid, up_id, rsn, now_ns))
        assert ctx.consecutive_build_fak_rejects == idx
        assert ctx.reject_backoff_until_ns == now_ns + exp_ms * 1_000_000
        # BUILD FAK rejection must NOT increment HARD_SL reject counter on PurePolyStateMachine
        assert sm.get_metrics()["hard_sl_rejects"] == 0

    # 2. HARD_SL FAK rejection delegates into PurePolyStateMachine.on_order_rejected!
    sl_oid = "O-HARD-SL-1"
    sl_now_ns = t0_ns + 400 * NS_PER_SEC
    strat._order_to_window[sl_oid] = (cid, OrderIntent.HARD_SL)
    strat._order_outcome_map[sl_oid] = "Down"
    sm.on_taker_submitted(sl_oid, sl_now_ns - 50_000_000, shares=8.0, intent=OrderIntent.HARD_SL)
    strat.on_order_rejected(_mk_reject(sl_oid, dn_id, "FAK no orders found to match", sl_now_ns))
    assert sm.get_metrics()["hard_sl_rejects"] == 1
    assert sm._hsl_until > sl_now_ns
    assert ctx.consecutive_taker_sl_rejects == 1


def test_wave2_pure_poly_configs_validate_and_service_dry_run_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All updated/new Wave-2 Pure-Poly configs validate cleanly and service --dry-run passes."""
    from typer.testing import CliRunner

    from poly_mm.cli import app
    from poly_mm.config import load_params
    from poly_mm.pure_mm import PurePolyParams

    _clear_poly_env(monkeypatch)

    expected_configs = {
        "btc_15m_pure_poly_live.json": ("taker_fak", 0.90, 0.96, False, False),
        "btc_15m_pure_taker_hold.json": ("taker_fak", 0.87, 0.96, False, False),
        "btc_15m_pure_maker_flb.json": ("maker", 0.83, 0.95, False, False),
        "btc_1h_pure_poly_canary.json": ("taker_fak", 0.78, 0.94, False, False),
        "btc_5m_pure_taker_canary.json": ("taker_fak", 0.88, 0.96, True, False),
    }

    for fname, (mode, p_min, p_max, tp_on, sl_on) in expected_configs.items():
        params = load_params(RESEARCH_DIR / fname)
        assert params.strategy_type == "pure_poly"
        assert params.min_merge_shares == pytest.approx(1.0)
        assert params.merge_poll_sec == pytest.approx(3.0)
        assert params.redeem_poll_sec == pytest.approx(60.0)
        assert params.min_redeem_usdc == pytest.approx(1.0)
        overrides: dict[str, Any] = {
            "order_size": params.clip_shares,
            "max_net_shares": params.max_net_shares,
            "taker_fee_theta": params.taker_fee_theta,
        }
        assert params.pure_poly is not None
        overrides.update(params.pure_poly)
        pure = PurePolyParams.for_interval(params.interval_mins, **overrides)
        assert pure.entry_mode == mode
        assert pure.entry_min_price == pytest.approx(p_min)
        assert pure.entry_max_price == pytest.approx(p_max)
        assert pure.tp_lock_enabled is tp_on
        assert pure.sl_enabled is sl_on

    p1h = load_params(RESEARCH_DIR / "btc_1h_pure_poly_canary.json")
    assert p1h.pure_poly is not None
    assert tuple(p1h.pure_poly["skip_utc_hours"]) == (0, 8, 16)

    p15 = load_params(RESEARCH_DIR / "btc_15m_pure_poly_live.json")
    assert p15.dynamic_ref_entry_price == pytest.approx(0.91)
    assert p15.min_open_sec == pytest.approx(355.0)

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["service", "--manifest", str(LIVE_MULTI_MANIFEST), "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    gc.collect()


def test_pure_poly_taker_fak_caps_at_entry_max_price() -> None:
    """Capped-FAK BUY max_price must never exceed entry_max_price even with taker_slip_cap."""
    from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
    from poly_mm.state_machine import BookTop, PlaceTakerBuy

    ws = 1_765_094_400 * 1_000_000_000
    we = ws + 900 * 1_000_000_000
    params = PurePolyParams.for_interval(
        15,
        entry_mode="taker_fak",
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.85,
        entry_max_price=0.96,
        min_lead_hold_sec=0.0,
        taker_slip_cap=0.04,
        tp_lock_enabled=False,
        sl_enabled=False,
    )
    sm = PurePolyStateMachine("0xcap_15m", ws, we, params)
    acts = sm.on_book_update(
        ws + 300 * 1_000_000_000,
        BookTop(bid=0.95, ask=0.96),
        BookTop(bid=0.04, ask=0.05),
    )
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].max_price == pytest.approx(0.96)


