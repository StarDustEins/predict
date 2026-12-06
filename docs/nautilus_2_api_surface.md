# NautilusTrader 2.0 Verified API Surface (`2.0.0rc10` on Python 3.15)

Verified via runtime introspection and PyO3 `.pyi` stubs inside `.venv` on **Python 3.15.2**, **`nautilus-trader==2.0.0rc10`** (installed from prebuilt `nautilus_trader-2.0.0rc10-cp315-cp315-macosx_11_0_arm64.whl`), and **`polymarket-client==0.21.0`**.

---

## 1. Critical 1.x -> 2.0 Breaking Changes & Python 3.15 Gotchas

1. **Flattened Module Imports (PyO3 Rust Core)**
   - `nautilus_trader.trading.strategy` **does not exist** -> import `Strategy`, `StrategyConfig` from `nautilus_trader.trading`.
   - `nautilus_trader.backtest.engine` **does not exist** -> import `BacktestEngine`, `BacktestEngineConfig`, `BacktestNode`, `BacktestVenueConfig`, `BacktestRunConfig`, `BacktestDataConfig`, `BacktestResult` from `nautilus_trader.backtest`.
   - `nautilus_trader.live.node` and `TradingNode` / `TradingNodeConfig` **do not exist** -> import `LiveNode`, `LiveNodeBuilder`, `LiveNodeConfig`, `LiveNodeHandle` from `nautilus_trader.live`.
   - `nautilus_trader.model.{identifiers,objects,enums,data,instruments,events}` **are all flattened** into `nautilus_trader.model`.
   - `FillModel`, `DefaultFillModel`, `FeeModel`, `MakerTakerFeeModel`, `FixedFeeModel`, `ProbabilityPriceFeeModel`, `StaticLatencyModel` live in `nautilus_trader.execution`.
   - `OrderFactory`, `Clock`, `Cache`, `Environment`, `LoggerConfig`, `TimeEvent` live in `nautilus_trader.common`.

2. **`StrategyConfig` Subclassing Uses `__new__` (PyO3 Quirk)**
   - `StrategyConfig` is a Rust PyO3 class initialized in `__new__`, not `__init__`.
   - Calling `super().__init__(**kwargs)` in a subclass raises `TypeError: object.__init__() takes exactly one argument`.
   - Passing a plain `@dataclass` to `Strategy(config)` does not raise, **but silently ignores `strategy_id`** (defaults to `Strategy-None`).
   - **Verified pattern**:
     ```python
     from nautilus_trader.model import InstrumentId, StrategyId
     from nautilus_trader.trading import StrategyConfig

     class MyMMConfig(StrategyConfig):
         def __new__(cls, instrument_id: InstrumentId, **kwargs):
             inst = super().__new__(cls, **kwargs)
             inst.instrument_id = instrument_id
             return inst
     ```

3. **Renamed Strategy Callbacks & `Cache` Accessors**
   - `on_quote_tick` -> **`on_quote(self, quote: QuoteTick)`**
   - `on_trade_tick` -> **`on_trade(self, trade: TradeTick)`**
   - `on_order_book_deltas` -> **`on_book_deltas(self, deltas: OrderBookDeltas)`**
   - `on_order_book` -> **`on_book(self, book: OrderBook)`**
   - `on_order_book_depth` -> **`on_book_depth(self, depth: OrderBookDepth)`**
   - `cache.quote_tick(...)` -> **`cache.quote(instrument_id)`**; `cache.trade_tick(...)` -> **`cache.trade(instrument_id)`**.

4. **Order Cancel/Modify Take `ClientOrderId` (Not `Order`)**
   - `strategy.cancel_order(client_order_id: ClientOrderId, client_id=None, params=None)`
   - `strategy.cancel_orders(client_order_ids: Sequence[ClientOrderId], client_id=None, params=None)`
   - `strategy.modify_order(client_order_id: ClientOrderId, quantity=None, price=None, trigger_price=None, client_id=None, params=None)`
   - `order_factory.limit(..., expire_time: int | None = None)` takes **integer epoch nanoseconds** (`int`), not `datetime`.

5. **Binance Spot Market Data Mode Defaults to `Sbe`**
   - `BinanceDataClientConfig().spot_market_data_mode` defaults to `BinanceSpotMarketDataMode.Sbe` (which requires Ed25519 API credentials).
   - For public unauthenticated Binance Spot WS/REST feeds, explicitly pass `spot_market_data_mode=BinanceSpotMarketDataMode.Json`.

6. **Instrument Config Keyword Differs Between Adapters**
   - `PolymarketDataClientConfig` & `PolymarketExecutionClientConfig` take **`instrument_config=PolymarketInstrumentProviderConfig(...)`**.
   - `BinanceDataClientConfig` & `BinanceExecutionClientConfig` take **`instrument_provider=BinanceInstrumentProviderConfig(...)`**.

7. **Transitive Build Note on Python 3.15**
   - `nautilus-trader==2.0.0rc10` installs directly from prebuilt `cp315-cp315-macosx_11_0_arm64.whl` (no Rust/Cython compilation).
   - `ckzg==2.1.8` (transitive dep of `polymarket-client` -> `eth-account`) has no `cp315` wheel yet and builds cleanly from sdist in ~2s using the local C toolchain.

---

## 2. `nautilus_trader.trading` & `nautilus_trader.common`

### `StrategyConfig` (`from nautilus_trader.trading import StrategyConfig`)
```python
StrategyConfig(
    strategy_id: StrategyId | None = None,
    order_id_tag: str | None = None,
    oms_type: OmsType | None = None,
    external_order_instrument_ids: Sequence[InstrumentId] | None = None,
    manage_contingent_orders: bool = False,
    manage_gtd_expiry: bool = False,
    manage_stop: bool = False,
    market_exit_interval_ms: int = 100,
    market_exit_max_attempts: int = 100,
    market_exit_time_in_force: TimeInForce = TimeInForce.GTC,
    market_exit_reduce_only: bool = True,
    use_uuid_client_order_ids: bool = False,
    use_hyphens_in_client_order_ids: bool = True,
    log_events: bool = True,
    log_commands: bool = True,
    log_rejected_due_post_only_as_warning: bool = True,
)
```

### `Strategy` (`from nautilus_trader.trading import Strategy`)
- **Properties**: `trader_id`, `strategy_id`, `config`, `clock` (`common.Clock`), `cache` (`common.Cache`), `portfolio` (`portfolio.Portfolio`), `order_factory` (`common.OrderFactory`), `log` (`common.Logger`).
- **Lifecycle hooks**: `on_start()`, `on_stop()`, `on_resume()`, `on_reset()`, `on_dispose()`, `on_degrade()`, `on_fault()`, `on_save() -> dict`, `on_load(state: dict)`, `on_time_event(event: TimeEvent)`.
- **Market data hooks**:
  - `on_instrument(instrument)`
  - `on_quote(quote: QuoteTick)`
  - `on_trade(trade: TradeTick)`
  - `on_bar(bar: Bar)`
  - `on_book_deltas(deltas: OrderBookDeltas)`
  - `on_book_depth(depth: OrderBookDepth)`
  - `on_book(book: OrderBook)`
  - `on_instrument_status(status: InstrumentStatus)`
  - `on_instrument_close(close: InstrumentClose)`
  - `on_data(data)` / `on_signal(signal)` / `on_socket_state(event)` / `on_queue_state(event)`
- **Order & position hooks**:
  - `on_order_initialized(event)`, `on_order_submitted(event)`, `on_order_accepted(event)`, `on_order_rejected(event: OrderRejected)`, `on_order_denied(event)`, `on_order_canceled(event: OrderCanceled)`, `on_order_expired(event)`, `on_order_updated(event)`, `on_order_filled(event: OrderFilled)`, `on_order_cancel_rejected(event)`, `on_order_modify_rejected(event)`, `on_order_event(event)`
  - `on_position_opened(event)`, `on_position_changed(event)`, `on_position_closed(event)`, `on_position_event(event)`
- **Subscriptions** (`instrument_id` accepts `InstrumentId | Sequence[InstrumentId]`):
  - `subscribe_quotes(instrument_id, client_id=None, params=None)`
  - `subscribe_trades(instrument_id, client_id=None, params=None)`
  - `subscribe_book_deltas(instrument_id, book_type: BookType, depth: int | None = None, client_id=None, managed: bool = False, params=None)`
  - `subscribe_book_at_interval(instrument_id, book_type: BookType, interval_ms: int, depth=None, client_id=None, params=None)`
  - `subscribe_instruments(venue: Venue, client_id=None, params=None)`
  - `subscribe_instrument(instrument_id, client_id=None, params=None)`
  - `subscribe_instrument_status(instrument_id, client_id=None, params=None)`
  - `subscribe_instrument_close(instrument_id, client_id=None, params=None)`
  - Matching `unsubscribe_*` methods exist for all of the above.
- **Execution methods**:
  - `submit_order(order, position_id: PositionId | None = None, client_id: ClientId | None = None, params: dict | None = None)`
  - `submit_order_list(order_list, position_id=None, client_id=None, params=None)`
  - `modify_order(client_order_id: ClientOrderId, quantity=None, price=None, trigger_price=None, client_id=None, params=None)`
  - `modify_orders(updates: Sequence[tuple[ClientOrderId, Quantity | None, Price | None, Price | None]], client_id=None, params=None)`
  - `cancel_order(client_order_id: ClientOrderId, client_id=None, params=None)`
  - `cancel_orders(client_order_ids: Sequence[ClientOrderId], client_id=None, params=None)`
  - `cancel_all_orders(instrument_id: InstrumentId, order_side: OrderSide | None = None, client_id=None, strategy_only: bool = True, params=None)`
  - `close_position(position: Position, client_id=None, tags=None, time_in_force=None, reduce_only=None, quote_quantity=None, params=None)`
  - `close_all_positions(instrument_id: InstrumentId, position_side=None, client_id=None, tags=None, time_in_force=None, reduce_only=None, quote_quantity=None, params=None)`

### `OrderFactory` (`self.order_factory`, `from nautilus_trader.common import OrderFactory`)
```python
order_factory.limit(
    instrument_id: InstrumentId,
    order_side: OrderSide,
    quantity: Quantity,
    price: Price,
    time_in_force: TimeInForce | None = None,
    expire_time: int | None = None,          # epoch ns
    post_only: bool | None = None,
    reduce_only: bool | None = None,
    quote_quantity: bool | None = None,
    display_qty: Quantity | None = None,
    emulation_trigger: TriggerType | None = None,
    trigger_instrument_id: InstrumentId | None = None,
    exec_algorithm_id: ExecAlgorithmId | None = None,
    exec_algorithm_params: Mapping[str, str] | None = None,
    tags: Sequence[str] | None = None,
    client_order_id: ClientOrderId | None = None,
) -> LimitOrder

order_factory.market(
    instrument_id: InstrumentId,
    order_side: OrderSide,
    quantity: Quantity,
    time_in_force: TimeInForce | None = None,
    reduce_only: bool | None = None,
    quote_quantity: bool | None = None,
    exec_algorithm_id: ExecAlgorithmId | None = None,
    exec_algorithm_params: Mapping[str, str] | None = None,
    tags: Sequence[str] | None = None,
    client_order_id: ClientOrderId | None = None,
) -> MarketOrder
```

### `Clock` & `Cache` (`self.clock`, `self.cache`)
- **`Clock`**: `timestamp_ns()`, `timestamp_ms()`, `timestamp()`, `utc_now()`, `set_timer(name, interval: timedelta, start_time=None, stop_time=None, callback=None, allow_past=None, fire_immediately=None)`, `set_timer_ns(name, interval_ns, ...)`, `set_time_alert(name, alert_time, ...)`, `set_time_alert_ns(name, alert_time_ns, ...)`, `cancel_timer(name)`, `cancel_timers()`.
- **`Cache`**: `instrument(id)`, `instruments(venue=None)`, `quote(id)`, `trade(id)`, `order_book(id)`, `own_order_book(id)`, `top_of_book(id)`, `order(client_order_id)`, `orders_open(...)`, `orders_inflight(...)`, `client_order_ids_open(...)`, `positions_open(...)`, `account(account_id)`, `account_for_venue(venue)`.

---

## 3. `nautilus_trader.model`

All core identifiers, value objects, enums, market data, instruments, and events are imported directly from `nautilus_trader.model`:

- **Identifiers**:
  - `InstrumentId(symbol: Symbol, venue: Venue)` / `InstrumentId.from_str("SYMBOL.VENUE")` (`.symbol`, `.venue`, `.value`)
  - `Venue(value: str)` / `Venue.from_str(value)`
  - `Symbol(value: str)`, `TraderId(value: str)`, `StrategyId(value: str)`, `ClientId(value: str)`, `AccountId(value: str)`, `ClientOrderId(value: str)`, `VenueOrderId(value: str)`, `PositionId(value: str)`, `TradeId(value: str)`
- **Value objects**:
  - `Price(value: float, precision: int)` — also `.from_str(str)`, `.from_decimal(Decimal)`, `.from_decimal_dp(Decimal, int)`, `.from_raw(int, int)`, `.zero(int)`, `.as_decimal()`, `.as_double()`
  - `Quantity(value: float, precision: int)` — same factory/conversion methods plus `.saturating_sub(other)`
  - `Money(amount: float, currency: Currency)` — also `.from_str("1000.00 USDC")`, `.from_decimal(Decimal, Currency)`, `.zero(Currency)`, `.as_decimal()`, `.as_double()`
  - `Currency(code, precision, iso4217, name, currency_type)` / `Currency.from_str("USDC")`
- **Enums**:
  - `OrderSide`: `BUY`, `SELL`
  - `TimeInForce`: `GTC`, `IOC`, `FOK`, `GTD`, `DAY`, `AT_THE_OPEN`, `AT_THE_CLOSE`
  - `OmsType`: `UNSPECIFIED`, `NETTING`, `HEDGING`
  - `AccountType`: `CASH`, `MARGIN`, `BETTING`, `WALLET`
  - `BookType`: `L1_MBP`, `L2_MBP`, `L3_MBO`
  - `BookAction`: `ADD`, `UPDATE`, `DELETE`, `CLEAR`
  - `LiquiditySide`: `NO_LIQUIDITY_SIDE`, `MAKER`, `TAKER`
  - `OrderStatus`: `INITIALIZED`, `DENIED`, `EMULATED`, `RELEASED`, `SUBMITTED`, `ACCEPTED`, `REJECTED`, `CANCELED`, `EXPIRED`, `TRIGGERED`, `PENDING_UPDATE`, `PENDING_CANCEL`, `PARTIALLY_FILLED`, `FILLED`, `VOIDED`
  - `AssetClass`: `FX`, `EQUITY`, `COMMODITY`, `DEBT`, `INDEX`, `CRYPTOCURRENCY`, `ALTERNATIVE`
- **Market data**:
  - `QuoteTick(instrument_id, bid_price, ask_price, bid_size, ask_size, ts_event, ts_init)`
  - `TradeTick(instrument_id, price, size, aggressor_side, trade_id, ts_event, ts_init)`
  - `OrderBookDelta(instrument_id, action, order: BookOrder, flags: int, sequence: int, ts_event: int, ts_init: int)` (+ `OrderBookDelta.clear(...)`)
  - `OrderBookDeltas(instrument_id, deltas: Sequence[OrderBookDelta])`
  - `OrderBook(instrument_id, book_type)` — `.best_bid_price()`, `.best_ask_price()`, `.best_bid_size()`, `.best_ask_size()`, `.spread()`, `.midpoint()`, `.bids(depth=None)`, `.asks(depth=None)`, `.bids_to_dict(depth=None)`, `.asks_to_dict(depth=None)`, `.filtered_view(own_book=...)`
- **Instruments**:
  - `BinaryOption(instrument_id, raw_symbol, asset_class, currency, activation_ns, expiration_ns, price_precision, size_precision, price_increment, size_increment, ts_event, ts_init, outcome=None, description=None, max_quantity=None, min_quantity=None, max_notional=None, min_notional=None, max_price=None, min_price=None, margin_init=None, margin_maint=None, tick_scheme=None, info=None, event_id=None)`
    - Helpers: `.make_price(float)`, `.make_qty(float, round_down=...)`, `.next_bid_price(float, num_ticks=...)`, `.next_ask_price(float, num_ticks=...)`, `.notional_value(qty, price)`
    - Note: `BinaryOption` no longer carries `maker_fee`/`taker_fee` fields; fees are configured via `FeeModel` / `PolymarketFeeModel`.
  - `CurrencyPair(instrument_id, raw_symbol, base_currency, quote_currency, price_precision, size_precision, price_increment, size_increment, ts_event, ts_init, multiplier=None, lot_size=None, max_quantity=None, min_quantity=None, max_notional=None, min_notional=None, max_price=None, min_price=None, margin_init=None, margin_maint=None, tick_scheme=None, info=None)`
- **Key Order Events**:
  - `OrderFilled`: `.client_order_id`, `.venue_order_id`, `.instrument_id`, `.order_side`, `.is_buy`, `.is_sell`, `.last_qty`, `.last_px`, `.currency`, `.liquidity_side`, `.commission`, `.position_id`, `.ts_event`
  - `OrderCanceled`: `.client_order_id`, `.venue_order_id`, `.instrument_id`, `.reason`, `.ts_event`
  - `OrderRejected`: `.client_order_id`, `.instrument_id`, `.reason`, `.due_post_only`, `.ts_event`

---

## 4. `nautilus_trader.backtest` & `nautilus_trader.execution`

### `BacktestEngineConfig` & `BacktestEngine` (`from nautilus_trader.backtest import ...`)
```python
BacktestEngineConfig(
    trader_id: TraderId | None = None,
    load_state: bool | None = None,
    save_state: bool | None = None,
    shutdown_on_error: bool | None = None,
    bypass_logging: bool | None = None,
    run_analysis: bool | None = None,
    logging: LoggerConfig | None = None,
    cache: CacheConfig | None = None,
    data_engine: DataEngineConfig | None = None,
    risk_engine: RiskEngineConfig | None = None,
    exec_engine: ExecutionEngineConfig | None = None,
    portfolio: PortfolioConfig | None = None,
    streaming: StreamingConfig | None = None,
    catalogs: Sequence[DataCatalogConfig] | None = None,
)

engine = BacktestEngine(config: BacktestEngineConfig)
engine.add_venue(
    venue: Venue,
    oms_type: OmsType,
    account_type: AccountType,
    starting_balances: Sequence[Money],
    base_currency: Currency | None = None,
    default_leverage: Decimal | None = None,
    leverages: Mapping[InstrumentId, Decimal] | None = None,
    fill_model: Any | None = None,
    fee_model: Any | None = None,
    margin_model: Any | None = None,
    latency_model: Any | None = None,
    modules: Sequence[Any] | None = None,
    book_type: BookType = BookType.L1_MBP,
    routing: bool = False,
    reject_stop_orders: bool = True,
    support_gtd_orders: bool = True,
    support_contingent_orders: bool = True,
    use_position_ids: bool = True,
    use_random_ids: bool = False,
    use_reduce_only: bool = True,
    use_message_queue: bool = True,
    use_market_order_acks: bool = False,
    bar_execution: bool = True,
    bar_adaptive_high_low_ordering: bool = False,
    trade_execution: bool = True,
    liquidity_consumption: bool = False,
    queue_position: bool = False,
    allow_cash_borrowing: bool = False,
    frozen_account: bool = False,
    oto_trigger_mode: OtoTriggerMode = OtoTriggerMode.PARTIAL,
    price_protection_points: int | None = None,
    liquidation_enabled: bool = False,
    liquidation_trigger_ratio: float | None = None,
    liquidation_cancel_open_orders: bool = True,
    order_priority_reset_policy: OrderPriorityResetPolicy = OrderPriorityResetPolicy.PRICE_CHANGE,
)
engine.add_instrument(instrument)
engine.add_data(data: Sequence[Any], client_id=None, validate=True, sort=True)
engine.add_strategy(strategy)
engine.run(start: int | None = None, end: int | None = None, run_config_id: str | None = None, streaming: bool = False)
result: BacktestResult = engine.get_result()
# Reports: generate_orders_report(), generate_order_fills_report(), generate_fills_report(), generate_positions_report(), generate_account_report(venue=None, account_id=None)
# Cleanup: engine.reset(), engine.dispose()
```

### Fill, Fee, & Latency Models (`from nautilus_trader.execution import ...`)
- **Fill models**:
  - `FillModel` (base class, subclassable in Python: `is_limit_filled()`, `is_slipped()`, `fill_limit_inside_spread()`, `get_orderbook_for_fill_simulation(...)`)
  - `DefaultFillModel(prob_fill_on_limit: float, prob_slippage: float, random_seed: int | None = ...)`
  - `BestPriceFillModel`, `ProbabilisticFillModel`, `CompetitionAwareFillModel`, `LimitOrderPartialFillModel`, `OneTickSlippageFillModel`, `SizeAwareFillModel`, `TwoTierFillModel`, `ThreeTierFillModel`, `VolumeSensitiveFillModel`
- **Fee models**:
  - `FeeModel` (base class: `get_commission(order, fill_quantity, fill_px, instrument) -> Money`)
  - `MakerTakerFeeModel(maker_rate: Decimal, taker_rate: Decimal, overrides: Mapping[InstrumentId, tuple[Decimal, Decimal]] | None = None)`
  - `ProbabilityPriceFeeModel(maker_rate: Decimal, taker_rate: Decimal, overrides=None)`
  - `FixedFeeModel(commission: Money, charge_commission_once: bool | None = None)`
  - `PerContractFeeModel(commission: Money)`
  - **`PolymarketFeeModel()`** (in `nautilus_trader.adapters.polymarket`, subclass of `FeeModel` — taker pays market fee-equivalent; maker receives configured daily rebate approximation).
- **Latency model**:
  - `LatencyModel` (base) / `StaticLatencyModel(base_latency_nanos=0, insert_latency_nanos=0, update_latency_nanos=0, cancel_latency_nanos=0)`.

---

## 5. `nautilus_trader.live`

Replaces 1.x `TradingNode` / `TradingNodeConfig`:

```python
from nautilus_trader.common import Environment, LoggerConfig
from nautilus_trader.live import (
    LiveDataEngineConfig,
    LiveExecutionEngineConfig,
    LiveNode,
    LiveNodeBuilder,
    LiveNodeConfig,
    LiveNodeHandle,
    LiveRiskEngineConfig,
    RoutingConfig,
)
from nautilus_trader.model import TraderId
```

### Pattern A: Builder API (Recommended)
```python
node: LiveNode = (
    LiveNode.builder("poly-mm", TraderId("MM-001"), Environment.LIVE)
    .with_logging(LoggerConfig(...))
    .with_reconciliation(True)
    .add_data_client("POLYMARKET", PolymarketDataClientFactory(), poly_data_cfg)
    .add_exec_client("POLYMARKET", PolymarketExecutionClientFactory(), poly_exec_cfg)
    .add_data_client("BINANCE", BinanceDataClientFactory(), binance_data_cfg)
    .build()
)
node.add_strategy(my_strategy)
handle: LiveNodeHandle = node.handle()  # thread-safe handle.stop()
node.run()                              # or: await node.run_async()
```

### Pattern B: Config API
```python
config = LiveNodeConfig(
    environment=Environment.LIVE,
    trader_id=TraderId("MM-001"),
    data_engine=LiveDataEngineConfig(...),
    risk_engine=LiveRiskEngineConfig(...),
    exec_engine=LiveExecutionEngineConfig(...),
    data_clients={"POLYMARKET": poly_data_cfg, "BINANCE": binance_data_cfg},
    exec_clients={"POLYMARKET": poly_exec_cfg},
)
node = LiveNode.build(
    "poly-mm",
    config=config,
    data_factories={"POLYMARKET": PolymarketDataClientFactory(), "BINANCE": BinanceDataClientFactory()},
    exec_factories={"POLYMARKET": PolymarketExecutionClientFactory()},
)
```

---

## 6. `nautilus_trader.adapters.polymarket`

### Constants & Factories
- `POLYMARKET: str` (`"POLYMARKET"`), `POLYMARKET_VENUE: Venue`, `POLYMARKET_CLIENT_ID: ClientId`
- `PolymarketDataClientFactory()` (`.name() -> str`)
- `PolymarketExecutionClientFactory()` (`.name() -> str`)
- `PolymarketFeeModel()` (subclass of `execution.FeeModel`)

### Enums
- `PolymarketSignatureType`: `Eoa`, `PolyProxy`, `PolyGnosisSafe`, `Poly1271`
- `PolymarketSignerType`: `Owner`, `Session`

### `PolymarketUpDownEventSlugConfig`
Auto-generates rolling Up/Down crypto event slugs (e.g. BTC/ETH 5m/15m markets):
```python
PolymarketUpDownEventSlugConfig(
    assets: Sequence[str] | None = None,      # default: ["btc"]
    interval_mins: int | None = None,         # default: 5
    periods: int | None = None,               # default: 3
    start_offset_periods: int | None = None,  # default: 0
)
```

### `PolymarketInstrumentProviderConfig`
```python
PolymarketInstrumentProviderConfig(
    load_all: bool | None = None,
    load_ids: Sequence[InstrumentId] | None = None,
    filters: Mapping[str, str] | None = None,
    event_slugs: Sequence[str] | None = None,
    market_slugs: Sequence[str] | None = None,
    event_slug_builder: PolymarketUpDownEventSlugConfig | None = None,
    log_warnings: bool | None = None,
    use_gamma_markets: bool | None = None,
    series_ids: Sequence[int] | None = None,
)
```

### `PolymarketDataClientConfig`
```python
PolymarketDataClientConfig(
    instrument_config: PolymarketInstrumentProviderConfig | None = None,
    base_url_http: str | None = None,
    base_url_ws: str | None = None,
    base_url_gamma: str | None = None,
    base_url_data_api: str | None = None,
    http_timeout_secs: int | None = None,             # default: 60
    ws_timeout_secs: int | None = None,               # default: 30
    ws_max_subscriptions: int | None = None,          # default: 200
    update_instruments_interval_mins: int | None = None,  # default: 60
    subscribe_new_markets: bool | None = None,        # default: False
    auto_load_missing_instruments: bool | None = None,    # default: True
    auto_load_debounce_ms: int | None = None,         # default: 100
    auto_load_max_retries: int | None = None,         # default: 12
    auto_load_retry_delay_initial_secs: float | None = None,  # default: 5.0
    auto_load_retry_delay_max_secs: float | None = None,      # default: 15.0
    new_market_fetch_max_concurrency: int | None = None,      # default: 8
    resolve_poll_enabled: bool | None = None,         # default: True
    resolve_poll_interval_secs: int | None = None,    # default: 30
    resolve_poll_grace_secs: int | None = None,       # default: 10
    resolve_poll_max_wait_secs: int | None = None,    # default: 1800
    base_url_reference_prices: str | None = None,
    transport_backend: network.TransportBackend | None = None,
    drop_quotes_missing_side: bool | None = None,     # default: True
    proxy_url: str | None = None,
    compute_effective_deltas: bool | None = None,     # default: False
    book_snapshot_timeout_secs: int | None = None,    # default: 10
    book_stale_check_interval_secs: int | None = None,# default: 5
    book_stale_threshold_secs: int | None = None,     # default: 0
    api_key: str | None = None,
    api_secret: str | None = None,
    passphrase: str | None = None,
)
```

### `PolymarketExecutionClientConfig`
```python
PolymarketExecutionClientConfig(
    account_id: str | None = None,                        # default: AccountId("POLYMARKET-001")
    private_key: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    passphrase: str | None = None,
    funder: str | None = None,
    signature_type: PolymarketSignatureType | None = None,# default: Eoa
    base_url_http: str | None = None,
    base_url_ws: str | None = None,
    base_url_data_api: str | None = None,
    http_timeout_secs: int | None = None,
    max_retries: int | None = None,                       # default: 3
    retry_delay_initial_ms: int | None = None,
    retry_delay_max_ms: int | None = None,
    heartbeat_enabled: bool | None = None,                # default: False
    transport_backend: network.TransportBackend | None = None,
    proxy_url: str | None = None,
    instrument_config: PolymarketInstrumentProviderConfig | None = None,
    signer_type: PolymarketSignerType | None = None,      # default: Owner
    base_url_gamma: str | None = None,
)
```

### Additional Polymarket Utilities (Native in 2.0)
- **`PolymarketPositionClient`**:
  ```python
  PolymarketPositionClient(
      private_key=None, funder=None, relayer_api_key=None, relayer_api_key_address=None,
      base_url_relayer=None, base_url_clob=None, timeout_secs=None, proxy_url=None, base_url_rpc=None,
  )
  # Methods: approve_v2_trading(collateral_limit), split_position(condition_id, amount),
  #          merge_positions(condition_id, amount), redeem_position(condition_id, outcome_index, amount),
  #          redeem_positions(condition_id), redeem_positions_batch(condition_ids)
  ```
- **`PolymarketDataLoader`**: static helpers `query_market_by_slug`, `query_event_by_slug`, `query_market_details`, `query_markets`, `query_events`, `from_market_slug`, `from_event_slug`; instance props `.instrument -> BinaryOption`, `.token_id`, `.condition_id`, `.resolution_metadata`, `.load_trades(start, end, limit)`.
- **`PolymarketSessionKeyClient(PolymarketSessionKeyClientConfig(...))`**: `list_session_keys()`, `authorize_session_key(address)`, `revoke_session_key(address)`.
- **Reference Price Types**: `PolymarketCryptoPrice`, `PolymarketCryptoTwap`, `PolymarketEquityPrice`.

---

## 7. `nautilus_trader.adapters.binance`

### Constants & Factories
- `BINANCE: str` (`"BINANCE"`), `BINANCE_VENUE: Venue`, `BINANCE_CLIENT_ID: ClientId`
- `BinanceDataClientFactory()`, `BinanceExecutionClientFactory()`

### Enums
- `BinanceProductType`: `SPOT`, `MARGIN`, `USD_M`, `COIN_M`, `OPTIONS` (replaces 1.x `BinanceAccountType`)
- `BinanceEnvironment`: `LIVE`, `TESTNET`, `DEMO`
- `BinanceSpotMarketDataMode`: `Sbe` *(default)*, `Json` *(use `Json` for public unauthenticated Spot feeds!)*
- `BinanceMarginType`: `CROSS`, `ISOLATED`, `UNKNOWN`
- `BinancePositionSide`: `Both`, `Long`, `Short`, `Unknown`

### `BinanceInstrumentProviderConfig`
```python
BinanceInstrumentProviderConfig(
    load_all: bool = True,
    load_ids: Sequence[str] | None = None,
    filters: Mapping[str, Any] | None = None,
    filter_callable: str | None = None,
    log_warnings: bool = True,
    query_commission_rates: bool = False,
)
```

### `BinanceDataClientConfig`
```python
BinanceDataClientConfig(
    product_type: BinanceProductType | None = None,                 # default: SPOT
    environment: BinanceEnvironment | None = None,                  # default: LIVE
    base_url_http: str | None = None,
    base_url_ws: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    spot_market_data_mode: BinanceSpotMarketDataMode | None = None, # default: Sbe -> set Json for public Spot!
    instrument_provider: BinanceInstrumentProviderConfig | None = None,
    update_instruments_interval_mins: int | None = None,
    instrument_status_poll_secs: int | None = None,
    proxy_url: str | None = None,
    recv_window_ms: int | None = None,
    us: bool = False,
    transport_backend: network.TransportBackend | None = None,
    max_retries: int | None = None,
    retry_delay_initial_ms: int | None = None,
    retry_delay_max_ms: int | None = None,
    book_snapshot_timeout_secs: int | None = None,
    use_usdm_raw_trades: bool = False,
)
```

### `BinanceExecutionClientConfig`
```python
BinanceExecutionClientConfig(
    account_id: AccountId,
    product_type: BinanceProductType | None = None,
    environment: BinanceEnvironment | None = None,
    base_url_http: str | None = None,
    base_url_ws: str | None = None,
    base_url_ws_trading: str | None = None,
    use_ws_trading: bool = True,
    ws_trading_setup_timeout_ms: int | None = None,
    instrument_provider: BinanceInstrumentProviderConfig | None = None,
    update_instruments_interval_mins: int | None = None,
    use_gtd: bool = True,
    use_position_ids: bool = True,
    oms_type: OmsType | None = None,
    default_taker_fee: float | None = None,
    proxy_url: str | None = None,
    recv_window_ms: int | None = None,
    us: bool = False,
    api_key: str | None = None,
    api_secret: str | None = None,
    futures_leverages: Mapping[str, int] | None = None,
    futures_margin_types: Mapping[str, BinanceMarginType] | None = None,
    treat_expired_as_canceled: bool = False,
    use_trade_lite: bool = False,
    bnfcr_currency: Currency | None = None,
    transport_backend: network.TransportBackend | None = None,
    max_retries: int | None = None,
    retry_delay_initial_ms: int | None = None,
    retry_delay_max_ms: int | None = None,
)
```

---

## 8. Companion `polymarket-client` (`0.21.0`) Relayer Surface

Verified installed and importable on Python 3.15 (`import polymarket`):
- `polymarket.SecureClient` and `polymarket.AsyncSecureClient` expose gasless Relayer operations:
  - `merge_positions(...)`
  - `merge_multiple_positions(...)`
  - `redeem_positions(...)`
  - `split_position(...)`
- Can be used alongside (or as a fallback to) `nautilus_trader.adapters.polymarket.PolymarketPositionClient`.

---

## 9. Live Runtime Findings (Polymarket AccountState & Relayer Sync)

Verified in production on `nautilus_trader==2.0.0rc10` (`PolymarketExecutionClient`):

- **`Strategy.query_account` positional-only signature**:
  ```python
  # Runtime signature: (self, /, account_id, client_id=None, params=None)
  # Pass account_id POSITIONALLY — keyword account_id=... raises TypeError.
  acct = self.cache.account_for_venue(POLYMARKET_VENUE)
  if acct is not None:
      self.query_account(acct.id)
  ```
- **Out-of-band Relayer cash inflows**: Gasless CTF `merge_positions` / `redeem_positions_batch` and Polymarket v2 auto-settlements (`~67–107s` post-expiry) do not emit CLOB fill events, so `PolymarketExecutionClient`'s cached `AccountState` can remain stale across subsequent order submit/cancel cycles until either a new fill occurs or `Strategy.query_account(acct.id)` is dispatched explicitly.
- **V2 redemption API**: Polymarket v2 markets reject v1-only `redeem_positions()`; prefer `redeem_positions_batch(condition_ids)` and apply a post-expiry grace delay (`~120s`) before invoking manual redemption so automatic v2 settlements finish cleanly without noisy HTTP 423 retries.
- **PyO3 `Cache` immutability in tests**: `strategy.cache.account_for_venue` is a read-only PyO3 method and cannot be monkeypatched directly; wrap account lookup in a small strategy helper method (e.g., `_live_account_id()`) for deterministic unit testing.
