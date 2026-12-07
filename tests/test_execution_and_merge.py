"""Tests for gasless batch Merge/Redeem worker, LiveNode builder, and production configs."""

from __future__ import annotations

import asyncio
import base64
import gc
import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from nautilus_trader.adapters.binance import (
    BinanceDataClientConfig,
    BinanceEnvironment,
    BinanceProductType,
    BinanceSpotMarketDataMode,
)
from nautilus_trader.adapters.polymarket import (
    PolymarketDataClientConfig,
    PolymarketExecutionClientConfig,
    PolymarketSignatureType,
)
from nautilus_trader.common import CacheConfig
from nautilus_trader.live import LiveNode
from nautilus_trader.model import StrategyId
from nautilus_trader.trading import Strategy, StrategyConfig

from poly_mm.config import load_params
from poly_mm.merge_worker import (
    BatchMergeRedeemWorker,
    DryRunRelayerBackend,
    NautilusPositionBackend,
    PolymarketClientBackend,
)
from poly_mm.node import (
    LiveCredentials,
    build_binance_data_config,
    build_cache_config,
    build_live_node,
    build_polymarket_data_config,
    build_polymarket_exec_config,
    build_polymarket_instrument_config,
    build_sandbox_exec_config,
    check_live_readiness,
    parse_signature_type,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"

EXPECTED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "symbol",
        "interval_mins",
        "taker_fee_theta",
        "clip_shares",
        "max_net_shares",
        "dust_shares",
        "min_open_sec",
        "entry_cutoff_sec",
        "entry_cutoff_pct",
        "entry_min_price",
        "entry_max_price",
        "min_fair_prob",
        "maker_entry_edge",
        "maker_add_edge",
        "max_fair_overpay",
        "max_delta_cents_per_bp",
        "max_pyramid_cents",
        "add_cooldown_sec",
        "lazy_requote_max_ticks",
        "lazy_requote_max_age_sec",
        "tick_size",
        "early_ramp_sec",
        "early_ramp_max_inv_pct",
        "early_ramp_override_fair_prob",
        "pullback_throttle_inv_pct",
        "pullback_throttle_30s_bps",
        "cancel_on_move_enabled",
        "spot_shock_500ms_bps",
        "spot_shock_1500ms_bps",
        "spot_shock_3000ms_bps",
        "activity_burst_ratio_cap",
        "activity_burst_min_adverse_bps",
        "cancel_min_edge",
        "cancel_cooldown_ms",
        "tp_min_margin_cents",
        "tp_max_opp_price",
        "tp_dust_opp_price",
        "tp_dust_min_margin_cents",
        "tp_min_tau_sec",
        "max_tp_cycles",
        "post_tp_min_tau_sec",
        "post_tp_max_price",
        "soft_sl_loss_cents",
        "soft_sl_opp_price",
        "soft_sl_fair_prob",
        "soft_sl_clip_multiple",
        "soft_sl_cooldown_sec",
        "hard_sl_loss_cents",
        "hard_sl_opp_price",
        "hard_sl_fair_prob",
        "taker_slip_cap",
        "max_flips",
        "post_flip_min_fair_prob",
        "cross_deadband_bps",
        "max_open_crosses",
        "chop_filter_enabled",
        "twap_window_sec",
        "vol_lookback_sec",
        "vol_sample_sec",
        "vol_iv_scale",
        "default_sigma_1m_bps",
        "min_sigma_1m_bps",
        "max_sigma_1m_bps",
        "sigma_ewma_alpha",
        "min_merge_shares",
        "merge_poll_sec",
        "redeem_poll_sec",
        "min_redeem_usdc",
    }
)


def _dummy_live_credentials(**overrides: Any) -> LiveCredentials:
    b64_secret = base64.urlsafe_b64encode(b"0123456789abcdef0123456789abcdef").decode()
    defaults: dict[str, Any] = {
        "private_key": "0x" + "11" * 32,
        "api_key": "11111111-1111-1111-1111-111111111111",
        "api_secret": b64_secret,
        "passphrase": "test-passphrase",
        "funder": None,
        "signature_type": PolymarketSignatureType.Eoa,
        "relayer_api_key": "relayer-key",
        "relayer_api_key_address": "0x" + "22" * 20,
        "trader_id": "POLY-MM-TEST",
        "deploy_region": "eu-west-1",
    }
    defaults.update(overrides)
    return LiveCredentials(**defaults)


class _DummyStrategyConfig(StrategyConfig):
    def __new__(cls, **kwargs: Any) -> _DummyStrategyConfig:
        return super().__new__(cls, **kwargs)


class _DummyStrategy(Strategy):
    def __init__(self) -> None:
        super().__init__(_DummyStrategyConfig(strategy_id=StrategyId("DUMMY-001")))


# ---------------------------------------------------------------------------
# BatchMergeRedeemWorker tests
# ---------------------------------------------------------------------------


async def test_merge_worker_batches_multiple_markets_and_ignores_below_threshold() -> None:
    backend = DryRunRelayerBackend()
    confirmed: list[tuple[str, float]] = []

    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=10.0,
        merge_poll_sec=12.0,
        redeem_poll_sec=300.0,
        min_redeem_usdc=1.50,
        on_merge_confirmed=lambda cid, shares: confirmed.append((cid, shares)),
    )

    worker.enqueue_merge("0xcond_a", 25.0)
    worker.enqueue_merge("0xcond_b", 15.5)
    worker.enqueue_merge("0xcond_small", 9.5)  # below min_merge_shares

    merged_count = await worker.flush_merges()
    assert merged_count == 2
    assert len(backend.merge_history) == 1
    assert backend.merge_history[0] == {"0xcond_a": 25.0, "0xcond_b": 15.5}

    assert sorted(confirmed) == [("0xcond_a", 25.0), ("0xcond_b", 15.5)]
    assert worker.pending_merges() == {"0xcond_small": 9.5}
    assert worker.stats.merge_batches == 1
    assert worker.stats.merged_markets == 2
    assert worker.stats.total_merged_shares == pytest.approx(40.5)
    assert worker.stats.errors == 0

    # Once the small market accumulates above threshold, it merges on the next flush.
    worker.enqueue_merge("0xcond_small", 12.0)
    assert await worker.flush_merges() == 1
    assert worker.pending_merges() == {}
    assert worker.stats.merge_batches == 2
    assert worker.stats.merged_markets == 3


async def test_merge_worker_redeem_filters_dust_and_batches_winners() -> None:
    backend = DryRunRelayerBackend()
    redeemed_callbacks: list[tuple[str, float]] = []

    async def on_redeem(cid: str, usdc: float) -> None:
        redeemed_callbacks.append((cid, usdc))

    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_redeem_usdc=1.50,
        on_redeem_confirmed=on_redeem,
    )

    worker.enqueue_redeem("0xdust_1", 0.45)
    worker.enqueue_redeem("0xdust_2", 1.49)
    worker.enqueue_redeem("0xwin_1", 1.50)
    worker.enqueue_redeem("0xwin_2", 84.25)

    count = await worker.flush_redeems()
    assert count == 2
    assert backend.redeem_history == [["0xwin_1", "0xwin_2"]]
    assert worker.pending_redeems() == {}
    assert worker.stats.dust_skipped == 2
    assert worker.stats.redeem_batches == 1
    assert worker.stats.redeemed_markets == 2
    assert redeemed_callbacks == [("0xwin_1", 1.50), ("0xwin_2", 84.25)]


async def test_merge_worker_retries_transient_errors_and_never_crashes() -> None:
    class FlakyBackend:
        def __init__(self, fail_times: int) -> None:
            self.fail_times = fail_times
            self.merge_calls = 0
            self.redeem_calls = 0

        async def merge_batch(self, requests: dict[str, float]) -> str | None:
            self.merge_calls += 1
            if self.merge_calls <= self.fail_times:
                raise RuntimeError("transient relayer 503")
            return f"0xtx-{self.merge_calls}"

        async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
            self.redeem_calls += 1
            raise RuntimeError("rpc timeout")

    flaky = FlakyBackend(fail_times=2)
    worker = BatchMergeRedeemWorker(
        backend=flaky,
        min_merge_shares=5.0,
        max_retries=3,
        retry_base_delay_sec=0.001,
        retry_max_delay_sec=0.005,
    )

    worker.enqueue_merge("0xretry_ok", 20.0)
    assert await worker.flush_merges() == 1
    assert flaky.merge_calls == 3
    assert worker.stats.merge_batches == 1
    assert worker.stats.errors == 2
    assert worker.pending_merges() == {}

    # Exhausting all retries must NOT crash and must keep items queued for next cycle.
    worker.enqueue_redeem("0xretry_fail", 15.0)
    assert await worker.flush_redeems() == 0
    assert flaky.redeem_calls == 3
    assert worker.pending_redeems() == {"0xretry_fail": 15.0}
    assert worker.stats.redeem_batches == 0
    assert worker.stats.errors == 5


async def test_merge_worker_async_start_poll_and_clean_stop() -> None:
    backend = DryRunRelayerBackend()
    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=10.0,
        merge_poll_sec=0.02,
        redeem_poll_sec=0.02,
        min_redeem_usdc=1.50,
    )

    worker.enqueue_merge("0xbg_m1", 12.0)
    worker.enqueue_merge("0xbg_m2", 18.0)
    worker.enqueue_redeem("0xbg_r1", 25.0)
    worker.enqueue_redeem("0xbg_dust", 0.50)

    await worker.start()
    assert worker.is_running is True

    for _ in range(50):
        if worker.stats.merge_batches >= 1 and worker.stats.redeem_batches >= 1:
            break
        await asyncio.sleep(0.01)

    await worker.stop()
    assert worker.is_running is False
    assert worker.stats.merge_batches == 1
    assert worker.stats.merged_markets == 2
    assert worker.stats.redeem_batches == 1
    assert worker.stats.redeemed_markets == 1
    assert worker.stats.dust_skipped == 1
    assert backend.merge_history == [{"0xbg_m1": 12.0, "0xbg_m2": 18.0}]
    assert backend.redeem_history == [["0xbg_r1"]]


async def test_polymarket_client_backend_batch_and_fallback() -> None:
    class _StubHandle:
        def __init__(self, tx_hash: str) -> None:
            self.transaction_hash = tx_hash
            self.waited = False

        def wait(self) -> _StubHandle:
            self.waited = True
            return self

    class _StubSecureClient:
        def __init__(self) -> None:
            self.multi_calls: list[list[dict[str, Any]]] = []
            self.single_merge_calls: list[tuple[str, Any]] = []
            self.redeem_calls: list[str] = []
            self.handles: list[_StubHandle] = []

        def merge_multiple_positions(
            self, *, positions: list[dict[str, Any]]
        ) -> _StubHandle:
            self.multi_calls.append(positions)
            handle = _StubHandle("0xmulti-tx")
            self.handles.append(handle)
            return handle

        def merge_positions(self, *, condition_id: str, amount: Any) -> _StubHandle:
            self.single_merge_calls.append((condition_id, amount))
            handle = _StubHandle("0xsingle-tx")
            self.handles.append(handle)
            return handle

        def redeem_positions(self, *, condition_id: str) -> _StubHandle:
            self.redeem_calls.append(condition_id)
            handle = _StubHandle(f"0xredeem-{condition_id}")
            self.handles.append(handle)
            return handle

    stub = _StubSecureClient()
    backend = PolymarketClientBackend(client=stub)

    tx_multi = await backend.merge_batch({"0xc1": 10.5, "0xc2": 20.0})
    assert tx_multi == "0xmulti-tx"
    assert len(stub.multi_calls) == 1
    assert stub.multi_calls[0] == [
        {"condition_id": "0xc1", "amount": 10_500_000},
        {"condition_id": "0xc2", "amount": 20_000_000},
    ]
    assert stub.handles[-1].waited is True

    tx_single = await backend.merge_batch({"0xc3": 5.0})
    assert tx_single == "0xsingle-tx"
    assert stub.single_merge_calls == [("0xc3", 5_000_000)]

    tx_redeem = await backend.redeem_batch(["0xr1", "0xr2"])
    assert tx_redeem == "0xredeem-0xr2"
    assert stub.redeem_calls == ["0xr1", "0xr2"]


async def test_nautilus_position_backend_async_calls() -> None:
    class _AsyncTx:
        def __init__(self, tx_id: str) -> None:
            self.transaction_id = tx_id
            self.waited = False

        async def wait(self) -> _AsyncTx:
            self.waited = True
            return self

    class _StubPositionClient:
        def __init__(self) -> None:
            self.merges: list[tuple[str, Decimal]] = []
            self.redeem_batches: list[list[str]] = []

        async def merge_positions(self, condition_id: str, amount: Decimal) -> _AsyncTx:
            self.merges.append((condition_id, amount))
            return _AsyncTx(f"nt-merge-{condition_id}")

        async def redeem_positions_batch(self, condition_ids: list[str]) -> _AsyncTx:
            self.redeem_batches.append(condition_ids)
            return _AsyncTx("nt-redeem-batch")

    stub = _StubPositionClient()
    backend = NautilusPositionBackend(client=stub)

    tx_m = await backend.merge_batch({"0xa": 12.25, "0xb": 30.0})
    assert tx_m == "nt-merge-0xb"
    assert stub.merges == [("0xa", Decimal("12.250000")), ("0xb", Decimal("30.000000"))]

    tx_r = await backend.redeem_batch(["0xr1", "0xr2"])
    assert tx_r == "nt-redeem-batch"
    assert stub.redeem_batches == [["0xr1", "0xr2"]]


# ---------------------------------------------------------------------------
# LiveNode & Credentials tests (strictly offline, zero network calls)
# ---------------------------------------------------------------------------


def test_live_credentials_from_env_and_signature_parsing() -> None:
    creds = LiveCredentials.from_env(
        {
            "POLYMARKET_PRIVATE_KEY": "0x" + "aa" * 32,
            "POLYMARKET_API_KEY": "key-1",
            "POLYMARKET_API_SECRET": "secret-1",
            "POLYMARKET_PASSPHRASE": "pass-1",
            "POLYMARKET_DEPOSIT_WALLET": "0x" + "bb" * 20,
            "POLYMARKET_SIGNATURE_TYPE": "poly_gnosis_safe",
            "POLYMARKET_RELAYER_API_KEY": "rel-key",
            "POLYMARKET_RELAYER_API_KEY_ADDRESS": "0x" + "cc" * 20,
            "BINANCE_PROXY_URL": "http://127.0.0.1:8080",
            "POLYMARKET_PROXY_URL": "http://127.0.0.1:8081",
            "POLYMARKET_TRADER_ID": "MM-DUBLIN-01",
            "DEPLOY_REGION": "eu-west-1",
        }
    )

    assert creds.funder == "0x" + "bb" * 20
    assert creds.signature_type == PolymarketSignatureType.PolyGnosisSafe
    assert creds.trader_id == "MM-DUBLIN-01"
    assert creds.has_relayer_credentials() is True
    assert creds.missing_live_fields() == []

    assert parse_signature_type("eoa") == PolymarketSignatureType.Eoa
    assert parse_signature_type("1") == PolymarketSignatureType.PolyProxy
    assert parse_signature_type("2") == PolymarketSignatureType.PolyGnosisSafe
    assert parse_signature_type("poly1271") == PolymarketSignatureType.Poly1271
    with pytest.raises(ValueError, match="Unsupported POLYMARKET_SIGNATURE_TYPE"):
        parse_signature_type("unknown_type")


def test_nautilus_2_client_configs_and_live_node_builder_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    creds = _dummy_live_credentials()

    inst_cfg = build_polymarket_instrument_config(asset="BTC", interval_mins=5, periods=3)
    poly_data = build_polymarket_data_config(
        asset="BTC",
        interval_mins=5,
        periods=3,
        credentials=creds,
        instrument_config=inst_cfg,
    )
    poly_exec = build_polymarket_exec_config(
        credentials=creds,
        instrument_config=inst_cfg,
        heartbeat_enabled=True,
        max_retries=3,
    )
    binance_data = build_binance_data_config(symbol="BTC", credentials=creds)

    assert isinstance(poly_data, PolymarketDataClientConfig)
    assert poly_data.subscribe_new_markets is False
    assert poly_data.auto_load_missing_instruments is False
    assert poly_data.drop_quotes_missing_side is True
    assert poly_data.book_stale_check_interval_secs == 5
    assert poly_data.resolve_poll_enabled is True

    assert isinstance(poly_exec, PolymarketExecutionClientConfig)
    assert poly_exec.heartbeat_enabled is True
    assert poly_exec.max_retries == 3

    assert isinstance(binance_data, BinanceDataClientConfig)
    assert binance_data.product_type == BinanceProductType.SPOT
    assert binance_data.environment == BinanceEnvironment.LIVE
    assert binance_data.spot_market_data_mode == BinanceSpotMarketDataMode.Json

    cache_cfg = build_cache_config()
    assert isinstance(cache_cfg, CacheConfig)
    assert cache_cfg.data_capacity == 64
    assert cache_cfg.bar_capacity == 64
    assert cache_cfg.save_market_data is False

    strategy = _DummyStrategy()
    node = build_live_node(
        symbol="BTC",
        interval_mins=5,
        periods=3,
        credentials=creds,
        strategy=strategy,
        bypass_logging=True,
        cache_config=cache_cfg,
    )
    assert isinstance(node, LiveNode)
    assert str(node.trader_id) == "POLY-MM-TEST"
    node = None
    gc.collect()

    sandbox_cfg = build_sandbox_exec_config(
        taker_fee_theta=0.05,
        base_latency_ms=120,
        cancel_latency_ms=120,
    )
    balance_codes = {m.currency.code for m in sandbox_cfg.starting_balances}
    assert {"pUSD", "USDC"}.issubset(balance_codes)
    sandbox_node = build_live_node(
        symbol="BTC",
        interval_mins=5,
        periods=3,
        credentials=creds,
        strategy=_DummyStrategy(),
        trader_id="POLY-SANDBOX-TEST",
        reconciliation=False,
        bypass_logging=True,
        include_exec_client=False,
        sandbox_exec_config=sandbox_cfg,
    )
    assert isinstance(sandbox_node, LiveNode)
    assert str(sandbox_node.trader_id) == "POLY-SANDBOX-TEST"
    sandbox_node = None
    gc.collect()


def test_check_live_readiness_reports_versions_configs_and_region_hint() -> None:
    creds_missing = LiveCredentials.from_env({"DEPLOY_REGION": "us-east-1"})
    report = check_live_readiness(credentials=creds_missing, symbol="BTC", interval_mins=5)

    assert report["ready"] is False
    assert report["checks"]["python"]["ok"] is True
    assert report["checks"]["nautilus_trader"]["ok"] is True
    assert report["checks"]["configs"]["ok"] is True
    assert report["checks"]["configs"]["heartbeat_enabled"] is True
    assert report["checks"]["configs"]["binance_enabled"] is False
    assert report["checks"]["configs"]["binance_spot_mode"] == "disabled"
    assert "POLYMARKET_PRIVATE_KEY" in report["missing_env"]
    assert "eu-west-1" in report["region_hint"]
    assert "< 5ms" in report["region_hint"]

    binance_report = check_live_readiness(
        credentials=creds_missing,
        symbol="BTC",
        interval_mins=5,
        include_binance_client=True,
    )
    assert binance_report["checks"]["configs"]["binance_enabled"] is True
    assert binance_report["checks"]["configs"]["binance_spot_mode"] == "Json"

    creds_ready = _dummy_live_credentials(deploy_region="eu-west-1")
    ready_report = check_live_readiness(credentials=creds_ready, symbol="BTC", interval_mins=5)
    assert ready_report["ready"] is True
    assert ready_report["checks"]["region"]["ok"] is True
    assert ready_report["missing_env"] == []


# ---------------------------------------------------------------------------
# Production JSON Config validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        (
            "btc_5m_small.json",
            {
                "symbol": "BTC",
                "interval_mins": 5,
                "taker_fee_theta": 0.05,
                "clip_shares": 25.0,
                "max_net_shares": 100.0,
                "max_flips": 0,
                "min_merge_shares": 10.0,
                "min_open_sec": 8.0,
                "entry_cutoff_sec": 60.0,
                "entry_cutoff_pct": 0.8,
                "max_fair_overpay": -0.02,
                "max_delta_cents_per_bp": 0.0,
                "spot_shock_3000ms_bps": 3.0,
                "early_ramp_sec": 60.0,
                "early_ramp_max_inv_pct": 0.25,
                "pullback_throttle_30s_bps": 4.0,
                "tp_min_tau_sec": 30.0,
                "max_pyramid_cents": 0.12,
                "max_open_crosses": 4,
                "cross_deadband_bps": 5.0,
                "chop_filter_enabled": False,
                "max_tp_cycles": 1,
            },
        ),
        (
            "btc_5m_full.json",
            {
                "symbol": "BTC",
                "interval_mins": 5,
                "taker_fee_theta": 0.05,
                "clip_shares": 500.0,
                "max_net_shares": 2000.0,
                "max_flips": 0,
                "min_merge_shares": 100.0,
                "min_open_sec": 5.0,
                "entry_cutoff_sec": 60.0,
                "entry_cutoff_pct": 0.8,
                "max_fair_overpay": -0.02,
                "max_delta_cents_per_bp": 0.0,
                "spot_shock_3000ms_bps": 3.0,
                "early_ramp_sec": 60.0,
                "early_ramp_max_inv_pct": 0.25,
                "pullback_throttle_30s_bps": 4.0,
                "tp_min_tau_sec": 30.0,
                "max_pyramid_cents": 0.12,
                "max_open_crosses": 4,
                "cross_deadband_bps": 5.0,
                "chop_filter_enabled": False,
                "max_tp_cycles": 1,
            },
        ),
        (
            "btc_15m.json",
            {
                "symbol": "BTC",
                "interval_mins": 15,
                "taker_fee_theta": 0.05,
                "clip_shares": 100.0,
                "max_net_shares": 500.0,
                "max_flips": 1,
                "min_open_sec": 15.0,
                "entry_cutoff_sec": 90.0,
                "entry_cutoff_pct": 0.9,
                "max_fair_overpay": -0.01,
                "max_delta_cents_per_bp": 1.0,
                "spot_shock_3000ms_bps": 5.0,
                "early_ramp_sec": 180.0,
                "early_ramp_max_inv_pct": 0.2,
                "pullback_throttle_30s_bps": 6.0,
                "tp_min_tau_sec": 90.0,
                "max_pyramid_cents": 0.15,
                "soft_sl_loss_cents": 0.36,
                "hard_sl_loss_cents": 0.46,
                "max_open_crosses": 6,
                "cross_deadband_bps": 6.0,
                "chop_filter_enabled": False,
                "max_tp_cycles": 2,
            },
        ),
        (
            "btc_1h.json",
            {
                "symbol": "BTC",
                "interval_mins": 60,
                "taker_fee_theta": 0.01,
                "clip_shares": 100.0,
                "max_net_shares": 800.0,
                "max_flips": 1,
                "min_open_sec": 120.0,
                "entry_cutoff_sec": 240.0,
                "entry_cutoff_pct": 0.93,
                "max_fair_overpay": -0.01,
                "max_delta_cents_per_bp": 0.5,
                "spot_shock_3000ms_bps": 8.0,
                "early_ramp_sec": 300.0,
                "early_ramp_max_inv_pct": 0.25,
                "pullback_throttle_30s_bps": 10.0,
                "tp_min_tau_sec": 180.0,
                "max_pyramid_cents": 0.15,
                "max_open_crosses": 6,
                "cross_deadband_bps": 8.0,
                "chop_filter_enabled": False,
                "max_tp_cycles": 2,
            },
        ),
    ],
)
def test_production_json_configs_schema_and_bounds(
    filename: str, expected: dict[str, Any]
) -> None:
    path = CONFIG_DIR / filename
    assert path.exists(), f"Missing config file: {path}"

    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data.keys()) == EXPECTED_CONFIG_KEYS
    loaded = load_params(path)
    assert loaded.symbol == data["symbol"]
    assert loaded.interval_mins == data["interval_mins"]

    for key, val in expected.items():
        assert data[key] == val, f"{filename}: expected {key}={val}, got {data[key]}"

    # Domain invariants
    window_sec = data["interval_mins"] * 60
    assert 0 < data["min_open_sec"] < window_sec
    assert 0 < data["entry_cutoff_sec"] < window_sec
    assert data["min_open_sec"] + data["entry_cutoff_sec"] < window_sec
    assert 0.5 < data["entry_cutoff_pct"] < 1.0
    assert 0 < data["entry_min_price"] < data["entry_max_price"] < 1.0
    assert 0.5 <= data["min_fair_prob"] < 1.0
    assert 0 < data["maker_entry_edge"] <= data["maker_add_edge"]
    assert 0 < data["dust_shares"] <= data["min_merge_shares"] <= data["clip_shares"]
    assert data["clip_shares"] <= data["max_net_shares"]
    assert 0 < data["tp_dust_opp_price"] < data["tp_max_opp_price"]
    assert data["tp_max_opp_price"] < data["soft_sl_opp_price"] < data["hard_sl_opp_price"] < 1.0
    assert 0 < data["soft_sl_loss_cents"] < data["hard_sl_loss_cents"] < 1.0
    assert 0.5 <= data["hard_sl_fair_prob"] < 1.0
    assert 0 < data["spot_shock_500ms_bps"] < data["spot_shock_1500ms_bps"]
    assert data["spot_shock_3000ms_bps"] > 0
    assert data["activity_burst_ratio_cap"] >= 1.5
    assert data["activity_burst_min_adverse_bps"] > 0
    assert data["max_fair_overpay"] <= 0.0
    assert data["max_delta_cents_per_bp"] >= 0.0
    assert data["early_ramp_sec"] > 0
    assert 0 < data["early_ramp_max_inv_pct"] <= 0.5
    assert 0.5 < data["early_ramp_override_fair_prob"] < 1.0
    assert 0 < data["pullback_throttle_inv_pct"] <= 0.5
    assert data["pullback_throttle_30s_bps"] > 0
    assert 0 < data["tp_min_tau_sec"] < window_sec
    assert 0 < data["sigma_ewma_alpha"] < 1.0
    assert data["twap_window_sec"] == pytest.approx(60.0)
    assert data["vol_lookback_sec"] == pytest.approx(900.0)
    assert data["vol_sample_sec"] == pytest.approx(15.0)
    assert 0 < data["vol_iv_scale"] <= 1.0
    assert 0 < data["min_sigma_1m_bps"] < data["default_sigma_1m_bps"] < data["max_sigma_1m_bps"]
    assert data["max_tp_cycles"] >= 1
    assert 0.5 <= data["post_flip_min_fair_prob"] < 1.0
    assert data["merge_poll_sec"] > 0
    assert data["redeem_poll_sec"] == pytest.approx(300.0)
    assert data["min_redeem_usdc"] >= 1.0


async def test_merge_worker_isolates_poison_pill_redeem_and_merge() -> None:
    """One permanently empty or transiently failing condition must never block the rest."""

    class PoisonPillBackend:
        def __init__(self) -> None:
            self.redeemed: list[str] = []
            self.merged: list[tuple[str, float]] = []

        async def merge_batch(self, requests: dict[str, float]) -> str | None:
            if "0xempty_m" in requests:
                raise RuntimeError(
                    "Market positions have no balance to merge for condition 0xempty_m"
                )
            if "0xtransient_m" in requests:
                raise RuntimeError("rpc 503 timeout")
            for cid, sh in requests.items():
                self.merged.append((cid, sh))
            return "0xmerge-ok"

        async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
            if "0xpoison_empty" in condition_ids:
                raise RuntimeError(
                    "Market positions have no balance to redeem for condition 0xpoison_empty"
                )
            if "0xunresolved" in condition_ids:
                raise RuntimeError("market not yet resolved on-chain")
            self.redeemed.extend(condition_ids)
            return "0xredeem-ok"

    backend = PoisonPillBackend()
    confirmed_redeems: list[tuple[str, float]] = []
    confirmed_merges: list[tuple[str, float]] = []

    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=1.0,
        min_redeem_usdc=1.0,
        max_retries=2,
        retry_base_delay_sec=0.001,
        retry_max_delay_sec=0.002,
        on_merge_confirmed=lambda c, s: confirmed_merges.append((c, s)),
        on_redeem_confirmed=lambda c, u: confirmed_redeems.append((c, u)),
    )

    # 1. Redeem batch: 1 permanent zero-balance + 1 transient unresolved + 2 healthy winners
    worker.enqueue_redeem("0xpoison_empty", 10.0)
    worker.enqueue_redeem("0xwin_a", 10.0)
    worker.enqueue_redeem("0xunresolved", 5.0)
    worker.enqueue_redeem("0xwin_b", 6.5)

    n_red = await worker.flush_redeems()
    assert n_red == 2
    assert backend.redeemed == ["0xwin_a", "0xwin_b"]
    assert confirmed_redeems == [("0xwin_a", 10.0), ("0xwin_b", 6.5)]
    # Poison-pill dropped permanently; transient unresolved stays queued for next poll
    assert worker.pending_redeems() == {"0xunresolved": 5.0}
    assert worker.stats.empty_dropped == 1

    # 2. Merge batch: 1 permanent empty + 1 transient + 1 healthy sub-5 remainder (4.7 sh)
    worker.enqueue_merge("0xempty_m", 5.0)
    worker.enqueue_merge("0xtransient_m", 5.0)
    worker.enqueue_merge("0xrem_47", 4.7)

    n_mrg = await worker.flush_merges()
    assert n_mrg == 1
    assert backend.merged == [("0xrem_47", 4.7)]
    assert confirmed_merges == [("0xrem_47", 4.7)]
    assert worker.pending_merges() == {"0xtransient_m": 5.0}
    assert worker.stats.empty_dropped == 2
