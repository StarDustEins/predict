"""End-to-end tests for PolyStrategyBase and the 6 standard Polymarket strategy protocols."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
from nautilus_trader.model import InstrumentId, StrategyId
from nautilus_trader.trading import Strategy

from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.promotion import (
    compute_strategy_fingerprint,
)
from poly_mm.state_machine import BookTop
from poly_mm.storage import TradeStore
from poly_mm.strategies import (
    STRATEGY_PROTOCOLS,
    AlmachBtc5mStrategy,
    ApexAlphaStrategy,
    BacktestableProtocol,
    BasePolymarketStrategy,
    ConvexAsk495Strategy,
    ConvexReversalStrategy,
    FavoriteMMStrategy,
    HarMr1hStrategy,
    LifecycleTransitionProtocol,
    LifecycleTransitionResult,
    MtfSniperStrategy,
    MultiHorizon15mStrategy,
    PolyStrategyBase,
    PolyStrategyProtocol,
    PreOpenMr5mStrategy,
    ProtocolComplianceReport,
    PurePolyStrategy,
    RegimeAdaptiveMMStrategy,
    RegimeAdaptiveMMV2Strategy,
    RiskManagedProtocol,
    StorageProtocol,
    StrategyRegistry,
    StrategyRiskSnapshot,
    StrategyVersionInfo,
    TelegramPushProtocol,
    TwapEndgameStrategy,
    VersionedStrategyProtocol,
    default_registry,
)
from poly_mm.strategy import _WindowContext

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = REPO_ROOT / "config" / "research"
_NS_PER_SEC = 1_000_000_000

ALL_BUILTINS: tuple[tuple[str, type[BasePolymarketStrategy]], ...] = (
    ("favorite_mm", FavoriteMMStrategy),
    ("pure_poly", PurePolyStrategy),
    ("mtf_sniper", MtfSniperStrategy),
    ("btc_1h_har_mr", HarMr1hStrategy),
    ("btc_5m_preopen_mr", PreOpenMr5mStrategy),
    ("twap_endgame", TwapEndgameStrategy),
    ("almach_btc5m", AlmachBtc5mStrategy),
    ("convex_reversal", ConvexReversalStrategy),
    ("convex_ask495", ConvexAsk495Strategy),
    ("regime_mm", RegimeAdaptiveMMStrategy),
    ("apex_alpha", ApexAlphaStrategy),
    ("regime_mm_v2", RegimeAdaptiveMMV2Strategy),
    ("multi_horizon_15m", MultiHorizon15mStrategy),
)


class _StubNotifier:
    """In-memory Telegram notifier double for deterministic protocol tests."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.sent: list[str] = []
        self.throttled: list[tuple[str, str, float]] = []
        self._seen_keys: set[str] = set()

    def send(self, text: str) -> bool:
        if not self.enabled:
            return False
        self.sent.append(text)
        return True

    def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> bool:
        if not self.enabled or key in self._seen_keys:
            return False
        self._seen_keys.add(key)
        self.throttled.append((key, text, min_interval_sec))
        return True


def _make_config(
    strategy_type: str = "favorite_mm",
    *,
    interval_mins: int | None = None,
    strategy_id: str | None = None,
    store: Any | None = None,
    notifier: Any | None = None,
    allocated_budget_pct: float | None = None,
    params: StrategyParams | None = None,
) -> BuyOnlyMMConfig:
    eff_interval = interval_mins if interval_mins is not None else (
        {
            "btc_1h_har_mr": 60,
            "convex_ask495": 15,
            "apex_alpha": 15,
            "multi_horizon_15m": 15,
        }.get(strategy_type, 5)
    )
    eff_params = params or StrategyParams(
        symbol="BTC",
        interval_mins=eff_interval,
        strategy_type=strategy_type,  # type: ignore[arg-type]
    )
    sid = strategy_id or f"PROTO-{strategy_type.upper().replace('_', '-')}-01"
    return BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=eff_params,
        store=store,
        notifier=notifier,
        allocated_budget_pct=allocated_budget_pct,
        strategy_id=StrategyId(sid),
    )


# ======================================================================
# 1. Inheritance, Lazy Pandas Isolation & Protocol Conformance
# ======================================================================


def test_base_class_inherits_nautilus_strategy_and_exports_alias() -> None:
    assert PolyStrategyBase is BasePolymarketStrategy
    assert issubclass(PolyStrategyBase, Strategy)
    assert issubclass(BasePolymarketStrategy, Strategy)
    for _, cls in ALL_BUILTINS:
        assert issubclass(cls, Strategy)
        assert issubclass(cls, PolyStrategyBase)
        assert isinstance(cls.STRATEGY_VERSION, str)
        assert cls.STRATEGY_VERSION.strip() != ""


def test_importing_strategies_package_never_eagerly_imports_pandas() -> None:
    """Headless live VMs must not import pandas when loading poly_mm.strategies."""
    code = (
        "import sys; "
        "import poly_mm.strategies; "
        "assert 'pandas' not in sys.modules, 'pandas eagerly imported!'; "
        "assert 'poly_mm.analytics.catalog_backtest' not in sys.modules, "
        "'catalog_backtest eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(("strategy_type", "expected_cls"), ALL_BUILTINS)
def test_every_registered_live_and_shadow_strategy_satisfies_all_6_protocols(
    strategy_type: str,
    expected_cls: type[BasePolymarketStrategy],
) -> None:
    registry = default_registry()
    cfg = _make_config(strategy_type)

    live = registry.create_strategy(cfg, mode="live")
    shadow = registry.create_strategy(cfg, mode="paper", virtual_bankroll_usdc=500.0)

    assert type(live) is expected_cls
    assert isinstance(shadow, ShadowPaperBuyOnlyMMStrategy)
    assert isinstance(shadow, expected_cls)

    for inst in (live, shadow):
        assert isinstance(inst, Strategy)
        assert isinstance(inst, PolyStrategyProtocol)
        assert isinstance(inst, StorageProtocol)
        assert isinstance(inst, TelegramPushProtocol)
        assert isinstance(inst, BacktestableProtocol)
        assert isinstance(inst, VersionedStrategyProtocol)
        assert isinstance(inst, RiskManagedProtocol)
        assert isinstance(inst, LifecycleTransitionProtocol)

        meta = inst.describe()
        assert meta["strategy_version"] == expected_cls.STRATEGY_VERSION
        assert meta["config_fingerprint"] == inst.config_fingerprint()
        assert "risk_tier" in meta
        assert meta["protocols"] == [name for name, _ in STRATEGY_PROTOCOLS]


def test_registry_validate_protocols_and_validate_all_protocols() -> None:
    registry = default_registry()
    reports = registry.validate_all_protocols()

    assert list(reports.keys()) == [st for st, _ in ALL_BUILTINS]
    for strategy_type, expected_cls in ALL_BUILTINS:
        rep = reports[strategy_type]
        assert isinstance(rep, ProtocolComplianceReport)
        assert rep.strategy_type == strategy_type
        assert rep.class_name == expected_cls.__name__
        assert rep.strategy_version == expected_cls.STRATEGY_VERSION
        assert rep.is_nautilus_strategy is True
        assert rep.conforms_all is True
        assert rep.shadow_conforms_all is True
        assert rep.missing_members == ()
        assert all(rep.protocols.values())
        assert len(rep.protocols) == 6
        assert registry.get(strategy_type).strategy_version == expected_cls.STRATEGY_VERSION

    # Verify validate_protocols catches a non-compliant subclass (blank STRATEGY_VERSION)
    class _BadVersionStrategy(PolyStrategyBase):
        STRATEGY_VERSION: ClassVar[str] = "   "
        STRATEGY_TYPE: ClassVar[str] = "bad_version"
        DEFAULT_LABEL: ClassVar[str] = "Bad-Version"

        def _build_window_state_machine(
            self,
            *,
            condition_id: str,
            window_start_ns: int,
            window_end_ns: int,
        ) -> Any:
            return None

    isolated = StrategyRegistry()
    isolated.register(_BadVersionStrategy)
    bad_report = isolated.validate_protocols("bad_version")
    assert bad_report.conforms_all is False
    assert bad_report.protocols["versioned"] is False
    assert "STRATEGY_VERSION" in bad_report.missing_members


# ======================================================================
# 2. StorageProtocol (SQLite stats & checkpoint persist/restore)
# ======================================================================


def test_storage_protocol_stats_and_checkpoint_roundtrip(pg_dsn: str) -> None:
    # Detached (no store)
    cfg_no_store = _make_config("favorite_mm", strategy_id="PROTO-STORE-NONE")
    strat_no_store = FavoriteMMStrategy(cfg_no_store)
    assert strat_no_store.has_store() is False
    assert strat_no_store.storage_stats()["enabled"] is False
    assert strat_no_store.persist_checkpoint() == 0
    assert strat_no_store.restore_checkpoints() == 0

    # Attached PostgreSQL TradeStore
    store = TradeStore(pg_dsn)
    try:
        sid = "PROTO-STORE-LIVE"
        store.record_window_result(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xhist_win_1",
            winner="Up",
            resolution_source="twap_close",
            side_traded="Up",
            spot_open=90_000.0,
            spot_close=90_120.0,
            up_shares=5.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=4.20,
            total_fees=0.0,
            payout=5.00,
            net_pnl=0.80,
            cumulative_pnl=0.80,
            maker_fills=1,
            taker_fills=0,
            flips=0,
            strategy_id=sid,
        )
        store.flush(timeout_sec=5.0)

        cfg = _make_config("favorite_mm", strategy_id=sid, store=store)
        live = FavoriteMMStrategy(cfg)
        assert live.has_store() is True
        stats = live.storage_stats()
        assert stats["enabled"] is True
        assert stats["mode"] == "LIVE"
        assert stats["wins"] == 1
        assert stats["losses"] == 0
        assert stats["cumulative_pnl"] == pytest.approx(0.80)

        # Create active window with open inventory and persist checkpoint
        now_ns = 1_900_000_000 * _NS_PER_SEC
        sm = live._create_state_machine(
            condition_id="0xckpt_active",
            window_start_ns=now_ns,
            window_end_ns=now_ns + 300 * _NS_PER_SEC,
        )
        sm.up_shares = 8.0
        sm.up_cost = 6.40
        sm.maker_fills = 1
        ctx = _WindowContext(
            condition_id="0xckpt_active",
            up_instrument_id=InstrumentId.from_str("UP-CKPT.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str("DN-CKPT.POLYMARKET"),
            sm=sm,
            book_up=BookTop(bid=0.80, ask=0.82, bid_size=20.0, ask_size=20.0),
            book_dn=BookTop(bid=0.18, ask=0.20, bid_size=20.0, ask_size=20.0),
        )
        live._windows["0xckpt_active"] = ctx
        live._live_window_cost["0xckpt_active"] = 6.40
        live._live_window_side["0xckpt_active"] = "Up"

        assert live.persist_checkpoint() == 1

        # Fresh restarted instance restores & hydrates active window state
        restarted = FavoriteMMStrategy(_make_config("favorite_mm", strategy_id=sid, store=store))
        sm2 = restarted._create_state_machine(
            condition_id="0xckpt_active",
            window_start_ns=now_ns,
            window_end_ns=now_ns + 300 * _NS_PER_SEC,
        )
        restarted._windows["0xckpt_active"] = _WindowContext(
            condition_id="0xckpt_active",
            up_instrument_id=InstrumentId.from_str("UP-CKPT.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str("DN-CKPT.POLYMARKET"),
            sm=sm2,
            book_up=BookTop(bid=0.80, ask=0.82, bid_size=20.0, ask_size=20.0),
            book_dn=BookTop(bid=0.18, ask=0.20, bid_size=20.0, ask_size=20.0),
        )
        assert restarted.restore_checkpoints() == 1
        assert sm2.up_shares == pytest.approx(8.0)
        assert restarted._live_window_cost["0xckpt_active"] == pytest.approx(6.40)

        # Shadow Paper never writes live checkpoints
        shadow = default_registry().create_strategy(
            _make_config("favorite_mm", strategy_id="PROTO-SHADOW-STORE", store=store),
            mode="paper",
        )
        assert shadow.persist_checkpoint() == 0
        assert shadow.restore_checkpoints() == 0
    finally:
        store.close()


# ======================================================================
# 3. TelegramPushProtocol
# ======================================================================


def test_telegram_push_protocol_live_and_shadow_isolation() -> None:
    notifier = _StubNotifier(enabled=True)
    live = PurePolyStrategy(
        _make_config(
            "pure_poly",
            strategy_id="PROTO-TG-LIVE",
            notifier=notifier,
            allocated_budget_pct=0.20,
        )
    )
    live._live_wins = 5
    live._live_losses = 1
    live._live_cumulative_pnl = 4.25

    flags = live.tg_notification_flags()
    assert flags["notifier_enabled"] is True
    assert set(flags.keys()) == {"notifier_enabled", "fills", "settlements", "circuit_breakers"}

    snap = live.build_tg_summary_snapshot()
    assert snap["strategy_id"] == "PROTO-TG-LIVE"
    assert snap["strategy_type"] == "pure_poly"
    assert snap["strategy_version"] == PurePolyStrategy.STRATEGY_VERSION
    assert snap["config_fingerprint"] == live.config_fingerprint()
    assert snap["mode"] == "LIVE"
    assert snap["wins"] == 5
    assert snap["losses"] == 1
    assert snap["pnl"] == pytest.approx(4.25)
    assert snap["budget_pct"] == pytest.approx(0.20)

    # Immediate and throttled push
    assert live.push_tg_alert("k1", "Immediate alert") is True
    assert notifier.sent == ["Immediate alert"]
    assert live.push_tg_alert("dedup", "Throttled 1", min_interval_sec=60.0) is True
    assert live.push_tg_alert("dedup", "Throttled 2", min_interval_sec=60.0) is False
    assert len(notifier.throttled) == 1
    assert live.push_tg_alert("empty", "   ") is False

    # Shadow Paper hard isolation: zero real-time TG push & all flags False
    shadow = default_registry().create_strategy(
        _make_config("pure_poly", strategy_id="PROTO-TG-SHADOW", notifier=notifier),
        mode="paper",
    )
    shadow_flags = shadow.tg_notification_flags()
    assert shadow_flags["fills"] is False
    assert shadow_flags["settlements"] is False
    assert shadow_flags["circuit_breakers"] is False
    assert shadow.push_tg_alert("k2", "Must never send") is False
    assert shadow.build_tg_summary_snapshot()["mode"] == "PAPER"


# ======================================================================
# 4. VersionedStrategyProtocol (Deterministic SHA-256 Fingerprinting)
# ======================================================================


def test_versioned_strategy_protocol_fingerprint_determinism() -> None:
    p1 = load_params(RESEARCH_DIR / "btc_5m_almach_live.json")
    p2 = p1.model_copy(update={"strategy_label": "Different-Label", "record_market_tape": False})
    p3 = p1.model_copy(update={"clip_shares": p1.clip_shares + 2.0})

    s1 = AlmachBtc5mStrategy(_make_config("almach_btc5m", params=p1, strategy_id="PROTO-VER-1"))
    s2 = AlmachBtc5mStrategy(_make_config("almach_btc5m", params=p2, strategy_id="PROTO-VER-2"))
    s3 = AlmachBtc5mStrategy(_make_config("almach_btc5m", params=p3, strategy_id="PROTO-VER-3"))

    expected_fp = compute_strategy_fingerprint(p1)
    assert s1.config_fingerprint() == expected_fp
    assert s2.config_fingerprint() == expected_fp
    assert s3.config_fingerprint() != expected_fp

    vinfo = s1.version_info()
    assert isinstance(vinfo, StrategyVersionInfo)
    assert vinfo.strategy_id == "PROTO-VER-1"
    assert vinfo.strategy_type == "almach_btc5m"
    assert vinfo.strategy_version == AlmachBtc5mStrategy.STRATEGY_VERSION
    assert vinfo.config_fingerprint == expected_fp
    assert vinfo.class_name == "AlmachBtc5mStrategy"
    assert vinfo.requires_binance_feed is True
    assert vinfo.to_dict()["config_fingerprint"] == expected_fp


# ======================================================================
# 5. RiskManagedProtocol & LifecycleTransitionProtocol
# ======================================================================


@dataclass
class _HookRecorder:
    promoted: list[LifecycleTransitionResult]
    demoted: list[LifecycleTransitionResult]


class _HookedTestStrategy(FavoriteMMStrategy):
    """Subclass exercising custom_risk_veto, on_promoted, and on_demoted hooks."""

    STRATEGY_VERSION: ClassVar[str] = "1.2.3"
    STRATEGY_TYPE: ClassVar[str] = "hooked_test"

    def __init__(self, config: BuyOnlyMMConfig, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.hooks = _HookRecorder(promoted=[], demoted=[])
        self.veto_threshold_usdc: float = 50.0

    def custom_risk_veto(self, required_usdc: float = 0.0) -> str | None:
        if required_usdc > self.veto_threshold_usdc:
            return f"custom_cap_exceeded({required_usdc:.2f}>{self.veto_threshold_usdc:.2f})"
        return None

    def on_promoted(self, result: LifecycleTransitionResult) -> None:
        self.hooks.promoted.append(result)

    def on_demoted(self, result: LifecycleTransitionResult) -> None:
        self.hooks.demoted.append(result)


def test_risk_managed_and_lifecycle_transition_protocols_end_to_end() -> None:
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="favorite_mm",
        max_session_loss_usdc=15.0,
    )
    strat = _HookedTestStrategy(
        _make_config(
            "favorite_mm",
            params=params,
            strategy_id="PROTO-RISK-01",
            allocated_budget_pct=0.15,
        )
    )

    # Healthy baseline + custom_risk_veto
    assert strat.can_open_new_risk(10.0) == (True, "ok")
    ok, reason = strat.can_open_new_risk(75.0)
    assert ok is False
    assert "custom_cap_exceeded" in reason

    snap = strat.risk_snapshot()
    assert isinstance(snap, StrategyRiskSnapshot)
    assert snap.strategy_id == "PROTO-RISK-01"
    assert snap.allocated_budget_pct == pytest.approx(0.15)
    assert snap.demoted_to_paper is False
    assert snap.draining is False

    # Session loss circuit-breaker gate
    strat._live_epoch_pnl = -16.0
    assert strat.can_open_new_risk(5.0) == (False, "session_loss_limit")

    # Demote to paper -> triggers on_demoted hook and sets DEMOTED_PAPER tier
    dem_res = strat.demote_to_paper(reason="circuit_breaker_test")
    assert isinstance(dem_res, LifecycleTransitionResult)
    assert dem_res.action == "demote"
    assert dem_res.changed is True
    assert dem_res.new_tier == "DEMOTED_PAPER"
    assert dem_res.new_demoted is True
    assert len(strat.hooks.demoted) == 1
    assert strat.is_demoted_to_paper is True
    assert strat.can_open_new_risk(5.0) == (False, "demoted_to_paper")
    assert strat.build_tg_summary_snapshot()["mode"] == "PAPER"

    # Repeat demotion is idempotent (changed=False, hook not re-fired)
    dem_res2 = strat.demote_to_paper(reason="duplicate_demote")
    assert dem_res2.changed is False
    assert len(strat.hooks.demoted) == 1

    # Promote back to live under probation -> resets epoch PnL & triggers on_promoted hook
    promo_res = strat.promote_to_live(
        reason="daily_paper_pass",
        allocated_budget_pct=0.08,
        probation=True,
    )
    assert promo_res.action == "promote"
    assert promo_res.changed is True
    assert promo_res.new_tier == "SMALL_LOSS"
    assert promo_res.new_demoted is False
    assert promo_res.allocated_budget_pct == pytest.approx(0.08)
    assert len(strat.hooks.promoted) == 1
    assert strat._live_epoch_pnl == pytest.approx(0.0)
    assert strat.risk_snapshot().force_min_bet is True
    assert strat.risk_snapshot().risk_scale == pytest.approx(0.5)
    assert strat.can_open_new_risk(10.0) == (True, "ok")

    # Enter drain mode blocks new risk until promoted/un-drained
    strat.enter_drain_mode(reason="rolling_upgrade")
    assert strat.is_draining is True
    ok_drain, reason_drain = strat.can_open_new_risk(5.0)
    assert ok_drain is False
    assert "rolling_upgrade" in reason_drain

    # Full (non-probation) promotion clears drain and restores full risk scale
    full_res = strat.promote_to_live(
        reason="post_upgrade_resume",
        allocated_budget_pct=0.18,
        probation=False,
    )
    assert full_res.new_tier == "WARMUP"
    assert strat.is_draining is False
    assert strat.risk_snapshot().risk_scale == pytest.approx(1.0)
    assert strat.risk_snapshot().force_min_bet is False
    assert strat.can_open_new_risk(10.0) == (True, "ok")


def test_evaluate_promotion_gate_protocol_delegates_to_promotion_module(
    pg_dsn: str,
    tmp_path: Path,
) -> None:
    """Layer-1 gate protocol delegates to poly_mm.promotion against the PG ledger."""
    from poly_mm.promotion import record_live_deployments

    params = load_params(RESEARCH_DIR / "btc_5m_pure_taker_canary.json")
    strat = PurePolyStrategy(
        _make_config("pure_poly", params=params, strategy_id="PROTO-GATE-01")
    )

    # Fresh PG ledger -> bootstrap decision passes and persists a deployment row.
    rep = strat.evaluate_promotion_gate(dsn=pg_dsn)
    assert rep.ok is True
    assert rep.decisions[0].strategy_id == "PROTO-GATE-01"
    assert rep.decisions[0].change_kind == "bootstrap"
    assert record_live_deployments(dsn=pg_dsn, report=rep) == 1

    # Behavioral param change without paper evidence -> BLOCKED via the same protocol.
    changed = params.model_copy(update={"max_net_shares": params.max_net_shares + 5.0})
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(changed.model_dump_json(), encoding="utf-8")
    rep_blocked = strat.evaluate_promotion_gate(dsn=pg_dsn, config_path=changed_path)
    assert rep_blocked.ok is False
    assert rep_blocked.decisions[0].change_kind == "structural"
    assert rep_blocked.decisions[0].passed is False

    # Non-behavioral metadata edits keep the fingerprint -> unchanged & passing.
    import json as _json

    raw = _json.loads(params.model_dump_json())
    raw["strategy_label"] = "Renamed-Label-Only"
    renamed_path = tmp_path / "renamed.json"
    renamed_path.write_text(_json.dumps(raw), encoding="utf-8")
    rep_same = strat.evaluate_promotion_gate(dsn=pg_dsn, config_path=renamed_path)
    assert rep_same.ok is True
    assert rep_same.decisions[0].change_kind == "unchanged"



def test_backtestable_protocol_profile_and_run_backtest_end_to_end() -> None:
    params = load_params(RESEARCH_DIR / "btc_5m_pure_taker_canary.json")
    strat = PurePolyStrategy(_make_config("pure_poly", params=params, strategy_id="PROTO-BT-01"))

    profile = strat.backtest_profile()
    assert profile["strategy_type"] == "pure_poly"
    assert profile["strategy_version"] == PurePolyStrategy.STRATEGY_VERSION
    assert profile["requires_binance_feed"] is False
    assert profile["use_binance_feed"] is False
    assert profile["config_fingerprint"] == strat.config_fingerprint()

    # Execute 1 synthetic window end-to-end via classmethod protocol
    res = PurePolyStrategy.run_backtest(params, n_windows=1, seed=7)
    assert res.summary.n_windows == 1
    assert res.metrics.run_info["Strategy type"] == "pure_poly"

    # Shadow Paper class also delegates cleanly to its underlying live strategy class
    shadow_cls = type(
        default_registry().create_strategy(
            _make_config("pure_poly", params=params, strategy_id="PROTO-BT-SHADOW"),
            mode="paper",
        )
    )
    shadow_res = shadow_cls.run_backtest(params, n_windows=1, seed=7)
    assert shadow_res.summary.n_windows == 1
