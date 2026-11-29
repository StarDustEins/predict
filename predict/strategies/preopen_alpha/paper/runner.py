"""PreOpen paper runner core: feeds, discovery, runtime config, lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import websockets
from websockets.exceptions import ConnectionClosed

from ....core.runtime_config import (
    append_config_history,
    load_runtime_config_file,
    validate_overrides,
    validate_strategy_overrides,
)
from ....core.tg_bot import TelegramCommandBot
from ....core.util import append_jsonl as _append_jsonl
from ....core.util import atomic_write_json as _atomic_write_json
from ..inplay import (
    BarWindowArrays,
    InPlayMakerShadowConfig,
    InPlayTailConfig,
    InPlayTailEngine,
    PerpWindowArrays,
    default_inplay_maker_tiers,
    default_inplay_model_path,
    eth_optimized_inplay_config,
    load_inplay_model,
    maker_tiers_for_symbol,
    universal_inplay_config,
)
from ..model import MIN_WARMUP_1M_BARS, load_model
from ..notify import (
    AsyncTelegramNotifier,
    format_runtime_config_msg,
    telegram_mode_label,
)
from ..profiles import (
    StrategyProfile,
)
from ..strategy import PreOpenAlpha5mStrategy, PreOpenDecision
from .constants import (
    BAR_5M_VOL_BUFFER,
    BAR_BUFFER_SIZE,
    BINANCE_FAPI_MARKET_WS,
    BINANCE_FAPI_PUBLIC_WS,
    BINANCE_FAPI_REST,
    BINANCE_REST,
    BINANCE_WS,
    CHAINLINK_TOPIC,
    CLOB_BOOK_URL,
    CLOB_WS,
    GAMMA_MARKET_URL,
    LOG,
    PERP_BAR_BUFFER_SIZE,
    RTDS_WS,
    SYMBOL_META,
    TWAP60_TOPIC,
    _utc_iso,
)
from .decision import DecisionMixin
from .inplay_loop import InPlayLoopMixin
from .market import (
    BookTickerTracker,
    LiveBook,
    MarketMeta,
    PricePoint,
    _effective_prior_up,
    _has_kline_gap,
    _kline_row_to_dict,
    _parse_e18,
)
from .settlement import SettlementMixin
from .status import StatusMixin
from .store import PaperStore


class PreOpenPaperRunner(
    DecisionMixin,
    InPlayLoopMixin,
    SettlementMixin,
    StatusMixin,
):
    """Async live multi-strategy paper/live base runner inside [T-15s, T-1s]."""

    def __init__(
        self,
        *,
        symbols: list[str],
        data_dir: Path,
        duration_hours: float = 24.0,
        stake_usdc: float = 10.0,
        sizing_mode: str = "fixed",
        min_stake_mult: float = 1.0,
        max_stake_mult: float = 1.0,
        max_order_usdc: float | None = 10.0,
        max_equity_pct: float = 1.0,
        min_ev: float = 0.02,
        min_ask: float = 0.25,
        max_ask: float = 0.66,
        tick_buffer: float = 0.01,
        tilt_weight: float = 1.0,
        max_vol_shock: float | None = 0.80,
        trigger_secs: float = 15.0,
        early_confirm_cutoff_secs: float = 8.0,
        min_secs_before_open: float = 1.0,
        scan_interval_secs: float = 1.0,
        confirm_scans: int = 2,
        instant_ev: float = 0.045,
        dust_min_notional: float = 15.0,
        btc_opp_mult: float = 1.0,
        use_bayesian: bool = False,
        use_kelly: bool = False,
        allow_contrarian: bool = False,
        virtual_cash: float = 1000.0,
        enable_inplay_shadow: bool = False,
        enable_inplay_module_a: bool = True,
        enable_inplay_module_b: bool = True,
        inplay_snipe_usdc: float = 10.0,
        inplay_only: bool = False,
        inplay_profile: str = "default",
        inplay_symbols: list[str] | None = None,
        preopen_symbols: list[str] | None = None,
        enable_inplay_maker_shadow: bool = False,
        enable_telegram: bool = False,
        telegram_include_skips: bool = False,
        telegram_env_file: Path | None = None,
        enable_telegram_card: bool = False,
        telegram_card_refresh_secs: float = 20.0,
        strategy_profiles: (
            dict[str, StrategyProfile]
            | list[StrategyProfile]
            | tuple[StrategyProfile, ...]
            | None
        ) = None,
    ) -> None:
        self.symbols = [s.upper() for s in symbols]
        self.strategy_profiles: dict[str, StrategyProfile] = {}
        self.strategy_specs: dict[str, StrategyProfile] = {}
        if isinstance(strategy_profiles, (list, tuple)):
            for p in strategy_profiles:
                sym_u = p.symbol.upper()
                self.strategy_profiles[sym_u] = p
                self.strategy_specs[p.strategy_id] = p
                if sym_u not in self.symbols:
                    self.symbols.append(sym_u)
        elif isinstance(strategy_profiles, dict):
            for k, p in strategy_profiles.items():
                sym_u = getattr(p, "symbol", k).upper()
                sid = getattr(p, "strategy_id", f"{sym_u.lower()}-5min")
                self.strategy_profiles[sym_u] = p
                self.strategy_specs[sid] = p
        self.strategy_ids = [
            self.strategy_profiles[sym].strategy_id
            if sym in self.strategy_profiles
            else f"{sym.lower()}-5min"
            for sym in self.symbols
        ]
        for sym in self.symbols:
            if sym not in SYMBOL_META:
                raise ValueError(f"不支持的标的: {sym}，可选 {sorted(SYMBOL_META)}")
        self.preopen_symbols = (
            [s.strip().upper() for s in preopen_symbols if s.strip()]
            if preopen_symbols is not None
            else list(self.symbols)
        )
        for sym in self.preopen_symbols:
            if sym not in self.symbols:
                raise ValueError(f"preopen_symbols 中的 {sym} 必须包含在 symbols={self.symbols} 中")
        if min_secs_before_open < 1.0:
            raise ValueError("min_secs_before_open 必须 >= 1.0s")
        if trigger_secs < min_secs_before_open + 0.2:
            raise ValueError("trigger_secs 必须比 min_secs_before_open 至少大 0.2s")
        if trigger_secs > 60.0:
            raise ValueError("trigger_secs 不能超过 60.0s")
        if not (0.0 < min_ask < max_ask < 1.0):
            raise ValueError("min_ask / max_ask 必须满足 0 < min_ask < max_ask < 1")
        profile_norm = str(inplay_profile).strip().lower()
        if profile_norm not in {"default", "eth-opt", "universal"}:
            raise ValueError(
                f"不支持的 inplay_profile: {inplay_profile}，可选 default / eth-opt / universal"
            )

        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.duration_secs = float(duration_hours) * 3600.0 if duration_hours > 0 else 0.0
        self.stake_usdc = float(stake_usdc)
        self.sizing_mode = "kelly" if use_kelly else str(sizing_mode)
        self.min_stake_mult = float(min_stake_mult)
        self.max_stake_mult = float(max_stake_mult)
        self.max_equity_pct = float(max_equity_pct)
        self.min_ev = float(min_ev)
        self.tick_buffer = float(tick_buffer)
        self.tilt_weight = float(tilt_weight)
        self.trigger_secs = float(trigger_secs)
        self.early_confirm_cutoff_secs = float(early_confirm_cutoff_secs)
        self.min_secs_before_open = float(min_secs_before_open)
        self.scan_interval_secs = max(float(scan_interval_secs), 0.25)
        self.confirm_scans = max(int(confirm_scans), 1)
        self.instant_ev = float(instant_ev)
        self.min_ask = float(min_ask)
        self.max_ask = float(max_ask)
        self.max_vol_shock = None if max_vol_shock is None else float(max_vol_shock)
        self.dust_min_notional = float(dust_min_notional)
        self.btc_opp_mult = float(btc_opp_mult)
        self.allow_contrarian = bool(allow_contrarian)
        self.virtual_cash = float(virtual_cash)
        self.enable_inplay_shadow = bool(enable_inplay_shadow or inplay_only)
        self.enable_inplay_module_a = bool(enable_inplay_module_a)
        self.enable_inplay_module_b = bool(enable_inplay_module_b)
        self.inplay_snipe_usdc = float(inplay_snipe_usdc)
        self.inplay_only = bool(inplay_only)
        self.inplay_profile = profile_norm
        if inplay_symbols:
            self.inplay_symbols = [s.strip().upper() for s in inplay_symbols if s.strip()]
            for sym in self.inplay_symbols:
                if sym not in self.symbols:
                    raise ValueError(
                        f"inplay_symbols 中的 {sym} 必须包含在 symbols={self.symbols} 中"
                    )
        else:
            self.inplay_symbols = list(self.symbols)
        self.enable_inplay_maker_shadow = bool(
            enable_inplay_maker_shadow and self.enable_inplay_shadow
        )
        self.inplay_stake_usdc_by_sym: dict[str, float] = {
            sym: self.inplay_snipe_usdc for sym in self.inplay_symbols
        }
        self._inplay_base_stake_usdc_by_sym = dict(self.inplay_stake_usdc_by_sym)
        self._inplay_config_defaults: dict[str, dict[str, float | None]] = {}
        self.inplay_maker_configs_by_sym: dict[str, tuple[InPlayMakerShadowConfig, ...]] = {
            sym: maker_tiers_for_symbol(sym, stake_usdc=self.inplay_snipe_usdc)
            for sym in self.inplay_symbols
        }
        self.inplay_maker_configs = (
            self.inplay_maker_configs_by_sym[self.inplay_symbols[0]]
            if self.inplay_symbols
            else default_inplay_maker_tiers(stake_usdc=self.inplay_snipe_usdc)
        )
        self.inplay_maker_config = self.inplay_maker_configs[0]
        self.telegram_include_skips = bool(telegram_include_skips)
        self.notifier = AsyncTelegramNotifier(
            enabled=bool(enable_telegram),
            env_path=telegram_env_file,
            enable_status_card=bool(enable_telegram_card),
            card_state_path=self.data_dir / "telegram_card.json",
            card_refresh_secs=telegram_card_refresh_secs,
        )
        self.tg_bot = (
            TelegramCommandBot(
                token=self.notifier._token,
                chat_id=self.notifier._chat_id,
                data_dir=self.data_dir,
            )
            if self.notifier.enabled
            else None
        )
        if enable_telegram and not self.notifier.enabled:
            LOG.warning(
                "已启用 --telegram，但未找到 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，已降级关闭。"
            )

        self.store = PaperStore(self.data_dir / "paper.sqlite3")
        self.decisions_path = self.data_dir / "decisions.jsonl"
        self.candidates_path = self.data_dir / "candidate_scans.jsonl"
        self.markouts_path = self.data_dir / "markouts.jsonl"
        self.inplay_markouts_path = self.data_dir / "inplay_markouts.jsonl"
        self._markout_tasks: set[asyncio.Task[Any]] = set()
        self.status_path = self.data_dir / "status.json"

        max_ord = (
            float(max_order_usdc)
            if max_order_usdc is not None
            else max(self.stake_usdc * self.max_stake_mult, self.stake_usdc)
        )
        self.max_order_usdc = max_ord
        self.strategies: dict[str, PreOpenAlpha5mStrategy] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.inplay_models: dict[str, dict[str, Any]] = {}
        self.inplay_engines: dict[str, InPlayTailEngine] = {}
        for sym in self.symbols:
            if not self.inplay_only and sym in self.preopen_symbols:
                model = load_model(sym)
                self.models[sym] = model
                profile = self.strategy_profiles.get(sym)
                self.strategies[sym] = PreOpenAlpha5mStrategy(
                    symbol=sym,
                    fee_rate=profile.fee_rate if profile else SYMBOL_META[sym]["default_fee"],
                    min_secs_before_open=self.min_secs_before_open,
                    max_secs_before_open=max(self.trigger_secs + 1.0, 60.0),
                    min_ev=profile.min_ev if profile else min_ev,
                    min_ask=profile.min_ask if profile else self.min_ask,
                    max_ask=profile.max_ask if profile else self.max_ask,
                    tick_buffer=profile.tick_buffer if profile else self.tick_buffer,
                    tilt_weight=profile.tilt_weight if profile else self.tilt_weight,
                    max_vol_shock=profile.max_vol_shock if profile else self.max_vol_shock,
                    sizing_mode=profile.sizing_mode if profile else self.sizing_mode,  # type: ignore[arg-type]
                    fixed_stake_usdc=profile.stake_usdc if profile else self.stake_usdc,
                    dynamic_min_mult=self.min_stake_mult,
                    dynamic_max_mult=self.max_stake_mult,
                    max_order_usdc=profile.max_order_usdc if profile else max_ord,
                    use_kelly=use_kelly,
                    use_bayesian=use_bayesian,
                    allow_contrarian=(
                        profile.allow_contrarian if profile else self.allow_contrarian
                    ),
                    model=model,
                )
            if self.enable_inplay_shadow and sym in self.inplay_symbols:
                model_path = default_inplay_model_path(sym)
                if model_path.exists():
                    imodel: dict[str, Any] | None = load_inplay_model(sym)
                    self.inplay_models[sym] = imodel
                    physics_only = False
                else:
                    imodel = None
                    physics_only = True
                if self.inplay_profile == "universal":
                    icfg = universal_inplay_config(
                        sym,
                        enable_module_a=self.enable_inplay_module_a,
                        enable_module_b=self.enable_inplay_module_b,
                        snipe_stake_usdc=self.inplay_snipe_usdc,
                    )
                elif self.inplay_profile == "eth-opt":
                    if sym == "ETH":
                        icfg = eth_optimized_inplay_config(
                            enable_module_a=self.enable_inplay_module_a,
                            enable_module_b=self.enable_inplay_module_b,
                            snipe_stake_usdc=self.inplay_snipe_usdc,
                        )
                    else:
                        icfg = universal_inplay_config(
                            sym,
                            enable_module_a=self.enable_inplay_module_a,
                            enable_module_b=self.enable_inplay_module_b,
                            snipe_stake_usdc=self.inplay_snipe_usdc,
                        )
                else:
                    icfg = InPlayTailConfig(
                        enable_module_a=self.enable_inplay_module_a,
                        enable_module_b=self.enable_inplay_module_b,
                        snipe_stake_usdc=self.inplay_snipe_usdc,
                        max_snipe_usdc=max(self.inplay_snipe_usdc, 15.0),
                    )
                self._inplay_config_defaults[sym] = {
                    key: getattr(icfg, key)
                    for key in (
                        "min_ev",
                        "min_ask",
                        "max_ask",
                        "max_spread",
                        "execution_buffer",
                        "snipe_stake_usdc",
                        "max_snipe_usdc",
                    )
                }
                self.inplay_engines[sym] = InPlayTailEngine(
                    sym,
                    model=imodel,
                    config=icfg,
                    fee_rate=SYMBOL_META[sym]["default_fee"],
                    physics_only=physics_only,
                )

        # Shared live state
        self.bars: dict[str, pd.DataFrame] = {}
        self.bars_5m_close: dict[str, dict[int, float]] = {s: {} for s in self.symbols}
        self.partial_bars: dict[str, dict[str, Any]] = {}
        self.binance_last_ms: dict[str, int] = {}
        self.perp_bars: dict[str, pd.DataFrame] = {}
        self.partial_perp_bars: dict[str, dict[str, Any]] = {}
        self.perp_last_ms: dict[str, int] = {}
        self.spot_book_mid: dict[str, PricePoint] = {}
        self.perp_book_mid: dict[str, PricePoint] = {}
        self.spot_ofi: dict[str, BookTickerTracker] = {s: BookTickerTracker() for s in self.symbols}
        self.perp_ofi: dict[str, BookTickerTracker] = {s: BookTickerTracker() for s in self.symbols}
        self.chainlink_spot: dict[str, PricePoint] = {}
        self.chainlink_twap60: dict[str, PricePoint] = {}
        self.cl_open_ref: dict[tuple[str, int], tuple[float, bool]] = {}
        self._cl_open_ref_err: dict[tuple[str, int], int] = {}
        self.cl_twap_1s: dict[tuple[str, int], dict[int, float]] = {}
        self.spot_cl_basis_ema: dict[str, float] = {}
        self._inplay_wakeup = asyncio.Event()
        self._inplay_last_eval_mono: dict[str, float] = {}
        self._inplay_last_watch_mono: dict[tuple[str, int], float] = {}
        self._inplay_bar_cache: dict[
            tuple[str, int], tuple[BarWindowArrays, PerpWindowArrays, bool]
        ] = {}
        self._inplay_compute_samples_us: deque[float] = deque(maxlen=500)
        self.inplay_last_status: dict[str, dict[str, Any]] = {}
        self._inplay_maker_active: dict[tuple[str, str], dict[str, Any]] = {}
        self._inplay_symbol_cooldown_until: dict[str, float] = {}
        self._inplay_global_cooldown_until: float = 0.0
        self._inplay_recent_losses: deque[tuple[float, str]] = deque(maxlen=50)
        self._inplay_guard_counts: dict[str, int] = {}
        self.inplay_max_concurrent_symbols_per_window: int = 2
        self.telegram_quiet_shadow: bool = bool(self.inplay_only)
        self._shadow_digest_interval_secs: float = 7200.0
        self._last_shadow_digest_mono: float = time.monotonic()
        self._last_shadow_digest_sig: tuple[int, int, int, int] | None = None
        self.markets: dict[tuple[str, int], MarketMeta] = {}
        self.books: dict[str, LiveBook] = {}
        self.clob_alive_ms: int = 0
        self.clob_tokens_changed = asyncio.Event()
        self._subscribed_tokens: set[str] = set()
        self._stop_event = asyncio.Event()
        self._scan_state: dict[tuple[str, int], dict[str, Any]] = {}
        self._last_backfill_mono: dict[str, float] = {}
        meta_path = self.data_dir / "run_meta.json"
        if meta_path.exists() and self.duration_secs > 0:
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                self.started_at = float(saved["started_at"])
                self.deadline_at = float(saved["deadline_at"])
            except Exception:
                self.started_at = time.time()
                self.deadline_at = self.started_at + self.duration_secs
        else:
            self.started_at = time.time()
            self.deadline_at = (
                self.started_at + self.duration_secs if self.duration_secs > 0 else float("inf")
            )
            if self.duration_secs > 0:
                _atomic_write_json(
                    meta_path,
                    {
                        "started_at": self.started_at,
                        "started_at_iso": _utc_iso(self.started_at),
                        "deadline_at": self.deadline_at,
                        "deadline_at_iso": _utc_iso(self.deadline_at),
                        "duration_hours": duration_hours,
                    },
                )
        self.accepting_new = time.time() < self.deadline_at
        self.enabled_symbols: set[str] = set(self.symbols)
        self.enabled_strategies: list[str] = [self._strategy_id_for_symbol(s) for s in self.symbols]
        self.last_decisions: dict[str, dict[str, Any]] = {}
        self.runtime_config_path = self.data_dir / "runtime_config.json"
        self.runtime_config_history_path = self.data_dir / "runtime_config_history.jsonl"
        self._runtime_defaults: dict[str, Any] | None = None
        self._runtime_config_mtime_ns: int = -1
        self._runtime_overrides: dict[str, Any] = {}
        self._strategy_overrides: dict[str, dict[str, Any]] = {}
        self._runtime_updated_at: str | None = None
        self._runtime_reason: str | None = None
        self._runtime_updated_by: str | None = None
        self._low_balance_notified: bool = False

    def _strategy_id_for_symbol(self, sym: str) -> str:
        profile = self.strategy_profiles.get(sym)
        return profile.strategy_id if profile else f"{sym.lower()}-5min"

    def _extra_runtime_defaults(self) -> dict[str, Any]:
        return {}

    def _apply_extra_runtime_overrides(self, effective: dict[str, Any]) -> None:
        _ = effective

    def _capture_current_runtime_values(self) -> dict[str, Any]:
        first_strat = next(iter(self.strategies.values()), None)
        vals: dict[str, Any] = {
            "min_ev": float(first_strat.min_ev) if first_strat is not None else float(self.min_ev),
            "min_ask": float(self.min_ask),
            "max_ask": float(self.max_ask),
            "max_spread": float(first_strat.max_spread) if first_strat is not None else 0.06,
            "tick_buffer": (
                float(first_strat.tick_buffer)
                if first_strat is not None
                else float(self.tick_buffer)
            ),
            "tilt_weight": (
                float(first_strat.tilt_weight)
                if first_strat is not None
                else float(self.tilt_weight)
            ),
            "max_vol_shock": (
                float(self.max_vol_shock) if self.max_vol_shock is not None else 0.80
            ),
            "allow_contrarian": (
                bool(first_strat.allow_contrarian)
                if first_strat is not None
                else bool(self.allow_contrarian)
            ),
            "btc_opp_mult": float(self.btc_opp_mult),
            "trigger_secs": float(self.trigger_secs),
            "early_confirm_cutoff_secs": float(self.early_confirm_cutoff_secs),
            "scan_interval_secs": float(self.scan_interval_secs),
            "confirm_scans": int(self.confirm_scans),
            "instant_ev": float(self.instant_ev),
            "stake_usdc": float(self.stake_usdc),
            "min_stake_mult": float(self.min_stake_mult),
            "max_stake_mult": float(self.max_stake_mult),
            "max_order_usdc": float(self.max_order_usdc),
            "max_equity_pct": float(self.max_equity_pct),
            "accepting_new": bool(self.accepting_new),
            "enabled_symbols": [s for s in self.symbols if s in self.enabled_symbols],
            "telegram_include_skips": bool(self.telegram_include_skips),
            "telegram_card_refresh_secs": float(self.notifier._card_refresh_secs),
        }
        vals.update(self._extra_runtime_defaults())
        return vals

    def _ensure_runtime_defaults(self) -> dict[str, Any]:
        if self._runtime_defaults is None:
            self._runtime_defaults = self._capture_current_runtime_values()
        return self._runtime_defaults

    def _validate_runtime_combination(
        self,
        overrides: dict[str, Any],
        strategy_overrides: dict[str, dict[str, Any]],
    ) -> None:
        """Validate ask bounds against the actual PreOpen or InPlay config for each symbol."""
        for sym in self.symbols:
            strat = self.strategies.get(sym)
            engine = self.inplay_engines.get(sym)
            source = strat if strat is not None else getattr(engine, "config", None)
            sov = strategy_overrides.get(sym, {})
            min_ask = sov.get(
                "min_ask", overrides.get("min_ask", getattr(source, "min_ask", self.min_ask))
            )
            max_ask = sov.get(
                "max_ask", overrides.get("max_ask", getattr(source, "max_ask", self.max_ask))
            )
            if min_ask is not None and max_ask is not None and float(min_ask) >= float(max_ask):
                raise ValueError(
                    f"策略 {sym} 无效组合: min_ask ({min_ask}) 必须小于 max_ask ({max_ask})"
                )

    def _apply_effective_runtime_values(self, eff: dict[str, Any]) -> None:
        self.min_ask = float(eff["min_ask"])
        self.max_ask = float(eff["max_ask"])
        self.tick_buffer = float(eff["tick_buffer"])
        self.tilt_weight = float(eff["tilt_weight"])
        self.max_vol_shock = float(eff["max_vol_shock"])
        self.allow_contrarian = bool(eff["allow_contrarian"])
        self.btc_opp_mult = float(eff["btc_opp_mult"])
        self.trigger_secs = float(eff["trigger_secs"])
        self.early_confirm_cutoff_secs = float(eff["early_confirm_cutoff_secs"])
        self.scan_interval_secs = max(float(eff["scan_interval_secs"]), 0.25)
        self.confirm_scans = max(int(eff["confirm_scans"]), 1)
        self.instant_ev = float(eff["instant_ev"])
        self.stake_usdc = float(eff["stake_usdc"])
        self.min_stake_mult = float(eff["min_stake_mult"])
        self.max_stake_mult = float(eff["max_stake_mult"])
        self.max_order_usdc = float(eff["max_order_usdc"])
        self.max_equity_pct = float(eff["max_equity_pct"])
        if time.time() < self.deadline_at:
            self.accepting_new = bool(eff["accepting_new"])
        self.enabled_symbols = {s for s in eff["enabled_symbols"] if s in self.symbols}
        for sym, sov in self._strategy_overrides.items():
            if sym not in self.symbols:
                continue
            if sov.get("enabled") is False:
                self.enabled_symbols.discard(sym)
            elif sov.get("enabled") is True:
                self.enabled_symbols.add(sym)
        self.enabled_strategies = [
            self._strategy_id_for_symbol(s) for s in self.symbols if s in self.enabled_symbols
        ]
        self.telegram_include_skips = bool(eff["telegram_include_skips"])
        self.notifier._card_refresh_secs = max(float(eff["telegram_card_refresh_secs"]), 5.0)

        overrides = self._runtime_overrides
        for sym, strat in self.strategies.items():
            profile = self.strategy_profiles.get(sym)
            strat.min_ev = float(
                eff["min_ev"] if not profile or "min_ev" in overrides else profile.min_ev
            )
            strat.min_ask = float(
                eff["min_ask"] if not profile or "min_ask" in overrides else profile.min_ask
            )
            strat.max_ask = float(
                eff["max_ask"] if not profile or "max_ask" in overrides else profile.max_ask
            )
            strat.max_spread = float(eff["max_spread"])
            strat.tick_buffer = float(
                eff["tick_buffer"]
                if not profile or "tick_buffer" in overrides
                else profile.tick_buffer
            )
            strat.tilt_weight = float(
                eff["tilt_weight"]
                if not profile or "tilt_weight" in overrides
                else profile.tilt_weight
            )
            strat.max_vol_shock = float(
                eff["max_vol_shock"]
                if not profile or "max_vol_shock" in overrides
                else profile.max_vol_shock
            )
            strat.allow_contrarian = bool(
                eff["allow_contrarian"]
                if not profile or "allow_contrarian" in overrides
                else profile.allow_contrarian
            )
            strat.max_secs_before_open = max(self.trigger_secs + 1.0, 60.0)
            strat.fixed_stake_usdc = float(
                eff["stake_usdc"]
                if not profile or "stake_usdc" in self._runtime_overrides
                else profile.stake_usdc
            )
            strat.dynamic_min_mult = self.min_stake_mult
            strat.dynamic_max_mult = self.max_stake_mult
            strat.max_order_usdc = float(
                eff["max_order_usdc"]
                if not profile or "max_order_usdc" in self._runtime_overrides
                else profile.max_order_usdc
            )
            sov = self._strategy_overrides.get(sym, {})
            if "min_ev" in sov:
                strat.min_ev = float(sov["min_ev"])
            if "min_ask" in sov:
                strat.min_ask = float(sov["min_ask"])
            if "max_ask" in sov:
                strat.max_ask = float(sov["max_ask"])
            if "max_spread" in sov:
                strat.max_spread = float(sov["max_spread"])
            if "tick_buffer" in sov:
                strat.tick_buffer = float(sov["tick_buffer"])
            if "tilt_weight" in sov:
                strat.tilt_weight = float(sov["tilt_weight"])
            if "max_vol_shock" in sov:
                strat.max_vol_shock = float(sov["max_vol_shock"])
            if "allow_contrarian" in sov:
                strat.allow_contrarian = bool(sov["allow_contrarian"])
            if "stake_usdc" in sov:
                strat.fixed_stake_usdc = float(sov["stake_usdc"])
            if "max_order_usdc" in sov:
                strat.max_order_usdc = float(sov["max_order_usdc"])

        for sym, engine in self.inplay_engines.items():
            cfg = engine.config
            defaults = self._inplay_config_defaults[sym]
            sov = self._strategy_overrides.get(sym, {})

            def _setting(
                name: str,
                *,
                symbol_overrides: dict[str, Any] = sov,
                config_defaults: dict[str, float | None] = defaults,
            ) -> Any:
                if name in symbol_overrides:
                    return symbol_overrides[name]
                if name in overrides:
                    return overrides[name]
                return config_defaults.get(name)

            cfg.min_ev = float(_setting("min_ev"))
            cfg.min_ask = float(_setting("min_ask"))
            cfg.max_ask = float(_setting("max_ask"))
            max_spread = _setting("max_spread")
            cfg.max_spread = None if max_spread is None else float(max_spread)
            cfg.execution_buffer = float(
                sov.get(
                    "tick_buffer",
                    overrides.get("tick_buffer", defaults["execution_buffer"]),
                )
            )
            stake = float(
                sov.get(
                    "stake_usdc",
                    overrides.get("stake_usdc", self._inplay_base_stake_usdc_by_sym[sym]),
                )
            )
            cfg.snipe_stake_usdc = stake
            cfg.max_snipe_usdc = float(
                sov.get(
                    "max_order_usdc",
                    overrides.get("max_order_usdc", defaults["max_snipe_usdc"]),
                )
            )
            self.inplay_stake_usdc_by_sym[sym] = stake
            self.inplay_maker_configs_by_sym[sym] = maker_tiers_for_symbol(
                sym, stake_usdc=stake
            )
        if self.inplay_symbols:
            self.inplay_maker_configs = self.inplay_maker_configs_by_sym[
                self.inplay_symbols[0]
            ]

        self._apply_extra_runtime_overrides(eff)

    def maybe_reload_runtime_config(self, *, notify: bool = True) -> bool:
        """Hot-reload ``runtime_config.json`` on mtime change with strict bounds validation."""
        defaults = self._ensure_runtime_defaults()
        path = self.runtime_config_path
        if not path.exists():
            if self._runtime_config_mtime_ns == -1:
                return False
            mtime_ns = -1
            cfg = {
                "overrides": {},
                "updated_at": None,
                "updated_by": None,
                "reason": "file removed",
            }
        else:
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                return False
            if mtime_ns == self._runtime_config_mtime_ns:
                return False
            try:
                cfg = load_runtime_config_file(path)
            except Exception as exc:
                self._runtime_config_mtime_ns = mtime_ns
                LOG.warning("忽略无效动态配置 %s: %s", path, exc)
                return False

        raw_ov = cfg.get("overrides") or {}
        try:
            clean_ov = validate_overrides(raw_ov, base_values=defaults)
            clean_sov = validate_strategy_overrides(cfg.get("strategy_overrides"))
            self._validate_runtime_combination(clean_ov, clean_sov)
        except Exception as exc:
            self._runtime_config_mtime_ns = mtime_ns
            LOG.warning("动态配置校验未通过，保持当前参数不变: %s", exc)
            return False

        sov_changed = clean_sov != self._strategy_overrides
        before = self._capture_current_runtime_values()
        eff = dict(defaults)
        eff.update(clean_ov)
        self._runtime_overrides = clean_ov
        self._strategy_overrides = clean_sov
        self._apply_effective_runtime_values(eff)
        after = self._capture_current_runtime_values()

        changes = {
            k: {"old": before.get(k), "new": after.get(k)}
            for k in sorted(after)
            if before.get(k) != after.get(k)
        }
        if sov_changed:
            changes["strategy_overrides"] = {"old": "(previous)", "new": dict(clean_sov)}
        self._runtime_config_mtime_ns = mtime_ns
        self._runtime_updated_at = cfg.get("updated_at")
        self._runtime_reason = cfg.get("reason")
        self._runtime_updated_by = cfg.get("updated_by")

        if changes:
            LOG.info(
                "[%s CONFIG] 动态参数热加载生效 (%s): %s",
                self._log_tag(),
                self._runtime_reason or "-",
                changes,
            )
            append_config_history(
                self.runtime_config_history_path,
                changes=changes,
                reason=self._runtime_reason,
                updated_by=self._runtime_updated_by,
                source="hot_reload",
            )
            if notify and self.notifier.enabled:
                self.notifier.enqueue(
                    format_runtime_config_msg(
                        changes=changes,
                        reason=self._runtime_reason,
                        mode_tag=self._log_tag(),
                    )
                )
        return bool(changes)

    def _record_5m_close_from_1m(self, sym: str, bar: dict[str, Any]) -> None:
        ts = pd.Timestamp(bar["open_time"])
        if ts.minute % 5 == 4:
            end_epoch = int(ts.timestamp()) + 60
            buf = self.bars_5m_close[sym]
            buf[end_epoch] = float(bar["close"])
            if len(buf) > BAR_5M_VOL_BUFFER + 64:
                for old_k in sorted(buf)[:-BAR_5M_VOL_BUFFER]:
                    buf.pop(old_k, None)

    def _vol_7d_5m(
        self,
        sym: str,
        target_epoch: int,
        current_close: float | None = None,
    ) -> float | None:
        buf = self.bars_5m_close.get(sym)
        if not buf:
            return None
        items = [(ep, px) for ep, px in sorted(buf.items()) if ep < target_epoch]
        if current_close is not None and math.isfinite(current_close) and current_close > 0.0:
            items.append((target_epoch, float(current_close)))
        if len(items) < 289:
            return None
        closes = np.array([px for _, px in items[-2017:]], dtype=float)
        r5 = np.diff(np.log(np.maximum(closes, 1e-12)))
        if len(r5) < 288:
            return None
        val = float(np.std(r5, ddof=1))
        return val if math.isfinite(val) and val > 0.0 else None

    async def bootstrap_symbol_klines(
        self,
        http: httpx.AsyncClient,
        sym: str,
        *,
        reason: str = "预热",
    ) -> None:
        """Fetch warmup Spot 1m (+ 7d 5m for PreOpen) + Perp 1m bars for one symbol."""
        now_ms = int(time.time() * 1000)
        binance_sym = SYMBOL_META[sym]["binance"]
        needs_preopen = not self.inplay_only and sym in self.preopen_symbols
        min_1m_rows = MIN_WARMUP_1M_BARS if needs_preopen else 100
        rows: list[list[Any]] = []
        if not needs_preopen:
            # In-play TWAP60 bridge only needs ~66 1m bars; fetch a single 180-bar page.
            resp = await http.get(
                BINANCE_REST,
                params={"symbol": binance_sym, "interval": "1m", "limit": 180},
            )
            resp.raise_for_status()
            rows.extend(resp.json())
        else:
            # Two pages (950 + 1000 = 1950m) -> ~1949 closed bars for 1440m rolling medians
            end_ms = now_ms
            page2_start = end_ms - 1000 * 60_000
            page1_start = page2_start - 950 * 60_000
            for start_q, end_q in ((page1_start, page2_start - 1), (page2_start, end_ms)):
                resp = await http.get(
                    BINANCE_REST,
                    params={
                        "symbol": binance_sym,
                        "interval": "1m",
                        "startTime": start_q,
                        "endTime": end_q,
                        "limit": 1000,
                    },
                )
                resp.raise_for_status()
                rows.extend(resp.json())

        closed_rows = [r for r in rows if int(r[6]) < now_ms]
        forming_rows = [r for r in rows if int(r[6]) >= now_ms]
        df = pd.DataFrame([_kline_row_to_dict(r) for r in closed_rows])
        df = df.drop_duplicates("open_time").sort_values("open_time").tail(BAR_BUFFER_SIZE)
        self.bars[sym] = df.reset_index(drop=True)
        if forming_rows:
            self.partial_bars[sym] = _kline_row_to_dict(forming_rows[-1])
            self.binance_last_ms[sym] = now_ms
        if len(self.bars[sym]) < min_1m_rows:
            raise RuntimeError(
                f"{sym} 初始 1m K 线不足: {len(self.bars[sym])} < {min_1m_rows}"
            )

        if not needs_preopen:
            self.bars_5m_close[sym] = {}
        else:
            # Three tiny 5m pages (~2,100 bars = 7.3d) for exact 7d vol baseline (vol_shock_1h_7d)
            end_ms = now_ms
            step5 = 300_000
            p3_start = end_ms - 1000 * step5
            p2_start = p3_start - 1000 * step5
            p1_start = p2_start - 150 * step5
            rows_5m: list[list[Any]] = []
            for s5, e5 in ((p1_start, p2_start - 1), (p2_start, p3_start - 1), (p3_start, end_ms)):
                resp5 = await http.get(
                    BINANCE_REST,
                    params={
                        "symbol": binance_sym,
                        "interval": "5m",
                        "startTime": s5,
                        "endTime": e5,
                        "limit": 1000,
                    },
                )
                resp5.raise_for_status()
                rows_5m.extend(resp5.json())
            buf5: dict[int, float] = {}
            for r5 in rows_5m:
                if int(r5[6]) < now_ms:
                    end_ep = int(r5[0]) // 1000 + 300
                    buf5[end_ep] = float(r5[4])
            self.bars_5m_close[sym] = {
                k: buf5[k] for k in sorted(buf5)[-BAR_5M_VOL_BUFFER:]
            }

        # Single lightweight REST call for Binance USD-M Perpetual 1m basis warmup
        perp_limit = PERP_BAR_BUFFER_SIZE if needs_preopen else 120
        try:
            resp_p = await http.get(
                BINANCE_FAPI_REST,
                params={
                    "symbol": binance_sym,
                    "interval": "1m",
                    "limit": perp_limit,
                },
            )
            resp_p.raise_for_status()
            prows = resp_p.json()
            p_closed = [r for r in prows if int(r[6]) < now_ms]
            p_forming = [r for r in prows if int(r[6]) >= now_ms]
            pdf = pd.DataFrame([_kline_row_to_dict(r) for r in p_closed])
            pdf = (
                pdf.drop_duplicates("open_time")
                .sort_values("open_time")
                .tail(PERP_BAR_BUFFER_SIZE)
            )
            self.perp_bars[sym] = pdf.reset_index(drop=True)
            if p_forming:
                self.partial_perp_bars[sym] = _kline_row_to_dict(p_forming[-1])
                self.perp_last_ms[sym] = now_ms
        except Exception as exc:
            LOG.warning("%s %s Perp 1m 失败（将优雅降级为 0 基差）: %s", reason, sym, exc)
            self.perp_bars[sym] = pd.DataFrame()

        self._last_backfill_mono[sym] = time.monotonic()
        LOG.info(
            "已%s %s K线: 1m=%d 根 (%s ~ %s) | 5m_7d=%d 根 | perp_1m=%d 根",
            reason,
            sym,
            len(self.bars[sym]),
            self.bars[sym]["open_time"].iloc[0].strftime("%m-%d %H:%M"),
            self.bars[sym]["open_time"].iloc[-1].strftime("%m-%d %H:%M"),
            len(self.bars_5m_close[sym]),
            len(self.perp_bars[sym]),
        )

    async def bootstrap_klines(self, http: httpx.AsyncClient) -> None:
        """Fetch warmup Spot & Perp klines for all symbols."""
        for sym in self.symbols:
            await self.bootstrap_symbol_klines(http, sym, reason="预热")

    async def refresh_recent_klines(self, http: httpx.AsyncClient, sym: str) -> None:
        """Top up latest 1m Spot & Perp bars and auto-heal >10m outages via full REST backfill."""
        binance_sym = SYMBOL_META[sym]["binance"]
        now_ms = int(time.time() * 1000)
        last_closed_ts = pd.to_datetime((now_ms // 60_000 - 1) * 60_000, unit="ms", utc=True)
        min_1m_rows = 100 if self.inplay_only else MIN_WARMUP_1M_BARS
        min_perp_rows = 80 if self.inplay_only else min(360, PERP_BAR_BUFFER_SIZE)

        # If network outage created >8m gap or interior discontinuity, trigger full REST backfill
        now_mono = time.monotonic()
        cooldown_ok = (now_mono - self._last_backfill_mono.get(sym, 0.0)) >= 120.0
        spot_df = self.bars.get(sym)
        if cooldown_ok and _has_kline_gap(
            spot_df,
            expected_last_ts=last_closed_ts - pd.Timedelta(minutes=8),
            min_rows=min_1m_rows,
        ):
            LOG.warning("检测到 %s Spot 1m K线断层或缺失，执行全量 REST 回补...", sym)
            await self.bootstrap_symbol_klines(http, sym, reason="断层回补")
            return

        resp = await http.get(
            BINANCE_REST,
            params={"symbol": binance_sym, "interval": "1m", "limit": 12},
        )
        resp.raise_for_status()
        rows = resp.json()
        closed = [_kline_row_to_dict(r) for r in rows if int(r[6]) < now_ms]
        forming = [_kline_row_to_dict(r) for r in rows if int(r[6]) >= now_ms]
        if closed:
            for cbar in closed:
                self._record_5m_close_from_1m(sym, cbar)
            df = pd.concat([self.bars[sym], pd.DataFrame(closed)], ignore_index=True)
            df = (
                df.drop_duplicates("open_time", keep="last")
                .sort_values("open_time")
                .tail(BAR_BUFFER_SIZE)
            )
            self.bars[sym] = df.reset_index(drop=True)
        if forming:
            self.partial_bars[sym] = forming[-1]
            self.binance_last_ms[sym] = now_ms

        # Re-verify continuity after incremental top-up (catches interior holes)
        if cooldown_ok and _has_kline_gap(
            self.bars.get(sym),
            expected_last_ts=last_closed_ts,
            min_rows=min_1m_rows,
        ):
            LOG.warning("检测到 %s 增量刷新后仍存在 K线断层，执行全量 REST 回补...", sym)
            await self.bootstrap_symbol_klines(http, sym, reason="断层回补")
            return

        perp_df = self.perp_bars.get(sym)
        perp_gapped = _has_kline_gap(
            perp_df,
            expected_last_ts=last_closed_ts - pd.Timedelta(minutes=8),
            min_rows=min_perp_rows,
        )
        if (
            perp_gapped
            or now_ms - self.perp_last_ms.get(sym, 0) > 2500
            or sym not in self.partial_perp_bars
        ):
            try:
                p_limit = (120 if self.inplay_only else PERP_BAR_BUFFER_SIZE) if perp_gapped else 12
                resp_p = await http.get(
                    BINANCE_FAPI_REST,
                    params={"symbol": binance_sym, "interval": "1m", "limit": p_limit},
                )
                resp_p.raise_for_status()
                prows = resp_p.json()
                pclosed = [_kline_row_to_dict(r) for r in prows if int(r[6]) < now_ms]
                pforming = [_kline_row_to_dict(r) for r in prows if int(r[6]) >= now_ms]
                if pclosed:
                    prev_p = (
                        pd.DataFrame()
                        if perp_gapped
                        else self.perp_bars.get(sym, pd.DataFrame())
                    )
                    pdf = pd.concat([prev_p, pd.DataFrame(pclosed)], ignore_index=True)
                    pdf = (
                        pdf.drop_duplicates("open_time", keep="last")
                        .sort_values("open_time")
                        .tail(PERP_BAR_BUFFER_SIZE)
                    )
                    self.perp_bars[sym] = pdf.reset_index(drop=True)
                if pforming:
                    self.partial_perp_bars[sym] = pforming[-1]
                    self.perp_last_ms[sym] = now_ms
                if perp_gapped:
                    LOG.info("已回补 %s Perp 1m K线 (%d 根)", sym, len(self.perp_bars[sym]))
            except Exception as exc:
                LOG.debug("刷新 %s Perp 1m 失败: %s", sym, exc)

    async def binance_ws_loop(self) -> None:
        k_streams = [SYMBOL_META[s]["stream"] for s in self.symbols]
        b_streams = [SYMBOL_META[s]["book_stream"] for s in self.symbols]
        streams = "/".join(k_streams + b_streams)
        url = f"{BINANCE_WS}?streams={streams}"
        kline_to_sym = {SYMBOL_META[s]["stream"]: s for s in self.symbols}
        book_to_sym = {SYMBOL_META[s]["book_stream"]: s for s in self.symbols}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    url, open_timeout=10, ping_interval=20, ping_timeout=15
                ) as ws:
                    LOG.info("Binance Spot kline_1m+bookTicker WS 已连接 (%s)", streams)
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except TimeoutError:
                            continue
                        msg = json.loads(raw)
                        stream_name = msg.get("stream", "")
                        data = msg.get("data", {})
                        now_ms = int(time.time() * 1000)

                        bsym = book_to_sym.get(stream_name)
                        if bsym is not None:
                            bid = float(data.get("b", 0.0))
                            ask = float(data.get("a", 0.0))
                            bid_qty = float(data.get("B", 0.0))
                            ask_qty = float(data.get("A", 0.0))
                            if bid > 0.0 and ask > 0.0:
                                self.spot_book_mid[bsym] = PricePoint(
                                    0.5 * (bid + ask), now_ms, now_ms
                                )
                                self.spot_ofi[bsym].update(bid, bid_qty, ask, ask_qty, now_ms)
                                self._signal_inplay_wakeup()
                            continue

                        sym = kline_to_sym.get(stream_name)
                        k = data.get("k") if isinstance(data, dict) else None
                        if not sym or not k:
                            continue
                        self.binance_last_ms[sym] = now_ms
                        bar = {
                            "open_time": pd.to_datetime(int(k["t"]), unit="ms", utc=True),
                            "open": float(k["o"]),
                            "high": float(k["h"]),
                            "low": float(k["l"]),
                            "close": float(k["c"]),
                            "volume": float(k["v"]),
                            "close_time": pd.to_datetime(int(k["T"]), unit="ms", utc=True),
                            "quote_volume": float(k["q"]),
                            "trades": int(k["n"]),
                            "taker_buy_base": float(k["V"]),
                            "taker_buy_quote": float(k["Q"]),
                        }
                        if bool(k.get("x")):
                            self._record_5m_close_from_1m(sym, bar)
                            df = pd.concat([self.bars[sym], pd.DataFrame([bar])], ignore_index=True)
                            df = (
                                df.drop_duplicates("open_time", keep="last")
                                .sort_values("open_time")
                                .tail(BAR_BUFFER_SIZE)
                            )
                            self.bars[sym] = df.reset_index(drop=True)
                        else:
                            self.partial_bars[sym] = bar
                        self._signal_inplay_wakeup()
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("Binance Spot WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    async def binance_perp_kline_ws_loop(self) -> None:
        """Dedicated Binance USD-M Futures kline_1m WS (/market/stream, isolated from book)."""
        k_streams = [SYMBOL_META[s]["stream"] for s in self.symbols]
        streams = "/".join(k_streams)
        url = f"{BINANCE_FAPI_MARKET_WS}?streams={streams}"
        kline_to_sym = {SYMBOL_META[s]["stream"]: s for s in self.symbols}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    url, open_timeout=10, ping_interval=20, ping_timeout=15
                ) as ws:
                    LOG.info("Binance Perp kline_1m 独立 WS 已连接 (/market/stream: %s)", streams)
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except TimeoutError:
                            continue
                        msg = json.loads(raw)
                        stream_name = msg.get("stream", "")
                        data = msg.get("data", {})
                        sym = kline_to_sym.get(stream_name)
                        k = data.get("k") if isinstance(data, dict) else None
                        if not sym or not k:
                            continue
                        now_ms = int(time.time() * 1000)
                        self.perp_last_ms[sym] = now_ms
                        bar = {
                            "open_time": pd.to_datetime(int(k["t"]), unit="ms", utc=True),
                            "open": float(k["o"]),
                            "high": float(k["h"]),
                            "low": float(k["l"]),
                            "close": float(k["c"]),
                            "volume": float(k["v"]),
                            "close_time": pd.to_datetime(int(k["T"]), unit="ms", utc=True),
                            "quote_volume": float(k["q"]),
                            "trades": int(k["n"]),
                            "taker_buy_base": float(k["V"]),
                            "taker_buy_quote": float(k["Q"]),
                        }
                        if bool(k.get("x")):
                            prev_p = self.perp_bars.get(sym, pd.DataFrame())
                            pdf = pd.concat([prev_p, pd.DataFrame([bar])], ignore_index=True)
                            pdf = (
                                pdf.drop_duplicates("open_time", keep="last")
                                .sort_values("open_time")
                                .tail(PERP_BAR_BUFFER_SIZE)
                            )
                            self.perp_bars[sym] = pdf.reset_index(drop=True)
                        else:
                            self.partial_perp_bars[sym] = bar
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("Binance Perp kline_1m WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    async def binance_perp_book_ws_loop(self) -> None:
        """Dedicated Binance USD-M Futures bookTicker WS (/public/stream, isolated from klines)."""
        b_streams = [SYMBOL_META[s]["book_stream"] for s in self.symbols]
        streams = "/".join(b_streams)
        url = f"{BINANCE_FAPI_PUBLIC_WS}?streams={streams}"
        book_to_sym = {SYMBOL_META[s]["book_stream"]: s for s in self.symbols}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    url, open_timeout=10, ping_interval=20, ping_timeout=15
                ) as ws:
                    LOG.info("Binance Perp bookTicker 独立 WS 已连接 (%s)", streams)
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except TimeoutError:
                            continue
                        msg = json.loads(raw)
                        stream_name = msg.get("stream", "")
                        data = msg.get("data", {})
                        bsym = book_to_sym.get(stream_name)
                        if bsym is None:
                            continue
                        bid = float(data.get("b", 0.0))
                        ask = float(data.get("a", 0.0))
                        bid_qty = float(data.get("B", 0.0))
                        ask_qty = float(data.get("A", 0.0))
                        if bid > 0.0 and ask > 0.0:
                            now_ms = int(time.time() * 1000)
                            ev_ms = int(data.get("E", now_ms))
                            self.perp_book_mid[bsym] = PricePoint(
                                0.5 * (bid + ask), ev_ms, now_ms
                            )
                            self.perp_ofi[bsym].update(bid, bid_qty, ask, ask_qty, now_ms)
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("Binance Perp bookTicker WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    async def rtds_ws_loop(self) -> None:
        subs = [
            {"topic": CHAINLINK_TOPIC, "type": "*"},
            {"topic": TWAP60_TOPIC, "type": "update"},
        ]
        sub_msg = json.dumps({"action": "subscribe", "subscriptions": subs})
        cl_to_sym = {SYMBOL_META[s]["chainlink"]: s for s in self.symbols}

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    RTDS_WS, open_timeout=10, ping_interval=None, max_queue=256
                ) as ws:
                    await ws.send(sub_msg)
                    LOG.info("Polymarket RTDS (Chainlink + TWAP60) WS 已连接")
                    last_ping = time.monotonic()
                    last_data = time.monotonic()
                    while not self._stop_event.is_set():
                        now_mono = time.monotonic()
                        if now_mono - last_data >= 25.0:
                            LOG.warning("RTDS WS 25s 无有效 Chainlink/TWAP60 推送，主动重连")
                            break
                        if now_mono - last_ping >= 10.0:
                            await ws.send("PING")
                            last_ping = now_mono
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except TimeoutError:
                            continue
                        if not isinstance(raw, str) or raw == "PONG":
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        topic = msg.get("topic")
                        payload = msg.get("payload")
                        if not isinstance(payload, dict):
                            continue
                        cl_sym = str(payload.get("symbol", "")).strip().lower()
                        sym = cl_to_sym.get(cl_sym)
                        if not sym:
                            continue
                        recv_ms = int(time.time() * 1000)
                        feed_ms = int(payload.get("timestamp", recv_ms))
                        feed_sec = int(round(feed_ms / 1000.0))
                        if topic == CHAINLINK_TOPIC:
                            val = float(payload.get("value", 0.0))
                            if math.isfinite(val) and val > 0.0:
                                self.chainlink_spot[sym] = PricePoint(val, feed_ms, recv_ms)
                                last_data = time.monotonic()
                                # Update Binance-Spot minus Chainlink-USD basis EMA (alpha=0.08)
                                sp_m = self.spot_book_mid.get(sym)
                                sp_px = (
                                    sp_m.value
                                    if sp_m is not None and (recv_ms - sp_m.recv_ms) <= 3000
                                    else (
                                        float(self.partial_bars[sym]["close"])
                                        if sym in self.partial_bars
                                        else None
                                    )
                                )
                                if sp_px is not None and sp_px > 0.0:
                                    raw_basis = sp_px - val
                                    prev_b = self.spot_cl_basis_ema.get(sym)
                                    self.spot_cl_basis_ema[sym] = (
                                        raw_basis
                                        if prev_b is None
                                        else (0.92 * prev_b + 0.08 * raw_basis)
                                    )
                                # Accumulate 1s Chainlink samples during the final-60s TWAP window
                                cur_ep = (feed_sec // 300) * 300
                                if cur_ep + 240 <= feed_sec < cur_ep + 300:
                                    self.cl_twap_1s.setdefault((sym, cur_ep), {})[feed_sec] = val
                                self._signal_inplay_wakeup()
                        elif topic == TWAP60_TOPIC and int(payload.get("window_s", 0)) == 60:
                            val = _parse_e18(str(payload.get("full_accuracy_value", "")))
                            if val is not None and math.isfinite(val) and val > 0.0:
                                self.chainlink_twap60[sym] = PricePoint(val, feed_ms, recv_ms)
                                last_data = time.monotonic()
                                # Lock exact 5m boundary open_ref from Chainlink TWAP60 (err <= 1s)
                                nearest_ep = int(round(feed_sec / 300.0)) * 300
                                err_s = abs(feed_sec - nearest_ep)
                                if err_s <= 3:
                                    ref_key = (sym, nearest_ep)
                                    if err_s <= self._cl_open_ref_err.get(ref_key, 999):
                                        self.cl_open_ref[ref_key] = (val, err_s <= 1)
                                        self._cl_open_ref_err[ref_key] = err_s
                                else:
                                    cur_ep = (feed_sec // 300) * 300
                                    if (sym, cur_ep) not in self.cl_open_ref:
                                        # Mid-window startup: mark unreliable so engine skips safely
                                        self.cl_open_ref[(sym, cur_ep)] = (val, False)
                                self._signal_inplay_wakeup()
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("RTDS WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    def _active_tokens(self) -> set[str]:
        """Subscribe CLOB WS to cur_epoch (inplay_only), both (hybrid), or next_epoch (preopen)."""
        cur_epoch = (int(time.time()) // 300) * 300
        next_epoch = cur_epoch + 300
        if self.inplay_only:
            epochs: tuple[int, ...] = (cur_epoch,)
        elif self.enable_inplay_shadow:
            epochs = (cur_epoch, next_epoch)
        else:
            epochs = (next_epoch,)
        target_syms = self.inplay_symbols if self.inplay_only else self.symbols
        tokens: set[str] = set()
        for ep in epochs:
            for sym in target_syms:
                meta = self.markets.get((sym, ep))
                if meta is not None:
                    tokens.add(meta.up_token)
                    tokens.add(meta.down_token)
        return tokens

    async def clob_ws_loop(self) -> None:
        while not self._stop_event.is_set():
            tokens = sorted(self._active_tokens())
            if not tokens:
                await asyncio.sleep(1.0)
                continue
            sub_set = set(tokens)
            self._subscribed_tokens = sub_set
            self.clob_tokens_changed.clear()
            sub = json.dumps({"type": "market", "assets_ids": tokens, "initial_dump": True})
            try:
                async with websockets.connect(
                    CLOB_WS,
                    open_timeout=10,
                    ping_interval=15,
                    ping_timeout=15,
                    compression=None,
                    max_queue=4096,
                    max_size=4 * 1024 * 1024,
                ) as ws:
                    await ws.send(sub)
                    LOG.info("Polymarket CLOB WS 已连接 (%d tokens)", len(tokens))

                    async def _keepalive_and_watch() -> None:
                        last_ping = time.monotonic()
                        while (
                            not self._stop_event.is_set()
                            and not self.clob_tokens_changed.is_set()
                        ):
                            now_m = time.monotonic()
                            if now_m - last_ping >= 10.0:
                                await ws.send("PING")
                                last_ping = now_m
                            try:
                                await asyncio.wait_for(self.clob_tokens_changed.wait(), timeout=0.5)
                            except TimeoutError:
                                continue
                        await ws.close()

                    watcher = asyncio.create_task(_keepalive_and_watch())
                    try:
                        async for raw in ws:
                            if self._stop_event.is_set() or self.clob_tokens_changed.is_set():
                                break
                            now_ms = int(time.time() * 1000)
                            self.clob_alive_ms = now_ms
                            if not isinstance(raw, str) or raw == "PONG":
                                continue
                            try:
                                payload = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            events = payload if isinstance(payload, list) else [payload]
                            book_updated = False
                            for ev in events:
                                if not isinstance(ev, dict):
                                    continue
                                etype = ev.get("event_type")
                                if etype == "book":
                                    aid = str(ev.get("asset_id", ""))
                                    if aid and aid in sub_set:
                                        self.books.setdefault(aid, LiveBook()).apply_snapshot(
                                            ev.get("bids", []),
                                            ev.get("asks", []),
                                            now_ms,
                                        )
                                        book_updated = True
                                elif etype == "price_change":
                                    for ch in ev.get("price_changes", []):
                                        aid = str(ch.get("asset_id", ""))
                                        if not aid or aid not in sub_set or aid not in self.books:
                                            continue
                                        side = str(ch.get("side", ""))
                                        px = float(ch.get("price", 0.0))
                                        sz = float(ch.get("size", 0.0))
                                        if side and px > 0.0:
                                            self.books[aid].apply_delta(side, px, sz, now_ms)
                                            book_updated = True
                            if book_updated:
                                self._signal_inplay_wakeup()
                    finally:
                        watcher.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await watcher
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set() and not self.clob_tokens_changed.is_set():
                    LOG.warning("CLOB WS 断开重连: %s", exc)
                    await asyncio.sleep(1.5)

    async def fetch_market_meta(
        self,
        http: httpx.AsyncClient,
        sym: str,
        epoch: int,
    ) -> MarketMeta | None:
        key = (sym, epoch)
        if key in self.markets:
            return self.markets[key]
        prefix = SYMBOL_META[sym]["slug_prefix"]
        slug = f"{prefix}-{epoch}"
        try:
            resp = await http.get(GAMMA_MARKET_URL.format(slug=slug))
            if resp.status_code != 200:
                return None
            d = resp.json()
        except Exception as exc:
            LOG.debug("读取市场 %s 失败: %s", slug, exc)
            return None

        if d.get("closed") is True or d.get("acceptingOrders") is False:
            return None
        try:
            outcomes = (
                json.loads(d["outcomes"]) if isinstance(d["outcomes"], str) else d["outcomes"]
            )
            token_ids = (
                json.loads(d["clobTokenIds"])
                if isinstance(d["clobTokenIds"], str)
                else d["clobTokenIds"]
            )
            if outcomes != ["Up", "Down"] or len(token_ids) != 2:
                return None
            fee_sched = d.get("feeSchedule") or {}
            fee_rate = float(fee_sched.get("rate", SYMBOL_META[sym]["default_fee"]))
            min_shares = float(d.get("orderMinSize") or 5.0)
            tick_size = float(d.get("orderPriceMinTickSize") or 0.01)
            meta = MarketMeta(
                symbol=sym,
                slug=slug,
                start_epoch=epoch,
                end_epoch=epoch + 300,
                condition_id=str(d["conditionId"]),
                up_token=str(token_ids[0]),
                down_token=str(token_ids[1]),
                fee_rate=fee_rate,
                min_shares=min_shares,
                tick_size=tick_size,
            )
        except Exception as exc:
            LOG.warning("解析市场元数据异常 %s: %s", slug, exc)
            return None

        self.markets[key] = meta
        new_tokens = self._active_tokens()
        if not new_tokens.issubset(self._subscribed_tokens):
            self.clob_tokens_changed.set()
        LOG.info(
            "发现市场 %s (fee=%.2f%%, min_shares=%.1f)",
            slug,
            fee_rate * 100.0,
            min_shares,
        )
        return meta

    async def market_discovery_loop(self, http: httpx.AsyncClient) -> None:
        while not self._stop_event.is_set():
            now = int(time.time())
            cur_epoch = (now // 300) * 300
            epochs = (
                (cur_epoch, cur_epoch + 300, cur_epoch + 600)
                if self.enable_inplay_shadow
                else (cur_epoch + 300, cur_epoch + 600)
            )
            disc_syms = self.inplay_symbols if self.inplay_only else self.symbols
            for epoch in epochs:
                for sym in disc_syms:
                    if (sym, epoch) not in self.markets:
                        await self.fetch_market_meta(http, sym, epoch)
            active = self._active_tokens()
            if active and active != self._subscribed_tokens:
                self.clob_tokens_changed.set()
            # Prune expired metadata & books promptly to keep memory/lookup lean
            stale = [k for k, m in self.markets.items() if m.end_epoch < now - 300]
            for k in stale:
                old = self.markets.pop(k)
                self.books.pop(old.up_token, None)
                self.books.pop(old.down_token, None)
            cutoff_ep = cur_epoch - 900
            for k in [k for k in self.cl_open_ref if k[1] < cutoff_ep]:
                self.cl_open_ref.pop(k, None)
                self._cl_open_ref_err.pop(k, None)
            for k in [k for k in self.cl_twap_1s if k[1] < cutoff_ep]:
                self.cl_twap_1s.pop(k, None)
            for k in [k for k in self._inplay_bar_cache if k[1] < cutoff_ep]:
                self._inplay_bar_cache.pop(k, None)
            for k in [k for k in self._inplay_last_watch_mono if k[1] < cutoff_ep]:
                self._inplay_last_watch_mono.pop(k, None)
            await asyncio.sleep(5.0)

    async def _fetch_book_rest(self, http: httpx.AsyncClient, token_id: str) -> LiveBook | None:
        try:
            resp = await http.get(CLOB_BOOK_URL, params={"token_id": token_id})
            resp.raise_for_status()
            d = resp.json()
            book = LiveBook()
            book.apply_snapshot(d.get("bids", []), d.get("asks", []), int(time.time() * 1000))
            self.books[token_id] = book
            return book
        except Exception as exc:
            LOG.warning("REST 拉取订单簿失败 token=%s: %s", token_id[:12], exc)
            return None

    async def _get_fresh_books(
        self,
        http: httpx.AsyncClient,
        meta: MarketMeta,
        *,
        max_age_ms: int = 2500,
    ) -> tuple[LiveBook | None, LiveBook | None]:
        now_ms = int(time.time() * 1000)
        up = self.books.get(meta.up_token)
        dn = self.books.get(meta.down_token)
        need_up = (
            up is None or not up.asks or not up.bids or (now_ms - up.updated_ms) > max_age_ms
        )
        need_dn = (
            dn is None or not dn.asks or not dn.bids or (now_ms - dn.updated_ms) > max_age_ms
        )
        tasks = []
        if need_up:
            tasks.append(("up", self._fetch_book_rest(http, meta.up_token)))
        if need_dn:
            tasks.append(("dn", self._fetch_book_rest(http, meta.down_token)))
        if tasks:
            results = await asyncio.gather(*(t[1] for t in tasks))
            for (which, _), res in zip(tasks, results, strict=True):
                if which == "up" and res is not None:
                    up = res
                elif which == "dn" and res is not None:
                    dn = res
        return up, dn

    def _log_tag(self) -> str:
        return "PAPER"

    def _available_cash(self) -> float:
        return self.virtual_cash

    def _can_submit_new_order(self, side: str | None = None) -> tuple[bool, str | None]:
        _ = side
        return True, None

    def _cash_block_reason(self, meta: MarketMeta, decision: PreOpenDecision) -> str | None:
        """Return a human-readable reason if available cash cannot execute this signal."""
        _ = (meta, decision)
        return None

    def _shadow_block_reason(
        self, sym: str, meta: MarketMeta, decision: PreOpenDecision
    ) -> str | None:
        """Return reason to capture a confirmed signal as SHADOW instead of live TRADE."""
        if getattr(self, "live_mode", False) and not self.accepting_new:
            return "动态配置暂停实盘新开仓(accepting_new=false)"
        if sym not in self.enabled_symbols:
            return f"标的已禁用({sym})"
        can_submit, block_reason = self._can_submit_new_order(
            side=getattr(decision, "side", None)
        )
        if not can_submit:
            return block_reason or "风控暂停开仓"
        return self._cash_block_reason(meta, decision)

    def _btc_prior_for_epoch(self, target_epoch: int, now_ms: int) -> float | None:
        """Read fresh live BTC CLOB effective prior for ETH cross-asset opposition damping."""
        btc_meta = self.markets.get(("BTC", target_epoch))
        if btc_meta is None:
            return None
        btc_up = self.books.get(btc_meta.up_token)
        btc_dn = self.books.get(btc_meta.down_token)
        if btc_up is None or not btc_up.bids or not btc_up.asks:
            return None
        if (now_ms - btc_up.updated_ms) > 5000:
            return None
        prior, _ = _effective_prior_up(btc_up, btc_dn, min_notional=self.dust_min_notional)
        return prior

    def _record_candidate_scan(
        self,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
        payload: dict[str, Any],
        stage: str,
    ) -> None:
        """Persist every candidate scan with the exact decision inputs and versions."""
        record = {
            "schema_version": 1,
            "recorded_at": _utc_iso(),
            "scan_id": f"{meta.slug}:{payload['scan_count']}",
            "stage": stage,
            "slug": meta.slug,
            "symbol": meta.symbol,
            "start_epoch": meta.start_epoch,
            "end_epoch": meta.end_epoch,
            "secs_before_open": payload["secs_before_open"],
            "side": decision.side,
            "p_prior": payload.get("p_prior"),
            "p_up_raw": payload.get("raw_p_up"),
            "p_up_model": payload.get("calibrated_p_up"),
            "p_side_model": decision.p_model,
            "alpha_tilt_raw": payload.get("raw_tilt"),
            "alpha_tilt_decision": payload.get("decision_alpha_tilt"),
            "up_bid": payload.get("up_bid"),
            "up_ask": payload.get("up_ask"),
            "down_bid": payload.get("down_bid"),
            "down_ask": payload.get("down_ask"),
            "ask_price": decision.ask,
            "avg_fill_price": decision.fill.avg_price,
            "limit_price": decision.fill.limit_price,
            "shares": decision.fill.shares,
            "stake_usdc": decision.fill.amount_usdc,
            "expected_ev": decision.fill.expected_ev,
            "fee_rate": meta.fee_rate,
            "min_ev": payload.get("min_ev"),
            "tick_buffer": payload.get("tick_buffer"),
            "model_version": payload.get("model_version"),
            "model_train_end": payload.get("model_train_end"),
            "calibration_version": payload.get("calibration_version"),
            "runtime_updated_at": self._runtime_updated_at,
            "shadow_reason": payload.get("shadow_reason"),
            "live_execution": payload.get("live_execution"),
            "payload": payload,
        }
        _append_jsonl(self.candidates_path, record)

    def _schedule_markout_capture(
        self,
        http: httpx.AsyncClient,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
        payload: dict[str, Any],
    ) -> None:
        task = asyncio.create_task(
            self._capture_markouts(http, meta=meta, decision=decision, payload=payload),
            name=f"markout:{meta.slug}",
        )
        self._markout_tasks.add(task)
        task.add_done_callback(self._markout_tasks.discard)
        task.add_done_callback(self._log_task_crash)

    async def _capture_markouts(
        self,
        http: httpx.AsyncClient,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
        payload: dict[str, Any],
    ) -> None:
        """Capture public CLOB marks after both fills and non-fills without blocking scans."""
        started = time.monotonic()
        for horizon in (1.0, 5.0):
            await asyncio.sleep(max(0.0, horizon - (time.monotonic() - started)))
            now_ms = int(time.time() * 1000)
            record: dict[str, Any] = {
                "schema_version": 1,
                "recorded_at": _utc_iso(),
                "slug": meta.slug,
                "symbol": meta.symbol,
                "side": decision.side,
                "horizon_secs": int(horizon),
                "reference_ask": decision.ask,
                "reference_limit": decision.fill.limit_price,
                "expected_ev": decision.fill.expected_ev,
                "live_execution": payload.get("live_execution"),
            }
            try:
                up_book, dn_book = await self._get_fresh_books(
                    http, meta, max_age_ms=1500
                )
                selected = up_book if decision.side == "YES" else dn_book
                if selected is None:
                    record["status"] = "book_unavailable"
                else:
                    bid = selected.best_bid()
                    ask = selected.best_ask()
                    mid = 0.5 * (bid + ask) if bid is not None and ask is not None else None
                    record.update(
                        {
                            "status": "ok" if mid is not None else "quote_incomplete",
                            "book_age_ms": max(0, now_ms - selected.updated_ms),
                            "bid": bid,
                            "ask": ask,
                            "mid": mid,
                            "side_mid_markout_px": (
                                round(mid - decision.ask, 6) if mid is not None else None
                            ),
                            "bids_top5": [
                                [lv.price, lv.size] for lv in selected.bid_levels(5)
                            ],
                            "asks_top5": [
                                [lv.price, lv.size] for lv in selected.ask_levels(5)
                            ],
                        }
                    )
            except Exception as exc:
                record.update({"status": "capture_error", "error": str(exc)})
            _append_jsonl(self.markouts_path, record)

    async def _on_confirmed_decision(
        self,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
        row: dict[str, Any],
        payload: dict[str, Any],
        scans: int,
    ) -> None:
        """Hook invoked after a decision is confirmed; overridden by live trader."""
        _ = (meta, decision, row, payload, scans)

    async def _on_settled_trade(
        self,
        *,
        item: dict[str, Any],
        up_won: bool,
        is_win: bool,
        pnl_usdc: float,
    ) -> float | None:
        """Hook invoked on settled trades; returning a float overrides recorded paper pnl."""
        _ = (item, up_won, is_win, pnl_usdc)
        return None

    def _extra_status_fields(self) -> dict[str, Any]:
        return {}

    def _notify_collateral_usdc(self) -> float | None:
        return None

    def _notify_trade_cum_stats(self, sym: str) -> tuple[float, int, int]:
        st_sym = (self.store.summary().get("by_symbol") or {}).get(sym) or {}
        t_settled = int(st_sym.get("trades_settled") or 0)
        w_cnt = int(st_sym.get("wins") or 0)
        raw_pnl = st_sym.get("total_pnl_usdc")
        cum_pnl = float(raw_pnl) if raw_pnl is not None else 0.0
        return cum_pnl, w_cnt, max(0, t_settled - w_cnt)

    def _startup_telegram_text(self) -> str:
        if self.inplay_only:
            return f"👻🚀 影子启动 · {','.join(self.inplay_symbols)}"
        return f"{telegram_mode_label(self._log_tag())}🚀 启动 · {','.join(self.symbols)}"

    def _extra_background_tasks(self, http: httpx.AsyncClient) -> list[asyncio.Task[Any]]:
        _ = http
        return []

    @staticmethod
    def _log_task_crash(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            LOG.error("后台任务 %s 异常退出: %r", task.get_name(), exc, exc_info=exc)

    async def run(self) -> dict[str, Any]:
        self.maybe_reload_runtime_config(notify=False)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop_event.set)
            except NotImplementedError:
                pass

        headers = {"User-Agent": "preopen-alpha-paper/1.0"}
        summary: dict[str, Any] = self.store.summary()
        while not self._stop_event.is_set():
            async with httpx.AsyncClient(timeout=8.0, headers=headers) as http:
                try:
                    await self.bootstrap_klines(http)
                except (httpx.HTTPError, OSError) as exc:
                    LOG.warning(
                        "启动预热连接失败（可能代理/VPN未就绪）: %s | 15s后重建连接重试...",
                        exc,
                    )
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=15.0)
                    except TimeoutError:
                        continue
                    break
                summary = await self._run_with_client(http)
                break

        report = {
            "finished_at": _utc_iso(),
            "started_at": _utc_iso(self.started_at),
            "elapsed_hours": round((time.time() - self.started_at) / 3600.0, 3),
            "summary": summary,
        }
        _atomic_write_json(self.data_dir / "summary_report.json", report)
        self.store.close()
        return report

    async def _run_with_client(self, http: httpx.AsyncClient) -> dict[str, Any]:
        tasks = [
            asyncio.create_task(self.binance_ws_loop(), name="binance_ws"),
            asyncio.create_task(
                self.binance_perp_kline_ws_loop(), name="binance_perp_kline_ws"
            ),
            asyncio.create_task(
                self.binance_perp_book_ws_loop(), name="binance_perp_book_ws"
            ),
            asyncio.create_task(self.rtds_ws_loop(), name="rtds_ws"),
            asyncio.create_task(self.market_discovery_loop(http), name="market_discovery"),
            asyncio.create_task(self.clob_ws_loop(), name="clob_ws"),
            asyncio.create_task(self.settlement_loop(http), name="settlement"),
            asyncio.create_task(self.status_loop(), name="status"),
        ]
        if not self.inplay_only:
            tasks.append(asyncio.create_task(self.decision_loop(http), name="decision"))
        if self.enable_inplay_shadow:
            tasks.append(
                asyncio.create_task(self.inplay_shadow_loop(http), name="inplay_shadow")
            )
        if self.notifier.enabled:
            tasks.append(
                asyncio.create_task(
                    self.notifier.worker_loop(http, self._stop_event),
                    name="telegram_notifier",
                )
            )
            if self.tg_bot is not None and self.tg_bot.enabled:
                tasks.append(
                    asyncio.create_task(
                        self.tg_bot.run_loop(http, self._stop_event),
                        name="telegram_commands",
                    )
                )
            if not self.telegram_quiet_shadow or not self.inplay_only:
                self.notifier.enqueue(self._startup_telegram_text())
        tasks.extend(self._extra_background_tasks(http))
        for task in tasks:
            task.add_done_callback(self._log_task_crash)
        await self._stop_event.wait()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        markout_tasks = list(self._markout_tasks)
        for task in markout_tasks:
            task.cancel()
        if markout_tasks:
            await asyncio.gather(*markout_tasks, return_exceptions=True)

        summary = self.store.summary()
        if self.notifier.enabled and (not self.telegram_quiet_shadow or not self.inplay_only):
            ip = summary.get("inplay_shadow") or {}
            mb = ip.get("module_b") or {}
            mb_pnl = float(mb.get("total_pnl") or 0.0)
            if self.inplay_only:
                await self.notifier.send_once(
                    http,
                    f"👻🏁 影子停止 · ⚡ {mb.get('triggered', 0)}笔 {mb_pnl:+.2f}u",
                )
            else:
                po_pnl = sum(
                    float(st.get("total_pnl_usdc") or 0.0)
                    for st in (summary.get("by_symbol") or {}).values()
                )
                po_tr = sum(
                    int(st.get("trades_settled") or 0)
                    for st in (summary.get("by_symbol") or {}).values()
                )
                await self.notifier.send_once(
                    http,
                    f"🏁 {telegram_mode_label(self._log_tag())}停止 · {po_tr}笔 {po_pnl:+.2f}u",
                )
        return summary
