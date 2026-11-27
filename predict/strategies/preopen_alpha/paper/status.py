"""Status snapshot construction and heartbeat loop (mixin)."""

from __future__ import annotations

import asyncio
import math
import os
import time
from typing import Any

import numpy as np

from ....core.util import atomic_write_json as _atomic_write_json
from ..events import macro_event_status
from ..notify import format_inplay_shadow_digest_msg, format_status_card
from ..profiles import SERVICE_VARIANT
from .constants import _utc_iso


class StatusMixin:
    def _models_summary(self) -> dict[str, Any]:
        return {
            sym: {
                "version": m.get("version"),
                "n_features": len(m.get("features", ())),
                "perp_enabled": m.get("perp_enabled"),
                "cross_enabled": bool(m.get("cross_enabled", False)),
                "feature_centered": bool(m.get("feature_centered", False)),
                "calibration": (
                    {
                        "version": (m.get("probability_calibrator") or {}).get("version"),
                        "samples": (m.get("probability_calibrator") or {}).get("n_samples"),
                        "enabled": bool(m.get("probability_calibrator")),
                    }
                ),
                "train_start": m.get("train_start"),
                "train_end": m.get("train_end"),
                "train_days": m.get("train_days"),
                "half_life_days": m.get("half_life_days"),
                "train_rows": m.get("train_rows"),
                "n_eff": m.get("n_eff"),
                "l2": m.get("l2"),
                "cont_alpha": m.get("cont_alpha"),
                "vol_shock_tau": m.get("vol_shock_tau"),
                "vol_shock_gamma": m.get("vol_shock_gamma"),
                "jump_15m_tau": m.get("jump_15m_tau"),
                "jump_15m_gamma": m.get("jump_15m_gamma"),
                "macro_shock_mult": m.get("macro_shock_mult"),
            }
            for sym, m in self.models.items()
        }

    def _strategy_configs_summary(self) -> dict[str, Any]:
        configs: dict[str, Any] = {}
        for sym in self.symbols:
            if sym not in self.strategies or sym not in self.models:
                continue
            profile = self.strategy_profiles.get(sym)
            sid = self._strategy_id_for_symbol(sym)
            strat = self.strategies[sym]
            m = self.models[sym]
            cal = m.get("probability_calibrator") or {}
            inst_ev = (
                float(self._runtime_overrides["instant_ev"])
                if "instant_ev" in self._runtime_overrides
                else (profile.instant_ev if profile else self.instant_ev)
            )
            configs[sid] = {
                "strategy_id": sid,
                "symbol": sym,
                "kind": profile.kind if profile else "preopen-alpha",
                "interval_mins": profile.interval_mins if profile else 5,
                "enabled": sym in self.enabled_symbols,
                "sizing_mode": strat.sizing_mode,
                "stake_usdc": strat.fixed_stake_usdc,
                "max_order_usdc": strat.max_order_usdc,
                "min_ev": strat.min_ev,
                "min_ask": strat.min_ask,
                "max_ask": strat.max_ask,
                "tilt_weight": strat.tilt_weight,
                "allow_contrarian": strat.allow_contrarian,
                "instant_ev": inst_ev,
                "fee_rate": strat.fee_rate,
                "model_version": m.get("version"),
                "model_train_end": m.get("train_end"),
                "calibration_enabled": bool(cal),
            }
        return configs

    def build_status_snapshot(self, now: float | None = None) -> dict[str, Any]:
        if now is None:
            now = time.time()
        now_ms = int(now * 1000)
        cur_epoch = (int(now) // 300) * 300
        feeds: dict[str, Any] = {
            "clob_age_ms": (now_ms - self.clob_alive_ms) if self.clob_alive_ms else None,
            "books_cached": len(self.books),
        }
        for sym in self.symbols:
            b_ms = self.binance_last_ms.get(sym, 0)
            p_ms = self.perp_last_ms.get(sym, 0)
            sp_m = self.spot_book_mid.get(sym)
            pp_m = self.perp_book_mid.get(sym)
            live_bps = (
                round(10000.0 * math.log(pp_m.value / sp_m.value), 3)
                if sp_m and pp_m and sp_m.value > 0.0 and pp_m.value > 0.0
                else None
            )
            cl = self.chainlink_spot.get(sym)
            tw = self.chainlink_twap60.get(sym)
            sp_ofi = self.spot_ofi[sym].snapshot(now_ms)
            pp_ofi = self.perp_ofi[sym].snapshot(now_ms)
            ref_pair = self.cl_open_ref.get((sym, cur_epoch))
            feeds[sym] = {
                "bars_1m": len(self.bars.get(sym, ())),
                "bars_5m_7d": len(self.bars_5m_close.get(sym, ())),
                "perp_bars_1m": len(self.perp_bars.get(sym, ())),
                "binance_age_ms": (now_ms - b_ms) if b_ms else None,
                "perp_age_ms": (now_ms - p_ms) if p_ms else None,
                "spot_book_age_ms": (now_ms - sp_m.recv_ms) if sp_m else None,
                "perp_book_age_ms": (now_ms - pp_m.recv_ms) if pp_m else None,
                "live_perp_basis_bps": live_bps,
                "spot_ofi_10s": sp_ofi["ofi_10s_norm"] if sp_ofi else None,
                "spot_micro_dev_bps": sp_ofi["micro_dev_bps"] if sp_ofi else None,
                "perp_ofi_10s": pp_ofi["ofi_10s_norm"] if pp_ofi else None,
                "perp_micro_dev_bps": pp_ofi["micro_dev_bps"] if pp_ofi else None,
                "chainlink_age_ms": (now_ms - cl.recv_ms) if cl else None,
                "twap60_age_ms": (now_ms - tw.recv_ms) if tw else None,
                "chainlink_px": round(cl.value, 6) if cl else None,
                "twap60_px": round(tw.value, 6) if tw else None,
                "spot_cl_basis_ema": (
                    round(self.spot_cl_basis_ema[sym], 6)
                    if sym in self.spot_cl_basis_ema
                    else None
                ),
                "open_ref": round(ref_pair[0], 6) if ref_pair is not None else None,
                "open_ref_reliable": bool(ref_pair[1]) if ref_pair is not None else False,
            }
        models_meta = self._models_summary()
        first_model = next(iter(models_meta.values()), {})
        mcal = macro_event_status(int(now))
        comp_samples = list(self._inplay_compute_samples_us)
        sym_cds = {
            s: round(until - now, 1)
            for s, until in getattr(self, "_inplay_symbol_cooldown_until", {}).items()
            if until > now
        }
        glob_cd = round(
            max(0.0, float(getattr(self, "_inplay_global_cooldown_until", 0.0)) - now), 1
        )
        inplay_telemetry = {
            "enabled": self.enable_inplay_shadow,
            "inplay_only": self.inplay_only,
            "profile": self.inplay_profile,
            "symbols": list(self.inplay_symbols),
            "module_a_enabled": self.enable_inplay_module_a,
            "module_b_enabled": self.enable_inplay_module_b,
            "maker_shadow_enabled": self.enable_inplay_maker_shadow,
            "snipe_stake_usdc": self.inplay_snipe_usdc,
            "eval_samples": len(comp_samples),
            "p50_compute_us": (
                round(float(np.percentile(comp_samples, 50)), 1) if comp_samples else None
            ),
            "p95_compute_us": (
                round(float(np.percentile(comp_samples, 95)), 1) if comp_samples else None
            ),
            "risk_guard": {
                "global_cooldown_secs": glob_cd,
                "symbol_cooldowns": sym_cds,
                "guard_blocks": dict(getattr(self, "_inplay_guard_counts", {})),
            },
            "last_status": self.inplay_last_status,
            "maker_summary": self.store.inplay_maker_summary()
            if self.enable_inplay_maker_shadow
            else None,
        }
        status = {
            "mode": "paper_readonly",
            "strategy": "preopen-alpha-5m",
            "strategy_variant": SERVICE_VARIANT,
            "service_mode": "multi_strategy" if len(self.strategy_ids) > 1 else "single_strategy",
            "strategies": list(self.strategy_ids),
            "enabled_strategies": [
                self._strategy_id_for_symbol(s) for s in self.symbols if s in self.enabled_symbols
            ],
            "strategy_configs": self._strategy_configs_summary(),
            "model_version": first_model.get("version"),
            "n_features": first_model.get("n_features"),
            "sizing_mode": self.sizing_mode,
            "base_stake_usdc": self.stake_usdc,
            "min_stake_mult": self.min_stake_mult,
            "max_stake_mult": self.max_stake_mult,
            "max_order_usdc": self.max_order_usdc,
            "max_equity_pct": self.max_equity_pct,
            "tick_buffer": self.tick_buffer,
            "max_vol_shock": self.max_vol_shock,
            "min_ask": self.min_ask,
            "max_ask": self.max_ask,
            "trigger_secs": self.trigger_secs,
            "early_confirm_cutoff_secs": self.early_confirm_cutoff_secs,
            "min_secs_before_open": self.min_secs_before_open,
            "scan_interval_secs": self.scan_interval_secs,
            "confirm_scans": self.confirm_scans,
            "instant_ev": self.instant_ev,
            "allow_contrarian": self.allow_contrarian,
            "models": models_meta,
            "macro_calendar": {
                "in_shock_window": mcal.in_shock_window,
                "macro_mult": mcal.macro_mult,
                "active_event": mcal.active_event,
                "next_event": mcal.next_event,
                "hours_to_next": (
                    round(mcal.mins_to_next / 60.0, 2)
                    if mcal.mins_to_next is not None
                    else None
                ),
            },
            "pid": os.getpid(),
            "ts": int(now),
            "updated_at": _utc_iso(now),
            "started_at": _utc_iso(self.started_at),
            "elapsed_hours": round((now - self.started_at) / 3600.0, 3),
            "remaining_hours": (
                round(max(0.0, self.deadline_at - now) / 3600.0, 3)
                if math.isfinite(self.deadline_at)
                else None
            ),
            "accepting_new": self.accepting_new,
            "symbols": self.symbols,
            "preopen_symbols": list(self.preopen_symbols),
            "inplay_stake_usdc_by_symbol": dict(self.inplay_stake_usdc_by_sym),
            "enabled_symbols": [s for s in self.symbols if s in self.enabled_symbols],
            "runtime_config": {
                "overrides": dict(self._runtime_overrides),
                "strategy_overrides": {k: dict(v) for k, v in self._strategy_overrides.items()},
                "effective": self._capture_current_runtime_values(),
                "updated_at": self._runtime_updated_at,
                "updated_by": self._runtime_updated_by,
                "reason": self._runtime_reason,
            },
            "feeds": feeds,
            "last_decisions": self.last_decisions,
            "inplay_shadow": inplay_telemetry,
            "telegram": {
                "enabled": self.notifier.enabled,
                "include_skips": self.telegram_include_skips,
                "card_enabled": self.notifier.card_enabled,
                "card_updates": self.notifier.card_updates,
                "card_message_id": self.notifier.card_message_id,
                "sent": self.notifier.sent_count,
                "failed": self.notifier.failed_count,
                "dropped": self.notifier.dropped_count,
            },
            "summary": self.store.summary(),
        }
        status.update(self._extra_status_fields())
        return status

    async def status_loop(self) -> None:
        while not self._stop_event.is_set():
            status = self.build_status_snapshot()
            _atomic_write_json(self.status_path, status)
            if self.notifier.enabled and getattr(self, "telegram_quiet_shadow", False):
                summ = status.get("summary") or {}
                ip_tot = int((summ.get("inplay_shadow") or {}).get("total") or 0)
                mk_tiers = ((summ.get("inplay_maker_shadow") or {}).get("by_tier") or {}).values()
                sig = (
                    ip_tot,
                    sum(int(v.get("strict_fills") or 0) for v in mk_tiers),
                    sum(int(v.get("cancelled") or 0) for v in mk_tiers),
                    sum(int(v.get("salvaged") or 0) for v in mk_tiers),
                )
                if self._last_shadow_digest_sig is None:
                    self._last_shadow_digest_sig = sig
                elif (
                    sig != self._last_shadow_digest_sig
                    and (time.monotonic() - self._last_shadow_digest_mono)
                    >= self._shadow_digest_interval_secs
                ):
                    self._last_shadow_digest_mono = time.monotonic()
                    self._last_shadow_digest_sig = sig
                    self.notifier.enqueue(format_inplay_shadow_digest_msg(status))
            if self.notifier.enabled and self.notifier.card_enabled:
                self.notifier.update_status_card(format_status_card(status))
            await asyncio.sleep(10.0)
            self.maybe_reload_runtime_config()

