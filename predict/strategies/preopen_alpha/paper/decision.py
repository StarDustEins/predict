"""PreOpen decision evaluation and the main decision loop (mixin)."""

from __future__ import annotations

import asyncio
import json
import math
import time

import httpx
import pandas as pd

from ....core.util import append_jsonl as _append_jsonl
from ..events import macro_event_status
from ..execution import all_in_unit_cost
from ..model import (
    CROSS_SYMBOL_MAP,
    MIN_WARMUP_1M_BARS,
    calibrated_alpha_tilt,
    latest_preopen_features,
    predict_tilt_dict,
)
from ..notify import format_low_balance_notice_msg, format_preopen_decision_msg
from ..profiles import SERVICE_VARIANT
from ..strategy import PreOpenDecision, PreOpenOrderbookSnapshot
from .constants import LOG, SYMBOL_META, _utc_iso, is_low_balance_reason
from .market import (
    _clob_microstructure_snapshot,
    _dual_l1_opposed,
    _early_window_confidence,
    _effective_prior_up,
    _has_kline_gap,
)


class DecisionMixin:
    async def evaluate_window(
        self,
        http: httpx.AsyncClient,
        sym: str,
        target_epoch: int,
        *,
        finalize: bool = False,
    ) -> None:
        meta = self.markets.get((sym, target_epoch))
        if meta is None:
            meta = await self.fetch_market_meta(http, sym, target_epoch)
        if meta is None:
            if finalize:
                LOG.warning("跳过 %s-%d: 市场元数据缺失", sym, target_epoch)
            return
        if self.store.has_evaluated(meta.slug):
            return

        key = (sym, target_epoch)
        st = self._scan_state.setdefault(
            key,
            {
                "scans": 0,
                "streak_side": None,
                "streak_count": 0,
                "best_ev": None,
                "first_scan_secs": None,
            },
        )

        # Ensure Binance 1m buffer has no gap & partial bar for [T-60s, T) is ready
        expected_partial_ts = pd.to_datetime(target_epoch - 60, unit="s", utc=True)
        now_ms = int(time.time() * 1000)
        partial = self.partial_bars.get(sym)
        partial_ready = (
            partial is not None and pd.Timestamp(partial["open_time"]) == expected_partial_ts
        )
        spot_has_gap = _has_kline_gap(
            self.bars.get(sym),
            expected_last_ts=expected_partial_ts - pd.Timedelta(minutes=1),
            min_rows=MIN_WARMUP_1M_BARS,
        )
        if spot_has_gap or not partial_ready or now_ms - self.binance_last_ms.get(sym, 0) > 3500:
            if spot_has_gap or finalize or (float(target_epoch) - time.time()) <= 56.0:
                try:
                    await self.refresh_recent_klines(http, sym)
                except Exception as exc:
                    LOG.warning("刷新 %s Binance K线失败: %s", sym, exc)
                partial = self.partial_bars.get(sym)
                partial_ready = (
                    partial is not None
                    and pd.Timestamp(partial["open_time"]) == expected_partial_ts
                )
        if not partial_ready:
            if not finalize:
                # Wait briefly for the [T-60s, T) forming bar so minute % 5 == 4 stays aligned
                return
            partial = None

        # Use strict 2.5s book freshness on confirmation/final scans; 5s on routine scans
        book_age_limit = (
            2500 if (finalize or st["streak_count"] >= self.confirm_scans - 1) else 5000
        )
        up_book, dn_book = await self._get_fresh_books(http, meta, max_age_ms=book_age_limit)
        secs_before_open = float(target_epoch) - time.time()
        if secs_before_open < self.min_secs_before_open and not finalize:
            return

        st["scans"] += 1
        if st["first_scan_secs"] is None:
            st["first_scan_secs"] = round(secs_before_open, 2)

        # Re-check Chainlink spot & TWAP60 freshness
        now_ms = int(time.time() * 1000)
        cl_spot = self.chainlink_spot.get(sym)
        cl_twap = self.chainlink_twap60.get(sym)
        cl_lag_secs = (
            max(0.0, (now_ms - cl_spot.recv_ms) / 1000.0) if cl_spot is not None else 999.0
        )
        twap_lag_secs = (
            max(0.0, (now_ms - cl_twap.recv_ms) / 1000.0) if cl_twap is not None else 999.0
        )

        # Use real Chainlink (live - twap60) when fresh; otherwise fall back to OHLC4 proxy
        if (
            cl_spot is not None
            and cl_twap is not None
            and cl_lag_secs <= 6.0
            and twap_lag_secs <= 6.0
        ):
            live_hs_diff: float | None = cl_spot.value - cl_twap.value
            hs_source = "chainlink_twap60"
        else:
            live_hs_diff = None
            hs_source = "binance_ohlc4_proxy"

        # If Chainlink WS is temporarily quiet, allow strategy to still evaluate using Binance proxy
        # while recording the exact true cl_lag_secs in the database for offline diagnostics.
        effective_cl_lag = cl_lag_secs if cl_lag_secs <= 6.0 else 0.0

        up_bid = up_book.best_bid() if up_book else None
        up_ask = up_book.best_ask() if up_book else None
        dn_bid = dn_book.best_bid() if dn_book else None
        dn_ask = dn_book.best_ask() if dn_book else None

        perp_partial = self.partial_perp_bars.get(sym)
        if (
            perp_partial is not None
            and pd.Timestamp(perp_partial["open_time"]) != expected_partial_ts
        ):
            perp_partial = None

        # Synchronized <2s Spot & Perp bookTicker mids eliminate kline push-interval skew
        sp_mid = self.spot_book_mid.get(sym)
        pp_mid = self.perp_book_mid.get(sym)
        live_perp_basis_bps: float | None = None
        perp_basis_source = "kline_close"
        if (
            sp_mid is not None
            and pp_mid is not None
            and (now_ms - sp_mid.recv_ms) <= 2000
            and (now_ms - pp_mid.recv_ms) <= 2000
            and sp_mid.value > 0.0
            and pp_mid.value > 0.0
        ):
            live_perp_basis_bps = 10000.0 * math.log(pp_mid.value / sp_mid.value)
            perp_basis_source = "book_ticker_sync"
        elif self.perp_bars.get(sym) is None or self.perp_bars[sym].empty:
            perp_basis_source = "unavailable_zero"

        # Synchronized <2s cross-asset Spot & Perp frames/basis (ETH<->BTC parity)
        cross_sym = CROSS_SYMBOL_MAP.get(sym)
        raw_cross_1m = self.bars.get(cross_sym) if cross_sym else None
        raw_cross_perp_1m = self.perp_bars.get(cross_sym) if cross_sym else None
        cross_partial = self.partial_bars.get(cross_sym) if cross_sym else None
        if (
            cross_partial is not None
            and pd.Timestamp(cross_partial["open_time"]) != expected_partial_ts
        ):
            cross_partial = None
        cross_perp_partial = self.partial_perp_bars.get(cross_sym) if cross_sym else None
        if (
            cross_perp_partial is not None
            and pd.Timestamp(cross_perp_partial["open_time"]) != expected_partial_ts
        ):
            cross_perp_partial = None
        live_cross_perp_basis_bps: float | None = None
        if cross_sym:
            x_sp_mid = self.spot_book_mid.get(cross_sym)
            x_pp_mid = self.perp_book_mid.get(cross_sym)
            if (
                x_sp_mid is not None
                and x_pp_mid is not None
                and (now_ms - x_sp_mid.recv_ms) <= 2000
                and (now_ms - x_pp_mid.recv_ms) <= 2000
                and x_sp_mid.value > 0.0
                and x_pp_mid.value > 0.0
            ):
                live_cross_perp_basis_bps = 10000.0 * math.log(x_pp_mid.value / x_sp_mid.value)

        feat_dict: dict[str, float] | None = None
        raw_tilt: float | None = None
        alpha_tilt: float | None = None
        partial_info_scale = 1.0
        feat_error: str | None = None
        macro_st = macro_event_status(target_epoch)
        elapsed_secs = max(1.0, min(60.0, 60.0 - secs_before_open))
        try:
            cur_px = (
                float(partial["close"])
                if partial is not None
                else float(self.bars[sym]["close"].iloc[-1])
            )
            vol_7d_5m = self._vol_7d_5m(sym, target_epoch, current_close=cur_px)
            feat_dict = latest_preopen_features(
                self.bars[sym],
                partial_bar=partial,
                partial_elapsed_secs=elapsed_secs if partial is not None else None,
                live_headstart_diff=live_hs_diff,
                vol_7d_5m=vol_7d_5m,
                raw_perp_1m=self.perp_bars.get(sym),
                partial_perp_bar=perp_partial,
                live_perp_basis_bps=live_perp_basis_bps,
                raw_cross_1m=raw_cross_1m,
                partial_cross_bar=cross_partial,
                raw_cross_perp_1m=raw_cross_perp_1m,
                partial_cross_perp_bar=cross_perp_partial,
                live_cross_perp_basis_bps=live_cross_perp_basis_bps,
            )
            raw_tilt = predict_tilt_dict(feat_dict, self.models[sym], apply_damping=False)
            alpha_tilt = predict_tilt_dict(
                feat_dict,
                self.models[sym],
                ts_sec=target_epoch,
                apply_damping=True,
            )
            if partial is not None and secs_before_open > 3.0:
                partial_info_scale = math.sqrt(min(max(elapsed_secs / 60.0, 0.25), 1.0))
                alpha_tilt = float(alpha_tilt) * partial_info_scale
        except Exception as exc:
            feat_error = str(exc)

        strategy = self.strategies[sym]
        decision: PreOpenDecision | None = None
        skip_reason: str | None = None
        p_prior: float | None = None
        p_model: float | None = None
        p_lead: float | None = None
        decision_alpha_tilt: float | None = None
        raw_p_up: float | None = None
        calibrated_p_up: float | None = None
        prior_diag: dict[str, float] = {}
        clob_micro = _clob_microstructure_snapshot(up_book, dn_book)
        perp_ofi_snap = self.perp_ofi[sym].snapshot(now_ms)
        early_conf = _early_window_confidence(
            secs_before_open,
            trigger_secs=self.trigger_secs,
            early_cutoff_secs=self.early_confirm_cutoff_secs,
        )
        btc_prior_up: float | None = None
        btc_opposed = False
        opp_clob_imb: float | None = None
        opp_perp_imb: float | None = None

        if feat_error is not None or alpha_tilt is None:
            skip_reason = f"特征计算异常:{feat_error}"
        elif up_bid is None or up_ask is None or dn_bid is None or dn_ask is None:
            skip_reason = "盘口报价缺失"
        else:
            p_prior, prior_diag = _effective_prior_up(
                up_book, dn_book, min_notional=self.dust_min_notional
            )
            if p_prior is None:
                p_prior = 0.5 * (up_bid + up_ask)
            clipped_prior = min(max(p_prior, 1e-4), 1.0 - 1e-4)
            decision_alpha_tilt, raw_p_up, calibrated_p_up = calibrated_alpha_tilt(
                clipped_prior, alpha_tilt, self.models[sym]
            )

            extra_mult = early_conf
            if sym == "ETH" and self.btc_opp_mult < 1.0:
                btc_prior_up = self._btc_prior_for_epoch(target_epoch, now_ms)
                if btc_prior_up is not None:
                    clipped_p = min(max(p_prior, 1e-4), 1.0 - 1e-4)
                    z_est = math.log(clipped_p / (1.0 - clipped_p)) + decision_alpha_tilt
                    p_up_est = min(max(1.0 / (1.0 + math.exp(-z_est)), 0.001), 0.999)
                    ev_u_est = p_up_est - all_in_unit_cost(
                        up_ask, meta.fee_rate, strategy.execution_buffer
                    )
                    ev_d_est = (1.0 - p_up_est) - all_in_unit_cost(
                        dn_ask, meta.fee_rate, strategy.execution_buffer
                    )
                    side_sign = 1.0 if ev_u_est >= ev_d_est else -1.0
                    if side_sign * (btc_prior_up - 0.5) < -0.02:
                        btc_opposed = True
                        extra_mult *= self.btc_opp_mult

            real_cash = self._available_cash()
            eval_cash = max(
                real_cash,
                self.stake_usdc * self.max_stake_mult,
                self.max_order_usdc,
                25.0,
            )
            snap = PreOpenOrderbookSnapshot(
                slug=meta.slug,
                secs_before_open=secs_before_open,
                up_bid=up_bid,
                up_ask=up_ask,
                down_bid=dn_bid,
                down_ask=dn_ask,
                up_depth=up_book.ask_levels() if up_book else (),
                down_depth=dn_book.ask_levels() if dn_book else (),
                fee_rate=meta.fee_rate,
                min_shares=meta.min_shares,
                available_cash=eval_cash,
                cl_lag_secs=effective_cl_lag,
                prior_up_override=p_prior,
            )
            before_skips = dict(strategy.skip_counts)
            vol_sh = float(feat_dict.get("vol_shock_1h_7d", 0.0)) if feat_dict else 0.0
            sh_15m = float(feat_dict.get("shock_15m_7d", 0.0)) if feat_dict else 0.0
            decision = strategy.evaluate_orderbook(
                snap,
                alpha_tilt=decision_alpha_tilt,
                vol_shock_1h_7d=vol_sh,
                shock_15m_7d=sh_15m,
                extra_stake_mult=extra_mult,
            )
            if decision is None:
                # Identify exact skip reason recorded by strategy
                for k, v in strategy.skip_counts.items():
                    if v > before_skips.get(k, 0):
                        skip_reason = k
                        break
                skip_reason = skip_reason or "未触发信号"
            else:
                p_model = decision.p_model
                p_lead = decision.p_lead
                dual_blocked, opp_clob_imb, opp_perp_imb = _dual_l1_opposed(
                    decision.side, clob_micro, perp_ofi_snap
                )
                if dual_blocked:
                    decision = None
                    skip_reason = "双盘口强逆压过滤"

        if p_model is None and p_prior is not None and decision_alpha_tilt is not None:
            # Record calibrated Up probability even on skipped rounds for offline replay.
            clipped = min(max(p_prior, 1e-4), 1.0 - 1e-4)
            z_total = math.log(clipped / (1.0 - clipped)) + decision_alpha_tilt
            p_model = float(1.0 / (1.0 + math.exp(-z_total)))
            p_lead = p_model

        profile = self.strategy_profiles.get(sym)
        strategy_id = self._strategy_id_for_symbol(sym)
        instant_ev_thresh = (
            float(self._runtime_overrides["instant_ev"])
            if "instant_ev" in self._runtime_overrides
            else (profile.instant_ev if profile else self.instant_ev)
        )

        shadow_reason: str | None = None
        if decision is not None:
            ev_now = decision.fill.expected_ev
            if st["best_ev"] is None or ev_now > st["best_ev"]:
                st["best_ev"] = round(ev_now, 4)
            if st["streak_side"] == decision.side:
                st["streak_count"] += 1
            else:
                st["streak_side"] = decision.side
                st["streak_count"] = 1

            in_early_window = secs_before_open > self.early_confirm_cutoff_secs
            req_scans = max(self.confirm_scans + 1, 3) if in_early_window else self.confirm_scans
            allow_instant = (not in_early_window) and (ev_now >= instant_ev_thresh)
            confirmed = (
                st["streak_count"] >= req_scans
                or allow_instant
                or secs_before_open <= 5.0
                or finalize
            )
            if not confirmed:
                LOG.info(
                    "[%s WATCH] %s | t=-%.1fs side=%s ask=%.3f ev=%+.3f "
                    "stake=%.2fu(%.2fx) (待确认 %d/%d%s)",
                    self._log_tag(),
                    meta.slug,
                    secs_before_open,
                    decision.side,
                    decision.ask,
                    ev_now,
                    decision.fill.amount_usdc,
                    decision.stake_mult,
                    st["streak_count"],
                    req_scans,
                    " 早段禁免等" if in_early_window else "",
                )

            shadow_reason = (
                self._shadow_block_reason(sym, meta, decision) if confirmed else None
            )
        else:
            st["streak_side"] = None
            st["streak_count"] = 0
            if not finalize:
                # Keep monitoring the rest of [T-trigger_secs, T-1s] until a signal triggers
                return

        shadow_obs = strategy.last_shadow_obs
        micro_telemetry = {
            "spot": self.spot_ofi[sym].snapshot(now_ms),
            "perp": perp_ofi_snap,
            "clob": clob_micro,
            "prior_diag": prior_diag,
            "opp_clob_imb": opp_clob_imb,
            "opp_perp_imb": opp_perp_imb,
            "btc_prior_up": round(btc_prior_up, 5) if btc_prior_up is not None else None,
            "btc_opposed": btc_opposed,
            "early_conf": round(early_conf, 4),
        }
        stake_plan_dict = (
            {
                "target_usdc": decision.stake_plan.target_usdc,
                "multiplier": decision.stake_plan.multiplier,
                "expected_roi": decision.stake_plan.expected_roi,
                "roi_factor": decision.stake_plan.roi_factor,
                "payoff_factor": decision.stake_plan.payoff_factor,
                "shock_factor": decision.stake_plan.shock_factor,
                "extra_factor": decision.stake_plan.extra_factor,
            }
            if decision is not None and decision.stake_plan is not None
            else None
        )
        eff_max_equity_pct = (
            float(self._runtime_overrides["max_equity_pct"])
            if "max_equity_pct" in self._runtime_overrides
            else (profile.max_equity_pct if profile else self.max_equity_pct)
        )
        payload = {
            "strategy_id": strategy_id,
            "symbol": sym,
            "slug": meta.slug,
            "strategy_variant": SERVICE_VARIANT,
            "model_version": self.models[sym].get("version"),
            "model_train_end": self.models[sym].get("train_end"),
            "n_features": len(self.models[sym].get("features", ())),
            "condition_id": meta.condition_id,
            "min_shares": meta.min_shares,
            "tick_size": meta.tick_size,
            "sizing_mode": strategy.sizing_mode,
            "base_stake_usdc": strategy.fixed_stake_usdc,
            "max_equity_pct": eff_max_equity_pct,
            "min_ev": strategy.min_ev,
            "max_ask": strategy.max_ask,
            "tick_buffer": self.tick_buffer,
            "tilt_weight": round(strategy.tilt_weight, 4),
            "secs_before_open": round(secs_before_open, 3),
            "p_prior": round(p_prior, 6) if p_prior is not None else None,
            "up_bid": up_bid,
            "up_ask": up_ask,
            "down_bid": dn_bid,
            "down_ask": dn_ask,
            "real_available_cash": round(self._available_cash(), 4),
            "stake_mult": decision.stake_mult if decision else None,
            "target_usdc": decision.target_usdc if decision else None,
            "stake_plan": stake_plan_dict,
            "scan_count": st["scans"],
            "streak_count": st["streak_count"],
            "first_scan_secs": st["first_scan_secs"],
            "best_ev_seen": st["best_ev"],
            "partial_elapsed_secs": round(elapsed_secs, 2),
            "partial_info_scale": round(partial_info_scale, 4),
            "up_bids_top5": (
                [[lv.price, lv.size] for lv in up_book.bid_levels(5)] if up_book else []
            ),
            "up_asks_top5": (
                [[lv.price, lv.size] for lv in up_book.ask_levels(5)] if up_book else []
            ),
            "down_bids_top5": (
                [[lv.price, lv.size] for lv in dn_book.bid_levels(5)] if dn_book else []
            ),
            "down_asks_top5": (
                [[lv.price, lv.size] for lv in dn_book.ask_levels(5)] if dn_book else []
            ),
            "partial_used": partial is not None,
            "perp_partial_used": perp_partial is not None,
            "perp_basis_source": perp_basis_source,
            "z_hs": round(feat_dict["z_hs"], 4) if feat_dict else None,
            "p_mm": round(feat_dict["p_mm"], 4) if feat_dict else None,
            "vol_shock_1h_7d": round(feat_dict["vol_shock_1h_7d"], 4) if feat_dict else None,
            "shock_15m_7d": round(feat_dict["shock_15m_7d"], 4) if feat_dict else None,
            "perp_basis_bps": round(feat_dict["perp_basis_bps"], 3) if feat_dict else None,
            "perp_basis_chg_1m_v": (
                round(feat_dict["perp_basis_chg_1m_v"], 4) if feat_dict else None
            ),
            "perp_basis_chg_5m_v": (
                round(feat_dict["perp_basis_chg_5m_v"], 4) if feat_dict else None
            ),
            "perp_basis_chg_15m_v": (
                round(feat_dict["perp_basis_chg_15m_v"], 4) if feat_dict else None
            ),
            "toh_x_ret5": round(feat_dict["toh_x_ret5"], 4) if feat_dict else None,
            "toh_x_crsi60": round(feat_dict["toh_x_crsi60"], 4) if feat_dict else None,
            "ntm_x_ret1": round(feat_dict["ntm_x_ret1"], 4) if feat_dict else None,
            "ntm_x_tbi1": round(feat_dict["ntm_x_tbi1"], 4) if feat_dict else None,
            "tbi_ret_div_5m": round(feat_dict["tbi_ret_div_5m"], 4) if feat_dict else None,
            "microstructure": micro_telemetry,
            "raw_tilt": round(raw_tilt, 5) if raw_tilt is not None else None,
            "decision_alpha_tilt": (
                round(decision_alpha_tilt, 5) if decision_alpha_tilt is not None else None
            ),
            "raw_p_up": round(raw_p_up, 6) if raw_p_up is not None else None,
            "calibrated_p_up": (
                round(calibrated_p_up, 6) if calibrated_p_up is not None else None
            ),
            "calibration_version": (
                (self.models[sym].get("probability_calibrator") or {}).get("version")
            ),
            "macro_shock_active": macro_st.in_shock_window,
            "active_macro_event": macro_st.active_event,
            "shadow_obs": list(shadow_obs) if shadow_obs else None,
            "shadow_captured": bool(decision is not None and shadow_reason is not None),
            "shadow_reason": shadow_reason,
            "reason": decision.signal.reason if decision else skip_reason,
        }

        if decision is not None and not confirmed:
            self._record_candidate_scan(
                meta=meta,
                decision=decision,
                payload=payload,
                stage="watch",
            )
            return

        if decision is not None and shadow_reason is not None:
            init_action = "SHADOW"
            init_skip_reason: str | None = shadow_reason
        elif decision is not None:
            init_action = "TRADE"
            init_skip_reason = None
        else:
            init_action = "SKIP"
            init_skip_reason = skip_reason

        row = {
            "slug": meta.slug,
            "symbol": sym,
            "start_epoch": target_epoch,
            "end_epoch": meta.end_epoch,
            "evaluated_at": _utc_iso(),
            "secs_before_open": round(secs_before_open, 3),
            "fee_rate": meta.fee_rate,
            "up_bid": up_bid,
            "up_ask": up_ask,
            "down_bid": dn_bid,
            "down_ask": dn_ask,
            "p_prior": round(p_prior, 5) if p_prior is not None else None,
            "alpha_tilt": round(alpha_tilt, 5) if alpha_tilt is not None else None,
            "p_model": round(p_model, 5) if p_model is not None else None,
            "p_lead": round(p_lead, 5) if p_lead is not None else None,
            "cl_live": cl_spot.value if cl_spot else None,
            "cl_twap60": cl_twap.value if cl_twap else None,
            "cl_lag_secs": round(cl_lag_secs, 3) if cl_lag_secs < 900 else None,
            "headstart_source": hs_source,
            "action": init_action,
            "side": decision.side if decision else None,
            "regime": decision.regime if decision else None,
            "ask_price": decision.ask if decision else None,
            "avg_fill_price": decision.fill.avg_price if decision else None,
            "limit_price": decision.fill.limit_price if decision else None,
            "shares": decision.fill.shares if decision else None,
            "stake_usdc": decision.fill.amount_usdc if decision else None,
            "expected_ev": decision.fill.expected_ev if decision else None,
            "skip_reason": init_skip_reason,
            "payload_json": json.dumps(payload, ensure_ascii=False),
        }

        if decision is not None and shadow_reason is None:
            await self._on_confirmed_decision(
                meta=meta,
                decision=decision,
                row=row,
                payload=payload,
                scans=st["scans"],
            )
            row["payload_json"] = json.dumps(payload, ensure_ascii=False)

        if decision is not None:
            self._record_candidate_scan(
                meta=meta,
                decision=decision,
                payload=payload,
                stage="final",
            )
            self._schedule_markout_capture(
                http,
                meta=meta,
                decision=decision,
                payload=payload,
            )

        if self.store.record_window(row):
            _append_jsonl(self.decisions_path, {**row, "payload": payload})
            self.last_decisions[sym] = {
                "strategy_id": strategy_id,
                "slug": meta.slug,
                "action": row["action"],
                "side": row["side"],
                "regime": row["regime"],
                "secs_before_open": row["secs_before_open"],
                "scan_count": st["scans"],
                "p_prior": row["p_prior"],
                "alpha_tilt": row["alpha_tilt"],
                "p_model": row["p_model"],
                "ask": row["ask_price"],
                "stake_usdc": row["stake_usdc"],
                "stake_mult": decision.stake_mult if decision else None,
                "expected_ev": row["expected_ev"],
                "skip_reason": row["skip_reason"],
                "headstart_source": hs_source,
            }
            if row["action"] == "TRADE" and decision is not None:
                self._low_balance_notified = False
                LOG.info(
                    "[%s TRADE] %s | scan=#%d | %s",
                    self._log_tag(),
                    meta.slug,
                    st["scans"],
                    decision.signal.reason,
                )
                if self.notifier.enabled:
                    self.notifier.enqueue(
                        format_preopen_decision_msg(row=row, mode_tag=self._log_tag())
                    )
            elif row["action"] == "SHADOW" and decision is not None:
                LOG.info(
                    "[%s SHADOW] %s | scan=#%d t=-%.2fs side=%s ask=%.3f ev=%+.3f "
                    "nom=%.2fu | reason=%s",
                    self._log_tag(),
                    meta.slug,
                    st["scans"],
                    secs_before_open,
                    decision.side,
                    decision.ask,
                    decision.fill.expected_ev,
                    decision.fill.amount_usdc,
                    row["skip_reason"],
                )
                if self.notifier.enabled:
                    if is_low_balance_reason(row.get("skip_reason")):
                        if not getattr(self, "_low_balance_notified", False):
                            self._low_balance_notified = True
                            self.notifier.enqueue(
                                format_low_balance_notice_msg(
                                    symbol=sym,
                                    reason=str(row.get("skip_reason") or "可用额度不足"),
                                    collateral_usdc=self._notify_collateral_usdc(),
                                    mode_tag=self._log_tag(),
                                )
                            )
                    else:
                        self.notifier.enqueue(
                            format_preopen_decision_msg(row=row, mode_tag=self._log_tag())
                        )
            else:
                LOG.info(
                    "[%s SKIP ] %s | scans=%d t=-%.2fs prior=%s tilt=%s reason=%s (%s)",
                    self._log_tag(),
                    meta.slug,
                    st["scans"],
                    secs_before_open,
                    f"{p_prior:.3f}" if p_prior is not None else "NA",
                    f"{alpha_tilt:+.3f}" if alpha_tilt is not None else "NA",
                    row["skip_reason"],
                    hs_source,
                )
                is_live_reject = str(row.get("skip_reason") or "").startswith("实盘未成交")
                if self.notifier.enabled and (self.telegram_include_skips or is_live_reject):
                    if is_low_balance_reason(row.get("skip_reason")):
                        if not getattr(self, "_low_balance_notified", False):
                            self._low_balance_notified = True
                            self.notifier.enqueue(
                                format_low_balance_notice_msg(
                                    symbol=sym,
                                    reason=str(row.get("skip_reason") or "可用额度不足"),
                                    collateral_usdc=self._notify_collateral_usdc(),
                                    mode_tag=self._log_tag(),
                                )
                            )
                    else:
                        self.notifier.enqueue(
                            format_preopen_decision_msg(row=row, mode_tag=self._log_tag())
                        )
            self._scan_state.pop(key, None)

    async def decision_loop(self, http: httpx.AsyncClient) -> None:
        prefetched_epochs: set[int] = set()
        last_scan_mono: dict[tuple[str, int], float] = {}
        while not self._stop_event.is_set():
            self.maybe_reload_runtime_config()
            now = time.time()
            if now >= self.deadline_at:
                if self.accepting_new:
                    self.accepting_new = False
                    LOG.info("已到达采集截止时间，停止新开仓，等待在途窗口结算...")
                await asyncio.sleep(1.0)
                continue

            next_epoch = ((int(now) // 300) + 1) * 300
            secs_left = next_epoch - now

            # Prune stale scan state from previous 5m windows
            stale_keys = [k for k in self._scan_state if k[1] < next_epoch]
            for k in stale_keys:
                self._scan_state.pop(k, None)
                last_scan_mono.pop(k, None)

            # Before trigger window: top up Binance 1m bars & ensure market metadata is ready
            prefetch_hi = self.trigger_secs + 12.0
            if self.trigger_secs < secs_left <= prefetch_hi and next_epoch not in prefetched_epochs:
                prefetched_epochs.add(next_epoch)
                for sym in self.preopen_symbols:
                    try:
                        await self.refresh_recent_klines(http, sym)
                        await self.fetch_market_meta(http, sym, next_epoch)
                    except Exception as exc:
                        LOG.warning("预热 %s-%d 失败: %s", sym, next_epoch, exc)

            # Continuous signal-triggered scan window: [min_secs_before_open, trigger_secs]
            # Always scan all configured symbols even if paused/disabled/low-cash so valid
            # signals are captured as SHADOW and hypothetically settled for data accumulation.
            if self.min_secs_before_open <= secs_left <= self.trigger_secs:
                finalize_cut = self.min_secs_before_open + 1.2
                finalize = secs_left <= finalize_cut
                cadence = (
                    0.45
                    if secs_left <= (self.min_secs_before_open + 3.0)
                    else self.scan_interval_secs
                )
                now_mono = time.monotonic()
                tasks = []
                for sym in self.preopen_symbols:
                    slug = f"{SYMBOL_META[sym]['slug_prefix']}-{next_epoch}"
                    if self.store.has_evaluated(slug):
                        continue
                    skey = (sym, next_epoch)
                    if finalize or (now_mono - last_scan_mono.get(skey, 0.0)) >= cadence:
                        last_scan_mono[skey] = now_mono
                        tasks.append(
                            self.evaluate_window(http, sym, next_epoch, finalize=finalize)
                        )
                if tasks:
                    await asyncio.gather(*tasks)

            sleep_s = 0.2 if secs_left <= (self.trigger_secs + 2.0) else 0.5
            await asyncio.sleep(sleep_s)
