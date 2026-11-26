"""In-play last-60s shadow loop (mixin)."""

from __future__ import annotations

import asyncio
import json
import math
import time

import httpx
import numpy as np
import pandas as pd

from ....core.util import append_jsonl as _append_jsonl
from ..execution import all_in_unit_cost
from ..inplay import BarWindowArrays, PerpWindowArrays
from ..notify import format_inplay_trigger_msg
from .constants import LOG, SYMBOL_META, _utc_iso


class InPlayLoopMixin:
    def _signal_inplay_wakeup(self) -> None:
        if not self.enable_inplay_shadow:
            return
        now = time.time()
        secs_left = ((int(now) // 300) + 1) * 300 - now
        if 4.5 <= secs_left <= 61.0:
            self._inplay_wakeup.set()

    def _build_inplay_arrays(
        self, sym: str, window_start_ts: int
    ) -> tuple[BarWindowArrays, PerpWindowArrays] | None:
        """Return cached O(1) 66-bar NumPy arrays ending at [T+180, T+240) for inplay scoring."""
        cache_key = (sym, window_start_ts)
        cached = self._inplay_bar_cache.get(cache_key)
        if cached is not None and cached[2]:
            return cached[0], cached[1]

        spot_df = self.bars.get(sym)
        if spot_df is None or len(spot_df) < 60:
            return None

        target_ts = pd.to_datetime(window_start_ts + 180, unit="s", utc=True)
        sub_s = spot_df.loc[spot_df["open_time"] <= target_ts].tail(66)
        spot_closed = True
        if sub_s.empty or pd.Timestamp(sub_s["open_time"].iloc[-1]) < target_ts:
            partial = self.partial_bars.get(sym)
            if partial is not None and pd.Timestamp(partial["open_time"]) == target_ts:
                sub_s = pd.concat([sub_s.tail(65), pd.DataFrame([partial])], ignore_index=True)
                spot_closed = False
            else:
                return None
        if len(sub_s) < 61 or pd.Timestamp(sub_s["open_time"].iloc[-1]) != target_ts:
            return None

        spot_arr = BarWindowArrays(
            open=sub_s["open"].to_numpy(dtype=np.float64, copy=True),
            high=sub_s["high"].to_numpy(dtype=np.float64, copy=True),
            low=sub_s["low"].to_numpy(dtype=np.float64, copy=True),
            close=sub_s["close"].to_numpy(dtype=np.float64, copy=True),
            quote_volume=sub_s["quote_volume"].to_numpy(dtype=np.float64, copy=True),
            taker_buy_quote=sub_s["taker_buy_quote"].to_numpy(dtype=np.float64, copy=True),
            trades=sub_s["trades"].to_numpy(dtype=np.float64, copy=True),
        )

        # Align Perp 1m bars to the exact same open_time index (graceful fallback if Perp absent)
        perp_df = self.perp_bars.get(sym)
        perp_closed = True
        perp_arr: PerpWindowArrays | None = None
        if perp_df is not None and len(perp_df) >= 55:
            sub_p = perp_df.loc[perp_df["open_time"] <= target_ts].tail(70)
            if sub_p.empty or pd.Timestamp(sub_p["open_time"].iloc[-1]) < target_ts:
                pp = self.partial_perp_bars.get(sym)
                if pp is not None and pd.Timestamp(pp["open_time"]) == target_ts:
                    sub_p = pd.concat([sub_p, pd.DataFrame([pp])], ignore_index=True)
                    perp_closed = False
            if not sub_p.empty:
                aligned_p = (
                    sub_p.drop_duplicates("open_time", keep="last")
                    .set_index("open_time")
                    .reindex(sub_s["open_time"])
                    .ffill()
                    .bfill()
                )
                if not aligned_p["close"].isna().any():
                    perp_arr = PerpWindowArrays(
                        close=aligned_p["close"].to_numpy(dtype=np.float64, copy=True),
                        quote_volume=aligned_p["quote_volume"].to_numpy(
                            dtype=np.float64, copy=True
                        ),
                        taker_buy_quote=aligned_p["taker_buy_quote"].to_numpy(
                            dtype=np.float64, copy=True
                        ),
                    )
        if perp_arr is None:
            perp_closed = False
            perp_arr = PerpWindowArrays(
                close=spot_arr.close.copy(),
                quote_volume=spot_arr.quote_volume.copy(),
                taker_buy_quote=spot_arr.taker_buy_quote.copy(),
            )

        self._inplay_bar_cache[cache_key] = (spot_arr, perp_arr, spot_closed and perp_closed)
        return spot_arr, perp_arr

    def _live_eff_price(self, sym: str, now_ms: int) -> tuple[float | None, float]:
        """Return basis-corrected live Chainlink-equivalent price and Chainlink lag in seconds."""
        cl = self.chainlink_spot.get(sym)
        cl_lag_secs = (
            max(0.05, min(5.0, (now_ms - cl.recv_ms) / 1000.0)) if cl is not None else 1.0
        )
        sp = self.spot_book_mid.get(sym)
        basis = self.spot_cl_basis_ema.get(sym)
        if sp is not None and (now_ms - sp.recv_ms) <= 2500 and basis is not None:
            eff = sp.value - basis
            if eff > 0.0 and math.isfinite(eff):
                return eff, cl_lag_secs
        if cl is not None and (now_ms - cl.recv_ms) <= 4000 and cl.value > 0.0:
            return cl.value, cl_lag_secs
        return None, cl_lag_secs

    async def inplay_shadow_loop(self, http: httpx.AsyncClient) -> None:
        """Event-driven read-only shadow loop for final-60s Module A (Salvage/Flip) & Module B."""
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._inplay_wakeup.wait(), timeout=0.5)
            except TimeoutError:
                pass
            self._inplay_wakeup.clear()

            if not self.accepting_new:
                continue

            now = time.time()
            cur_epoch = (int(now) // 300) * 300
            secs_left = float(cur_epoch + 300) - now
            if not (5.0 <= secs_left <= 60.0):
                continue

            now_mono = time.monotonic()
            now_ms = int(now * 1000)

            for sym in self.symbols:
                engine = self.inplay_engines.get(sym)
                if engine is None:
                    continue
                if (now_mono - self._inplay_last_eval_mono.get(sym, 0.0)) < 0.15:
                    continue
                self._inplay_last_eval_mono[sym] = now_mono

                slug = f"{SYMBOL_META[sym]['slug_prefix']}-{cur_epoch}"
                if engine.has_triggered(slug) or self.store.has_inplay_trade(slug):
                    continue

                meta = self.markets.get((sym, cur_epoch))
                if meta is None:
                    meta = await self.fetch_market_meta(http, sym, cur_epoch)
                if meta is None:
                    continue

                up_book = self.books.get(meta.up_token)
                dn_book = self.books.get(meta.down_token)
                if (
                    up_book is None
                    or dn_book is None
                    or (now_ms - up_book.updated_ms) > 4000
                    or (now_ms - dn_book.updated_ms) > 4000
                ):
                    up_book, dn_book = await self._get_fresh_books(http, meta, max_age_ms=3000)
                if up_book is None or dn_book is None:
                    continue

                open_ref, open_ref_reliable = self.cl_open_ref.get((sym, cur_epoch), (None, False))
                live_eff_px, cl_lag_secs = self._live_eff_price(sym, now_ms)
                if live_eff_px is None:
                    continue

                arrs = self._build_inplay_arrays(sym, cur_epoch)
                if arrs is None:
                    continue
                spot_arr, perp_arr = arrs

                cross_sym = "BTC" if sym == "ETH" else "ETH"
                cross_arrs = (
                    self._build_inplay_arrays(cross_sym, cur_epoch)
                    if cross_sym in self.bars
                    else None
                )
                if cross_arrs is not None:
                    cross_spot_arr, cross_perp_arr = cross_arrs
                    c_ref_pair = self.cl_open_ref.get((cross_sym, cur_epoch))
                    cross_open_ref = c_ref_pair[0] if (c_ref_pair and c_ref_pair[1]) else None
                    cross_live_eff_px, _ = self._live_eff_price(cross_sym, now_ms)
                else:
                    cross_spot_arr, cross_perp_arr = spot_arr, perp_arr
                    cross_open_ref = open_ref
                    cross_live_eff_px = live_eff_px

                twap_map = self.cl_twap_1s.get((sym, cur_epoch), {})
                known_twap_points = [v for _, v in sorted(twap_map.items())]
                preopen_pos = self.store.get_preopen_trade(slug)

                up_asks = [(lv.price, lv.size) for lv in up_book.ask_levels(12)]
                up_bids = [(lv.price, lv.size) for lv in up_book.bid_levels(12)]
                dn_asks = [(lv.price, lv.size) for lv in dn_book.ask_levels(12)]
                dn_bids = [(lv.price, lv.size) for lv in dn_book.bid_levels(12)]

                try:
                    decision = engine.evaluate(
                        slug=slug,
                        window_start_ts=cur_epoch,
                        secs_left=secs_left,
                        open_ref=open_ref,
                        open_ref_reliable=open_ref_reliable,
                        live_eff_px=live_eff_px,
                        known_twap_points=known_twap_points,
                        cl_lag_secs=cl_lag_secs,
                        spot=spot_arr,
                        perp=perp_arr,
                        cross_spot=cross_spot_arr,
                        cross_perp=cross_perp_arr,
                        up_asks=up_asks,
                        up_bids=up_bids,
                        down_asks=dn_asks,
                        down_bids=dn_bids,
                        fee_rate=meta.fee_rate,
                        min_shares=meta.min_shares,
                        tick_size=meta.tick_size,
                        available_cash=self._available_cash(),
                        preopen_pos=preopen_pos,
                        cross_open_ref=cross_open_ref,
                        cross_live_eff_px=cross_live_eff_px,
                    )
                except Exception as exc:
                    LOG.warning("[INPLAY ERR] %s 评估异常: %s", slug, exc)
                    continue

                if decision.total_compute_us > 0.0:
                    self._inplay_compute_samples_us.append(decision.total_compute_us)

                cl_age_ms = (
                    now_ms - self.chainlink_spot[sym].recv_ms
                    if sym in self.chainlink_spot
                    else None
                )
                perp_age_ms = (
                    now_ms - self.perp_last_ms[sym] if sym in self.perp_last_ms else None
                )
                clob_age_ms = max(now_ms - up_book.updated_ms, now_ms - dn_book.updated_ms)

                self.inplay_last_status[sym] = {
                    "slug": slug,
                    "secs_left": decision.secs_left,
                    "action": decision.action,
                    "lead_side": decision.lead_side,
                    "open_ref_reliable": open_ref_reliable,
                    "open_ref": decision.open_ref,
                    "live_eff_px": decision.live_eff_px,
                    "known_twap_secs": decision.known_twap_secs,
                    "z_v3": decision.z_v3,
                    "z_30m": decision.z_30m,
                    "p_cl_gauss": decision.p_cl_gauss,
                    "p_lgbm": decision.p_lgbm,
                    "p_final": decision.p_final,
                    "rev_ask": decision.rev_ask,
                    "hold_bid": decision.hold_bid,
                    "expected_ev": decision.expected_ev,
                    "skip_reason": decision.skip_reason,
                    "feature_us": decision.feature_us,
                    "lgbm_us": decision.lgbm_us,
                    "total_compute_us": decision.total_compute_us,
                    "clob_age_ms": clob_age_ms,
                    "perp_age_ms": perp_age_ms,
                    "chainlink_age_ms": cl_age_ms,
                    "has_preopen_pos": preopen_pos is not None,
                    "updated_at": _utc_iso(now),
                }

                if decision.action in ("MODULE_A", "MODULE_B"):
                    engine.mark_triggered(slug)
                    salv = decision.salvage
                    snipe = decision.snipe_fill
                    snipe_unit = (
                        round(all_in_unit_cost(snipe.avg_price, meta.fee_rate), 5)
                        if snipe is not None
                        else None
                    )
                    payload = {
                        "open_ref": decision.open_ref,
                        "live_eff_px": decision.live_eff_px,
                        "reference_px": decision.reference_px,
                        "known_twap_secs": decision.known_twap_secs,
                        "spot_cl_basis_ema": round(self.spot_cl_basis_ema.get(sym, 0.0), 4),
                        "preopen_pos": (
                            {
                                "side": preopen_pos.side,
                                "shares": preopen_pos.shares,
                                "stake_usdc": preopen_pos.stake_usdc,
                                "avg_price": preopen_pos.avg_price,
                            }
                            if preopen_pos is not None
                            else None
                        ),
                        "salvage_expected_gain": (
                            salv.expected_gain_vs_hold if salv is not None else None
                        ),
                        "snipe_limit_price": snipe.limit_price if snipe is not None else None,
                    }
                    row = {
                        "slug": slug,
                        "symbol": sym,
                        "start_epoch": cur_epoch,
                        "end_epoch": meta.end_epoch,
                        "triggered_at": _utc_iso(now),
                        "secs_left": decision.secs_left,
                        "module": decision.action,
                        "lead_side": decision.lead_side,
                        "z_v3": decision.z_v3,
                        "z_30m": decision.z_30m,
                        "p_cl_gauss": decision.p_cl_gauss,
                        "p_lgbm": decision.p_lgbm,
                        "p_final": decision.p_final,
                        "rev_ask": decision.rev_ask,
                        "hold_bid": decision.hold_bid,
                        "expected_ev": decision.expected_ev,
                        "salvage_side": salv.side if salv is not None else None,
                        "salvage_shares": salv.shares if salv is not None else None,
                        "salvage_avg_bid": salv.avg_bid if salv is not None else None,
                        "salvage_net_proceeds": (
                            salv.net_proceeds_usdc if salv is not None else None
                        ),
                        "snipe_side": decision.lead_side if snipe is not None else None,
                        "snipe_shares": snipe.shares if snipe is not None else None,
                        "snipe_stake_usdc": snipe.amount_usdc if snipe is not None else None,
                        "snipe_avg_price": snipe.avg_price if snipe is not None else None,
                        "snipe_unit_cost": snipe_unit,
                        "fee_rate": meta.fee_rate,
                        "feature_us": decision.feature_us,
                        "lgbm_us": decision.lgbm_us,
                        "total_compute_us": decision.total_compute_us,
                        "clob_age_ms": clob_age_ms,
                        "perp_age_ms": perp_age_ms,
                        "chainlink_age_ms": cl_age_ms,
                        "payload_json": json.dumps(payload, ensure_ascii=False),
                    }
                    if self.store.record_inplay_trade(row):
                        _append_jsonl(
                            self.decisions_path,
                            {"record_type": "inplay_shadow", **row, "payload": payload},
                        )
                        tag = "INPLAY-A" if decision.action == "MODULE_A" else "INPLAY-B"
                        salv_txt = (
                            f"salvage={salv.side} {salv.shares:.1f}sh@{salv.avg_bid:.3f}"
                            f"(+{salv.net_proceeds_usdc:.2f}u)"
                            if salv is not None
                            else "salvage=NONE"
                        )
                        snipe_txt = (
                            f"snipe={decision.lead_side} {snipe.shares:.1f}sh@{snipe.avg_price:.3f}"
                            f"({snipe.amount_usdc:.2f}u, ev={decision.expected_ev:+.3f})"
                            if snipe is not None
                            else "snipe=NONE"
                        )
                        LOG.info(
                            "[%s SHADOW] %s | t=%.1fs z_v3=%.2f p_cl=%.3f p_lgb=%.3f "
                            "p_fin=%.3f | %s | %s | comp=%.0fus perp=%sms clob=%sms cl=%sms",
                            tag,
                            slug,
                            decision.secs_left,
                            decision.z_v3,
                            decision.p_cl_gauss,
                            decision.p_lgbm,
                            decision.p_final,
                            salv_txt,
                            snipe_txt,
                            decision.total_compute_us,
                            perp_age_ms,
                            clob_age_ms,
                            cl_age_ms,
                        )
                        if self.notifier.enabled:
                            self.notifier.enqueue(format_inplay_trigger_msg(row=row))
                else:
                    wkey = (sym, cur_epoch)
                    if (now_mono - self._inplay_last_watch_mono.get(wkey, 0.0)) >= 12.0:
                        self._inplay_last_watch_mono[wkey] = now_mono
                        LOG.info(
                            "[INPLAY WATCH] %s | t=%.1fs ref_ok=%s twap_s=%d z_v3=%.2f "
                            "p_cl=%.3f p_lgb=%.3f p_fin=%.3f ask=%s | %s | comp=%.0fus perp=%sms",
                            slug,
                            decision.secs_left,
                            open_ref_reliable,
                            decision.known_twap_secs,
                            decision.z_v3,
                            decision.p_cl_gauss,
                            decision.p_lgbm,
                            decision.p_final,
                            f"{decision.rev_ask:.3f}" if decision.rev_ask is not None else "NA",
                            decision.skip_reason,
                            decision.total_compute_us,
                            perp_age_ms,
                        )
