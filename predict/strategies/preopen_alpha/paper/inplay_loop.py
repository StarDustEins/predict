"""In-play tail-snipe & 0%-fee passive maker shadow loop (mixin)."""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from ....core.util import append_jsonl as _append_jsonl
from ..execution import DepthLevel, all_in_unit_cost, walk_ask_depth
from ..inplay import (
    BarWindowArrays,
    InPlayMakerShadowConfig,
    PerpWindowArrays,
    evaluate_inplay_maker_bid,
)
from ..notify import format_inplay_trigger_msg
from .constants import LOG, SYMBOL_META, _utc_iso
from .market import MarketMeta


class InPlayLoopMixin:
    def _signal_inplay_wakeup(self) -> None:
        if not self.enable_inplay_shadow:
            return
        now = time.time()
        secs_left = ((int(now) // 300) + 1) * 300 - now
        max_wake = 91.0 if self.enable_inplay_maker_shadow else 61.0
        min_wake = 0.2 if self.enable_inplay_maker_shadow else 4.5
        if min_wake <= secs_left <= max_wake:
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

    def _schedule_inplay_markout(
        self,
        http: httpx.AsyncClient,
        *,
        meta: MarketMeta,
        side: str,
        ref_ask: float,
        limit_price: float,
        target_usdc: float,
        p_final: float,
        expected_ev: float | None,
    ) -> None:
        task = asyncio.create_task(
            self._capture_inplay_markouts(
                http,
                meta=meta,
                side=side,
                ref_ask=ref_ask,
                limit_price=limit_price,
                target_usdc=target_usdc,
                p_final=p_final,
                expected_ev=expected_ev,
            ),
            name=f"inplay_markout:{meta.slug}",
        )
        self._markout_tasks.add(task)
        task.add_done_callback(self._markout_tasks.discard)
        task.add_done_callback(self._log_task_crash)

    async def _capture_inplay_markouts(
        self,
        http: httpx.AsyncClient,
        *,
        meta: MarketMeta,
        side: str,
        ref_ask: float,
        limit_price: float,
        target_usdc: float,
        p_final: float,
        expected_ev: float | None,
    ) -> None:
        """Capture real CLOB arrival fillability & VWAP at +0.25s, +1.0s, +5.0s after trigger."""
        started = time.monotonic()
        for horizon in (0.25, 1.0, 5.0):
            await asyncio.sleep(max(0.0, horizon - (time.monotonic() - started)))
            now_ms = int(time.time() * 1000)
            record: dict[str, Any] = {
                "schema_version": 1,
                "recorded_at": _utc_iso(),
                "slug": meta.slug,
                "symbol": meta.symbol,
                "side": side,
                "horizon_secs": horizon,
                "reference_ask": ref_ask,
                "limit_price": limit_price,
                "target_usdc": target_usdc,
                "p_final": p_final,
                "expected_ev": expected_ev,
            }
            try:
                up_book, dn_book = await self._get_fresh_books(http, meta, max_age_ms=1500)
                book = up_book if side == "YES" else dn_book
                if book is None:
                    record["status"] = "book_unavailable"
                else:
                    best_bid = book.best_bid()
                    best_ask = book.best_ask()
                    asks = [DepthLevel(price=lv.price, size=lv.size) for lv in book.ask_levels(8)]
                    arrival_fill = walk_ask_depth(
                        asks,
                        target_usdc=target_usdc,
                        min_shares=meta.min_shares,
                        available_cash=1000.0,
                        p_lead=1.0,
                        fee_rate=meta.fee_rate,
                        min_ev=-1.0,
                        max_ask=limit_price,
                        max_depth_fraction=1.0,
                        tick_buffer=0.0,
                        execution_buffer=0.0,
                    )
                    would_fill = (
                        arrival_fill is not None and arrival_fill.limit_price <= limit_price
                    )
                    record.update(
                        {
                            "status": "ok",
                            "book_age_ms": max(0, now_ms - book.updated_ms),
                            "best_bid": best_bid,
                            "best_ask": best_ask,
                            "would_fill_fak": bool(would_fill),
                            "arrival_vwap": (
                                round(arrival_fill.avg_price, 5)
                                if arrival_fill is not None
                                else None
                            ),
                            "arrival_slip_px": (
                                round(arrival_fill.avg_price - ref_ask, 5)
                                if arrival_fill is not None
                                else None
                            ),
                        }
                    )
            except Exception as exc:
                record.update({"status": "capture_error", "error": str(exc)})
            _append_jsonl(self.inplay_markouts_path, record)

    def _update_maker_shadow_tick(
        self,
        *,
        sym: str,
        slug: str,
        cur_epoch: int,
        secs_left: float,
        meta: MarketMeta,
        up_best_bid: float | None,
        up_best_ask: float | None,
        dn_best_bid: float | None,
        dn_best_ask: float | None,
        open_ref: float | None,
        open_ref_reliable: bool,
        live_eff_px: float,
        known_twap_points: list[float],
        cl_lag_secs: float,
        spot_arr: BarWindowArrays,
    ) -> None:
        """Place or track a 0%-fee passive maker shadow bid for the current window."""
        active = self._inplay_maker_active.get(slug)
        if active is None and self.store.has_inplay_maker(slug):
            existing = self.store.get_inplay_maker(slug)
            if existing is not None:
                active = {
                    "side": str(existing["side"]),
                    "limit_price": float(existing["limit_price"]),
                    "touched": bool(existing["touched"]),
                    "strict_filled": bool(existing["strict_filled"]),
                    "min_seen_ask": (
                        float(existing["min_seen_ask"])
                        if existing["min_seen_ask"] is not None
                        else 1.0
                    ),
                }
                self._inplay_maker_active[slug] = active

        if active is not None:
            cur_ask = up_best_ask if active["side"] == "YES" else dn_best_ask
            if cur_ask is None or cur_ask <= 0.0:
                return
            lim = float(active["limit_price"])
            touched = cur_ask <= lim + 1e-9
            strict = cur_ask < lim - 1e-9
            improved_min = cur_ask < float(active["min_seen_ask"]) - 1e-9
            new_touch = touched and not active["touched"]
            new_strict = strict and not active["strict_filled"]
            if improved_min or new_touch or new_strict:
                active["min_seen_ask"] = min(float(active["min_seen_ask"]), cur_ask)
                active["touched"] = active["touched"] or touched
                active["strict_filled"] = active["strict_filled"] or strict
                self.store.update_inplay_maker_fill(
                    slug,
                    touched=touched,
                    strict_filled=strict,
                    min_seen_ask=cur_ask,
                    fill_secs_left=round(secs_left, 3),
                )
                if new_strict or new_touch:
                    tag = "STRICT" if strict else "TOUCH"
                    LOG.info(
                        "[INPLAY-MAKER %s FILL] %s | side=%s lim=%.2f cur_ask=%.3f t=%.1fs",
                        tag,
                        slug,
                        active["side"],
                        lim,
                        cur_ask,
                        secs_left,
                    )
            return

        # No resting maker shadow order yet for this window: check placement in [10s, 90s]
        cfg: InPlayMakerShadowConfig = self.inplay_maker_config
        if not (cfg.min_secs_left <= secs_left <= cfg.max_secs_left):
            return
        sc = spot_arr.close
        lr = np.log(sc[1:] / np.maximum(sc[:-1], 1e-12))
        sig_30m = max(float(np.std(lr[-30:], ddof=1)), 1e-4)
        sig_5m = max(float(np.std(lr[-5:], ddof=1)), 1e-4)
        quote = evaluate_inplay_maker_bid(
            slug=slug,
            symbol=sym,
            secs_left=secs_left,
            open_ref=open_ref,
            open_ref_reliable=open_ref_reliable,
            live_eff_px=live_eff_px,
            known_twap_points=known_twap_points,
            cl_lag_secs=cl_lag_secs,
            sig_30m_1m=sig_30m,
            sig_5m_1m=sig_5m,
            up_best_bid=up_best_bid,
            up_best_ask=up_best_ask,
            down_best_bid=dn_best_bid,
            down_best_ask=dn_best_ask,
            fee_rate=meta.fee_rate,
            tick_size=meta.tick_size,
            config=cfg,
        )
        if quote is None:
            return
        payload = {
            "open_ref": quote.open_ref,
            "live_eff_px": quote.live_eff_px,
            "known_twap_secs": quote.known_twap_secs,
            "discount": cfg.discount,
            "p_min": cfg.p_min,
        }
        row = {
            "slug": slug,
            "symbol": sym,
            "start_epoch": cur_epoch,
            "end_epoch": meta.end_epoch,
            "placed_at": _utc_iso(),
            "secs_left": quote.secs_left,
            "side": quote.side,
            "z_v3": quote.z_v3,
            "p_fair": quote.p_fair,
            "best_bid": quote.best_bid,
            "best_ask": quote.best_ask,
            "limit_price": quote.limit_price,
            "shares": quote.shares,
            "stake_usdc": quote.stake_usdc,
            "fee_rate": meta.fee_rate,
            "min_seen_ask": quote.best_ask,
            "payload_json": json.dumps(payload, ensure_ascii=False),
        }
        if self.store.record_inplay_maker(row):
            self._inplay_maker_active[slug] = {
                "side": quote.side,
                "limit_price": quote.limit_price,
                "touched": False,
                "strict_filled": False,
                "min_seen_ask": quote.best_ask,
            }
            _append_jsonl(
                self.decisions_path,
                {"record_type": "inplay_maker_shadow", **row, "payload": payload},
            )
            LOG.info(
                "[INPLAY-MAKER BID] %s | t=%.1fs side=%s z_v3=%.2f p_fair=%.3f "
                "bid=%.3f ask=%.3f -> lim=%.2f (%.2fu, 0%% fee)",
                slug,
                quote.secs_left,
                quote.side,
                quote.z_v3,
                quote.p_fair,
                quote.best_bid,
                quote.best_ask,
                quote.limit_price,
                quote.stake_usdc,
            )

    async def inplay_shadow_loop(self, http: httpx.AsyncClient) -> None:
        """Event-driven read-only shadow loop for Taker tail-snipe and 0%-fee Maker bids."""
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
            max_sec_loop = 90.0 if self.enable_inplay_maker_shadow else 60.0
            min_sec_loop = 0.5 if self.enable_inplay_maker_shadow else 5.0
            if not (min_sec_loop <= secs_left <= max_sec_loop):
                continue

            now_mono = time.monotonic()
            now_ms = int(now * 1000)

            for sym in self.inplay_symbols:
                engine = self.inplay_engines.get(sym)
                if engine is None:
                    continue
                if (now_mono - self._inplay_last_eval_mono.get(sym, 0.0)) < 0.15:
                    continue
                self._inplay_last_eval_mono[sym] = now_mono

                slug = f"{SYMBOL_META[sym]['slug_prefix']}-{cur_epoch}"
                taker_done = engine.has_triggered(slug) or self.store.has_inplay_trade(slug)
                if taker_done and not self.enable_inplay_maker_shadow:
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
                    or (now_ms - up_book.updated_ms) > 2000
                    or (now_ms - dn_book.updated_ms) > 2000
                ):
                    up_book, dn_book = await self._get_fresh_books(http, meta, max_age_ms=2000)
                if up_book is None or dn_book is None:
                    continue
                now_ms = int(time.time() * 1000)
                clob_age_ms = max(now_ms - up_book.updated_ms, now_ms - dn_book.updated_ms)
                if clob_age_ms > 2000:
                    continue

                open_ref, open_ref_reliable = self.cl_open_ref.get((sym, cur_epoch), (None, False))
                live_eff_px, cl_lag_secs = self._live_eff_price(sym, now_ms)
                if live_eff_px is None:
                    continue

                arrs = self._build_inplay_arrays(sym, cur_epoch)
                if arrs is None:
                    continue
                spot_arr, perp_arr = arrs

                twap_map = self.cl_twap_1s.get((sym, cur_epoch), {})
                known_twap_points = [v for _, v in sorted(twap_map.items())]

                if self.enable_inplay_maker_shadow:
                    self._update_maker_shadow_tick(
                        sym=sym,
                        slug=slug,
                        cur_epoch=cur_epoch,
                        secs_left=secs_left,
                        meta=meta,
                        up_best_bid=up_book.best_bid(),
                        up_best_ask=up_book.best_ask(),
                        dn_best_bid=dn_book.best_bid(),
                        dn_best_ask=dn_book.best_ask(),
                        open_ref=open_ref,
                        open_ref_reliable=open_ref_reliable,
                        live_eff_px=live_eff_px,
                        known_twap_points=known_twap_points,
                        cl_lag_secs=cl_lag_secs,
                        spot_arr=spot_arr,
                    )

                if taker_done or not (
                    engine.config.min_secs_left <= secs_left <= engine.config.max_secs_left
                ):
                    continue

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

                preopen_pos = (
                    None if self.inplay_only else self.store.get_preopen_trade(slug)
                )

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
                        "profile": self.inplay_profile,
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
                        if snipe is not None and decision.rev_ask is not None:
                            self._schedule_inplay_markout(
                                http,
                                meta=meta,
                                side=decision.lead_side,
                                ref_ask=decision.rev_ask,
                                limit_price=snipe.limit_price,
                                target_usdc=snipe.amount_usdc,
                                p_final=decision.p_final,
                                expected_ev=decision.expected_ev,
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

