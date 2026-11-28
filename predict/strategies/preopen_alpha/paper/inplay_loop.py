"""In-play tail-snipe & 0%-fee passive maker shadow loop (mixin)."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from typing import Any

import httpx
import numpy as np
import pandas as pd

from ....core.util import append_jsonl as _append_jsonl
from ..events import macro_event_status
from ..execution import DepthLevel, all_in_unit_cost, walk_ask_depth
from ..inplay import (
    MAJOR_INPLAY_SYMBOLS,
    BarWindowArrays,
    InPlayMakerShadowConfig,
    PerpWindowArrays,
    compute_inplay_side_win_prob,
    evaluate_inplay_maker_bid,
    walk_orderbook_sell,
)
from ..notify import (
    format_inplay_circuit_breaker_msg,
    format_inplay_maker_fill_msg,
    format_inplay_maker_salvage_msg,
    format_inplay_trigger_msg,
)
from .constants import LOG, SYMBOL_META, _utc_iso
from .market import LiveBook, MarketMeta, books_are_consistent


class InPlayLoopMixin:
    def _inplay_max_secs_left(self) -> float:
        max_s = 60.0
        for eng in getattr(self, "inplay_engines", {}).values():
            cfg = getattr(eng, "config", None)
            if cfg is not None and float(cfg.max_secs_left) > max_s:
                max_s = float(cfg.max_secs_left)
        if getattr(self, "enable_inplay_maker_shadow", False):
            by_sym = getattr(self, "inplay_maker_configs_by_sym", {})
            for cfgs in by_sym.values():
                for c in cfgs:
                    if float(c.max_secs_left) > max_s:
                        max_s = float(c.max_secs_left)
            for c in getattr(self, "inplay_maker_configs", ()):
                if float(c.max_secs_left) > max_s:
                    max_s = float(c.max_secs_left)
        return max_s

    def _signal_inplay_wakeup(self) -> None:
        if not self.enable_inplay_shadow:
            return
        now = time.time()
        secs_left = ((int(now) // 300) + 1) * 300 - now
        max_wake = self._inplay_max_secs_left() + 1.0
        min_wake = 0.2 if self.enable_inplay_maker_shadow else 4.5
        if min_wake <= secs_left <= max_wake:
            self._inplay_wakeup.set()

    @staticmethod
    def _lookup_10s_prior(
        dq: deque[tuple[float, float]], now: float, *, min_age: float = 7.0, max_age: float = 25.0
    ) -> float | None:
        """Find causal sample closest to now - 10s within [now - max_age, now - min_age]."""
        target = now - 10.0
        best_val: float | None = None
        best_dist = float("inf")
        for ts, val in dq:
            age = now - ts
            if min_age <= age <= max_age:
                dist = abs(ts - target)
                if dist < best_dist:
                    best_dist = dist
                    best_val = val
        return best_val

    def _record_and_get_10s_spot_ret_bps(
        self, sym: str, now: float, live_eff_px: float
    ) -> float | None:
        hist: dict[str, deque[tuple[float, float]]] | None = getattr(
            self, "_inplay_spot_hist", None
        )
        if hist is None:
            hist = {}
            self._inplay_spot_hist = hist
        dq = hist.get(sym)
        if dq is None:
            dq = deque(maxlen=256)
            hist[sym] = dq
        dq.append((now, float(live_eff_px)))
        while dq and (now - dq[0][0]) > 35.0:
            dq.popleft()
        prior = self._lookup_10s_prior(dq, now)
        if prior is None or prior <= 0.0:
            return None
        return (float(live_eff_px) - prior) / prior * 10000.0

    def _record_and_get_10s_clob_mid_chg(
        self, slug: str, now: float, up_mid: float
    ) -> float | None:
        hist: dict[str, deque[tuple[float, float]]] | None = getattr(
            self, "_inplay_mid_hist", None
        )
        if hist is None:
            hist = {}
            self._inplay_mid_hist = hist
        if slug not in hist and len(hist) >= 64:
            hist.pop(next(iter(hist)))
        dq = hist.get(slug)
        if dq is None:
            dq = deque(maxlen=256)
            hist[slug] = dq
        dq.append((now, float(up_mid)))
        while dq and (now - dq[0][0]) > 35.0:
            dq.popleft()
        prior = self._lookup_10s_prior(dq, now)
        if prior is None:
            return None
        return float(up_mid) - prior

    def _align_perp_window(
        self,
        sym: str,
        sub_s: pd.DataFrame,
        spot_arr: BarWindowArrays,
        *,
        target_ts: pd.Timestamp | None,
    ) -> tuple[PerpWindowArrays, bool]:
        perp_df = self.perp_bars.get(sym)
        perp_closed = True
        perp_arr: PerpWindowArrays | None = None
        if perp_df is not None and len(perp_df) >= 55:
            if target_ts is not None:
                sub_p = perp_df.loc[perp_df["open_time"] <= target_ts].tail(70)
                if sub_p.empty or pd.Timestamp(sub_p["open_time"].iloc[-1]) < target_ts:
                    pp = self.partial_perp_bars.get(sym)
                    if pp is not None and pd.Timestamp(pp["open_time"]) == target_ts:
                        sub_p = pd.concat([sub_p, pd.DataFrame([pp])], ignore_index=True)
                        perp_closed = False
            else:
                sub_p = perp_df.tail(70)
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
        return perp_arr, perp_closed

    def _build_inplay_arrays(
        self,
        sym: str,
        window_start_ts: int,
        *,
        secs_left: float | None = None,
    ) -> tuple[BarWindowArrays, PerpWindowArrays] | None:
        """Return cached O(1) 66-bar NumPy arrays for inplay scoring.

        - Final 60s (and default ``secs_left=None``): strictly aligned to ``[T+180, T+240)``
          so the t=60s LightGBM feature layout matches offline training 1-to-1.
        - Mid-tail (``secs_left > 60s``): if ``T+180`` is not formed yet, returns the latest
          66 strictly closed 1m bars (cached per closed-bar epoch) for causal EWMA volatility.
        """
        spot_df = self.bars.get(sym)
        if spot_df is None or len(spot_df) < 61:
            return None

        target_ts = pd.to_datetime(window_start_ts + 180, unit="s", utc=True)

        # Mid-tail path (> 60s left): T+180 bar does not exist yet when secs_left > 120s
        if secs_left is not None and secs_left > 60.0:
            last_closed_ts = pd.Timestamp(spot_df["open_time"].iloc[-1])
            if last_closed_ts < target_ts:
                last_ep = int(last_closed_ts.timestamp())
                mid_cache: dict[str, tuple[int, BarWindowArrays, PerpWindowArrays]] | None = (
                    getattr(self, "_inplay_mid_bar_cache", None)
                )
                if mid_cache is None:
                    mid_cache = {}
                    self._inplay_mid_bar_cache = mid_cache
                cached_mid = mid_cache.get(sym)
                if cached_mid is not None and cached_mid[0] == last_ep:
                    return cached_mid[1], cached_mid[2]
                sub_s = spot_df.tail(66)
                if len(sub_s) < 61:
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
                perp_arr, _ = self._align_perp_window(sym, sub_s, spot_arr, target_ts=None)
                mid_cache[sym] = (last_ep, spot_arr, perp_arr)
                return spot_arr, perp_arr

        cache_key = (sym, window_start_ts)
        cached = self._inplay_bar_cache.get(cache_key)
        if cached is not None and cached[2]:
            return cached[0], cached[1]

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
        perp_arr, perp_closed = self._align_perp_window(sym, sub_s, spot_arr, target_ts=target_ts)

        self._inplay_bar_cache[cache_key] = (spot_arr, perp_arr, spot_closed and perp_closed)
        return spot_arr, perp_arr

    def _live_eff_price(self, sym: str, now_ms: int) -> tuple[float | None, float]:
        """Return basis-corrected live Chainlink-equivalent price and Chainlink lag in seconds.

        Requires fresh Chainlink RTDS (<=4.5s) even when using Binance Spot - basis EMA,
        so silent Chainlink stalls never let the engine trade blind on a frozen oracle.
        """
        cl = self.chainlink_spot.get(sym)
        if cl is None or cl.value <= 0.0 or (now_ms - cl.recv_ms) > 4500:
            cl_lag_secs = (
                max(0.05, min(5.0, (now_ms - cl.recv_ms) / 1000.0)) if cl is not None else 5.0
            )
            return None, cl_lag_secs
        cl_lag_secs = max(0.05, min(5.0, (now_ms - cl.recv_ms) / 1000.0))
        sp = self.spot_book_mid.get(sym)
        basis = self.spot_cl_basis_ema.get(sym)
        if sp is not None and (now_ms - sp.recv_ms) <= 2500 and basis is not None:
            eff = sp.value - basis
            if eff > 0.0 and math.isfinite(eff):
                return eff, cl_lag_secs
        return cl.value, cl_lag_secs

    @staticmethod
    def _build_time_weighted_twap_points(
        twap_map: dict[int, float],
        cur_epoch: int,
        now: float,
    ) -> list[float]:
        """Build 1s step-function (forward-filled) TWAP60 series from sparse Chainlink ticks.

        Chainlink TWAP60 is time-weighted: a flat period with sparse packets still carries
        its full elapsed-second weight. Requires >=3 real packets before forward-filling so
        a single stale packet cannot fabricate coverage.
        """
        if not twap_map:
            return []
        sorted_items = sorted(twap_map.items())
        if len(sorted_items) < 3:
            return [v for _, v in sorted_items]
        end_sec = min(cur_epoch + 299, max(sorted_items[-1][0], int(now)))
        start_sec = max(cur_epoch + 240, sorted_items[0][0])
        if end_sec < start_sec:
            return [v for _, v in sorted_items]
        out: list[float] = []
        idx = 0
        n_items = len(sorted_items)
        cur_val = sorted_items[0][1]
        for sec in range(start_sec, end_sec + 1):
            while idx < n_items and sorted_items[idx][0] <= sec:
                cur_val = sorted_items[idx][1]
                idx += 1
            out.append(cur_val)
        return out[-59:]

    def _active_inplay_window_symbols(self, cur_epoch: int) -> set[str]:
        """Return distinct symbols with active (non-cancelled) Maker or Taker exposure in window."""
        active_syms: set[str] = set()
        ep_suffix = f"-{cur_epoch}"
        for (slug, _tier), st in self._inplay_maker_active.items():
            if slug.endswith(ep_suffix) and not st.get("cancelled"):
                sym = str(st.get("symbol") or "").upper()
                if sym:
                    active_syms.add(sym)
        for sym, eng in self.inplay_engines.items():
            slug = f"{SYMBOL_META[sym]['slug_prefix']}-{cur_epoch}"
            if eng.has_triggered(slug):
                active_syms.add(sym.upper())
        return active_syms

    def _record_inplay_loss_event(
        self, sym: str, *, reason: str, now: float | None = None
    ) -> None:
        """Apply 15m per-symbol cooldown and 30m global circuit breaker on correlated losses."""
        now_ts = time.time() if now is None else float(now)
        sym_u = sym.upper()
        sym_cd_secs = 900.0
        global_window_secs = 900.0
        global_cd_secs = 1800.0

        self._inplay_symbol_cooldown_until[sym_u] = max(
            float(self._inplay_symbol_cooldown_until.get(sym_u, 0.0)),
            now_ts + sym_cd_secs,
        )
        self._inplay_recent_losses.append((now_ts, sym_u))
        while (
            self._inplay_recent_losses
            and (now_ts - self._inplay_recent_losses[0][0]) > global_window_secs
        ):
            self._inplay_recent_losses.popleft()

        recent_syms = sorted({s for _, s in self._inplay_recent_losses})
        LOG.warning(
            "[INPLAY RISK] %s 触发单币冷静期 15m (%s) | 近15m受创币种=%s",
            sym_u,
            reason,
            ",".join(recent_syms),
        )
        if len(recent_syms) >= 2:
            prev_until = float(self._inplay_global_cooldown_until)
            self._inplay_global_cooldown_until = max(prev_until, now_ts + global_cd_secs)
            if now_ts >= prev_until:
                LOG.warning(
                    "[INPLAY CIRCUIT] 触发全币种极端波动熔断 30m | 触发币种=%s (%s)",
                    ",".join(recent_syms),
                    reason,
                )
                if self.notifier.enabled:
                    self.notifier.enqueue(
                        format_inplay_circuit_breaker_msg(
                            symbols=recent_syms,
                            pause_mins=int(global_cd_secs // 60),
                            reason=reason,
                        )
                    )

    def _note_inplay_guard_block(self, sym: str, cur_epoch: int, reason: str) -> None:
        """Count distinct blocked (symbol, window, reason) events without tick-rate inflation."""
        seen: set[tuple[str, int, str]] = getattr(self, "_inplay_guard_seen", None)
        if seen is None:
            seen = set()
            self._inplay_guard_seen = seen
        key = (sym, cur_epoch, reason)
        if key in seen:
            return
        if len(seen) > 512:
            seen.clear()
        seen.add(key)
        self._inplay_guard_counts[reason] = int(self._inplay_guard_counts.get(reason, 0)) + 1

    def _live_intrabar_vol_state(
        self,
        sym: str,
        spot_arr: BarWindowArrays,
        known_twap_points: list[float],
    ) -> tuple[float, float, float, float]:
        """Compute (sig_30m, live_sig_1m, bar_range_pct, vol_spike_ratio) with real-time ticks.

        Takes max(current forming 1m bar range, last closed 1m bar range) so the T-60s minute
        rollover cannot blind the extreme-volatility guard after a violent preceding minute.
        """
        sc = spot_arr.close
        lr = np.log(sc[1:] / np.maximum(sc[:-1], 1e-12))
        sig_30m = max(float(np.std(lr[-30:], ddof=1)), 1e-4) if len(lr) >= 3 else 1e-4
        sig_5m = max(float(np.std(lr[-5:], ddof=1)), 1e-4) if len(lr) >= 3 else sig_30m

        bar_range_pct = 0.0
        if len(spot_arr.open) >= 1:
            c_open = float(spot_arr.open[-1])
            c_high = float(spot_arr.high[-1])
            c_low = float(spot_arr.low[-1])
            if c_open > 0.0 and c_high >= c_low > 0.0:
                bar_range_pct = max(bar_range_pct, (c_high - c_low) / c_open)
        partial = self.partial_bars.get(sym)
        if partial is not None:
            p_open = float(partial.get("open") or 0.0)
            p_high = float(partial.get("high") or 0.0)
            p_low = float(partial.get("low") or 0.0)
            if p_open > 0.0 and p_high >= p_low > 0.0:
                bar_range_pct = max(bar_range_pct, (p_high - p_low) / p_open)
        # Parkinson range-based 1m volatility estimator: (H - L) / (O * sqrt(4 * ln(2)))
        parkinson_1m = bar_range_pct / 1.6651092223153954 if bar_range_pct > 0.0 else 0.0

        twap_sig_1m = 0.0
        if len(known_twap_points) >= 5:
            pts = np.asarray(known_twap_points[-20:], dtype=np.float64)
            if np.all(pts > 0.0):
                dlr = np.diff(np.log(pts))
                if len(dlr) >= 4:
                    twap_sig_1m = float(np.std(dlr, ddof=1)) * math.sqrt(60.0)

        live_sig_1m = max(sig_5m, parkinson_1m, twap_sig_1m, 1e-4)
        vol_spike_ratio = live_sig_1m / max(sig_30m, 1e-4)
        return sig_30m, live_sig_1m, bar_range_pct, vol_spike_ratio

    def _check_extreme_market_guard(
        self,
        sym: str,
        *,
        now: float,
        now_ms: int,
        sig_30m: float,
        live_sig_1m: float,
        bar_range_pct: float,
        vol_spike_ratio: float,
    ) -> str | None:
        """Return guard reason string if extreme market volatility/shock blocks new entries."""
        sym_u = sym.upper()
        if now < float(getattr(self, "_inplay_global_cooldown_until", 0.0)):
            return "global_circuit"
        if now < float(getattr(self, "_inplay_symbol_cooldown_until", {}).get(sym_u, 0.0)):
            return "symbol_cooldown"
        if macro_event_status(int(now)).in_shock_window:
            return "macro_shock"

        is_major = sym_u in MAJOR_INPLAY_SYMBOLS
        max_range = 0.0065 if is_major else 0.0120
        if bar_range_pct > max_range:
            return "intrabar_range"
        if vol_spike_ratio > 3.5:
            return "vol_spike"

        sp = self.spot_book_mid.get(sym_u)
        cl = self.chainlink_spot.get(sym_u)
        basis = self.spot_cl_basis_ema.get(sym_u)
        if (
            sp is not None
            and cl is not None
            and basis is not None
            and cl.value > 0.0
            and (now_ms - sp.recv_ms) <= 3000
            and (now_ms - cl.recv_ms) <= 3000
        ):
            basis_dev = abs(sp.value - cl.value - basis) / cl.value
            max_basis_dev = 0.0020 if is_major else 0.0035
            if basis_dev > max_basis_dev:
                return "basis_blowout"

        if sym_u != "BTC":
            btc_range = 0.0
            btc_partial = self.partial_bars.get("BTC")
            if btc_partial is not None:
                b_open = float(btc_partial.get("open") or 0.0)
                b_high = float(btc_partial.get("high") or 0.0)
                b_low = float(btc_partial.get("low") or 0.0)
                if b_open > 0.0 and b_high >= b_low > 0.0:
                    btc_range = max(btc_range, (b_high - b_low) / b_open)
            btc_df = self.bars.get("BTC")
            if btc_df is not None and not btc_df.empty:
                last_b = btc_df.iloc[-1]
                bo = float(last_b.get("open") or 0.0)
                bh = float(last_b.get("high") or 0.0)
                bl = float(last_b.get("low") or 0.0)
                if bo > 0.0 and bh >= bl > 0.0:
                    btc_range = max(btc_range, (bh - bl) / bo)
            if btc_range > 0.0060:
                return "btc_shock"
            if btc_range > 0.0 and btc_df is not None and len(btc_df) >= 31:
                bc = btc_df["close"].tail(31).to_numpy(dtype=np.float64)
                blr = np.log(bc[1:] / np.maximum(bc[:-1], 1e-12))
                btc_sig30 = max(float(np.std(blr[-30:], ddof=1)), 1e-4)
                btc_park = btc_range / 1.6651092223153954
                if (btc_park / btc_sig30) > 3.5:
                    return "btc_shock"

        _ = (sig_30m, live_sig_1m)
        return None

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
        up_book: LiveBook,
        dn_book: LiveBook,
        open_ref: float | None,
        open_ref_reliable: bool,
        live_eff_px: float,
        known_twap_points: list[float],
        cl_lag_secs: float,
        sig_30m: float,
        live_sig_1m: float,
        extreme_reason: str | None,
        now_mono: float,
        btc_lead_bps: float | None = None,
        spot_ofi_10s: float | None = None,
        perp_ofi_10s: float | None = None,
        allow_new_placement: bool = True,
        new_block_reason: str = "window_cap",
    ) -> None:
        """Place, cancel, fill-track, and salvage 0%-fee passive maker shadow bids."""
        by_sym: dict[str, tuple[InPlayMakerShadowConfig, ...]] = getattr(
            self, "inplay_maker_configs_by_sym", {}
        )
        configs: tuple[InPlayMakerShadowConfig, ...] = by_sym.get(
            sym, getattr(self, "inplay_maker_configs", (self.inplay_maker_config,))
        )
        quiet_tg = bool(getattr(self, "telegram_quiet_shadow", False))
        up_best_bid = up_book.best_bid()
        up_best_ask = up_book.best_ask()
        dn_best_bid = dn_book.best_bid()
        dn_best_ask = dn_book.best_ask()

        for cfg in configs:
            tier = cfg.tier
            akey = (slug, tier)
            active = self._inplay_maker_active.get(akey)
            if active is None and self.store.has_inplay_maker(slug, tier=tier):
                existing = self.store.get_inplay_maker(slug, tier=tier)
                if existing is not None:
                    active = {
                        "symbol": str(existing["symbol"]),
                        "tier": str(existing.get("tier") or tier),
                        "side": str(existing["side"]),
                        "limit_price": float(existing["limit_price"]),
                        "shares": float(existing["shares"] or 0.0),
                        "stake_usdc": float(existing["stake_usdc"]),
                        "p_fair": float(existing["p_fair"]),
                        "touched": bool(existing["touched"]),
                        "strict_filled": bool(existing["strict_filled"]),
                        "cancelled": bool(existing.get("cancelled")),
                        "salvaged": bool(existing.get("salvaged")),
                        "filled_mono": 0.0,
                        "min_seen_ask": (
                            float(existing["min_seen_ask"])
                            if existing["min_seen_ask"] is not None
                            else 1.0
                        ),
                    }
                    self._inplay_maker_active[akey] = active

            if active is not None:
                cur_ask = up_best_ask if active["side"] == "YES" else dn_best_ask
                if cur_ask is not None and cur_ask > 0.0:
                    if active["cancelled"]:
                        if cur_ask < float(active["min_seen_ask"]) - 1e-9:
                            active["min_seen_ask"] = cur_ask
                            self.store.update_inplay_maker_min_ask(
                                slug, tier=tier, min_seen_ask=cur_ask
                            )
                        continue

                    lim = float(active["limit_price"])
                    # 1. Check realistic fill BEFORE dynamic cancel (zero look-ahead bias)
                    touched = cur_ask <= lim + 1e-9
                    strict = cur_ask < lim - 1e-9
                    improved_min = cur_ask < float(active["min_seen_ask"]) - 1e-9
                    new_touch = touched and not active["touched"]
                    new_strict = strict and not active["strict_filled"]
                    if improved_min or new_touch or new_strict:
                        active["min_seen_ask"] = min(float(active["min_seen_ask"]), cur_ask)
                        active["touched"] = active["touched"] or touched
                        active["strict_filled"] = active["strict_filled"] or strict
                        if new_strict:
                            active["filled_mono"] = now_mono
                        self.store.update_inplay_maker_fill(
                            slug,
                            tier=tier,
                            touched=touched,
                            strict_filled=strict,
                            min_seen_ask=cur_ask,
                            fill_secs_left=round(secs_left, 3),
                        )
                        if new_strict or new_touch:
                            tag = "STRICT" if strict else "TOUCH"
                            LOG.info(
                                "[INPLAY-MAKER %s FILL] %s | tier=%s side=%s "
                                "lim=%.2f cur_ask=%.3f t=%.1fs",
                                tag,
                                slug,
                                tier,
                                active["side"],
                                lim,
                                cur_ask,
                                secs_left,
                            )
                        if new_strict and self.notifier.enabled and not quiet_tg:
                            self.notifier.enqueue(
                                format_inplay_maker_fill_msg(
                                    row=active,
                                    cur_ask=cur_ask,
                                    fill_secs_left=secs_left,
                                )
                            )
                elif active["cancelled"]:
                    continue

                # 2. Pre-fill remediation: dynamic cancel if thesis deteriorates before fill
                if not active["strict_filled"]:
                    cancel_reason: str | None = extreme_reason
                    p_hold_now: float | None = None
                    if (
                        cancel_reason is None
                        and sym.upper() != "BTC"
                        and btc_lead_bps is not None
                        and math.isfinite(btc_lead_bps)
                        and cfg.btc_conflict_cancel_bps > 0.0
                    ):
                        if active["side"] == "NO" and btc_lead_bps >= cfg.btc_conflict_cancel_bps:
                            cancel_reason = "btc_divergence"
                        elif (
                            active["side"] == "YES"
                            and btc_lead_bps <= -cfg.btc_conflict_cancel_bps
                        ):
                            cancel_reason = "btc_divergence"
                    if (
                        cancel_reason is None
                        and open_ref_reliable
                        and open_ref is not None
                        and open_ref > 0.0
                    ):
                        p_hold_now, _z_now, spot_agrees_now = compute_inplay_side_win_prob(
                            side=active["side"],
                            secs_left=secs_left,
                            open_ref=open_ref,
                            live_eff_px=live_eff_px,
                            known_twap_points=known_twap_points,
                            cl_lag_secs=cl_lag_secs,
                            sig_30m_1m=sig_30m,
                            sig_5m_1m=live_sig_1m,
                            config=cfg,
                        )
                        lim = float(active["limit_price"])
                        if not spot_agrees_now:
                            cancel_reason = "spot_flip"
                        elif p_hold_now < max(cfg.cancel_p_min, lim + cfg.cancel_edge_floor):
                            cancel_reason = "edge_evaporated"
                    if cancel_reason is not None:
                        active["cancelled"] = True
                        self.store.mark_inplay_maker_cancelled(
                            slug,
                            tier=tier,
                            reason=cancel_reason,
                            cancel_secs_left=secs_left,
                        )
                        LOG.info(
                            "[INPLAY-MAKER CANCEL] %s | tier=%s side=%s lim=%.2f "
                            "reason=%s p_now=%s t=%.1fs",
                            slug,
                            tier,
                            active["side"],
                            float(active["limit_price"]),
                            cancel_reason,
                            f"{p_hold_now:.3f}" if p_hold_now is not None else "NA",
                            secs_left,
                        )
                    continue

                # 3. Post-fill remediation: in-play salvage exit on extreme reversal
                if (
                    active["strict_filled"]
                    and not active["salvaged"]
                    and secs_left >= cfg.salvage_min_secs_left
                    and (now_mono - float(active.get("filled_mono", 0.0)))
                    >= cfg.salvage_min_hold_secs
                    and open_ref_reliable
                    and open_ref is not None
                    and open_ref > 0.0
                ):
                    p_hold_now, _z_now, _ = compute_inplay_side_win_prob(
                        side=active["side"],
                        secs_left=secs_left,
                        open_ref=open_ref,
                        live_eff_px=live_eff_px,
                        known_twap_points=known_twap_points,
                        cl_lag_secs=cl_lag_secs,
                        sig_30m_1m=sig_30m,
                        sig_5m_1m=live_sig_1m,
                        config=cfg,
                    )
                    if p_hold_now <= cfg.salvage_p_max:
                        hold_book = up_book if active["side"] == "YES" else dn_book
                        hold_bids = [(lv.price, lv.size) for lv in hold_book.bid_levels(12)]
                        shares = float(active.get("shares") or 0.0)
                        if shares <= 0.0:
                            shares = float(active["stake_usdc"]) / max(
                                float(active["limit_price"]), 0.01
                            )
                        plan = walk_orderbook_sell(
                            hold_bids,
                            shares_to_sell=shares,
                            min_acceptable_net_px=p_hold_now + cfg.salvage_min_edge,
                            fee_rate=meta.fee_rate,
                            execution_buffer=0.01,
                            tick_size=meta.tick_size,
                        )
                        if plan is not None and plan.net_proceeds_usdc >= cfg.salvage_min_proceeds:
                            active["salvaged"] = True
                            self.store.mark_inplay_maker_salvaged(
                                slug,
                                tier=tier,
                                salvage_px=plan.avg_bid,
                                salvage_secs_left=secs_left,
                                salvage_net_usdc=plan.net_proceeds_usdc,
                            )
                            LOG.warning(
                                "[INPLAY-MAKER SALVAGE] %s | tier=%s side=%s lim=%.2f "
                                "p_hold=%.3f -> sell@%.3f net=%.2fu t=%.1fs",
                                slug,
                                tier,
                                active["side"],
                                float(active["limit_price"]),
                                p_hold_now,
                                plan.avg_bid,
                                plan.net_proceeds_usdc,
                                secs_left,
                            )
                            self._record_inplay_loss_event(sym, reason="maker_salvage")
                            if self.notifier.enabled and not quiet_tg:
                                self.notifier.enqueue(
                                    format_inplay_maker_salvage_msg(
                                        row=active,
                                        p_hold=p_hold_now,
                                        salvage_px=plan.avg_bid,
                                        salvage_net_usdc=plan.net_proceeds_usdc,
                                        secs_left=secs_left,
                                    )
                                )
                continue

            # No resting maker shadow order yet for this (window, tier): check placement
            if not (cfg.min_secs_left <= secs_left <= cfg.max_secs_left):
                continue
            if extreme_reason is not None:
                self._note_inplay_guard_block(sym, cur_epoch, extreme_reason)
                continue
            if not allow_new_placement:
                self._note_inplay_guard_block(sym, cur_epoch, new_block_reason)
                continue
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
                sig_5m_1m=live_sig_1m,
                up_best_bid=up_best_bid,
                up_best_ask=up_best_ask,
                down_best_bid=dn_best_bid,
                down_best_ask=dn_best_ask,
                fee_rate=meta.fee_rate,
                tick_size=meta.tick_size,
                config=cfg,
                btc_lead_bps=btc_lead_bps,
                spot_ofi_10s=spot_ofi_10s,
                perp_ofi_10s=perp_ofi_10s,
            )
            if quote is None:
                continue
            payload = {
                "tier": tier,
                "open_ref": quote.open_ref,
                "live_eff_px": quote.live_eff_px,
                "known_twap_secs": quote.known_twap_secs,
                "discount": cfg.discount,
                "p_min": cfg.p_min,
                "live_sig_1m": round(live_sig_1m, 6),
                "btc_lead_bps": round(btc_lead_bps, 2) if btc_lead_bps is not None else None,
                "spot_ofi_10s": round(spot_ofi_10s, 3) if spot_ofi_10s is not None else None,
                "perp_ofi_10s": round(perp_ofi_10s, 3) if perp_ofi_10s is not None else None,
            }
            row = {
                "slug": slug,
                "tier": tier,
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
                self._inplay_maker_active[akey] = {
                    "symbol": sym,
                    "tier": tier,
                    "side": quote.side,
                    "limit_price": quote.limit_price,
                    "shares": quote.shares,
                    "stake_usdc": quote.stake_usdc,
                    "p_fair": quote.p_fair,
                    "touched": False,
                    "strict_filled": False,
                    "cancelled": False,
                    "salvaged": False,
                    "filled_mono": 0.0,
                    "min_seen_ask": quote.best_ask,
                }
                _append_jsonl(
                    self.decisions_path,
                    {"record_type": "inplay_maker_shadow", **row, "payload": payload},
                )
                LOG.info(
                    "[INPLAY-MAKER BID] %s | tier=%s t=%.1fs side=%s z_v3=%.2f p_fair=%.3f "
                    "bid=%.3f ask=%.3f -> lim=%.2f (%.2fu, 0%% fee)",
                    slug,
                    tier,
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

            now = time.time()
            if now >= self.deadline_at:
                continue
            cur_epoch = (int(now) // 300) * 300
            secs_left = float(cur_epoch + 300) - now
            max_sec_loop = self._inplay_max_secs_left()
            min_sec_loop = 0.5 if self.enable_inplay_maker_shadow else 5.0
            if not (min_sec_loop <= secs_left <= max_sec_loop):
                continue

            now_mono = time.monotonic()
            now_ms = int(now * 1000)

            btc_lead_bps: float | None = None
            btc_ref_pair = self.cl_open_ref.get(("BTC", cur_epoch))
            if btc_ref_pair is not None and btc_ref_pair[1] and btc_ref_pair[0] > 0.0:
                btc_px, _ = self._live_eff_price("BTC", now_ms)
                if btc_px is not None and btc_px > 0.0:
                    btc_lead_bps = (btc_px - btc_ref_pair[0]) / btc_ref_pair[0] * 10000.0

            active_window_syms = self._active_inplay_window_symbols(cur_epoch)
            max_conc = max(
                1, int(getattr(self, "inplay_max_concurrent_symbols_per_window", 2))
            )

            # Evaluate symbols with active resting orders first (fastest cancel/salvage),
            # then rank candidates by absolute directional lead so strongest coins get window slots.
            scored_syms: list[tuple[int, float, str]] = []
            for s in self.inplay_symbols:
                if s.upper() in active_window_syms:
                    scored_syms.append((0, 0.0, s))
                else:
                    ref_p = self.cl_open_ref.get((s, cur_epoch))
                    px_p, _ = self._live_eff_price(s, now_ms)
                    if ref_p is not None and ref_p[1] and ref_p[0] > 0.0 and px_p is not None:
                        scored_syms.append((1, -abs(px_p - ref_p[0]) / ref_p[0], s))
                    else:
                        scored_syms.append((2, 0.0, s))
            scored_syms.sort()
            ordered_syms = [s for _, _, s in scored_syms]

            for sym in ordered_syms:
                engine = self.inplay_engines.get(sym)
                if engine is None:
                    continue
                is_active_sym = sym.upper() in active_window_syms
                if sym not in self.enabled_symbols and not is_active_sym:
                    continue
                eval_interval = 0.025 if is_active_sym else 0.15
                if (now_mono - self._inplay_last_eval_mono.get(sym, 0.0)) < eval_interval:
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
                books_stale = (
                    up_book is None
                    or dn_book is None
                    or (now_ms - up_book.updated_ms) > 2000
                    or (now_ms - dn_book.updated_ms) > 2000
                )
                books_bad = not books_stale and not books_are_consistent(up_book, dn_book)
                if books_stale or books_bad:
                    up_book, dn_book = await self._get_fresh_books(
                        http, meta, max_age_ms=0 if books_bad else 2000
                    )
                if up_book is None or dn_book is None:
                    continue
                if not books_are_consistent(up_book, dn_book):
                    self._note_inplay_guard_block(sym, cur_epoch, "book_desync")
                    continue
                now_ms = int(time.time() * 1000)
                clob_age_ms = max(now_ms - up_book.updated_ms, now_ms - dn_book.updated_ms)
                if clob_age_ms > 2000:
                    continue

                open_ref, open_ref_reliable = self.cl_open_ref.get((sym, cur_epoch), (None, False))
                live_eff_px, cl_lag_secs = self._live_eff_price(sym, now_ms)
                if live_eff_px is None:
                    continue

                spot_ret_10s_bps = self._record_and_get_10s_spot_ret_bps(sym, now, live_eff_px)
                up_best_bid = up_book.best_bid()
                up_best_ask = up_book.best_ask()
                clob_mid_chg_10s: float | None = None
                if (
                    up_best_bid is not None
                    and up_best_ask is not None
                    and up_best_bid > 0.0
                    and up_best_ask < 1.0
                ):
                    clob_mid_chg_10s = self._record_and_get_10s_clob_mid_chg(
                        slug, now, 0.5 * (up_best_bid + up_best_ask)
                    )

                arrs = self._build_inplay_arrays(sym, cur_epoch, secs_left=secs_left)
                if arrs is None:
                    continue
                spot_arr, perp_arr = arrs

                twap_map = self.cl_twap_1s.get((sym, cur_epoch), {})
                known_twap_points = self._build_time_weighted_twap_points(
                    twap_map, cur_epoch, now
                )

                sig_30m, live_sig_1m, bar_range_pct, vol_spike_ratio = (
                    self._live_intrabar_vol_state(sym, spot_arr, known_twap_points)
                )
                extreme_reason = self._check_extreme_market_guard(
                    sym,
                    now=now,
                    now_ms=now_ms,
                    sig_30m=sig_30m,
                    live_sig_1m=live_sig_1m,
                    bar_range_pct=bar_range_pct,
                    vol_spike_ratio=vol_spike_ratio,
                )

                sp_ofi_snap = self.spot_ofi[sym].snapshot(now_ms)
                pp_ofi_snap = self.perp_ofi[sym].snapshot(now_ms)
                spot_ofi_10s = (
                    float(sp_ofi_snap["ofi_10s_norm"])
                    if sp_ofi_snap is not None and int(sp_ofi_snap.get("age_ms", 9999)) <= 3000
                    else None
                )
                perp_ofi_10s = (
                    float(pp_ofi_snap["ofi_10s_norm"])
                    if pp_ofi_snap is not None and int(pp_ofi_snap.get("age_ms", 9999)) <= 3000
                    else None
                )
                btc_ofi_10s: float | None = None
                if sym != "BTC" and "BTC" in self.spot_ofi:
                    btc_ofi_snap = self.spot_ofi["BTC"].snapshot(now_ms)
                    if (
                        btc_ofi_snap is not None
                        and int(btc_ofi_snap.get("age_ms", 9999)) <= 3000
                    ):
                        btc_ofi_10s = float(btc_ofi_snap["ofi_10s_norm"])

                active_window_syms = self._active_inplay_window_symbols(cur_epoch)
                symbol_enabled = sym in self.enabled_symbols
                allow_new_sym = symbol_enabled and (
                    (sym.upper() in active_window_syms) or len(active_window_syms) < max_conc
                )
                new_block_reason = "symbol_disabled" if not symbol_enabled else "window_cap"

                if self.enable_inplay_maker_shadow:
                    self._update_maker_shadow_tick(
                        sym=sym,
                        slug=slug,
                        cur_epoch=cur_epoch,
                        secs_left=secs_left,
                        meta=meta,
                        up_book=up_book,
                        dn_book=dn_book,
                        open_ref=open_ref,
                        open_ref_reliable=open_ref_reliable,
                        live_eff_px=live_eff_px,
                        known_twap_points=known_twap_points,
                        cl_lag_secs=cl_lag_secs,
                        sig_30m=sig_30m,
                        live_sig_1m=live_sig_1m,
                        extreme_reason=extreme_reason,
                        now_mono=now_mono,
                        btc_lead_bps=btc_lead_bps,
                        spot_ofi_10s=spot_ofi_10s,
                        perp_ofi_10s=perp_ofi_10s,
                        allow_new_placement=allow_new_sym,
                        new_block_reason=new_block_reason,
                    )

                if taker_done or not (
                    engine.config.min_secs_left <= secs_left <= engine.config.max_secs_left
                ):
                    continue

                if not allow_new_sym:
                    self._note_inplay_guard_block(sym, cur_epoch, new_block_reason)
                    continue

                if extreme_reason is not None:
                    self._note_inplay_guard_block(sym, cur_epoch, extreme_reason)
                    self.inplay_last_status[sym] = {
                        "slug": slug,
                        "secs_left": round(secs_left, 3),
                        "action": "GUARD_SKIP",
                        "open_ref_reliable": open_ref_reliable,
                        "open_ref": open_ref,
                        "live_eff_px": live_eff_px,
                        "live_sig_1m": round(live_sig_1m, 6),
                        "bar_range_pct": round(bar_range_pct, 5),
                        "vol_spike_ratio": round(vol_spike_ratio, 2),
                        "skip_reason": f"extreme_guard:{extreme_reason}",
                        "updated_at": _utc_iso(now),
                    }
                    wkey = (sym, cur_epoch)
                    if (now_mono - self._inplay_last_watch_mono.get(wkey, 0.0)) >= 30.0:
                        self._inplay_last_watch_mono[wkey] = now_mono
                        LOG.warning(
                            "[INPLAY GUARD] %s | t=%.1fs reason=%s range=%.2f%% spike=%.2fx",
                            slug,
                            secs_left,
                            extreme_reason,
                            bar_range_pct * 100.0,
                            vol_spike_ratio,
                        )
                    continue

                cross_sym = "ETH" if sym == "BTC" else "BTC"
                cross_arrs = (
                    self._build_inplay_arrays(cross_sym, cur_epoch, secs_left=secs_left)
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
                        live_sig_1m=live_sig_1m,
                        spot_ret_10s_bps=spot_ret_10s_bps,
                        spot_ofi_10s=spot_ofi_10s,
                        perp_ofi_10s=perp_ofi_10s,
                        btc_ofi_10s=btc_ofi_10s,
                        clob_mid_chg_10s=clob_mid_chg_10s,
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
                    "live_sig_1m": round(live_sig_1m, 6),
                    "bar_range_pct": round(bar_range_pct, 5),
                    "vol_spike_ratio": round(vol_spike_ratio, 2),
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
                        "spot_cl_basis_ema": round(self.spot_cl_basis_ema.get(sym, 0.0), 6),
                        "spot_ret_10s_bps": (
                            round(spot_ret_10s_bps, 3) if spot_ret_10s_bps is not None else None
                        ),
                        "spot_ofi_10s": (
                            round(spot_ofi_10s, 4) if spot_ofi_10s is not None else None
                        ),
                        "perp_ofi_10s": (
                            round(perp_ofi_10s, 4) if perp_ofi_10s is not None else None
                        ),
                        "btc_ofi_10s": (
                            round(btc_ofi_10s, 4) if btc_ofi_10s is not None else None
                        ),
                        "clob_mid_chg_10s": (
                            round(clob_mid_chg_10s, 4) if clob_mid_chg_10s is not None else None
                        ),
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
                        if self.notifier.enabled and not getattr(
                            self, "telegram_quiet_shadow", False
                        ):
                            self.notifier.enqueue(format_inplay_trigger_msg(row=row))
                else:
                    wkey = (sym, cur_epoch)
                    if (now_mono - self._inplay_last_watch_mono.get(wkey, 0.0)) >= 30.0:
                        self._inplay_last_watch_mono[wkey] = now_mono
                        skip_txt = decision.skip_reason or ""
                        log_fn = (
                            LOG.debug
                            if (
                                skip_txt.startswith("开盘基准价")
                                or skip_txt.startswith("手续费率过高")
                            )
                            else LOG.info
                        )
                        log_fn(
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

