"""Window settlement polling and accounting (mixin)."""

from __future__ import annotations

import asyncio
import json
import time

import httpx

from ..execution import all_in_unit_cost
from ..notify import (
    format_inplay_maker_settlement_msg,
    format_inplay_settlement_msg,
    format_preopen_settlement_msg,
)
from .constants import GAMMA_MARKET_URL, LOG, is_low_balance_reason


class SettlementMixin:
    async def _fetch_slug_resolution(
        self, http: httpx.AsyncClient, slug: str
    ) -> bool | None:
        try:
            resp = await http.get(GAMMA_MARKET_URL.format(slug=slug))
            if resp.status_code != 200:
                return None
            d = resp.json()
            if d.get("closed") is not True:
                return None
            raw_prices = d.get("outcomePrices")
            prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
            if not isinstance(prices, list) or len(prices) != 2:
                return None
            p_up_final = float(prices[0])
            p_dn_final = float(prices[1])
            if max(p_up_final, p_dn_final) < 0.99:
                return None
            return p_up_final > p_dn_final
        except Exception as exc:
            LOG.debug("轮询结算 %s 失败: %s", slug, exc)
            return None

    async def settlement_loop(self, http: httpx.AsyncClient) -> None:
        while not self._stop_event.is_set():
            try:
                now_epoch = int(time.time())
                resolved_cache: dict[str, bool] = {}
                pending = self.store.unsettled_windows(now_epoch)
                for item in pending:
                    slug = item["slug"]
                    up_won = await self._fetch_slug_resolution(http, slug)
                    if up_won is None:
                        continue
                    resolved_cache[slug] = up_won
                    won: int | None = None
                    pnl_usdc: float | None = None
                    sym = item["symbol"]
                    strat = self.strategies.get(sym)

                    if item["action"] == "TRADE":
                        side = item["side"]
                        is_win = (side == "YES" and up_won) or (side == "NO" and not up_won)
                        won = int(is_win)
                        shares = float(item["shares"] or 0.0)
                        avg_px = float(item["avg_fill_price"] or item["ask_price"] or 0.5)
                        fee_rate = float(item["fee_rate"])
                        unit_cost = all_in_unit_cost(avg_px, fee_rate)
                        cost_total = shares * unit_cost
                        pnl_usdc = round((shares * 1.0 - cost_total) if is_win else -cost_total, 4)
                        override_pnl = await self._on_settled_trade(
                            item=item,
                            up_won=up_won,
                            is_win=is_win,
                            pnl_usdc=pnl_usdc,
                        )
                        if override_pnl is not None:
                            pnl_usdc = round(float(override_pnl), 4)
                        if strat is not None:
                            strat.tracker.record(
                                float(item["ask_price"]),
                                is_win,
                                p_model=(
                                    float(item["p_model"]) if item["p_model"] is not None else None
                                ),
                                round_id=slug,
                            )
                        LOG.info(
                            "[SETTLE TRADE] %s | up_won=%s side=%s -> %s | pnl=%+.3fu",
                            slug,
                            up_won,
                            side,
                            "WIN" if is_win else "LOSS",
                            pnl_usdc,
                        )
                    elif item["action"] == "SHADOW":
                        side = item["side"]
                        if side in ("YES", "NO") and item["shares"]:
                            is_win = (side == "YES" and up_won) or (side == "NO" and not up_won)
                            won = int(is_win)
                            shares = float(item["shares"] or 0.0)
                            avg_px = float(item["avg_fill_price"] or item["ask_price"] or 0.5)
                            fee_rate = float(item["fee_rate"])
                            unit_cost = all_in_unit_cost(avg_px, fee_rate)
                            cost_total = shares * unit_cost
                            pnl_usdc = round(
                                (shares * 1.0 - cost_total) if is_win else -cost_total, 4
                            )
                            LOG.info(
                                "[SETTLE SHADOW] %s | up=%s side=%s -> %s | hypo=%+.3fu (%s)",
                                slug,
                                up_won,
                                side,
                                "WIN" if is_win else "LOSS",
                                pnl_usdc,
                                item.get("skip_reason") or "-",
                            )
                        else:
                            LOG.debug("[SETTLE SHADOW] %s | up_won=%s (无头寸字段)", slug, up_won)
                    else:
                        # Shadow recovery update if Bayesian tracker is enabled
                        try:
                            payload = json.loads(item["payload_json"])
                            sh = payload.get("shadow_obs")
                            if sh and len(sh) == 4:
                                strat.record_shadow_outcome(
                                    str(sh[0]),
                                    sh[1],
                                    float(sh[2]),
                                    float(sh[3]),
                                    up_won=up_won,
                                )
                        except Exception:
                            pass
                        LOG.debug("[SETTLE SKIP ] %s | up_won=%s", slug, up_won)

                    self.store.settle_window(slug, up_won=up_won, won=won, pnl_usdc=pnl_usdc)
                    if self.notifier.enabled and pnl_usdc is not None:
                        if item["action"] == "TRADE":
                            cum_pnl, w_cnt, l_cnt = self._notify_trade_cum_stats(sym)
                            self.notifier.enqueue(
                                format_preopen_settlement_msg(
                                    item=item,
                                    up_won=up_won,
                                    is_win=bool(won),
                                    pnl_usdc=pnl_usdc,
                                    mode_tag=self._log_tag(),
                                    cum_pnl_usdc=cum_pnl,
                                    cum_wins=w_cnt,
                                    cum_losses=l_cnt,
                                    collateral_usdc=self._notify_collateral_usdc(),
                                    is_shadow=False,
                                )
                            )
                        elif (
                            item["action"] == "SHADOW"
                            and won is not None
                            and not is_low_balance_reason(item.get("skip_reason"))
                        ):
                            st_sym = (self.store.summary().get("by_symbol") or {}).get(sym) or {}
                            sh_w = int(st_sym.get("shadow_wins") or 0)
                            sh_l = int(st_sym.get("shadow_losses") or 0)
                            sh_raw_pnl = st_sym.get("shadow_pnl_usdc")
                            sh_cum_pnl = float(sh_raw_pnl) if sh_raw_pnl is not None else 0.0
                            self.notifier.enqueue(
                                format_preopen_settlement_msg(
                                    item=item,
                                    up_won=up_won,
                                    is_win=bool(won),
                                    pnl_usdc=pnl_usdc,
                                    mode_tag=self._log_tag(),
                                    cum_pnl_usdc=sh_cum_pnl,
                                    cum_wins=sh_w,
                                    cum_losses=sh_l,
                                    collateral_usdc=self._notify_collateral_usdc(),
                                    is_shadow=True,
                                    shadow_reason=item.get("skip_reason"),
                                )
                            )

                # Settle any triggered in-play shadow trades (Module A / Module B)
                pending_ip = self.store.unsettled_inplay_trades(now_epoch)
                for ip in pending_ip:
                    slug = ip["slug"]
                    up_won = resolved_cache.get(slug)
                    if up_won is None:
                        up_won = await self._fetch_slug_resolution(http, slug)
                    if up_won is None:
                        continue

                    salvage_delta = 0.0
                    if ip["salvage_side"] and ip["salvage_shares"]:
                        old_won = (ip["salvage_side"] == "YES" and up_won) or (
                            ip["salvage_side"] == "NO" and not up_won
                        )
                        hold_payout = float(ip["salvage_shares"]) if old_won else 0.0
                        salvage_delta = float(ip["salvage_net_proceeds"] or 0.0) - hold_payout

                    snipe_won: int | None = None
                    snipe_pnl = 0.0
                    if ip["snipe_side"] and ip["snipe_shares"]:
                        s_won = (ip["snipe_side"] == "YES" and up_won) or (
                            ip["snipe_side"] == "NO" and not up_won
                        )
                        snipe_won = int(s_won)
                        s_shares = float(ip["snipe_shares"])
                        s_avg = float(ip["snipe_avg_price"] or 0.5)
                        s_unit = all_in_unit_cost(s_avg, float(ip["fee_rate"] or 0.01))
                        s_cost = s_shares * s_unit
                        snipe_pnl = (s_shares - s_cost) if s_won else -s_cost

                    self.store.settle_inplay_trade(
                        slug,
                        up_won=up_won,
                        snipe_won=snipe_won,
                        salvage_delta_pnl=salvage_delta,
                        snipe_pnl=snipe_pnl,
                    )
                    if snipe_won == 0:
                        self._record_inplay_loss_event(str(ip["symbol"]), reason="taker_loss")
                    LOG.info(
                        "[SETTLE %s] %s | up_won=%s snipe=%s(%s) | "
                        "salv_delta=%+.3fu snipe_pnl=%+.3fu total=%+.3fu",
                        ip["module"],
                        slug,
                        up_won,
                        ip["snipe_side"] or "NONE",
                        "WIN" if snipe_won == 1 else ("LOSS" if snipe_won == 0 else "NA"),
                        salvage_delta,
                        snipe_pnl,
                        salvage_delta + snipe_pnl,
                    )
                    if self.notifier.enabled and not getattr(self, "telegram_quiet_shadow", False):
                        self.notifier.enqueue(
                            format_inplay_settlement_msg(
                                ip=ip,
                                up_won=up_won,
                                snipe_won=snipe_won,
                                salvage_delta=salvage_delta,
                                snipe_pnl=snipe_pnl,
                            )
                        )

                # Settle any 0%-fee passive maker shadow bids (multi-tier)
                pending_mk = self.store.unsettled_inplay_makers(now_epoch)
                for mk in pending_mk:
                    slug = mk["slug"]
                    tier = str(mk.get("tier") or "d5c")
                    up_won = resolved_cache.get(slug)
                    if up_won is None:
                        up_won = await self._fetch_slug_resolution(http, slug)
                        if up_won is not None:
                            resolved_cache[slug] = up_won
                    if up_won is None:
                        continue
                    won_bool = (mk["side"] == "YES" and up_won) or (
                        mk["side"] == "NO" and not up_won
                    )
                    shares = float(mk["shares"] or 0.0)
                    stake = float(mk["stake_usdc"] or 0.0)
                    filled_pnl = (shares - stake) if won_bool else -stake
                    is_cancelled = int(mk.get("cancelled") or 0) == 1
                    is_salvaged = int(mk.get("salvaged") or 0) == 1
                    is_strict = int(mk["strict_filled"] or 0) == 1
                    is_touch = int(mk["touched"] or 0) == 1
                    if is_cancelled:
                        pnl_strict = 0.0
                        pnl_touch = 0.0
                        pnl_rescued = 0.0
                    elif is_strict and is_salvaged:
                        pnl_strict = filled_pnl
                        pnl_touch = filled_pnl if is_touch else 0.0
                        pnl_rescued = float(mk.get("salvage_net_usdc") or 0.0) - stake
                    else:
                        pnl_strict = filled_pnl if is_strict else 0.0
                        pnl_touch = filled_pnl if is_touch else 0.0
                        pnl_rescued = pnl_strict
                    self.store.settle_inplay_maker(
                        slug,
                        tier=tier,
                        up_won=up_won,
                        won=int(won_bool),
                        pnl_strict_usdc=pnl_strict,
                        pnl_touch_usdc=pnl_touch,
                        pnl_rescued_usdc=pnl_rescued,
                    )
                    self._inplay_maker_active.pop((slug, tier), None)
                    if is_strict and not is_cancelled and not is_salvaged and not won_bool:
                        self._record_inplay_loss_event(str(mk["symbol"]), reason="maker_loss")
                    log_fn = (
                        LOG.info
                        if (is_strict or is_touch or is_cancelled or is_salvaged)
                        else LOG.debug
                    )
                    log_fn(
                        "[SETTLE INPLAY-MAKER] %s | tier=%s up=%s side=%s lim=%.2f | "
                        "canc=%s salv=%s strict=%s(%+.3fu,resc=%+.3fu) touch=%s(%+.3fu)",
                        slug,
                        tier,
                        up_won,
                        mk["side"],
                        float(mk["limit_price"]),
                        is_cancelled,
                        is_salvaged,
                        is_strict,
                        pnl_strict,
                        pnl_rescued,
                        is_touch,
                        pnl_touch,
                    )
                    if (
                        self.notifier.enabled
                        and is_strict
                        and not is_cancelled
                        and not getattr(self, "telegram_quiet_shadow", False)
                    ):
                        self.notifier.enqueue(
                            format_inplay_maker_settlement_msg(
                                mk=mk,
                                up_won=up_won,
                                won=won_bool,
                                pnl_strict=pnl_strict,
                                pnl_rescued=pnl_rescued,
                            )
                        )

                # If past deadline and all pending settled (or waited > 7m past deadline), exit!
                if time.time() >= self.deadline_at:
                    remaining = self.store.unsettled_windows(now_epoch + 3600)
                    remaining_ip = self.store.unsettled_inplay_trades(now_epoch + 3600)
                    remaining_mk = self.store.unsettled_inplay_makers(now_epoch + 3600)
                    if (not remaining and not remaining_ip and not remaining_mk) or time.time() >= (
                        self.deadline_at + 420.0
                    ):
                        LOG.info("所有在途窗口已结算（或超过 7 分钟等待上限），运行结束。")
                        self._stop_event.set()
                        break
            except Exception:
                LOG.exception("结算循环发生未预期异常，15秒后继续重试")

            await asyncio.sleep(15.0)
