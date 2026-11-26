"""Gamma API (v1 + v2) & CLOB live orderbook scanner for Tail Certainty Sweep.

Key invariant:
Gamma API defaults to v1 events only. Every full-market scan MUST execute BOTH:
1. Default request (v1 events)
2. Explicit ``version=v2`` request (v2 events)
and deduplicate markets before verifying live CLOB orderbook bid/ask/depth.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from .config import TailSweepConfig
from .execution import (
    AskLevel,
    SweepFillPlan,
    plan_maker_limit_buy,
    walk_tail_ask_depth,
)
from .pricing import (
    evaluate_crypto_tail_safety,
    evaluate_price_stability,
    fetch_binance_spot_and_vol,
    fetch_clob_price_histories_batch,
    parse_crypto_contract,
)
from .whitelist import (
    CATEGORY_LABELS,
    UserWhitelist,
    classify_market_source,
    parse_gamma_fee_schedule,
    summarize_rules,
)

LOG = logging.getLogger("predict.strategies.tail_sweep.scanner")

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
GAMMA_MARKET_SLUG_URL = "https://gamma-api.polymarket.com/markets/slug/{slug}"
CLOB_BOOKS_URL = "https://clob.polymarket.com/books"
CLOB_BOOK_URL = "https://clob.polymarket.com/book"


@dataclass(frozen=True, slots=True)
class SweepCandidate:
    """Verified tail-certainty candidate ready for human review and one-click execution."""

    market_id: str
    slug: str
    event_slug: str
    event_title: str
    question: str
    description: str
    rule_summary: str
    protocol_version: str
    condition_id: str
    side: str
    outcome_label: str
    asset_id: str
    end_date_iso: str
    hours_to_expiry: float
    best_bid: float
    best_ask: float
    spread: float
    tick_size: float
    min_order_size: float
    neg_risk: bool
    fee_rate: float
    fee_exponent: int
    fee_type: str | None
    liquidity_usdc: float
    volume_usdc: float
    eligible_depth_usdc: float
    category: str
    category_label: str
    resolution_source: str | None
    matched_domain: str | None
    uma_status: str | None
    tags: tuple[str, ...]
    whitelist_reason: str
    warnings: tuple[str, ...]
    fill_plan: SweepFillPlan
    scanned_at: str
    spot_price: float | None = None
    strike_price: float | None = None
    contract_kind: str | None = None
    z_safety: float | None = None
    model_fair_prob: float | None = None
    model_edge: float | None = None
    range_6h: float | None = None
    dwell_hours: float | None = None

    @property
    def polymarket_url(self) -> str:
        return f"https://polymarket.com/event/{self.event_slug}"

    @property
    def candidate_key(self) -> str:
        return f"{self.slug}:{self.side}"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "market_id": self.market_id,
            "slug": self.slug,
            "event_slug": self.event_slug,
            "event_title": self.event_title,
            "question": self.question,
            "rule_summary": self.rule_summary,
            "protocol_version": self.protocol_version,
            "condition_id": self.condition_id,
            "side": self.side,
            "outcome_label": self.outcome_label,
            "asset_id": self.asset_id,
            "end_date_iso": self.end_date_iso,
            "hours_to_expiry": round(self.hours_to_expiry, 2),
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "spread": round(self.spread, 6),
            "tick_size": self.tick_size,
            "min_order_size": self.min_order_size,
            "neg_risk": self.neg_risk,
            "fee_rate": self.fee_rate,
            "fee_exponent": self.fee_exponent,
            "fee_type": self.fee_type,
            "liquidity_usdc": round(self.liquidity_usdc, 2),
            "volume_usdc": round(self.volume_usdc, 2),
            "eligible_depth_usdc": self.eligible_depth_usdc,
            "category": self.category,
            "category_label": self.category_label,
            "resolution_source": self.resolution_source,
            "matched_domain": self.matched_domain,
            "uma_status": self.uma_status,
            "tags": list(self.tags),
            "whitelist_reason": self.whitelist_reason,
            "warnings": list(self.warnings),
            "polymarket_url": self.polymarket_url,
            "net_profit_per_share": self.fill_plan.net_profit_per_share,
            "expected_net_roi": self.fill_plan.expected_net_roi,
            "annualized_apr": self.fill_plan.annualized_apr,
            "suggested_limit_price": str(self.fill_plan.limit_price),
            "suggested_shares": self.fill_plan.shares,
            "suggested_usdc": self.fill_plan.amount_usdc,
            "order_mode": self.fill_plan.order_mode,
            "spot_price": self.spot_price,
            "strike_price": self.strike_price,
            "contract_kind": self.contract_kind,
            "z_safety": self.z_safety,
            "model_fair_prob": self.model_fair_prob,
            "model_edge": self.model_edge,
            "range_6h": self.range_6h,
            "dwell_hours": self.dwell_hours,
            "scanned_at": self.scanned_at,
        }


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Output of a single v1 + v2 Gamma + CLOB sweep scan."""

    scanned_at: str
    duration_secs: float
    v1_events: int
    v2_events: int
    unique_markets: int
    clob_books_checked: int
    candidates: tuple[SweepCandidate, ...]
    funnel: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PreCandidate:
    market_id: str
    slug: str
    event_slug: str
    event_title: str
    question: str
    description: str
    protocol_version: str
    condition_id: str
    side: str
    outcome_label: str
    asset_id: str
    end_date_iso: str
    hours_to_expiry: float
    fee_rate: float
    fee_exponent: int
    fee_type: str | None
    fallback_tick_size: float
    fallback_min_order_size: float
    neg_risk: bool
    liquidity_usdc: float
    volume_usdc: float
    category: str
    resolution_source: str | None
    matched_domain: str | None
    uma_status: str | None
    tags: tuple[str, ...]
    whitelist_reason: str
    warnings: tuple[str, ...]


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # NaN guard


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def extract_asset_ids(market_raw: dict[str, Any]) -> list[str]:
    """Extract binary outcome asset IDs supporting both V1 (clobTokenIds) and V2 (positionIds)."""
    for key in ("positionIds", "clobTokenIds"):
        items = _parse_json_list(market_raw.get(key))
        ids = [str(x).strip() for x in items if x is not None and str(x).strip()]
        if len(ids) >= 2:
            return ids[:2]
    return []


def fetch_gamma_events_v1_v2(
    http: httpx.Client,
    *,
    config: TailSweepConfig,
    now_utc: datetime | None = None,
) -> tuple[list[tuple[str, dict[str, Any]]], int, int]:
    """Fetch open events from BOTH Gamma v1 (default) and Gamma v2 (``version=v2``)."""
    now = now_utc or datetime.now(UTC)
    # Give a 15-minute pad on server-side date query, then enforce strict (min_h, max_h) locally
    end_min = (now + timedelta(hours=max(config.min_hours_to_expiry - 0.25, 0.0))).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    end_max = (now + timedelta(hours=config.max_hours_to_expiry + 0.25)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    tagged_events: list[tuple[str, dict[str, Any]]] = []
    counts = {"v1": 0, "v2": 0}

    for version in ("v1", "v2"):
        offset = 0
        for _ in range(config.max_pages_per_version):
            params: dict[str, Any] = {
                "closed": "false",
                "active": "true",
                "limit": config.page_size,
                "offset": offset,
                "order": "liquidity",
                "ascending": "false",
                "end_date_min": end_min,
                "end_date_max": end_max,
            }
            if version == "v2":
                params["version"] = "v2"
            resp = http.get(GAMMA_EVENTS_URL, params=params)
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                break
            counts[version] += len(rows)
            for ev in rows:
                if isinstance(ev, dict):
                    tagged_events.append((version, ev))
            if len(rows) < config.page_size:
                break
            offset += config.page_size

    return tagged_events, counts["v1"], counts["v2"]


def fetch_clob_books_batch(
    http: httpx.Client,
    asset_ids: list[str],
    *,
    chunk_size: int = 50,
) -> dict[str, dict[str, Any]]:
    """Fetch live CLOB orderbooks in batches via ``POST /books`` (fallback to per-asset GET)."""
    unique_ids = list(dict.fromkeys(aid for aid in asset_ids if aid))
    books: dict[str, dict[str, Any]] = {}
    for start in range(0, len(unique_ids), chunk_size):
        chunk = unique_ids[start : start + chunk_size]
        payload = [{"token_id": aid} for aid in chunk]
        try:
            resp = http.post(CLOB_BOOKS_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("asset_id"):
                        books[str(item["asset_id"])] = item
                continue
        except Exception as exc:
            LOG.warning("批量拉取 CLOB 订单簿失败，降级逐个拉取: %s", exc)

        for aid in chunk:
            try:
                resp = http.get(CLOB_BOOK_URL, params={"token_id": aid})
                if resp.status_code == 200:
                    item = resp.json()
                    if isinstance(item, dict):
                        books[aid] = item
            except Exception:
                continue
    return books


def parse_clob_book(
    book_raw: dict[str, Any],
    *,
    fallback_tick_size: float = 0.01,
    fallback_min_order_size: float = 5.0,
) -> tuple[float | None, float | None, list[AskLevel], float, float, bool]:
    """Parse ``(best_bid, best_ask, asks, tick_size, min_order_size, neg_risk)`` from CLOB JSON."""
    bids_raw = book_raw.get("bids") or []
    asks_raw = book_raw.get("asks") or []

    bid_prices: list[float] = []
    for lv in bids_raw:
        if isinstance(lv, dict):
            px = _parse_float(lv.get("price"))
            sz = _parse_float(lv.get("size"))
            if px is not None and sz is not None and sz > 0:
                bid_prices.append(px)

    asks: list[AskLevel] = []
    for lv in asks_raw:
        if isinstance(lv, dict):
            px = _parse_float(lv.get("price"))
            sz = _parse_float(lv.get("size"))
            if px is not None and sz is not None and sz > 0 and 0.0 < px < 1.0:
                asks.append(AskLevel(price=px, size=sz))
    asks.sort(key=lambda x: x.price)

    best_bid = max(bid_prices) if bid_prices else None
    best_ask = asks[0].price if asks else None
    tick_size = _parse_float(book_raw.get("tick_size")) or fallback_tick_size
    min_order_size = _parse_float(book_raw.get("min_order_size")) or fallback_min_order_size
    neg_risk = bool(book_raw.get("neg_risk", False))
    return best_bid, best_ask, asks, tick_size, min_order_size, neg_risk


def fetch_market_by_slug(http: httpx.Client, slug: str) -> dict[str, Any]:
    """Fetch fresh Gamma metadata for a single market by slug."""
    resp = http.get(GAMMA_MARKET_SLUG_URL.format(slug=slug))
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError(f"Gamma 返回格式异常: {slug}")
    return data


def evaluate_events_with_books(
    tagged_events: list[tuple[str, dict[str, Any]]],
    *,
    config: TailSweepConfig,
    user_whitelist: UserWhitelist | None = None,
    book_fetcher: Any,
    spot_vol_fetcher: Any = None,
    history_fetcher: Any = None,
    now_utc: datetime | None = None,
    target_order_usdc: float | None = None,
    available_cash_usdc: float | None = None,
    v1_events_count: int = 0,
    v2_events_count: int = 0,
) -> ScanResult:
    """Pure-orchestration scan pipeline (injectable ``book_fetcher`` for offline unit tests)."""
    t0 = time.monotonic()
    now = now_utc or datetime.now(UTC)
    scanned_at = now.isoformat().replace("+00:00", "Z")
    funnel: Counter[str] = Counter()

    seen_market_ids: set[str] = set()
    pre_candidates: list[_PreCandidate] = []
    # Wide pre-filter pad so Gamma summary cache lag doesn't drop borderline 95c~98.5c books
    gamma_lo = max(config.min_price - 0.03, 0.50)
    gamma_hi = min(config.max_price + 0.015, 0.998)

    for version, ev in tagged_events:
        event_slug = str(ev.get("slug") or "").strip()
        event_title = str(ev.get("title") or "").strip()
        event_res_src = ev.get("resolutionSource")
        raw_tags = ev.get("tags") or []
        tags = tuple(
            str(t.get("slug") or t.get("label") or "").strip().lower()
            for t in raw_tags
            if isinstance(t, dict) and (t.get("slug") or t.get("label"))
        )

        for market in ev.get("markets") or []:
            if not isinstance(market, dict):
                continue
            mid = str(market.get("id") or market.get("slug") or "").strip()
            slug = str(market.get("slug") or "").strip()
            if not mid or not slug:
                continue
            if mid in seen_market_ids:
                funnel["dedup_skipped"] += 1
                continue
            seen_market_ids.add(mid)

            # 1. Tradable market state
            if (
                market.get("closed") is True
                or market.get("archived") is True
                or market.get("acceptingOrders") is False
                or market.get("enableOrderBook") is False
            ):
                funnel["drop_not_tradable"] += 1
                continue

            # 2. Time-to-settlement window: 6h < rem < 72h
            end_dt = _parse_iso_dt(market.get("endDate") or ev.get("endDate"))
            if end_dt is None:
                funnel["drop_no_end_date"] += 1
                continue
            hours_left = (end_dt - now).total_seconds() / 3600.0
            if not (config.min_hours_to_expiry < hours_left < config.max_hours_to_expiry):
                funnel["drop_time_window"] += 1
                continue

            # 3. Low-fee filter (rejects 5% markets like BTC 5m, sports_fees_v3, elections)
            fee_rate, fee_exp, _ = parse_gamma_fee_schedule(market)
            if fee_rate is None or fee_exp is None:
                funnel["drop_unknown_fee"] += 1
                continue
            if fee_exp not in config.allowed_fee_exponents:
                funnel["drop_fee_exponent"] += 1
                continue
            if fee_rate > config.max_fee_rate + 1e-12:
                funnel["drop_high_fee"] += 1
                continue

            # 4. Liquidity filter
            liq = (
                _parse_float(market.get("liquidityNum"))
                or _parse_float(market.get("liquidity"))
                or 0.0
            )
            vol = _parse_float(market.get("volumeNum")) or _parse_float(market.get("volume")) or 0.0
            if liq < config.min_liquidity_usdc:
                funnel["drop_low_liquidity"] += 1
                continue

            # 5. Binary outcomes & asset IDs (V1 clobTokenIds / V2 positionIds)
            asset_ids = extract_asset_ids(market)
            if len(asset_ids) < 2:
                funnel["drop_missing_assets"] += 1
                continue
            outcomes_raw = _parse_json_list(market.get("outcomes"))
            outcome_labels = [
                str(outcomes_raw[0]) if len(outcomes_raw) > 0 else "Yes",
                str(outcomes_raw[1]) if len(outcomes_raw) > 1 else "No",
            ]

            # 6. Gamma price pre-filter (check both YES/outcome0 and NO/outcome1)
            bb = _parse_float(market.get("bestBid"))
            ba = _parse_float(market.get("bestAsk"))
            op = _parse_json_list(market.get("outcomePrices"))
            p0 = _parse_float(op[0]) if len(op) > 0 else None
            p1 = _parse_float(op[1]) if len(op) > 1 else None

            candidate_sides: list[tuple[str, str, str]] = []
            # Outcome 0 (YES)
            y_ref = ba if ba is not None else (bb if bb is not None else p0)
            if y_ref is not None and gamma_lo <= y_ref <= gamma_hi:
                candidate_sides.append(("YES", outcome_labels[0], asset_ids[0]))
            # Outcome 1 (NO): implied bid/ask = (1 - yes_ask, 1 - yes_bid)
            n_ref = (
                round(1.0 - bb, 6)
                if bb is not None
                else (round(1.0 - ba, 6) if ba is not None else p1)
            )
            if n_ref is not None and gamma_lo <= n_ref <= gamma_hi:
                candidate_sides.append(("NO", outcome_labels[1], asset_ids[1]))

            if not candidate_sides:
                funnel["drop_gamma_price"] += 1
                continue

            # 7. Objective source whitelist & anti-UMA dispute guard
            question = str(market.get("question") or event_title).strip()
            description = str(market.get("description") or ev.get("description") or "").strip()
            res_source = str(market.get("resolutionSource") or event_res_src or "").strip() or None
            uma_status = str(market.get("umaResolutionStatus") or "").strip() or None

            verdict = classify_market_source(
                event_slug=event_slug,
                market_slug=slug,
                event_title=event_title,
                question=question,
                description=description,
                resolution_source=res_source,
                uma_status=uma_status,
                tags=tags,
                allowed_categories=config.categories,
                user_whitelist=user_whitelist,
                require_resolution_source=config.require_resolution_source,
            )
            if not verdict.allowed or verdict.category is None:
                funnel["drop_whitelist_uma"] += 1
                continue

            condition_id = str(market.get("conditionId") or "").strip()
            fallback_tick = _parse_float(market.get("orderPriceMinTickSize")) or 0.01
            fallback_min = _parse_float(market.get("orderMinSize")) or 5.0
            neg_risk = bool(market.get("negRisk", False))
            end_iso = end_dt.isoformat().replace("+00:00", "Z")

            for side, label, aid in candidate_sides:
                pre_candidates.append(
                    _PreCandidate(
                        market_id=mid,
                        slug=slug,
                        event_slug=event_slug or slug,
                        event_title=event_title or question,
                        question=question,
                        description=description,
                        protocol_version=version,
                        condition_id=condition_id,
                        side=side,
                        outcome_label=label,
                        asset_id=aid,
                        end_date_iso=end_iso,
                        hours_to_expiry=hours_left,
                        fee_rate=fee_rate,
                        fee_exponent=fee_exp,
                        fee_type=str(market.get("feeType") or "") or None,
                        fallback_tick_size=fallback_tick,
                        fallback_min_order_size=fallback_min,
                        neg_risk=neg_risk,
                        liquidity_usdc=liq,
                        volume_usdc=vol,
                        category=verdict.category,
                        resolution_source=res_source,
                        matched_domain=verdict.matched_domain,
                        uma_status=uma_status,
                        tags=tags,
                        whitelist_reason=verdict.reason,
                        warnings=verdict.warnings,
                    )
                )

    # Stage 2: Authoritative live CLOB orderbook verification
    asset_ids_to_check = [pc.asset_id for pc in pre_candidates]
    books = book_fetcher(asset_ids_to_check) if asset_ids_to_check else {}

    eff_target = target_order_usdc if target_order_usdc is not None else config.max_order_usdc
    eff_cash = (
        available_cash_usdc if available_cash_usdc is not None else max(eff_target * 2.0, 1000.0)
    )

    stage2_rows: list[
        tuple[_PreCandidate, float, float, float, float, float, bool, SweepFillPlan]
    ] = []
    for pc in pre_candidates:
        book_raw = books.get(pc.asset_id)
        if not isinstance(book_raw, dict):
            funnel["drop_no_clob_book"] += 1
            continue
        best_bid, best_ask, asks, tick_size, min_order_size, neg_risk = parse_clob_book(
            book_raw,
            fallback_tick_size=pc.fallback_tick_size,
            fallback_min_order_size=pc.fallback_min_order_size,
        )
        if best_bid is None or best_ask is None:
            funnel["drop_empty_book"] += 1
            continue
        # Strict requirement: best_bid & best_ask inside [min_p, max_p]
        min_px = config.macro_min_price if pc.category == "macro_econ" else config.min_price
        if not (
            min_px - 1e-12 <= best_bid <= config.max_price + 1e-12
            and min_px - 1e-12 <= best_ask <= config.max_price + 1e-12
        ):
            funnel["drop_clob_price"] += 1
            continue

        spread = best_ask - best_bid
        if spread < -1e-9 or spread > config.max_spread + 1e-12:
            funnel["drop_spread"] += 1
            continue

        if config.order_mode == "limit_maker":
            eligible_depth = sum(
                lv.price * lv.size for lv in asks if lv.price <= config.max_price + 1e-12
            )
            if eligible_depth < config.min_depth_usdc - 1e-9:
                funnel["drop_depth_or_net"] += 1
                continue
            plan = plan_maker_limit_buy(
                best_bid=best_bid,
                best_ask=best_ask,
                eligible_depth_usdc=eligible_depth,
                target_usdc=eff_target,
                available_cash_usdc=eff_cash,
                min_shares=min_order_size,
                tick_size=tick_size,
                hours_to_expiry=pc.hours_to_expiry,
                config=config,
            )
        else:
            plan = walk_tail_ask_depth(
                asks,
                target_usdc=eff_target,
                available_cash_usdc=eff_cash,
                min_shares=min_order_size,
                fee_rate=pc.fee_rate,
                tick_size=tick_size,
                hours_to_expiry=pc.hours_to_expiry,
                config=config,
                fee_exponent=pc.fee_exponent,
            )

        if plan is None:
            funnel["drop_depth_or_net"] += 1
            continue

        stage2_rows.append(
            (pc, best_bid, best_ask, spread, tick_size, min_order_size, neg_risk, plan)
        )

    # Stage 3: v2 Quant Guardrails (Binance spot+vol fat-tail pricer + 6h CLOB price stability)
    now_ts = int(now.timestamp())
    parsed_contracts = {
        pc.asset_id: parse_crypto_contract(pc.question)
        for pc, *_ in stage2_rows
        if pc.category == "crypto_expiry"
    }
    spot_vol_map: dict[str, tuple[float, float]] = {}
    if config.enable_crypto_spot_model and spot_vol_fetcher is not None:
        needed_syms = {c.symbol for c in parsed_contracts.values() if c is not None}
        if needed_syms:
            spot_vol_map = spot_vol_fetcher(needed_syms) or {}

    history_map: dict[str, list[dict[str, Any]]] = {}
    if config.enable_stability_filter and history_fetcher is not None and stage2_rows:
        history_map = history_fetcher([pc.asset_id for pc, *_ in stage2_rows]) or {}

    verified: list[SweepCandidate] = []
    for pc, best_bid, best_ask, spread, tick_size, min_order_size, neg_risk, plan in stage2_rows:
        spot_price: float | None = None
        strike_price: float | None = None
        contract_kind: str | None = None
        z_safety: float | None = None
        model_fair_prob: float | None = None
        model_edge: float | None = None
        range_6h: float | None = None
        dwell_hours: float | None = None

        # 3a. Causal 6h price stability & dwell-time check (anti-gamma-spike)
        if config.enable_stability_filter and history_fetcher is not None:
            hist_pts = history_map.get(pc.asset_id, [])
            floor_px = (
                config.macro_min_price if pc.category == "macro_econ" else config.min_price
            ) - 0.005
            stab = evaluate_price_stability(
                hist_pts,
                now_ts=now_ts,
                lookback_hours=config.stability_lookback_hours,
                max_range=config.max_stability_range,
                min_dwell_hours=config.min_dwell_hours,
                dwell_floor=floor_px,
            )
            if not stab.allowed:
                funnel["drop_stability_spike"] += 1
                continue
            range_6h = stab.range_window
            dwell_hours = stab.dwell_hours

        # 3b. Crypto spot + realized-vol Student-t fat-tail distance & EV check
        if (
            pc.category == "crypto_expiry"
            and config.enable_crypto_spot_model
            and spot_vol_fetcher is not None
        ):
            contract = parsed_contracts.get(pc.asset_id)
            if contract is None:
                funnel["drop_crypto_unparsed"] += 1
                continue
            sv = spot_vol_map.get(contract.symbol)
            if sv is None:
                funnel["drop_crypto_spot_unavailable"] += 1
                continue
            spot_px, sigma_h = sv
            safety = evaluate_crypto_tail_safety(
                contract,
                side=pc.side,
                spot=spot_px,
                sigma_h=sigma_h,
                hours_to_expiry=pc.hours_to_expiry,
                unit_cost=plan.unit_cost,
                min_z_european=config.min_crypto_z_european,
                min_z_barrier=config.min_crypto_z_barrier,
                min_fair_prob=config.min_model_fair_prob,
                min_model_edge=config.min_model_edge,
            )
            if not safety.allowed:
                funnel["drop_crypto_z_safety"] += 1
                continue
            spot_price = round(safety.spot, 4)
            strike_price = safety.strike
            contract_kind = safety.kind
            z_safety = safety.z_safety
            model_fair_prob = safety.p_fair
            model_edge = safety.model_edge

        verified.append(
            SweepCandidate(
                market_id=pc.market_id,
                slug=pc.slug,
                event_slug=pc.event_slug,
                event_title=pc.event_title,
                question=pc.question,
                description=pc.description,
                rule_summary=summarize_rules(pc.description),
                protocol_version=pc.protocol_version,
                condition_id=pc.condition_id,
                side=pc.side,
                outcome_label=pc.outcome_label,
                asset_id=pc.asset_id,
                end_date_iso=pc.end_date_iso,
                hours_to_expiry=pc.hours_to_expiry,
                best_bid=best_bid,
                best_ask=best_ask,
                spread=spread,
                tick_size=tick_size,
                min_order_size=min_order_size,
                neg_risk=neg_risk or pc.neg_risk,
                fee_rate=pc.fee_rate,
                fee_exponent=pc.fee_exponent,
                fee_type=pc.fee_type,
                liquidity_usdc=pc.liquidity_usdc,
                volume_usdc=pc.volume_usdc,
                eligible_depth_usdc=plan.eligible_depth_usdc,
                category=pc.category,
                category_label=CATEGORY_LABELS.get(pc.category, pc.category),
                resolution_source=pc.resolution_source,
                matched_domain=pc.matched_domain,
                uma_status=pc.uma_status,
                tags=pc.tags,
                whitelist_reason=pc.whitelist_reason,
                warnings=pc.warnings,
                fill_plan=plan,
                scanned_at=scanned_at,
                spot_price=spot_price,
                strike_price=strike_price,
                contract_kind=contract_kind,
                z_safety=z_safety,
                model_fair_prob=model_fair_prob,
                model_edge=model_edge,
                range_6h=range_6h,
                dwell_hours=dwell_hours,
            )
        )

    verified.sort(
        key=lambda c: (
            c.model_fair_prob if c.model_fair_prob is not None else 1.0,
            c.fill_plan.annualized_apr,
            c.fill_plan.net_profit_per_share,
            c.eligible_depth_usdc,
        ),
        reverse=True,
    )

    # Event-level correlation cap: avoid stacking correlated strikes of the same event
    capped: list[SweepCandidate] = []
    event_counts: Counter[str] = Counter()
    for cand in verified:
        if event_counts[cand.event_slug] >= config.max_positions_per_event:
            funnel["drop_event_cap"] += 1
            continue
        event_counts[cand.event_slug] += 1
        funnel["passed"] += 1
        capped.append(cand)

    return ScanResult(
        scanned_at=scanned_at,
        duration_secs=round(time.monotonic() - t0, 2),
        v1_events=v1_events_count,
        v2_events=v2_events_count,
        unique_markets=len(seen_market_ids),
        clob_books_checked=len(asset_ids_to_check),
        candidates=tuple(capped),
        funnel=dict(funnel),
    )


def scan_tail_markets(
    *,
    config: TailSweepConfig | None = None,
    user_whitelist: UserWhitelist | None = None,
    target_order_usdc: float | None = None,
    available_cash_usdc: float | None = None,
    timeout_secs: float = 15.0,
) -> ScanResult:
    """Execute a live full-market Gamma (v1 + v2) + CLOB + Binance safety sweep scan."""
    cfg = config or TailSweepConfig()
    now = datetime.now(UTC)
    now_ts = int(now.timestamp())
    with httpx.Client(timeout=timeout_secs) as http:
        tagged_events, v1_cnt, v2_cnt = fetch_gamma_events_v1_v2(http, config=cfg, now_utc=now)
        return evaluate_events_with_books(
            tagged_events,
            config=cfg,
            user_whitelist=user_whitelist,
            book_fetcher=lambda aids: fetch_clob_books_batch(http, aids),
            spot_vol_fetcher=(
                (lambda syms: fetch_binance_spot_and_vol(http, syms))
                if cfg.enable_crypto_spot_model
                else None
            ),
            history_fetcher=(
                (
                    lambda aids: fetch_clob_price_histories_batch(
                        http,
                        aids,
                        now_ts=now_ts,
                        lookback_hours=max(cfg.stability_lookback_hours + 2.0, 8.0),
                    )
                )
                if cfg.enable_stability_filter
                else None
            ),
            now_utc=now,
            target_order_usdc=target_order_usdc,
            available_cash_usdc=available_cash_usdc,
            v1_events_count=v1_cnt,
            v2_events_count=v2_cnt,
        )
