"""Fixed-size coverage experiment. Entry decisions use only signals and delayed books."""

import json
import zlib

from predict.strategies.reactive_inplay import polymarket_fee
from scripts.reactive_paper_service import _calibrate_live_prob, taker_threshold

STAKE = 10.0


def entry_time(horizon, seconds_left, first_minute_closed):
    low, high = (20, 55) if horizon == 15 else (60, 240 if first_minute_closed else 270)
    return low <= seconds_left <= high


def depth_purchase(book, fee):
    remaining, shares = STAKE, 0.0
    for px, size in sorted((float(a["price"]), float(a["size"])) for a in book["asks"]):
        if not (0 < px < 1 and size > 0):
            continue
        unit = px + polymarket_fee(px, fee)
        take = min(size, remaining / unit)
        shares += take
        remaining -= take * unit
        if remaining < 1e-8:
            return shares if shares >= float(book["min_order_size"]) else None
    return None


def choose(t, horizon, fee):
    p = _calibrate_live_prob(t["p_model"], horizon)
    low, high = (0.75, 0.98) if horizon == 15 else (0.25, 0.75)
    prices = [t["yes_ask"], t["no_ask"]]
    bids = [t["yes_bid"], t["no_bid"]]
    if any(a is None or b is None or not 0 < b <= a < 1 for b, a in zip(bids, prices, strict=True)):
        return None
    edges = [prob - a - polymarket_fee(a, fee) for prob, a in zip((p, 1 - p), prices, strict=True)]
    i = int(edges[1] > edges[0])
    if low <= prices[i] <= high and edges[i] >= taker_threshold(t["symbol"], False):
        return i, prices[i], (1 - p if i else p)
    return None


def delayed_book(t, w, i, probe):
    if not probe or probe["status"] != "ok":
        return None
    fill = probe["received_ts"]
    if not (
        0 <= probe["seen_ts"] - t["ts"] <= 5
        and probe["request_ts"] - probe["seen_ts"] >= 1.19
        and probe["request_ts"] <= fill <= t["ts"] + 8
        and fill < w["end_epoch"]
    ):
        return None
    book = json.loads(zlib.decompress(probe["books"]))[i]
    token = w["no_token_id"] if i else w["yes_token_id"]
    stamp = float(book["timestamp"]) / 1000
    return book if book["asset_id"] == token and probe["seen_ts"] <= stamp <= fill else None


def purchase(t, following, probe, use_depth, i, ask, p, w, symmetric_slip=False):
    fee = w["taker_fee_rate"]
    if use_depth:
        book = delayed_book(t, w, i, probe)
        if book is None:
            return None
        fill = probe["received_ts"]
        shares = depth_purchase(book, fee)
        if not shares:
            return None
        # 费用逐档计算；滑点比较也在含费单位成本上进行。
    else:
        if not following or not 1.2 <= following["ts"] - t["ts"] <= 15:
            return None
        fill = following["ts"]
        px = following["no_ask" if i else "yes_ask"]
        bid = following["no_bid" if i else "yes_bid"]
        if fill >= w["end_epoch"] or not (px and bid and 0 < bid <= px < 1):
            return None
        shares = STAKE / (px + polymarket_fee(px, fee))
    unit = STAKE / shares
    change = unit - (ask + polymarket_fee(ask, fee))
    if (abs(change) if symmetric_slip else change) > 0.0105 or (p is not None and p - unit < 0.008):
        return None
    return dict(
        side="DOWN" if i else "UP",
        shares=shares,
        signal=t["ts"],
        fill=fill,
        end=w["end_epoch"],
        model_ev=p * shares - STAKE if p is not None else None,
    )
