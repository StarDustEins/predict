"""One expiring, capped BTC 5m execution probe. Separate from all long-running nodes."""

import argparse
import asyncio
import json
import logging
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import httpx
import websockets
from almach_signal import Context, decide
from live_account import active, check, read
from public_shadow import MARKET, SPOT, now
from shadow_audit import Depth

START = 1797061500  # 2026-12-12 07:45 UTC
END = START + 6 * 300
ROOT = Path("/var/lib/btc5m-momentum-once-1212")
CLOB = "https://clob.polymarket.com"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
NOTIONAL = 1_000_000
MAX_COST = 1_050_000
BLOCKED = {13, 14, 15, 16, 21, 22, 23}


class Guard(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Guard(reason)


def log(event, **fields):
    print(json.dumps(dict(at=now(), event=event, **fields)), flush=True)


def store_once(path, values):
    with path.open("x") as out:
        json.dump(values, out)
        out.flush()
        os.fsync(out.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exclusive():
    unit = "btc5m-buyonly-opt-live.service"
    state = subprocess.check_output(
        ["systemctl", "show", unit, "-p", "ActiveState", "-p", "UnitFileState"],
        timeout=2,
        text=True,
    )
    require(
        set(state.splitlines()) == {"ActiveState=inactive", "UnitFileState=disabled"},
        "other_standalone_active",
    )


def wallet():
    require(os.environ["POLYMARKET_SIGNATURE_TYPE"] == "poly_1271", "unexpected_signature")
    return os.environ["POLYMARKET_FUNDER"]


def connect():
    from polymarket import SecureClient
    from polymarket.models.clob.api_key import ApiKeyCreds

    require(version("polymarket-client") == "0.21.0", "sdk_version")
    env = os.environ
    creds = ApiKeyCreds(
        apiKey=env["POLYMARKET_API_KEY"],
        secret=env["POLYMARKET_API_SECRET"],
        passphrase=env["POLYMARKET_PASSPHRASE"],
    )
    # Use only the existing key and wallet. Do not derive keys or deploy a wallet.
    # Signed /data/orders and get_balance_allowance must both succeed at the venue.
    sdk = SecureClient._create(
        private_key=env["POLYMARKET_PRIVATE_KEY"],
        wallet=wallet(),
        credentials=creds,
        validate_credentials=False,
    )
    require(sdk._ctx.wallet_type == "DEPOSIT_WALLET", "wallet_type")
    funded(sdk)
    return sdk


def funded(sdk):
    b = sdk.get_balance_allowance(asset_type="COLLATERAL")
    require(
        b.balance >= MAX_COST and any(x >= MAX_COST for x in b.allowances.values()), "not_funded"
    )


def risk(client):
    exclusive()
    orders = read(client, CLOB, "/data/orders", auth=True)
    require(orders["data"] == [] and orders["next_cursor"] == "LTE=", "orders_open")
    params = {"user": wallet(), "status": "open", "limit": 100}
    for _ in range(100):
        page = read(client, DATA, "/v2/positions", params)
        require(
            isinstance(page["data"], list) and not any(map(active, page["data"])), "existing_risk"
        )
        if page["pagination"]["has_more"] is False:
            return
        params["cursor"] = page["pagination"]["next_cursor"]
    raise Guard("incomplete_positions")


def metadata(client, sdk, s):
    slug = f"btc-updown-5m-{s}"
    (m,) = read(client, GAMMA, "/markets", {"slug": slug})
    require(
        m["slug"] == slug and m["active"] and not m["closed"] and m["acceptingOrders"],
        "market_closed",
    )
    require(m["orderMinSize"] == 5 and m["orderPriceMinTickSize"] == 0.01, "market_rules")
    fee = m["feeSchedule"]
    require(fee["rate"] == 0.05 and fee["exponent"] == 1 and fee["takerOnly"] is True, "fees")
    tokens = dict(zip(json.loads(m["outcomes"]), json.loads(m["clobTokenIds"]), strict=True))
    require(set(tokens) == {"Up", "Down"} and len(set(tokens.values())) == 2, "binary")
    for token in tokens.values():
        ob = read(client, CLOB, "/book", {"token_id": token})
        require(
            ob["market"] == m["conditionId"]
            and ob["asset_id"] == token
            and float(ob["min_order_size"]) == 5
            and ob["neg_risk"] is False,
            "token",
        )
        sdk._ctx.order_metadata.resolve_market(sdk._ctx, token_id=token)
    return tokens, m["conditionId"]


def verify_ticket(order, token, limit, funder):
    require(
        order.side == "BUY" and order.order_type == "FAK" and order.post_only is False,
        "wrong_ticket",
    )
    require(order.signature_type == 3 and str(order.maker).lower() == funder.lower(), "maker")
    require(str(order.token_id) == token and int(str(order.builder), 16) == 0, "asset_or_builder")
    require(order.maker_amount == NOTIONAL and order.taker_amount > 0, "amount")
    ratio = Decimal(order.maker_amount) / Decimal(order.taker_amount)
    cap = Decimal(str(limit))
    require(
        Decimal(".53") <= cap <= Decimal(".82")
        and cap == cap.quantize(Decimal(".01"))
        and cap <= ratio < cap + Decimal(".0001"),
        "price",
    )


def timely(s, sig, stamp, root):
    target = s * 1000 + sig.tick * 100
    require(START <= s < END and s % 300 == 0 and (s // 3600) % 24 not in BLOCKED, "session")
    require(
        123 <= sig.tick <= 2693
        and sig.tick % 10 == 3
        and 0 <= stamp - target <= 500
        and stamp < END * 1000,
        "stale_decision",
    )
    require(not (root / "HALT").exists(), "operator_stop")


def dispatch(root, s, sig, token, condition, sdk, funder, check_feed):
    timely(s, sig, now(), root)
    ticket = sdk.create_market_order(
        asset_id=token,
        side="BUY",
        amount="1.00",
        max_spend="1.05",
        max_price=f"{sig.limit:.2f}",
        order_type="FAK",
    )
    verify_ticket(ticket, token, sig.limit, funder)
    record = dict(s=s, condition=condition, token=token, signal=asdict(sig), notional=1, cap=1.05)
    store_once(root / "BUILD.json", dict(record, at=now()))
    check_feed()
    sent = now()
    timely(s, sig, sent, root)
    # The low-level post does not change allowances or retry the submission.
    try:
        reply = sdk.post_order(ticket)
    except Exception as exc:
        message = str(exc).lower()
        failure = "unconfirmed"
        if "no orders found to match" in message and "fak" in message:
            failure = "no_match"
        elif "min size" in message or "minimum size" in message:
            failure = "size_rejected"
        result = dict(
            sent=sent,
            ack=now(),
            state=failure,
            error=type(exc).__name__,
            http=getattr(exc, "status", None),
        )
    else:
        result = dict(sent=sent, ack=now(), state=reply.status if reply.ok else reply.code)
        if reply.ok:
            result.update(
                order_id=str(reply.order_id),
                making=str(reply.making_amount),
                taking=str(reply.taking_amount),
                trades=list(reply.trade_ids),
            )
    store_once(root / "result.json", result)
    log(
        "result",
        state=result["state"],
        roundtrip_ms=result["ack"] - sent,
        decision_ms=sent - s * 1000 - sig.tick * 100,
    )


def seed(client, s):
    bars = read(
        client,
        "https://data-api.binance.vision",
        "/api/v3/klines",
        dict(symbol="BTCUSDT", interval="1s", endTime=s * 1000 - 1, limit=901),
    )
    require(
        [k[6] + 1 for k in bars] == list(range((s - 900) * 1000, (s + 1) * 1000, 1000)),
        "history_gap",
    )
    values = [float(k[4]) for k in bars]
    return Context.at_open(values), values[-1]


async def observe(s, tokens, condition, client, sdk, live):
    depth = {x: Depth() for x in tokens.values()}
    top = {}
    bars = {}

    async def spot_feed():
        async with websockets.connect(SPOT, open_timeout=8, close_timeout=1) as ws:
            async for raw in ws:
                k = json.loads(raw)["k"]
                if k["x"] and k["i"] == "1s" and k["s"] == "BTCUSDT":
                    bars[(k["T"] + 1) // 1000] = (float(k["c"]), now())

    async def market_feed():
        async with websockets.connect(MARKET, open_timeout=8, close_timeout=1) as ws:
            await ws.send(
                json.dumps(
                    dict(
                        type="market", assets_ids=list(tokens.values()), custom_feature_enabled=True
                    )
                )
            )
            ping = time.monotonic() + 7
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=9)
                received = now()
                if time.monotonic() > ping:
                    await ws.send("PING")
                    ping = time.monotonic() + 7
                if raw == "PONG":
                    continue
                data = json.loads(raw)
                for e in data if isinstance(data, list) else [data]:
                    kind = e.get("event_type")
                    if kind not in ("book", "price_change", "best_bid_ask"):
                        continue
                    for item in e.get("price_changes", [e]):
                        token = item["asset_id"]
                        if token in depth:
                            top[token] = (
                                depth[token].update(item, kind),
                                int(e["timestamp"]),
                                received,
                            )

    tasks = [asyncio.create_task(f()) for f in (spot_feed, market_feed)]

    def fresh():
        t = now()
        return not any(task.done() for task in tasks) and all(
            tok in top
            and top[tok][0].ask
            and 0 <= t - top[tok][1] <= 1500
            and 0 <= t - top[tok][2] <= 1500
            for tok in tokens.values()
        )

    try:
        await asyncio.sleep(max(0, s + 4 - time.time()))
        ctx, last = await asyncio.to_thread(seed, client, s)
        log("window", s=s, anchor=ctx.anchor)
        valid = late = missing = 0
        for sec in range(12, 270):
            target = (s + sec) * 1000 + 300
            await asyncio.sleep(max(0, (target - now()) / 1000))
            if (ROOT / "HALT").exists():
                raise Guard("operator_stop")
            if any(task.done() for task in tasks):
                raise Guard("lost_feed")
            if not 0 <= now() - target < 80 or any(
                t not in bars or bars[t][1] > target for t in range(s + 1, s + sec + 1)
            ):
                late += 1
                continue
            if not fresh():
                missing += 1
                continue
            valid += 1
            closes = [last] + [bars[t][0] for t in range(s + 1, s + sec + 1)]
            move = math.log(closes[-1] / closes[-4]) * 1e4
            sig = decide(
                10 * sec + 3,
                ctx.fair(closes, sec + 0.3),
                move,
                top[tokens["Up"]][0],
                top[tokens["Down"]][0],
            )
            if not sig:
                continue
            token = tokens["Up" if sig.up else "Down"]
            log(
                "signal",
                s=s,
                **asdict(sig),
                book_age_ms=now() - top[token][1],
                spot_late_ms=bars[s + sec][1] - (s + sec) * 1000,
            )
            if not live:
                return True
            store_once(ROOT / "signal.json", dict(s=s, signal=asdict(sig)))
            await asyncio.gather(asyncio.to_thread(risk, client), asyncio.to_thread(funded, sdk))

            def check_feed(sec=sec):
                require(fresh() and now() - (s + sec) * 1000 <= 1000, "expired_quote")

            check_feed()
            dispatch(ROOT, s, sig, token, condition, sdk, wallet(), check_feed)
            return True
        log("no_signal", valid=valid, late=late, missing=missing)
        return False
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run(live):
    exclusive()
    require(check() == 0, "preflight")
    sdk = connect()
    try:
        with httpx.Client(timeout=6, trust_env=False) as client:
            if not live:
                s = (int(time.time()) // 300 + 1) * 300
                metadata(client, sdk, s)
                risk(client)
                seed(client, s - 300)
                log("ready", live=False)
                return
            require(START - 300 <= time.time() < START - 5, "launch_time")
            require(
                not any(
                    (ROOT / f).exists()
                    for f in ("signal.json", "BUILD.json", "result.json", "HALT")
                ),
                "used",
            )
            store_once(ROOT / "started.json", dict(at=now(), start=START, end=END))
            log("armed", start=START, deadline=END)
            for s in range(START, END, 300):
                await asyncio.sleep(max(0, s - 19 - time.time()))
                if (ROOT / "HALT").exists():
                    raise Guard("operator_stop")
                exclusive()
                risk(client)
                tokens, condition = metadata(client, sdk, s)
                require(time.time() < s, "late_window")
                if await observe(s, tokens, condition, client, sdk, live):
                    break
    finally:
        sdk.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once-1-usdc-1212", action="store_true", dest="live")
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(run(args.live))
    except Exception as e:
        log(
            "stopped",
            reason=str(e) if isinstance(e, Guard) else type(e).__name__,
            line=e.__traceback__.tb_lineno,
        )
        sys.exit(1)
    else:
        log("finished")
