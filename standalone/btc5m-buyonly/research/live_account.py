"""Read-only BTC 5m cutover checks. Never log request headers or account addresses."""

import base64
import hashlib
import hmac
import json
import os
import sys
import time

import httpx
from eth_account import Account


def headers(path):
    env = os.environ
    signer = Account.from_key(env["POLYMARKET_PRIVATE_KEY"]).address
    stamp = str(int(time.time()))
    signature = hmac.new(
        base64.urlsafe_b64decode(env["POLYMARKET_API_SECRET"]),
        f"{stamp}GET{path}".encode(),
        hashlib.sha256,
    ).digest()
    return {
        "POLY_ADDRESS": signer,
        "POLY_TIMESTAMP": stamp,
        "POLY_API_KEY": env["POLYMARKET_API_KEY"],
        "POLY_PASSPHRASE": env["POLYMARKET_PASSPHRASE"],
        "POLY_SIGNATURE": base64.urlsafe_b64encode(signature).decode(),
    }


def read(client, origin, path, params=None, auth=False):
    response = client.get(origin + path, params=params, headers=headers(path) if auth else {})
    if response.status_code != 200:
        raise ValueError(f"{path} HTTP {response.status_code}")
    return response.json()


def active(p):
    if not p["slug"].lower().startswith("btc-updown-5m-"):
        return False
    if float(p["current_size"]) == 0:
        return False
    return not (
        p.get("redeemable") is True
        and float(p["current_price"]) == 0
        and float(p["current_value"]) == 0
        and int(p["slug"].split("-")[-1]) + 300 < time.time()
    )


def check():
    with httpx.Client(timeout=12, trust_env=False) as client:
        geo = read(client, "https://polymarket.com", "/api/geoblock")
        if geo.get("blocked") is not False:
            raise ValueError("Restricted or unknown location")
        timing = []
        for _ in range(3):
            t = time.monotonic()
            orders = read(client, "https://clob.polymarket.com", "/data/orders", auth=True)
            timing.append(round((time.monotonic() - t) * 1000, 2))
            if (
                not isinstance(orders["data"], list)
                or orders["data"]
                or orders["next_cursor"] != "LTE="
            ):
                raise ValueError("Open or unverified orders")
        wallet = os.getenv("POLYMARKET_FUNDER") or os.getenv("POLYMARKET_DEPOSIT_WALLET")
        wallet = wallet or headers("/data/orders")["POLY_ADDRESS"]
        positions = []
        params = {"user": wallet, "status": "open", "limit": 100}
        for _ in range(100):
            page = read(
                client,
                "https://data-api.polymarket.com",
                "/v2/positions",
                params,
            )
            if not isinstance(page["data"], list):
                raise ValueError("Invalid positions response")
            positions.extend(page["data"])
            if page["pagination"]["has_more"] is False:
                break
            params["cursor"] = page["pagination"]["next_cursor"]
        else:
            raise ValueError("Incomplete position coverage")
        btc = [p for p in positions if active(p)]
        print(
            json.dumps(
                dict(
                    checked_at=int(time.time()),
                    orders=0,
                    order_get_ms=timing,
                    positions=len(positions),
                    resolved_losers=sum(
                        p["slug"].startswith("btc-updown-5m-")
                        and float(p["current_size"]) > 0
                        and not active(p)
                        for p in positions
                    ),
                    btc5m=[
                        dict(
                            slug=p["slug"],
                            size=p["current_size"],
                            redeemable=p.get("redeemable"),
                            curPrice=p["current_price"],
                        )
                        for p in btc
                    ],
                    flat=not btc,
                )
            )
        )
        return 1 if btc else 0


if __name__ == "__main__":
    try:
        sys.exit(check())
    except (ValueError, KeyError) as exc:
        print(
            "Preflight blocked",
            str(exc)
            if type(exc) is ValueError
            and str(exc).startswith(("/", "Open", "Invalid", "Restricted", "Incomplete"))
            else type(exc).__name__,
        )
        sys.exit(2)
    except Exception as exc:
        print("Preflight blocked", type(exc).__name__)
        sys.exit(2)
