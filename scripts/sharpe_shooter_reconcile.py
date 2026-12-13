"""Build a verified historical settlement overlay from the Dec 13 read-only snapshots.

Never edits the live journal. Only markets with cash flows fully reconciled to
split, sale, purchase and redemption records are included. The last open market
is intentionally left to the live settlement path.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("data/research/ss_audit_1213")


def build():
    snapshot = json.loads((ROOT / "final.json").read_text())
    if snapshot["pagination"]["has_more"]:
        raise ValueError("incomplete history")
    rows = snapshot["data"]
    history = [
        json.loads(line)
        for file in (ROOT / "stopped", Path("data/live/sharpe_shooter/events.jsonl"))
        for line in file.read_text().splitlines()
        if line.startswith("{")
    ]
    resolutions = json.loads((ROOT / "res.json").read_text())
    for result in json.loads((ROOT / "res2.json").read_text())["data"]:
        resolutions[result["condition_id"]] = result
    splits = [r for r in rows if r["type"] == "SPLIT"]
    if {r["transaction_hash"] for r in splits} != {
        e["tx_hash"] for e in history if e["event"] == "split"
    }:
        raise ValueError("split transaction mismatch")
    wallet = splits[0]["proxy_wallet"].lower()
    verified = {}
    for slug in sorted({r["slug"] for r in splits}):
        if slug == "btc-updown-5m-1797128700":
            continue
        a = [r for r in rows if r["slug"] == slug]
        cid = a[0]["condition_id"]
        if any(x["condition_id"] != cid or x["proxy_wallet"].lower() != wallet for x in a):
            raise ValueError("mixed market or wallet")
        result = resolutions[cid]
        if result["status"] != "resolved":
            raise ValueError(slug)
        win = result["payouts"].index(1000000)
        sellers = [r for r in a if r["side"] == "SELL"]
        buys = [r for r in a if r["side"] == "BUY"]
        for side in ("Up", "Down"):
            logged = sum(
                e["shares"]
                for e in history
                if e["event"] == "fill" and e["slug"] == slug and e["side"] == side
            )
            # Audited 0.7 Down partial missing at cancellation, matched by price and timestamp.
            if slug == "btc-updown-5m-1797125400" and side == "Down":
                logged += 0.7
            if abs(logged - sum(x["size"] for x in sellers if x["outcome"] == side)) > 0.0002:
                raise ValueError(f"unattributed sale {slug}")
        sale_pnl = sum(x["usdc_size"] - x["size"] * (x["outcome_index"] == win) for x in sellers)
        buy_pnl = sum(x["size"] * (x["outcome_index"] == win) - x["usdc_size"] for x in buys)
        cash = sum(
            x["usdc_size"] * (1 if x["type"] == "REDEEM" or x["side"] == "SELL" else -1) for x in a
        )
        if abs(cash - sale_pnl - buy_pnl) > 1e-5:
            raise ValueError(f"unsettled {slug}")
        verified[slug] = dict(
            pnl_usdc=round(sale_pnl, 6),
            utc=datetime.fromtimestamp(int(slug.split("-")[-1]) + 300, UTC).isoformat(),
            condition_id=cid,
        )
    return {"wallet": wallet, "settled": verified}


if __name__ == "__main__":
    data = build()
    print(len(data["settled"]), sum(x["pnl_usdc"] for x in data["settled"].values()))
    (ROOT / "verified_settlements.json").write_text(json.dumps(data, indent=2) + "\n")
