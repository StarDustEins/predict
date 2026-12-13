"""Read-only wallet reconstruction and lot-size sensitivity. No private APIs."""

import csv
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from statistics import median

ROOT = Path("data/research/sharpe_shooter")
OUT = Path("data/research/ss_replication")
CUT = 1797118500
TRIAL = (1797129900, 1797130200, 1797130500)


def load():
    r = json.loads((ROOT / "resolutions.json").read_text())
    r.update(json.loads((OUT / "res.json").read_text()))
    raw = [e for e in json.loads((ROOT / "activity.json").read_text()) if e["timestamp"] < CUT]
    raw.extend(e for e in json.loads((OUT / "extra.json").read_text()) if e["timestamp"] >= CUT)
    windows = defaultdict(list)
    for e in raw:
        if e["slug"].startswith("btc-updown-5m-"):
            windows[int(e["slug"].split("-")[-1])].append(e)
    for ws, rows in sorted(windows.items()):
        splits = [e for e in rows if e["type"] == "SPLIT"]
        if len(splits) != 1:
            continue
        split = splits[0]
        cid = split["condition_id"]
        assert all(e["condition_id"] == cid for e in rows)
        result = r.get(cid, {})
        payouts = result.get("payouts")
        if not payouts or result["status"] != "resolved" or max(payouts) != 1000000:
            continue
        winner = payouts.index(1000000)
        fills = []
        for e in sorted(rows, key=lambda e: e["timestamp"]):
            if e["type"] == "TRADE":
                assert e["side"] == "SELL"
                q = e["size"]
                fills.append(
                    (
                        e["timestamp"] - ws,
                        e["outcome_index"],
                        round(e["price"], 3),
                        q,
                        e["usdc_size"],
                        e["transaction_hash"],
                    )
                )
        yield (
            ws,
            split["size"],
            winner,
            fills,
            split["timestamp"] - ws,
            sum(e["usdc_size"] for e in rows if e["type"] == "REDEEM"),
        )


def band(px):
    return "low" if px < 0.30 else "high" if px >= 0.95 else "mid"


def phase(dt):
    return (
        "pre"
        if dt < 0
        else "early"
        if dt < 150
        else "150-210"
        if dt < 210
        else "210-240"
        if dt < 240
        else "240+"
    )


def transitions(fills, capital, counts):
    # Aggregate within each public timestamp; no ordering assumptions inside a second.
    groups = [(dt, list(batch)) for dt, batch in groupby(fills, key=lambda f: f[0])]
    units = [0.0, 0.0]
    cash = 0.0
    for j, (dt, batch) in enumerate(groups):
        for _, side, _, qty, usd, _ in batch:
            units[side] += qty
            cash += usd
        if not 0 <= dt < 210 or units[0] == units[1]:
            continue
        large = int(units[1] > units[0])
        risk = (max(units) - cash) / capital
        label = (
            "<10"
            if risk < 0.10
            else "10-14"
            if risk < 0.14
            else "14-14.9"
            if risk < 0.149
            else "14.9+"
        )
        nxt = groups[j + 1] if j + 1 < len(groups) else None
        result = "none"
        if nxt and nxt[0] <= dt + 30:
            sides = {r[1] for r in nxt[1]}
            result = "both" if len(sides) == 2 else "same" if large in sides else "opp"
        counts[label][result] += 1


def summarize():
    counts = defaultdict(Counter)
    records = []
    buckets = defaultdict(list)
    lots = defaultdict(list)
    for ws, capital, winner, fs, lead, redeemed in load():
        if capital == 5000:
            transitions(fs, capital, counts)
        sold = [0.0, 0.0]
        cash = peak = 0.0
        pre = [e for e in fs if e[0] < 0]
        intra = [e for e in fs if e[0] >= 0]
        first = "idle" if not intra else band(intra[0][2])
        switches = 0
        pnl_by = Counter()
        for i, (dt, side, p, q, usd, _tx) in enumerate(fs):
            profit = usd - q * (side == winner)
            b = band(p) if dt >= 0 else "pre"
            pnl_by[b] += profit
            if i and fs[i - 1][1] != side:
                switches += 1
            risk_before = max(sold) - cash
            reduces = sold[side] < sold[1 - side]
            sold[side] += q
            cash += usd
            peak = max(peak, max(sold) - cash)
            if capital == 5000:
                lot = "<=5" if q <= 5.00001 else "5-100" if q <= 100 else ">100"
                key = (b, lot)
                lots[key].append((q, profit))
                if dt >= 0:
                    buckets[(b, phase(dt))].append((q, profit, ws))
                    buckets[(b, "reduce" if reduces else "add")].append((q, profit, ws))
                    buckets[(b, "near_cap" if risk_before >= 0.14 * capital else "room")].append(
                        (q, profit, ws)
                    )
        exposure = max(sold) - cash
        pnl = cash - sold[winner]
        matched = min(sold)
        pair = (
            matched * (sum(sum(e[4] for e in fs if e[1] == s) / sold[s] for s in (0, 1)) - 1)
            if matched
            else 0
        )
        low = [e for e in intra if e[2] < 0.30]
        high = [e for e in intra if e[2] >= 0.95]
        both = bool(low and high)
        sequence = "none"
        if both:
            sequence = (
                "low_first"
                if low[0][0] < high[0][0]
                else "high_first"
                if high[0][0] < low[0][0]
                else "tie"
            )
        elif low:
            sequence = "low_only"
        elif high:
            sequence = "high_only"
        pre_net = sum(e[3] * (1 if e[1] == 0 else -1) for e in pre)
        pre_final = abs(sold[0] - sold[1])
        rec = dict(
            ws=ws,
            date=datetime.fromtimestamp(ws, UTC).date().isoformat(),
            capital=capital,
            lead=lead,
            winner=winner,
            n=len(fs),
            npre=len(pre),
            nintra=len(intra),
            ticks=len(set(e[0] for e in fs)),
            first=first,
            first_dt=intra[0][0] if intra else None,
            seq=sequence,
            low=len(low),
            high=len(high),
            low_first_second=low[0][0] if low else None,
            high_first_second=high[0][0] if high else None,
            up=sold[0],
            dn=sold[1],
            cash=cash,
            redeemed=redeemed,
            net=pre_final,
            peak=peak / capital,
            terminal=exposure / capital,
            switches=switches,
            pre_net=abs(pre_net),
            pair=pair,
            unpaired=pnl - pair,
            pnl=pnl,
            cash_residual=pnl - (cash + redeemed - capital),
            pre=pnl_by["pre"],
            mid=pnl_by["mid"],
            low_pnl=pnl_by["low"],
            high_pnl=pnl_by["high"],
            same_price_repeat=len({(e[1], e[2]) for e in fs}) < len(fs),
            same_tx_ladder=len({(e[1], e[5]) for e in fs}) < len({(e[1], e[5], e[2]) for e in fs}),
            pre_last60=sum(e[4] - e[3] * (e[1] == winner) for e in pre if e[0] >= -60),
        )
        assert abs(rec["cash_residual"]) < 0.01
        records.append(rec)
    print("transitions", dict(counts))
    with (OUT / "windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for k, v in sorted(lots.items()):
        print("lots", k, len(v), round(sum(z[0] for z in v)), round(sum(z[1] for z in v), 2))
    for k, v in sorted(buckets.items()):
        print(
            "buckets",
            k,
            len(v),
            len(set(z[2] for z in v)),
            round(sum(z[0] for z in v)),
            round(sum(z[1] for z in v), 2),
        )
    for name, rs in (
        ("all", records),
        ("5k", [x for x in records if x["capital"] == 5000]),
        ("recent", [x for x in records if x["ws"] >= 1797119100]),
    ):
        print(
            name,
            len(rs),
            rs[0]["ws"],
            rs[-1]["ws"],
            sum(x["n"] for x in rs),
            sum(x["n"] > 0 for x in rs),
            sum(x["npre"] > 0 for x in rs),
            sum(x["nintra"] > 0 for x in rs),
        )
        print(
            "cash check",
            sum(abs(x["cash_residual"]) > 0.01 for x in rs),
            sum(x["cash_residual"] for x in rs),
        )
        print("seq", Counter(x["seq"] for x in rs), "first", Counter(x["first"] for x in rs))
        print(
            "risk",
            [
                (p, sum(x["peak"] > p for x in rs), sum(x["terminal"] > p for x in rs))
                for p in (0.14, 0.15, 0.151, 0.16, 0.2)
            ],
        )
        print(
            "med",
            [
                (k, median(x[k] for x in rs if x[k] is not None))
                for k in (
                    "lead",
                    "n",
                    "ticks",
                    "first_dt",
                    "low_first_second",
                    "high_first_second",
                    "pre_net",
                    "net",
                    "switches",
                )
            ],
        )
        print(
            "pnl",
            [
                (k, round(sum(x[k] for x in rs), 3))
                for k in ("pre", "low_pnl", "mid", "high_pnl", "pair", "unpaired", "pnl")
            ],
        )
        print(
            "two sides",
            sum(min(x["up"], x["dn"]) > 0 for x in rs),
            "paired",
            sum(0 < x["up"] and abs(x["up"] - x["dn"]) < 0.01 for x in rs),
        )
    for x in records:
        if x["ws"] in TRIAL:
            print(x)


if __name__ == "__main__":
    summarize()
