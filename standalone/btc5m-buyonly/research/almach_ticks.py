"""Causal book and spot inputs for wallet diagnostics and prospective quote rules."""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from almach_prints import read
from almach_review import key
from profit_lab import archive

from btc5m_buyonly.pricing import binary_fair_prob_up


def values(sample, clock_correction=0.0):
    # Coincident spot samples are not assumed known. Use the prior complete second.
    _, _, _, rows, warm = sample
    prices = [v for _, v in warm] + [r[1] for r in rows[::10]]
    anchor = rows[0][2]
    sigma = math.sqrt(
        sum(math.log(prices[i] / prices[i - 15]) ** 2 for i in range(15, 901, 15)) / 900
    )
    sigma = min(0.0055 / math.sqrt(60), max(0.001 / math.sqrt(60), sigma))
    result = []
    for t in range(300):
        j = 899 + t
        locked = prices[1141 : j + 1]
        fair = binary_fair_prob_up(
            prices[j],
            anchor,
            300 - t + clock_correction,
            sigma,
            twap_window_sec=60,
            locked_twap_sum=sum(locked),
            locked_twap_sec=len(locked),
        )
        result.append((fair, *[math.log(prices[j] / prices[j - n]) * 1e4 for n in (3, 10, 30)]))
    return result


def orders(root):
    path = root / "almach_1212"
    takers = Counter(key(x) for x in json.loads((path / "trades.json").read_text()))
    wallet = defaultdict(list)
    for x in json.loads((path / "activity.json").read_text()):
        if x["type"] != "TRADE":
            continue
        k = key(x)
        if takers[k]:
            takers[k] -= 1
        elif x["slug"].startswith("btc-updown-5m-"):
            s = int(x["slug"].split("-")[-1])
            wallet[s, x["transaction_hash"][2:]].append(x)
    return wallet


def build(root, name):
    path = root / name
    wallet = orders(root)
    prints = defaultdict(list)
    for s, t, lag, h, u, p, q in read(path):
        prints[s].append((t, lag, h, u, p, q))
    out = []
    counts = Counter()
    for sample in archive(path, 10):
        s, _, winner, rows, _ = sample
        probs = values(sample)
        seen = set()
        for t, _lag, h, u, _p, q in prints[s]:
            xs = wallet.get((s, h), [])
            if xs:
                if h in seen:
                    raise ValueError("ambiguous wallet event")
                seen.add(h)
                counts["matched"] += len(xs)
            if not 2000 <= t < 298000:
                continue
            i = t // 100 - 6  # snapshot at least 600 ms before exchange print
            b = rows[i][4 - u]
            if not b.ask or not b.bid:
                continue
            fair, m3, m10, m30 = probs[i // 10]
            sign = 2 * u - 1
            fair = fair if u else 1 - fair
            if not xs:
                continue
            for x in xs:
                px = x["price"]
                if x["outcome"] != ("Up" if u else "Down"):
                    counts["bad_side"] += 1
                    continue
                size = x["size"]
                pnl = size * (winner == x["outcome"]) - x["usdc_size"]
                future = rows[min(t // 100 + 21, 2999)][4 - u]
                out.append(
                    dict(
                        s=s,
                        ms=t,
                        side=u,
                        qty=size,
                        price=px,
                        net=pnl,
                        cost=x["usdc_size"],
                        prebid=b.bid,
                        depth=b.bid_size,
                        askdepth=b.ask_size,
                        gap=b.bid - px,
                        edge=fair - px,
                        m3=sign * m3,
                        m10=sign * m10,
                        m30=sign * m30,
                        mark=(future.ask + future.bid) / 2 - px if future.ask else None,
                        sweep=q,
                        clock=x["timestamp"] * 1000 - s * 1000 - t,
                    )
                )
    counts["all_maker"] = sum(len(v) for (s, h), v in wallet.items() if s in prints)
    counts["usable"] = len(out)
    print(name, counts, flush=True)
    (path / "maker_details.json").write_text(json.dumps(out))


if __name__ == "__main__":
    for name in sys.argv[2:]:
        build(Path(sys.argv[1]), name)
