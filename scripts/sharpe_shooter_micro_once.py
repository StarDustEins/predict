"""Offline signal-first comparison. One post-only attempt per market, including rejects."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

from sharpe_shooter_book_sim import load_print_l1_windows

from poly_mm.sharpe_shooter.config import SharpeShooterConfig
from poly_mm.sharpe_shooter.pricing import FairSnapshot
from poly_mm.sharpe_shooter.state_machine import BookTop, RestingAskOrder, SharpeShooterWindowSM


def scenario(w, config, funded, lag):
    ws = w["ws"]
    sm = SharpeShooterWindowSM(str(ws), "", ws, "up", "dn", config)
    sm.on_split_confirmed(5)

    @lru_cache(None)
    def fair(s):
        p = w["fair_up"][s]
        spot = w["spot"][s - 2 : s + 1]
        return FairSnapshot(
            p,
            1 - p,
            0,
            0,
            None,
            spot[-1],
            (spot[-1] / min(spot) - 1) * 1e4,
            (1 - spot[-1] / max(spot)) * 1e4,
        )

    def books(ms):
        index = ms // 100 - 1
        b, a = w["ub"][index], w["ua"][index]
        return (
            BookTop(b, a, ws + ms / 1000),
            BookTop(round(1 - a, 4), round(1 - b, 4), ws + ms / 1000),
        )

    arrival = 0
    act = None
    for ms in range(funded * 1000, config.intraday_cutoff_sec * 1000 + 1, 100):
        now = ws + ms / 1000
        if act is not None and ms < arrival:
            continue
        if act is None and w["ua"][ms // 100 - 1] < 0.95 and w["ub"][ms // 100 - 1] > 0.05:
            # Still preserve the jump history before reaching the price band.
            if ms % 1000 in (0, 900):
                sm.fair_history.append((now, fair(ms // 1000 - 1).fair_up))
            continue
        actions = sm.evaluate(now_ts=now, books=books(ms), fair=fair(ms // 1000 - 1))
        if not actions:
            continue
        if act is not None:
            break
        act = actions[0]
        assert act.price >= 0.95 and act.size == 5
        arrival = ms + lag
        if books(arrival)[act.side_idx].best_bid >= act.price:
            return ("reject", 0.0, 0.0)
        sm.on_order_placed(
            RestingAskOrder(
                "order", act.side_idx, act.token_id, act.price, 5, placed_ts=ws + arrival / 1000
            )
        )
    if act is None:
        return ("none", 0.0, 0.0)
    cancel = max(ms, arrival) + lag
    crossed = touch = 0.0
    for ts, up, price, size in w["prints"]:
        if not arrival <= ts < cancel or up != (act.side_idx == 0):
            continue
        if price >= act.price + 0.0099:
            crossed += size
        elif price >= act.price - 1e-8 and ts >= arrival + 1000:
            touch += 0.35 * size
    unit = act.price - ((act.side_idx == 0) == w["w_up"])
    return "placed", min(5, crossed) * unit, min(5, crossed + touch) * unit


def main():
    cfg = replace(
        SharpeShooterConfig.from_json("config/research/btc_5m_sharpe_shooter_live_10usd.json"),
        settlement_only=False,
        split_usdc=5,
        capital_limit_usdc=5,
        max_window_loss_usdc=0.25,
        low_wing_enabled=False,
        intraday_cutoff_sec=150,
    )
    rows = sorted(load_print_l1_windows(), key=lambda x: x["ws"])
    print("windows", len(rows), rows[0]["ws"], rows[-1]["ws"], flush=True)
    print("start end lag attempted rejected placed touch fills losses total ex_best_day")
    for start, end in ((5, 150), (60, 150), (150, 270)):
        config = replace(cfg, intraday_start_sec=start, intraday_cutoff_sec=end)
        for lag in (100, 350, 500):
            rec = [(w["ws"], *scenario(w, config, start, lag)) for w in rows]
            counts = Counter(x[1] for x in rec)
            for touch in (0, 1):
                days = Counter()
                vals = []
                for ws, _status, *p in rec:
                    value = p[touch]
                    assert value >= -0.250001
                    days[ws // 86400] += value
                    if value:
                        vals.append(value)
                print(
                    start,
                    end,
                    lag,
                    len(rows) - counts["none"],
                    counts["reject"],
                    counts["placed"],
                    touch,
                    len(vals),
                    sum(x < 0 for x in vals),
                    round(sum(vals), 4),
                    round(sum(vals) - max(days.values()), 4),
                    flush=True,
                )


if __name__ == "__main__":
    main()
