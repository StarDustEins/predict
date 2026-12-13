"""Compare funding on a prior book threshold to a funded baseline in the same windows."""

from dataclasses import replace

from sharpe_shooter_micro_once import SharpeShooterConfig, load_print_l1_windows, scenario


def study():
    config = replace(
        SharpeShooterConfig.from_json("config/research/btc_5m_sharpe_shooter_live_10usd.json"),
        settlement_only=False,
        split_usdc=5,
        capital_limit_usdc=5,
        max_window_loss_usdc=0.25,
        low_wing_enabled=False,
        intraday_cutoff_sec=150,
    )
    rows = sorted(load_print_l1_windows(), key=lambda w: w["ws"])
    for lag in (100, 350, 500):
        compare(rows, config, lag)


def compare(rows, config, lag):
    print("lag", lag)
    reference = {w["ws"]: scenario(w, config, 5, lag) for w in rows}
    print("threshold delay funded attempts placed strict_fills touch_fills overlap lost added pnl")
    for floor in (0.80, 0.85, 0.90, 0.93, 0.95):
        timing = {}
        for w in rows:
            for ds in range(50, 1100):
                bid, ask = w["ub"][ds - 1], w["ua"][ds - 1]
                if (
                    0 < bid < ask < 1
                    and ask - bid <= 0.040001
                    and max(ask, round(1 - bid, 4)) >= floor
                ):
                    timing[w["ws"]] = ds
                    break
        for delay in (7, 15):
            test = {
                w["ws"]: scenario(w, config, (timing[w["ws"]] + 9) // 10 + delay, lag)
                for w in rows
                if w["ws"] in timing
            }
            control = {ws for ws, x in reference.items() if x[2]}
            selected = {ws for ws, x in test.items() if x[2]}
            print(
                floor,
                delay,
                len(timing),
                sum(x[0] != "none" for x in test.values()),
                sum(x[0] == "placed" for x in test.values()),
                sum(bool(x[1]) for x in test.values()),
                len(selected),
                len(control & selected),
                len(control - selected),
                len(selected - control),
                round(sum(x[2] for x in test.values()), 4),
                flush=True,
            )


if __name__ == "__main__":
    study()
