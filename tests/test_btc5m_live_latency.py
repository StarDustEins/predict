from scripts.btc5m_live_latency import packets, parse_orders, percentiles, rows

BASE = 1_797_054_384_000_000_000


def event(kind, logged, emitted=None, key="O-1"):
    ts = f", ts_event={BASE + emitted * 10**6}" if emitted is not None else ""
    return (
        f"2026-12-12T05:46:24.{logged:03}000000Z POLY-LIVE-CREV5M "
        f"<--[EVT] Order{kind}(client_order_id={key}{ts})"
    )


def test_first_fill_uses_local_receipt_not_exchange_seconds():
    lines = [
        event("Initialized", 8),
        event("Submitted", 11, 10),
        event("Accepted", 102, 100),
        event("Filled", 108, 0),
        event("Filled", 112, 0),
        event("Canceled", 120, 119),
        event("Submitted", 130, 128, "O-2").replace("POLY-LIVE", "POLY-PAPER"),
    ]
    [row] = rows(parse_orders(lines), [])
    assert row["init_log_to_submit_ms"] == 2
    assert row["accepted_ms"] == 90
    assert row["dispatch_ms"] == 2
    assert row["first_fill_log_ms"] == 98
    assert row["status"] == "Filled"
    assert row["rejected_ms"] is None
    assert row["to_tx_ms"] is None


def test_reject_query_and_pending_not_counted_as_fill():
    orders = parse_orders(
        [
            event("Submitted", 11, 10),
            "2026-12-12T05:46:24.070Z Query O-1",
            event("Rejected", 102, 100) + " no orders found to match",
            event("Submitted", 130, 127, "O-2"),
        ]
    )
    reject, pending = rows(orders, [])
    assert reject["query_ms"] == 60
    assert reject["rejected_ms"] == 90
    assert reject["reason"] == "FAK_NO_MATCH"
    assert reject["first_fill_log_ms"] is None
    assert pending["status"] == "Pending"
    assert pending["accepted_ms"] is None
    assert percentiles([10, 90]) == [50, 82, 86, 89.2, 90]


def test_only_unique_verified_warm_connection_is_correlated():
    orders = parse_orders([event("Submitted", 11, 10), event("Rejected", 102, 100)])
    meta = """1797054384.001000 In 1234 [P.], seq 1:5, ack 8, 4
1797054384.011000 Out 1234 [P.], seq 8:999, ack 5, 991
1797054384.014000 In 1234 [.], ack 999, win 12, 0
1797054384.099000 In 1234 [P.], seq 5:125, ack 999, 120
1797054384.102000 Out 1234 [.], ack 125, win 15, 0
1797054384.103000 In 1234 [.], ack 999, win 12, [|tcp]>
"""
    trace = list(packets(meta.splitlines(), [1234]))
    [row] = rows(orders, trace)
    assert row["to_tx_ms"] == 1
    assert row["tx_to_ack_ms"] == 3
    assert row["tx_to_rx_ms"] == 88
    assert row["rx_to_event_ms"] == 1
    other = list(packets(meta.replace("1234", "2345").splitlines(), [1234, 2345]))
    for invalid in [trace + other, trace[1:], trace + [trace[1]], trace[:-1]]:
        [r] = rows(orders, invalid)
        assert r["to_tx_ms"] is None
    assert not list(packets(meta.splitlines(), [2345]))


def test_quotes_are_causal_and_matched_by_instrument():
    init = event("Initialized", 8).replace("client_order_id", "price=0.25, client_order_id")
    lines = [init, event("Submitted", 11, 10), event("Rejected", 102, 100)]
    orders = parse_orders(
        [
            line.replace(
                "client_order_id", "instrument_id=condition-123.POLYMARKET, client_order_id"
            )
            for line in lines
        ]
    )
    book = [(BASE + i * 10**6, p) for i, p in [(5, 0.21), (30, 0.25), (50, 0.29), (101, 0.18)]]
    [row] = rows(orders, [], {"condition-123": book})
    assert row["ask_submit"] == 0.21
    assert row["ask_response"] == 0.29
    assert row["above_limit_ms"] == 40
    for quotes in (
        {"condition-124": book},
        {"condition-123": book[1:]},
        {"condition-123": book[:-1]},
    ):
        [row] = rows(orders, [], quotes)
        assert row["ask_submit"] is None
        assert row["above_limit_ms"] is None
