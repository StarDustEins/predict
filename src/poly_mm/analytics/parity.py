"""Quantitative Backtest-vs-Live execution & PnL parity diagnostics on NautilusTrader 2.0."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import psycopg

from poly_mm.analytics.catalog_backtest import (
    DEFAULT_BASE_LATENCY_MS,
    DEFAULT_CANCEL_LATENCY_MS,
    DEFAULT_INSERT_LATENCY_MS,
    DEFAULT_MAKER_FILL_PROB,
    DEFAULT_SLIPPAGE_PROB,
    DEFAULT_UPDATE_LATENCY_MS,
    load_causal_spot_warmup_from_pg,
    run_framework_backtest,
)
from poly_mm.backtest import MarketWindow, WindowBacktestResult
from poly_mm.config import StrategyParams
from poly_mm.data.catalog import load_windows_from_pg_tape
from poly_mm.db import connect as pg_connect


def _finite_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _opt_finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass(slots=True)
class ParityMetricsBlock:
    """Aggregated trade, fill, pricing, fee, win-rate, and PnL metrics for one side."""

    windows_evaluated: int
    traded_windows: int
    trade_rate: float
    total_fills: int
    maker_fills: int
    taker_fills: int
    fill_rate: float
    maker_ratio: float
    avg_entry_price: float | None
    total_fees: float
    wins: int
    losses: int
    flat: int
    win_rate: float
    net_pnl: float
    orders_submitted: int | None = None
    order_fill_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WindowParityMismatch:
    """Per-window discrepancy between Live PG-ledger execution and BacktestEngine replay."""

    condition_id: str
    winner: str
    mismatch_reasons: list[str]
    live_traded: bool
    bt_traded: bool
    live_maker_fills: int
    bt_maker_fills: int
    live_taker_fills: int
    bt_taker_fills: int
    live_avg_entry_price: float | None
    bt_avg_entry_price: float | None
    live_fees: float
    bt_fees: float
    live_net_pnl: float
    bt_net_pnl: float
    pnl_delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ParityAuditReport:
    """Structured, JSON-serializable Backtest-vs-Live parity audit report."""

    pg_dsn: str
    strategy_id: str
    strategy_type: str
    symbol: str
    interval_mins: int
    mode: str
    windows_compared: int
    live: ParityMetricsBlock
    backtest: ParityMetricsBlock
    trade_count_delta: int
    trade_count_parity_ratio: float
    window_agreement_rate: float
    fill_rate_delta: float
    avg_entry_price_delta: float | None
    maker_ratio_delta: float
    fee_delta: float
    win_rate_delta: float
    net_pnl_delta: float
    mismatches: list[WindowParityMismatch] = field(default_factory=list)
    backtest_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pg_dsn": self.pg_dsn,
            "strategy_id": self.strategy_id,
            "strategy_type": self.strategy_type,
            "symbol": self.symbol,
            "interval_mins": self.interval_mins,
            "mode": self.mode,
            "windows_compared": self.windows_compared,
            "live": self.live.to_dict(),
            "backtest": self.backtest.to_dict(),
            "trade_count_delta": self.trade_count_delta,
            "trade_count_parity_ratio": self.trade_count_parity_ratio,
            "window_agreement_rate": self.window_agreement_rate,
            "fill_rate_delta": self.fill_rate_delta,
            "avg_entry_price_delta": self.avg_entry_price_delta,
            "maker_ratio_delta": self.maker_ratio_delta,
            "fee_delta": self.fee_delta,
            "win_rate_delta": self.win_rate_delta,
            "net_pnl_delta": self.net_pnl_delta,
            "mismatch_count": len(self.mismatches),
            "mismatches": [m.to_dict() for m in self.mismatches],
            "backtest_config": dict(self.backtest_config),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def load_deployed_params_from_pg(
    dsn: str | None,
    strategy_id: str,
) -> StrategyParams | None:
    """Load the latest deployed :class:`StrategyParams` for ``strategy_id`` if recorded."""
    conn = pg_connect(dsn)
    conn.row_factory = psycopg.rows.dict_row
    try:
        row = conn.execute(
            """
            SELECT params_json
            FROM strategy_config_deployments
            WHERE strategy_id = %s
            ORDER BY id DESC
            LIMIT 1
            """,
            (strategy_id,),
        ).fetchone()
        if row is None or not row["params_json"]:
            return None
        payload = json.loads(str(row["params_json"]))
        return StrategyParams.model_validate(payload)
    finally:
        conn.close()


@dataclass(slots=True)
class _LiveWindowRecord:
    condition_id: str
    winner: str
    maker_fills: int
    taker_fills: int
    up_shares: float
    dn_shares: float
    total_cost: float
    total_fees: float
    net_pnl: float
    fill_qty_sum: float = 0.0
    fill_notional_sum: float = 0.0
    orders_submitted: int = 0

    @property
    def traded(self) -> bool:
        return (self.maker_fills + self.taker_fills) > 0 or self.total_cost > 1e-9

    @property
    def avg_entry_price(self) -> float | None:
        if self.fill_qty_sum > 1e-9:
            return self.fill_notional_sum / self.fill_qty_sum
        shares = self.up_shares + self.dn_shares
        if shares > 1e-9 and self.total_cost > 0.0:
            ex_fee = max(0.0, self.total_cost - self.total_fees)
            return ex_fee / shares
        return None


def _query_live_records(
    dsn: str | None,
    *,
    strategy_id: str,
    symbol: str,
    interval_mins: int,
    mode: str,
    config_fingerprint: str | None = None,
    since_utc: str | None = None,
) -> dict[str, _LiveWindowRecord]:
    conn = pg_connect(dsn)
    conn.row_factory = psycopg.rows.dict_row
    clean_symbol = symbol.strip().upper().removesuffix("USDT")
    clean_mode = mode.strip().upper()
    try:
        wr_query = """
            SELECT
                condition_id,
                winner,
                maker_fills,
                taker_fills,
                up_shares,
                dn_shares,
                total_cost,
                total_fees,
                net_pnl
            FROM window_results
            WHERE strategy_id = %s
              AND UPPER(mode) = %s
              AND UPPER(symbol) = %s
              AND interval_mins = %s
        """
        wr_params: list[Any] = [strategy_id, clean_mode, clean_symbol, int(interval_mins)]
        if config_fingerprint is not None:
            wr_query += " AND config_fingerprint = %s"
            wr_params.append(config_fingerprint)
        if since_utc is not None:
            wr_query += " AND settled_at_utc >= %s"
            wr_params.append(since_utc)
        wr_query += " ORDER BY id ASC"

        records: dict[str, _LiveWindowRecord] = {}
        for row in conn.execute(wr_query, wr_params).fetchall():
            cid = str(row["condition_id"])
            records[cid] = _LiveWindowRecord(
                condition_id=cid,
                winner=str(row["winner"] or ""),
                maker_fills=int(row["maker_fills"] or 0),
                taker_fills=int(row["taker_fills"] or 0),
                up_shares=_finite_float(row["up_shares"]),
                dn_shares=_finite_float(row["dn_shares"]),
                total_cost=_finite_float(row["total_cost"]),
                total_fees=_finite_float(row["total_fees"]),
                net_pnl=_finite_float(row["net_pnl"]),
            )

        if not records:
            return {}

        cids = list(records.keys())

        # Attach fill-level exact VWAP entry price from `fills` table when present
        f_query = """
            SELECT condition_id, qty, price, fee
            FROM fills
            WHERE strategy_id = %s
              AND UPPER(mode) = %s
              AND condition_id = ANY(%s)
        """
        f_params: list[Any] = [strategy_id, clean_mode, cids]
        if config_fingerprint is not None:
            f_query += " AND config_fingerprint = %s"
            f_params.append(config_fingerprint)
        for frow in conn.execute(f_query, f_params).fetchall():
            rec = records.get(str(frow["condition_id"]))
            if rec is None:
                continue
            qty = _finite_float(frow["qty"])
            px = _finite_float(frow["price"])
            if qty > 0.0 and px > 0.0:
                rec.fill_qty_sum += qty
                rec.fill_notional_sum += qty * px

        # Order submission counts from `order_events`
        oe_rows = conn.execute(
            """
            SELECT condition_id, COUNT(*) AS cnt
            FROM order_events
            WHERE strategy_id = %s
              AND condition_id = ANY(%s)
              AND UPPER(event_type) IN ('SUBMIT', 'SUBMITTED', 'ORDER_SUBMITTED')
            GROUP BY condition_id
            """,
            (strategy_id, cids),
        ).fetchall()
        for orow in oe_rows:
            rec = records.get(str(orow["condition_id"]))
            if rec is not None:
                rec.orders_submitted = int(orow["cnt"] or 0)

        return records
    finally:
        conn.close()


def _bt_avg_entry_price(res: WindowBacktestResult) -> float | None:
    shares = res.up_bought_shares + res.dn_bought_shares
    if shares <= 1e-9:
        return None
    ex_fee = max(0.0, res.total_cost - res.total_fees)
    return ex_fee / shares


def _normalize_winner_label(raw: str) -> str:
    val = (raw or "").strip().lower()
    if val in {"up", "yes"}:
        return "Up"
    if val in {"down", "dn", "no"}:
        return "Down"
    if val == "tie":
        return "Tie"
    return raw.strip()


def _build_live_metrics(records: list[_LiveWindowRecord]) -> ParityMetricsBlock:
    n = len(records)
    traded = sum(1 for r in records if r.traded)
    maker = sum(r.maker_fills for r in records)
    taker = sum(r.taker_fills for r in records)
    total_fills = maker + taker
    fees = sum(r.total_fees for r in records)
    net_pnl = sum(r.net_pnl for r in records)

    wins = sum(1 for r in records if r.traded and r.net_pnl > 1e-6)
    losses = sum(1 for r in records if r.traded and r.net_pnl < -1e-6)
    flat = n - wins - losses

    qty_sum = 0.0
    notional_sum = 0.0
    for r in records:
        if r.fill_qty_sum > 1e-9:
            qty_sum += r.fill_qty_sum
            notional_sum += r.fill_notional_sum
        elif r.traded:
            sh = r.up_shares + r.dn_shares
            if sh > 1e-9:
                qty_sum += sh
                notional_sum += max(0.0, r.total_cost - r.total_fees)

    avg_entry = (notional_sum / qty_sum) if qty_sum > 1e-9 else None
    orders_sub = sum(r.orders_submitted for r in records)
    order_fill_rate = (total_fills / orders_sub) if orders_sub > 0 else None

    return ParityMetricsBlock(
        windows_evaluated=n,
        traded_windows=traded,
        trade_rate=(traded / n) if n > 0 else 0.0,
        total_fills=total_fills,
        maker_fills=maker,
        taker_fills=taker,
        fill_rate=(total_fills / n) if n > 0 else 0.0,
        maker_ratio=(maker / total_fills) if total_fills > 0 else 0.0,
        avg_entry_price=_opt_finite_float(avg_entry),
        total_fees=round(fees, 6),
        wins=wins,
        losses=losses,
        flat=flat,
        win_rate=(wins / (wins + losses)) if (wins + losses) > 0 else 0.0,
        net_pnl=round(net_pnl, 6),
        orders_submitted=orders_sub if orders_sub > 0 else None,
        order_fill_rate=_opt_finite_float(order_fill_rate),
    )


def _build_bt_metrics(results: list[WindowBacktestResult]) -> ParityMetricsBlock:
    n = len(results)
    traded = sum(
        1 for r in results if (r.maker_fills + r.taker_fills) > 0 or r.total_cost > 1e-9
    )
    maker = sum(r.maker_fills for r in results)
    taker = sum(r.taker_fills for r in results)
    total_fills = maker + taker
    fees = sum(r.total_fees for r in results)
    net_pnl = sum(r.net_pnl for r in results)

    wins = sum(
        1
        for r in results
        if ((r.maker_fills + r.taker_fills) > 0 or r.total_cost > 1e-9) and r.net_pnl > 1e-6
    )
    losses = sum(
        1
        for r in results
        if ((r.maker_fills + r.taker_fills) > 0 or r.total_cost > 1e-9) and r.net_pnl < -1e-6
    )
    flat = n - wins - losses

    qty_sum = sum(r.up_bought_shares + r.dn_bought_shares for r in results)
    notional_sum = sum(
        max(0.0, r.total_cost - r.total_fees)
        for r in results
        if (r.up_bought_shares + r.dn_bought_shares) > 1e-9
    )
    avg_entry = (notional_sum / qty_sum) if qty_sum > 1e-9 else None
    orders_sub = sum(r.orders_submitted for r in results)
    order_fill_rate = (total_fills / orders_sub) if orders_sub > 0 else None

    return ParityMetricsBlock(
        windows_evaluated=n,
        traded_windows=traded,
        trade_rate=(traded / n) if n > 0 else 0.0,
        total_fills=total_fills,
        maker_fills=maker,
        taker_fills=taker,
        fill_rate=(total_fills / n) if n > 0 else 0.0,
        maker_ratio=(maker / total_fills) if total_fills > 0 else 0.0,
        avg_entry_price=_opt_finite_float(avg_entry),
        total_fees=round(fees, 6),
        wins=wins,
        losses=losses,
        flat=flat,
        win_rate=(wins / (wins + losses)) if (wins + losses) > 0 else 0.0,
        net_pnl=round(net_pnl, 6),
        orders_submitted=orders_sub,
        order_fill_rate=_opt_finite_float(order_fill_rate),
    )


def compute_backtest_live_parity(
    dsn: str | None,
    strategy_id: str,
    params: StrategyParams | None = None,
    *,
    mode: str = "LIVE",
    limit_windows: int | None = None,
    config_fingerprint: str | None = None,
    since_utc: str | None = None,
    seed: int = 42,
    base_latency_ms: int = DEFAULT_BASE_LATENCY_MS,
    insert_latency_ms: int = DEFAULT_INSERT_LATENCY_MS,
    update_latency_ms: int = DEFAULT_UPDATE_LATENCY_MS,
    cancel_latency_ms: int = DEFAULT_CANCEL_LATENCY_MS,
    fill_model: Any | None = None,
    maker_fill_prob: float = DEFAULT_MAKER_FILL_PROB,
    slippage_prob: float = DEFAULT_SLIPPAGE_PROB,
    liquidity_consumption: bool = True,
    initial_bankroll_usdc: float = 1000.0,
    fallback_shared_tape: bool = True,
    pnl_mismatch_tol: float = 0.50,
    entry_price_tol: float = 0.03,
    warmup_lookback_hours: float = 48.0,
    strategy_cls: type | None = None,
) -> ParityAuditReport:
    """Replay recorded PG ``market_tape`` through NautilusTrader and audit parity vs live.

    Parameters
    ----------
    dsn : str | None
        Ledger DSN (``None`` resolves via ``POLY_MM_PG_DSN`` / local default).
    strategy_id : str
        Strategy identifier (e.g. ``"POLY-HAR-BTC60M"``, ``"POLY-PURE-BTC15M"``).
    params : StrategyParams | None
        Strategy parameters to replay. If ``None``, attempts to load the latest
        deployed params for ``strategy_id`` from ``strategy_config_deployments``.
    """
    resolved_params = params
    if resolved_params is None:
        resolved_params = load_deployed_params_from_pg(dsn, strategy_id)
    if resolved_params is None:
        raise ValueError(
            "StrategyParams must be provided when no deployment snapshot exists "
            f"for {strategy_id!r}"
        )

    live_map = _query_live_records(
        dsn,
        strategy_id=strategy_id,
        symbol=resolved_params.symbol,
        interval_mins=resolved_params.interval_mins,
        mode=mode,
        config_fingerprint=config_fingerprint,
        since_utc=since_utc,
    )
    if not live_map:
        empty_block = _build_live_metrics([])
        return ParityAuditReport(
            pg_dsn=str(dsn or ""),
            strategy_id=strategy_id,
            strategy_type=resolved_params.strategy_type,
            symbol=resolved_params.symbol,
            interval_mins=resolved_params.interval_mins,
            mode=mode.strip().upper(),
            windows_compared=0,
            live=empty_block,
            backtest=empty_block,
            trade_count_delta=0,
            trade_count_parity_ratio=1.0,
            window_agreement_rate=1.0,
            fill_rate_delta=0.0,
            avg_entry_price_delta=None,
            maker_ratio_delta=0.0,
            fee_delta=0.0,
            win_rate_delta=0.0,
            net_pnl_delta=0.0,
            mismatches=[],
            backtest_config={
                "base_latency_ms": base_latency_ms,
                "insert_latency_ms": insert_latency_ms,
                "update_latency_ms": update_latency_ms,
                "cancel_latency_ms": cancel_latency_ms,
                "maker_fill_prob": maker_fill_prob if fill_model is None else "custom",
                "slippage_prob": slippage_prob,
                "liquidity_consumption": liquidity_consumption,
            },
        )

    live_cids = list(live_map.keys())
    tape_windows = load_windows_from_pg_tape(
        dsn,
        symbol=resolved_params.symbol,
        interval_mins=resolved_params.interval_mins,
        strategy_id=strategy_id,
        condition_ids=live_cids,
    )
    by_cid: dict[str, MarketWindow] = {w.condition_id: w for w in tape_windows}

    if fallback_shared_tape:
        missing_cids = [cid for cid in live_cids if cid not in by_cid]
        if missing_cids:
            shared_windows = load_windows_from_pg_tape(
                dsn,
                symbol=resolved_params.symbol,
                interval_mins=resolved_params.interval_mins,
                strategy_id=None,
                condition_ids=missing_cids,
            )
            for w in shared_windows:
                by_cid.setdefault(w.condition_id, w)

    aligned_windows = sorted(by_cid.values(), key=lambda w: (w.start_ns, w.condition_id))
    if limit_windows is not None:
        aligned_windows = aligned_windows[: max(0, int(limit_windows))]

    if not aligned_windows:
        empty_block = _build_live_metrics([])
        return ParityAuditReport(
            pg_dsn=str(dsn or ""),
            strategy_id=strategy_id,
            strategy_type=resolved_params.strategy_type,
            symbol=resolved_params.symbol,
            interval_mins=resolved_params.interval_mins,
            mode=mode.strip().upper(),
            windows_compared=0,
            live=empty_block,
            backtest=empty_block,
            trade_count_delta=0,
            trade_count_parity_ratio=1.0,
            window_agreement_rate=1.0,
            fill_rate_delta=0.0,
            avg_entry_price_delta=None,
            maker_ratio_delta=0.0,
            fee_delta=0.0,
            win_rate_delta=0.0,
            net_pnl_delta=0.0,
            mismatches=[],
            backtest_config={
                "base_latency_ms": base_latency_ms,
                "insert_latency_ms": insert_latency_ms,
                "update_latency_ms": update_latency_ms,
                "cancel_latency_ms": cancel_latency_ms,
                "maker_fill_prob": maker_fill_prob if fill_model is None else "custom",
                "slippage_prob": slippage_prob,
                "liquidity_consumption": liquidity_consumption,
            },
        )

    # Re-index windows sequentially for clean engine TraderId/StrategyId naming
    reindexed_windows: list[MarketWindow] = []
    for idx, win in enumerate(aligned_windows):
        live_rec = live_map[win.condition_id]
        eff_winner = win.winner or _normalize_winner_label(live_rec.winner) or None
        reindexed_windows.append(
            MarketWindow(
                window_idx=idx,
                condition_id=win.condition_id,
                regime=win.regime,
                start_ns=win.start_ns,
                end_ns=win.end_ns,
                spot_open=win.spot_open,
                spot_close=win.spot_close,
                spot_instrument=win.spot_instrument,
                up_instrument=win.up_instrument,
                down_instrument=win.down_instrument,
                ticks=win.ticks,
                winner=eff_winner,
            )
        )

    warmup_ticks = load_causal_spot_warmup_from_pg(
        dsn,
        symbol=resolved_params.symbol,
        cutoff_ns=reindexed_windows[-1].start_ns,
        lookback_hours=warmup_lookback_hours,
    )

    fw_res = run_framework_backtest(
        resolved_params,
        windows=reindexed_windows,
        seed=seed,
        base_latency_ms=base_latency_ms,
        insert_latency_ms=insert_latency_ms,
        update_latency_ms=update_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
        fill_model=fill_model,
        maker_fill_prob=maker_fill_prob,
        slippage_prob=slippage_prob,
        liquidity_consumption=liquidity_consumption,
        initial_bankroll_usdc=initial_bankroll_usdc,
        strategy_cls=strategy_cls,
        name=f"parity-{strategy_id}",
        warmup_spot_ticks=warmup_ticks,
    )

    bt_by_cid: dict[str, WindowBacktestResult] = {
        r.condition_id: r for r in fw_res.summary.windows
    }
    ordered_live: list[_LiveWindowRecord] = []
    ordered_bt: list[WindowBacktestResult] = []
    mismatches: list[WindowParityMismatch] = []
    agreed = 0

    for win in reindexed_windows:
        cid = win.condition_id
        l_rec = live_map[cid]
        b_rec = bt_by_cid[cid]
        ordered_live.append(l_rec)
        ordered_bt.append(b_rec)

        bt_traded = (b_rec.maker_fills + b_rec.taker_fills) > 0 or b_rec.total_cost > 1e-9
        if l_rec.traded == bt_traded:
            agreed += 1

        l_avg = l_rec.avg_entry_price
        b_avg = _bt_avg_entry_price(b_rec)
        pnl_delta = round(b_rec.net_pnl - l_rec.net_pnl, 6)

        reasons: list[str] = []
        if l_rec.traded != bt_traded:
            reasons.append("trade_participation_mismatch")
        if abs(pnl_delta) > pnl_mismatch_tol:
            reasons.append("pnl_delta")
        if l_rec.traded and bt_traded:
            if (l_rec.maker_fills > 0) != (b_rec.maker_fills > 0) or (
                l_rec.taker_fills > 0
            ) != (b_rec.taker_fills > 0):
                reasons.append("liquidity_mix_mismatch")
            if l_avg is not None and b_avg is not None and abs(b_avg - l_avg) > entry_price_tol:
                reasons.append("entry_price_delta")
        norm_live_w = _normalize_winner_label(l_rec.winner)
        norm_bt_w = _normalize_winner_label(b_rec.winner)
        if norm_live_w in {"Up", "Down", "Tie"} and norm_live_w != norm_bt_w:
            reasons.append("winner_mismatch")

        if reasons:
            mismatches.append(
                WindowParityMismatch(
                    condition_id=cid,
                    winner=norm_live_w or norm_bt_w,
                    mismatch_reasons=reasons,
                    live_traded=l_rec.traded,
                    bt_traded=bt_traded,
                    live_maker_fills=l_rec.maker_fills,
                    bt_maker_fills=b_rec.maker_fills,
                    live_taker_fills=l_rec.taker_fills,
                    bt_taker_fills=b_rec.taker_fills,
                    live_avg_entry_price=_opt_finite_float(l_avg),
                    bt_avg_entry_price=_opt_finite_float(b_avg),
                    live_fees=round(l_rec.total_fees, 6),
                    bt_fees=round(b_rec.total_fees, 6),
                    live_net_pnl=round(l_rec.net_pnl, 6),
                    bt_net_pnl=round(b_rec.net_pnl, 6),
                    pnl_delta=pnl_delta,
                )
            )

    live_block = _build_live_metrics(ordered_live)
    bt_block = _build_bt_metrics(ordered_bt)

    if live_block.traded_windows > 0:
        trade_parity_ratio = bt_block.traded_windows / live_block.traded_windows
    else:
        trade_parity_ratio = 1.0 if bt_block.traded_windows == 0 else 0.0

    avg_entry_delta: float | None = None
    if live_block.avg_entry_price is not None and bt_block.avg_entry_price is not None:
        avg_entry_delta = round(bt_block.avg_entry_price - live_block.avg_entry_price, 6)

    n_cmp = len(reindexed_windows)
    return ParityAuditReport(
        pg_dsn=str(dsn or ""),
        strategy_id=strategy_id,
        strategy_type=resolved_params.strategy_type,
        symbol=resolved_params.symbol,
        interval_mins=resolved_params.interval_mins,
        mode=mode.strip().upper(),
        windows_compared=n_cmp,
        live=live_block,
        backtest=bt_block,
        trade_count_delta=bt_block.traded_windows - live_block.traded_windows,
        trade_count_parity_ratio=round(trade_parity_ratio, 6),
        window_agreement_rate=round(agreed / n_cmp, 6) if n_cmp > 0 else 1.0,
        fill_rate_delta=round(bt_block.fill_rate - live_block.fill_rate, 6),
        avg_entry_price_delta=avg_entry_delta,
        maker_ratio_delta=round(bt_block.maker_ratio - live_block.maker_ratio, 6),
        fee_delta=round(bt_block.total_fees - live_block.total_fees, 6),
        win_rate_delta=round(bt_block.win_rate - live_block.win_rate, 6),
        net_pnl_delta=round(bt_block.net_pnl - live_block.net_pnl, 6),
        mismatches=mismatches,
        backtest_config={
            "base_latency_ms": base_latency_ms,
            "insert_latency_ms": insert_latency_ms,
            "update_latency_ms": update_latency_ms,
            "cancel_latency_ms": cancel_latency_ms,
            "maker_fill_prob": maker_fill_prob if fill_model is None else "custom",
            "slippage_prob": slippage_prob,
            "liquidity_consumption": liquidity_consumption,
            "warmup_ticks_loaded": len(warmup_ticks),
        },
    )


__all__ = [
    "ParityAuditReport",
    "ParityMetricsBlock",
    "WindowParityMismatch",
    "compute_backtest_live_parity",
    "load_deployed_params_from_pg",
]
