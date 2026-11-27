"""SQLite WAL store for paper windows, shadow trades, and in-play trades."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from ..execution import all_in_unit_cost
from ..inplay import InPlayPreOpenPosition
from .constants import _utc_iso


class PaperStore:
    """SQLite persistence for every evaluated window, simulated fill, and official settlement."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self.conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS paper_windows (
                slug TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                end_epoch INTEGER NOT NULL,
                evaluated_at TEXT NOT NULL,
                secs_before_open REAL NOT NULL,
                fee_rate REAL NOT NULL,
                up_bid REAL,
                up_ask REAL,
                down_bid REAL,
                down_ask REAL,
                p_prior REAL,
                alpha_tilt REAL,
                p_model REAL,
                p_lead REAL,
                cl_live REAL,
                cl_twap60 REAL,
                cl_lag_secs REAL,
                headstart_source TEXT,
                action TEXT NOT NULL,
                side TEXT,
                regime TEXT,
                ask_price REAL,
                avg_fill_price REAL,
                limit_price REAL,
                shares REAL,
                stake_usdc REAL,
                expected_ev REAL,
                skip_reason TEXT,
                up_won INTEGER,
                won INTEGER,
                pnl_usdc REAL,
                settled_at TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_paper_unsettled
                ON paper_windows(settled_at, end_epoch);
            CREATE INDEX IF NOT EXISTS idx_paper_symbol
                ON paper_windows(symbol, start_epoch);
            CREATE TABLE IF NOT EXISTS inplay_shadow_trades (
                slug TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                end_epoch INTEGER NOT NULL,
                triggered_at TEXT NOT NULL,
                secs_left REAL NOT NULL,
                module TEXT NOT NULL,
                lead_side TEXT NOT NULL,
                z_v3 REAL NOT NULL,
                z_30m REAL NOT NULL,
                p_cl_gauss REAL NOT NULL,
                p_lgbm REAL NOT NULL,
                p_final REAL NOT NULL,
                rev_ask REAL,
                hold_bid REAL,
                expected_ev REAL,
                salvage_side TEXT,
                salvage_shares REAL,
                salvage_avg_bid REAL,
                salvage_net_proceeds REAL,
                snipe_side TEXT,
                snipe_shares REAL,
                snipe_stake_usdc REAL,
                snipe_avg_price REAL,
                snipe_unit_cost REAL,
                fee_rate REAL NOT NULL,
                feature_us REAL NOT NULL,
                lgbm_us REAL NOT NULL,
                total_compute_us REAL NOT NULL,
                clob_age_ms INTEGER,
                perp_age_ms INTEGER,
                chainlink_age_ms INTEGER,
                up_won INTEGER,
                snipe_won INTEGER,
                salvage_delta_pnl REAL,
                snipe_pnl REAL,
                total_inplay_pnl REAL,
                settled_at TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_inplay_unsettled
                ON inplay_shadow_trades(settled_at, end_epoch);
            CREATE TABLE IF NOT EXISTS inplay_maker_shadow (
                slug TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'd5c',
                symbol TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                end_epoch INTEGER NOT NULL,
                placed_at TEXT NOT NULL,
                secs_left REAL NOT NULL,
                side TEXT NOT NULL,
                z_v3 REAL NOT NULL,
                p_fair REAL NOT NULL,
                best_bid REAL NOT NULL,
                best_ask REAL NOT NULL,
                limit_price REAL NOT NULL,
                shares REAL NOT NULL,
                stake_usdc REAL NOT NULL,
                fee_rate REAL NOT NULL,
                touched INTEGER NOT NULL DEFAULT 0,
                strict_filled INTEGER NOT NULL DEFAULT 0,
                filled_at TEXT,
                fill_secs_left REAL,
                min_seen_ask REAL,
                up_won INTEGER,
                won INTEGER,
                pnl_strict_usdc REAL,
                pnl_touch_usdc REAL,
                settled_at TEXT,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (slug, tier)
            );
            CREATE INDEX IF NOT EXISTS idx_inplay_maker_unsettled
                ON inplay_maker_shadow(settled_at, end_epoch);
            """
        )
        self._migrate_inplay_maker_schema()
        self.conn.commit()

    def _migrate_inplay_maker_schema(self) -> None:
        """Atomically migrate legacy single-tier inplay_maker_shadow (PK=slug) to (slug, tier)."""
        cols = {
            str(r["name"])
            for r in self.conn.execute("PRAGMA table_info(inplay_maker_shadow)").fetchall()
        }
        if "tier" not in cols:
            with self.conn:
                self.conn.execute(
                    "ALTER TABLE inplay_maker_shadow RENAME TO inplay_maker_shadow_v1"
                )
                self.conn.execute(
                    """
                    CREATE TABLE inplay_maker_shadow (
                        slug TEXT NOT NULL,
                        tier TEXT NOT NULL DEFAULT 'd5c',
                        symbol TEXT NOT NULL,
                        start_epoch INTEGER NOT NULL,
                        end_epoch INTEGER NOT NULL,
                        placed_at TEXT NOT NULL,
                        secs_left REAL NOT NULL,
                        side TEXT NOT NULL,
                        z_v3 REAL NOT NULL,
                        p_fair REAL NOT NULL,
                        best_bid REAL NOT NULL,
                        best_ask REAL NOT NULL,
                        limit_price REAL NOT NULL,
                        shares REAL NOT NULL,
                        stake_usdc REAL NOT NULL,
                        fee_rate REAL NOT NULL,
                        touched INTEGER NOT NULL DEFAULT 0,
                        strict_filled INTEGER NOT NULL DEFAULT 0,
                        filled_at TEXT,
                        fill_secs_left REAL,
                        min_seen_ask REAL,
                        up_won INTEGER,
                        won INTEGER,
                        pnl_strict_usdc REAL,
                        pnl_touch_usdc REAL,
                        settled_at TEXT,
                        payload_json TEXT NOT NULL,
                        PRIMARY KEY (slug, tier)
                    )
                    """
                )
                self.conn.execute(
                    """
                    INSERT INTO inplay_maker_shadow (
                        slug, tier, symbol, start_epoch, end_epoch, placed_at, secs_left, side,
                        z_v3, p_fair, best_bid, best_ask, limit_price, shares, stake_usdc,
                        fee_rate, touched, strict_filled, filled_at, fill_secs_left,
                        min_seen_ask, up_won, won, pnl_strict_usdc, pnl_touch_usdc,
                        settled_at, payload_json
                    )
                    SELECT
                        slug, 'd5c', symbol, start_epoch, end_epoch, placed_at, secs_left, side,
                        z_v3, p_fair, best_bid, best_ask, limit_price, shares, stake_usdc,
                        fee_rate, touched, strict_filled, filled_at, fill_secs_left,
                        min_seen_ask, up_won, won, pnl_strict_usdc, pnl_touch_usdc,
                        settled_at, payload_json
                    FROM inplay_maker_shadow_v1
                    """
                )
                self.conn.execute("DROP TABLE inplay_maker_shadow_v1")
                self.conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_inplay_maker_unsettled
                        ON inplay_maker_shadow(settled_at, end_epoch)
                    """
                )
            cols.add("tier")

        # Idempotent v3 remediation columns (dynamic cancel & post-fill salvage exit)
        v3_cols = (
            ("cancelled", "INTEGER NOT NULL DEFAULT 0"),
            ("cancel_reason", "TEXT"),
            ("cancel_secs_left", "REAL"),
            ("salvaged", "INTEGER NOT NULL DEFAULT 0"),
            ("salvage_px", "REAL"),
            ("salvage_secs_left", "REAL"),
            ("salvage_net_usdc", "REAL"),
            ("pnl_rescued_usdc", "REAL"),
        )
        missing = [(c, ddl) for c, ddl in v3_cols if c not in cols]
        if missing:
            with self.conn:
                for col, ddl in missing:
                    self.conn.execute(f"ALTER TABLE inplay_maker_shadow ADD COLUMN {col} {ddl}")

    def has_evaluated(self, slug: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM paper_windows WHERE slug = ?",
            (slug,),
        ).fetchone()
        return row is not None

    def record_window(self, row: dict[str, Any]) -> bool:
        cols = [
            "slug",
            "symbol",
            "start_epoch",
            "end_epoch",
            "evaluated_at",
            "secs_before_open",
            "fee_rate",
            "up_bid",
            "up_ask",
            "down_bid",
            "down_ask",
            "p_prior",
            "alpha_tilt",
            "p_model",
            "p_lead",
            "cl_live",
            "cl_twap60",
            "cl_lag_secs",
            "headstart_source",
            "action",
            "side",
            "regime",
            "ask_price",
            "avg_fill_price",
            "limit_price",
            "shares",
            "stake_usdc",
            "expected_ev",
            "skip_reason",
            "payload_json",
        ]
        placeholders = ",".join("?" for _ in cols)
        with self.conn:
            cur = self.conn.execute(
                f"INSERT OR IGNORE INTO paper_windows ({','.join(cols)}) VALUES ({placeholders})",
                [row.get(c) for c in cols],
            )
        return cur.rowcount == 1

    def unsettled_windows(self, now_epoch: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT slug, symbol, start_epoch, end_epoch, action, side,
                   ask_price, avg_fill_price, shares, stake_usdc, fee_rate,
                   p_model, skip_reason, payload_json
            FROM paper_windows
            WHERE settled_at IS NULL AND end_epoch + 10 <= ?
            ORDER BY end_epoch ASC
            """,
            (now_epoch,),
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_window(
        self,
        slug: str,
        *,
        up_won: bool,
        won: int | None,
        pnl_usdc: float | None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE paper_windows
                SET up_won = ?, won = ?, pnl_usdc = ?, settled_at = ?
                WHERE slug = ? AND settled_at IS NULL
                """,
                (int(up_won), won, pnl_usdc, _utc_iso(), slug),
            )

    def summary(self) -> dict[str, Any]:
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM paper_windows ORDER BY start_epoch ASC, symbol ASC"
            ).fetchall()
        ]
        by_symbol: dict[str, Any] = {}
        symbols = sorted({r["symbol"] for r in rows})
        for sym in symbols:
            sub = [r for r in rows if r["symbol"] == sym]
            trades = [r for r in sub if r["action"] == "TRADE"]
            settled_trades = [r for r in trades if r["settled_at"] is not None]
            settled_all = [r for r in sub if r["settled_at"] is not None]

            total_stake = sum(float(r["stake_usdc"] or 0.0) for r in settled_trades)
            total_pnl = sum(float(r["pnl_usdc"] or 0.0) for r in settled_trades)
            wins = sum(int(r["won"] or 0) for r in settled_trades)
            n_st = len(settled_trades)

            # Equity drawdown
            cum = 0.0
            peak = 0.0
            max_dd = 0.0
            for r in settled_trades:
                cum += float(r["pnl_usdc"] or 0.0)
                peak = max(peak, cum)
                max_dd = min(max_dd, cum - peak)

            # Spread & cost diagnostics
            spreads = [
                0.5
                * (
                    (float(r["up_ask"]) - float(r["up_bid"]))
                    + (float(r["down_ask"]) - float(r["down_bid"]))
                )
                for r in sub
                if r["up_ask"] is not None
                and r["up_bid"] is not None
                and r["down_ask"] is not None
                and r["down_bid"] is not None
            ]
            unit_costs = [
                all_in_unit_cost(float(r["avg_fill_price"]), float(r["fee_rate"]))
                for r in settled_trades
                if r["avg_fill_price"] is not None
            ]
            avg_cost = float(np.mean(unit_costs)) if unit_costs else 0.0
            wr = wins / n_st if n_st > 0 else 0.0
            z_vs_cost = (
                (wr - avg_cost) / math.sqrt(max(avg_cost * (1.0 - avg_cost), 1e-6) / n_st)
                if n_st > 0 and 0.0 < avg_cost < 1.0
                else 0.0
            )

            skips: dict[str, int] = {}
            for r in sub:
                if r["action"] == "SKIP":
                    key = r["skip_reason"] or "unknown"
                    skips[key] = skips.get(key, 0) + 1

            shadows = [r for r in sub if r["action"] == "SHADOW"]
            settled_shadows = [r for r in shadows if r["settled_at"] is not None]
            shadow_wins = sum(int(r["won"] or 0) for r in settled_shadows)
            shadow_stake = sum(float(r["stake_usdc"] or 0.0) for r in settled_shadows)
            shadow_pnl = sum(float(r["pnl_usdc"] or 0.0) for r in settled_shadows)
            shadow_reasons: dict[str, int] = {}
            for r in shadows:
                key = r["skip_reason"] or "shadow"
                shadow_reasons[key] = shadow_reasons.get(key, 0) + 1

            regimes: dict[str, Any] = {}
            for reg in ("contrarian", "neutral", "aligned"):
                rs = [r for r in settled_trades if r["regime"] == reg]
                if rs:
                    r_stake = sum(float(x["stake_usdc"] or 0.0) for x in rs)
                    r_pnl = sum(float(x["pnl_usdc"] or 0.0) for x in rs)
                    r_wins = sum(int(x["won"] or 0) for x in rs)
                    regimes[reg] = {
                        "trades": len(rs),
                        "win_rate": round(r_wins / len(rs), 4),
                        "roi": round(r_pnl / r_stake, 4) if r_stake > 0 else 0.0,
                        "pnl_usdc": round(r_pnl, 4),
                        "avg_ask": round(float(np.mean([float(x["ask_price"]) for x in rs])), 4),
                    }

            trade_stakes = [
                float(r["stake_usdc"]) for r in trades if r["stake_usdc"] is not None
            ]
            entry_secs = [
                float(r["secs_before_open"])
                for r in trades
                if r["secs_before_open"] is not None
            ]
            n_sh = len(settled_shadows)
            by_symbol[sym] = {
                "windows_evaluated": len(sub),
                "windows_settled": len(settled_all),
                "trades_total": len(trades),
                "trades_settled": n_st,
                "trades_pending": len(trades) - n_st,
                "coverage": round(len(trades) / len(sub), 4) if sub else 0.0,
                "wins": wins,
                "win_rate": round(wr, 4),
                "avg_unit_cost": round(avg_cost, 4),
                "avg_spread": round(float(np.mean(spreads)), 4) if spreads else None,
                "avg_stake_usdc": (
                    round(float(np.mean(trade_stakes)), 2) if trade_stakes else None
                ),
                "min_stake_usdc": round(min(trade_stakes), 2) if trade_stakes else None,
                "max_stake_usdc": round(max(trade_stakes), 2) if trade_stakes else None,
                "avg_entry_secs": (
                    round(float(np.mean(entry_secs)), 1) if entry_secs else None
                ),
                "total_stake_usdc": round(total_stake, 4),
                "total_pnl_usdc": round(total_pnl, 4),
                "roi": round(total_pnl / total_stake, 4) if total_stake > 0 else 0.0,
                "max_drawdown_usdc": round(max_dd, 4),
                "z_vs_cost": round(z_vs_cost, 3),
                "shadow_total": len(shadows),
                "shadow_settled": n_sh,
                "shadow_wins": shadow_wins,
                "shadow_losses": max(n_sh - shadow_wins, 0),
                "shadow_win_rate": round(shadow_wins / n_sh, 4) if n_sh > 0 else 0.0,
                "shadow_stake_usdc": round(shadow_stake, 4),
                "shadow_pnl_usdc": round(shadow_pnl, 4),
                "shadow_roi": round(shadow_pnl / shadow_stake, 4) if shadow_stake > 0 else 0.0,
                "shadow_reasons": shadow_reasons,
                "regimes": regimes,
                "skip_counts": skips,
            }

        return {
            "total_windows": len(rows),
            "by_symbol": by_symbol,
            "inplay_shadow": self.inplay_summary(),
            "inplay_maker_shadow": self.inplay_maker_summary(),
        }

    def get_preopen_trade(self, slug: str) -> InPlayPreOpenPosition | None:
        row = self.conn.execute(
            """
            SELECT side, shares, stake_usdc, avg_fill_price, ask_price
            FROM paper_windows
            WHERE slug = ? AND action = 'TRADE'
            """,
            (slug,),
        ).fetchone()
        if row is None or not row["side"] or not row["shares"]:
            return None
        return InPlayPreOpenPosition(
            side=str(row["side"]),  # type: ignore[arg-type]
            shares=float(row["shares"]),
            stake_usdc=float(row["stake_usdc"] or 0.0),
            avg_price=float(row["avg_fill_price"] or row["ask_price"] or 0.5),
        )

    def has_inplay_trade(self, slug: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM inplay_shadow_trades WHERE slug = ?",
            (slug,),
        ).fetchone()
        return row is not None

    def record_inplay_trade(self, row: dict[str, Any]) -> bool:
        cols = [
            "slug",
            "symbol",
            "start_epoch",
            "end_epoch",
            "triggered_at",
            "secs_left",
            "module",
            "lead_side",
            "z_v3",
            "z_30m",
            "p_cl_gauss",
            "p_lgbm",
            "p_final",
            "rev_ask",
            "hold_bid",
            "expected_ev",
            "salvage_side",
            "salvage_shares",
            "salvage_avg_bid",
            "salvage_net_proceeds",
            "snipe_side",
            "snipe_shares",
            "snipe_stake_usdc",
            "snipe_avg_price",
            "snipe_unit_cost",
            "fee_rate",
            "feature_us",
            "lgbm_us",
            "total_compute_us",
            "clob_age_ms",
            "perp_age_ms",
            "chainlink_age_ms",
            "payload_json",
        ]
        placeholders = ",".join("?" for _ in cols)
        with self.conn:
            cur = self.conn.execute(
                f"INSERT OR IGNORE INTO inplay_shadow_trades ({','.join(cols)}) "
                f"VALUES ({placeholders})",
                [row.get(c) for c in cols],
            )
        return cur.rowcount == 1

    def unsettled_inplay_trades(self, now_epoch: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM inplay_shadow_trades
            WHERE settled_at IS NULL AND end_epoch + 10 <= ?
            ORDER BY end_epoch ASC
            """,
            (now_epoch,),
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_inplay_trade(
        self,
        slug: str,
        *,
        up_won: bool,
        snipe_won: int | None,
        salvage_delta_pnl: float,
        snipe_pnl: float,
    ) -> None:
        total = round(salvage_delta_pnl + snipe_pnl, 4)
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_shadow_trades
                SET up_won = ?, snipe_won = ?, salvage_delta_pnl = ?, snipe_pnl = ?,
                    total_inplay_pnl = ?, settled_at = ?
                WHERE slug = ? AND settled_at IS NULL
                """,
                (
                    int(up_won),
                    snipe_won,
                    round(salvage_delta_pnl, 4),
                    round(snipe_pnl, 4),
                    total,
                    _utc_iso(),
                    slug,
                ),
            )

    def inplay_summary(self) -> dict[str, Any]:
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM inplay_shadow_trades ORDER BY start_epoch ASC"
            ).fetchall()
        ]
        if not rows:
            return {"total": 0, "module_a": {}, "module_b": {}, "latency_us": {}}

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            settled = [r for r in sub if r["settled_at"] is not None]
            snipes = [r for r in settled if r["snipe_won"] is not None]
            wins = sum(int(r["snipe_won"] or 0) for r in snipes)
            snipe_stake = sum(float(r["snipe_stake_usdc"] or 0.0) for r in snipes)
            snipe_pnl = sum(float(r["snipe_pnl"] or 0.0) for r in settled)
            return {
                "triggered": len(sub),
                "settled": len(settled),
                "snipe_wins": wins,
                "snipe_losses": len(snipes) - wins,
                "snipe_win_rate": round(wins / len(snipes), 4) if snipes else 0.0,
                "snipe_stake_usdc": round(snipe_stake, 4),
                "snipe_roi": round(snipe_pnl / snipe_stake, 4) if snipe_stake > 0 else 0.0,
                "salvage_delta_pnl": round(
                    sum(float(r["salvage_delta_pnl"] or 0.0) for r in settled), 4
                ),
                "snipe_pnl": round(snipe_pnl, 4),
                "total_pnl": round(sum(float(r["total_inplay_pnl"] or 0.0) for r in settled), 4),
            }

        comp = [float(r["total_compute_us"]) for r in rows if r["total_compute_us"] is not None]
        by_symbol: dict[str, Any] = {}
        for sym in sorted({str(r["symbol"]).upper() for r in rows}):
            sub_s = [r for r in rows if str(r["symbol"]).upper() == sym]
            by_symbol[sym] = _agg(sub_s)
        return {
            "total": len(rows),
            "module_a": _agg([r for r in rows if r["module"] == "MODULE_A"]),
            "module_b": _agg([r for r in rows if r["module"] == "MODULE_B"]),
            "by_symbol": by_symbol,
            "latency_us": {
                "p50_compute_us": round(float(np.percentile(comp, 50)), 1) if comp else None,
                "p95_compute_us": round(float(np.percentile(comp, 95)), 1) if comp else None,
            },
        }

    def has_inplay_maker(self, slug: str, *, tier: str = "d5c") -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM inplay_maker_shadow WHERE slug = ? AND tier = ?",
            (slug, tier),
        ).fetchone()
        return row is not None

    def get_inplay_maker(self, slug: str, *, tier: str = "d5c") -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM inplay_maker_shadow WHERE slug = ? AND tier = ?",
            (slug, tier),
        ).fetchone()
        return dict(row) if row is not None else None

    def record_inplay_maker(self, row: dict[str, Any]) -> bool:
        cols = [
            "slug",
            "tier",
            "symbol",
            "start_epoch",
            "end_epoch",
            "placed_at",
            "secs_left",
            "side",
            "z_v3",
            "p_fair",
            "best_bid",
            "best_ask",
            "limit_price",
            "shares",
            "stake_usdc",
            "fee_rate",
            "min_seen_ask",
            "payload_json",
        ]
        vals = [row.get("tier") or "d5c" if c == "tier" else row.get(c) for c in cols]
        placeholders = ",".join("?" for _ in cols)
        with self.conn:
            cur = self.conn.execute(
                f"INSERT OR IGNORE INTO inplay_maker_shadow ({','.join(cols)}) "
                f"VALUES ({placeholders})",
                vals,
            )
        return cur.rowcount == 1

    def update_inplay_maker_fill(
        self,
        slug: str,
        *,
        tier: str = "d5c",
        touched: bool,
        strict_filled: bool,
        min_seen_ask: float,
        fill_secs_left: float | None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_maker_shadow
                SET touched = CASE WHEN ? THEN 1 ELSE touched END,
                    strict_filled = CASE WHEN ? THEN 1 ELSE strict_filled END,
                    filled_at = CASE
                        WHEN filled_at IS NULL AND (? OR ?) THEN ?
                        ELSE filled_at
                    END,
                    fill_secs_left = CASE
                        WHEN fill_secs_left IS NULL AND (? OR ?) THEN ?
                        ELSE fill_secs_left
                    END,
                    min_seen_ask = CASE
                        WHEN min_seen_ask IS NULL OR ? < min_seen_ask THEN ?
                        ELSE min_seen_ask
                    END
                WHERE slug = ? AND tier = ? AND settled_at IS NULL
                """,
                (
                    int(touched),
                    int(strict_filled),
                    int(touched),
                    int(strict_filled),
                    _utc_iso(),
                    int(touched),
                    int(strict_filled),
                    fill_secs_left,
                    min_seen_ask,
                    min_seen_ask,
                    slug,
                    tier,
                ),
            )

    def mark_inplay_maker_cancelled(
        self,
        slug: str,
        *,
        tier: str = "d5c",
        reason: str,
        cancel_secs_left: float,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_maker_shadow
                SET cancelled = 1,
                    cancel_reason = ?,
                    cancel_secs_left = ?
                WHERE slug = ? AND tier = ? AND settled_at IS NULL
                  AND strict_filled = 0 AND cancelled = 0
                """,
                (reason, round(cancel_secs_left, 3), slug, tier),
            )

    def update_inplay_maker_min_ask(
        self,
        slug: str,
        *,
        tier: str = "d5c",
        min_seen_ask: float,
    ) -> None:
        """Silently track post-cancel min_seen_ask to measure dodged toxic fills."""
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_maker_shadow
                SET min_seen_ask = CASE
                    WHEN min_seen_ask IS NULL OR ? < min_seen_ask THEN ?
                    ELSE min_seen_ask
                END
                WHERE slug = ? AND tier = ? AND settled_at IS NULL
                """,
                (min_seen_ask, min_seen_ask, slug, tier),
            )

    def mark_inplay_maker_salvaged(
        self,
        slug: str,
        *,
        tier: str = "d5c",
        salvage_px: float,
        salvage_secs_left: float,
        salvage_net_usdc: float,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_maker_shadow
                SET salvaged = 1,
                    salvage_px = ?,
                    salvage_secs_left = ?,
                    salvage_net_usdc = ?
                WHERE slug = ? AND tier = ? AND settled_at IS NULL
                  AND strict_filled = 1 AND salvaged = 0
                """,
                (
                    round(salvage_px, 4),
                    round(salvage_secs_left, 3),
                    round(salvage_net_usdc, 4),
                    slug,
                    tier,
                ),
            )

    def unsettled_inplay_makers(self, now_epoch: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM inplay_maker_shadow
            WHERE settled_at IS NULL AND end_epoch + 10 <= ?
            ORDER BY end_epoch ASC, tier ASC
            """,
            (now_epoch,),
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_inplay_maker(
        self,
        slug: str,
        *,
        tier: str = "d5c",
        up_won: bool,
        won: int,
        pnl_strict_usdc: float,
        pnl_touch_usdc: float,
        pnl_rescued_usdc: float | None = None,
    ) -> None:
        rescued = pnl_strict_usdc if pnl_rescued_usdc is None else pnl_rescued_usdc
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_maker_shadow
                SET up_won = ?, won = ?, pnl_strict_usdc = ?, pnl_touch_usdc = ?,
                    pnl_rescued_usdc = ?, settled_at = ?
                WHERE slug = ? AND tier = ? AND settled_at IS NULL
                """,
                (
                    int(up_won),
                    won,
                    round(pnl_strict_usdc, 4),
                    round(pnl_touch_usdc, 4),
                    round(rescued, 4),
                    _utc_iso(),
                    slug,
                    tier,
                ),
            )

    def inplay_maker_summary(self) -> dict[str, Any]:
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM inplay_maker_shadow ORDER BY start_epoch ASC, tier ASC"
            ).fetchall()
        ]
        if not rows:
            return {
                "placed": 0,
                "settled": 0,
                "strict_fills": 0,
                "touch_fills": 0,
                "cancelled": 0,
                "salvaged": 0,
                "by_tier": {},
                "by_symbol": {},
            }

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            settled = [r for r in sub if r["settled_at"] is not None]
            strict_s = [
                r
                for r in settled
                if int(r["strict_filled"] or 0) == 1 and int(r.get("cancelled") or 0) == 0
            ]
            touch_s = [
                r
                for r in settled
                if int(r["touched"] or 0) == 1 and int(r.get("cancelled") or 0) == 0
            ]
            canc_all = [r for r in sub if int(r.get("cancelled") or 0) == 1]
            canc_s = [r for r in settled if int(r.get("cancelled") or 0) == 1]
            dodged_losses = sum(
                1
                for r in canc_s
                if r.get("min_seen_ask") is not None
                and float(r["min_seen_ask"]) < float(r["limit_price"]) - 1e-9
                and int(r.get("won") or 0) == 0
            )
            missed_wins = sum(
                1
                for r in canc_s
                if r.get("min_seen_ask") is not None
                and float(r["min_seen_ask"]) < float(r["limit_price"]) - 1e-9
                and int(r.get("won") or 0) == 1
            )
            salv_all = [r for r in sub if int(r.get("salvaged") or 0) == 1]
            s_wins = sum(int(r["won"] or 0) for r in strict_s)
            t_wins = sum(int(r["won"] or 0) for r in touch_s)
            s_stake = sum(float(r["stake_usdc"] or 0.0) for r in strict_s)
            t_stake = sum(float(r["stake_usdc"] or 0.0) for r in touch_s)
            s_pnl = sum(float(r["pnl_strict_usdc"] or 0.0) for r in strict_s)
            r_pnl = sum(
                float(
                    r["pnl_rescued_usdc"]
                    if r.get("pnl_rescued_usdc") is not None
                    else (r["pnl_strict_usdc"] or 0.0)
                )
                for r in strict_s
            )
            t_pnl = sum(float(r["pnl_touch_usdc"] or 0.0) for r in touch_s)
            return {
                "placed": len(sub),
                "settled": len(settled),
                "strict_fills": len(strict_s),
                "strict_fill_rate": round(len(strict_s) / len(settled), 4) if settled else 0.0,
                "strict_wins": s_wins,
                "strict_losses": len(strict_s) - s_wins,
                "strict_win_rate": round(s_wins / len(strict_s), 4) if strict_s else 0.0,
                "strict_pnl_usdc": round(s_pnl, 4),
                "strict_roi": round(s_pnl / s_stake, 4) if s_stake > 0 else 0.0,
                "rescued_pnl_usdc": round(r_pnl, 4),
                "rescued_roi": round(r_pnl / s_stake, 4) if s_stake > 0 else 0.0,
                "salvage_saved_usdc": round(r_pnl - s_pnl, 4),
                "cancelled": len(canc_all),
                "cancel_dodged_losses": dodged_losses,
                "cancel_missed_wins": missed_wins,
                "salvaged": len(salv_all),
                "touch_fills": len(touch_s),
                "touch_fill_rate": round(len(touch_s) / len(settled), 4) if settled else 0.0,
                "touch_wins": t_wins,
                "touch_losses": len(touch_s) - t_wins,
                "touch_win_rate": round(t_wins / len(touch_s), 4) if touch_s else 0.0,
                "touch_pnl_usdc": round(t_pnl, 4),
                "touch_roi": round(t_pnl / t_stake, 4) if t_stake > 0 else 0.0,
            }

        groups: dict[str, list[dict[str, Any]]] = {}
        sym_groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for r in rows:
            tier = str(r.get("tier") or "d5c")
            sym = str(r.get("symbol") or "").upper()
            groups.setdefault(tier, []).append(r)
            sym_groups.setdefault(sym, {}).setdefault(tier, []).append(r)
        tier_order = sorted(groups.keys(), key=lambda t: (0 if t == "d5c" else 1, t))
        by_tier = {t: _agg(groups[t]) for t in tier_order}
        by_symbol: dict[str, dict[str, Any]] = {}
        for sym in sorted(sym_groups):
            t_ord = sorted(sym_groups[sym].keys(), key=lambda t: (0 if t == "d5c" else 1, t))
            by_symbol[sym] = {t: _agg(sym_groups[sym][t]) for t in t_ord}
        primary = "d5c" if "d5c" in by_tier else tier_order[0]
        return {
            **by_tier[primary],
            "primary_tier": primary,
            "by_tier": by_tier,
            "by_symbol": by_symbol,
        }

    def close(self) -> None:
        self.conn.close()

