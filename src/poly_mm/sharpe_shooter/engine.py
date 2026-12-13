"""Async live & dry-run execution engine for @sharpe-shooter Split + Sell-Only Maker."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import signal
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import websockets

from poly_mm.sharpe_shooter.config import SharpeShooterConfig
from poly_mm.sharpe_shooter.latency_guard import LatencyGuard, format_pnl_tg_message
from poly_mm.sharpe_shooter.pricing import SpotTwapTracker
from poly_mm.sharpe_shooter.state_machine import (
    DOWN,
    SIDE_NAME,
    UP,
    BookTop,
    CancelAction,
    PlaceSellAction,
    RestingAskOrder,
    SharpeShooterWindowSM,
)


def collateral_to_usdc(raw: object) -> float:
    """Convert CLOB collateral/conditional balance (6-dec micro-units or decimal) to float."""
    text = str(raw).strip()
    value = float(text)
    if "." not in text and abs(value) >= 1000:
        return value / 1_000_000
    return value


def _read_env_file(path: Path) -> dict[str, str]:
    loaded: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        key, value = stripped.split("=", 1)
        loaded[key.strip()] = value.strip().strip("'").strip('"')
    return loaded


def _pick(file_values: dict[str, str], *names: str) -> str:
    for name in names:
        value = (os.environ.get(name) or file_values.get(name) or "").strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if value:
            return value
    return ""


def resolve_live_secrets(env_file: str | Path | None) -> tuple[str, str]:
    file_values = _read_env_file(Path(env_file)) if env_file else {}
    private_key = _pick(file_values, "POLYMARKET_PRIVATE_KEY")
    wallet = _pick(
        file_values,
        "POLYMARKET_DEPOSIT_WALLET",
        "POLYMARKET_FUNDER",
        "POLYMARKET_WALLET_ADDRESS",
    )
    missing = []
    if not private_key:
        missing.append("POLYMARKET_PRIVATE_KEY")
    if not wallet:
        missing.append("POLYMARKET_DEPOSIT_WALLET")
    if missing:
        raise KeyError(",".join(missing))
    return private_key, wallet


def resolve_api_creds(env_file: str | Path | None) -> tuple[str, str, str] | None:
    file_values = _read_env_file(Path(env_file)) if env_file else {}
    key = _pick(file_values, "POLYMARKET_API_KEY")
    secret = _pick(file_values, "POLYMARKET_API_SECRET")
    passphrase = _pick(file_values, "POLYMARKET_PASSPHRASE")
    if key and secret and passphrase:
        return key, secret, passphrase
    return None


logger = logging.getLogger("sharpe_shooter")

GAMMA_API = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com/v2"
CLOB_TIME_URL = "https://clob.polymarket.com/time"
CLOB_MARKET_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
BINANCE_REST = "https://api.binance.com"
BINANCE_WS_BASE = "wss://stream.binance.com:9443/ws"
GEOBLOCK_URL = "https://polymarket.com/api/geoblock"
_CTF_DECIMALS = 1_000_000


@dataclass(slots=True)
class LatencyMetrics:
    place_ms: list[float]
    cancel_ms: list[float]
    split_ms: list[float]
    redeem_ms: list[float]

    @classmethod
    def empty(cls) -> LatencyMetrics:
        return cls([], [], [], [])

    def summary(self) -> dict[str, Any]:
        def _stat(arr: list[float]) -> dict[str, float | int]:
            if not arr:
                return {"n": 0}
            s = sorted(arr)
            n = len(s)
            return {
                "n": n,
                "p50": round(s[n // 2], 1),
                "p90": round(s[min(n - 1, int(n * 0.9))], 1),
                "max": round(s[-1], 1),
            }

        return {
            "place_ms": _stat(self.place_ms[-500:]),
            "cancel_ms": _stat(self.cancel_ms[-500:]),
            "split_ms": _stat(self.split_ms[-100:]),
            "redeem_ms": _stat(self.redeem_ms[-100:]),
        }


class EventJournal:
    """Append-only JSONL journal for full auditability, markouts, and post-trade forensics."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event_type: str, **payload: Any) -> None:
        rec = {
            "ts": round(time.time(), 4),
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "event": event_type,
            **payload,
        }
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if event_type in ("split_intent", "split", "place_sell", "window_settled"):
                f.flush()
                os.fsync(f.fileno())


class TelegramNotifier:
    """Best-effort non-blocking Telegram alert sender."""

    def __init__(self, env_file: str | Path | None) -> None:
        file_vals = _read_env_file(Path(env_file)) if (env_file and Path(env_file).exists()) else {}
        self._token = _pick(file_vals, "TELEGRAM_BOT_TOKEN")
        self._chat_id = _pick(file_vals, "TELEGRAM_CHAT_ID")

    @property
    def enabled(self) -> bool:
        return bool(self._token and self._chat_id)

    async def send(self, http: httpx.AsyncClient, text: str) -> None:
        if not self.enabled:
            return
        try:
            await http.post(
                f"https://api.telegram.org/bot{self._token}/sendMessage",
                json={"chat_id": self._chat_id, "text": text, "disable_web_page_preview": True},
                timeout=8.0,
            )
        except Exception as exc:
            logger.debug("telegram send failed: %s", exc)


async def build_async_client(env_file: str | Path | None) -> tuple[Any, str]:
    """Build ``polymarket.AsyncSecureClient`` using repo `.env` conventions."""
    import polymarket
    from polymarket.auth import BuilderApiKey, RelayerApiKey
    from polymarket.models.clob.api_key import ApiKeyCreds

    env_path = Path(env_file) if env_file else None
    file_vals = _read_env_file(env_path) if (env_path and env_path.exists()) else {}
    private_key, wallet = resolve_live_secrets(
        env_path if (env_path and env_path.exists()) else None
    )
    existing = resolve_api_creds(env_path if (env_path and env_path.exists()) else None)
    credentials = (
        ApiKeyCreds(key=existing[0], secret=existing[1], passphrase=existing[2])
        if existing is not None
        else None
    )

    rel_key = _pick(file_vals, "POLYMARKET_RELAYER_API_KEY")
    rel_addr = _pick(file_vals, "POLYMARKET_RELAYER_API_KEY_ADDRESS")
    b_key = _pick(file_vals, "POLYMARKET_BUILDER_API_KEY")
    b_sec = _pick(file_vals, "POLYMARKET_BUILDER_SECRET")
    b_pass = _pick(file_vals, "POLYMARKET_BUILDER_PASSPHRASE")

    api_key: Any = None
    if rel_key and rel_addr:
        api_key = RelayerApiKey(key=rel_key, address=rel_addr)
    elif b_key and b_sec and b_pass:
        api_key = BuilderApiKey(key=b_key, secret=b_sec, passphrase=b_pass)

    client = await polymarket.AsyncSecureClient.create(
        private_key=private_key,
        wallet=wallet,
        credentials=credentials,
        api_key=api_key,
    )
    return client, wallet


class SharpeShooterLiveEngine:
    """Standalone low-latency Split + Sell-Only Maker engine."""

    def __init__(self, config: SharpeShooterConfig) -> None:
        config.validate()
        self.cfg = config
        self.data_dir = Path(config.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pid_file = self.data_dir / "sharpe_shooter.pid"
        self._pid_lock = None
        self.journal = EventJournal(self.data_dir / "events.jsonl")
        self.notifier = TelegramNotifier(config.env_file)
        self.metrics = LatencyMetrics.empty()

        self.spot = SpotTwapTracker(
            vol_lookback_sec=config.vol_lookback_sec,
            vol_scale=config.vol_scale,
            default_sigma=config.default_sigma_per_sqrt_sec,
            min_sigma=config.min_sigma_per_sqrt_sec,
            max_sigma=config.max_sigma_per_sqrt_sec,
        )

        # Market tracking
        self.windows: dict[int, SharpeShooterWindowSM] = {}
        self.token_to_win_side: dict[str, tuple[int, int]] = {}
        self.books: dict[str, BookTop] = {}
        self._subscribed_tokens: set[str] = set()
        self._ws_resubscribe_event = asyncio.Event()
        self._splitting_ws: set[int] = set()
        self._redeeming_ws: set[int] = set()
        self._next_redeem_try: dict[int, float] = {}
        self._in_flight_side: set[tuple[int, int]] = set()
        self._relayer_lock = asyncio.Lock()
        self._seen_trade_ids: set[str] = set()
        self._dry_order_seq: int = 0

        # Session risk & accounting
        self._utc_day: str = datetime.now(UTC).strftime("%Y-%m-%d")
        self.daily_realized_pnl: float = 0.0
        self.daily_wins: int = 0
        self.daily_losses: int = 0
        self.session_realized_pnl: float = 0.0
        self._persisted_proceeds: dict[str, tuple[float, float, int]] = {}
        self._persisted_splits: dict[str, float] = {}
        self.consecutive_errors: int = 0
        self.halted: bool = False
        self.halt_reason: str = ""
        self._stop_event = asyncio.Event()

        self.latency_guard = LatencyGuard(
            enabled=config.latency_guard_enabled,
            pause_clob_ms=config.latency_pause_clob_ms,
            resume_clob_ms=config.latency_resume_clob_ms,
            pause_cancel_ms=config.latency_pause_cancel_ms,
            pause_place_ms=config.latency_pause_place_ms,
            spike_exec_ms=config.latency_spike_exec_ms,
            spike_pause_sec=config.latency_spike_pause_sec,
            consecutive_bad=config.latency_pause_consecutive_bad,
            consecutive_ok=config.latency_resume_consecutive_ok,
            pause_min_sec=config.latency_pause_min_sec,
        )
        self._loaded_size = self.journal._path.stat().st_size if self.journal._path.exists() else 0
        self._load_persisted_state()

        # Clients initialized at runtime
        self.http: httpx.AsyncClient | None = None
        self.client: Any | None = None
        self.wallet: str = ""

    # ------------------------------------------------------------------
    # Process lock & preflight
    # ------------------------------------------------------------------
    def _load_persisted_state(self) -> None:
        """Accumulate split lots and actual orders independently of wallet balances."""
        path = self.data_dir / "events.jsonl"
        self._conditions: dict[str, str] = {}
        self._orders: dict[str, dict[str, dict]] = {}
        self._settled: set[str] = set()
        self._attempted: set[str] = set()
        self._audit_wallet = ""
        self._recovery_only: set[str] = set()
        settled: dict[str, dict] = {}
        hashes = set()
        if path.exists():
            for raw in path.read_text().splitlines():
                if not raw.strip():
                    continue
                row = json.loads(raw)
                ev, slug = row["event"], row.get("slug")
                if (
                    ev == "split"
                    and bool(row.get("dry")) != self.cfg.dry_run
                    and self.cfg.capital_limit_usdc is not None
                ):
                    raise ValueError("Live and paper journals must use separate data directories")
                if not slug:
                    continue
                if row.get("condition_id"):
                    self._conditions[slug] = row["condition_id"]
                if ev == "split_intent":
                    self._attempted.add(slug)
                elif ev == "split":
                    tx = row.get("tx_hash")
                    if tx and not row.get("dry") and (slug, tx) in hashes:
                        continue
                    hashes.add((slug, tx))
                    self._persisted_splits[slug] = self._persisted_splits.get(slug, 0) + float(
                        row["usdc"]
                    )
                    self._persisted_proceeds.setdefault(slug, (0.0, 0.0, 0))
                elif ev == "place_sell":
                    self._orders.setdefault(slug, {})[row["order_id"]] = row
                elif ev == "fill":
                    up, dn, count = self._persisted_proceeds.get(slug, (0.0, 0.0, 0))
                    if row["side"] == "Up":
                        up += row["usdc"]
                    else:
                        dn += row["usdc"]
                    self._persisted_proceeds[slug] = up, dn, count + 1
                elif ev == "window_settled":
                    settled[slug] = row
        overlay = self.data_dir / "verified_settlements.json"
        if not self.cfg.dry_run and overlay.exists():
            audit = json.loads(overlay.read_text())
            self._audit_wallet = audit["wallet"]
            settled.update(audit["settled"])
        self._settled.update(settled)
        for row in settled.values():
            pnl = float(row["pnl_usdc"])
            self.session_realized_pnl += pnl
            if row["utc"][:10] == self._utc_day:
                self.daily_realized_pnl += pnl
                self.daily_wins += int(pnl > 1e-6)
                self.daily_losses += int(pnl < -1e-6)
        if self._attempted - self._persisted_splits.keys() - self._settled:
            self.halted, self.halt_reason = True, "Unconfirmed split intent; reconcile before retry"
        if self.daily_realized_pnl <= -self.cfg.max_daily_loss_usdc:
            self.halted, self.halt_reason = True, "Daily loss limit reached on restart"

    def _risk_blocked(self) -> bool:
        # Reserve a full window budget until its actual settlement is recorded.
        pending = sum(
            w.split_confirmed and w.realized_pnl_usdc is None for w in self.windows.values()
        ) + len(self._splitting_ws)
        return (
            self.halted
            or self.cfg.settlement_only
            or self._stop_event.is_set()
            or self.latency_guard.paused
            or bool(self._recovery_only)
            or self.daily_realized_pnl <= -self.cfg.max_daily_loss_usdc
            or max(1, pending) * self.cfg.effective_max_window_loss_usdc
            > self.cfg.max_daily_loss_usdc + self.daily_realized_pnl + 1e-8
        )

    async def _recover_inventory(self) -> None:
        """Quarantine all prior inventory, including expired windows, until settled."""
        if self.cfg.capital_limit_usdc is None and self.cfg.split_usdc > 10:
            raise RuntimeError("Live split exceeds 10 USDC")
        if self._audit_wallet and self._audit_wallet.lower() != self.wallet.lower():
            raise RuntimeError("Wrong wallet for verified settlement history")
        for slug, shares in self._persisted_splits.items():
            if slug in self._settled:
                continue
            ws = int(slug.removeprefix(self.cfg.slug_prefix))
            win = SharpeShooterWindowSM(slug, self._conditions[slug], ws, "", "", self.cfg)
            win.on_split_confirmed(shares)
            self.windows[ws] = win
            self._recovery_only.add(slug)
            if ws + self.cfg.interval_sec > time.time():
                await self._verify_sales(win, cancel_open=True)
        self.journal.write(
            "risk_restored",
            settlement_only=self.cfg.settlement_only,
            halted=self.halted,
            reason=self.halt_reason,
            daily_pnl_usdc=round(self.daily_realized_pnl, 6),
            pending=sorted(self._recovery_only),
        )

    async def _verify_sales(self, win: SharpeShooterWindowSM, *, cancel_open: bool = False) -> None:
        """Use cumulative matched quantity once per owned order. Fail closed on disagreement."""
        assert self.client is not None and self.http is not None
        sold, proceeds = [0.0, 0.0], [0.0, 0.0]
        orders = self._orders.get(win.slug, {})
        for oid, row in orders.items():
            info = await self.client.get_order(order_id=oid)
            status = str(info.status).upper()
            if not status.startswith(("CANCEL", "MATCHED", "EXPIRED")):
                if cancel_open:
                    await self.client.cancel_order(order_id=oid)
                    continue
                raise RuntimeError("order not terminal")
            idx = UP if row["side"] == "Up" else DOWN
            qty = float(info.size_matched)
            if not 0 <= qty <= float(row["size"]) + 1e-6:
                raise ValueError("invalid matched size")
            sold[idx] += qty
            proceeds[idx] += qty * float(row["price"])
        if cancel_open:
            return
        response = await self.http.get(
            f"{DATA_API}/activity",
            params={
                "user": self.wallet,
                "start": win.window_start_sec - self.cfg.interval_sec - 60,
                "end": win.window_start_sec + self.cfg.interval_sec + 30,
                "limit": 500,
            },
        )
        response.raise_for_status()
        page = response.json()
        if page["pagination"]["has_more"]:
            raise RuntimeError("wallet activity truncated")
        rows = [x for x in page["data"] if x["condition_id"] == win.condition_id]
        if abs(sum(x["size"] for x in rows if x["type"] == "SPLIT") - win.split_shares) > 1e-5:
            raise RuntimeError("wallet split mismatch")
        for idx in (UP, DOWN):
            sells = [x for x in rows if x["side"] == "SELL" and x["outcome_index"] == idx]
            if abs(sum(x["size"] for x in sells) - sold[idx]) > 1e-4:
                raise RuntimeError("unattributed or missing wallet sale")
            cash = sum(x["usdc_size"] for x in sells)
            if abs(cash - proceeds[idx]) > 1e-4:
                raise RuntimeError("wallet proceeds mismatch")
            proceeds[idx] = cash
        win.sold_shares[:] = sold
        win.sold_usdc[:] = proceeds
        win.fill_count = sum(x["side"] == "SELL" for x in rows)

    def _acquire_pid_lock(self) -> None:
        lock = self.pid_file.open("a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            lock.close()
            raise RuntimeError("Another sharpe_shooter instance owns the journal") from exc
        self._pid_lock = lock
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()

    def _release_pid_lock(self) -> None:
        if self._pid_lock is not None:
            self._pid_lock.truncate(0)
            self._pid_lock.close()
            self._pid_lock = None

    async def preflight(self) -> dict[str, Any]:
        """Run all safety checks before live or dry-run execution."""
        assert self.http is not None
        report: dict[str, Any] = {
            "dry_run": self.cfg.dry_run,
            "split_usdc": self.cfg.split_usdc,
            "max_window_loss_usdc": self.cfg.effective_max_window_loss_usdc,
            "max_daily_loss_usdc": self.cfg.max_daily_loss_usdc,
        }

        # 1. Geoblock check
        if self.cfg.check_geoblock:
            try:
                r = await self.http.get(GEOBLOCK_URL, timeout=10.0)
                geo = r.json()
                report["geoblock"] = geo
                logger.info("Geoblock check: %s", geo)
            except Exception as exc:
                report["geoblock_error"] = str(exc)
                logger.warning("Geoblock check failed: %s", exc)

        # 2. Warm up Binance 1s spot history (1000s = 16.7 min)
        await self._warmup_binance_spot()
        report["spot_seconds_warmed"] = self.spot.second_count
        report["spot_last_price"] = self.spot.last_price
        report["rv15_per_sqrt_sec"] = round(self.spot.sigma_per_sqrt_sec(int(time.time())), 7)

        # 3. Verify Gamma next 5m market discovery
        now_i = int(time.time())
        cur_ws = (now_i // self.cfg.interval_sec) * self.cfg.interval_sec
        nxt_ws = cur_ws + self.cfg.interval_sec
        m_info = await self._fetch_gamma_market(nxt_ws)
        report["next_market"] = m_info["slug"] if m_info else None

        # 4. Live SDK auth, closed-only, collateral balance & approvals
        if not self.cfg.dry_run:
            self.client, self.wallet = await build_async_client(self.cfg.env_file)
            report["wallet"] = self.wallet

            closed_only = await self.client.get_closed_only_mode()
            report["closed_only_mode"] = closed_only
            if closed_only:
                raise RuntimeError(
                    "Account/IP is in Polymarket CLOSED-ONLY mode! Aborting live start."
                )

            bal = await self.client.get_balance_allowance(asset_type="COLLATERAL")
            usdc = collateral_to_usdc(bal.balance)
            report["collateral_usdc"] = round(usdc, 4)
            needed = self.cfg.split_usdc + self.cfg.min_free_usdc_reserve
            logger.info(
                "Live wallet=%s collateral=$%.2f (need >= $%.2f)", self.wallet, usdc, needed
            )
            if usdc < needed:
                logger.warning(
                    "Free USDC collateral $%.2f < $%.2f (split=$%.1f + reserve=$%.1f); "
                    "waiting for redemptions before new split",
                    usdc,
                    needed,
                    self.cfg.split_usdc,
                    self.cfg.min_free_usdc_reserve,
                )

            if self.cfg.verify_approvals_on_start and hasattr(
                self.client, "get_trading_approvals_state"
            ):
                try:
                    appr = await self.client.get_trading_approvals_state()
                    report["approvals_fully_approved"] = bool(
                        getattr(appr, "is_fully_approved", True)
                    )
                    report["approvals"] = str(appr)
                    logger.info("Trading approvals state: %s", appr)
                except Exception as exc:
                    logger.warning("Could not fetch trading approvals state: %s", exc)
        else:
            report["wallet"] = "DRY_RUN_SIM"
            report["collateral_usdc"] = 1000.0

        self.journal.write("preflight", **report)
        return report

    async def _warmup_binance_spot(self) -> None:
        assert self.http is not None
        sym = self.cfg.binance_symbol.upper()
        try:
            r = await self.http.get(
                f"{BINANCE_REST}/api/v3/klines",
                params={"symbol": sym, "interval": "1s", "limit": 1000},
                timeout=10.0,
            )
            r.raise_for_status()
            rows = r.json()
            pairs = [(int(row[0]) // 1000, float(row[4])) for row in rows]
            self.spot.seed_second_prices(pairs)
            logger.info(
                "Binance warmup complete: %d 1s closes, last=%s=%.2f",
                len(pairs),
                sym,
                self.spot.last_price,
            )
        except Exception as exc:
            logger.warning("Binance 1s klines warmup failed (%s); falling back to 1m klines", exc)
            r = await self.http.get(
                f"{BINANCE_REST}/api/v3/klines",
                params={"symbol": sym, "interval": "1m", "limit": 20},
                timeout=10.0,
            )
            r.raise_for_status()
            rows = r.json()
            pairs = []
            for row in rows:
                t0 = int(row[0]) // 1000
                px = float(row[4])
                for s in range(t0, t0 + 60):
                    pairs.append((s, px))
            self.spot.seed_second_prices(pairs)

    async def _fetch_gamma_market(self, ws: int) -> dict[str, Any] | None:
        assert self.http is not None
        slug = f"{self.cfg.slug_prefix}{ws}"
        try:
            r = await self.http.get(f"{GAMMA_API}/markets", params={"slug": slug}, timeout=10.0)
            r.raise_for_status()
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                return None
            m = rows[0]
            cid = m.get("conditionId")
            tids = m.get("clobTokenIds")
            if isinstance(tids, str):
                tids = json.loads(tids)
            outcomes = m.get("outcomes")
            if isinstance(outcomes, str):
                outcomes = json.loads(outcomes)
            if not cid or not tids or len(tids) != 2:
                return None
            # Verify outcome ordering: 0=Up, 1=Down
            if outcomes and len(outcomes) == 2:
                o0 = str(outcomes[0]).strip().lower()
                if o0 in ("down", "no"):
                    tids = [tids[1], tids[0]]
            return {
                "slug": slug,
                "condition_id": str(cid),
                "up_token_id": str(tids[0]),
                "down_token_id": str(tids[1]),
            }
        except Exception as exc:
            logger.warning("Gamma fetch failed for %s: %s", slug, exc)
            return None

    async def _fetch_resolution(self, condition_id: str) -> int | None:
        assert self.http is not None
        try:
            r = await self.http.get(
                f"{DATA_API}/resolutions",
                params={"condition": condition_id},
                timeout=10.0,
            )
            r.raise_for_status()
            payload = r.json()
            rows = payload.get("data", []) if isinstance(payload, dict) else payload
            if not rows:
                return None
            row = rows[0]
            if str(row.get("status", "")).lower() != "resolved":
                return None
            payouts = row.get("payouts") or row.get("payout_numerators")
            if isinstance(payouts, list) and len(payouts) == 2:
                if float(payouts[0]) > float(payouts[1]):
                    return UP
                if float(payouts[1]) > float(payouts[0]):
                    return DOWN
            return None
        except Exception as exc:
            logger.debug("Resolution check failed for %s: %s", condition_id[:14], exc)
            return None

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------
    async def ensure_missing_approvals(self) -> list[str]:
        """Execute gasless approvals for any missing ERC20/ERC1155 trading allowances."""
        if self.cfg.dry_run:
            return []
        if self.client is None:
            self.client, self.wallet = await build_async_client(self.cfg.env_file)
        state = await self.client.get_trading_approvals_state()
        if getattr(state, "is_fully_approved", True):
            logger.info("All trading approvals already granted.")
            return []
        missing = getattr(state, "missing", None)
        txs: list[str] = []
        for item in getattr(missing, "erc20", ()) or ():
            logger.info("Approving ERC20 %s -> %s ...", item.token_address, item.spender)
            h = await self.client.approve_erc20(
                token_address=item.token_address,
                spender_address=item.spender,
                amount="max",
            )
            out = await h.wait()
            tx = str(getattr(out, "transaction_hash", "") or getattr(h, "transaction_id", ""))
            txs.append(f"erc20:{tx}")
        for item in getattr(missing, "erc1155", ()) or ():
            logger.info("Approving ERC1155 %s -> %s ...", item.token_address, item.operator)
            h = await self.client.approve_erc1155_for_all(
                token_address=item.token_address,
                operator_address=item.operator,
                approved=True,
            )
            out = await h.wait()
            tx = str(getattr(out, "transaction_hash", "") or getattr(h, "transaction_id", ""))
            txs.append(f"erc1155:{tx}")
        logger.info("Completed %d missing approvals: %s", len(txs), txs)
        return txs

    async def run(self, *, preflight_only: bool = False, approve_missing: bool = False) -> None:
        self._acquire_pid_lock()
        if self.journal._path.exists() and self.journal._path.stat().st_size != self._loaded_size:
            self._release_pid_lock()
            raise RuntimeError("Journal changed during startup; restart to replay")
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._request_stop)
            except NotImplementedError:
                pass

        try:
            async with httpx.AsyncClient(
                timeout=15.0,
                headers={"User-Agent": "sharpe-shooter/1.0"},
                http2=False,
            ) as http:
                self.http = http
                report = await self.preflight()
                logger.info("Preflight OK: %s", json.dumps(report, ensure_ascii=False))
                if approve_missing and not self.cfg.dry_run:
                    await self.ensure_missing_approvals()
                if preflight_only:
                    return

                if not self.cfg.dry_run:
                    await self._recover_inventory()
                if self.cfg.settlement_only:
                    # Recovery never starts price feeds, quoting or split workers.
                    while self.windows and not self._stop_event.is_set():
                        for win in list(self.windows.values()):
                            if (
                                time.time()
                                >= win.window_start_sec
                                + self.cfg.interval_sec
                                + self.cfg.redeem_delay_sec
                            ):
                                await self._settle_and_redeem(win)
                        if self.windows:
                            await asyncio.sleep(self.cfg.redeem_retry_sec)
                    return
                mode_tag = "DRY-RUN" if self.cfg.dry_run else "LIVE"
                if not self.cfg.dry_run and not self.cfg.tg_pnl_only:
                    await self.notifier.send(
                        http,
                        f"🚀 Sharpe-Shooter [{mode_tag}] started\n"
                        f"Split=${self.cfg.split_usdc}/win | "
                        f"MaxWinLoss=${self.cfg.effective_max_window_loss_usdc:.2f} | "
                        f"DailySL=${self.cfg.max_daily_loss_usdc:.2f}\n"
                        f"Wallet={self.wallet[:10]}... | "
                        f"Collateral=${report.get('collateral_usdc')}",
                    )

                tasks = [
                    asyncio.create_task(self._binance_ws_loop(), name="binance_ws"),
                    asyncio.create_task(self._poly_market_ws_loop(), name="poly_market_ws"),
                    asyncio.create_task(self._lifecycle_loop(), name="lifecycle"),
                    asyncio.create_task(self._latency_probe_loop(), name="latency_probe"),
                    asyncio.create_task(self._reconcile_loop(), name="reconcile"),
                    asyncio.create_task(self._heartbeat_loop(), name="heartbeat"),
                ]
                if not self.cfg.dry_run and self.client is not None:
                    tasks.append(
                        asyncio.create_task(self._poly_user_ws_loop(), name="poly_user_ws")
                    )

                await self._stop_event.wait()
                logger.info("Shutdown signal received; canceling all open orders...")
                await self._emergency_cancel_all("shutdown")

                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

                if not self.cfg.dry_run and not self.cfg.tg_pnl_only:
                    await self.notifier.send(
                        http,
                        f"🛑 Sharpe-Shooter [{mode_tag}] stopped cleanly.\n"
                        f"Session PnL=${self.session_realized_pnl:+.2f} | "
                        f"Reason={self.halt_reason or 'signal'}",
                    )
        finally:
            if self.client is not None:
                try:
                    await self.client.close()
                except Exception:
                    pass
            self._release_pid_lock()

    def _request_stop(self) -> None:
        if not self._stop_event.is_set():
            self._stop_event.set()

    # ------------------------------------------------------------------
    # Stream 1: Direct Binance bookTicker WebSocket
    # ------------------------------------------------------------------
    async def _binance_ws_loop(self) -> None:
        url = f"{BINANCE_WS_BASE}/{self.cfg.binance_symbol.lower()}@bookTicker"
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=10) as ws:
                    logger.info("Connected Binance WS: %s", url)
                    backoff = 1.0
                    async for raw in ws:
                        if self._stop_event.is_set():
                            break
                        msg = json.loads(raw)
                        b = msg.get("b")
                        a = msg.get("a")
                        if b and a:
                            mid = 0.5 * (float(b) + float(a))
                            now = time.time()
                            self.spot.on_tick(now, mid)
                            await self._evaluate_all_windows(now)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Binance WS error (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    # ------------------------------------------------------------------
    # Stream 2: Direct Polymarket Market WebSocket
    # ------------------------------------------------------------------
    async def _poly_market_ws_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            tokens = sorted(self._subscribed_tokens)
            if not tokens:
                self._ws_resubscribe_event.clear()
                try:
                    await asyncio.wait_for(self._ws_resubscribe_event.wait(), timeout=2.0)
                except TimeoutError:
                    pass
                continue

            try:
                async with websockets.connect(CLOB_MARKET_WS, ping_interval=None) as ws:
                    sub_msg = {
                        "type": "market",
                        "assets_ids": tokens,
                        "custom_feature_enabled": True,
                    }
                    await ws.send(json.dumps(sub_msg))
                    subscribed_now = set(tokens)
                    logger.info("Connected Polymarket Market WS (%d tokens)", len(tokens))
                    backoff = 1.0

                    async def _pinger() -> None:
                        while True:
                            await asyncio.sleep(10.0)
                            await ws.send("PING")

                    ping_task = asyncio.create_task(_pinger())
                    try:
                        while not self._stop_event.is_set():
                            # Dynamically subscribe newly discovered window tokens without dropping
                            new_tokens = sorted(self._subscribed_tokens - subscribed_now)
                            if new_tokens:
                                await ws.send(
                                    json.dumps(
                                        {
                                            "assets_ids": new_tokens,
                                            "operation": "subscribe",
                                            "custom_feature_enabled": True,
                                        }
                                    )
                                )
                                subscribed_now.update(new_tokens)
                                logger.info(
                                    "Market WS dynamically subscribed %d new tokens",
                                    len(new_tokens),
                                )

                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            except TimeoutError:
                                continue

                            if raw == "PONG" or not raw:
                                continue
                            data = json.loads(raw)
                            events = data if isinstance(data, list) else [data]
                            now = time.time()
                            touched_ws: set[int] = set()
                            for ev in events:
                                touched = self._handle_market_event(ev, now)
                                if touched is not None:
                                    touched_ws.add(touched)
                            for w_start in touched_ws:
                                await self._evaluate_window(w_start, now)
                    finally:
                        ping_task.cancel()
                        await asyncio.gather(ping_task, return_exceptions=True)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(
                    "Polymarket Market WS error (%s); reconnecting in %.1fs", exc, backoff
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    def _handle_market_event(self, ev: dict[str, Any], now: float) -> int | None:
        etype = ev.get("event_type") or ev.get("type")
        if etype == "best_bid_ask":
            aid = str(ev.get("asset_id") or "")
            bb = ev.get("best_bid")
            ba = ev.get("best_ask")
            if aid and bb is not None and ba is not None:
                return self._update_book(aid, float(bb), float(ba), now)
        elif etype == "book":
            aid = str(ev.get("asset_id") or "")
            bids = ev.get("bids") or []
            asks = ev.get("asks") or []
            if aid and bids and asks:
                bb = max(float(x["price"]) for x in bids)
                ba = min(float(x["price"]) for x in asks)
                return self._update_book(aid, bb, ba, now)
        elif etype == "price_change":
            touched: int | None = None
            for pc in ev.get("price_changes") or []:
                aid = str(pc.get("asset_id") or "")
                bb = pc.get("best_bid")
                ba = pc.get("best_ask")
                if aid and bb is not None and ba is not None:
                    t = self._update_book(aid, float(bb), float(ba), now)
                    if t is not None:
                        touched = t
            return touched
        elif etype == "last_trade_price" and self.cfg.dry_run:
            # In dry-run, simulate fills when live prints hit at or above our resting SELL ask
            aid = str(ev.get("asset_id") or "")
            px = ev.get("price")
            sz = ev.get("size")
            side = str(ev.get("side") or "").upper()
            if aid in self.token_to_win_side and px is not None and sz is not None:
                ws_k, s_idx = self.token_to_win_side[aid]
                self._simulate_dry_print_fill(ws_k, s_idx, float(px), float(sz), side, now)
        return None

    def _update_book(
        self, token_id: str, best_bid: float, best_ask: float, now: float
    ) -> int | None:
        if token_id not in self.token_to_win_side:
            return None
        self.books[token_id] = BookTop(best_bid=best_bid, best_ask=best_ask, updated_ts=now)
        ws_k, s_idx = self.token_to_win_side[token_id]
        # In dry-run, a Bid >= resting ask guarantees an immediate sweep fill
        if self.cfg.dry_run:
            win = self.windows.get(ws_k)
            if win is not None:
                order = win.active_orders[s_idx]
                if (
                    order is not None
                    and not order.cancel_requested
                    and best_bid >= order.price - 1e-9
                ):
                    self._record_fill(
                        win=win,
                        side_idx=s_idx,
                        order_id=order.order_id,
                        delta=order.remaining_size,
                        price=order.price,
                        now=now,
                        source="dry_bid_cross",
                    )
        return ws_k

    def _simulate_dry_print_fill(
        self,
        ws_k: int,
        side_idx: int,
        print_px: float,
        print_sz: float,
        taker_side: str,
        now: float,
    ) -> None:
        win = self.windows.get(ws_k)
        if win is None:
            return
        # Direct hit on our resting SELL order when taker BUYs same token >= our ask
        if taker_side == "BUY":
            order = win.active_orders[side_idx]
            if order is not None and not order.cancel_requested and print_px >= order.price - 1e-9:
                # Require quote to have rested >= 1s for at-touch fills (realistic FIFO)
                if print_px >= order.price + 0.0099 or (now - order.placed_ts) >= 1.0:
                    fill_q = min(order.remaining_size, print_sz)
                    if fill_q >= 0.01:
                        self._record_fill(
                            win=win,
                            side_idx=side_idx,
                            order_id=order.order_id,
                            delta=fill_q,
                            price=order.price,
                            now=now,
                            source="dry_print",
                        )

    # ------------------------------------------------------------------
    # Stream 3: Authenticated Polymarket User Stream (instant fills & cancels)
    # ------------------------------------------------------------------
    async def _poly_user_ws_loop(self) -> None:
        from polymarket.streams import UserSpec

        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                assert self.client is not None
                handle = await self.client.subscribe(UserSpec())
                logger.info("Connected Polymarket User WS")
                backoff = 1.0
                async for event in handle:
                    if self._stop_event.is_set():
                        break
                    self._handle_user_event(event)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Polymarket User WS error (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    def _handle_user_event(self, event: Any) -> None:
        etype = getattr(event, "type", "")
        payload = getattr(event, "payload", None)
        if payload is None:
            return
        now = time.time()

        if etype == "order":
            oid = str(getattr(payload, "id", ""))
            status = str(getattr(payload, "status", "")).upper()
            size_matched = float(getattr(payload, "size_matched", 0.0) or 0.0)
            price = float(getattr(payload, "price", 0.0) or 0.0)
            aid = str(getattr(payload, "asset_id", ""))
            if aid not in self.token_to_win_side:
                return
            ws_k, s_idx = self.token_to_win_side[aid]
            win = self.windows.get(ws_k)
            if win is None:
                return
            order = win.active_orders[s_idx]
            if order is not None and order.order_id == oid:
                delta = size_matched - order.filled_size
                if delta > 1e-6:
                    self._record_fill(
                        win=win,
                        side_idx=s_idx,
                        order_id=oid,
                        delta=delta,
                        price=price or order.price,
                        now=now,
                        source="user_ws_order",
                    )
                if status in ("CANCELED", "CANCELLED", "MATCHED", "EXPIRED") or status.startswith(
                    "CANCELED"
                ):
                    win.on_order_closed(s_idx, oid)
                    self.journal.write(
                        "order_closed",
                        slug=win.slug,
                        side=SIDE_NAME[s_idx],
                        order_id=oid,
                        status=status,
                    )

        elif etype == "trade":
            tid = str(getattr(payload, "id", ""))
            if tid and tid in self._seen_trade_ids:
                return
            if tid:
                self._seen_trade_ids.add(tid)
            # Authoritative fill accounting uses monotonic `order.size_matched` to guarantee
            # zero double-counting on partial fills; trigger an immediate order reconcile here.
            maker_orders = getattr(payload, "maker_orders", None) or []
            for mo in maker_orders:
                oid = str(getattr(mo, "order_id", ""))
                aid = str(getattr(mo, "asset_id", ""))
                if aid not in self.token_to_win_side:
                    continue
                ws_k, s_idx = self.token_to_win_side[aid]
                win = self.windows.get(ws_k)
                if win is None:
                    continue
                order = win.active_orders[s_idx]
                if order is not None and order.order_id == oid:
                    asyncio.create_task(self._reconcile_single_order(win, s_idx, oid))

    def _record_fill(
        self,
        *,
        win: SharpeShooterWindowSM,
        side_idx: int,
        order_id: str,
        delta: float,
        price: float,
        now: float,
        source: str,
    ) -> None:
        win.on_fill(side_idx=side_idx, order_id=order_id, filled_delta=delta, price=price)
        fair = self.spot.compute_fair(
            now_ts=now,
            window_start_sec=win.window_start_sec,
            interval_sec=self.cfg.interval_sec,
            twap_sec=self.cfg.twap_window_sec,
            shock_window_sec=self.cfg.spot_shock_window_sec,
        )
        fair_p = (fair.fair_up if side_idx == UP else fair.fair_down) if fair else None
        sp_bps = (fair.adverse_up_bps if side_idx == UP else fair.adverse_down_bps) if fair else 0.0
        logger.info(
            "FILL [%s] %s SELL %s %.2f @ %.2f (fair=%s edge=%s adv_spot=%+.1fbp | Up=%.1f Dn=%.1f)",
            source,
            win.slug,
            SIDE_NAME[side_idx],
            delta,
            price,
            f"{fair_p:.3f}" if fair_p is not None else "n/a",
            f"{(price - fair_p) * 100:+.2f}c" if fair_p is not None else "n/a",
            sp_bps,
            win.sold_shares[UP],
            win.sold_shares[DOWN],
        )
        self.journal.write(
            "fill",
            slug=win.slug,
            condition_id=win.condition_id,
            dt=round(now - win.window_start_sec, 2),
            side=SIDE_NAME[side_idx],
            order_id=order_id,
            shares=round(delta, 4),
            price=round(price, 4),
            usdc=round(delta * price, 4),
            fair_prob=round(fair_p, 4) if fair_p is not None else None,
            adv_spot_bps=round(sp_bps, 2),
            source=source,
        )
        # Schedule +1s and +5s markout audit for real-world toxic-flow tracking!
        asyncio.create_task(
            self._log_markout(
                win.slug, win.token_id_for(side_idx), SIDE_NAME[side_idx], price, delta
            )
        )

    async def _log_markout(
        self, slug: str, token_id: str, side_name: str, fill_price: float, shares: float
    ) -> None:
        mo1 = mo5 = None
        try:
            await asyncio.sleep(1.0)
            b1 = self.books.get(token_id)
            if b1:
                mo1 = round((fill_price - 0.5 * (b1.best_bid + b1.best_ask)) * 100.0, 2)
            await asyncio.sleep(4.0)
            b5 = self.books.get(token_id)
            if b5:
                mo5 = round((fill_price - 0.5 * (b5.best_bid + b5.best_ask)) * 100.0, 2)
            self.journal.write(
                "fill_markout",
                slug=slug,
                side=side_name,
                price=fill_price,
                shares=round(shares, 4),
                mo_1s_cents=mo1,
                mo_5s_cents=mo5,
            )
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------
    # Window lifecycle: Discover -> Pre-Split -> Quote -> Settle -> Redeem
    # ------------------------------------------------------------------
    async def _lifecycle_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                now = time.time()
                self._check_utc_day_rollover()
                now_i = int(now)
                cur_ws = (now_i // self.cfg.interval_sec) * self.cfg.interval_sec
                nxt_ws = cur_ws + self.cfg.interval_sec

                # 1. Discover & register current + next window
                for ws in (cur_ws, nxt_ws):
                    if (
                        ws not in self.windows
                        and not self._risk_blocked()
                        and (f"{self.cfg.slug_prefix}{ws}" not in self._settled)
                    ):
                        # Only enter current window if enough time remains (>= 45s)
                        if ws == cur_ws and (ws + self.cfg.interval_sec - now) < 45.0:
                            continue
                        if ws == nxt_ws and (ws - now) > self.cfg.split_lead_sec + 10.0:
                            continue
                        info = await self._fetch_gamma_market(ws)
                        if info is not None:
                            sm = SharpeShooterWindowSM(
                                slug=info["slug"],
                                condition_id=info["condition_id"],
                                window_start_sec=ws,
                                up_token_id=info["up_token_id"],
                                down_token_id=info["down_token_id"],
                                config=self.cfg,
                            )
                            self.windows[ws] = sm
                            self.token_to_win_side[sm.up_token_id] = (ws, UP)
                            self.token_to_win_side[sm.down_token_id] = (ws, DOWN)
                            self._subscribed_tokens.add(sm.up_token_id)
                            self._subscribed_tokens.add(sm.down_token_id)
                            self._ws_resubscribe_event.set()
                            asyncio.create_task(self._seed_window_books(sm))
                            logger.info(
                                "Registered window %s (cid=%s)", sm.slug, sm.condition_id[:14]
                            )

                # 2. Trigger pre-open SPLIT when within `split_lead_sec`
                active_splits = sum(
                    1 for w in self.windows.values() if w.split_confirmed and not w.redeemed
                ) + len(self._splitting_ws)
                for ws, win in list(self.windows.items()):
                    if self._risk_blocked():
                        break
                    if (
                        not win.split_confirmed
                        and ws not in self._splitting_ws
                        and (ws - now) <= self.cfg.split_lead_sec
                        and (ws + self.cfg.interval_sec - now) >= 35.0
                        and active_splits < self.cfg.max_concurrent_splits
                        and (active_splits + 1) * self.cfg.effective_max_window_loss_usdc
                        <= self.cfg.max_daily_loss_usdc + self.daily_realized_pnl + 1e-8
                        and (
                            self.cfg.capital_limit_usdc is None
                            or (active_splits + 1) * self.cfg.split_usdc
                            <= self.cfg.capital_limit_usdc
                        )
                    ):
                        self._splitting_ws.add(ws)
                        active_splits += 1
                        asyncio.create_task(self._execute_split(win))

                # 3. Evaluate all active windows (enforces cutoff even if WS quiet)
                await self._evaluate_all_windows(now)

                # 4. Settle & Auto-Redeem closed windows
                for ws, win in list(self.windows.items()):
                    close_ts = ws + self.cfg.interval_sec
                    if now < close_ts + self.cfg.redeem_delay_sec:
                        continue
                    if ws in self._splitting_ws:
                        continue
                    if not win.split_confirmed:
                        self._cleanup_window(ws)
                        continue
                    if (
                        not win.redeemed
                        and ws not in self._redeeming_ws
                        and now >= self._next_redeem_try.get(ws, 0.0)
                    ):
                        self._redeeming_ws.add(ws)
                        asyncio.create_task(self._settle_and_redeem(win))

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Lifecycle loop error: %s", exc)
            await asyncio.sleep(1.0)

    def _check_utc_day_rollover(self) -> None:
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        if day != self._utc_day:
            logger.info(
                "UTC day rollover %s -> %s (prev daily PnL=$%+.2f)",
                self._utc_day,
                day,
                self.daily_realized_pnl,
            )
            self._utc_day = day
            self.daily_realized_pnl = 0.0
            self.daily_wins = 0
            self.daily_losses = 0

    async def _latency_probe_loop(self) -> None:
        """Periodically probe CLOB /time RTT and auto-pause/resume strategy on latency spikes."""
        if not self.cfg.latency_guard_enabled:
            return
        if self.http is not None:
            try:
                await self.http.get(CLOB_TIME_URL, timeout=5.0)
            except Exception:
                pass
        while not self._stop_event.is_set():
            await asyncio.sleep(self.cfg.latency_probe_interval_sec)
            if self.http is None:
                continue
            t0 = time.monotonic()
            rtt_ms: float | None = None
            try:
                r = await self.http.get(CLOB_TIME_URL, timeout=3.0)
                if r.status_code == 200:
                    rtt_ms = (time.monotonic() - t0) * 1000.0
            except Exception:
                rtt_ms = None
            # Keep AsyncSecureClient's authenticated CLOB connection pool permanently warm so
            # post_order / cancel_order never suffer 1-3s idle TCP/TLS reconnect stalls.
            if not self.cfg.dry_run and self.client is not None:
                try:
                    started = time.monotonic()
                    await self.client.get_balance_allowance(asset_type="COLLATERAL")
                    auth_ms = (time.monotonic() - started) * 1000
                    if rtt_ms is not None:
                        rtt_ms = max(auth_ms, rtt_ms)
                except Exception:
                    rtt_ms = None
            now = time.time()
            transition = self.latency_guard.on_probe(now, rtt_ms)
            if transition:
                await self._handle_latency_transition(transition, now)

    async def _handle_latency_transition(self, transition: str, now: float) -> None:
        snap = self.latency_guard.snapshot()
        if transition.startswith("paused:"):
            reason = transition.split(":", 1)[1]
            logger.warning("LATENCY PAUSE activated (%s); canceling all resting orders!", reason)
            self.journal.write("latency_pause", **{**snap, "reason": reason})
            await self._evaluate_all_windows(now)
        elif transition.startswith("resumed:"):
            reason = transition.split(":", 1)[1]
            logger.info("LATENCY RESUMED (%s); re-enabling quoting & splits", reason)
            self.journal.write("latency_resume", **{**snap, "reason": reason})

    async def _execute_split(self, win: SharpeShooterWindowSM) -> None:
        t0 = time.monotonic()
        try:
            if self.cfg.dry_run:
                await asyncio.sleep(0.05)
                win.on_split_confirmed(self.cfg.split_usdc, tx_hash="dry_split")
                dt_ms = (time.monotonic() - t0) * 1000.0
                self.metrics.split_ms.append(dt_ms)
                logger.info("SPLIT [DRY] %s $%.2f (%.0fms)", win.slug, self.cfg.split_usdc, dt_ms)
                self.journal.write(
                    "split",
                    slug=win.slug,
                    usdc=self.cfg.split_usdc,
                    rtt_ms=round(dt_ms, 1),
                    dry=True,
                )
                return

            assert self.client is not None
            async with self._relayer_lock:
                if (
                    self._risk_blocked()
                    or win.slug in self._attempted
                    or win.slug in self._persisted_splits
                ):
                    return
                used = sum(
                    w.split_shares
                    for w in self.windows.values()
                    if w.split_confirmed and not w.redeemed
                )
                limit = self.cfg.capital_limit_usdc or 10.0
                if limit is not None and used + self.cfg.split_usdc > limit:
                    return
                # Any nonzero wallet inventory is ambiguous in a shared wallet.
                for token in (win.up_token_id, win.down_token_id):
                    bal = await self.client.get_balance_allowance(
                        asset_type="CONDITIONAL-V2", token_id=token
                    )
                    if float(bal.balance) != 0:
                        self._attempted.add(win.slug)
                        self.journal.write("inventory_conflict", slug=win.slug)
                        return

                # Check free USDC balance right before splitting
                bal = await self.client.get_balance_allowance(asset_type="COLLATERAL")
                free_usdc = collateral_to_usdc(bal.balance)
                needed = self.cfg.split_usdc + self.cfg.min_free_usdc_reserve
                if free_usdc < needed:
                    logger.warning(
                        "Skipping SPLIT %s: free USDC $%.2f < needed $%.2f (waiting for redeem)",
                        win.slug,
                        free_usdc,
                        needed,
                    )
                    return

                base_units = int(round(self.cfg.split_usdc * _CTF_DECIMALS))
                logger.info(
                    "Submitting gasless SPLIT %s: $%.2f (%d base units)...",
                    win.slug,
                    self.cfg.split_usdc,
                    base_units,
                )
                if (
                    self._risk_blocked()
                    or time.time() >= win.window_start_sec + self.cfg.interval_sec - 35
                ):
                    return
                self._attempted.add(win.slug)
                self.journal.write(
                    "split_intent",
                    slug=win.slug,
                    condition_id=win.condition_id,
                    usdc=self.cfg.split_usdc,
                )
                handle = await self.client.split_position(
                    condition_id=win.condition_id, amount=base_units
                )
                outcome = await handle.wait()
            txh = str(
                getattr(outcome, "transaction_hash", "") or getattr(handle, "transaction_id", "")
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            self.metrics.split_ms.append(dt_ms)
            self._persisted_splits[win.slug] = self.cfg.split_usdc
            self.consecutive_errors = 0
            logger.info(
                "SPLIT CONFIRMED %s: %.2f Up + %.2f Dn (%.0fms, tx=%s)",
                win.slug,
                self.cfg.split_usdc,
                self.cfg.split_usdc,
                dt_ms,
                txh[:16],
            )
            self.journal.write(
                "split",
                slug=win.slug,
                condition_id=win.condition_id,
                usdc=self.cfg.split_usdc,
                rtt_ms=round(dt_ms, 1),
                tx_hash=txh,
            )
            await asyncio.sleep(1.5)
            win.on_split_confirmed(self.cfg.split_usdc, tx_hash=txh)
        except Exception as exc:
            if win.slug in self._attempted:
                await self._trigger_halt("Uncertain split outcome")
            self._record_error(f"split {win.slug}: {exc}")
        finally:
            self._splitting_ws.discard(win.window_start_sec)

    async def _settle_and_redeem(self, win: SharpeShooterWindowSM) -> None:
        try:
            winning = await self._fetch_resolution(win.condition_id)
            if winning is None:
                # Not resolved on-chain yet; retry next cycle
                return

            if win.realized_pnl_usdc is None:
                if not self.cfg.dry_run:
                    await self._verify_sales(win)
                pnl = win.settle(winning)
                self.daily_realized_pnl += pnl
                self.session_realized_pnl += pnl
                if pnl > 1e-6:
                    self.daily_wins += 1
                elif pnl < -1e-6:
                    self.daily_losses += 1
            else:
                pnl = win.realized_pnl_usdc

            remaining_winner = max(0.0, win.split_shares - win.sold_shares[winning])
            txh = "dry_redeem" if self.cfg.dry_run else "zero_remaining_skip"
            dt_ms = 0.0
            if not self.cfg.dry_run and remaining_winner >= 0.01:
                assert self.client is not None
                t0 = time.monotonic()
                try:
                    async with self._relayer_lock:
                        handle = await self.client.redeem_positions(condition_id=win.condition_id)
                        outcome = await handle.wait()
                    txh = str(
                        getattr(outcome, "transaction_hash", "")
                        or getattr(handle, "transaction_id", "")
                    )
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    self.metrics.redeem_ms.append(dt_ms)
                except Exception as exc:
                    low_err = str(exc).lower()
                    if any(
                        pat in low_err
                        for pat in (
                            "no balance",
                            "nothing to redeem",
                            "no positions",
                            "no market found",
                        )
                    ):
                        txh = "zero_balance"
                    else:
                        self._next_redeem_try[win.window_start_sec] = (
                            time.time() + self.cfg.redeem_retry_sec
                        )
                        logger.warning(
                            "Redeem failed for %s (%s); retrying in %.0fs",
                            win.slug,
                            exc,
                            self.cfg.redeem_retry_sec,
                        )
                        return

            win.redeem_tx_hash = txh
            logger.info(
                "SETTLED & REDEEMED %s | winner=%s | sold Up=%.2f($%.2f) Dn=%.2f($%.2f) | "
                "PnL=$%+.2f | daily=$%+.2f | redeem=%.0fms",
                win.slug,
                SIDE_NAME[winning],
                win.sold_shares[UP],
                win.sold_usdc[UP],
                win.sold_shares[DOWN],
                win.sold_usdc[DOWN],
                pnl,
                self.daily_realized_pnl,
                dt_ms,
            )
            self.journal.write(
                "window_settled",
                slug=win.slug,
                condition_id=win.condition_id,
                winner=SIDE_NAME[winning],
                split_usdc=win.split_shares,
                sold_up=round(win.sold_shares[UP], 4),
                sold_dn=round(win.sold_shares[DOWN], 4),
                proceeds_up=round(win.sold_usdc[UP], 4),
                proceeds_dn=round(win.sold_usdc[DOWN], 4),
                fills=win.fill_count,
                pnl_usdc=round(pnl, 6),
                daily_pnl_usdc=round(self.daily_realized_pnl, 4),
                session_pnl_usdc=round(self.session_realized_pnl, 4),
                redeem_rtt_ms=round(dt_ms, 1),
                redeem_tx=txh,
            )

            win.redeemed = True
            self._settled.add(win.slug)
            self._recovery_only.discard(win.slug)
            self._cleanup_window(win.window_start_sec)
            if (
                not self.cfg.dry_run
                and not self.cfg.settlement_only
                and self.http is not None
                and (win.fill_count > 0 or abs(pnl) >= 0.005)
            ):
                free_usdc: float | None = None
                if not self.cfg.dry_run and self.client is not None:
                    try:
                        b = await self.client.get_balance_allowance(asset_type="COLLATERAL")
                        free_usdc = collateral_to_usdc(b.balance)
                    except Exception:
                        free_usdc = None
                msg = format_pnl_tg_message(
                    window_end_sec=win.window_start_sec + self.cfg.interval_sec,
                    winner_name=SIDE_NAME[winning],
                    window_pnl=pnl,
                    daily_pnl=self.daily_realized_pnl,
                    daily_wins=self.daily_wins,
                    daily_losses=self.daily_losses,
                    total_pnl=self.session_realized_pnl,
                    free_usdc=free_usdc,
                    tz_offset_hours=self.cfg.tg_timezone_offset_hours,
                )
                await self.notifier.send(self.http, msg)

            # Daily loss kill-switch
            if self.daily_realized_pnl <= -abs(self.cfg.max_daily_loss_usdc):
                await self._trigger_halt(
                    f"Daily loss limit reached: ${self.daily_realized_pnl:.2f} "
                    f"<= -${self.cfg.max_daily_loss_usdc:.2f}"
                )

        except Exception as exc:
            self._next_redeem_try[win.window_start_sec] = time.time() + self.cfg.redeem_retry_sec
            logger.warning("settle_and_redeem error on %s: %s", win.slug, exc)
        finally:
            self._redeeming_ws.discard(win.window_start_sec)

    def _cleanup_window(self, ws: int) -> None:
        win = self.windows.pop(ws, None)
        if win is None:
            return
        for tid in (win.up_token_id, win.down_token_id):
            self.token_to_win_side.pop(tid, None)
            self._subscribed_tokens.discard(tid)
            self.books.pop(tid, None)

    # ------------------------------------------------------------------
    # Fast quoting & cancel execution
    # ------------------------------------------------------------------
    async def _evaluate_all_windows(self, now: float) -> None:
        for ws in list(self.windows.keys()):
            await self._evaluate_window(ws, now)

    async def _evaluate_window(self, ws: int, now: float) -> None:
        win = self.windows.get(ws)
        if win is None:
            return
        spot_stale = (now - self.spot.last_ts) > self.cfg.stale_spot_sec
        fair = (
            None
            if spot_stale
            else self.spot.compute_fair(
                now_ts=now,
                window_start_sec=ws,
                interval_sec=self.cfg.interval_sec,
                twap_sec=self.cfg.twap_window_sec,
                shock_window_sec=self.cfg.spot_shock_window_sec,
            )
        )
        books = (self.books.get(win.up_token_id), self.books.get(win.down_token_id))
        actions = win.evaluate(
            now_ts=now,
            books=books,
            fair=fair,
            trading_halted=self._risk_blocked(),
        )
        for act in actions:
            key = (ws, act.side_idx)
            if key in self._in_flight_side:
                continue
            self._in_flight_side.add(key)
            if isinstance(act, CancelAction):
                win.on_cancel_requested(
                    act.side_idx,
                    now,
                    cooldown=act.reason.startswith("spot_shock")
                    or act.reason.startswith("fair_jump")
                    or act.reason.startswith("fair_breach"),
                )
                asyncio.create_task(self._exec_cancel(win, act))
            elif isinstance(act, PlaceSellAction):
                asyncio.create_task(self._exec_place(win, act))

    async def _exec_cancel(self, win: SharpeShooterWindowSM, act: CancelAction) -> None:
        t0 = time.monotonic()
        latency_tr: str | None = None
        try:
            if self.cfg.dry_run:
                win.on_order_closed(act.side_idx, act.order_id)
                dt_ms = (time.monotonic() - t0) * 1000.0
                self.metrics.cancel_ms.append(dt_ms)
                self.journal.write(
                    "cancel",
                    slug=win.slug,
                    side=SIDE_NAME[act.side_idx],
                    order_id=act.order_id,
                    reason=act.reason,
                    rtt_ms=round(dt_ms, 1),
                    dry=True,
                )
                return

            assert self.client is not None
            await self.client.cancel_order(order_id=act.order_id)
            dt_ms = (time.monotonic() - t0) * 1000.0
            self.metrics.cancel_ms.append(dt_ms)
            latency_tr = self.latency_guard.on_exec_latency(time.time(), "cancel", dt_ms)
            # Reconcile exact matched size before clearing local active order
            try:
                ord_info = await self.client.get_order(order_id=act.order_id)
                matched = float(getattr(ord_info, "size_matched", 0.0) or 0.0)
                cur = win.active_orders[act.side_idx]
                if cur is not None and cur.order_id == act.order_id:
                    delta = matched - cur.filled_size
                    if delta > 1e-6:
                        self._record_fill(
                            win=win,
                            side_idx=act.side_idx,
                            order_id=act.order_id,
                            delta=delta,
                            price=cur.price,
                            now=time.time(),
                            source="cancel_reconcile",
                        )
                if not str(ord_info.status).upper().startswith(("CANCEL", "MATCHED", "EXPIRED")):
                    raise RuntimeError("cancel not confirmed")
            except Exception:
                await self._trigger_halt("Unverified cancel")
                raise
            win.on_order_closed(act.side_idx, act.order_id)
            self.consecutive_errors = 0
            self.journal.write(
                "cancel",
                slug=win.slug,
                side=SIDE_NAME[act.side_idx],
                order_id=act.order_id,
                reason=act.reason,
                rtt_ms=round(dt_ms, 1),
            )
        except Exception as exc:
            # If already canceled/filled on exchange, reconcile loop will clean it up
            logger.warning("Cancel %s (%s) error: %s", act.order_id[:12], act.reason, exc)
            cur = win.active_orders[act.side_idx]
            if cur and cur.order_id == act.order_id:
                cur.cancel_requested = False
            self._record_error(f"cancel: {exc}")
        finally:
            self._in_flight_side.discard((win.window_start_sec, act.side_idx))
            if latency_tr:
                asyncio.create_task(self._handle_latency_transition(latency_tr, time.time()))

    async def _exec_place(self, win: SharpeShooterWindowSM, act: PlaceSellAction) -> None:
        t0 = time.monotonic()
        now = time.time()
        latency_tr: str | None = None
        try:
            if (
                self._risk_blocked()
                or win.max_sellable_shares(act.side_idx, act.price, phase=act.phase)
                < act.size - 1e-8
            ):
                return
            if self.cfg.dry_run:
                self._dry_order_seq += 1
                oid = f"dry-{win.window_start_sec}-{act.side_idx}-{self._dry_order_seq}"
                win.on_order_placed(
                    RestingAskOrder(
                        order_id=oid,
                        side_idx=act.side_idx,
                        token_id=act.token_id,
                        price=act.price,
                        original_size=act.size,
                        placed_ts=now,
                    )
                )
                dt_ms = (time.monotonic() - t0) * 1000.0
                self.metrics.place_ms.append(dt_ms)
                self.journal.write(
                    "place_sell",
                    slug=win.slug,
                    dt=round(now - win.window_start_sec, 2),
                    side=SIDE_NAME[act.side_idx],
                    price=act.price,
                    size=act.size,
                    fair_prob=round(act.fair_prob, 4),
                    edge_cents=round(act.edge_cents, 2),
                    phase=act.phase,
                    order_id=oid,
                    rtt_ms=round(dt_ms, 1),
                    dry=True,
                )
                return

            assert self.client is not None
            kwargs: dict[str, Any] = {
                "token_id": act.token_id,
                "price": f"{act.price:.2f}",
                "size": f"{act.size:.2f}",
                "side": "SELL",
                "post_only": True,
            }
            if self.cfg.builder_code:
                kwargs["builder_code"] = self.cfg.builder_code

            resp = await self.client.place_limit_order(**kwargs)
            dt_ms = (time.monotonic() - t0) * 1000.0
            self.metrics.place_ms.append(dt_ms)
            latency_tr = self.latency_guard.on_exec_latency(time.time(), "place", dt_ms)

            if getattr(resp, "ok", False) and getattr(resp, "order_id", None):
                oid = str(resp.order_id)
                win.on_order_placed(
                    RestingAskOrder(
                        order_id=oid,
                        side_idx=act.side_idx,
                        token_id=act.token_id,
                        price=act.price,
                        original_size=act.size,
                        placed_ts=time.time(),
                    )
                )
                self._orders.setdefault(win.slug, {})[oid] = dict(
                    side=SIDE_NAME[act.side_idx], price=act.price, size=act.size
                )
                self.consecutive_errors = 0
                logger.info(
                    "PLACE SELL %s %s %.2f @ %.2f [%s fair=%.3f edge=%+.2fc] (%.0fms, id=%s)",
                    win.slug,
                    SIDE_NAME[act.side_idx],
                    act.size,
                    act.price,
                    act.phase,
                    act.fair_prob,
                    act.edge_cents,
                    dt_ms,
                    oid[:12],
                )
                self.journal.write(
                    "place_sell",
                    slug=win.slug,
                    dt=round(now - win.window_start_sec, 2),
                    side=SIDE_NAME[act.side_idx],
                    price=act.price,
                    size=act.size,
                    fair_prob=round(act.fair_prob, 4),
                    edge_cents=round(act.edge_cents, 2),
                    phase=act.phase,
                    order_id=oid,
                    rtt_ms=round(dt_ms, 1),
                )
            else:
                msg = str(getattr(resp, "message", resp))
                win.last_action_ts[act.side_idx] = time.time()
                # Post-only cross & brief post-split propagation rejections are transient
                low_msg = msg.lower()
                if "post" in low_msg or "cross" in low_msg:
                    logger.debug(
                        "Post-only rejected %s %s @ %.2f: %s",
                        win.slug,
                        SIDE_NAME[act.side_idx],
                        act.price,
                        msg,
                    )
                elif "balance" in low_msg or "allowance" in low_msg:
                    win.cooldown_until[act.side_idx] = time.time() + 3.0
                    logger.warning(
                        "Balance/allowance reject %s %s @ %.2f (3s cooldown): %s",
                        win.slug,
                        SIDE_NAME[act.side_idx],
                        act.price,
                        msg,
                    )
                else:
                    logger.warning(
                        "Order rejected %s %s @ %.2f: %s",
                        win.slug,
                        SIDE_NAME[act.side_idx],
                        act.price,
                        msg,
                    )
                    self._record_error(f"reject: {msg}")
                self.journal.write(
                    "place_rejected",
                    slug=win.slug,
                    side=SIDE_NAME[act.side_idx],
                    price=act.price,
                    size=act.size,
                    message=msg,
                    rtt_ms=round(dt_ms, 1),
                )
        except Exception as exc:
            win.last_action_ts[act.side_idx] = time.time()
            low_err = str(exc).lower()
            if "post-only" in low_err or "post_only" in low_err or "crosses book" in low_err:
                logger.debug(
                    "Post-only crossed %s %s @ %.2f: %s",
                    win.slug,
                    SIDE_NAME[act.side_idx],
                    act.price,
                    exc,
                )
            elif "balance" in low_err or "allowance" in low_err:
                win.cooldown_until[act.side_idx] = time.time() + 3.0
                logger.warning(
                    "Balance/allowance error %s %s @ %.2f (3s cooldown): %s",
                    win.slug,
                    SIDE_NAME[act.side_idx],
                    act.price,
                    exc,
                )
            else:
                await self._trigger_halt(f"Uncertain order outcome for {win.slug}: {exc}")
        finally:
            self._in_flight_side.discard((win.window_start_sec, act.side_idx))
            if latency_tr:
                asyncio.create_task(self._handle_latency_transition(latency_tr, time.time()))

    async def _seed_window_books(self, win: SharpeShooterWindowSM) -> None:
        """Seed initial BBO via REST & pre-warm SDK order_metadata cache for fast first order."""
        if not self.cfg.dry_run and self.client is not None:
            try:
                ctx = getattr(self.client, "_ctx", None)
                meta = getattr(ctx, "order_metadata", None) if ctx is not None else None
                if meta is not None:
                    await meta.resolve_market(ctx, token_id=win.up_token_id)
            except Exception:
                pass
        if self.http is None:
            return
        for tid in (win.up_token_id, win.down_token_id):
            try:
                r = await self.http.get(
                    "https://clob.polymarket.com/book",
                    params={"token_id": tid},
                    timeout=6.0,
                )
                if r.status_code != 200:
                    continue
                data = r.json()
                bids = data.get("bids") or []
                asks = data.get("asks") or []
                if bids and asks:
                    bb = max(float(x["price"]) for x in bids)
                    ba = min(float(x["price"]) for x in asks)
                    self._update_book(tid, bb, ba, time.time())
            except Exception:
                pass

    async def _reconcile_single_order(
        self, win: SharpeShooterWindowSM, s_idx: int, order_id: str
    ) -> None:
        if self.cfg.dry_run or self.client is None:
            return
        try:
            info = await self.client.get_order(order_id=order_id)
            matched = float(getattr(info, "size_matched", 0.0) or 0.0)
            status = str(getattr(info, "status", "")).upper()
            order = win.active_orders[s_idx]
            if order is None or order.order_id != order_id:
                return
            delta = matched - order.filled_size
            if delta > 1e-6:
                self._record_fill(
                    win=win,
                    side_idx=s_idx,
                    order_id=order_id,
                    delta=delta,
                    price=order.price,
                    now=time.time(),
                    source="rest_reconcile",
                )
            if status in ("CANCELED", "CANCELLED", "MATCHED", "EXPIRED") or status.startswith(
                "CANCELED"
            ):
                win.on_order_closed(s_idx, order_id)
        except Exception as exc:
            logger.debug("Reconcile order %s failed: %s", order_id[:12], exc)

    # ------------------------------------------------------------------
    # Periodic REST reconciliation & heartbeat
    # ------------------------------------------------------------------
    async def _reconcile_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(self.cfg.order_reconcile_sec)
            if self.cfg.dry_run or self.client is None:
                continue
            for win in list(self.windows.values()):
                for s_idx in (UP, DOWN):
                    order = win.active_orders[s_idx]
                    if order is None:
                        continue
                    await self._reconcile_single_order(win, s_idx, order.order_id)

    async def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(self.cfg.heartbeat_log_sec)
            active_summary = [
                f"{w.slug[-6:]}({'S' if w.split_confirmed else '-'} "
                f"U={w.sold_shares[UP]:.0f} D={w.sold_shares[DOWN]:.0f})"
                for w in sorted(self.windows.values(), key=lambda x: x.window_start_sec)
            ]
            logger.info(
                "HEARTBEAT | BTC=%.2f | active=%s | daily=$%+.2f(%dW/%dL) session=$%+.2f | "
                "guard=%s | lat=%s",
                self.spot.last_price,
                ",".join(active_summary) or "none",
                self.daily_realized_pnl,
                self.daily_wins,
                self.daily_losses,
                self.session_realized_pnl,
                json.dumps(self.latency_guard.snapshot()),
                json.dumps(self.metrics.summary()),
            )
            self.journal.write(
                "heartbeat",
                btc_spot=round(self.spot.last_price, 2),
                active_windows=len(self.windows),
                daily_pnl_usdc=round(self.daily_realized_pnl, 4),
                daily_wins=self.daily_wins,
                daily_losses=self.daily_losses,
                session_pnl_usdc=round(self.session_realized_pnl, 4),
                latency_guard=self.latency_guard.snapshot(),
                latency=self.metrics.summary(),
            )

    async def _emergency_cancel_all(self, reason: str) -> None:
        if self.cfg.dry_run or self.client is None:
            for w in self.windows.values():
                w.active_orders = [None, None]
            return
        try:
            oids = [
                o.order_id for w in self.windows.values() for o in w.active_orders if o is not None
            ]
            if oids:
                await self.client.cancel_orders(order_ids=oids)
                logger.info("Canceled %d tracked orders (%s)", len(oids), reason)
            else:
                logger.info("No tracked open orders to cancel (%s)", reason)
        except Exception as exc:
            logger.error("Emergency cancel failed (%s): %s", reason, exc)

    def _record_error(self, msg: str) -> None:
        self.consecutive_errors += 1
        logger.error("Error #%d: %s", self.consecutive_errors, msg)
        self.journal.write("error", count=self.consecutive_errors, message=msg)
        if self.consecutive_errors >= self.cfg.max_consecutive_errors and not self.halted:
            asyncio.create_task(
                self._trigger_halt(f"Consecutive errors reached {self.consecutive_errors}: {msg}")
            )

    async def _trigger_halt(self, reason: str) -> None:
        if self.halted:
            return
        self.halted = True
        self.halt_reason = reason
        logger.critical("CIRCUIT BREAKER HALT: %s", reason)
        self.journal.write("halt", reason=reason)
        await self._emergency_cancel_all("circuit_breaker")
        if self.cfg.dry_run or self.cfg.settlement_only:
            return
        if self.http is not None and not self.cfg.tg_pnl_only:
            await self.notifier.send(self.http, f"🚨 Sharpe-Shooter HALTED!\n{reason}")
        elif self.http is not None and "daily loss" in reason.lower():
            await self.notifier.send(
                self.http,
                f"🛑 触发日亏止损停机 | 今日: {self.daily_realized_pnl:+.2f}U",
            )
