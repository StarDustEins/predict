"""Independent non-blocking gasless batch Merge & Redeem worker for Polymarket.

Models the observed on-chain mechanics of ``mo-money`` / ``almach`` / ``bosona``:
- Strategy hot-path calls thread-safe ``enqueue_merge`` / ``enqueue_redeem`` without
  ever blocking on RPC or Relayer I/O.
- Pending merges flush on a short cadence (default ``12.0s``) in a single multi-market
  batch transaction whenever ``matched_shares >= min_merge_shares``.
- Pending redeems flush on a longer cadence (default ``300.0s``), skipping sub-dust
  positions below ``min_redeem_usdc`` (default ``$1.50``).
- Pluggable execution backends via :class:`RelayerBackend` support both
  ``polymarket.SecureClient`` (true single-tx ``merge_multiple_positions``),
  native NautilusTrader 2.0 ``PolymarketPositionClient``, and a zero-network
  :class:`DryRunRelayerBackend` for paper/shadow mode and tests.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

_CTF_DECIMALS = 1_000_000
_EPSILON = 1e-9


def _shares_to_base_units(shares: float) -> int:
    """Convert decimal share count to 6-decimal integer CTF base units."""
    return max(1, int(round(shares * _CTF_DECIMALS)))


def _shares_to_decimal(shares: float) -> Decimal:
    """Convert float shares to a quantized 6-decimal ``Decimal``."""
    return Decimal(f"{shares:.6f}")


def _extract_tx_id(result: Any) -> str | None:
    """Extract a transaction hash or ID from a Relayer handle/outcome."""
    if result is None:
        return None
    if isinstance(result, str):
        return result
    for attr in ("transaction_hash", "tx_hash", "transaction_id", "tx_id"):
        value = getattr(result, attr, None)
        if value:
            return str(value)
    return None


async def _maybe_await(value: Any) -> Any:
    """Await ``value`` if it is awaitable, otherwise return it directly."""
    if inspect.isawaitable(value):
        return await value
    return value


async def _wait_for_handle(handle: Any, *, sync_wait: bool = False) -> str | None:
    """Wait on a Relayer transaction handle (sync or async) and return tx identifier."""
    if handle is None:
        return None
    wait_fn = getattr(handle, "wait", None)
    if callable(wait_fn):
        if sync_wait:
            outcome = await asyncio.to_thread(wait_fn)
        else:
            outcome = await _maybe_await(wait_fn())
        return _extract_tx_id(outcome) or _extract_tx_id(handle)
    return _extract_tx_id(handle)


_NO_BALANCE_PATTERNS = (
    "no balance to redeem",
    "no balance to merge",
    "nothing to redeem",
    "nothing to merge",
    "no positions to redeem",
)


def _is_no_balance_error(exc: Exception) -> bool:
    """Return True if an exception indicates a permanent zero-balance condition."""
    msg = str(exc).lower()
    return any(pat in msg for pat in _NO_BALANCE_PATTERNS)


@dataclass
class MergeWorkerStats:
    """Operational counters exposed by :class:`BatchMergeRedeemWorker`."""

    merge_batches: int = 0
    merged_markets: int = 0
    total_merged_shares: float = 0.0
    redeem_batches: int = 0
    redeemed_markets: int = 0
    dust_skipped: int = 0
    empty_dropped: int = 0
    errors: int = 0


@runtime_checkable
class RelayerBackend(Protocol):
    """Protocol for pluggable gasless Relayer merge/redeem execution backends."""

    async def merge_batch(self, requests: dict[str, float]) -> str | None:
        """Merge matched complete sets for ``{condition_id: matched_shares}``."""
        ...

    async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
        """Redeem settled winning positions for ``condition_ids``."""
        ...


class PolymarketClientBackend:
    """Gasless Relayer backend backed by ``polymarket.SecureClient``.

    Uses ``merge_multiple_positions(...)`` for true single-transaction multi-market
    batch merges (matching observed ``2.06 markets/tx`` batching), falling back to
    single-market ``merge_positions(...)`` and ``redeem_positions(...)`` as needed.
    All synchronous SDK calls run in worker threads via ``asyncio.to_thread``.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        private_key: str | None = None,
        wallet: str | None = None,
        relayer_api_key: str | None = None,
        relayer_api_key_address: str | None = None,
        builder_api_key: str | None = None,
        builder_secret: str | None = None,
        builder_passphrase: str | None = None,
        wait_for_confirmation: bool = True,
        use_max_amount: bool = False,
    ) -> None:
        self._client = client
        self._private_key = private_key
        self._wallet = wallet
        self._relayer_api_key = relayer_api_key
        self._relayer_api_key_address = relayer_api_key_address
        self._builder_api_key = builder_api_key
        self._builder_secret = builder_secret
        self._builder_passphrase = builder_passphrase
        self._wait_for_confirmation = wait_for_confirmation
        self._use_max_amount = use_max_amount

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._private_key:
            raise ValueError(
                "PolymarketClientBackend requires either an injected `client` "
                "or `private_key` to construct polymarket.SecureClient."
            )
        import polymarket
        from polymarket.auth import BuilderApiKey, RelayerApiKey

        api_key: Any = None
        if self._relayer_api_key and self._relayer_api_key_address:
            api_key = RelayerApiKey(
                key=self._relayer_api_key,
                address=self._relayer_api_key_address,
            )
        elif self._builder_api_key and self._builder_secret and self._builder_passphrase:
            api_key = BuilderApiKey(
                key=self._builder_api_key,
                secret=self._builder_secret,
                passphrase=self._builder_passphrase,
            )

        self._client = polymarket.SecureClient.create(
            private_key=self._private_key,
            wallet=self._wallet,
            api_key=api_key,
        )
        return self._client

    def _sync_merge_batch(self, requests: dict[str, float]) -> Any:
        client = self._get_client()
        items = list(requests.items())
        if not items:
            return None

        if len(items) > 1 and hasattr(client, "merge_multiple_positions"):
            positions = [
                {
                    "condition_id": cid,
                    "amount": "max" if self._use_max_amount else _shares_to_base_units(shares),
                }
                for cid, shares in items
            ]
            try:
                handle = client.merge_multiple_positions(positions=positions)
                if self._wait_for_confirmation and callable(getattr(handle, "wait", None)):
                    return handle.wait()
                return handle
            except (AttributeError, NotImplementedError):
                logger.warning(
                    "SecureClient.merge_multiple_positions unavailable; "
                    "falling back to per-market merge_positions"
                )

        last_result: Any = None
        for cid, shares in items:
            amount: int | str = "max" if self._use_max_amount else _shares_to_base_units(shares)
            handle = client.merge_positions(condition_id=cid, amount=amount)
            if self._wait_for_confirmation and callable(getattr(handle, "wait", None)):
                last_result = handle.wait()
            else:
                last_result = handle
        return last_result

    async def merge_batch(self, requests: dict[str, float]) -> str | None:
        if not requests:
            return None
        result = await asyncio.to_thread(self._sync_merge_batch, dict(requests))
        return _extract_tx_id(result)

    def _sync_redeem_batch(self, condition_ids: Sequence[str]) -> Any:
        client = self._get_client()
        if not condition_ids:
            return None

        # Prefer Polymarket v2 gasless collateral return planner when available
        if hasattr(client, "plan_collateral_return") and hasattr(
            client, "execute_collateral_return_plan"
        ):
            try:
                plan = client.plan_collateral_return()
                if getattr(plan, "operation_count", 0) > 0:
                    handle = client.execute_collateral_return_plan(plan=plan)
                    if self._wait_for_confirmation and callable(getattr(handle, "wait", None)):
                        return handle.wait()
                    return handle
            except Exception as exc:
                logger.warning(
                    "plan_collateral_return failed (%s); falling back to redeem_positions",
                    exc,
                )

        if len(condition_ids) > 1 and hasattr(client, "redeem_multiple_positions"):
            try:
                handle = client.redeem_multiple_positions(condition_ids=list(condition_ids))
                if self._wait_for_confirmation and callable(getattr(handle, "wait", None)):
                    return handle.wait()
                return handle
            except (AttributeError, NotImplementedError):
                pass

        last_result: Any = None
        for cid in condition_ids:
            handle = client.redeem_positions(condition_id=cid)
            if self._wait_for_confirmation and callable(getattr(handle, "wait", None)):
                last_result = handle.wait()
            else:
                last_result = handle
        return last_result

    async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
        if not condition_ids:
            return None
        result = await asyncio.to_thread(self._sync_redeem_batch, list(condition_ids))
        return _extract_tx_id(result)


class NautilusPositionBackend:
    """Native NautilusTrader 2.0 backend wrapping ``PolymarketPositionClient``."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        private_key: str | None = None,
        funder: str | None = None,
        relayer_api_key: str | None = None,
        relayer_api_key_address: str | None = None,
        base_url_relayer: str | None = None,
        base_url_clob: str | None = None,
        timeout_secs: int | None = None,
        proxy_url: str | None = None,
        base_url_rpc: str | None = None,
        wait_for_confirmation: bool = True,
    ) -> None:
        self._client = client
        self._kwargs = {
            "private_key": private_key,
            "funder": funder,
            "relayer_api_key": relayer_api_key,
            "relayer_api_key_address": relayer_api_key_address,
            "base_url_relayer": base_url_relayer,
            "base_url_clob": base_url_clob,
            "timeout_secs": timeout_secs,
            "proxy_url": proxy_url,
            "base_url_rpc": base_url_rpc,
        }
        self._wait_for_confirmation = wait_for_confirmation

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from nautilus_trader.adapters.polymarket import PolymarketPositionClient

        self._client = PolymarketPositionClient(**self._kwargs)
        return self._client

    async def merge_batch(self, requests: dict[str, float]) -> str | None:
        if not requests:
            return None
        client = self._get_client()
        last_tx: str | None = None
        for cid, shares in requests.items():
            tx = await _maybe_await(client.merge_positions(cid, _shares_to_decimal(shares)))
            if self._wait_for_confirmation:
                last_tx = await _wait_for_handle(tx) or last_tx
            else:
                last_tx = _extract_tx_id(tx) or last_tx
        return last_tx

    async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
        if not condition_ids:
            return None
        client = self._get_client()
        ids = list(condition_ids)
        # Polymarket V2 markets reject v1-only redeem_positions(); prefer redeem_positions_batch
        if hasattr(client, "redeem_positions_batch"):
            tx = await _maybe_await(client.redeem_positions_batch(ids))
        else:
            tx = await _maybe_await(client.redeem_positions(ids[0]))
        if self._wait_for_confirmation:
            return await _wait_for_handle(tx)
        return _extract_tx_id(tx)


@dataclass
class DryRunRelayerBackend:
    """In-memory shadow/paper Relayer backend that records calls without network I/O."""

    merge_history: list[dict[str, float]] = field(default_factory=list)
    redeem_history: list[list[str]] = field(default_factory=list)
    _tx_seq: int = 0

    async def merge_batch(self, requests: dict[str, float]) -> str | None:
        if not requests:
            return None
        snapshot = dict(requests)
        self.merge_history.append(snapshot)
        self._tx_seq += 1
        tx_id = f"dryrun-merge-{self._tx_seq:04d}"
        logger.info(
            "[DRY-RUN] Batch merge %s: %d markets, %.4f total shares (%s)",
            tx_id,
            len(snapshot),
            sum(snapshot.values()),
            snapshot,
        )
        return tx_id

    async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
        if not condition_ids:
            return None
        batch = list(condition_ids)
        self.redeem_history.append(batch)
        self._tx_seq += 1
        tx_id = f"dryrun-redeem-{self._tx_seq:04d}"
        logger.info(
            "[DRY-RUN] Batch redeem %s: %d markets (%s)",
            tx_id,
            len(batch),
            batch,
        )
        return tx_id


class BatchMergeRedeemWorker:
    """Non-blocking background worker for gasless batch merges and redemptions.

    Parameters
    ----------
    backend : RelayerBackend | None
        Execution backend; defaults to :class:`DryRunRelayerBackend`.
    min_merge_shares : float
        Minimum matched shares per market before including in a merge batch.
    merge_poll_sec : float
        Merge batch flush cadence in seconds (default ``12.0``).
    redeem_poll_sec : float
        Redeem batch flush cadence in seconds (default ``300.0``).
    min_redeem_usdc : float
        Dust filter threshold in USDC; resolved markets below this value are skipped
        and counted under ``stats.dust_skipped`` (default ``1.50``).
    on_merge_confirmed : Callable[[str, float], Any] | None
        Optional callback invoked per ``(condition_id, merged_shares)`` after a merge
        batch confirms so strategy inventory/cash reservations stay synchronized.
    on_redeem_confirmed : Callable[[str, float], Any] | None
        Optional callback invoked per ``(condition_id, est_usdc)`` after redemption.
    max_retries : int
        Retry attempts per flush cycle on transient Relayer/RPC errors.
    retry_base_delay_sec : float
        Initial exponential backoff delay in seconds.
    retry_max_delay_sec : float
        Upper cap on exponential backoff delay in seconds.
    """

    def __init__(
        self,
        backend: RelayerBackend | None = None,
        *,
        min_merge_shares: float = 10.0,
        merge_poll_sec: float = 12.0,
        redeem_poll_sec: float = 300.0,
        min_redeem_usdc: float = 1.50,
        merge_settle_debounce_sec: float = 0.0,
        redeem_grace_sec: float = 0.0,
        on_merge_confirmed: Callable[[str, float], Any] | None = None,
        on_redeem_confirmed: Callable[[str, float], Any] | None = None,
        on_redeem_dropped: Callable[[str], Any] | None = None,
        max_retries: int = 3,
        retry_base_delay_sec: float = 0.5,
        retry_max_delay_sec: float = 10.0,
    ) -> None:
        if min_merge_shares < 0:
            raise ValueError("min_merge_shares must be non-negative")
        if merge_poll_sec <= 0:
            raise ValueError("merge_poll_sec must be positive")
        if redeem_poll_sec <= 0:
            raise ValueError("redeem_poll_sec must be positive")
        if min_redeem_usdc < 0:
            raise ValueError("min_redeem_usdc must be non-negative")
        if merge_settle_debounce_sec < 0:
            raise ValueError("merge_settle_debounce_sec must be non-negative")
        if redeem_grace_sec < 0:
            raise ValueError("redeem_grace_sec must be non-negative")
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        self.backend: RelayerBackend = backend if backend is not None else DryRunRelayerBackend()
        self.min_merge_shares = float(min_merge_shares)
        self.merge_poll_sec = float(merge_poll_sec)
        self.redeem_poll_sec = float(redeem_poll_sec)
        self.min_redeem_usdc = float(min_redeem_usdc)
        self.merge_settle_debounce_sec = float(merge_settle_debounce_sec)
        self.redeem_grace_sec = float(redeem_grace_sec)
        self.on_merge_confirmed = on_merge_confirmed
        self.on_redeem_confirmed = on_redeem_confirmed
        self.on_redeem_dropped = on_redeem_dropped
        self.max_retries = int(max_retries)
        self.retry_base_delay_sec = float(retry_base_delay_sec)
        self.retry_max_delay_sec = float(retry_max_delay_sec)

        self.stats = MergeWorkerStats()

        self._lock = threading.Lock()
        self._pending_merges: dict[str, float] = {}
        self._pending_merge_updated_mono: dict[str, float] = {}
        self._pending_redeems: dict[str, float] = {}
        self._pending_redeem_enqueued_mono: dict[str, float] = {}

        self._stop_event: asyncio.Event | None = None
        self._merge_wake_event: asyncio.Event | None = None
        self._merge_loop: asyncio.AbstractEventLoop | None = None
        self._merge_task: asyncio.Task[None] | None = None
        self._redeem_task: asyncio.Task[None] | None = None
        self._flush_merge_lock: asyncio.Lock | None = None
        self._flush_redeem_lock: asyncio.Lock | None = None
        self._relayer_tx_lock: asyncio.Lock | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        """Return ``True`` while background polling tasks are active."""
        return self._running

    def enqueue_merge(
        self,
        condition_id: str,
        matched_shares: float,
        *,
        additive: bool = False,
    ) -> None:
        """Thread-safely register or update pending mergeable shares for a market."""
        if not condition_id:
            return
        shares = float(matched_shares)
        should_wake = False
        with self._lock:
            if additive:
                updated = self._pending_merges.get(condition_id, 0.0) + shares
            else:
                updated = shares
            if updated <= _EPSILON:
                self._pending_merges.pop(condition_id, None)
                self._pending_merge_updated_mono.pop(condition_id, None)
            else:
                self._pending_merges[condition_id] = updated
                self._pending_merge_updated_mono[condition_id] = time.monotonic()
                should_wake = updated >= self.min_merge_shares - _EPSILON
        if should_wake:
            loop = self._merge_loop
            wake_event = self._merge_wake_event
            if loop is not None and wake_event is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(wake_event.set)
                except RuntimeError:
                    pass

    def enqueue_redeem(self, condition_id: str, est_usdc: float) -> None:
        """Thread-safely register a resolved winning market for batch redemption."""
        if not condition_id:
            return
        usdc = float(est_usdc)
        with self._lock:
            self._pending_redeems[condition_id] = usdc
            self._pending_redeem_enqueued_mono.setdefault(condition_id, time.monotonic())

    def pending_merges(self) -> dict[str, float]:
        """Return a thread-safe snapshot of currently queued merge requests."""
        with self._lock:
            return dict(self._pending_merges)

    def pending_redeems(self) -> dict[str, float]:
        """Return a thread-safe snapshot of currently queued redeem requests."""
        with self._lock:
            return dict(self._pending_redeems)

    async def start(self) -> None:
        """Start independent non-blocking merge and redeem polling tasks."""
        if self._running:
            return
        self._stop_event = asyncio.Event()
        self._merge_wake_event = asyncio.Event()
        self._merge_loop = asyncio.get_running_loop()
        self._flush_merge_lock = asyncio.Lock()
        self._flush_redeem_lock = asyncio.Lock()
        self._relayer_tx_lock = asyncio.Lock()
        self._running = True
        self._merge_task = asyncio.create_task(
            self._poll_loop(
                self.merge_poll_sec,
                self.flush_merges,
                "merge",
                wake_event=self._merge_wake_event,
                wait_timeout_fn=self._next_merge_wait_sec,
            ),
            name="btc5m-buyonly-merge-worker",
        )
        self._redeem_task = asyncio.create_task(
            self._poll_loop(self.redeem_poll_sec, self.flush_redeems, "redeem"),
            name="btc5m-buyonly-redeem-worker",
        )

    def _next_merge_wait_sec(self) -> float:
        """Compute exact merge wait timeout respecting shortest pending debounce."""
        timeout = self.merge_poll_sec
        if self.merge_settle_debounce_sec <= 0.0:
            return timeout
        now = time.monotonic()
        min_remaining: float | None = None
        with self._lock:
            for cid, shares in self._pending_merges.items():
                if shares >= self.min_merge_shares - _EPSILON and shares > _EPSILON:
                    updated_mono = self._pending_merge_updated_mono.get(cid, 0.0)
                    rem = max(0.0, self.merge_settle_debounce_sec - (now - updated_mono))
                    if min_remaining is None or rem < min_remaining:
                        min_remaining = rem
        if min_remaining is not None:
            return min(timeout, min_remaining + 0.05)
        return timeout

    async def stop(self, *, flush: bool = False) -> None:
        """Stop background polling tasks cleanly without leaking pending tasks."""
        if not self._running:
            return
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        if self._merge_wake_event is not None:
            self._merge_wake_event.set()

        tasks = [t for t in (self._merge_task, self._redeem_task) if t is not None]
        self._merge_task = None
        self._redeem_task = None

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self._merge_wake_event = None
        self._merge_loop = None

        if flush:
            await self.flush_merges(force=True)
            await self.flush_redeems(force=True)

    async def _poll_loop(
        self,
        interval_sec: float,
        flush_fn: Callable[[], Any],
        label: str,
        wake_event: asyncio.Event | None = None,
        wait_timeout_fn: Callable[[], float] | None = None,
    ) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            timeout = wait_timeout_fn() if wait_timeout_fn is not None else interval_sec
            if wake_event is not None:
                stop_task = asyncio.create_task(self._stop_event.wait())
                wake_task = asyncio.create_task(wake_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        (stop_task, wake_task),
                        timeout=timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in (stop_task, wake_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(stop_task, wake_task, return_exceptions=True)
                if self._stop_event.is_set():
                    break
                if wake_task in done:
                    wake_event.clear()
            else:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=timeout)
                    break
                except TimeoutError:
                    pass

            try:
                await flush_fn()
            except asyncio.CancelledError:
                raise
            except Exception:
                self.stats.errors += 1
                logger.exception("Unexpected error in %s poll loop", label)

    async def _execute_with_retry_status(
        self,
        op_name: str,
        fn: Callable[[], Any],
        *,
        max_attempts: int | None = None,
    ) -> tuple[bool, str | None, bool]:
        """Run an async backend call with exponential backoff.

        Returns ``(ok, tx_id, permanent_no_balance)``.
        """
        attempts = self.max_retries if max_attempts is None else max(1, max_attempts)
        delay = self.retry_base_delay_sec
        for attempt in range(1, attempts + 1):
            try:
                tx_id = await fn()
                return True, tx_id, False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.stats.errors += 1
                if _is_no_balance_error(exc):
                    if op_name.startswith("redeem"):
                        logger.info("%s zero-balance (already auto-settled): %s", op_name, exc)
                    else:
                        logger.warning("%s permanent zero-balance error: %s", op_name, exc)
                    return False, None, True
                if attempt >= attempts:
                    logger.error(
                        "%s failed after %d attempt(s): %s",
                        op_name,
                        attempt,
                        exc,
                    )
                    return False, None, False
                sleep_sec = min(delay, self.retry_max_delay_sec)
                logger.warning(
                    "%s attempt %d/%d failed (%s); retrying in %.2fs",
                    op_name,
                    attempt,
                    attempts,
                    exc,
                    sleep_sec,
                )
                if sleep_sec > 0:
                    if self._stop_event is not None:
                        try:
                            await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_sec)
                            return False, None, False
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(sleep_sec)
                delay *= 2.0
        return False, None, False

    async def _execute_with_retry(
        self,
        op_name: str,
        fn: Callable[[], Any],
    ) -> tuple[bool, str | None]:
        """Run an async backend call with exponential backoff on transient failures."""
        ok, tx_id, _ = await self._execute_with_retry_status(op_name, fn)
        return ok, tx_id

    async def _finalize_merges(
        self,
        confirmed: dict[str, float],
        tx_id: str | None,
    ) -> int:
        with self._lock:
            for cid, merged_shares in confirmed.items():
                current = self._pending_merges.get(cid, 0.0)
                remaining = current - merged_shares
                if remaining <= _EPSILON:
                    self._pending_merges.pop(cid, None)
                    self._pending_merge_updated_mono.pop(cid, None)
                else:
                    self._pending_merges[cid] = remaining

        self.stats.merge_batches += 1
        self.stats.merged_markets += len(confirmed)
        self.stats.total_merged_shares += sum(confirmed.values())
        logger.info(
            "Confirmed batch merge tx=%s markets=%d total_shares=%.4f",
            tx_id,
            len(confirmed),
            sum(confirmed.values()),
        )

        if self.on_merge_confirmed is not None:
            for cid, merged_shares in confirmed.items():
                try:
                    await _maybe_await(self.on_merge_confirmed(cid, merged_shares))
                except Exception:
                    self.stats.errors += 1
                    logger.exception("on_merge_confirmed callback error for %s", cid)
        return len(confirmed)

    def _get_relayer_tx_lock(self) -> asyncio.Lock:
        if self._relayer_tx_lock is None:
            self._relayer_tx_lock = asyncio.Lock()
        return self._relayer_tx_lock

    async def flush_merges(self, force: bool = False) -> int:
        """Flush all pending markets meeting ``min_merge_shares`` in a single batch.

        If a multi-market batch fails, isolates per market so one permanently
        empty or transiently failing market never blocks the rest of the batch.
        """
        lock = self._flush_merge_lock
        if lock is None:
            lock = asyncio.Lock()
            self._flush_merge_lock = lock
        tx_lock = self._get_relayer_tx_lock()

        async def _call_merge(req: dict[str, float]) -> str | None:
            async with tx_lock:
                return await self.backend.merge_batch(req)

        async with lock:
            now = time.monotonic()
            with self._lock:
                eligible = {
                    cid: shares
                    for cid, shares in self._pending_merges.items()
                    if shares >= self.min_merge_shares - _EPSILON
                    and shares > _EPSILON
                    and (
                        force
                        or self.merge_settle_debounce_sec <= 0.0
                        or (now - self._pending_merge_updated_mono.get(cid, 0.0))
                        >= self.merge_settle_debounce_sec
                    )
                }

            if not eligible:
                return 0

            ok, tx_id, permanent_empty = await self._execute_with_retry_status(
                f"merge_batch({len(eligible)} markets)",
                lambda: _call_merge(eligible),
            )
            if ok:
                return await self._finalize_merges(eligible, tx_id)

            if len(eligible) == 1:
                if permanent_empty:
                    cid = next(iter(eligible))
                    with self._lock:
                        self._pending_merges.pop(cid, None)
                        self._pending_merge_updated_mono.pop(cid, None)
                    self.stats.empty_dropped += 1
                    logger.info("Dropped zero-balance pending merge %s", cid)
                return 0

            # Multi-market batch failed: isolate per market to prevent poison-pill blocking
            merged_count = 0
            for cid, shares in eligible.items():
                s_ok, s_tx, s_empty = await self._execute_with_retry_status(
                    f"merge_single({cid[:12]})",
                    lambda c=cid, sh=shares: _call_merge({c: sh}),
                    max_attempts=1,
                )
                if s_ok:
                    merged_count += await self._finalize_merges({cid: shares}, s_tx)
                elif s_empty:
                    with self._lock:
                        self._pending_merges.pop(cid, None)
                        self._pending_merge_updated_mono.pop(cid, None)
                    self.stats.empty_dropped += 1
                    logger.info("Dropped zero-balance pending merge %s", cid)
            return merged_count

    async def _finalize_redeems(
        self,
        confirmed: dict[str, float],
        tx_id: str | None,
    ) -> int:
        with self._lock:
            for cid in confirmed:
                self._pending_redeems.pop(cid, None)
                self._pending_redeem_enqueued_mono.pop(cid, None)

        self.stats.redeem_batches += 1
        self.stats.redeemed_markets += len(confirmed)
        logger.info(
            "Confirmed batch redeem tx=%s markets=%d est_usdc=%.2f",
            tx_id,
            len(confirmed),
            sum(confirmed.values()),
        )

        if self.on_redeem_confirmed is not None:
            for cid, est_usdc in confirmed.items():
                try:
                    await _maybe_await(self.on_redeem_confirmed(cid, est_usdc))
                except Exception:
                    self.stats.errors += 1
                    logger.exception("on_redeem_confirmed callback error for %s", cid)
        return len(confirmed)

    async def _notify_redeem_dropped(self, cid: str) -> None:
        if self.on_redeem_dropped is None:
            return
        try:
            await _maybe_await(self.on_redeem_dropped(cid))
        except Exception:
            self.stats.errors += 1
            logger.exception("on_redeem_dropped callback error for %s", cid)

    async def flush_redeems(self, force: bool = False) -> int:
        """Filter sub-dust markets and batch-redeem eligible resolved winners.

        If a multi-market batch fails (e.g., one already-settled or unresolved
        market poisons the batch), falls back to per-market isolation and drops
        any condition permanently reporting zero redeemable balance.
        """
        lock = self._flush_redeem_lock
        if lock is None:
            lock = asyncio.Lock()
            self._flush_redeem_lock = lock
        tx_lock = self._get_relayer_tx_lock()

        async def _call_redeem(cids: Sequence[str]) -> str | None:
            async with tx_lock:
                return await self.backend.redeem_batch(cids)

        async with lock:
            eligible: dict[str, float] = {}
            dust_ids: list[str] = []
            now = time.monotonic()
            with self._lock:
                for cid, est_usdc in self._pending_redeems.items():
                    if est_usdc < self.min_redeem_usdc - _EPSILON:
                        dust_ids.append(cid)
                    elif (
                        force
                        or self.redeem_grace_sec <= 0.0
                        or (now - self._pending_redeem_enqueued_mono.get(cid, 0.0))
                        >= self.redeem_grace_sec
                    ):
                        eligible[cid] = est_usdc
                for cid in dust_ids:
                    self._pending_redeems.pop(cid, None)
                    self._pending_redeem_enqueued_mono.pop(cid, None)

            if dust_ids:
                self.stats.dust_skipped += len(dust_ids)
                logger.info(
                    "Skipped %d dust redeem market(s) below $%.2f: %s",
                    len(dust_ids),
                    self.min_redeem_usdc,
                    dust_ids,
                )

            if not eligible:
                return 0

            eligible_ids = list(eligible.keys())
            ok, tx_id, permanent_empty = await self._execute_with_retry_status(
                f"redeem_batch({len(eligible_ids)} markets)",
                lambda: _call_redeem(eligible_ids),
            )
            if ok:
                return await self._finalize_redeems(eligible, tx_id)

            if len(eligible_ids) == 1:
                if permanent_empty:
                    cid = eligible_ids[0]
                    with self._lock:
                        self._pending_redeems.pop(cid, None)
                        self._pending_redeem_enqueued_mono.pop(cid, None)
                    self.stats.empty_dropped += 1
                    logger.info("Dropped zero-balance pending redeem %s", cid)
                    await self._notify_redeem_dropped(cid)
                return 0

            # Multi-market batch failed: isolate per market so one poison-pill never stalls others
            redeemed_count = 0
            for cid, est_usdc in eligible.items():
                s_ok, s_tx, s_empty = await self._execute_with_retry_status(
                    f"redeem_single({cid[:12]})",
                    lambda c=cid: _call_redeem([c]),
                    max_attempts=1,
                )
                if s_ok:
                    redeemed_count += await self._finalize_redeems({cid: est_usdc}, s_tx)
                elif s_empty:
                    with self._lock:
                        self._pending_redeems.pop(cid, None)
                        self._pending_redeem_enqueued_mono.pop(cid, None)
                    self.stats.empty_dropped += 1
                    logger.info("Dropped zero-balance pending redeem %s", cid)
                    await self._notify_redeem_dropped(cid)
            return redeemed_count


__all__ = [
    "BatchMergeRedeemWorker",
    "DryRunRelayerBackend",
    "MergeWorkerStats",
    "NautilusPositionBackend",
    "PolymarketClientBackend",
    "RelayerBackend",
]
