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


@dataclass
class MergeWorkerStats:
    """Operational counters exposed by :class:`BatchMergeRedeemWorker`."""

    merge_batches: int = 0
    merged_markets: int = 0
    total_merged_shares: float = 0.0
    redeem_batches: int = 0
    redeemed_markets: int = 0
    dust_skipped: int = 0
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
        if len(ids) == 1 and hasattr(client, "redeem_positions"):
            tx = await _maybe_await(client.redeem_positions(ids[0]))
        else:
            tx = await _maybe_await(client.redeem_positions_batch(ids))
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
        on_merge_confirmed: Callable[[str, float], Any] | None = None,
        on_redeem_confirmed: Callable[[str, float], Any] | None = None,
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
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        self.backend: RelayerBackend = backend if backend is not None else DryRunRelayerBackend()
        self.min_merge_shares = float(min_merge_shares)
        self.merge_poll_sec = float(merge_poll_sec)
        self.redeem_poll_sec = float(redeem_poll_sec)
        self.min_redeem_usdc = float(min_redeem_usdc)
        self.on_merge_confirmed = on_merge_confirmed
        self.on_redeem_confirmed = on_redeem_confirmed
        self.max_retries = int(max_retries)
        self.retry_base_delay_sec = float(retry_base_delay_sec)
        self.retry_max_delay_sec = float(retry_max_delay_sec)

        self.stats = MergeWorkerStats()

        self._lock = threading.Lock()
        self._pending_merges: dict[str, float] = {}
        self._pending_redeems: dict[str, float] = {}

        self._stop_event: asyncio.Event | None = None
        self._merge_task: asyncio.Task[None] | None = None
        self._redeem_task: asyncio.Task[None] | None = None
        self._flush_merge_lock: asyncio.Lock | None = None
        self._flush_redeem_lock: asyncio.Lock | None = None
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
        with self._lock:
            if additive:
                updated = self._pending_merges.get(condition_id, 0.0) + shares
            else:
                updated = shares
            if updated <= _EPSILON:
                self._pending_merges.pop(condition_id, None)
            else:
                self._pending_merges[condition_id] = updated

    def enqueue_redeem(self, condition_id: str, est_usdc: float) -> None:
        """Thread-safely register a resolved winning market for batch redemption."""
        if not condition_id:
            return
        usdc = float(est_usdc)
        with self._lock:
            self._pending_redeems[condition_id] = usdc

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
        self._flush_merge_lock = asyncio.Lock()
        self._flush_redeem_lock = asyncio.Lock()
        self._running = True
        self._merge_task = asyncio.create_task(
            self._poll_loop(self.merge_poll_sec, self.flush_merges, "merge"),
            name="poly-mm-merge-worker",
        )
        self._redeem_task = asyncio.create_task(
            self._poll_loop(self.redeem_poll_sec, self.flush_redeems, "redeem"),
            name="poly-mm-redeem-worker",
        )

    async def stop(self, *, flush: bool = False) -> None:
        """Stop background polling tasks cleanly without leaking pending tasks."""
        if not self._running:
            return
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()

        tasks = [t for t in (self._merge_task, self._redeem_task) if t is not None]
        self._merge_task = None
        self._redeem_task = None

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if flush:
            await self.flush_merges()
            await self.flush_redeems()

    async def _poll_loop(
        self,
        interval_sec: float,
        flush_fn: Callable[[], Any],
        label: str,
    ) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval_sec)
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

    async def _execute_with_retry(
        self,
        op_name: str,
        fn: Callable[[], Any],
    ) -> tuple[bool, str | None]:
        """Run an async backend call with exponential backoff on transient failures."""
        delay = self.retry_base_delay_sec
        for attempt in range(1, self.max_retries + 1):
            try:
                tx_id = await fn()
                return True, tx_id
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.stats.errors += 1
                if attempt >= self.max_retries:
                    logger.error(
                        "%s failed after %d attempt(s): %s",
                        op_name,
                        attempt,
                        exc,
                    )
                    return False, None
                sleep_sec = min(delay, self.retry_max_delay_sec)
                logger.warning(
                    "%s attempt %d/%d failed (%s); retrying in %.2fs",
                    op_name,
                    attempt,
                    self.max_retries,
                    exc,
                    sleep_sec,
                )
                if sleep_sec > 0:
                    if self._stop_event is not None:
                        try:
                            await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_sec)
                            return False, None
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(sleep_sec)
                delay *= 2.0
        return False, None

    async def flush_merges(self) -> int:
        """Flush all pending markets meeting ``min_merge_shares`` in a single batch.

        Returns the number of markets successfully merged in this flush.
        """
        lock = self._flush_merge_lock
        if lock is None:
            lock = asyncio.Lock()
            self._flush_merge_lock = lock

        async with lock:
            with self._lock:
                eligible = {
                    cid: shares
                    for cid, shares in self._pending_merges.items()
                    if shares >= self.min_merge_shares - _EPSILON and shares > _EPSILON
                }

            if not eligible:
                return 0

            ok, tx_id = await self._execute_with_retry(
                f"merge_batch({len(eligible)} markets)",
                lambda: self.backend.merge_batch(eligible),
            )
            if not ok:
                return 0

            with self._lock:
                for cid, merged_shares in eligible.items():
                    current = self._pending_merges.get(cid, 0.0)
                    remaining = current - merged_shares
                    if remaining <= _EPSILON:
                        self._pending_merges.pop(cid, None)
                    else:
                        self._pending_merges[cid] = remaining

            self.stats.merge_batches += 1
            self.stats.merged_markets += len(eligible)
            self.stats.total_merged_shares += sum(eligible.values())
            logger.info(
                "Confirmed batch merge tx=%s markets=%d total_shares=%.4f",
                tx_id,
                len(eligible),
                sum(eligible.values()),
            )

            if self.on_merge_confirmed is not None:
                for cid, merged_shares in eligible.items():
                    try:
                        await _maybe_await(self.on_merge_confirmed(cid, merged_shares))
                    except Exception:
                        self.stats.errors += 1
                        logger.exception("on_merge_confirmed callback error for %s", cid)

            return len(eligible)

    async def flush_redeems(self) -> int:
        """Filter sub-dust markets and batch-redeem eligible resolved winners.

        Returns the number of markets successfully redeemed in this flush.
        """
        lock = self._flush_redeem_lock
        if lock is None:
            lock = asyncio.Lock()
            self._flush_redeem_lock = lock

        async with lock:
            eligible: dict[str, float] = {}
            dust_ids: list[str] = []
            with self._lock:
                for cid, est_usdc in self._pending_redeems.items():
                    if est_usdc < self.min_redeem_usdc - _EPSILON:
                        dust_ids.append(cid)
                    else:
                        eligible[cid] = est_usdc
                for cid in dust_ids:
                    self._pending_redeems.pop(cid, None)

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
            ok, tx_id = await self._execute_with_retry(
                f"redeem_batch({len(eligible_ids)} markets)",
                lambda: self.backend.redeem_batch(eligible_ids),
            )
            if not ok:
                return 0

            with self._lock:
                for cid in eligible_ids:
                    self._pending_redeems.pop(cid, None)

            self.stats.redeem_batches += 1
            self.stats.redeemed_markets += len(eligible_ids)
            logger.info(
                "Confirmed batch redeem tx=%s markets=%d est_usdc=%.2f",
                tx_id,
                len(eligible_ids),
                sum(eligible.values()),
            )

            if self.on_redeem_confirmed is not None:
                for cid, est_usdc in eligible.items():
                    try:
                        await _maybe_await(self.on_redeem_confirmed(cid, est_usdc))
                    except Exception:
                        self.stats.errors += 1
                        logger.exception("on_redeem_confirmed callback error for %s", cid)

            return len(eligible_ids)


__all__ = [
    "BatchMergeRedeemWorker",
    "DryRunRelayerBackend",
    "MergeWorkerStats",
    "NautilusPositionBackend",
    "PolymarketClientBackend",
    "RelayerBackend",
]
