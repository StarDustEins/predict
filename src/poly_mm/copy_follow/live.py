"""Live post-only sender. The SDK is imported only when a client is built."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CASH_RESERVE_USDC = 2.0


@dataclass(frozen=True, slots=True)
class LiveSubmit:
    accepted: bool
    order_id: str | None
    message: str


def collateral_to_usdc(raw: object) -> float:
    """Convert a CLOB collateral balance to USDC.

    Integer strings at or above 1000 are micro-units (6 decimals). A value that
    already contains a decimal point is treated as USDC.
    """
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


def _unwrap(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def _pick(file_values: dict[str, str], *names: str) -> str:
    for name in names:
        value = os.environ.get(name) or file_values.get(name) or ""
        cleaned = _unwrap(value)
        if cleaned:
            return cleaned
    return ""


def resolve_live_secrets(env_file: str | Path | None) -> tuple[str, str]:
    """Return the private key and deposit wallet. Missing names raise ``KeyError``."""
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
    """Return the existing CLOB API key, or None when any part is missing.

    Reusing the key already on the host avoids ``create_or_derive``, which tries
    to create a new key before it falls back to derive.
    """
    file_values = _read_env_file(Path(env_file)) if env_file else {}
    key = _pick(file_values, "POLYMARKET_API_KEY")
    secret = _pick(file_values, "POLYMARKET_API_SECRET")
    passphrase = _pick(file_values, "POLYMARKET_PASSPHRASE")
    if key and secret and passphrase:
        return key, secret, passphrase
    return None


class PolymarketGateway:
    """Post-only limit orders through the installed ``polymarket`` SDK."""

    def __init__(self, client: object) -> None:
        self._client = client

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> PolymarketGateway:
        import polymarket
        from polymarket.models.clob.api_key import ApiKeyCreds

        private_key, wallet = resolve_live_secrets(env_file)
        existing = resolve_api_creds(env_file)
        credentials = None
        if existing is not None:
            api_key, secret, passphrase = existing
            credentials = ApiKeyCreds(key=api_key, secret=secret, passphrase=passphrase)
        client = polymarket.SecureClient.create(
            private_key=private_key,
            wallet=wallet,
            credentials=credentials,
        )
        return cls(client)

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            close()

    def submit(self, *, token_id: str, side: str, price: float, shares: float) -> LiveSubmit:
        signed = self._client.create_limit_order(  # type: ignore[attr-defined]
            token_id=token_id,
            price=f"{price:.4f}",
            size=f"{shares:.2f}",
            side=side,
            post_only=True,
        )
        response = self._client.post_order(signed)  # type: ignore[attr-defined]
        order_id = getattr(response, "order_id", None)
        if getattr(response, "ok", False) and order_id:
            status = getattr(response, "status", "")
            return LiveSubmit(accepted=True, order_id=str(order_id), message=str(status))
        message = getattr(response, "message", None) or str(response)
        return LiveSubmit(accepted=False, order_id=None, message=str(message))

    def cancel(self, order_id: str) -> None:
        self._client.cancel_order(order_id=order_id)  # type: ignore[attr-defined]

    def confirmed_cancel(self, order_id: str) -> float | None:
        order = self._client.get_order(order_id=order_id)  # type: ignore[attr-defined]
        status = str(order.status).upper()
        if status in {"CANCELED", "CANCELLED"} or status.startswith("CANCELED_"):
            return float(order.size_matched)
        return None

    def matched(self, order_id: str) -> float:
        order = self._client.get_order(order_id=order_id)  # type: ignore[attr-defined]
        return float(order.size_matched)

    def collateral_usdc(self) -> float:
        balance = self._client.get_balance_allowance(asset_type="COLLATERAL")  # type: ignore[attr-defined]
        return collateral_to_usdc(balance.balance)
