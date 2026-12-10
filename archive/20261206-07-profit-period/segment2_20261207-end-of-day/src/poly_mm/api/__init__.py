"""FastAPI console backend for Poly-MM v1.0 web dashboard."""

from __future__ import annotations

from poly_mm.api.queries import ConsoleBackend
from poly_mm.api.server import create_app

__all__ = ["ConsoleBackend", "create_app"]
