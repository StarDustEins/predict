"""Shared pytest fixtures for PostgreSQL-backed tests.

Every test that touches ``TradeStore`` gets its own isolated PostgreSQL
*schema* inside a single per-session throwaway database:

- ``pg_dsn_base`` (session): creates ``poly_mm_test_<rand>`` on the local
  TimescaleDB server and drops it (WITH FORCE) at teardown.
- ``pg_dsn`` (function): creates a unique schema, yields a DSN whose
  ``search_path`` points at it, and drops the schema after the test.

Per-test schemas give zero cross-test interference (global row counts are
safe) while paying the ``ensure_schema`` cost only once per test (~50 ms),
which keeps the suite fast. Tests that are skipped when PostgreSQL is not
reachable locally, so the rest of the suite still runs without Docker.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest

from poly_mm import db

_ADMIN_DB = "postgres"


def _admin_dsn() -> str:
    parts = psycopg.conninfo.conninfo_to_dict(db.resolve_dsn(None))
    parts["dbname"] = _ADMIN_DB
    return psycopg.conninfo.make_conninfo(**parts)


def _base_uri(dbname: str) -> str:
    parts = psycopg.conninfo.conninfo_to_dict(db.resolve_dsn(None))
    user = parts.get("user", "postgres")
    password = parts.get("password", "")
    host = parts.get("host", "localhost")
    port = parts.get("port", "5432")
    auth = f"{user}:{password}@" if password else f"{user}@"
    return f"postgresql://{auth}{host}:{port}/{dbname}"


def _pg_available() -> bool:
    try:
        conn = psycopg.connect(_admin_dsn(), connect_timeout=3, autocommit=True)
    except psycopg.Error:
        return False
    try:
        conn.execute("SELECT 1")
    except psycopg.Error:
        return False
    finally:
        conn.close()
    return True


@pytest.fixture(scope="session")
def pg_dsn_base() -> str:
    """Create a throwaway test database; yield its DSN; drop it at teardown."""
    if not _pg_available():
        pytest.skip("PostgreSQL (TimescaleDB) is not reachable; skipping PG tests")

    db_name = f"poly_mm_test_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(_admin_dsn(), autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'CREATE DATABASE "{db_name}"')
    finally:
        admin.close()

    yield _base_uri(db_name)

    admin = psycopg.connect(_admin_dsn(), autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
    finally:
        admin.close()


@pytest.fixture()
def pg_dsn(pg_dsn_base: str) -> str:
    """Yield a DSN scoped to a fresh, isolated schema for a single test."""
    schema = f"t{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(pg_dsn_base, autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    finally:
        admin.close()

    yield f"{pg_dsn_base}?options=-csearch_path%3D{schema}"

    admin = psycopg.connect(pg_dsn_base, autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    finally:
        admin.close()


@pytest.fixture()
def pg_dsn_factory(pg_dsn_base: str):
    """Factory yielding isolated per-test schema DSNs (call once per schema).

    Useful when a single test needs two or more independent ledgers
    (e.g. a populated one and an empty one).
    """
    created: list[str] = []

    def _make() -> str:
        schema = f"t{uuid.uuid4().hex[:12]}"
        admin = psycopg.connect(pg_dsn_base, autocommit=True, connect_timeout=5)
        try:
            admin.execute(f'CREATE SCHEMA "{schema}"')
        finally:
            admin.close()
        created.append(schema)
        return f"{pg_dsn_base}?options=-csearch_path%3D{schema}"

    yield _make

    admin = psycopg.connect(pg_dsn_base, autocommit=True, connect_timeout=5)
    try:
        for schema in created:
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    finally:
        admin.close()


#: Throwaway database that ``POLY_MM_PG_DSN`` is pointed at for every test, so
#: code paths constructing ``TradeStore()`` with the default DSN (e.g. paper
#: backtests) write into an isolated per-test schema in the test database
#: instead of the developer's real ``poly_mm`` ledger.
_sink_dsn: str | None = None
_sink_attempted = False


def _ensure_sink() -> str | None:
    """Create the per-session sink database once; return its base DSN or None."""
    global _sink_attempted, _sink_dsn
    if _sink_attempted:
        return _sink_dsn
    _sink_attempted = True
    if not _pg_available():
        return None
    parts = psycopg.conninfo.conninfo_to_dict(db.resolve_dsn(None))
    user = parts.get("user", "postgres")
    password = parts.get("password", "")
    host = parts.get("host", "localhost")
    port = parts.get("port", "5432")
    db_name = f"poly_mm_test_sink_{uuid.uuid4().hex[:8]}"
    admin = psycopg.connect(_admin_dsn(), autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'CREATE DATABASE "{db_name}"')
    except psycopg.Error:
        return None
    finally:
        admin.close()
    auth = f"{user}:{password}@" if password else f"{user}@"
    _sink_dsn = f"postgresql://{auth}{host}:{port}/{db_name}"
    return _sink_dsn


@pytest.fixture(autouse=True)
def _pg_default_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point POLY_MM_PG_DSN at a fresh per-test schema in the throwaway sink DB."""
    sink = _ensure_sink()
    if sink is None:
        yield
        return
    schema = f"sink{uuid.uuid4().hex[:10]}"
    admin = psycopg.connect(sink, autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    except psycopg.Error:
        admin.close()
        yield
        return
    finally:
        admin.close()
    monkeypatch.setenv(db.ENV_DSN, f"{sink}?options=-csearch_path%3D{schema}")
    yield
    admin = psycopg.connect(sink, autocommit=True, connect_timeout=5)
    try:
        admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    finally:
        admin.close()


@pytest.fixture(scope="session", autouse=True)
def _drop_sink_databases() -> None:
    """Drop all throwaway sink databases (including ones from crashed runs)."""
    yield
    if not _pg_available():
        return
    admin = psycopg.connect(_admin_dsn(), autocommit=True, connect_timeout=5)
    try:
        rows = admin.execute(
            "SELECT datname FROM pg_database WHERE datname LIKE 'poly_mm_test_sink_%'"
        ).fetchall()
        for (name,) in rows:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    finally:
        admin.close()
