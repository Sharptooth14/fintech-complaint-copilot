"""Contract tests: a real MCP client against ``python -m mcp_server.server`` in a subprocess.

Needs Postgres (migrated, seeded; the fixture seed is enough) and Qdrant with the ingested
``policies`` collection. Skipped when either is unreachable.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import httpx2
import psycopg
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from common.config import get_settings
from common.db import connect

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = json.loads((ROOT / "eval" / "scenarios.json").read_text())


def _services_ready() -> str | None:
    settings = get_settings()
    try:
        with connect(settings.database_url, connect_timeout=2):
            pass
    except psycopg.OperationalError:
        return "Postgres not reachable (start docker compose)"
    try:
        r = httpx.get(f"{settings.qdrant_url}/collections/policies/exists", timeout=2)
        if not r.json()["result"]["exists"]:
            return "Qdrant collection 'policies' missing (run make ingest)"
    except httpx.HTTPError:
        return "Qdrant not reachable (start docker compose)"
    return None


def pytest_collection_modifyitems(config, items):
    reason = _services_ready()
    if reason:
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if "tests/contract" in str(item.fspath):
                item.add_marker(skip)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="session")
def mcp_url(tmp_path_factory):
    port = _free_port()
    # A file, not a pipe: nobody drains a pipe while tests run, and a full pipe blocks the server.
    log_path = tmp_path_factory.mktemp("mcp") / "server.log"
    log_file = log_path.open("w")
    env = {**os.environ, "MCP_PORT": str(port), "MCP_HOST": "127.0.0.1"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "mcp_server.server"],
        cwd=ROOT,
        env={**env, "PYTHONPATH": str(ROOT / "src")},
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 180  # first run may download the embedding models
    try:
        while True:
            if proc.poll() is not None:
                pytest.fail(f"MCP server exited early:\n{log_path.read_text()}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            if time.monotonic() > deadline:
                pytest.fail("MCP server did not become healthy in 180 s")
            time.sleep(0.5)
        yield f"{base}/mcp"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()


@contextlib.asynccontextmanager
async def mcp_client(
    url: str, *, headers: dict[str, str] | None = None, mode: str = "auto"
) -> AsyncIterator[Client]:
    http = httpx2.AsyncClient(headers=headers or {}, timeout=30)
    async with http, Client(streamable_http_client(url, http_client=http), mode=mode) as client:
        yield client


@pytest.fixture(params=["auto", "legacy"])
def mode(request):
    """auto negotiates the 2026-07-28 protocol; legacy forces the initialize handshake."""
    return request.param


@pytest.fixture
def owner():
    with connect(get_settings().database_url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def case_id():
    return f"CASE-TEST-{uuid.uuid4().hex[:12]}"


def scenario(name: str) -> dict:
    return next(s for s in SCENARIOS if s["scenario"] == name)
