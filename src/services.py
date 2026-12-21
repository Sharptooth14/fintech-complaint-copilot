"""Custom ADK services for `adk web src` / `adk api_server src` (loaded from the agents dir).

uv run adk web src --memory_service_uri pgvector://
"""

from __future__ import annotations

from typing import Any

from google.adk.cli.service_registry import get_service_registry
from google.adk.memory.base_memory_service import BaseMemoryService

from memory.service import PgVectorMemoryService


def _pgvector_memory(uri: str, **_: Any) -> BaseMemoryService:
    return PgVectorMemoryService.from_settings()


get_service_registry().register_memory_service("pgvector", _pgvector_memory)
