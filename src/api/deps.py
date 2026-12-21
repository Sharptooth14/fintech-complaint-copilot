"""Request dependencies: the analyst identity header and shared services."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Header, Request

ANALYST_ID_PATTERN = r"^[A-Za-z0-9._@-]{1,64}$"

AnalystId = Annotated[
    str,
    Header(
        alias="X-Analyst-Id",
        pattern=ANALYST_ID_PATTERN,
        description="Analyst identity (ADR 0001 §5); set by the gateway in production.",
    ),
]


def services(request: Request) -> Any:
    """The `Services` bundle built in the app lifespan (see `api.main`)."""
    return request.app.state.services
