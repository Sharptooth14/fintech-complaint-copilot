"""FastAPI app: create a case, review it, read its audit trail, erase a customer's memory.

    uv run uvicorn api.main:app --port 8000

`create_app(agent=..., text_llm=...)` lets tests run the real API, database and session store
with a scripted agent and a fake summariser.
"""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path
from fastapi.responses import JSONResponse
from google.adk.agents import BaseAgent
from google.adk.sessions import DatabaseSessionService
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from api.deps import AnalystId, services
from api.runner import CaseFailed, CaseRunner
from api.store import CaseStore
from common.config import Settings, get_settings
from common.db import psycopg_dsn
from copilot.audit import PgAuditSink, get_audit_sink, set_audit_sink
from copilot.pii import redact
from copilot.schemas import CUSTOMER_ID_PATTERN
from memory.expiry import erase_customer
from memory.service import PgVectorMemoryService
from memory.writer import TextLlm, apply_memory, gemini_text_llm, prepare_memory

CASE_ID_PATTERN = r"^CASE-[0-9A-F]{12}$"
CaseId = Annotated[str, Path(pattern=CASE_ID_PATTERN)]
CustomerId = Annotated[str, Path(pattern=CUSTOMER_ID_PATTERN)]


def new_case_id() -> str:
    return "CASE-" + secrets.token_hex(6).upper()


# ---- models ---------------------------------------------------------------------------------


class CaseIn(BaseModel):
    complaint: str = Field(min_length=20, max_length=8000)
    customer_id: str | None = Field(default=None, pattern=CUSTOMER_ID_PATTERN)


class DecisionIn(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    final_text: str | None = Field(default=None, max_length=5000)


class CaseOut(BaseModel):
    case_id: str
    status: str
    analyst_id: str | None = None
    customer_id: str | None = None
    complaint_redacted: str
    triage: dict[str, Any] | None = None
    findings: dict[str, Any] | None = None
    draft: dict[str, Any] | None = None
    postchecks: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    requires_senior_approval: bool = False
    requires_manager_approval: bool = False
    failure_reason: str | None = None
    final_text: str | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


# ---- app ------------------------------------------------------------------------------------


@dataclass
class Services:
    settings: Settings
    pool: AsyncConnectionPool[Any]
    store: CaseStore
    memory: PgVectorMemoryService
    runner: CaseRunner
    text_llm: TextLlm
    sessions: DatabaseSessionService
    audit: PgAuditSink


# Module level: with postponed annotations FastAPI resolves these names in module globals.
Svc = Annotated[Services, Depends(services)]


def create_app(agent: BaseAgent | None = None, text_llm: TextLlm | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            psycopg_dsn(settings.database_url), min_size=1, max_size=8, open=False
        )
        await pool.open(wait=True, timeout=10)
        audit = PgAuditSink.from_settings()
        set_audit_sink(audit)
        sessions = DatabaseSessionService(
            settings.database_url, connect_args={"options": "-c search_path=adk"}
        )
        memory = PgVectorMemoryService(pool)
        if agent is None:
            from copilot.agent import build_root_agent

            root: BaseAgent = build_root_agent()
        else:
            root = agent
        runner = CaseRunner(root, sessions, memory, settings.case_timeout_s)
        app.state.services = Services(
            settings=settings,
            pool=pool,
            store=CaseStore(pool),
            memory=memory,
            runner=runner,
            text_llm=text_llm or gemini_text_llm(settings),
            sessions=sessions,
            audit=audit,
        )
        try:
            yield
        finally:
            await runner.close()
            await sessions.close()
            await audit.close()
            await pool.close()
            set_audit_sink(None)

    app = FastAPI(title="Complaint copilot", version="0.1.0", lifespan=lifespan)

    async def _case_or_404(svc: Services, case_id: str) -> dict[str, Any]:
        row = await svc.store.get(case_id)
        if row is None:
            raise HTTPException(404, "case not found")
        return row

    @app.post("/cases", response_model=CaseOut, status_code=201)
    async def create_case(body: CaseIn, analyst_id: AnalystId, svc: Svc) -> dict[str, Any]:
        case_id = new_case_id()
        redacted, _ = redact(body.complaint)
        await svc.store.create(case_id, analyst_id, body.customer_id, redacted)
        await get_audit_sink().record(
            case_id,
            f"analyst:{analyst_id}",
            "case_created",
            {"customer_id_given": body.customer_id is not None},
        )
        try:
            state = await svc.runner.run(case_id, analyst_id, body.complaint, body.customer_id)
        except CaseFailed as exc:
            await svc.store.fail(case_id, exc.reason, exc.state)
            await get_audit_sink().record(case_id, "api", "case_failed", {"reason": exc.reason})
        else:
            await svc.store.complete(case_id, state)
            await get_audit_sink().record(
                case_id,
                "api",
                "case_ready",
                {
                    "outcome": (state.get("draft") or {}).get("outcome"),
                    "postchecks_passed": (state.get("postchecks") or {}).get("passed"),
                },
            )
        return await _case_or_404(svc, case_id)

    @app.get("/cases/{case_id}", response_model=CaseOut)
    async def get_case(case_id: CaseId, svc: Svc) -> dict[str, Any]:
        return await _case_or_404(svc, case_id)

    @app.post("/cases/{case_id}/decision", response_model=CaseOut)
    async def decide(
        case_id: CaseId, body: DecisionIn, analyst_id: AnalystId, svc: Svc
    ) -> dict[str, Any]:
        case = await _case_or_404(svc, case_id)
        if case["status"] != "pending_review":
            raise HTTPException(409, f"case is {case['status']}, not pending_review")
        draft = case["draft"] or {}
        if body.decision == "edit" and not (body.final_text or "").strip():
            raise HTTPException(422, "final_text is required for an edit")
        final_text = {
            "approve": draft.get("customer_reply"),
            "edit": body.final_text,
            "reject": None,
        }[body.decision]
        write = None
        if body.decision != "reject":
            # Model calls happen before the transaction so it is never held open on them.
            try:
                write = await prepare_memory(
                    svc.text_llm,
                    svc.memory,
                    case_id=case_id,
                    analyst_id=analyst_id,
                    customer_id=case["customer_id"],
                    triage=case["triage"] or {},
                    complaint_redacted=case["complaint_redacted"],
                    outcome=draft.get("outcome", "escalated"),
                    draft_reply=draft.get("customer_reply", ""),
                    final_text=final_text or "",
                    edited=body.decision == "edit",
                )
            except Exception as exc:
                raise HTTPException(
                    503, f"memory summariser unavailable ({type(exc).__name__})"
                ) from exc
        status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[body.decision]
        async with svc.pool.connection() as conn, conn.transaction():
            if not await CaseStore.decide(conn, case_id, status, final_text, analyst_id):
                raise HTTPException(409, "case was decided concurrently")
            written = await apply_memory(conn, svc.memory, write) if write else {}
            # Audited before commit: if the row cannot be written the decision rolls back.
            await get_audit_sink().record(
                case_id,
                f"analyst:{analyst_id}",
                "decision",
                {"decision": body.decision, "memory": written},
            )
        return await _case_or_404(svc, case_id)

    @app.get("/cases/{case_id}/audit")
    async def audit(case_id: CaseId, svc: Svc) -> list[dict[str, Any]]:
        await _case_or_404(svc, case_id)
        return await svc.store.audit(case_id)

    @app.delete("/customers/{customer_id}/memory")
    async def erase(customer_id: CustomerId, analyst_id: AnalystId, svc: Svc) -> dict[str, Any]:
        async with svc.pool.connection() as conn:
            deleted = await erase_customer(conn, customer_id, actor=f"analyst:{analyst_id}")
        return {"customer_id": customer_id, "episodic_deleted": deleted}

    @app.get("/health")
    async def health(svc: Svc) -> JSONResponse:
        checks: dict[str, str] = {}
        try:
            async with svc.pool.connection(timeout=3) as conn:
                await conn.execute("SELECT 1")
            checks["database"] = "ok"
        except Exception as exc:
            checks["database"] = f"error {type(exc).__name__}"
        s = svc.settings
        mcp_health = s.mcp_url.rsplit("/mcp", 1)[0] + "/health"
        local = not s.triage_model.startswith("gemini/") and s.triage_api_base
        targets = {"mcp": mcp_health}
        if local:
            targets["triage_model"] = str(s.triage_api_base).rstrip("/") + "/models"
        async with httpx.AsyncClient(timeout=3) as client:
            for name, url in targets.items():
                try:
                    r = await client.get(url)
                    checks[name] = "ok" if r.status_code < 400 else f"http {r.status_code}"
                except httpx.HTTPError as exc:
                    checks[name] = f"error {type(exc).__name__}"
        if not local:
            checks["triage_model"] = "gemini (key set)" if s.google_api_key else "gemini (no key)"
        checks["gemini"] = "key set" if s.google_api_key else "no key"
        healthy = checks["database"] == "ok" and checks["mcp"] == "ok"
        return JSONResponse(
            {"status": "ok" if healthy else "degraded", "checks": checks},
            status_code=200 if healthy else 503,
        )

    return app


app = create_app()
