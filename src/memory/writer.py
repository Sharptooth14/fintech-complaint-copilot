"""Memory write path, called by the decision endpoint on approve/edit (never by the agent).

`prepare_memory` makes the model calls (summary; facts on edit) and embeds them, outside any
transaction. `apply_memory` writes them inside the caller's transaction:

1. episodic row: summary of at most 120 words, redacted again, expires in 365 days;
2. per fact: cosine > 0.92 with an existing fact of the same analyst -> support_count += 1 and
   the case is appended; otherwise a new fact with support 1, expiring in 90 days. Facts reach
   the drafter only at support >= 2, so one edit never changes a prompt.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, ValidationError

from common.config import Settings, get_settings
from copilot.pii import redact
from copilot.prompts import load
from memory.service import SEMANTIC_TTL, PgVectorMemoryService, vector_literal

MAX_SUMMARY_WORDS = 120
MAX_FACTS = 2
MERGE_COSINE = 0.92

FactKind = Literal["preference", "style", "rule"]

# (system instruction, user text, JSON schema or None) -> model text
TextLlm = Callable[[str, str, dict[str, Any] | None], Awaitable[str]]


class CandidateFact(BaseModel):
    kind: FactKind
    fact: str = Field(min_length=5, max_length=200)


class FactList(BaseModel):
    facts: list[CandidateFact] = Field(default_factory=list)


@dataclass
class MemoryWrite:
    case_id: str
    analyst_id: str
    customer_id: str | None
    product: str
    issue: str
    outcome: str
    summary: str
    facts: list[tuple[CandidateFact, list[float]]] = field(default_factory=list)


def clip_words(text: str, limit: int = MAX_SUMMARY_WORDS) -> str:
    words = text.split()
    return text.strip() if len(words) <= limit else " ".join(words[:limit]) + " …"


def parse_facts(text: str) -> list[CandidateFact]:
    """Model output -> at most 2 valid facts; anything malformed is dropped, not retried."""
    try:
        return FactList.model_validate(json.loads(text)).facts[:MAX_FACTS]
    except (json.JSONDecodeError, ValidationError):
        return []


async def prepare_memory(
    llm: TextLlm,
    service: PgVectorMemoryService,
    *,
    case_id: str,
    analyst_id: str,
    customer_id: str | None,
    triage: dict[str, Any],
    complaint_redacted: str,
    outcome: str,
    draft_reply: str,
    final_text: str,
    edited: bool,
) -> MemoryWrite:
    case_text = (
        f"Triage: {json.dumps(triage)}\nOutcome: {outcome}\n"
        f"Complaint (redacted):\n{complaint_redacted}\n\nFinal reply sent:\n{final_text}"
    )
    summary = await llm(load("memory_summary"), case_text, None)
    summary, _ = redact(clip_words(summary))
    facts: list[tuple[CandidateFact, list[float]]] = []
    if edited and draft_reply.strip() != final_text.strip():
        raw = await llm(
            load("memory_facts"),
            f"Draft:\n{draft_reply}\n\nFinal text:\n{final_text}",
            FactList.model_json_schema(),
        )
        for fact in parse_facts(raw):
            clean, _ = redact(fact.fact)
            fact = fact.model_copy(update={"fact": clean})
            facts.append((fact, service.embed_passage(fact.fact)))
    return MemoryWrite(
        case_id=case_id,
        analyst_id=analyst_id,
        customer_id=customer_id,
        product=str(triage.get("product", "")),
        issue=str(triage.get("issue", "")),
        outcome=outcome,
        summary=summary,
        facts=facts,
    )


_NEAREST_FACT = """
SELECT id, 1 - (embedding <=> %(v)s::vector) AS cosine FROM memory_semantic
WHERE analyst_id = %(analyst)s AND expires_at > now()
ORDER BY embedding <=> %(v)s::vector LIMIT 1
"""
_SUPPORT_FACT = """
UPDATE memory_semantic SET support_count = support_count + 1,
  source_cases = CASE WHEN %(case)s = ANY(source_cases) THEN source_cases
                      ELSE array_append(source_cases, %(case)s) END,
  expires_at = greatest(expires_at, now() + %(ttl)s)
WHERE id = %(id)s
"""
_INSERT_FACT = """
INSERT INTO memory_semantic (analyst_id, kind, fact, embedding, support_count, source_cases,
                             expires_at)
VALUES (%(analyst)s, %(kind)s, %(fact)s, %(v)s::vector, 1, ARRAY[%(case)s], now() + %(ttl)s)
"""


async def apply_memory(
    conn: AsyncConnection[Any], service: PgVectorMemoryService, write: MemoryWrite
) -> dict[str, int]:
    await service.insert_episodic(
        conn,
        case_id=write.case_id,
        customer_id=write.customer_id,
        product=write.product,
        issue=write.issue,
        summary=write.summary,
        outcome=write.outcome,
    )
    merged = inserted = 0
    for fact, vec in write.facts:
        params = {"v": vector_literal(vec), "analyst": write.analyst_id}
        cur = await conn.cursor(row_factory=dict_row).execute(_NEAREST_FACT, params)
        nearest = await cur.fetchone()
        if nearest and float(nearest["cosine"]) > MERGE_COSINE:
            await conn.execute(
                _SUPPORT_FACT, {"id": nearest["id"], "case": write.case_id, "ttl": SEMANTIC_TTL}
            )
            merged += 1
        else:
            await conn.execute(
                _INSERT_FACT,
                {
                    **params,
                    "kind": fact.kind,
                    "fact": fact.fact,
                    "case": write.case_id,
                    "ttl": SEMANTIC_TTL,
                },
            )
            inserted += 1
    return {"episodic": 1, "facts_merged": merged, "facts_inserted": inserted}


def gemini_text_llm(settings: Settings | None = None) -> TextLlm:
    """`TextLlm` on the bulk Gemini model (Flash-Lite)."""
    from google.genai import types

    from copilot.models import genai_client

    s = settings or get_settings()
    client = genai_client(s, attempts=2)

    async def call(system: str, user: str, schema: dict[str, Any] | None) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            max_output_tokens=400,
            response_mime_type="application/json" if schema else None,
            response_json_schema=schema,
        )
        resp = await client.aio.models.generate_content(
            model=s.gemini_bulk_model, contents=user, config=config
        )
        return resp.text or ""

    return call
