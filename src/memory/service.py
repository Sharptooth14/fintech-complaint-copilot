"""PgVectorMemoryService: long-term memory on pgvector behind ADK's `BaseMemoryService`.

- Episodic (`memory_episodic`): one redacted summary per approved/edited case, shared across
  analysts, searched within a product: top 20 by cosine (not expired), re-ranked by
  `memory.ranking`, top 3 returned as `{case_id, summary, outcome}`. `customer_id` is stored for
  erasure only and is never selected.
- Semantic (`memory_semantic`): per-analyst facts learned from edits; only facts with
  `support_count >= 2` are preloaded into the drafter, and using one extends its life by 90 days.

ADK's `load_memory` cannot pass a product (docs/adk_notes.md), so the investigator's own
`load_memory` tool calls `search_episodic` directly; `search_memory` (the ADK interface) searches
all products. `add_session_to_memory` is a no-op: memory is written only by `memory.writer` after
an analyst approves or edits a case, never by the agent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions.session import Session
from google.genai import types
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from common.config import get_settings
from common.db import psycopg_dsn
from common.embeddings import embed_passages, embed_query
from memory.ranking import CANDIDATES, TOP_K, Candidate, Ranked, rank

EPISODIC_TTL = timedelta(days=365)
SEMANTIC_TTL = timedelta(days=90)
PRELOAD_FACTS = 5
PRELOAD_MIN_SUPPORT = 2

Embed = Callable[[str], list[float]]

_SEARCH_EPISODIC = """
SELECT case_id, summary, outcome, created_at, 1 - (embedding <=> %(v)s::vector) AS cosine
FROM memory_episodic
WHERE expires_at > now() AND (%(product)s::text IS NULL OR product = %(product)s)
  AND (%(exclude)s::text IS NULL OR case_id <> %(exclude)s)
ORDER BY embedding <=> %(v)s::vector
LIMIT %(limit)s
"""

_INSERT_EPISODIC = """
INSERT INTO memory_episodic
  (case_id, customer_id, product, issue, summary, outcome, embedding, expires_at)
VALUES (%(case_id)s, %(customer_id)s, %(product)s, %(issue)s, %(summary)s, %(outcome)s,
        %(v)s::vector, now() + %(ttl)s)
ON CONFLICT (case_id) DO UPDATE SET
  summary = EXCLUDED.summary, outcome = EXCLUDED.outcome, embedding = EXCLUDED.embedding,
  product = EXCLUDED.product, issue = EXCLUDED.issue, expires_at = EXCLUDED.expires_at
"""

_PRELOAD_FACTS = """
UPDATE memory_semantic SET last_used_at = now(), expires_at = now() + %(ttl)s
WHERE id IN (
  SELECT id FROM memory_semantic
  WHERE analyst_id = %(analyst)s AND support_count >= %(min_support)s AND expires_at > now()
  ORDER BY support_count DESC, last_used_at DESC, id
  LIMIT %(limit)s
)
RETURNING id, kind, fact, support_count
"""


def vector_literal(v: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def embed_passage(text: str) -> list[float]:
    return embed_passages([text])[0]


@dataclass(frozen=True)
class Fact:
    id: int
    kind: str
    fact: str
    support_count: int


class PgVectorMemoryService(BaseMemoryService):
    def __init__(
        self,
        pool: AsyncConnectionPool[Any],
        *,
        query_embedder: Embed = embed_query,
        passage_embedder: Embed = embed_passage,
    ) -> None:
        self.pool = pool
        self.embed_query = query_embedder
        self.embed_passage = passage_embedder

    @classmethod
    def from_settings(cls) -> PgVectorMemoryService:
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            psycopg_dsn(get_settings().database_url), min_size=1, max_size=4, open=False
        )
        return cls(pool)

    async def _pool(self) -> AsyncConnectionPool[Any]:
        if self.pool.closed:
            await self.pool.open(wait=True, timeout=10)
        return self.pool

    async def close(self) -> None:
        await self.pool.close()

    # ---- ADK interface ---------------------------------------------------------------------

    async def add_session_to_memory(self, session: Session) -> None:
        """No-op by design: memory is written only after an analyst decision (memory.writer)."""
        return None

    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        ranked = await self.search_episodic(query, product=None)
        return SearchMemoryResponse(
            memories=[
                MemoryEntry(
                    id=r.candidate.case_id,
                    content=types.Content(
                        role="user", parts=[types.Part(text=r.candidate.summary)]
                    ),
                    custom_metadata={
                        "case_id": r.candidate.case_id,
                        "outcome": r.candidate.outcome,
                    },
                    timestamp=r.candidate.created_at.isoformat(),
                )
                for r in ranked
            ]
        )

    # ---- Episodic --------------------------------------------------------------------------

    async def search_episodic(
        self,
        query: str,
        product: str | None,
        *,
        exclude_case_id: str | None = None,
        top_k: int = TOP_K,
    ) -> list[Ranked]:
        params = {
            "v": vector_literal(self.embed_query(query)),
            "product": product,
            "exclude": exclude_case_id,
            "limit": CANDIDATES,
        }
        pool = await self._pool()
        async with pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(_SEARCH_EPISODIC, params)
            rows = await cur.fetchall()
        candidates = [
            Candidate(r["case_id"], r["summary"], r["outcome"], float(r["cosine"]), r["created_at"])
            for r in rows
        ]
        return rank(candidates, datetime.now(UTC), top_k=top_k)

    async def insert_episodic(
        self,
        conn: AsyncConnection[Any],
        *,
        case_id: str,
        customer_id: str | None,
        product: str,
        issue: str,
        summary: str,
        outcome: str,
    ) -> None:
        """Insert (or refresh) the case's episodic row inside the caller's transaction."""
        await conn.execute(
            _INSERT_EPISODIC,
            {
                "case_id": case_id,
                "customer_id": customer_id,
                "product": product,
                "issue": issue,
                "summary": summary,
                "outcome": outcome,
                "v": vector_literal(self.embed_passage(summary)),
                "ttl": EPISODIC_TTL,
            },
        )

    # ---- Semantic --------------------------------------------------------------------------

    async def preload_facts(self, analyst_id: str) -> list[Fact]:
        """Top facts for the drafter; using them extends their life by 90 days."""
        pool = await self._pool()
        async with pool.connection() as conn:
            cur = await conn.cursor(row_factory=dict_row).execute(
                _PRELOAD_FACTS,
                {
                    "analyst": analyst_id,
                    "min_support": PRELOAD_MIN_SUPPORT,
                    "limit": PRELOAD_FACTS,
                    "ttl": SEMANTIC_TTL,
                },
            )
            rows = await cur.fetchall()
        facts = [Fact(r["id"], r["kind"], r["fact"], r["support_count"]) for r in rows]
        return sorted(facts, key=lambda f: (-f.support_count, f.id))
