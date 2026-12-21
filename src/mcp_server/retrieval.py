"""Hybrid policy retrieval over the Qdrant ``policies`` collection.

Dense (bge-small, with the query instruction) and BM25 retrievers share one payload filter;
their ranked lists are fused here with Reciprocal Rank Fusion (deterministic tie-breaks).
``dense`` and ``sparse`` modes exist for the P2.15 experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import anyio
import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from common.embeddings import dense_model, embed_query, sparse_model, sparse_query
from mcp_server.errors import ErrorCode, ToolError
from mcp_server.schemas import MAX_TEXT_CHARS, PolicyHit

COLLECTION = "policies"
Mode = Literal["hybrid", "dense", "sparse"]


def truncate(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    """Safety net: chunking already keeps text under the cap."""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def build_filter(product: str | None, source: str | None) -> models.Filter | None:
    must: list[models.Condition] = []
    if product:
        # `product` is a keyword array; MatchValue matches if any element equals it.
        must.append(models.FieldCondition(key="product", match=models.MatchValue(value=product)))
    if source:
        must.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
    return models.Filter(must=must) if must else None


@dataclass(frozen=True)
class RetrieverConfig:
    mode: Mode = "hybrid"
    prefetch_limit: int = 30
    collection: str = COLLECTION
    rrf_k: int = 2


@dataclass(frozen=True)
class Ranked:
    """A point reduced to what fusion and output need."""

    chunk_id: str
    score: float
    payload: dict[str, Any]


def rank_points(points: list[Any]) -> list[Ranked]:
    """Order by score, then chunk_id, so equal scores always come back in the same order."""
    ranked = [
        Ranked(str((p.payload or {}).get("chunk_id", "")), float(p.score), p.payload or {})
        for p in points
    ]
    return sorted(ranked, key=lambda r: (-r.score, r.chunk_id))


def rrf_fuse(lists: list[list[Ranked]], k: int) -> list[Ranked]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank), rank starting at 1.

    Done here rather than in Qdrant because Qdrant's server-side RRF (k=2) produces many exact
    ties that it returns in arbitrary order, so identical calls ranked differently. Ties are
    broken by chunk_id, so the result is deterministic.
    """
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for ranked in lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            payloads.setdefault(item.chunk_id, item.payload)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [Ranked(cid, scores[cid], payloads[cid]) for cid in order]


class HybridRetriever:
    def __init__(self, client: AsyncQdrantClient, config: RetrieverConfig | None = None) -> None:
        self.client = client
        self.config = config or RetrieverConfig()

    @staticmethod
    def load_models() -> None:
        """Load both embedding models and run them once, so the first tool call is not slow."""
        dense_model()
        sparse_model()
        embed_query("warm-up")
        sparse_query("warm-up")

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        product: str | None = None,
        source: str | None = None,
    ) -> list[PolicyHit]:
        cfg = self.config
        flt = build_filter(product, source)
        requests = []
        if cfg.mode in ("hybrid", "dense"):
            dense = await anyio.to_thread.run_sync(embed_query, query)
            requests.append(self._request(dense, "dense", flt, top_k))
        if cfg.mode in ("hybrid", "sparse"):
            emb = await anyio.to_thread.run_sync(sparse_query, query)
            sparse = models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())
            requests.append(self._request(sparse, "sparse", flt, top_k))

        try:
            # One HTTP round trip for both retrievers.
            responses = await self.client.query_batch_points(cfg.collection, requests=requests)
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ToolError(ErrorCode.TIMEOUT, "policy search timed out") from exc
        except ResponseHandlingException as exc:
            if isinstance(exc.source, httpx.TimeoutException):
                raise ToolError(ErrorCode.TIMEOUT, "policy search timed out") from exc
            raise ToolError(ErrorCode.BACKEND_UNAVAILABLE, "policy index unavailable") from exc
        except (UnexpectedResponse, httpx.HTTPError, OSError) as exc:
            raise ToolError(ErrorCode.BACKEND_UNAVAILABLE, "policy index unavailable") from exc

        lists = [rank_points(r.points) for r in responses]
        results = rrf_fuse(lists, cfg.rrf_k) if cfg.mode == "hybrid" else lists[0]
        return [self._hit(r) for r in results[:top_k]]

    def _request(
        self, vector: Any, using: str, flt: models.Filter | None, top_k: int
    ) -> models.QueryRequest:
        return models.QueryRequest(
            query=vector,
            using=using,
            filter=flt,
            limit=max(self.config.prefetch_limit, top_k),
            with_payload=True,
        )

    @staticmethod
    def _hit(item: Ranked) -> PolicyHit:
        p = item.payload
        return PolicyHit(
            chunk_id=item.chunk_id,
            doc_title=str(p.get("doc_title", "")),
            section=str(p.get("section", "")),
            text=truncate(str(p.get("text", ""))),
            score=round(item.score, 6),
            source_url=str(p.get("source_url", "")),
        )
