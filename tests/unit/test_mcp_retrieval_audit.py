from types import SimpleNamespace

import httpx
import numpy as np
import psycopg
import pytest
from psycopg_pool import PoolTimeout
from qdrant_client.http.exceptions import ResponseHandlingException

from mcp_server import retrieval
from mcp_server.audit import ACTOR, AuditLogger, build_detail, sanitize_args
from mcp_server.errors import ErrorCode, ToolError
from mcp_server.retrieval import (
    HybridRetriever,
    RetrieverConfig,
    build_filter,
    rank_points,
    rrf_fuse,
    truncate,
)

# --- retrieval ---------------------------------------------------------------------------------


def test_truncate():
    assert truncate("short") == "short"
    cut = truncate("y" * 1300)
    assert len(cut) == 1200 and cut.endswith("…")


def test_build_filter():
    assert build_filter(None, None) is None
    flt = build_filter("credit_card", "cfpb_reg")
    assert [c.key for c in flt.must] == ["product", "source"]
    assert flt.must[0].match.value == "credit_card"


class FakeQdrant:
    """Returns one response per request; `lists` holds the points for each request in order."""

    def __init__(self, lists=None, error=None):
        self.lists = lists or [[]]
        self.error = error
        self.calls = []

    async def query_batch_points(self, collection, requests):
        self.calls.append((collection, requests))
        if self.error:
            raise self.error
        return [
            SimpleNamespace(points=self.lists[i % len(self.lists)]) for i in range(len(requests))
        ]


def point(chunk_id, score=0.5, text="Reg E requires..."):
    payload = {
        "chunk_id": chunk_id,
        "doc_title": "Reg E",
        "section": "§1005.11",
        "text": text,
        "source_url": "https://www.ecfr.gov/x",
    }
    return SimpleNamespace(payload=payload, score=score)


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_query", lambda q: [0.1] * 384)
    sparse = SimpleNamespace(indices=np.array([1, 2]), values=np.array([0.5, 0.5]))
    monkeypatch.setattr(retrieval, "sparse_query", lambda q: sparse)


def test_rank_points_breaks_ties_by_chunk_id():
    ranked = rank_points([point("b", 0.5), point("a", 0.5), point("c", 0.9)])
    assert [r.chunk_id for r in ranked] == ["c", "a", "b"]


def test_rrf_fuse_scores_and_deterministic_ties():
    dense = rank_points([point("a", 0.9), point("b", 0.8)])
    sparse = rank_points([point("b", 7.0), point("a", 6.0), point("c", 1.0)])
    fused = rrf_fuse([dense, sparse], k=2)
    # a: 1/3 + 1/4, b: 1/4 + 1/3 -> tie, broken by chunk_id; c: 1/5
    assert [f.chunk_id for f in fused] == ["a", "b", "c"]
    assert fused[0].score == pytest.approx(1 / 3 + 1 / 4)
    assert fused[2].score == pytest.approx(1 / 5)
    # Same input in a different order gives the same output.
    assert rrf_fuse([sparse, dense], k=2) == fused


@pytest.mark.anyio
async def test_hybrid_batches_two_requests_and_fuses():
    client = FakeQdrant([[point("a", 0.9), point("b", 0.8), point("c", 0.7)]])
    retriever = HybridRetriever(client, RetrieverConfig(prefetch_limit=20))
    hits = await retriever.search("late fee", top_k=2, product="credit_card")
    assert [h.chunk_id for h in hits] == ["a", "b"]  # never more than top_k
    _, requests = client.calls[0]
    assert [r.using for r in requests] == ["dense", "sparse"]
    assert all(r.limit == 20 and r.filter is not None for r in requests)
    assert hits[0].score == pytest.approx(2 / 3, abs=1e-6)  # rank 1 in both lists, k=2


@pytest.mark.anyio
async def test_limit_never_below_top_k():
    client = FakeQdrant()
    await HybridRetriever(client, RetrieverConfig(prefetch_limit=3)).search("abc", top_k=8)
    assert all(r.limit == 8 for r in client.calls[0][1])


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["dense", "sparse"])
async def test_single_modes(mode):
    client = FakeQdrant([[point("a", 0.2), point("b", 0.9)]])
    hits = await HybridRetriever(client, RetrieverConfig(mode=mode)).search("q?", source="cfpb_reg")
    _, requests = client.calls[0]
    assert [r.using for r in requests] == [mode]
    assert requests[0].filter.must[0].key == "source"
    assert [h.chunk_id for h in hits] == ["b", "a"]  # raw scores, best first


@pytest.mark.anyio
async def test_hit_text_is_truncated():
    hits = await HybridRetriever(FakeQdrant([[point("a", text="z" * 2000)]])).search("abc")
    assert len(hits[0].text) == 1200


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (httpx.ReadTimeout("slow"), ErrorCode.TIMEOUT),
        (ResponseHandlingException(httpx.ConnectTimeout("slow")), ErrorCode.TIMEOUT),
        (ResponseHandlingException(httpx.ConnectError("refused")), ErrorCode.BACKEND_UNAVAILABLE),
        (httpx.ConnectError("refused"), ErrorCode.BACKEND_UNAVAILABLE),
    ],
)
async def test_qdrant_errors_are_mapped(error, code):
    with pytest.raises(ToolError) as info:
        await HybridRetriever(FakeQdrant(error=error)).search("abc")
    assert info.value.code is code


# --- audit -------------------------------------------------------------------------------------


def test_sanitize_args_drops_case_id_and_clips():
    args = {"query": "a\x00b" + "x" * 900, "case_id": "C1", "top_k": 3, "weird": [1, 2]}
    out = sanitize_args(args)
    assert "case_id" not in out
    assert "\x00" not in out["query"] and len(out["query"]) == 501
    assert out["top_k"] == 3 and out["weird"] == "[1, 2]"


def test_build_detail_shape():
    detail = build_detail(
        "search_policies", {"query": "q"}, row_count=3, latency_ms=12, error_code=None
    )
    assert detail == {
        "tool": "search_policies",
        "args": {"query": "q"},
        "row_count": 3,
        "latency_ms": 12,
        "error_code": None,
    }


class AuditPool:
    def __init__(self, error=None):
        self.error = error
        self.rows = []

    def connection(self, timeout=None):
        pool = self

        class _Conn:
            async def execute(self, sql, params):
                pool.rows.append(params)

        class _Ctx:
            async def __aenter__(self):
                if pool.error:
                    raise pool.error
                return _Conn()

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


@pytest.mark.anyio
async def test_audit_record_writes_one_row():
    pool = AuditPool()
    await AuditLogger(pool).record("CASE-1", {"tool": "x"})
    assert len(pool.rows) == 1
    assert pool.rows[0]["case_id"] == "CASE-1" and pool.rows[0]["actor"] == ACTOR


@pytest.mark.anyio
@pytest.mark.parametrize("error", [PoolTimeout("t"), psycopg.OperationalError("down")])
async def test_audit_fails_closed(error):
    with pytest.raises(ToolError) as info:
        await AuditLogger(AuditPool(error)).record(None, {})
    assert info.value.code is ErrorCode.AUDIT_UNAVAILABLE
