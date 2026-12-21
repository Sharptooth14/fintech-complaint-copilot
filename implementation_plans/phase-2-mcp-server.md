# Phase 2: MCP server

**Goal:** one Python MCP server, `copilot-tools`, exposing exactly two tools over streamable HTTP
on port 8765, with every safety rule enforced in the server: least-privilege DB access, named
queries only, caps, timeouts, structured errors and an audit row per call. Plus a hand-labelled
retrieval eval set with a recorded Recall@5 and MRR baseline.

**Depends on:** Phase 1 (views, roles, Qdrant collection, chunk manifest).
**Effort:** 10–12 h.

## Design

### Module layout

```text
src/mcp_server/
├── server.py      # FastMCP app, tool registration, /health, startup warm-up
├── schemas.py     # Pydantic input/output models for both tools (source of the JSON schemas)
├── retrieval.py   # HybridRetriever: Qdrant dense + BM25 prefetch, RRF fusion, filters
├── queries.py     # NAMED_QUERIES registry, parameter validation, row shaping
├── audit.py       # AuditLogger on the copilot_audit connection
└── errors.py      # ErrorCode enum and ToolError -> {error_code, message}
```

### Tool 1: `search_policies`

| Input | Rule |
| --- | --- |
| `query` | string, 3–500 chars after strip |
| `product` | optional; one of the six products |
| `source` | optional; `cfpb_reg` or `internal_policy` |
| `top_k` | integer 1–10, default 5 |
| `case_id` | optional; set by the agent callback, not the model (see "Case id" below) |

- Retrieval: dense prefetch (`embed_query` with the bge query instruction, limit 30) plus BM25
  prefetch (limit 30), both with the same payload filter; `FusionQuery(RRF)`; `limit=top_k`.
- Output per result: `chunk_id`, `doc_title`, `section`, `text` (at most 1,200 chars; already
  guaranteed by chunking, truncated again as a safety net), `score` (RRF score), `source_url`.
- Embedding models load once at startup (warm-up query), so the first call is not slow.

### Tool 2: `query_transactions`

| Input | Rule |
| --- | --- |
| `query_name` | enum: `recent_transactions`, `transaction_by_id`, `disputes_for_customer`, `customer_profile` |
| `customer_id` | required except for `transaction_by_id`; must match `^CUST-\d{6}$` |
| `txn_id` | required for `transaction_by_id`; must match `^TXN-[0-9A-F]{10}$` |
| `days` | integer 1–180, default 30 |
| `limit` | integer 1–50, default 20 |
| `case_id` | optional, as above |

Named queries (parameterized with psycopg `%(name)s`; no string interpolation of values, ever):

| Query | SQL (over views) |
| --- | --- |
| `recent_transactions` | `v_transactions WHERE customer_id = %(customer_id)s AND ts > %(as_of)s - make_interval(days => %(days)s) AND ts <= %(as_of)s ORDER BY ts DESC LIMIT %(limit)s` |
| `transaction_by_id` | the transaction plus any rows whose `related_txn_id` is that id (so a reversal is visible); `customer_id` optional; if given, it must match |
| `disputes_for_customer` | `v_disputes WHERE customer_id = %(customer_id)s ORDER BY opened_at DESC LIMIT %(limit)s` |
| `customer_profile` | `v_customer_profile` row plus that customer's accounts (`product`, `account_last4`, `status`) |

- `as_of` = `DATA_AS_OF` from settings (ADR 0001 §6.8).
- Output: `query_name`, `row_count`, `rows`. Decimals become strings, timestamps ISO 8601, and
  text fields are capped at 1,200 chars. Rows contain only view columns (no names; account last 4 only).
- Connection: a small psycopg pool as `copilot_ro`; the role enforces the 2 s timeout and read-only mode.

### Errors

`{error_code, message}` returned as a tool result with `isError: true`, so the agent can recover:

| Code | When |
| --- | --- |
| `INVALID_ARGUMENT` | Schema or range violation (for example `top_k=50`, a malformed id) |
| `MISSING_PARAMETER` | `customer_id` or `txn_id` missing for the chosen query |
| `UNKNOWN_QUERY` | `query_name` not in the registry |
| `NOT_FOUND` | `transaction_by_id` or `customer_profile` with no row |
| `TIMEOUT` | Statement timeout or Qdrant timeout |
| `BACKEND_UNAVAILABLE` | DB or Qdrant connection failure |
| `AUDIT_UNAVAILABLE` | Audit insert failed. Fail closed: no data is returned without an audit row |

### Audit

One `audit_log` row per call, success or error: `actor='mcp:copilot-tools'`,
`action='tool_call'`, `case_id`, and `detail` = `{tool, args (without case_id), row_count,
latency_ms, error_code}`. It is written through the separate `copilot_audit` connection.

### Case id

The model must not control which case a call is billed to. Preferred: ADK `MCPToolset` sends an
`X-Case-Id` HTTP header per session (check whether the installed ADK supports a header provider).
Fallback: the investigator's `before_tool_callback` injects `case_id` into the tool args. The
server accepts both and prefers the header. This is decided in P4.1.

### Deployment

- `infra/mcp/Dockerfile`: `python:3.12-slim` + `uv sync --frozen --no-dev`, runs
  `python -m mcp_server.server`; fastembed cache on a named volume.
- Compose service `mcp` on port 8765, with `MCP_DATABASE_URL`, `AUDIT_DATABASE_URL` and
  `QDRANT_URL` pointing at the compose services; depends on postgres and qdrant being healthy.
- Health: `GET /health` checks the DB and Qdrant.

### Retrieval eval set

- `eval/retrieval/queries.jsonl`: 60 lines of
  `{"qid", "query", "product"?, "source"?, "relevant": [chunk_id, ...], "style": "complaint"|"analyst"}`.
- Mix: about 8 per product (48) plus 12 cross-cutting (escalation, communication, refund authority,
  record keeping). About 25 written as customer complaint text and 35 as analyst questions.
- Labelling: Claude drafts each query and picks the relevant chunks by reading the chunk text (not by
  running the retriever, to avoid bias); 1–3 relevant chunks per query; the user reviews.
- Labels refer to chunk ids pinned in `corpus/chunk_manifest.jsonl`. If the corpus changes, the
  manifest check fails first.

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P2.1 | Add deps: `mcp` (official SDK), `psycopg-pool`, `jsonschema` (tests) | Locked in `uv.lock` |
| P2.2 | `schemas.py`: input/output models for both tools with the limits above | JSON schemas match the spec contract; unit tested |
| P2.3 | `errors.py`: `ErrorCode`, `ToolError`, conversion to an MCP error result | Every code reachable in tests |
| P2.4 | `retrieval.py`: `HybridRetriever` with filters, RRF, truncation, warm-up | Returns ≤ `top_k`; filters honoured; dense-only and sparse-only modes for experiments |
| P2.5 | `queries.py`: registry of the four named queries, validation, row shaping | No value is ever interpolated into SQL (asserted by a unit test on the templates) |
| P2.6 | `audit.py`: `AuditLogger` (fail closed) | One row per call, including errors |
| P2.7 | `server.py`: FastMCP, streamable HTTP on `0.0.0.0:8765/mcp`, `/health`, case-id header/arg handling | MCP Inspector lists exactly two tools and calls both |
| P2.8 | `infra/mcp/Dockerfile` and compose service `mcp` | `docker compose up -d mcp` healthy; RAM measured and added to `docs/environment.md` |
| P2.9 | Unit tests: validation, error mapping, SQL templates, row shaping, truncation | Pass; coverage of `src/mcp_server` ≥ 80% |
| P2.10 | Contract tests (`tests/contract/`): real MCP client (`streamablehttp_client` + `ClientSession`) against a server started by a pytest fixture; validate every response against the output schemas | All pass against the fixture seed |
| P2.11 | Negative tests: missing `customer_id`, unknown `query_name`, `top_k=50`, `days=0`, malformed ids, a SQL string as `query` and as `customer_id`, an empty query | Each returns the expected `error_code`; DB state unchanged |
| P2.12 | Audit tests: a call writes exactly one row with the right `case_id` and `row_count` | Pass |
| P2.13 | Draft 60 retrieval eval queries | File committed; user review requested |
| P2.14 | `scripts/eval_retrieval.py`: Recall@5, MRR@10, per-product breakdown, JSON report, MLflow `retrieval-eval` run (params: mode, prefetch limit, filters; tags: git SHA, manifest hash) | Runs locally and in CI |
| P2.15 | Retrieval experiments: dense vs BM25 vs hybrid; prefetch 20/30/50; with and without the product filter; with and without the title prefix | Results table in `docs/retrieval.md`; best configuration chosen |
| P2.16 | CI: turn `integration` into `contract` (adds MCP contract and negative tests) and add a `retrieval-eval` job with thresholds | Green on GitHub |
| P2.17 | ADR 0002: named queries over text-to-SQL ("least privilege at the tool layer") | Committed |

## Tests summary

| Level | Where | Data |
| --- | --- | --- |
| Unit | `tests/unit/test_mcp_*.py` | Pure functions; no services |
| Contract | `tests/contract/` | Fixture seed + ingested corpus; server in a subprocess |
| Retrieval eval | `scripts/eval_retrieval.py` | 60 labelled queries |

## Risks

| Risk | Mitigation |
| --- | --- |
| MCP SDK API differences (FastMCP streamable HTTP options, structured output) | Pin `mcp`; read the installed SDK's examples before writing `server.py` |
| Embedding model load makes the first call slow | Warm up at startup; health endpoint reports ready only after warm-up |
| Recall below target | Tune the experiments in P2.15; consider a cross-encoder reranker (bge-reranker-base on CPU) only if still short |
| Eval labels biased toward the retriever | Label from chunk text, not retriever output; user review |

## Gate

- All contract and negative tests pass in pytest and through MCP Inspector.
- Retrieval baseline recorded (target Recall@5 ≥ 0.85, MRR ≥ 0.70) and enforced in CI.

## Implementation notes (2026-12-21)

- **SDK is `mcp` 2.x.** `FastMCP` is now `mcp.server.mcpserver.MCPServer`, and the client
  transport is `streamable_http_client` (not `streamablehttp_client`); `mcp.Client` wraps it.
  google-adk 2.17.1 accepts `mcp>=1.24,<3`, so the pin is compatible with Phase 4.
- **Validation lives in the server, not the SDK.** `CopilotToolsServer` overrides `list_tools`
  and `call_tool`, so the advertised schemas are exactly `schemas.py` and every rejected call
  gets our `error_code` and an audit row.
- **Fusion moved client-side.** Qdrant's `FusionQuery(RRF)` returned tied results in arbitrary
  order (27 of 60 eval queries changed order between identical calls). Both retrievers now
  go out in one `query_batch_points` request and are fused in Python with RRF k=2 and
  chunk_id tie-breaks. See `docs/retrieval.md`.
- **Case id:** ADK `McpToolset(header_provider=...)` exists, so the header route is the
  primary one; the `case_id` argument stays as a fallback.

