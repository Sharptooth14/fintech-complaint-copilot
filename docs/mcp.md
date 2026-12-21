# MCP server: copilot-tools

One Python MCP server with exactly two read-only tools, over streamable HTTP.

```bash
docker compose up -d mcp            # or: make mcp (runs on the host)
curl localhost:8765/health          # {"status":"ok","models":true,"postgres":true,"qdrant":true}
npx @modelcontextprotocol/inspector --cli http://localhost:8765/mcp --transport http --method tools/list
```

- Endpoint: `http://<host>:8765/mcp`; `GET /health` returns 200 only after the embedding models
  are warm and Postgres and Qdrant answer (503 otherwise).
- SDK: `mcp` 2.x (`MCPServer`, formerly `FastMCP`). Both protocol eras work: the 2026-07-28
  protocol and the legacy initialize handshake (contract tests run both).
- Host header allow-list (DNS-rebinding protection): `MCP_ALLOWED_HOSTS`, default
  `localhost:*`, `127.0.0.1:*`, `[::1]:*`, `mcp:*`.

## Tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search_policies` | `query` (3–500 chars), `product`?, `source`? (`cfpb_reg` \| `internal_policy`), `top_k` 1–10 (default 5) | `results[]`: `chunk_id`, `doc_title`, `section`, `text` (≤ 1,200 chars), `score`, `source_url` |
| `query_transactions` | `query_name` (4 named queries), `customer_id`, `txn_id`, `days` 1–180 (30), `limit` 1–50 (20) | `query_name`, `row_count`, `rows[]` (amounts as strings, ISO 8601 times) |

Input and output JSON schemas come from `src/mcp_server/schemas.py`. Input schemas are
simplified for function-calling models: no `anyOf`/`null`, no titles.

Errors come back as a tool result with `isError: true` and
`structuredContent = {"error_code", "message"}`. Messages name the field and rule, never the
rejected value.

| `error_code` | When |
| --- | --- |
| `INVALID_ARGUMENT` | Schema or range violation, malformed id or case id, unknown tool |
| `MISSING_PARAMETER` | A required argument, or the id the chosen query needs, is absent |
| `UNKNOWN_QUERY` | `query_name` not one of the four |
| `NOT_FOUND` | `transaction_by_id` / `customer_profile` found nothing (or the customer does not own the transaction) |
| `TIMEOUT` | Postgres statement timeout (2 s) or Qdrant timeout |
| `BACKEND_UNAVAILABLE` | Postgres or Qdrant down, server still warming up, or an unexpected error |
| `AUDIT_UNAVAILABLE` | The audit row could not be written; no data is returned |

## Case id and audit

Each call writes one `audit_log` row: `actor='mcp:copilot-tools'`, `action='tool_call'`, the
case id, and `detail = {tool, args (without case_id), row_count, latency_ms, error_code}`.

The case id comes from the `X-Case-Id` HTTP header (set by the application) or, failing that,
a `case_id` argument. The header wins, so the model cannot re-bill a call to another case.
ADK's `McpToolset(header_provider=...)` sends per-session headers; this was checked against
google-adk 2.17.1, which accepts `mcp>=1.24,<3`.

## Measured (2026-12-21, laptop, container)

| Metric | Value |
| --- | --- |
| Container RSS after warm-up and 60 calls | about 310 MB (limit 768 MB) |
| Image size | 1.18 GB |
| Start to healthy | about 20 s on the first start, including the 65 MB model download into the `model_cache` volume |
| `search_policies` latency, 30 calls | p50 26 ms, p95 30 ms |
| `query_transactions` latency, 30 calls | p50 11 ms, p95 14 ms |
