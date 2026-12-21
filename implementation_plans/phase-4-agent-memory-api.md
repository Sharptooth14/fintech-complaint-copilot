# Phase 4: Agent, memory and API

**Goal:** a complaint posted to the API runs through redact → triage → investigate → draft,
comes back as a cited draft in `pending_review`, and, only after an analyst approves or edits it,
lands in long-term memory. Every model call, tool call and decision is audited. Triage runs on
Gemini in this phase; Phase 6 swaps in the local model by env var.

**Depends on:** Phase 2 (MCP server), Phase 1 (DB, memory tables). Phase 3's engine choice is
not needed yet.
**Effort:** 14–16 h.

## Design

### Module layout

```text
src/copilot/
├── agent.py          # root_agent = SequentialAgent([redactor, triage, investigator, drafter])
├── redactor.py       # RedactorAgent(BaseAgent): regex PII masking, pii_map in state
├── pii.py            # PII patterns shared by the redactor and the before_model guard
├── triage.py         # LlmAgent(output_schema=TriageResult), retry and fallback wrapper
├── investigator.py   # LlmAgent + MCPToolset + load_memory; tool-call limit
├── drafter.py        # LlmAgent; post-checks (citations, refund cap)
├── postchecks.py     # deterministic rule checks on Draft against Findings
├── callbacks.py      # before_model PII guard, before_tool audit, after_agent metrics
├── prompts.py        # loads prompts/*.md (later: the MLflow prompt registry, Phase 7)
├── models.py         # model factory from env: Gemini or LiteLlm(openai/..., api_base)
└── schemas.py        # TriageResult, Findings, Draft, Citation
src/memory/
├── service.py        # PgVectorMemoryService(BaseMemoryService)
├── ranking.py        # pure scoring functions (unit tested)
├── writer.py         # summary and fact extraction on approval (Gemini Flash-Lite)
└── expiry.py         # expire() and erase_customer()
src/api/
├── main.py           # FastAPI app and routes
├── runner.py         # ADK Runner wiring (session + memory services), case execution with timeout
└── deps.py           # analyst id header, DB session, settings
```

### Schemas (`schemas.py`)

- `TriageResult`: `product` (six-value enum), `sub_product` (str), `issue` (str; enum of the top 25
  and `other` after Phase 6 builds the label map), `urgency` (`low|medium|high`),
  `regulation_hint` (`reg_e|reg_z|fcra|fdcpa|none`), `customer_id` (`CUST-\d{6}` or null).
- `Findings`: `policy_chunks: list[{chunk_id, doc_title, section, quote}]`,
  `transactions: list[{txn_id, ts, amount_usd, status, description}]`,
  `similar_cases: list[{case_id, outcome}]`, `assessment: str` (one paragraph),
  `disputed_amount_usd: Decimal | None`.
- `Draft`: `resolution_note: str`, `customer_reply: str`, `outcome` (`refund_full |
  refund_partial | denied | escalated`), `refund_amount_usd: Decimal`, `citations: list[str]`
  (chunk ids and txn ids), `next_steps: list[str]`.

### Redactor and PII

- Patterns (`pii.py`): SSN (`\d{3}-\d{2}-\d{4}`), card numbers (13–19 digits with spaces or dashes,
  Luhn-checked), routing numbers (9 digits with an ABA checksum), bank account numbers (8–17
  digits near "account"), phone (US formats), email, street address (number + street suffix).
- Placeholders `<SSN_1>`, `<CARD_1>`, `<ACCOUNT_1>`, `<PHONE_1>`, `<EMAIL_1>`, `<ADDRESS_1>`.
  The same value always gets the same placeholder within a case.
- `CUST-######` and `TXN-##########` never match any pattern (unit test over generated ids).
- CFPB narratives already contain `XXXX` masks; leave them as they are.
- State: `complaint_redacted`, `pii_map` (never placed in any prompt; `before_model` guard checks).

### Models (`models.py`)

- `GEMINI_MODEL` for the investigator and drafter (ADK native Gemini via `GOOGLE_API_KEY`).
- `TRIAGE_MODEL` / `TRIAGE_API_BASE`: if `TRIAGE_MODEL` starts with `gemini/`, use Gemini (Flash-Lite);
  otherwise use `LiteLlm(model=TRIAGE_MODEL, api_base=TRIAGE_API_BASE, api_key="not-needed")`.
- Triage: `temperature=0`, `max_output_tokens=120`; JSON validated by Pydantic; one retry with
  the validation error appended; then fall back to Gemini (`MLFLOW_GATEWAY_URL` route once
  Phase 7 exists, direct Gemini until then).

### Investigator

- Instruction: given `triage` and `complaint_redacted` (wrapped in
  `<complaint untrusted="true">…</complaint>`), must call `search_policies` at least once
  (with `product` from triage), must call `query_transactions` when `customer_id` exists and must
  not when it doesn't, may call `load_memory` once. Output `Findings` (via `output_schema` or a
  final JSON step, depending on what ADK allows alongside tools).
- Limits: at most 6 tool calls (counted in `before_tool_callback`; the 7th returns an error);
  `tool_filter=["search_policies", "query_transactions"]`.
- Case id goes to the MCP server via a header or arg injection (decided in P4.1, see Phase 2 design).

### Drafter and post-checks

- Instruction includes the analyst's top 5 semantic facts (support ≥ 2), IP-13 communication rules,
  and requires every factual claim to cite a `chunk_id` or `txn_id`.
- `postchecks.py` (deterministic, runs after the drafter):
  1. Every citation exists in this case's `Findings` (unresolved citation → fail).
  2. `refund_amount_usd` ≤ the matching transaction amount plus related fees found in `Findings`;
     0 if there are no transactions.
  3. No PII placeholders or raw PII patterns in `customer_reply`.
  4. Refund > $500 → `requires_senior_approval=true` flag on the case (IP-02).
- Failed checks: one regeneration with the failures listed; if it still fails, the case is
  stored as `pending_review` with `postcheck_failures` visible to the analyst (never silently dropped).

### Callbacks (`callbacks.py`)

| Callback | Agents | Behaviour |
| --- | --- | --- |
| `before_model_callback` | triage, investigator, drafter | Scan the outgoing request for PII patterns; if any match, block the request and record `pii_blocked` in the audit log |
| `before_tool_callback` | investigator | Enforce the tool-call limit; inject the case id; write an `audit_log` row (`actor=investigator`, `action=tool_call`) |
| `after_agent_callback` | all | Record latency and token counts per step in state (`metrics`) and the audit log (traces come in Phase 7) |

### Memory service (`src/memory/`)

- `PgVectorMemoryService(BaseMemoryService)`: implement the ADK add-session and search methods
  (exact signatures checked against the installed version in P4.1).
- `search_memory` (episodic; backs `load_memory`): embed the query (bge), filter the same `product`
  and `expires_at > now()`, take the top 20 by cosine, re-rank by
  `0.7·cosine + 0.2·recency + 0.1·outcome_weight`, return the top 3 as `{case_id, summary,
  outcome}`. Recency = `exp(-age_days/180)`. Outcome weights: refund_full 1.0, refund_partial 0.8,
  escalated 0.6, denied 0.5 (tunable; in `ranking.py`).
- Write path on approve/edit (in `writer.py`, called by the decision endpoint, not by the agent):
  1. Gemini Flash-Lite summary of at most 120 words from the redacted complaint, triage and final text.
  2. Embed and insert into `memory_episodic` (`expires_at = now() + 365 days`).
  3. If edited: compare draft and final text, extract 0–2 candidate facts (`kind`, `fact`).
  4. Per fact: cosine > 0.92 with an existing fact of the same analyst → `support_count += 1`,
     append the case; otherwise insert (`expires_at = now() + 90 days`).
- Semantic preload: at session start, the analyst's top 5 facts with `support_count ≥ 2`, not
  expired; update `last_used_at` and push `expires_at` out by 90 days.
- `expiry.py`: `expire()` deletes past `expires_at`; `erase_customer(customer_id)` deletes episodic
  rows and logs `action=erasure`. `scripts/expire_memory.py` is a CLI wrapper.

### API (`src/api/main.py`)

| Route | Behaviour |
| --- | --- |
| `POST /cases` | Body `{complaint, customer_id?}`; header `X-Analyst-Id`. Creates the case (`processing`) and an ADK session (session id = case id, user id = analyst id), runs the agent with a 60 s timeout, stores triage and draft, sets `pending_review` (or `failed` with a reason). Returns case id, status, triage, draft and post-check results |
| `GET /cases/{id}` | Current state |
| `POST /cases/{id}/decision` | `{decision: approve|edit|reject, final_text?}`; header `X-Analyst-Id`. Sets status, `decided_by`, `decided_at`; on approve/edit calls the memory writer; audited |
| `GET /cases/{id}/audit` | Full `audit_log` history for the case |
| `DELETE /customers/{id}/memory` | Erasure; audited |
| `GET /health` | DB, MCP server, model endpoint reachability |

- Sessions: ADK `DatabaseSessionService` on the same Postgres (async driver if required).
- Concurrency: one case at a time through the triage model (an asyncio lock), as in the spec's
  serving contract.
- Dockerfile `infra/api/Dockerfile`; compose service `api` on port 8000.

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P4.1 | Pin `google-adk` (+ `litellm`, `fastapi`, `uvicorn`, `asyncpg` if needed). Spike: check `MCPToolset`/`StreamableHTTPConnectionParams` imports, header support, `BaseMemoryService` method signatures, `DatabaseSessionService` URL format, whether `output_schema` works with tools | Findings written in `docs/adk_notes.md`; case-id approach decided |
| P4.2 | Confirm Gemini model ids and free-tier limits with the user's key (`client.models.list()`) | `.env.example` and ADR updated if needed |
| P4.3 | `schemas.py` | Unit tests for validation edge cases |
| P4.4 | `pii.py` + `redactor.py` | Unit tests: each PII type masked; stable placeholders; no false positives on `CUST-`/`TXN-` ids or dollar amounts |
| P4.5 | `models.py` model factory | Switching `TRIAGE_MODEL` changes the backend with no code change (unit test) |
| P4.6 | Prompts `prompts/triage.md`, `investigator.md`, `drafter.md` (untrusted-content wrapping, citation rules) | Reviewed; committed |
| P4.7 | `triage.py` with retry and fallback | Unit test with a fake model returning bad then good JSON |
| P4.8 | `investigator.py` with MCPToolset, `load_memory`, tool limit | Calls the right tools for the planted scenarios (manual run) |
| P4.9 | `drafter.py` + `postchecks.py` | Unit tests for every post-check rule |
| P4.10 | `callbacks.py` | Unit tests: PII guard blocks; tool limit enforced; audit row written |
| P4.11 | `agent.py` root `SequentialAgent`; runs in `adk web src` | A planted scenario runs end to end in the dev UI |
| P4.12 | `src/memory/ranking.py` | Unit tests for the scoring formula and ordering |
| P4.13 | `src/memory/service.py` (search + add) | Integration test against pgvector |
| P4.14 | `src/memory/writer.py` (summary, facts, merge > 0.92) | Unit test with a fake LLM; one edit never creates a fact used in prompts |
| P4.15 | `src/memory/expiry.py` + `scripts/expire_memory.py` | Expired rows never returned; erasure removes all rows for the customer |
| P4.16 | `src/api/` routes, runner wiring, 60 s timeout, analyst header | Integration test: POST case → pending_review → approve → memory row; reject → no memory row |
| P4.17 | `infra/api/Dockerfile`, compose service `api` | `docker compose up -d api` healthy; RAM measured |
| P4.18 | Latency measurement for 5 planted scenarios (Gemini triage) | Numbers in `progress.md` notes |

## Risks

| Risk | Mitigation |
| --- | --- |
| ADK APIs differ from the spec (imports, memory interface, eval flags) | P4.1 spike first; pin the version; notes in `docs/adk_notes.md` |
| `output_schema` cannot be combined with tools in an ADK `LlmAgent` | Investigator writes JSON in its final message, parsed and validated by an `after_agent_callback` |
| Gemini free-tier limits during development | Use Flash-Lite where possible; cache responses in dev; keep manual runs few |
| Prompt injection in complaints | Untrusted wrapping; tool allowlist; deterministic post-checks (tested properly in Phase 5) |

## Gate

- One planted case of each scenario runs end to end on Gemini through the API.
- Approve/edit writes memory; a rejected case leaves no memory row (integration test).
