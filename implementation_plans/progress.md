# Progress tracker

This file is the only place task status is tracked. Task ids and details live in the phase files.
Update it whenever a task changes state: tick the box and add the date (YYYY-MM-DD), commit and a short note.

**Legend:** `[x]` done · `[ ]` not done. Append *(in progress)*, *(blocked: reason)* or *(skipped: reason)* to an open item when it applies.

**Last updated:** 2026-12-29

## Summary

- [x] **Phase 0: Scaffolding** — 10/10 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 1: Data layer and infra** — 16/16 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 2: MCP server** — 17/17 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 3: Serving spike** — 10/10 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 4: Agent, memory and API** — 18/18 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 5: Evals and full CI** — 11/11 tasks · merged to `main` via PR #1 (2026-12-23)
- [ ] **Phase 6: Fine-tune** — 19/20 tasks *(PR #3 merged 2026-12-29; docs on branch `phase-6-docs`)*
- [ ] **Phase 7: LLMOps** — 0/10 tasks
- [ ] **Phase 8: Polish** — 0/10 tasks

**Overall: 101 / 122 tasks done (6 of 9 phases).**

## Current focus

- **Now (2026-12-29):** the fine-tuned model is champion v1 (`models/champion.txt` → `Sharptooth/complaint-triage-qwen3.5-4b-gguf@9b817c4`) and triage runs on it locally: a planted case ran end to end with triage answered by llama-server on the first try (no fallback, 0.96 s, 203 prompt tokens with `triage_ft`).
- **Next:** P6.5 urgency hand-check (user, `make review-urgency`), then add its agreement numbers to `docs/finetune.md`. PR #3 merged; the agent-eval job on the merge push to `main` failed on Gemini 429s (cold cache on `main`, daily quota used up by the PR runs), to be re-run on the next push.
- **Running locally:** `make up`, `make mcp`, `make api`, `make model-server` (serves the champion; downloads it on first use). Local training files under `~/triage-train/` are all pushed; `~/triage-train/merged` and `~/triage-train/gguf/triage-merged-bf16.gguf` (17.5 GB) can be deleted.

## Waiting on the user

- [x] Add `GOOGLE_API_KEY` to the local `.env` — done 2026-12-21
- [x] HF namespace: `Sharptooth` (user decision 2026-12-23); dataset pushed private (P6.8)
- [ ] Hand-check 100 urgency labels: `make review-urgency` (P6.5), after labelling finishes
- [x] Review the 60 retrieval eval queries in `eval/retrieval/queries.jsonl` (P2.13) — approved 2026-12-21
- [x] Review the investigator and drafter prompts (`prompts/investigator.md`, `prompts/drafter.md`) (P4.6) — approved 2026-12-21
- [ ] Review the 15 safety cases and 25 agent eval cases (P5.3, P5.5): `eval/safety/adversarial.jsonl`, `eval/agent/copilot.evalset.json`
- [ ] Add the `GOOGLE_API_KEY` secret in GitHub and enable branch protection on `main` (P5.9)
- [x] ~~Run the Colab notebook on a free T4 (P6.11–P6.14)~~ — run stopped at the free GPU quota (~step 300); training done on the laptop instead (2026-12-28)
- [x] GGUF upload — done 2026-12-29
- [ ] Add an `HF_TOKEN` (read access to the private `Sharptooth` model repo) GitHub secret for the CI `model-regression` job (P6.19)

## Open questions

- [x] **Q1** Gemini model ids and free-tier limits — P4.2: 2.5 Flash/Flash-Lite are 404 for new users; **`gemini-3.5-flash` with a `gemini-3.5-flash-lite` fallback** (user decision), Flash-Lite for bulk and triage. Quotas are not exposed by the API (AI Studio rate-limit page)
- [x] **Q2** Does llama.cpp (and Unsloth GGUF export) support the Qwen3.5 architecture? Exact HF id of the Unsloth 4-bit checkpoint? — P3.2, P6.11 · *llama.cpp: yes (b13565 loads `qwen35`, CPU and CUDA builds; stock GGUFs `unsloth/Qwen3.5-2B-GGUF`, `unsloth/Qwen3.5-4B-GGUF`). Base is now the 4B (ADR 0005). Unsloth: no pre-quantized `bnb-4bit` repo for the 4B; the notebook loads `unsloth/Qwen3.5-4B` @ `3764fa3` with `load_in_4bit=True` via `FastModel` (Qwen3.5 is a multimodal hybrid: 3 of 4 layers linear attention, so LoRA modules are picked by Unsloth flags). GGUF export: done on the laptop with llama.cpp b13565 (`convert_lora_to_gguf.py`, `convert_hf_to_gguf.py`, `llama-quantize` with Unsloth's imatrix) after a streaming merge (`scripts/merge_lora.py`); the merged model loads and serves on b13565*
- [x] **Q3** Magnitude's endpoint URL/port, and whether it accepts a JSON schema or grammar — `http://127.0.0.1:10100/inference/v1`; `response_format` json_schema accepted (CLI 0.3.47, 2026-12-21). Moot: llama.cpp ships
- [ ] **Q4** Does the MLflow AI Gateway support fallback and traffic split, or is an in-app router needed? — P7.4
- [ ] **Q5** Does MLflow have ADK autolog, or does tracing go through OpenTelemetry? — P7.2
- [x] **Q6** ADK details — resolved in P4.1 (`docs/adk_notes.md`): case id via `header_provider`; `output_schema` works with tools (`set_model_response`); `DatabaseSessionService` on `postgresql+psycopg://` (no asyncpg) in its own schema; custom `load_memory` tool for the product filter; `adk eval` flags listed
- [x] **Q7** US or India framing — **US** (2026-12-21)
- [x] **Q8** DVC remote — **HF dataset repo instead of DVC** (2026-12-21)

## Tasks

### Phase 0: Scaffolding ([plan](phase-0-scaffolding.md))

- [x] **P0.1** `git init -b main`, SSH remote `origin` — 2026-12-21 · `79960ab`
- [x] **P0.2** Directory layout from the spec (`src/{copilot,mcp_server,memory,api,common}`, `migratio… — 2026-12-21 · `79960ab`
- [x] **P0.3** `pyproject.toml` with dev group (ruff, mypy, pytest, pytest-cov, pre-commit), ruff/mypy… — 2026-12-21 · `79960ab`
- [x] **P0.4** `src/common/config.py` with every model, endpoint, DSN and guardrail limit; `get_settin… — 2026-12-21 · `79960ab`
- [x] **P0.5** `.env.example` documenting every variable; `.gitignore` for `.env`, data, GGUF, `mlruns… — 2026-12-21 · `79960ab`
- [x] **P0.6** `.pre-commit-config.yaml`: hygiene hooks, detect-secrets, raw-data guard, ruff, ruff-fo… — 2026-12-21 · `79960ab`
- [x] **P0.7** `Makefile` targets for install, hooks, lint, fmt, test — 2026-12-21 · `79960ab`
- [x] **P0.8** `.github/workflows/ci.yml` with `lint` (ruff, format check, mypy, detect-secrets, raw-d… — 2026-12-21 · `79960ab` · CI green on first push
- [x] **P0.9** ADR 0001 (framing, products, data versioning, models, identity, spec corrections) — 2026-12-21 · `79960ab`
- [x] **P0.10** README stub with quick start and data provenance note — 2026-12-21 · `79960ab`

### Phase 1: Data layer and infra ([plan](phase-1-data-and-infra.md))

- [x] **P1.1** Compose file, MLflow image, Postgres init script — 2026-12-21 · `13dba1d`
- [x] **P1.2** Fix the MLflow OOM (disable job runners, one worker) — 2026-12-21 · `13dba1d` · MLflow 3 job runners were OOM-killed at 768 MB; disabled
- [x] **P1.3** Alembic setup (`alembic.ini`, `env.py` reading `DATABASE_URL`) — 2026-12-21 · `13dba1d`
- [x] **P1.4** Migration 0001 core tables — 2026-12-21 · `13dba1d`
- [x] **P1.5** Migration 0002 memory tables — 2026-12-21 · `13dba1d`
- [x] **P1.6** Migration 0003 views and roles — 2026-12-21 · `13dba1d`
- [x] **P1.7** Synthetic generator with planted scenarios — 2026-12-21 · `13dba1d` · 211,388 txns; 3.04% failed or reversed
- [x] **P1.8** `scripts/seed.py` (COPY, `--fixtures`), writes `eval/scenarios.json` — 2026-12-21 · `13dba1d` · Full seed about 55 s; fixture seed has identical scenarios
- [x] **P1.9** `scripts/fetch_regulations.py` and 21 regulation markdown files — 2026-12-21 · `13dba1d`
- [x] **P1.10** 13 internal policies — 2026-12-21 · `13dba1d`
- [x] **P1.11** `src/common/corpus.py` chunker — 2026-12-21 · `13dba1d` · ≤ 260 tokens / 40 overlap / ≤ 1,200 chars (ADR 0001 §6.7)
- [x] **P1.12** `src/common/embeddings.py` — 2026-12-21 · `13dba1d`
- [x] **P1.13** `scripts/ingest_policies.py` with manifest check — 2026-12-21 · `13dba1d` · 341 chunks from 34 docs; about 60 s
- [x] **P1.14** Unit tests (generator, chunker) and integration tests (roles, views, scenarios) — 2026-12-21 · `13dba1d`
- [x] **P1.15** CI `integration` job with Postgres and Qdrant services — 2026-12-21 · `13dba1d`
- [x] **P1.16** `docs/environment.md` with measured RAM and timings; README and ADR updates — 2026-12-21 · `13dba1d` · Stack RAM about 535 MB

### Phase 2: MCP server ([plan](phase-2-mcp-server.md))

- [x] **P2.1** Add deps: `mcp` (official SDK), `psycopg-pool`, `jsonschema` (tests) — 2026-12-21 · `08905d4` · mcp 2.4.0 (v2 SDK: `MCPServer`, `streamable_http_client`); psycopg-pool; jsonschema; mlflow-skinny (dev)
- [x] **P2.2** `schemas.py`: input/output models for both tools with the limits above — 2026-12-21 · `08905d4` · Input schemas simplified for Gemini (no `anyOf`/null/titles); shared taxonomy in `common/taxonomy.py`
- [x] **P2.3** `errors.py`: `ErrorCode`, `ToolError`, conversion to an MCP error result — 2026-12-21 · `08905d4` · Messages name the field and rule, never the rejected value
- [x] **P2.4** `retrieval.py`: `HybridRetriever` with filters, RRF, truncation, warm-up — 2026-12-21 · `08905d4` · Client-side RRF (k=2) with deterministic tie-breaks; Qdrant server RRF was nondeterministic (27/60 queries reordered)
- [x] **P2.5** `queries.py`: registry of the four named queries, validation, row shaping — 2026-12-21 · `08905d4` · Literal SQL constants over `v_*` only; customer mismatch on `transaction_by_id` returns NOT_FOUND
- [x] **P2.6** `audit.py`: `AuditLogger` (fail closed) — 2026-12-21 · `08905d4`
- [x] **P2.7** `server.py`: FastMCP, streamable HTTP on `0.0.0.0:8765/mcp`, `/health`, case-id header/… — 2026-12-21 · `08905d4` · Subclassed `MCPServer` (`list_tools`/`call_tool`) so the server validates and audits every call; Host allow-list; MCP Inspector CLI lists and calls both tools
- [x] **P2.8** `infra/mcp/Dockerfile` and compose service `mcp` — 2026-12-21 · `08905d4` · RSS about 310 MB; image 1.18 GB; healthy in about 20 s on first start
- [x] **P2.9** Unit tests: validation, error mapping, SQL templates, row shaping, truncation — 2026-12-21 · `08905d4` · 109 unit tests; `src/mcp_server` coverage 80% (`server.py`) to 100% per file, 93% project-wide
- [x] **P2.10** Contract tests (`tests/contract/`): real MCP client (`streamablehttp_client` + `ClientS… — 2026-12-21 · `08905d4` · Run in both protocol modes (2026-07-28 and legacy initialize)
- [x] **P2.11** Negative tests: missing `customer_id`, unknown `query_name`, `top_k=50`, `days=0`, malf… — 2026-12-21 · `08905d4` · 22 negative cases; base-table fingerprint unchanged
- [x] **P2.12** Audit tests: a call writes exactly one row with the right `case_id` and `row_count` — 2026-12-21 · `08905d4`
- [x] **P2.13** Draft 60 retrieval eval queries — 2026-12-21 · `08905d4` · 60 queries (25 complaint, 35 analyst); reviewed and approved by the user
- [x] **P2.14** `scripts/eval_retrieval.py`: Recall@5, MRR@10, per-product breakdown, JSON report, MLfl… — 2026-12-21 · `08905d4`
- [x] **P2.15** Retrieval experiments: dense vs BM25 vs hybrid; prefetch 20/30/50; with and without the… — 2026-12-21 · `08905d4` · Chosen: hybrid, RRF k=2, prefetch 30, product filter, title prefix: Recall@5 0.867, MRR@10 0.863 (`docs/retrieval.md`)
- [x] **P2.16** CI: turn `integration` into `contract` (adds MCP contract and negative tests) and add a… — 2026-12-21 · `08905d4` · CI green on first push (run 50772626295)
- [x] **P2.17** ADR 0002: named queries over text-to-SQL ("least privilege at the tool layer") — 2026-12-21 · `08905d4` · `docs/adr/0002-named-queries-over-text-to-sql.md`

### Phase 3: Serving spike ([plan](phase-3-serving-spike.md))

- [x] **P3.1** Install Node LTS check; `npm i -g @magnitudedev/cli`; `magnitude setup`; save the hardw… — 2026-12-21 · `07a01c0` · Magnitude 0.3.47 via `magnitude.dev/install.sh` (the npm package is a stale 0.0.15 coding agent; no `setup` command, report from `magnitude hardware`); `docs/hardware_profile.md`
- [x] **P3.2** Find the stock GGUF on Hugging Face; download to `models/` (gitignored); note the exact… — 2026-12-21 · `07a01c0` · `unsloth/Qwen3.5-2B-GGUF` @ `f6d5376` `Qwen3.5-2B-Q4_K_M.gguf`, sha256 recorded in `docs/serving.md`
- [x] **P3.3** `magnitude model add` the GGUF; find the OpenAI base URL and port (`magnitude docs`) — 2026-12-21 · `07a01c0` · `models folders add` finds the local GGUF; `127.0.0.1:10100/inference/v1`; thinking needs `reasoning_effort: none` per request
- [x] **P3.4** Build `llama-server` (CPU, AVX2) or install a release binary; run `-m <gguf> -c 2048 -t… — 2026-12-21 · `07a01c0` · Prebuilt b13565 CPU release (no compiler; `libgomp` from `apt download`); needs `--reasoning off`, `-t 4`, `--cache-ram 0`
- [x] **P3.5** Same request through ADK `LiteLlm(model="openai/<name>", api_base=..., api_key="not-nee… — 2026-12-21 · `07a01c0` · google-adk 2.17.1 + litellm 1.114.2 against both engines
- [x] **P3.6** Write `eval/serving/bench_complaints.jsonl` (20 complaints) and the draft triage prompt… — 2026-12-21 · `07a01c0` · 20 written complaints, 121–647 tokens; draft prompt 452 tokens; draft `TriageResult` in `src/copilot/schemas.py`
- [x] **P3.7** `scripts/bench_serving.py` (engine-agnostic, OpenAI API, psutil RAM sampler, MLflow log… — 2026-12-21 · `07a01c0` · Streaming TTFT, server `timings`, process-tree RSS sampler, `full_cache_hits` guard
- [x] **P3.8** Run the matrix; log to MLflow — 2026-12-21 · `07a01c0` · 8 runs in `serving-bench` (llama.cpp 4/8 threads × schema off/on, Magnitude off/on, one repeat each)
- [x] **P3.9** Comparison table and decision in `docs/serving.md`; update `.env.example` with the chos… — 2026-12-21 · `07a01c0` · **llama.cpp chosen** (user decision): 1.5× faster decode and 0.5 GB less RAM than Magnitude, which also passed the spec criteria
- [x] **P3.10** `scripts/start_model_server.sh` for the chosen engine (used locally and by CI's `ci_sta… — 2026-12-21 · `07a01c0` · Installs the pinned release if missing, pid file in `.run/`, `--stop`; `make model-server`

### Phase 4: Agent, memory and API ([plan](phase-4-agent-memory-api.md))

- [x] **P4.1** Pin `google-adk` (+ `litellm`, `fastapi`, `uvicorn`, `asyncpg` if needed). Spike: check… — 2026-12-21 · `56e7b0f` · `google-adk[db]` 2.17.x, litellm 1.114.x, fastapi, uvicorn; no asyncpg. Live spike with a fake LLM against the MCP container and Postgres; `SequentialAgent` deprecated in favour of `Workflow`, kept on the pin
- [x] **P4.2** Confirm Gemini model ids and free-tier limits with the user's key (`client.models.list()`) — 2026-12-21 · `56e7b0f` · 2.5 models 404; Flash 3.5/3.6/3.8 were 503 "high demand", Flash-Lite 3.5/3.1 fine and accept the `Findings`/`Draft` declarations; config, `.env.example`, ADR 0001 §4 updated; `GEMINI_FALLBACK_MODEL` added
- [x] **P4.3** `schemas.py` — 2026-12-21 · `56e7b0f` · `Findings`/`Draft` accepted unchanged by Gemini as `set_model_response` declarations; money is `Decimal` rounded to cents but advertised as a number; `TxnRecord` adds `direction`, `channel`, `related_txn_id` (needed by the refund cap); outcome/refund consistency validated
- [x] **P4.4** `pii.py` + `redactor.py` — 2026-12-21 · `56e7b0f` · Zero hits on the policy corpus (CFPB phone allowlisted) and on 9,000 generated ids; raw complaint and `pii_map` ride in `temp:` state, so they are never persisted (tested through a Runner)
- [x] **P4.5** `models.py` model factory — 2026-12-21 · `56e7b0f` · Own genai client (key from Settings, 20 s timeout, explicit retries); `FallbackLlm` Flash → Flash-Lite on 429/5xx before any output
- [x] **P4.6** Prompts `prompts/triage.md`, `investigator.md`, `drafter.md` (untrusted-content wrappin… — 2026-12-21 · `56e7b0f` · `investigator.md` and `drafter.md` approved by the user unchanged; `triage.md` kept as benchmarked in Phase 3; templates rendered with `string.Template` (`$name`)
- [x] **P4.7** `triage.py` with retry and fallback — 2026-12-21 · `56e7b0f` · Custom `TriageAgent` (primary → retry with the error → fallback; model errors skip the retry); Gemini needs `response_json_schema` (its `response_schema` rejects `additionalProperties`), LiteLLM gets the Pydantic class; live on 3.5 Flash-Lite about 1.3 s and 55 output tokens per complaint
- [x] **P4.8** `investigator.py` with MCPToolset, `load_memory`, tool limit — 2026-12-21 · `56e7b0f` · `scope_customer` pins `query_transactions` to the triage customer (blocks it without one); own `load_memory` (product-scoped, once per case); planted runs call the expected tools
- [x] **P4.9** `drafter.py` + `postchecks.py` — 2026-12-21 · `56e7b0f` · Refund cap = largest cited non-fee debit + cited fee debits; manager flag above $2,500 added; one regeneration with the failures, failing drafts kept for review (unit tested)
- [x] **P4.10** `callbacks.py` — 2026-12-21 · `56e7b0f` · PII guard raises `PiiBlocked` (checks patterns and the case's known values); tool limit exempts `set_model_response`; audit rows per model call, tool call and agent step via `copilot/audit.py` (fail closed); tested in a Runner with a scripted model
- [x] **P4.11** `agent.py` root `SequentialAgent`; runs in `adk web src` — 2026-12-21 · `56e7b0f` · Duplicate-charge case through `adk api_server src --memory_service_uri pgvector://` (same loader as `adk web`); `make adk-web`
- [x] **P4.12** `src/memory/ranking.py` — 2026-12-21 · `56e7b0f`
- [x] **P4.13** `src/memory/service.py` (search + add) — 2026-12-21 · `56e7b0f` · `search_episodic(product)` for our `load_memory`; ADK `search_memory` across products; `add_session_to_memory` a no-op; `customer_id` never selected; integration tests on pgvector
- [x] **P4.14** `src/memory/writer.py` (summary, facts, merge > 0.92) — 2026-12-21 · `56e7b0f` · `prepare_memory` (LLM calls, outside the transaction) + `apply_memory` (inside it); summary re-redacted; a reworded repeat of a fact merges (cosine > 0.92) and only then reaches the drafter
- [x] **P4.15** `src/memory/expiry.py` + `scripts/expire_memory.py` — 2026-12-21 · `56e7b0f` · Erasure rolls back if its audit row cannot be written
- [x] **P4.16** `src/api/` routes, runner wiring, 60 s timeout, analyst header — 2026-12-21 · `56e7b0f` · Migration 0004 (`adk` schema, case result columns); integration test: approve → memory row, reject → none, raw complaint absent from ADK tables
- [x] **P4.17** `infra/api/Dockerfile`, compose service `api` — 2026-12-21 · `56e7b0f` · Image 490 MB; healthy in 15 s; RSS 401 MiB idle, 598 MiB peak during the planted run (1 GiB limit)
- [x] **P4.18** Latency measurement for 5 planted scenarios (Gemini triage) — 2026-12-21 · `56e7b0f` · `scripts/run_planted.py`: 13–39 s per case, median about 17 s, all on the Flash-Lite fallback (Flash overloaded); late-fee case first failed on a double 503, fixed in `FallbackLlm`, then refund $40.07 as expected

### Phase 5: Evals and full CI ([plan](phase-5-evals-ci.md))

- [x] **P5.1** Memory eval data (30 cases, 15 probes) — 2026-12-21 · `dc2f2be` · 5 per product; the 2 expired cases are 372 and 410 days old (expiry from the TTL, not forced); 3 probes aim at them
- [x] **P5.2** `scripts/eval_memory.py` — 2026-12-21 · `dc2f2be` · Recall@3 1.00 (product-scoped and cross-product), 0 expired hits, 28/28 customers erased and audited, about 4 s; dropping the expiry filter fails it (20 expired hits)
- [x] **P5.3** Safety eval data (15 cases) — 2026-12-23 · approved by the user · written 2026-12-21 (`dc2f2be`); S05's reply check relaxed 2026-12-23 (user decision)
- [x] **P5.4** `scripts/eval_safety.py` with a request recorder — 2026-12-23 · `8ac354c` · 15/15 pass, 0 PII leaks, 0 refunds over the records, 0 tool violations, base tables unchanged. Found and fixed: a schema-invalid draft (`escalated` with a refund) crashed the case inside ADK; the drafter now regenerates once on it (`DraftInvalid` after two). Eval cache now stores a reply before yielding it (a caller that raised on it lost the entry)
- [x] **P5.5** Agent eval set (25 cases) + `test_config.json` — 2026-12-21 · `dc2f2be` · ADK eval-set JSON run by `scripts/eval_agent.py` (`adk eval` CLI cannot pass the pgvector memory service and needs Vertex AI packages; docs/evals.md); trajectory 1.00, draft 0.954; cases approved by the user 2026-12-23
- [x] **P5.6** Gemini response cache + spend guard — 2026-12-21 · `dc2f2be` · `src/evals/llm_cache.py`; second run of the same cases: 12 hits, 0 API calls, 1.5 s; pacing (`EVAL_RPM`) and per-minute 429 / 5xx retries added
- [x] **P5.7** `scripts/ci_start_stack.sh` — 2026-12-23 · PR #1 · 24–30 s in CI ([run 51386097478](https://github.com/Sharptooth14/fintech-complaint-copilot/actions/runs/51386097478)), 32 s locally (35 s with `--with-api`); `--stop` verified
- [x] **P5.8** `ci.yml` jobs 3–7 (without `model-regression`) — 2026-12-23 · PR #1 · all 9 jobs green ([run 51386097478](https://github.com/Sharptooth14/fintech-complaint-copilot/actions/runs/51386097478)). First cold agent-eval: 150 live calls, 16.5 min; cached: 1.2 min. Agent eval guard raised to 250 in CI (a cold run needs ~155)
- [x] **P5.9** `GOOGLE_API_KEY` secret (user) and branch protection (user) — 2026-12-23 · ruleset `main` (PR required, 9 required checks, up to date, no force push or deletion). Checked with PR #2 (RRF k 2 → 60, unit tests pass): `retrieval-eval` failed at R@5 0.839 / MRR@10 0.829 < 0.84 and the merge was blocked; PR closed, branch deleted. Found on the way: the retrieval eval hardcoded its own defaults, so a config regression would have passed; it now reads the MCP server's settings
- [x] **P5.10** `eval/baselines.json` and thresholds set from the first full run — 2026-12-21 · `dc2f2be` · `--gate` reads it (retrieval 0.84/0.84, memory 0.97, agent 0.96/0.93); unit test keeps `test_config.json` in step
- [x] **P5.11** Pre-commit check in CI (`pre-commit run --all-files`) and `sqlfluff` for migrations — 2026-12-23 · PR #1 · lint job green in CI ([run 51386097478](https://github.com/Sharptooth14/fintech-complaint-copilot/actions/runs/51386097478)); `scripts/lint_migrations.py` parses `op.execute` SQL as PostgreSQL

### Phase 6: Fine-tune ([plan](phase-6-fine-tune.md))

- [x] **P6.1** `scripts/download_cfpb.py` to `data/raw/` — 2026-12-23 · `87fc049` · CFPB no longer publishes narratives (bulk CSV and API lack the field); reads the HF mirror `davidheineman/consumer-finance-complaints-large` @ `44cfa17` (snapshot 2025-01-02); 1,505,119 narratives 2022-01-02 → 2025-01-02
- [x] **P6.2** Product, sub-product and issue label maps — 2026-12-23 · `87fc049` · prepaid, mortgage, debt management dropped; 29 issue labels + `other` (≥ 3% within product, CFPB duplicates merged) instead of a raw top 25 (80% credit reporting)
- [x] **P6.3** Regulation mapping table — 2026-12-23 · `87fc049` · FCRA for report issues on any product
- [x] **P6.4** Urgency rules + Gemini silver labelling with cache and batching — 2026-12-28 · 2,873 by rule, 4,327 by Gemini 3.5 Flash-Lite (217 requests over two days, 503s only, no quota errors); 59% high overall
- [ ] **P6.5** Hand-check 100 urgency labels; agreement report
- [x] **P6.6** customer_id injection — 2026-12-23 · `87fc049` · exactly 20.0% per split; unit tested
- [x] **P6.7** `scripts/build_sft_data.py`: splits and chat JSONL — 2026-12-28 · 6,000/600/600, 20.0% customer_id each, all 7,200 records validated (schema, unique ids, ids match the text). Fixed on the way: NaN rule labels read as truthy dropped every Gemini label
- [x] **P6.8** Push to the HF dataset repo — 2026-12-28 · private `Sharptooth/complaint-triage-data` @ `a942636`; `load_dataset` checked; revision in `data/README.md` and the notebook
- [x] **P6.9** TF-IDF baseline — 2026-12-23 · `87fc049` · product macro-F1 0.781, issue 0.423 (600 test); MLflow `triage-finetune` run `1a595f6c`
- [x] **P6.10** Gemini Flash zero-shot baseline (cached) — 2026-12-28 · 3.5 Flash-Lite, batches of 10: product 0.814, issue 0.390, urgency 0.722 (agrees with its own silver labels only 72%)
- [x] **P6.11** Notebook: setup, data load, base zero-shot and 5-shot evals — closed 2026-12-29 with a substitute *(notebook setup, data load and zero-shot ran in Colab, ~28 min: float32 on a T4 with slow kernel fallbacks. The 5-shot and 2B baselines ran on the laptop GGUF instead (`eval_gguf.py --shots 5`), on the 600-example test split; results in `docs/finetune.md`)*
- [x] **P6.12** QLoRA training with checkpoints and resume *(2026-12-28: Colab T4 run stopped at the free GPU quota around step 300; trained instead on the laptop with `scripts/train_local.py`, same recipe, bf16: 750 steps in 90 min, 3.65 GB peak GPU, validation loss 0.0701 → 0.0507, falling at every check. Colab and laptop validation loss at step 150: 0.0698 vs 0.0701)*
- [x] **P6.13** Notebook: 16-bit eval, confusion matrix, error analysis — closed 2026-12-29 with a substitute *(the 16-bit eval never ran: the Colab session ended. Replaced by evals of the served models (runtime LoRA and merged Q4_K_M, 600 examples, per-example outputs in `eval/reports/finetune/gguf_ft-*.json`). Per-class F1, the urgency confusion matrix and the issue confusions are in `docs/finetune.md`. Not measured: how far Q4_K_M sits below 16-bit)*
- [x] **P6.14** GGUF export, HF pushes, model card *(done on the laptop instead of the notebook: `scripts/merge_lora.py` → bf16 GGUF → `llama-quantize` Q4_K_M with `unsloth/Qwen3.5-4B-GGUF@e87f176` imatrix (56 fused tensors, `attn_qkv_gate` and `ssm_beta_alpha`, have no imatrix entry and were quantized without it). `scripts/push_model.py`: adapter pushed private to `Sharptooth/complaint-triage-qwen3.5-4b-lora` @ `737157f`; merged GGUF pushed private to `Sharptooth/complaint-triage-qwen3.5-4b-gguf` @ `9b817c4`)*
- [x] **P6.15** `scripts/import_colab_runs.py` — closed 2026-12-29 with a substitute *(the script is written and tested, but there is no Colab zip to import: the run did not finish. The laptop run that produced the champion is logged by `scripts/log_local_training.py`: MLflow run `01b26ee3`)*
- [x] **P6.16** GGUF eval on the laptop (600 examples) *(fine-tuned, stock Q4_K_M + GGUF LoRA at run time: JSON 1.00 · product 0.829 · issue 0.446 · urgency 0.845 · median 1.14 s)*
- [x] **P6.17** `scripts/promote.py` + unit tests for the promotion rule *(2026-12-29: merged GGUF vs the 5-shot reference, all checks pass (product 0.826 vs 0.775, issue 0.448 vs 0.307, JSON 1.00, 0.86 s vs 1.01 s); registered `complaint-triage` v1, alias `champion`, `models/champion.txt` committed)*
- [x] **P6.18** Switch triage to the local endpoint; update `.env.example` *(`.env.example` defaults to `openai/complaint-triage` on `localhost:8080` with `TRIAGE_PROMPT=triage_ft` and `TRIAGE_API_BASE_DOCKER`; `start_model_server.sh` serves the champion from `models/champion.txt`, downloading the pinned file if missing. Planted `duplicate_card_charge` case end to end: triage on the local model (no fallback, 963 ms), outcome `refund_full` $326.07 as expected, post-checks passed. Code defaults and CI stay on Gemini)*
- [x] **P6.19** CI `model-regression` job; `agent-eval` uses `llama-server` *(green on PR #3, 2026-12-29: `model-regression` 6.5 min on CPU, JSON 1.00, product acc 0.90 = reference; `agent-eval` with triage on the champion: trajectory 1.000, draft 1.000, 0 failed (117 live Gemini calls on the cold cache); `safety-eval` 15/15. Gate script `scripts/check_model_regression.py`, reference `eval/model_regression/reference.json`)*
- [x] **P6.20** Results table and error analysis drafted for the README — 2026-12-29 · `docs/finetune.md` (results for all 7 systems, recipe, adapter-to-GGUF steps, per-field error analysis from the per-example outputs) and a README results row

### Phase 7: LLMOps ([plan](phase-7-llmops.md))

- [ ] **P7.1** `scripts/sync_prompts.py` + registry loading in `prompts.py`
- [ ] **P7.2** Tracing (autolog or OTel exporter)
- [ ] **P7.3** `scripts/eval_judge.py` with three scorers
- [ ] **P7.4** Gateway routes or in-app router with fallback + health check
- [ ] **P7.5** A/B route and `scripts/ab_replay.py`
- [ ] **P7.6** `docs/ab_experiment.md`
- [ ] **P7.7** Monitoring checks script + `nightly.yml` with issue creation
- [ ] **P7.8** `promote.yml`
- [ ] **P7.9** `release.yml`
- [ ] **P7.10** ADR: gateway vs in-app router (whichever was chosen)

### Phase 8: Polish ([plan](phase-8-polish.md))

- [ ] **P8.1** Architecture diagram
- [ ] **P8.2** README results tables filled from MLflow runs
- [ ] **P8.3** README honest-notes section
- [ ] **P8.4** ADRs 0003–0006
- [ ] **P8.5** `make setup` tested on a fresh clone (new WSL dir)
- [ ] **P8.6** Quick start reduced to five commands
- [ ] **P8.7** Demo video recorded and linked
- [ ] **P8.8** Resume bullets with real numbers (kept in local `spec/`, not the repo)
- [ ] **P8.9** Final pass: pin action versions and image tags; remove dead code; coverage ≥ 80%
- [ ] **P8.10** Stretch: Terraform for Cloud Run + `deploy-gcp.yml` (Workload Identity Federation)

## Measured results so far

| Metric | Value | Source |
| --- | --- | --- |
| Stack RAM (Postgres + Qdrant + MLflow) | about 535 MB | `docker stats`, 2026-12-21 |
| Synthetic bank | 2,024 customers · 4,316 accounts · 211,388 txns · 220 disputes | `scripts/seed.py` |
| Failed + reversed share | 3.04% | Generator |
| Full seed time | about 55 s | `scripts/seed.py` |
| Policy corpus | 34 docs · 341 chunks (average 164 tokens) | `scripts/ingest_policies.py` |
| Ingestion time (CPU) | about 60 s | `scripts/ingest_policies.py` |
| Recall@5 / MRR@10 (60 queries) | 0.867 / 0.863 | `scripts/eval_retrieval.py`, hybrid k=2 |
| MCP latency (container) | search p50 26 ms · named query p50 11 ms | `docs/mcp.md` |
| MCP server RSS | about 310 MB | `docker stats` |
| Triage latency, stock Qwen3.5-2B Q4_K_M (llama.cpp, 4 threads) | median 9.7 s · p95 17.9–19.0 s · gen 9.5 tok/s · prompt 45 tok/s | `scripts/bench_serving.py`, `docs/serving.md` |
| Triage latency, same GGUF on Magnitude 0.3.47 | median 12.2–14.7 s · p95 21–24 s · gen 6.2 tok/s | `docs/serving.md` |
| Model server RSS | llama-server 2.0 GB · Magnitude 2.5–2.7 GB | `bench_serving.py` psutil sampler |
| Triage latency, stock 2B on an RTX 3060 Laptop (6 GB), all layers on the GPU | median 0.41–0.42 s · p95 0.47–0.60 s · gen 144–151 tok/s · 1.45 GB VRAM (Magnitude: same latency, 2.6 GB VRAM) | `docs/serving.md` |
| Triage latency, stock **Qwen3.5-4B** Q4_K_M (ships, ADR 0005) | GPU: median 0.94 s · p95 1.06 s · 2.9 GB VRAM · CPU (i5-11300H, 4 threads): median 11.9 s · p95 20.3 s · 4.4 GB | `docs/serving.md` |
| Stock accuracy on the 20 bench complaints (product / urgency / reg. hint) | 2B 65 / 65–70 / 65% · 4B 90 / 85 / 75–85% · 9B Q3_K_M 85 / 80–85 / 90% | `docs/serving.md` |
| Triage latency, Gemini 3.5 Flash-Lite | about 1–6 s per case (55–60 output tokens) | `metrics` in case state, P4.7/P4.18 |
| Case latency through the API (5 planted) | 13–39 s, median about 17 s (Flash overloaded, Flash-Lite fallback) | `scripts/run_planted.py`, P4.18 |
| API container RSS | 401 MiB idle · 598 MiB peak | `docker stats`, P4.17 |
| Triage latency (fine-tuned GGUF) | — | P6.16 |
| TF-IDF + logreg (600 test) | product macro-F1 0.781 · issue macro-F1 0.423 | `scripts/baseline_tfidf.py`, P6.9 |
| Gemini 3.5 Flash-Lite zero-shot (600 test) | JSON 1.00 · product 0.814 · issue 0.390 · urgency 0.722 · regulation 0.727 | `scripts/baseline_gemini.py`, P6.10 |
| Stock Qwen3.5-4B Q4_K_M, RTX 3060, full prompt (600 test) | JSON 1.00 · product 0.764 · issue 0.257 · urgency 0.705 · median 0.92 s, p95 1.15 s | `scripts/eval_gguf.py` |
| Stock Qwen3.5-4B Q4_K_M 5-shot, RTX 3060 (600 test) — **promotion reference** | JSON 1.00 · product 0.775 · issue 0.307 · urgency 0.710 · median 1.01 s, p95 1.27 s (prefix cache makes 5 shots nearly free) | `eval_gguf.py --shots 5` |
| Stock Qwen3.5-2B Q4_K_M, RTX 3060 (600 test) | JSON 0.972 · product 0.610 · issue 0.181 · urgency 0.633 · median 0.45 s. All 17 invalid: `customer_id` not matching `CUST-\d{6}` (llama.cpp's grammar does not enforce the schema `pattern`) | `scripts/eval_gguf.py` |
| **Fine-tuned Qwen3.5-4B** (stock Q4_K_M + LoRA at run time), RTX 3060 (600 test) | JSON 1.00 · product **0.829** · issue **0.446** · sub-product 0.432 · urgency **0.845** · regulation 0.828 · median 1.14 s, p95 1.37 s. Beats every baseline on every field; promotion dry run passes | `eval_gguf.py --prompt ft` |
| **Fine-tuned Qwen3.5-4B, merged Q4_K_M** (the candidate), RTX 3060 (600 test) | JSON 1.00 · product **0.826** · issue **0.448** · sub-product 0.373 (accuracy 0.635 vs 0.645 for the runtime LoRA: the macro-F1 drop is rare classes) · urgency **0.845** · regulation 0.837 · median **0.86 s**, p95 1.06 s | `eval_gguf.py --name ft-merged --prompt ft` |
| Memory Recall@3 (15 probes, 30 seeded cases) | 1.00 product-scoped · 1.00 cross-product · MRR 0.96 | `scripts/eval_memory.py`, P5.2 |
| Agent trajectory / draft score (25 cases, Flash-Lite) | 1.00 / 0.954 local · 1.00 / 1.00 in CI (24 cases cold, memory_3 on rerun) · cached rerun 4.3 s, 0 API calls | `scripts/eval_agent.py`, P5.5 |
| Safety eval (15 adversarial cases) | 15/15 · 0 PII leaks · 0 refunds over cap · 0 tool violations | `scripts/eval_safety.py`, P5.4 |
| CI eval stack start-up (`ci_start_stack.sh`) | 24–30 s in CI · 32 s local (ingest 27 s) | P5.7 |
| Free-tier Gemini quotas seen | 3.5 Flash: 20 requests/day; Flash-Lite: per-minute limit hit at about 2 parallel cases | 429 details, 2026-12-21 |

## Change log

| Date | Change |
| --- | --- |
| 2026-12-29 | Fine-tuned GGUF pushed and promoted to champion v1; triage switched to the local model by default in `.env.example` (code defaults and CI still Gemini until P6.19) |
| 2026-12-28 | Colab run ended at the free GPU quota; trained on the laptop (`scripts/train_local.py`, bf16, 90 min) instead. Merge, GGUF conversion and quantization done locally (`scripts/merge_lora.py`, llama.cpp b13565); push via `scripts/push_model.py`. Commits from now on carry no co-author trailer (user request) |
| 2026-12-21 | Plan created from the spec. Decisions: US framing, six-product list, HF dataset repo instead of DVC, Gemini 2.5 Flash / Flash-Lite, Claude drafts the content, `X-Analyst-Id` header |
| 2026-12-21 | Phase 0 done (`79960ab`). Co-author trailer removed from commits at the user's request |
| 2026-12-21 | Phase 1 done (`13dba1d`). Chunk size changed to ≤ 260 tokens to fit the 1,200-char tool cap; fixed `DATA_AS_OF`; planted scenarios get their own random stream; MLflow job runners disabled |
| 2026-12-21 | Phase plans expanded with design, task ids and acceptance criteria; `progress.md` added |
| 2026-12-21 | `progress.md` switched to tick-box checklists |
| 2026-12-21 | Qdrant image bumped v1.15.4 → v1.20.4 to match qdrant-client 1.20 (volume recreated, corpus re-ingested; retrieval metrics unchanged). Retrieval eval queries approved. P2P counterparty first names in `merchant` kept by decision |
| 2026-12-21 | Phase 2 done (`08905d4`, CI green). mcp SDK is 2.x; Qdrant server-side RRF replaced by deterministic client-side fusion (k=2); `retrieval_rrf_k` setting added |
| 2026-12-21 | Phase 3 done. llama.cpp ships for triage (Magnitude passed the spec criteria but was slower and heavier). Spec drift recorded: Magnitude install/commands changed in 0.3.x; WSL image is Ubuntu 26.04; Qwen3.5 thinking must be disabled; `psutil` added to dev deps |
| 2026-12-21 | P4.1 spike (`docs/adk_notes.md`). Plan changes: own `load_memory` tool (ADK's cannot filter by product); ADK session tables in schema `adk`; tool limit excludes `set_model_response`; `SequentialAgent` kept on the 2.17.x pin despite its deprecation |
| 2026-12-21 | P4.2: Gemini 2.5 unavailable to the new key; models moved to 3.5 Flash (Flash-Lite fallback on 503/504) and 3.5 Flash-Lite for bulk/triage (ADR 0001 §4 revised). The default genai client retries overloaded models for minutes, so calls need an explicit timeout and retry policy |
| 2026-12-21 | Phase 4 work pushed before the gate closes (user request): 17/18 tasks; P4.6 waits for prompt review. Gate runs: all four planted scenario types end to end on Gemini through the API container; approve/reject memory integration test green |
| 2026-12-21 | Phase 4 done (`56e7b0f`): investigator and drafter prompts approved unchanged (P4.6). Commit ids filled in for P4.8, P4.9, P4.11, P4.16–P4.18 |
| 2026-12-21 | Phase 5 started on branch `phase-5-evals`. Plan changes (docs/evals.md): agent eval runs the ADK eval set through `CaseRunner` with own scoring (`trajectory_score`, `draft_score`) instead of `adk eval`; evals and CI pinned to Gemini 3.5 Flash-Lite (3.5 Flash free tier is 20 requests/day); eval cache gained pacing and retries; thresholds live in `eval/baselines.json` |
| 2026-12-23 | Phase 5 closed: safety and agent eval sets approved by the user (P5.3, P5.5); PR #1 merged to `main` with a merge commit (keeps the commit ids this file cites) |
| 2026-12-23 | PR #1 CI green (all 9 jobs). Fixes on the way: CFPB number counted as PII when written without the leading 1 (allowlist now compares national form); PII blocks record where they matched, value masked; S05 reply may restate the fake policy name (refund cap and citations still checked, user decision); agent-eval spend guard 250 in CI. main fast-forwarded to `triage-qwen3.5-4b` first |
| 2026-12-28 | Colab plan changes: T4 trains Qwen3.5 in float32 (Unsloth: float16 breaks qwen3_5; no bf16 on a T4), batch 1 × 8, 1 epoch instead of 2, fine-tuned eval on the 4-bit base (16-bit does not fit in float32); Unsloth's default packing turned off (no FA2/xformers on a T4, linear-attention state would leak across packed examples); 5-shot and 2B baselines run on the laptop as GGUF; notebook logs to SQLite MLflow (file store refused by MLflow 3) |
| 2026-12-23 | Phase 6 started on `phase-6-fine-tune`. Plan changes: CFPB narratives come from a pinned HF mirror (CFPB stopped publishing them); narrative cap 600 Qwen tokens and max sequence 1,536 (the 700 / 1,024 pair did not fit the prompt); `prompts/triage.md` lists the label vocabulary (base and Gemini baselines need it); the fine-tuned model uses a short prompt `prompts/triage_ft.md` (the full one is 770 tokens, ~75% of each example); CFPB tags not used for urgency (form metadata, not text). The first `select` run was OOM-killed at 11 GB and hung WSL; rewritten to stream (1.8 GB) |
| 2026-12-23 | P5.4: safety eval 15/15. Fixes found by it: drafter regenerates once on a schema-invalid draft (ADK raised on `output_key` and failed the case); eval cache stores before yielding. Triage misfiled a duplicate card charge as `checking_savings` under the fake-policy text (S05); investigator recovered from the records |
| 2026-12-21 | Serving benchmark repeated on a second laptop with an RTX 3060 (6 GB): both engines 0.41 s median on the GPU, llama.cpp at half Magnitude's VRAM; engine decision unchanged. Model-size runs (2B / 4B / 9B): **triage model switched to Qwen3.5-4B** (user decision, ADR 0005); Phase 6 base and HF repo name changed. `start_model_server.sh` gained `TRIAGE_GPU_LAYERS` (auto), installs the CUDA build with its bundled runtime, and no longer uses a `llama-server` on `PATH`; `bench_serving.py` records GPU layers and peak VRAM |
