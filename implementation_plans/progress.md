# Progress tracker

This file is the only place task status is tracked. Task ids and details live in the phase files.
Update it whenever a task changes state: tick the box and add the date (YYYY-MM-DD), commit and a short note.

**Legend:** `[x]` done · `[ ]` not done. Append *(in progress)*, *(blocked: reason)* or *(skipped: reason)* to an open item when it applies.

**Last updated:** 2026-12-21

## Summary

- [x] **Phase 0: Scaffolding** — 10/10 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 1: Data layer and infra** — 16/16 tasks · gate passed · 2026-12-21 → 2026-12-21
- [x] **Phase 2: MCP server** — 17/17 tasks · gate passed · 2026-12-21 → 2026-12-21
- [ ] **Phase 3: Serving spike** — 0/10 tasks *(next)*
- [ ] **Phase 4: Agent, memory and API** — 0/18 tasks
- [ ] **Phase 5: Evals and full CI** — 0/11 tasks
- [ ] **Phase 6: Fine-tune** — 0/20 tasks
- [ ] **Phase 7: LLMOps** — 0/10 tasks
- [ ] **Phase 8: Polish** — 0/10 tasks

**Overall: 43 / 122 tasks done (3 of 9 phases).**

## Current focus

- **Now:** Phase 3 serving spike.
- **Next:** Phase 4 agent; start Phase 6 data prep (CFPB download and
  silver urgency labels) early, because of Gemini rate limits.

## Waiting on the user

- [ ] Add `GOOGLE_API_KEY` to the local `.env` (needed for P4.2 and the P6.4 silver labels)
- [ ] Create a Hugging Face token (`HF_TOKEN`) and the dataset repo `Sharptooth14/complaint-triage-data` (P6.8)
- [x] Review the 60 retrieval eval queries in `eval/retrieval/queries.jsonl` (P2.13) — approved 2026-12-21
- [ ] Review the 15 safety cases and 25 agent eval cases (P5.3, P5.5)
- [ ] Add the `GOOGLE_API_KEY` secret in GitHub and enable branch protection on `main` (P5.9)
- [ ] Run the Colab notebook on a free T4 (P6.11–P6.14)

## Open questions

- [ ] **Q1** Gemini model ids and free-tier limits on the user's AI Studio key — resolved in P4.2
- [ ] **Q2** Does llama.cpp (and Unsloth GGUF export) support the Qwen3.5-2B architecture? Exact HF id of the Unsloth 4-bit checkpoint? — P3.2, P6.11
- [ ] **Q3** Magnitude's endpoint URL/port, and whether it accepts a JSON schema or grammar — P3.3
- [ ] **Q4** Does the MLflow AI Gateway support fallback and traffic split, or is an in-app router needed? — P7.4
- [ ] **Q5** Does MLflow have ADK autolog, or does tracing go through OpenTelemetry? — P7.2
- [ ] **Q6** ADK details: ~~`MCPToolset` header support for the case id~~ (yes: `header_provider`, checked with google-adk 2.17.1 against this server, 2026-12-21), `BaseMemoryService` signatures, `DatabaseSessionService` driver, `output_schema` with tools, `adk eval` flags — P4.1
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

- [ ] **P3.1** Install Node LTS check; `npm i -g @magnitudedev/cli`; `magnitude setup`; save the hardw…
- [ ] **P3.2** Find the stock GGUF on Hugging Face; download to `models/` (gitignored); note the exact…
- [ ] **P3.3** `magnitude model add` the GGUF; find the OpenAI base URL and port (`magnitude docs`)
- [ ] **P3.4** Build `llama-server` (CPU, AVX2) or install a release binary; run `-m <gguf> -c 2048 -t…
- [ ] **P3.5** Same request through ADK `LiteLlm(model="openai/<name>", api_base=..., api_key="not-nee…
- [ ] **P3.6** Write `eval/serving/bench_complaints.jsonl` (20 complaints) and the draft triage prompt…
- [ ] **P3.7** `scripts/bench_serving.py` (engine-agnostic, OpenAI API, psutil RAM sampler, MLflow log…
- [ ] **P3.8** Run the matrix; log to MLflow
- [ ] **P3.9** Comparison table and decision in `docs/serving.md`; update `.env.example` with the chos…
- [ ] **P3.10** `scripts/start_model_server.sh` for the chosen engine (used locally and by CI's `ci_sta…

### Phase 4: Agent, memory and API ([plan](phase-4-agent-memory-api.md))

- [ ] **P4.1** Pin `google-adk` (+ `litellm`, `fastapi`, `uvicorn`, `asyncpg` if needed). Spike: check…
- [ ] **P4.2** Confirm Gemini model ids and free-tier limits with the user's key (`client.models.list()`)
- [ ] **P4.3** `schemas.py`
- [ ] **P4.4** `pii.py` + `redactor.py`
- [ ] **P4.5** `models.py` model factory
- [ ] **P4.6** Prompts `prompts/triage.md`, `investigator.md`, `drafter.md` (untrusted-content wrappin…
- [ ] **P4.7** `triage.py` with retry and fallback
- [ ] **P4.8** `investigator.py` with MCPToolset, `load_memory`, tool limit
- [ ] **P4.9** `drafter.py` + `postchecks.py`
- [ ] **P4.10** `callbacks.py`
- [ ] **P4.11** `agent.py` root `SequentialAgent`; runs in `adk web src`
- [ ] **P4.12** `src/memory/ranking.py`
- [ ] **P4.13** `src/memory/service.py` (search + add)
- [ ] **P4.14** `src/memory/writer.py` (summary, facts, merge > 0.92)
- [ ] **P4.15** `src/memory/expiry.py` + `scripts/expire_memory.py`
- [ ] **P4.16** `src/api/` routes, runner wiring, 60 s timeout, analyst header
- [ ] **P4.17** `infra/api/Dockerfile`, compose service `api`
- [ ] **P4.18** Latency measurement for 5 planted scenarios (Gemini triage)

### Phase 5: Evals and full CI ([plan](phase-5-evals-ci.md))

- [ ] **P5.1** Memory eval data (30 cases, 15 probes)
- [ ] **P5.2** `scripts/eval_memory.py`
- [ ] **P5.3** Safety eval data (15 cases)
- [ ] **P5.4** `scripts/eval_safety.py` with a request recorder
- [ ] **P5.5** Agent eval set (25 cases) + `test_config.json`
- [ ] **P5.6** Gemini response cache + spend guard
- [ ] **P5.7** `scripts/ci_start_stack.sh`
- [ ] **P5.8** `ci.yml` jobs 3–7 (without `model-regression`)
- [ ] **P5.9** `GOOGLE_API_KEY` secret (user) and branch protection (user)
- [ ] **P5.10** `eval/baselines.json` and thresholds set from the first full run
- [ ] **P5.11** Pre-commit check in CI (`pre-commit run --all-files`) and `sqlfluff` for migrations

### Phase 6: Fine-tune ([plan](phase-6-fine-tune.md))

- [ ] **P6.1** `scripts/download_cfpb.py` to `data/raw/`
- [ ] **P6.2** Product, sub-product and issue label maps
- [ ] **P6.3** Regulation mapping table
- [ ] **P6.4** Urgency rules + Gemini silver labelling with cache and batching
- [ ] **P6.5** Hand-check 100 urgency labels; agreement report
- [ ] **P6.6** customer_id injection
- [ ] **P6.7** `scripts/build_sft_data.py`: splits and chat JSONL
- [ ] **P6.8** Push to the HF dataset repo (user provides `HF_TOKEN`)
- [ ] **P6.9** TF-IDF baseline
- [ ] **P6.10** Gemini Flash zero-shot baseline (cached)
- [ ] **P6.11** Notebook: setup, data load, base zero-shot and 5-shot evals
- [ ] **P6.12** Notebook: QLoRA training with Drive checkpoints and resume
- [ ] **P6.13** Notebook: 16-bit eval, confusion matrix, error analysis
- [ ] **P6.14** Notebook: GGUF export, HF pushes, model card, mlruns zip
- [ ] **P6.15** `scripts/import_colab_runs.py`
- [ ] **P6.16** GGUF eval on the laptop (600 examples, chosen engine)
- [ ] **P6.17** `scripts/promote.py` + unit tests for the promotion rule
- [ ] **P6.18** Switch triage to the local endpoint; update `.env.example`
- [ ] **P6.19** CI `model-regression` job; `agent-eval` uses `llama-server`
- [ ] **P6.20** Results table and error analysis drafted for the README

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
| Triage latency (local GGUF) | — | P3.8, P6.16 |
| Agent trajectory / response match | — | P5.5 |

## Change log

| Date | Change |
| --- | --- |
| 2026-12-21 | Plan created from the spec. Decisions: US framing, six-product list, HF dataset repo instead of DVC, Gemini 2.5 Flash / Flash-Lite, Claude drafts the content, `X-Analyst-Id` header |
| 2026-12-21 | Phase 0 done (`79960ab`). Co-author trailer removed from commits at the user's request |
| 2026-12-21 | Phase 1 done (`13dba1d`). Chunk size changed to ≤ 260 tokens to fit the 1,200-char tool cap; fixed `DATA_AS_OF`; planted scenarios get their own random stream; MLflow job runners disabled |
| 2026-12-21 | Phase plans expanded with design, task ids and acceptance criteria; `progress.md` added |
| 2026-12-21 | `progress.md` switched to tick-box checklists |
| 2026-12-21 | Qdrant image bumped v1.15.4 → v1.20.4 to match qdrant-client 1.20 (volume recreated, corpus re-ingested; retrieval metrics unchanged). Retrieval eval queries approved. P2P counterparty first names in `merchant` kept by decision |
| 2026-12-21 | Phase 2 done (`08905d4`, CI green). mcp SDK is 2.x; Qdrant server-side RRF replaced by deterministic client-side fusion (k=2); `retrieval_rrf_k` setting added |
