# Phase 1: Data layer and infra

**Goal:** every data source the agent will use exists locally and in CI and is reproducible from
a clean clone: the Postgres bank with least-privilege access, the policy corpus in Qdrant with
stable chunk ids, and an MLflow server to log to.

**Depends on:** Phase 0.
**Effort:** about 10 h.

## Design

### Services (`docker-compose.yml`)

| Service | Image | Port | Limit | Notes |
| --- | --- | --- | --- | --- |
| `postgres` | `pgvector/pgvector:pg16` | 5432 | 768 MB | `shared_buffers=128MB`; `infra/postgres/01-init.sql` creates the `mlflow` DB and the `vector` extension |
| `qdrant` | `qdrant/qdrant:v1.20.4` (bumped from v1.15.4 on 2026-12-21 to match qdrant-client 1.20) | 6333 | 768 MB | Named volume |
| `mlflow` | `infra/mlflow/Dockerfile` (`python:3.12-slim` + `mlflow` 3 + `psycopg`) | 5000 | 768 MB | Postgres backend store, artifacts in `./mlartifacts`, `--workers 1`, `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`, `--allowed-hosts` set for host and container access |

### Schema (Alembic)

- `0001` core tables. Compared with the spec: `amount_usd` (always positive) plus a `direction`
  column (`debit`/`credit`); channels `card, ach, p2p, atm, online, fee`; `related_txn_id` links
  a reversal to its original; `disputes.reason`; `cases.created_at`, plus `processing` and
  `failed` statuses; CHECK constraints enforce the `CUST-\d{6}` and `TXN-[0-9A-F]{10}` id formats.
- `0002` `memory_episodic` and `memory_semantic` with `VECTOR(384)` and an HNSW cosine index.
- `0003` masked views and roles:
  - `v_customer_profile` (no `full_name`), `v_accounts`, `v_transactions` (joined with
    `customer_id`, `product`, `account_last4`), `v_disputes` (joined with the amount and merchant).
  - `copilot_ro`: SELECT on the four views only, `statement_timeout=2s`,
    `default_transaction_read_only=on`.
  - `copilot_audit`: INSERT on `audit_log` and USAGE on its sequence only.
  - Passwords come from `COPILOT_RO_PASSWORD` and `COPILOT_AUDIT_PASSWORD` (local defaults otherwise).

### Synthetic bank (`src/datagen/synthetic.py`)

- One `random.Random(42)` and Faker seeded with 42. Everything is generated relative to a fixed
  `AS_OF = 2026-12-15T12:00Z` with 180 days of history, so runs are byte-identical.
- Products per customer: checking 85%, card 60%, wallet 40%, loan 25%. Monthly volumes: checking
  10, card 7, wallet 4; biweekly payroll; monthly card payments and loan autopay.
- Status mix on debits: 2.4% failed, 1.3% reversed, 0.4% pending, giving about 3% of all rows
  failed or reversed. Organic failed P2P transfers and reversed charges get a linked reversal
  credit; about 0.2% of card debits get a dispute.
- `txn_id` comes from a bijective scramble of a counter (`i * odd mod 2^40`), so ids look random
  and never collide.
- **Planted scenarios** use a separate generator (seed 1042, id offset 9,000,000), so their ground
  truth does not depend on how many organic customers are generated:

| Scenario | Customers | What is planted |
| --- | --- | --- |
| `failed_transfer_not_reversed` | `CUST-901001..006` | Failed P2P debit, "funds debited", no reversal row |
| `duplicate_card_charge` | `CUST-902001..006` | Two identical card debits 40–180 s apart; half have an open dispute |
| `late_fee_dispute` | `CUST-903001..006` | Payment around the due date, $32 late fee, interest charge |
| `loan_autopay_returned` | `CUST-904001..006` | Two returned ACH autopays 3 days apart, each followed by a $25 fee |

### Policy corpus

- `scripts/fetch_regulations.py` pulls 21 sections from the eCFR versioner API (with gzip,
  which the API requires): Reg E 1005.6/.10/.11/.18/.33, Reg Z 1026.10/.12/.13/.52–.55,
  12 CFR 1041.8/.9, Reg F 1006.6/.14/.18/.34/.38, Reg V 1022.42/.43. Top-level paragraphs
  `(a)`, `(b)`, … with italic captions become `##` headings.
- 13 internal policies (IP-01 … IP-13) for a fictional lender. Their numbers (refund authority
  $500/$2,500, $32/$41 late fees, $25 returned-payment fee, 2-business-day auto-reversal) are
  aligned with the planted scenarios.
- Front matter: `doc_id`, `title`, `source` (`cfpb_reg`/`internal_policy`), `products`, `source_url`.

### Chunking and ingestion

- Split by `##` heading, then token windows of at most 260 bge tokens with 40 overlap, capped at
  1,200 characters. A cut moves back to a paragraph break, otherwise a sentence end, within the
  last third of the window.
- `chunk_id = <doc_id>:<sha1(doc_id|section|position)[:10]>`. `corpus/chunk_manifest.jsonl`
  pins ids and text hashes, and CI fails on unexpected drift.
- Embeddings: fastembed `BAAI/bge-small-en-v1.5` (dense, 384, cosine) and `Qdrant/bm25`
  (sparse, IDF modifier), computed on `"<title> | <section>\n<text>"`. Models are cached in
  `~/.cache/fastembed`.
- Qdrant collection `policies`: named vectors `dense` and `sparse`, one segment, keyword payload
  indexes on `chunk_id`, `doc_id`, `source` and `product` (`product` is an array).

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P1.1 | Compose file, MLflow image, Postgres init script | All three services healthy; MLflow API answers on 5000 |
| P1.2 | Fix the MLflow OOM (disable job runners, one worker) | MLflow stable at about 375 MB |
| P1.3 | Alembic setup (`alembic.ini`, `env.py` reading `DATABASE_URL`) | `alembic upgrade head` and `downgrade base` both work |
| P1.4 | Migration 0001 core tables | Tables and CHECK constraints present |
| P1.5 | Migration 0002 memory tables | HNSW index created |
| P1.6 | Migration 0003 views and roles | `copilot_ro` reads views but is refused on base tables; `copilot_audit` can only insert |
| P1.7 | Synthetic generator with planted scenarios | Deterministic; about 210k transactions; failed + reversed share 2–4% |
| P1.8 | `scripts/seed.py` (COPY, `--fixtures`), writes `eval/scenarios.json` | Full seed under 90 s; fixture seed identical scenarios |
| P1.9 | `scripts/fetch_regulations.py` and 21 regulation markdown files | Files committed with front matter and `##` sections |
| P1.10 | 13 internal policies | Products and amounts consistent with the scenarios |
| P1.11 | `src/common/corpus.py` chunker | Stable ids; limits respected; unit tested |
| P1.12 | `src/common/embeddings.py` | Dense and sparse embeddings on CPU; durable model cache |
| P1.13 | `scripts/ingest_policies.py` with manifest check | 341 chunks loaded; `--check` passes |
| P1.14 | Unit tests (generator, chunker) and integration tests (roles, views, scenarios) | All pass locally and in CI |
| P1.15 | CI `integration` job with Postgres and Qdrant services | Green on GitHub |
| P1.16 | `docs/environment.md` with measured RAM and timings; README and ADR updates | Committed |

## Results

- RAM: Postgres 109 MB, Qdrant 51 MB, MLflow 374 MB; about 535 MB total.
- Full seed: 2,024 customers, 4,316 accounts, 211,388 transactions, 220 disputes in about 55 s; DB size 53 MB.
- Ingestion: 34 docs, 341 chunks (average 164 tokens, maximum 1,199 chars) in about 60 s.
- Hybrid smoke test: the right policy section came back near the top for four sample complaints.

## Gate

- Services fit inside the 11 GB WSL limit.
- Seed and ingestion run; chunk ids stable across runs.
- CI green (lint, unit, integration).
