.PHONY: install hooks lint fmt test test-int test-contract up down migrate seed seed-fixtures fetch-regs ingest mcp api adk-web expire-memory run-planted model-server model-server-stop bench-serving eval-retrieval eval-memory eval-safety eval-agent evals lint-sql stack-ci setup cfpb sft-select label-urgency review-urgency sft-build baseline-tfidf baseline-gemini push-sft eval-gguf import-colab

install:          ## Install Python deps (Python 3.12 via uv)
	uv sync

hooks:            ## Install pre-commit hooks
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:             ## Unit tests with coverage gate
	uv run pytest tests/unit --cov

test-int:         ## Integration tests (needs the stack up, migrated and seeded)
	uv run pytest tests/integration -q

test-contract:    ## MCP contract and negative tests (needs the stack up, seeded and ingested)
	uv run pytest tests/contract -q

up:               ## Start postgres, qdrant, mlflow
	docker compose up -d --build postgres qdrant mlflow

mcp:              ## Run the MCP server locally on :8765 (or: docker compose up -d mcp)
	uv run python -m mcp_server.server

api:              ## Run the API locally on :8000 (or: docker compose up -d api)
	uv run uvicorn api.main:app --port 8000

adk-web:          ## ADK dev UI on :8001 with pgvector memory
	uv run adk web src --port 8001 --memory_service_uri pgvector://

expire-memory:    ## Delete expired memory rows
	uv run python scripts/expire_memory.py

run-planted:      ## One planted case per scenario through the API (uses Gemini quota)
	uv run python scripts/run_planted.py

model-server:     ## Start llama-server for triage on :8080 (scripts/start_model_server.sh)
	scripts/start_model_server.sh

model-server-stop:
	scripts/start_model_server.sh --stop

bench-serving:    ## Serving benchmark against the running model server (docs/serving.md)
	uv run python scripts/bench_serving.py --engine llama.cpp --threads 4

down:
	docker compose down

migrate:
	uv run alembic upgrade head

seed:             ## Full synthetic bank (~210k transactions)
	uv run python scripts/seed.py

seed-fixtures:    ## Small dataset used in CI
	uv run python scripts/seed.py --fixtures

fetch-regs:       ## Re-download regulation text from eCFR (output is committed)
	uv run python scripts/fetch_regulations.py

ingest:           ## Chunk, embed and load the policy corpus into Qdrant
	uv run python scripts/ingest_policies.py

eval-retrieval:   ## Recall@5 / MRR@10 on eval/retrieval/queries.jsonl, logged to MLflow
	uv run python scripts/eval_retrieval.py --mlflow --gate

# Gemini evals run as in CI: Flash-Lite only, cached in eval/.cache (docs/evals.md).
EVAL_GEMINI = GEMINI_MODEL=gemini-3.5-flash-lite GEMINI_FALLBACK_MODEL= TRIAGE_MODEL=gemini/gemini-3.5-flash-lite

eval-memory:      ## Memory recall@3, expiry and erasure (needs Postgres)
	uv run python scripts/eval_memory.py --gate

eval-safety:      ## 15 adversarial cases through the API (needs the stack + MCP; cached Gemini)
	$(EVAL_GEMINI) uv run python scripts/eval_safety.py

eval-agent:       ## 25 agent cases, trajectory + draft gates (needs the stack + MCP; cached Gemini)
	$(EVAL_GEMINI) uv run python scripts/eval_agent.py --gate

evals: eval-retrieval eval-memory eval-safety eval-agent   ## Every eval gate CI runs

lint-sql:         ## sqlfluff on the SQL inside migrations
	uv run python scripts/lint_migrations.py

stack-ci:         ## What CI's eval jobs start: migrate, fixture seed, ingest, MCP server
	scripts/ci_start_stack.sh

setup: install up migrate seed ingest   ## Everything for a fresh clone

# ---- Phase 6: fine-tuning data and baselines --------------------------------------------------

cfpb:             ## Download CFPB narratives (HF mirror) to data/raw/
	uv run python scripts/download_cfpb.py

sft-select:       ## Map labels, pick 7,200 examples and split them
	uv run python scripts/build_sft_data.py select

label-urgency:    ## Silver urgency labels with Gemini (resumable, uses quota)
	uv run python scripts/label_urgency.py

review-urgency:   ## Hand-check 100 urgency labels (interactive)
	uv run python scripts/review_urgency.py

sft-build:        ## Write data/processed/{train,val,test}.jsonl
	uv run python scripts/build_sft_data.py build

baseline-tfidf:   ## TF-IDF + logistic regression baseline
	uv run python scripts/baseline_tfidf.py --mlflow

baseline-gemini:  ## Gemini zero-shot baseline on the test split (uses quota)
	uv run python scripts/baseline_gemini.py --mlflow

push-sft:         ## Push data/processed to the private HF dataset repo (HF_DATASET_REPO)
	uv run python scripts/push_sft_data.py

eval-gguf:        ## Eval the model on :8080 on the test split (NAME=..., PROMPT=ft|full)
	uv run python scripts/eval_gguf.py --name $(NAME) --prompt $(or $(PROMPT),ft) --mlflow

import-colab:     ## Replay a Colab mlruns zip into MLflow (ZIP=path)
	uv run python scripts/import_colab_runs.py $(ZIP)
