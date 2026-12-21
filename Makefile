.PHONY: install hooks lint fmt test test-int up down migrate seed seed-fixtures fetch-regs ingest setup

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

up:               ## Start postgres, qdrant, mlflow
	docker compose up -d --build postgres qdrant mlflow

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

setup: install up migrate seed ingest   ## Everything for a fresh clone
