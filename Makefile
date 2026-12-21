.PHONY: install hooks lint test up down fmt

install:        ## Install Python deps (Python 3.12 via uv)
	uv sync

hooks:          ## Install pre-commit hooks
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest tests/unit --cov

up:             ## Start postgres, qdrant, mlflow (Phase 1)
	docker compose up -d postgres qdrant mlflow

down:
	docker compose down
