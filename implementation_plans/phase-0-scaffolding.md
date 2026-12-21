# Phase 0: Scaffolding

**Goal:** an empty but production-shaped repo where every later phase only adds code: one
dependency manager, one config system, linting and secret scanning on every commit, and CI that
is green from the first push.

**Depends on:** nothing.
**Effort:** about 2 h.

## Design

| Concern | Choice | Why |
| --- | --- | --- |
| Python | 3.12 via `uv` (`.python-version`) | System Python is 3.14; ADK, torch-free ML libs and ONNX runtime wheels target 3.12 |
| Packaging | One `pyproject.toml`, hatchling, packages under `src/` | One lockfile (`uv.lock`) for app, MCP server, scripts and tests |
| Config | `pydantic-settings` `Settings` in `src/common/config.py`, read from env and `.env` | Switching models or endpoints needs no code change (spec requirement) |
| Lint/type | ruff (lint + format, line length 100), mypy strict with the pydantic plugin | Same checks locally (pre-commit) and in CI |
| Secrets | `detect-secrets` with a committed `.secrets.baseline` | The only allowed entries are the local-only DB placeholders |
| Raw data guard | A pre-commit hook of type `fail` on `data/(raw|interim|processed)/` | Raw data must never be committed |

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P0.1 | `git init -b main`, SSH remote `origin` | `git ls-remote origin` works with the user's SSH key |
| P0.2 | Directory layout from the spec (`src/{copilot,mcp_server,memory,api,common}`, `migrations/`, `prompts/`, `notebooks/`, `scripts/`, `eval/*`, `tests/{unit,contract,integration}`, `data/*`, `models/`, `infra/`, `docs/adr/`, `.github/workflows/`) | Matches the spec layout |
| P0.3 | `pyproject.toml` with dev group (ruff, mypy, pytest, pytest-cov, pre-commit), ruff/mypy/pytest/coverage config (coverage gate 80%) | `uv sync` succeeds; `uv.lock` committed |
| P0.4 | `src/common/config.py` with every model, endpoint, DSN and guardrail limit; `get_settings()` cached | Unit tests cover defaults, env override and that the API key is a `SecretStr` |
| P0.5 | `.env.example` documenting every variable; `.gitignore` for `.env`, data, GGUF, `mlruns`, caches | `.env` cannot be committed |
| P0.6 | `.pre-commit-config.yaml`: hygiene hooks, detect-secrets, raw-data guard, ruff, ruff-format, mypy | `pre-commit run --all-files` passes |
| P0.7 | `Makefile` targets for install, hooks, lint, fmt, test | `make lint test` passes |
| P0.8 | `.github/workflows/ci.yml` with `lint` (ruff, format check, mypy, detect-secrets, raw-data guard) and `unit` (pytest + coverage) | Green on GitHub |
| P0.9 | ADR 0001 (framing, products, data versioning, models, identity, spec corrections) | Committed under `docs/adr/` |
| P0.10 | README stub with quick start and data provenance note | Committed |

## Gate

- CI green on GitHub for the first commit.
