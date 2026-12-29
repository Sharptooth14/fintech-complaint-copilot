# Fintech complaint copilot

Reads a consumer complaint, triages it with a locally served fine-tuned model, retrieves the
relevant policy clauses and the customer's transactions, recalls similar settled cases, and
drafts a cited resolution note that a human analyst approves.

Built with Google ADK (multi-agent), a custom MCP server, pgvector long-term memory, a QLoRA
fine-tuned Qwen3.5-4B served by llama.cpp (GPU when present, CPU otherwise), MLflow and GitHub
Actions eval gates.

> Status: under construction (Phases 1–5 done: data layer, MCP server, serving spike, agent/memory/API, eval gates; Phase 6 fine-tune shipped). Results tables land here as runs complete.

## Quick start (dev)

```bash
cp .env.example .env      # add GOOGLE_API_KEY
make setup                # deps, docker services, migrations, seed, policy ingestion
docker compose up -d mcp  # MCP server on :8765
make test test-int test-contract
make eval-retrieval       # Recall@5 / MRR@10, logged to MLflow
make model-server         # llama-server on :8080 (GGUF download: docs/serving.md)
```

| Service | URL |
| --- | --- |
| MCP server (`copilot-tools`) | http://localhost:8765/mcp, health at `/health` |
| Triage model server (`llama-server`) | http://localhost:8080/v1 |
| MLflow | http://localhost:5000 |
| Qdrant dashboard | http://localhost:6333/dashboard |
| Postgres | localhost:5432 (`copilot` / `copilot`, local only) |

## Data

Complaint narratives come from the public CFPB Consumer Complaint Database. All customer and
transaction data is synthetic (Faker, seed 42). The project uses US framing (USD, Reg E/Z,
FCRA, FDCPA); see [ADR 0001](docs/adr/0001-scope-and-framing.md).

The policy corpus (`corpus/`) has 21 sections of Reg E, Reg Z, the payday rule's payment
provisions (12 CFR 1041), Reg F and Reg V, fetched from eCFR, plus 13 internal policies written
for a fictional lender. Measured resource use is in [docs/environment.md](docs/environment.md).

## Results so far

| What | Result | Details |
| --- | --- | --- |
| Policy retrieval (60 labelled queries) | Recall@5 0.867, MRR@10 0.863 (hybrid dense + BM25, deterministic RRF) | [docs/retrieval.md](docs/retrieval.md) |
| MCP tool latency (container, CPU) | search p50 26 ms; named query p50 11 ms | [docs/mcp.md](docs/mcp.md) |
| Triage serving, stock Qwen3.5-2B Q4_K_M on a 4-core i5-8250U | llama.cpp: median 9.7 s, p95 18–19 s, 2.0 GB · Magnitude 0.3.47: median 12–15 s, p95 21–24 s, 2.5 GB · llama.cpp ships | [docs/serving.md](docs/serving.md) |
| Triage model size, stock Qwen3.5 on an RTX 3060 Laptop (6 GB) | 2B: 0.42 s, product 65% · **4B: 0.94 s, product 90%, 2.9 GB VRAM** · 9B Q3_K_M: 1.40 s, 85% · 4B on CPU: 11.9 s median · 4B ships | [docs/serving.md](docs/serving.md#model-size-2026-12-21) |
| Triage fine-tune, QLoRA Qwen3.5-4B, merged Q4_K_M (600 test complaints) | Product macro-F1 **0.826** (5-shot base 0.775) · issue **0.448** (0.307) · urgency acc. 0.845 (0.710) · JSON 100% · 0.86 s median on the RTX 3060 | [docs/finetune.md](docs/finetune.md) |

Design decisions: [ADR 0001](docs/adr/0001-scope-and-framing.md) (scope and framing),
[ADR 0002](docs/adr/0002-named-queries-over-text-to-sql.md) (named queries over text-to-SQL),
[ADR 0005](docs/adr/0005-local-triage-model.md) (Qwen3.5-4B local model for triage only).
