# Fintech complaint copilot

Reads a consumer complaint, triages it with a locally served fine-tuned model, retrieves the
relevant policy clauses and the customer's transactions, recalls similar settled cases, and
drafts a cited resolution note that a human analyst approves.

Built with Google ADK (multi-agent), a custom MCP server, pgvector long-term memory, a QLoRA
fine-tuned Qwen3.5-2B served on CPU, MLflow and GitHub Actions eval gates.

> Status: under construction (Phases 1–2 done: data layer, MCP server). Results tables land here as runs complete.

## Quick start (dev)

```bash
cp .env.example .env      # add GOOGLE_API_KEY
make setup                # deps, docker services, migrations, seed, policy ingestion
docker compose up -d mcp  # MCP server on :8765
make test test-int test-contract
make eval-retrieval       # Recall@5 / MRR@10, logged to MLflow
```

| Service | URL |
| --- | --- |
| MCP server (`copilot-tools`) | http://localhost:8765/mcp, health at `/health` |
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

Design decisions: [ADR 0001](docs/adr/0001-scope-and-framing.md) (scope and framing),
[ADR 0002](docs/adr/0002-named-queries-over-text-to-sql.md) (named queries over text-to-SQL).
