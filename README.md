# Fintech complaint copilot

Reads a consumer complaint, triages it with a locally served fine-tuned model, retrieves the
relevant policy clauses and the customer's transactions, recalls similar settled cases, and
drafts a cited resolution note that a human analyst approves.

Built with Google ADK (multi-agent), a custom MCP server, pgvector long-term memory, a QLoRA
fine-tuned Qwen3.5-2B served on CPU, MLflow and GitHub Actions eval gates.

> Status: under construction (Phase 1 done: data layer). Results tables land here as runs complete.

## Quick start (dev)

```bash
cp .env.example .env      # add GOOGLE_API_KEY
make setup                # deps, docker services, migrations, seed, policy ingestion
make test test-int
```

| Service | URL |
| --- | --- |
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
