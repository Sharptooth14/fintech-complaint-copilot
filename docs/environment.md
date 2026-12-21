# Environment and measured resource use

Laptop: Intel i5-8250U (4 cores / 8 threads), 16 GB RAM, no GPU, Windows + WSL2 (Ubuntu 24.04),
WSL memory capped at about 11 GB.

## Measured memory (2026-12-21, idle after seed and ingestion)

| Service | Measured RSS | Container limit | Spec estimate |
| --- | --- | --- | --- |
| Postgres 16 + pgvector (full seed, 53 MB database) | 109 MB | 768 MB | 0.5 GB |
| Qdrant 1.20.4 (341 policy chunks + experiment collection; measured 2026-12-21) | 58 MB | 768 MB | 0.5 GB |
| MLflow 3 server (1 worker, job runners off) | 374 MB | 768 MB | 0.3 GB |
| MCP server (embedding models loaded, after 60 calls; measured 2026-12-21, Phase 2) | 307 MB | 768 MB | — |
| **Total** | **~855 MB** | | 1.3 GB |

Still to add: API, triage model server (Phase 3–4).

## Notes

- **MLflow job runners.** MLflow 3 starts about 8 huey job-runner processes by default (about
  500 MB in total), and the container was OOM-killed at 768 MB. `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`
  turns them off; scorers and judges run from client scripts instead. `--workers 1` keeps one
  web worker.
- **Qdrant segments.** Creating a collection with the default segment count (one per CPU)
  took about 32 s on the Docker Desktop volume. The `policies` collection uses one segment.
- **Timings.** Full seed (about 211k transactions) takes about 55 s. Policy ingestion (341
  chunks, dense + BM25 on CPU) takes about 60 s.
