# Hardware profile

The laptop every local number in this repo was measured on (Phase 3, 2026-12-21).

## Machine

| Item | Value |
| --- | --- |
| CPU | Intel Core i5-8250U (Kaby Lake R), 4 cores / 8 threads, 1.6 GHz base |
| Caches | L1d 128 KiB · L2 1 MiB · L3 6 MiB |
| SIMD | AVX2, FMA, F16C (no AVX-512, no AVX-VNNI) |
| GPU | None usable for inference (integrated graphics; no CUDA in WSL) |
| Memory | 11 GB visible to WSL2, 4 GB swap |
| OS | Windows + WSL2 (kernel 6.18), Ubuntu 26.04.1 LTS |
| Storage | 1 TB virtual disk, about 700 GB free |
| Docker stack | Postgres, Qdrant, MLflow, MCP server: about 850 MB together |

The spec assumed Ubuntu 24.04; this WSL image is 26.04. The minimal image has no C compiler and
no `libgomp1`, which is why llama.cpp runs from the prebuilt release (see `docs/serving.md`).

## Magnitude's report

Magnitude 0.3.47 has no `magnitude setup` command any more (the spec describes an older CLI); the
machine profile is `magnitude hardware`, which needs `magnitude serve` running:

```text
Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz
  Linux · x86-64 · CPU inference on 4 cores, 8 logical CPUs
  11 GB system memory
  GPU unavailable: cuda: device unavailable: CUDA driver unavailable: libcuda.so.1: cannot open shared object file: No such file or directory
```

`magnitude hardware --json` adds `cpuPoolCores: 4` (it uses physical cores only, which agrees with
the llama.cpp thread measurements), about 7.9 GB of memory available with the Docker stack up, and
no accelerators. Memory limits are automatic (`magnitude memory show`).

## What it means for serving

- Decoding is memory-bandwidth bound: a 1.2 GB Q4_K_M model generates about 9 tokens/s on 4
  threads and gets slower with 8 (hyperthreads contend for the same cores and memory).
- Prompt processing runs at about 40–50 tokens/s, so prompt length, not output length, sets
  triage latency. Keeping the system prompt cached between requests matters more than anything
  else.
- With about 2 GB for the model server, the full stack (Docker services, model server, API)
  stays under about 5 GB of the 11 GB.
