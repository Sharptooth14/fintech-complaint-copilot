# Phase 3: Serving spike (Magnitude vs llama.cpp)

**Goal:** decide, with measurements on this laptop, which engine serves the triage GGUF:
Magnitude CLI or llama.cpp `llama-server`. Both must expose an OpenAI-compatible endpoint that
ADK reaches through `LiteLlm`, so the choice changes only `TRIAGE_API_BASE`.

**Depends on:** Phase 1 (MLflow up). Runs alongside Phase 2.
**Effort:** about 4 h (time-boxed; if Magnitude blocks for more than 2 h, record why and ship llama.cpp).

## Design

### Test model

Stock Qwen3.5-2B GGUF at Q4_K_M from Hugging Face (the fine-tuned model doesn't exist yet). If no
Qwen3.5-2B GGUF exists or llama.cpp doesn't support its architecture, use Qwen3-1.7B Q4_K_M
as a stand-in and record it as an open question for Phase 6.

### Benchmark workload

- 20 complaints: real CFPB narratives if the Phase 6 download has started, otherwise 20 written
  test complaints of 150–700 tokens (`eval/serving/bench_complaints.jsonl`, committed).
- The prompt is the same triage system prompt and JSON instruction that Phase 4 will use
  (draft version), `temperature=0`, `max_tokens=120`.
- Run 3 warm-up requests first (exclude them), then the 20 timed requests one at a time.

### Metrics (`scripts/bench_serving.py`)

| Metric | How |
| --- | --- |
| Prompt tokens/s, generation tokens/s | llama-server returns `timings` in the response; for Magnitude, use its own field if present, otherwise usage tokens ÷ wall time split by time to first token (streaming) |
| Median and p95 latency | Wall clock per request |
| Peak RAM | `psutil` sampling of the server process RSS every 200 ms |
| JSON validity | Pydantic `TriageResult` (draft) parse rate |
| Constrained output | Whether a JSON schema/grammar is accepted (`response_format` with `json_schema`) |

### Matrix

| Engine | Threads | Constrained JSON |
| --- | --- | --- |
| llama.cpp | 4, 8 | off, on |
| Magnitude | default (and 4/8 if configurable) | on if supported |

Hyperthreads often don't help memory-bound decoding on this CPU, so 4 vs 8 threads is worth
measuring. Watch for thermal throttling: record CPU temperature/frequency if available and keep
the laptop on power.

### MLflow

Experiment `serving-bench`. One run per matrix cell; params `engine`, `model`, `quant`,
`threads`, `ctx`, `grammar`; metrics as above; artifact = the raw per-request JSONL.

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P3.1 | Install Node LTS check; `npm i -g @magnitudedev/cli`; `magnitude setup`; save the hardware report to `docs/hardware_profile.md` | Report committed |
| P3.2 | Find the stock GGUF on Hugging Face; download to `models/` (gitignored); note the exact repo and file | Recorded in `docs/serving.md` |
| P3.3 | `magnitude model add` the GGUF; find the OpenAI base URL and port (`magnitude docs`) | `curl /v1/models` and one `chat/completions` succeed |
| P3.4 | Build `llama-server` (CPU, AVX2) or install a release binary; run `-m <gguf> -c 2048 -t 8 --host 0.0.0.0 --port 8080` | `curl /v1/models` and `chat/completions` succeed |
| P3.5 | Same request through ADK `LiteLlm(model="openai/<name>", api_base=..., api_key="not-needed")` against both engines | Response parsed in a short Python script |
| P3.6 | Write `eval/serving/bench_complaints.jsonl` (20 complaints) and the draft triage prompt in `prompts/triage.md` | Committed |
| P3.7 | `scripts/bench_serving.py` (engine-agnostic, OpenAI API, psutil RAM sampler, MLflow logging) | Runs against both engines |
| P3.8 | Run the matrix; log to MLflow | All runs visible in `serving-bench` |
| P3.9 | Comparison table and decision in `docs/serving.md`; update `.env.example` with the chosen `TRIAGE_API_BASE` | Committed |
| P3.10 | `scripts/start_model_server.sh` for the chosen engine (used locally and by CI's `ci_start_stack.sh`) | Starts the server and waits for `/v1/models` |

## Pass criteria (from the spec)

Magnitude ships only if all three hold: (1) our own GGUF loads, (2) the endpoint answers OpenAI-format
requests, (3) median triage latency ≤ 20 s. Otherwise llama.cpp ships, and the comparison stays
in the README either way.

## Risks

| Risk | Mitigation |
| --- | --- |
| Magnitude is young (CLI 0.2.x) and its endpoint or model loading differs | Time-box; llama.cpp is the fallback with an identical `LiteLlm` config |
| Qwen3.5 architecture not supported in llama.cpp or Unsloth GGUF export | Use Qwen3-1.7B / Qwen3.5-0.8B for the spike; open question for Phase 6 |
| WSL memory pressure with the full stack running | Measure peak RAM with all compose services up |

## Gate

- Engine chosen, with the benchmark logged to MLflow and the decision written in `docs/serving.md`.
