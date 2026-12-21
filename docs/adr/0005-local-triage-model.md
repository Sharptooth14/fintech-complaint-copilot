# ADR 0005: Qwen3.5-4B local model for triage only; Gemini for multi-step reasoning

- Status: accepted
- Date: 2026-12-21

## Context

Triage turns one redacted complaint into one `TriageResult` JSON object: a classification
with a fixed schema, run on every case. The investigator and drafter call tools, read policy
text and write cited prose over several steps. The plan was a fine-tuned **Qwen3.5-2B** for
triage, served by llama.cpp on a CPU-only laptop (i5-8250U), and Gemini for the rest.

A second development laptop has an RTX 3060 Laptop GPU with 6 GB of VRAM. On it the 2B was
idle most of the time (0.42 s median), so the bigger models in the same family were run through
the same serving benchmark (20 complaints, schema on; [docs/serving.md](../serving.md#model-size-2026-12-21)):

| Stock model | GPU median / p95 | CPU median / p95 | VRAM | Product / urgency / reg. hint |
| --- | --- | --- | --- | --- |
| Qwen3.5-2B Q4_K_M | 0.42 / 0.60 s | 4.6 / 7.9 s | 1.45 GB | 65 / 65–70 / 65% |
| Qwen3.5-4B Q4_K_M | 0.94 / 1.06 s | 11.9 / 20.3 s | 2.9 GB | 90 / 85 / 75–85% |
| Qwen3.5-9B Q3_K_M | 1.40 / 1.57 s | 25.6 / 35.1 s | 4.4 GB | 85 / 80–85 / 90% |

## Decision

1. **A local model does triage only.** Triage is high-volume, schema-bound and cheap to
   evaluate, so a small fine-tuned model can match a large one on it and keeps complaint text off
   third-party APIs for that step. Multi-step tool use and cited drafting stay on Gemini.
2. **The triage model is Qwen3.5-4B** (base for the Phase 6 fine-tune; stock
   `unsloth/Qwen3.5-4B-GGUF` Q4_K_M until then), served by llama.cpp b13565 with all layers on
   the GPU when there is one (`TRIAGE_GPU_LAYERS`, default auto) and on 4 CPU threads otherwise.

## Alternatives considered

- **Qwen3.5-2B (the plan).** Fastest and fits any CPU, but the stock 4B is 20–25 points better
  on product and urgency in the same benchmark. Kept as the fallback if a CPU-only target must
  meet the 20 s budget at p95.
- **Qwen3.5-9B.** As accurate as the 4B on this small set and fits 6 GB at Q3_K_M/IQ4_XS, but
  QLoRA on it does not fit 6 GB (Colab only), it leaves little VRAM headroom, and on CPU it is
  unusable (26 s median), which rules it out for CI and the CPU-only laptop.
- **Other models already on disk** (Gemma 2 9B, Llama 3 8B, Qwen2.5-3B, Qwen3-1.7B). Older
  generations, other licences or no GGUF; switching family would redo the template, thinking-mode
  and export checks for no measured gain.
- **Gemini for triage too.** Works today (it is the fallback), but uses quota on every case and
  sends every complaint out; the fine-tune is also part of what this project demonstrates.

## Consequences

- The Phase 6 base, HF repo name (`complaint-triage-qwen3.5-4b-gguf`) and baselines change to
  the 4B. QLoRA on a 4B still fits a free Colab T4, and also this 6 GB GPU.
- CPU-only serving is borderline: on the i5-8250U the 4B is estimated near a 24 s median
  (measured 11.9 s / 20.3 s p95 on the i5-11300H). A shorter prompt after fine-tuning (P6.16) or
  the 2B fallback covers it; the promotion rule's latency check (P6.17) will show it.
- CI's `model-regression` job runs the 4B on CPU runners: about 12–25 s per complaint, roughly
  4–8 minutes for the 20-example slice.
- The 20-complaint benchmark is too small to rank the 4B against the 9B; the 600-example test
  set in Phase 6 is where the stock and fine-tuned models are compared properly.
