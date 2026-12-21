# Phase 6: Fine-tune (QLoRA on free Colab)

**Goal:** a QLoRA-fine-tuned Qwen3.5-4B ([ADR 0005](../docs/adr/0005-local-triage-model.md); the plan
was 2B until 2026-12-21) that turns a redacted complaint into one `TriageResult`
JSON object, and that, quantized to GGUF Q4_K_M on this laptop, beats the 5-shot base model on
product and issue macro-F1 with ≥ 99% valid JSON. It is registered in MLflow as `champion` and serves
triage locally.

**Depends on:** Phase 1 (label taxonomy), Phase 3 (serving engine), Phase 4 (triage prompt and
schema). Data prep (P6.1–P6.8) can start right after Phase 1.
**Effort:** 14–16 h (plus Colab wall time).

## Design

### Data pipeline (local, `scripts/build_sft_data.py`)

1. **Download** CFPB complaints with narratives (public CSV, about 1 GB compressed; or the API filtered
   to `has_narrative=true`) into `data/raw/` (gitignored). Keep the last 3 years for relevance.
2. **Filter**: drop mortgage; drop narratives under 30 words or over 700 tokens (bge tokenizer as
   a proxy; Qwen tokenizer in Colab for the real 700-token truncation).
3. **Map products** to the six-value list (`data/label_maps/product.csv`: CFPB product + sub-product →
   product, sub_product). Rare sub-products (< 1% within their product) → `other`.
4. **Issues**: the top 25 CFPB issues over the filtered set → snake_case labels
   (`data/label_maps/issue.csv`); the rest → `other`.
5. **Regulation hint**: `data/label_maps/regulation.csv` (product + issue → `reg_e|reg_z|fcra|fdcpa|none`).
6. **Urgency** (silver):
   - Rules first (high): fraud, identity theft, unauthorized, stolen, foreclosure, repossession,
     lawsuit/attorney/sue, harassment, threatened, servicemember, elderly. Also CFPB issues such
     as "Fraud or scam" and "Threatened to contact someone or share information improperly".
   - The rest go to Gemini Flash-Lite in batches of 20 narratives per request with a strict JSON
     list response (about 360 requests for 7,200 examples, spread over days to respect RPD);
     results cached in `data/interim/urgency_cache.jsonl` so reruns are free.
   - Hand-check 100 random labels (CLI helper `scripts/review_urgency.py`); report agreement
     (accuracy and Cohen's kappa) in the README.
7. **customer_id injection**: 20% of examples get a sentence such as "My customer ID is
   CUST-0xxxxx." inserted at a random sentence boundary, with the label set; the rest get `null`.
8. **Splits**: 6,000 / 600 / 600, stratified by product (and issue where possible), seed 42.
9. **Format**: chat JSONL — system (triage instruction), user (complaint), assistant (JSON only,
   with keys in a fixed order).
10. **Publish**: push to the private HF dataset repo `Sharptooth14/complaint-triage-data`; record
    the commit sha in `data/README.md` and in every MLflow run.

### Baselines (all on the same 600 test examples)

| System | Where | Notes |
| --- | --- | --- |
| TF-IDF + logistic regression | Local, `scripts/baseline_tfidf.py` | Product and issue only |
| Qwen3.5-4B base, zero-shot | Colab (vLLM or HF generate) | Same prompt as fine-tune |
| Qwen3.5-4B base, 5-shot | Colab | 5 fixed examples, one per main product |
| Qwen3.5-2B base, zero-shot | Colab | Size reference for ADR 0005 |
| Gemini Flash, zero-shot | Local, cached | Reference ceiling; batch it to save quota |
| Fine-tuned 16-bit | Colab | Gain from training |
| Fine-tuned GGUF Q4_K_M | Laptop, chosen engine | What actually ships |

Metrics: JSON validity rate, product macro-F1, issue macro-F1, urgency accuracy, `customer_id` exact
match, median latency (laptop rows only). Plus a confusion matrix image and the 3 most
confused issue pairs.

### Training (`notebooks/finetune_triage.ipynb`)

| Setting | Value |
| --- | --- |
| Base | Qwen3.5-4B Unsloth 4-bit checkpoint (exact id confirmed in the Unsloth catalog; fallback Qwen3.5-2B) |
| Method | QLoRA, NF4 base, LoRA on q,k,v,o,gate,up,down |
| r / alpha / dropout | 16 / 16 / 0 |
| Max seq length | 1,024 |
| Batch | 2 × 4 gradient accumulation = 8 |
| LR | 2e-4, linear decay, 20 warm-up steps |
| Epochs | 2 (about 1,500 steps) |
| Loss | Completion-only (assistant tokens) |
| Seed | 3407 |
| Thinking mode | Off in the chat template |
| Checkpoints | Every 50 steps to Drive, keep the last 3; resume from the latest |
| Tracking | File-based MLflow in `/content/mlruns`, zipped to Drive at the end |

### Export and registry

1. Save the LoRA adapter, push it to a private HF repo.
2. Merge and export GGUF Q4_K_M (Unsloth GGUF export); push it to the public HF repo
   `Sharptooth14/complaint-triage-qwen3.5-4b-gguf` with a model card (data, labels, metrics,
   limits, silver-label caveat).
3. `scripts/import_colab_runs.py`: replay params, metrics and artifacts from the zipped `mlruns`
   into the local server with `source=colab`.
4. Register model `complaint-triage`: version tags = HF adapter commit, GGUF commit, dataset
   revision, test metrics.
5. `scripts/promote.py`: run on the full 600-example GGUF eval; set the `champion` alias only if
   JSON validity ≥ 99%, both F1 scores no more than 1 point below the champion with at least one
   higher, and median latency no more than 20% slower. Writes `models/champion.txt`
   (HF repo + commit + file).

### Switch-over

- `scripts/start_model_server.sh` downloads `models/champion.txt`'s GGUF if missing and starts the
  chosen engine.
- `.env`: `TRIAGE_MODEL=openai/complaint-triage`, `TRIAGE_API_BASE=http://localhost:8080/v1` (or Magnitude's).
- CI: `agent-eval` switches to `llama-server` with the champion GGUF (cached at `~/.cache/models`);
  new `model-regression` job (20-example slice; JSON validity 100%; product accuracy ≥ champion − 5).

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P6.1 | `scripts/download_cfpb.py` to `data/raw/` | Raw file present; row counts logged |
| P6.2 | Product, sub-product and issue label maps | CSVs committed in `data/label_maps/` |
| P6.3 | Regulation mapping table | `regulation.csv` committed |
| P6.4 | Urgency rules + Gemini silver labelling with cache and batching | All examples labelled; cache reusable |
| P6.5 | Hand-check 100 urgency labels; agreement report | Agreement numbers recorded |
| P6.6 | customer_id injection | 20% ± 1% injected; labels correct (unit test) |
| P6.7 | `scripts/build_sft_data.py`: splits and chat JSONL | 6,000 / 600 / 600; stratification report |
| P6.8 | Push to the HF dataset repo (user provides `HF_TOKEN`) | Revision sha recorded |
| P6.9 | TF-IDF baseline | Metrics logged to MLflow `triage-finetune` |
| P6.10 | Gemini Flash zero-shot baseline (cached) | Metrics logged |
| P6.11 | Notebook: setup, data load, base zero-shot and 5-shot evals | Metrics in Colab MLflow |
| P6.12 | Notebook: QLoRA training with Drive checkpoints and resume | Training completes; loss curve logged |
| P6.13 | Notebook: 16-bit eval, confusion matrix, error analysis | Metrics and image logged |
| P6.14 | Notebook: GGUF export, HF pushes, model card, mlruns zip | GGUF public on HF |
| P6.15 | `scripts/import_colab_runs.py` | Colab runs visible locally with `source=colab` |
| P6.16 | GGUF eval on the laptop (600 examples, chosen engine) | Metrics and latency logged |
| P6.17 | `scripts/promote.py` + unit tests for the promotion rule | Champion alias set; `models/champion.txt` committed |
| P6.18 | Switch triage to the local endpoint; update `.env.example` | End-to-end case runs with local triage |
| P6.19 | CI `model-regression` job; `agent-eval` uses `llama-server` | Green on GitHub |
| P6.20 | Results table and error analysis drafted for the README | Committed in `docs/finetune.md` |

## Risks

| Risk | Mitigation |
| --- | --- |
| Colab session cut short or no T4 | Checkpoints every 50 steps; resume; Kaggle 2× T4 backup |
| Fine-tuned model doesn't clearly beat 5-shot base | Report it honestly; try 2B vs 4B, more data, label cleanup; analysis is still the story |
| Gemini daily quota limits silver labelling | Start early (week 1); batch 20 per call; cache; rules cover the obvious highs |
| Qwen3.5-4B not in Unsloth or GGUF export broken | Fallback base Qwen3.5-2B, then Qwen3-1.7B; record in ADR 0005 |
| 4B too slow on CPU-only serving (p95 over 20 s) | Shorter prompt after fine-tuning; serve on the GPU where there is one; 2B fallback (ADR 0005) |
| Class imbalance (credit_reporting dominates CFPB) | Stratified sampling with a per-product cap; macro-F1 as the headline metric |

## Gate

- Champion registered via `promote.py`; triage served locally; `model-regression` green.
