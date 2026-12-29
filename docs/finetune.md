# Fine-tuning the triage model (Phase 6)

The triage step reads a complaint and returns one JSON object: product, sub-product, issue,
urgency, regulation hint and customer id. This page records how the Qwen3.5-4B fine-tune was
trained, how it scores against the baselines, and where it still makes mistakes.

**Champion since 2026-12-29:** `Sharptooth/complaint-triage-qwen3.5-4b-gguf@9b817c4`,
file `complaint-triage-qwen3.5-4b-Q4_K_M.gguf` (private; pointer in `models/champion.txt`).
MLflow registry: `complaint-triage` v1, alias `champion`.

## Results

All rows use the same 600-example test split (100 per product, stratified by issue).
"5-shot" is the reference the fine-tune had to beat. The GGUF rows ran on llama-server with a
JSON grammar on an RTX 3060 Laptop GPU (6 GB).

| System | JSON valid | Product macro-F1 | Issue macro-F1 | Sub-product macro-F1 (acc.) | Urgency acc. | Regulation acc. | Median / p95 latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | n/a | 0.781 | 0.423 | n/a | n/a | n/a | n/a |
| Gemini 3.5 Flash-Lite, zero-shot (batches of 10) | 1.000 | 0.814 | 0.390 | 0.412 (0.622) | 0.722 | 0.727 | n/a (API) |
| Stock Qwen3.5-2B Q4_K_M, zero-shot | 0.972 | 0.610 | 0.181 | 0.217 (0.405) | 0.633 | 0.523 | 0.45 s / 0.57 s |
| Stock Qwen3.5-4B Q4_K_M, zero-shot | 1.000 | 0.764 | 0.257 | 0.341 (0.477) | 0.705 | 0.687 | 0.92 s / 1.15 s |
| Stock Qwen3.5-4B Q4_K_M, 5-shot (reference) | 1.000 | 0.775 | 0.307 | 0.366 (0.530) | 0.710 | 0.698 | 1.01 s / 1.27 s |
| Fine-tune, stock Q4_K_M + LoRA at run time | 1.000 | 0.829 | 0.446 | 0.432 (0.645) | 0.845 | 0.828 | 1.14 s / 1.37 s |
| **Fine-tune, merged Q4_K_M (champion)** | **1.000** | **0.826** | **0.448** | 0.373 (0.635) | **0.845** | **0.837** | **0.86 s / 1.06 s** |

What the table shows:

- **The fine-tune beat the 5-shot reference on every field:** product macro-F1 +5.1 points,
  issue +14.1, urgency accuracy +13.5, regulation accuracy +13.9.
- **It is also faster.** The fine-tune is trained on a 494-character prompt (`prompts/triage_ft.md`,
  about 200 prompt tokens). The base model needs the 3,174-character label guide in
  `prompts/triage.md`, plus the shots.
- **It is the only local system ahead of TF-IDF on issue,** and it beats Gemini Flash-Lite on
  every field. TF-IDF is close on issue (0.423) because it learned the CFPB issue wording from
  the 6,000 training rows. The stock models only have label names and descriptions to go on.
- **The 2B fails on JSON:** its 17 invalid outputs all have a malformed `customer_id`, because the
  grammar doesn't enforce the `CUST-######` pattern. It was ruled out for triage in Phase 3.
- **Merging and quantizing cost almost nothing on the headline metrics.** The two fine-tune rows
  differ by 0.003 on product and 0.002 on issue. Sub-product macro-F1 fell from 0.432 to 0.373.
  That is noise from rare labels, not a broad loss: accuracy fell only 0.645 → 0.635. Classes
  with 1–6 test examples flipped between right and wrong: `payday_loan` (6), `check_cashing` (3)
  and `mortgage_debt` (1) went to zero. The two models disagree on at least one field for 86 of
  the 600 complaints.

### Promotion

`scripts/promote.py` applies the rule in `src/evals/promotion.py`:
- JSON validity of at least 99%.
- Product and issue macro-F1 each no more than 1 point below the reference, with at least one
  strictly higher.
- Median latency no more than 20% slower than the reference.

The merged GGUF passed every check against the 5-shot reference. It was registered as
`complaint-triage` v1.

### CI regression check

The `model-regression` job serves the champion on a CPU-only runner. It scores a fixed 20-example
slice, the first 20 rows taken round-robin by product, and compares the result with
`eval/model_regression/reference.json`.

- **Reference** (measured CPU-only on an i5-11300H): JSON 1.00, product accuracy 0.90, issue
  accuracy 0.55, median latency 9.8 s.
- **Gate:** JSON must be 100% valid, and product accuracy no more than 5 points below the
  reference.
- **Scope:** it checks that the served artifact and the prompt still work together. It doesn't
  re-measure quality: 20 examples are too few for that.

## Data

The full build is in [data/README.md](../data/README.md). In short:

- **Source:** CFPB complaint narratives from 2022-01-02 to 2025-01-02, read from a mirror. The
  CFPB no longer publishes narratives.
- **Size:** 1,200 complaints for each of six products, split 1,000 train / 100 validation /
  100 test. That gives 6,000 / 600 / 600 rows.
- **Labels:** product, sub-product and issue come from CFPB's own fields through the committed
  label maps: 32 sub-products and 29 issues plus `other`. The regulation hint is a lookup on
  (product, issue).
- **Urgency is a silver label.** 2,873 rows were labelled by keyword and CFPB-issue rules, and
  4,327 by Gemini 3.5 Flash-Lite. High is 59% of the data.
- **Customer id:** 20% of each split has a `CUST-######` sentence inserted, so the model learns
  both to extract the id and to return `null` when there isn't one.
- **Storage:** the built dataset is in the private HF dataset `Sharptooth/complaint-triage-data`
  at revision `a942636`.

## Training recipe

| Setting | Value | Why |
| --- | --- | --- |
| Base | `unsloth/Qwen3.5-4B` @ `3764fa3` | The 4B already won the Phase 3 size test (ADR 0005) and fits 6 GB in Q4_K_M with room for context |
| Method | QLoRA, NF4 base, bf16 compute | Fits training in 3.65 GB of GPU memory on the 6 GB laptop card |
| LoRA | r 16, alpha 16, dropout 0, attention and MLP projections of the language model only | Standard Unsloth starting point. The vision tower is untouched because triage is text-only |
| Optimiser | adamw_8bit, lr 2e-4 linear, 20 warm-up steps, seed 3407 | Unsloth's defaults for small LoRA runs |
| Batch | 1 × 8 gradient accumulation | Effective batch 8 at the memory of batch 1, which leaves room on the 6 GB card |
| Length | max_seq 1,536; complaints at most 600 tokens | Every example fits, so nothing is truncated |
| Epochs | 1 (750 steps) | Validation loss was still falling at the end. A second epoch didn't fit the Colab budget and wasn't needed to clear the promotion gate |
| Loss | completion only (assistant JSON) | The model isn't trained to reproduce complaint text |
| Packing | off | Unsloth packs by default, which is unsafe for this model without FA2 or xformers varlen. It also turned 750 steps into 868 |
| Prompt | `prompts/triage_ft.md`, thinking off | The short prompt is what the model sees in production |

Why Unsloth: it supports the Qwen3.5 hybrid architecture (3 of every 4 layers use linear
attention) in 4-bit, with memory-saving gradient checkpointing and fused kernels. That keeps
training within a free Colab T4 or the 6 GB laptop card, and the same script runs on both.

### Where it ran

The plan was to train on Colab, with the notebook `notebooks/finetune_triage.ipynb`. The
free T4 session ran out of GPU quota around step 300. By then it was taking about 0.09 it/s,
float32 with slow kernel fallbacks.

The same recipe then ran on the laptop with `scripts/train_local.py`:

| | |
| --- | --- |
| Hardware | RTX 3060 Laptop GPU, 6 GB, bf16 |
| Time | 750 steps in 5,429 s (90 min, 7.2 s/step) |
| Peak GPU memory | 3.65 GB |
| Training loss (mean) | 0.0774 |
| Validation loss, steps 150 / 300 / 450 / 600 / 750 | 0.0701 / 0.0684 / 0.0562 / 0.0536 / 0.0507 |
| Colab validation loss at steps 150 / 300 | 0.0698 / 0.0678 (agrees with the laptop) |
| MLflow | experiment `triage-finetune`, run `01b26ee3` (`qlora-laptop`), logged by `scripts/log_local_training.py` |

The run was capped at 7 GB of RAM (`systemd-run -p MemoryMax=7G`). The WSL VM has 12 GB, and an
earlier uncapped job ran out of memory and hung the machine.

### From adapter to served GGUF

1. **Adapter.** Pushed to `Sharptooth/complaint-triage-qwen3.5-4b-lora` @ `737157f`. The repo
   also holds an f16 GGUF LoRA (`convert_lora_to_gguf.py`) for llama-server's `--lora`.
2. **Merge.** `scripts/merge_lora.py` streams the base weights tensor by tensor and computes
   W' = W + (alpha/r)·B·A in float32, cast back to bf16. Peak RAM was 4.6 GB, so the merge
   doesn't need to hold the 9 GB model in memory.
3. **Convert.** `convert_hf_to_gguf.py` (llama.cpp b13565) writes a bf16 GGUF.
4. **Quantize.** `llama-quantize` to Q4_K_M with Unsloth's importance matrix for the stock 4B
   (`unsloth/Qwen3.5-4B-GGUF@e87f176`). Fine-tuning moves the weights only a little, so the stock
   matrix still applies. 56 fused tensors (`attn_qkv_gate`, `ssm_beta_alpha`) have no entry in
   it and were quantized without one.
5. **Push.** `scripts/push_model.py` uploads the GGUF to
   `Sharptooth/complaint-triage-qwen3.5-4b-gguf` @ `9b817c4`, with a model card filled from the
   eval report.

The merged GGUF is the champion, not stock Q4_K_M plus the LoRA at run time:
- Quality is the same.
- It is 25% faster (0.86 s against 1.14 s median), because llama.cpp no longer applies the
  adapter at every layer.
- It is one file to download and pin.

## Error analysis

From the per-example outputs in `eval/reports/finetune/gguf_ft-merged.json` and
`gguf_base-4b-q4km-5shot.json`, scored against the test labels.

### Product

F1 rose for every product, by 2.6 to 8.2 points:

| Product | 5-shot F1 | Fine-tune F1 |
| --- | --- | --- |
| checking_savings | 0.740 | 0.800 |
| consumer_loan | 0.847 | 0.896 |
| credit_card | 0.772 | 0.810 |
| credit_reporting | 0.770 | 0.796 |
| debt_collection | 0.731 | 0.813 |
| money_transfer | 0.792 | 0.841 |

The remaining confusions come from overlapping topics:

- **debt_collection → credit_reporting (17):** a collection account that shows on a credit report.
  The complaint is often about both.
- **money_transfer ↔ checking_savings (16 + 10):** Zelle and wire problems described as trouble
  with the bank account.
- **consumer_loan → credit_card (7)** and **credit_reporting ↔ credit_card or debt_collection
  (7 each).**

CFPB filed each complaint under the product the consumer chose, so some of these "errors" are
label noise rather than model mistakes.

### Issue

Issue is the weakest field: macro-F1 0.448, accuracy 0.51 over 30 labels. Of the 294 issue
errors, 98 also have the wrong product, so the issue couldn't be right. The other 196 have the
right product but the wrong issue within it.

**Largest gains over 5-shot** (F1; n = test examples):

| Issue | n | 5-shot | Fine-tune |
| --- | --- | --- | --- |
| dealing_with_lender_or_servicer | 29 | 0.33 | 0.83 |
| managing_the_loan | 13 | 0.08 | 0.58 |
| threatened_negative_or_legal_action | 11 | 0.00 | 0.48 |
| end_of_loan_or_payoff | 8 | 0.00 | 0.48 |
| improper_use_of_report | 34 | 0.29 | 0.60 |

The fine-tune learned how CFPB uses these labels, which the label descriptions alone didn't
convey.

**Still weak or worse:**

| Issue | n | 5-shot | Fine-tune |
| --- | --- | --- | --- |
| company_charging_your_account | 12 | 0.00 | 0.00 |
| false_statements_or_representation | 10 | 0.13 | 0.00 |
| funds_not_available | 13 | 0.40 | 0.19 |
| written_notification_about_debt | 22 | 0.31 | 0.29 |
| attempts_to_collect_debt_not_owed | 47 | 0.42 | 0.42 |

**Most confused issue pairs (fine-tune):**

| Gold | Predicted | Count |
| --- | --- | --- |
| attempts_to_collect_debt_not_owed | written_notification_about_debt | 16 |
| incorrect_information_on_report | problem_with_investigation | 11 |
| improper_use_of_report | incorrect_information_on_report | 10 |

The base model's top confusion, `improper_use_of_report` → `incorrect_information_on_report`,
fell from 24 to 10. What's left is mostly genuinely ambiguous complaints. A consumer disputing a
debt often also complains about the validation letter. A report dispute that went nowhere
covers both the wrong information and the failed investigation. CFPB's form lets the consumer
pick only one.

### Urgency

| Gold urgency | n | 5-shot F1 | Fine-tune F1 |
| --- | --- | --- | --- |
| high | 352 | 0.843 | 0.919 |
| medium | 127 | 0.582 | 0.750 |
| low | 121 | 0.462 | 0.738 |

Fine-tune confusion (rows: gold, columns: predicted):

| | high | medium | low |
| --- | --- | --- | --- |
| **high** | 318 | 16 | 18 |
| **medium** | 13 | 99 | 15 |
| **low** | 9 | 22 | 90 |

- **Gains:** the biggest are on low and medium, which the base model tended to call high.
- **Missed high urgency:** 34 high-urgency complaints (9.7%) were predicted medium or low. For
  routing, this is the costly direction.
- **Accuracy depends on who wrote the label.** It is 0.939 on rule labels (230 examples) but
  0.786 on Gemini labels (370). Rule labels follow keywords the model can learn exactly. The
  Gemini labels are noisier: Gemini Flash-Lite zero-shot reaches only 0.722 urgency accuracy
  on the test labels, even though it wrote most of them.

The P6.5 hand check (100 labels) will show how much of the remaining urgency error is label
noise.

### Regulation hint

Regulation accuracy rose from 0.698 to 0.837. The largest gain is on `none`: F1 0.383 → 0.681,
on 70 examples. The base model attached a regulation to most complaints. `reg_e` reaches 0.923
F1 and `reg_z` 0.815. The hint is a deterministic lookup on (product, issue), so its errors
mostly follow product and issue errors.

## Known limits

- **Urgency labels are silver** (rules and Gemini) until the P6.5 hand check measures their
  agreement with a human.
- **One epoch, one seed.** Validation loss was still falling, so a second epoch might add a few
  points of issue F1. No variance across seeds was measured.
- **Rare sub-products are noisy.** 12 of the 32 sub-products score zero F1 on the merged model,
  and every one of them has 13 or fewer test examples. Sub-product isn't used for routing or
  any decision downstream.
- **CPU serving is slow:** 9.8 s median on the i5-11300H, against 0.86 s on the GPU. The agent
  pipeline tolerates it, but the GPU is what makes triage interactive.
- **No 16-bit eval.** The notebook's 16-bit confusion matrix (P6.13) never ran because the
  Colab session ended. The GGUF evals above are on the model that is actually served.

## Reproduce

```bash
# Train (laptop, ~90 min on a 6 GB RTX 3060; checkpoints every 50 steps, resumes)
systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=0 env -u LD_LIBRARY_PATH \
  ~/venvs/triage-train/bin/python scripts/train_local.py
uv run python scripts/log_local_training.py          # MLflow run from the checkpoints

# Merge (then convert, quantize and push: see "From adapter to served GGUF")
~/venvs/triage-train/bin/python scripts/merge_lora.py ~/triage-train/adapter \
  ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B/snapshots/<revision> ~/triage-train/merged

# Evaluate a served GGUF on the 600 test examples
make model-server
uv run python scripts/eval_gguf.py --name ft-merged --prompt ft \
  --gguf complaint-triage-qwen3.5-4b-Q4_K_M.gguf

# Promote against the current champion (decide only)
uv run python scripts/promote.py --dry-run --report eval/reports/finetune/gguf_ft-merged.json \
  --gguf-repo Sharptooth/complaint-triage-qwen3.5-4b-gguf --gguf-commit <commit> \
  --gguf-file complaint-triage-qwen3.5-4b-Q4_K_M.gguf
```
