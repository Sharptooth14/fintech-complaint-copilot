"""Push the fine-tuned triage model to private Hugging Face repos (P6.14, laptop path).

    uv run python scripts/push_model.py --eval-report eval/reports/finetune/gguf_ft-merged.json

Two repos under `--owner` (private; created if missing):
  * `complaint-triage-qwen3.5-4b-lora`: the PEFT adapter (`~/triage-train/adapter`), its GGUF
    form for `llama-server --lora`, and `train_report.json`.
  * `complaint-triage-qwen3.5-4b-gguf`: the merged Q4_K_M GGUF that llama-server serves.
Each gets a model card with the recipe and test-set results. Prints both commit shas, which
`scripts/promote.py` takes as `--adapter-commit` and `--gguf-commit`. Token: `HF_TOKEN`, else
the cached `hf auth login`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

OUT = Path.home() / "triage-train"
GGUF_FILE = "complaint-triage-qwen3.5-4b-Q4_K_M.gguf"
BASE = "unsloth/Qwen3.5-4B"
BASE_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"  # pragma: allowlist secret
IMATRIX = "unsloth/Qwen3.5-4B-GGUF@e87f176479d0855a907a41277aca2f8ee7a09523 imatrix_unsloth"
DATASET = "Sharptooth/complaint-triage-data@a942636b39bcb0f2bdde1b6c08707d338257645d"

CARD = """---
base_model: {base}
library_name: {library}
license: apache-2.0
language: [en]
tags: [complaint-triage, qlora, unsloth, cfpb]
---

# Complaint triage: Qwen3.5-4B fine-tuned ({kind})

Classifies a consumer financial complaint into product, sub-product, issue, urgency and
regulation hint, as strict JSON, for fintech-complaint-copilot. {what}

- **Base:** `{base}` @ `{base_revision}`
- **Data:** `{dataset}` (6,000 train / 600 validation / 600 test, CFPB narratives with
  silver urgency labels)
- **Recipe:** QLoRA (NF4), LoRA r=16, alpha=16, dropout 0 on the language model's attention
  and MLP layers; lr 2e-4 linear, 20 warm-up steps; batch 1 x 8; 1 epoch (750 steps);
  completion-only loss; packing off; bf16 on an RTX 3060 Laptop GPU (Unsloth), {minutes} min
- **Prompt:** the short system prompt `prompts/triage_ft.md`, thinking off

## Test set (600 examples, llama-server, JSON-schema constrained)

| | Product F1 | Issue F1 | Urgency acc. | JSON valid | Median latency |
|---|---|---|---|---|---|
| Stock Qwen3.5-4B Q4_K_M, 5-shot | 0.775 | 0.307 | 0.710 | 1.000 | 1.01 s |
| This model ({eval_name}) | {product:.3f} | {issue:.3f} | {urgency:.3f} | {json_valid:.3f} | \
{latency:.2f} s |

Macro-F1 over gold labels; latency on an RTX 3060 Laptop GPU. Urgency labels are silver
(rules + Gemini), so urgency accuracy measures agreement with that labeller.

Synthetic customer IDs (`CUST-` + 6 digits) are injected into 20% of narratives; the model
returns them in `customer_id`. Not for use outside the demo project.
"""


def card(
    kind: str, library: str, what: str, metrics: dict[str, float], name: str, minutes: float
) -> str:
    return CARD.format(
        base=BASE,
        base_revision=BASE_REVISION,
        library=library,
        kind=kind,
        what=what,
        dataset=DATASET,
        minutes=round(minutes),
        eval_name=name,
        product=metrics["product_macro_f1"],
        issue=metrics["issue_macro_f1"],
        urgency=metrics["urgency_accuracy"],
        json_valid=metrics["json_valid"],
        latency=metrics["latency_median_s"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--owner", default="Sharptooth")
    parser.add_argument("--eval-report", type=Path, required=True, help="merged GGUF eval")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    report = json.loads(args.eval_report.read_text())
    metrics, name = report["metrics"], report.get("system", args.eval_report.stem)
    if metrics["n"] != 600:
        raise SystemExit(f"eval report has n={metrics['n']}, need the full 600-example test set")
    train = json.loads((args.out / "train_report.json").read_text())
    minutes = train["seconds"] / 60
    gguf = args.out / "gguf" / GGUF_FILE
    if not gguf.exists():
        raise SystemExit(f"missing {gguf}")

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    lora_repo = f"{args.owner}/complaint-triage-qwen3.5-4b-lora"
    gguf_repo = f"{args.owner}/complaint-triage-qwen3.5-4b-gguf"
    for repo in (lora_repo, gguf_repo):
        api.create_repo(repo, private=True, exist_ok=True)

    adapter_ops = [
        CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
        for p in sorted((args.out / "adapter").iterdir())
        if p.name != "README.md"
    ]
    adapter_ops += [
        CommitOperationAdd(
            path_in_repo="gguf/triage-lora-f16.gguf",
            path_or_fileobj=str(args.out / "gguf" / "triage-lora-f16.gguf"),
        ),
        CommitOperationAdd(
            path_in_repo="train_report.json", path_or_fileobj=str(args.out / "train_report.json")
        ),
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=card(
                "LoRA adapter",
                "peft",
                "PEFT adapter; `gguf/triage-lora-f16.gguf` is the same adapter for "
                "`llama-server --lora` on a stock Qwen3.5-4B GGUF.",
                metrics,
                name,
                minutes,
            ).encode(),
        ),
    ]
    lora_commit = api.create_commit(
        lora_repo, operations=adapter_ops, commit_message="Fine-tuned triage adapter"
    )

    gguf_ops = [
        CommitOperationAdd(path_in_repo=GGUF_FILE, path_or_fileobj=str(gguf)),
        CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=card(
                "GGUF Q4_K_M",
                "gguf",
                f"The adapter (`{lora_repo}`) merged into the bf16 base, then quantized to "
                f"Q4_K_M with llama.cpp b13565 and the importance matrix `{IMATRIX}` (the one "
                "the stock Q4_K_M uses). Serve with llama-server (`scripts/start_model_server.sh`"
                ", `TRIAGE_GGUF`).",
                metrics,
                name,
                minutes,
            ).encode(),
        ),
    ]
    gguf_commit = api.create_commit(
        gguf_repo, operations=gguf_ops, commit_message="Merged Q4_K_M GGUF"
    )
    print(f"adapter: {lora_repo}@{lora_commit.oid}")
    print(f"gguf:    {gguf_repo}@{gguf_commit.oid}  file {GGUF_FILE}")


if __name__ == "__main__":
    main()
