"""Push the triage fine-tuning dataset to a private Hugging Face dataset repo (P6.8).

    uv run python scripts/push_sft_data.py [--repo OWNER/NAME]

Uploads `data/processed/{train,val,test}.jsonl` as the splits train / validation / test, with
`stats.json` and a dataset card, to `HF_DATASET_REPO` (private; created if missing). Prints the
commit sha and writes it to `data/processed/hf_revision.txt`; record it in `data/README.md`
and in the notebook's `DATA_REVISION`. Token: `HF_TOKEN`, else the cached `hf auth login`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SPLITS = {"train": "train", "val": "validation", "test": "test"}

CARD = """---
license: cc0-1.0
language: [en]
task_categories: [text-classification]
pretty_name: Complaint triage (CFPB narratives, chat format)
configs:
- config_name: default
  data_files:
  - {{split: train, path: data/train.jsonl}}
  - {{split: validation, path: data/validation.jsonl}}
  - {{split: test, path: data/test.jsonl}}
---

# Complaint triage fine-tuning data

Chat-format examples (system, user complaint, assistant JSON) built by
`scripts/build_sft_data.py` in fintech-complaint-copilot from the CFPB Consumer Complaint
Database (public data, PII removed by the CFPB; snapshot of 2025-01-02, complaints received
2022-01-02 to 2025-01-02). PII masked again with the project's redactor; 20% of examples carry an
injected synthetic `CUST-######` id.

Splits: {sizes}. 1,200 examples per product, stratified by issue.

Labels: product, sub-product and issue mapped from CFPB's own categories; regulation hint from a
product + issue table. **Urgency is a silver label** (keyword and CFPB-issue rules, Gemini
Flash-Lite for the rest); `urgency_source` says which.

Stats:

```json
{stats}
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO"))
    args = parser.parse_args()
    if not args.repo:
        raise SystemExit("Set HF_DATASET_REPO or pass --repo")

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    stats = json.loads((PROCESSED / "stats.json").read_text())
    sizes = ", ".join(f"{SPLITS[k]} {v['rows']:,}" for k, v in stats.items() if k in SPLITS)
    card = CARD.format(sizes=sizes, stats=json.dumps(stats, indent=2))
    ops = [
        CommitOperationAdd(f"data/{hf}.jsonl", str(PROCESSED / f"{local}.jsonl"))
        for local, hf in SPLITS.items()
    ]
    ops += [
        CommitOperationAdd("stats.json", str(PROCESSED / "stats.json")),
        CommitOperationAdd("README.md", card.encode()),
    ]
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.create_commit(
        args.repo, ops, repo_type="dataset", commit_message="Triage SFT data (build_sft_data.py)"
    )
    sha = info.oid
    (PROCESSED / "hf_revision.txt").write_text(f"{args.repo}@{sha}\n")
    print(f"Pushed to https://huggingface.co/datasets/{args.repo} at {sha}")


if __name__ == "__main__":
    main()
