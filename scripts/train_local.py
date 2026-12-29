"""QLoRA fine-tune of the triage model on a local GPU (laptop alternative to the Colab notebook).

    ~/venvs/triage-train/bin/python scripts/train_local.py --max-steps 20     # benchmark
    ~/venvs/triage-train/bin/python scripts/train_local.py                    # 1 epoch

Runs in its own environment (Unsloth + CUDA PyTorch, `pip install unsloth`), not the project's.
Same recipe as `notebooks/finetune_triage.ipynb` section 4: `unsloth/Qwen3.5-4B` at a pinned
revision in 4-bit NF4, LoRA r=16 / alpha=16 / dropout 0 on the language model's attention and
MLP layers, completion-only loss on the exact inference prompt (`prompts/triage_ft.md`,
thinking off), lr 2e-4 linear with 20 warm-up steps, batch 1 x 8, packing off, seed 3407.

Differences from Colab: bfloat16 when the GPU supports it (Ampere and newer; a T4 must use
float32), data from `data/processed/*.jsonl` (the files pushed to the HF dataset), output under
`~/triage-train/`. Prints throughput, peak GPU memory and the projected epoch time; the adapter
is saved only by a full run (no `--max-steps`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
BASE = "unsloth/Qwen3.5-4B"
BASE_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"  # pragma: allowlist secret
MAX_SEQ = 1536
SEED = 3407
END = "<|im_end|>"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--max-steps", type=int, default=-1, help="stop early (benchmark)")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path.home() / "triage-train")
    parser.add_argument("--no-eval", action="store_true", help="skip validation passes")
    args = parser.parse_args()

    from unsloth import FastModel  # first: it patches transformers and trl on import

    # isort: split
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    bf16 = torch.cuda.is_bf16_supported()
    model, tok = FastModel.from_pretrained(
        BASE, revision=BASE_REVISION, max_seq_length=MAX_SEQ, load_in_4bit=True
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    text_tok = getattr(tok, "tokenizer", tok)

    def load(split: str) -> Dataset:
        rows = []
        for line in (DATA / f"{split}.jsonl").read_text().splitlines():
            msgs = json.loads(line)["messages"]
            prompt = text_tok.apply_chat_template(
                msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            rows.append({"prompt": prompt, "completion": msgs[2]["content"] + END})
        return Dataset.from_list(rows)

    train, val = load("train"), load("val")
    cfg = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="linear",
        warmup_steps=20,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=5,
        eval_strategy="no" if args.no_eval or args.max_steps > 0 else "steps",
        eval_steps=150,
        per_device_eval_batch_size=4,
        save_strategy="no" if args.max_steps > 0 else "steps",
        save_steps=50,
        save_total_limit=3,
        seed=SEED,
        max_length=MAX_SEQ,
        completion_only_loss=True,
        packing=False,
        bf16=bf16,
        fp16=False,
        optim="adamw_8bit",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model, processing_class=text_tok, args=cfg, train_dataset=train, eval_dataset=val
    )
    steps_per_epoch = -(-len(train) // 8)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    resume = args.max_steps < 0 and any((args.out / "checkpoints").glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=resume or None)
    seconds = time.time() - t0
    steps = result.global_step
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16" if bf16 else "float32",
        "steps": steps,
        "seconds": round(seconds, 1),
        "seconds_per_step": round(seconds / max(steps, 1), 2),
        "projected_epoch_minutes": round(seconds / max(steps, 1) * steps_per_epoch / 60, 1),
        "peak_gpu_gb": round(peak_gb, 2),
        "train_loss": round(result.training_loss, 4),
    }
    print(json.dumps(report, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    name = "benchmark.json" if args.max_steps > 0 else "train_report.json"
    (args.out / name).write_text(json.dumps(report, indent=2) + "\n")
    if args.max_steps < 0:
        model.save_pretrained(str(args.out / "adapter"))
        text_tok.save_pretrained(str(args.out / "adapter"))
        print(f"Adapter saved to {args.out / 'adapter'}")


if __name__ == "__main__":
    main()
