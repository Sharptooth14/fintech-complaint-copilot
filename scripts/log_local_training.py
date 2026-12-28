"""Log a `scripts/train_local.py` run to MLflow (the laptop counterpart of import_colab_runs.py).

    uv run python scripts/log_local_training.py [--out ~/triage-train]

Reads the final checkpoint's `trainer_state.json` (train loss every 5 steps, validation loss
every 150) and `train_report.json`, and logs one run in the `triage-finetune` experiment with
the recipe as params, both loss curves as metric history, and the adapter config as an
artifact. Skips if a run with the same `run_dir` tag exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow

from common.config import get_settings

EXPERIMENT = "triage-finetune"
RECIPE = {
    "base": "unsloth/Qwen3.5-4B",
    "base_revision": "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636",  # pragma: allowlist secret
    "quantization": "nf4 (QLoRA)",
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0,
    "target": "language attention + mlp",
    "lr": 2e-4,
    "schedule": "linear",
    "warmup_steps": 20,
    "batch": 1,
    "grad_accum": 8,
    "epochs": 1,
    "max_seq": 1536,
    "loss": "completion_only",
    "packing": False,
    "optim": "adamw_8bit",
    "seed": 3407,
    "prompt": "triage_ft",
    "dataset": "Sharptooth/complaint-triage-data",
    "dataset_revision": "a942636b39bcb0f2bdde1b6c08707d338257645d",  # pragma: allowlist secret
}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path.home() / "triage-train")
    args = parser.parse_args()

    ckpts = sorted(
        (args.out / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])
    )
    if not ckpts:
        raise SystemExit(f"no checkpoints under {args.out / 'checkpoints'}")
    state = json.loads((ckpts[-1] / "trainer_state.json").read_text())
    report = json.loads((args.out / "train_report.json").read_text())

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    run_dir = str(args.out.resolve())
    existing = mlflow.search_runs(
        experiment_names=[EXPERIMENT], filter_string=f"tags.run_dir = '{run_dir}'"
    )
    if len(existing):
        print(f"already logged as run {existing.iloc[0]['run_id']}")
        return

    with mlflow.start_run(run_name="qlora-laptop") as run:
        mlflow.set_tags({"source": "laptop", "run_dir": run_dir, "stage": "train"})
        mlflow.log_params(RECIPE | {"gpu": report["gpu"], "dtype": report["dtype"]})
        for entry in state["log_history"]:
            step = entry["step"]
            if "loss" in entry:
                mlflow.log_metric("train_loss", float(entry["loss"]), step=step)
                mlflow.log_metric("grad_norm", float(entry["grad_norm"]), step=step)
                mlflow.log_metric("learning_rate", float(entry["learning_rate"]), step=step)
            if "eval_loss" in entry:
                mlflow.log_metric("eval_loss", float(entry["eval_loss"]), step=step)
        mlflow.log_metrics(
            {
                "train_loss_mean": report["train_loss"],
                "train_seconds": report["seconds"],
                "seconds_per_step": report["seconds_per_step"],
                "peak_gpu_gb": report["peak_gpu_gb"],
                "steps": report["steps"],
            }
        )
        mlflow.log_artifact(str(args.out / "adapter" / "adapter_config.json"), "adapter")
        mlflow.log_artifact(str(args.out / "train_report.json"))
        print(f"logged run {run.info.run_id} ({len(state['log_history'])} history entries)")


if __name__ == "__main__":
    main()
