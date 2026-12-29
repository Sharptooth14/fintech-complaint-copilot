"""Evaluate a triage model behind an OpenAI-compatible server on the test split (P6.16, P6.19).

    make model-server                       # or TRIAGE_GGUF=models/<file>.gguf make model-server
    uv run python scripts/eval_gguf.py --name ft-q4km --prompt ft --mlflow
    uv run python scripts/eval_gguf.py --name base-4b-q4km --prompt full   # stock model
    uv run python scripts/eval_gguf.py --name base-4b-q4km-5shot --prompt full --shots 5
    uv run python scripts/eval_gguf.py --name ft-q4km --limit 20           # CI regression slice

Each request is the run-time triage request: system prompt (`--prompt ft`:
`prompts/triage_ft.md` for the fine-tuned model; `full`: `prompts/triage.md`), the wrapped
complaint, temperature 0, max 120 tokens, and the `TriageResult` JSON schema as
`response_format` (constrained decoding, as served; `--no-grammar` to measure the model alone).
Requests go one at a time; latency is wall time per request after 3 warm-up requests.

Writes `eval/reports/finetune/gguf_<name>.json` (metrics, latency, per-example outputs).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from common.config import get_settings
from copilot.prompts import load
from copilot.schemas import triage_json_schema
from evals.triage_metrics import confused_pairs, parse, score

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "processed" / "test.jsonl"
TRAIN = ROOT / "data" / "processed" / "train.jsonl"
# 5-shot: the first train example of each of the five largest CFPB products, in this order.
SHOT_PRODUCTS = (
    "credit_reporting",
    "debt_collection",
    "credit_card",
    "checking_savings",
    "consumer_loan",
)
REPORTS = ROOT / "eval" / "reports" / "finetune"
EXPERIMENT = "triage-finetune"
PROMPTS = {"ft": "triage_ft", "full": "triage"}
WARMUP = 3


def load_test(limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in TEST.read_text().splitlines()]
    if limit:
        # A fixed slice that covers every product: the first `limit` rows in product round-robin.
        by_product: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_product.setdefault(json.loads(r["messages"][2]["content"])["product"], []).append(r)
        queues = list(by_product.values())
        rows = [q[i] for i in range(len(rows)) for q in queues if i < len(q)][:limit]
    return rows


def load_shots(n: int) -> list[dict[str, str]]:
    """User/assistant turns for an n-shot prompt (n <= 5)."""
    if n == 0:
        return []  # zero-shot needs no train split (CI downloads only the test split)
    rows = [json.loads(line) for line in TRAIN.read_text().splitlines()]
    turns: list[dict[str, str]] = []
    for product in SHOT_PRODUCTS[:n]:
        ex = next(r for r in rows if json.loads(r["messages"][2]["content"])["product"] == product)
        turns += [
            {"role": "user", "content": ex["messages"][1]["content"]},
            {"role": "assistant", "content": ex["messages"][2]["content"]},
        ]
    return turns


def body(
    system: str, user: str, model: str, grammar: bool, shots: list[dict[str, str]]
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            *shots,
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": 120,
    }
    if grammar:
        out["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "triage_result",
                "strict": True,
                "schema": triage_json_schema(),
            },
        }
    return out


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def gpu_name() -> str:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return ""
    try:
        out = subprocess.run(  # noqa: S603 - fixed arguments, resolved binary
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 else ""
    except (subprocess.TimeoutExpired, IndexError):
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--name", required=True, help="system name for the report and MLflow")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="ft")
    parser.add_argument("--base-url", default="http://localhost:8080/v1")
    parser.add_argument("--model", default="complaint-triage", help="model id on the server")
    parser.add_argument("--limit", type=int, default=0, help="first N of a product round-robin")
    parser.add_argument("--no-grammar", action="store_true")
    parser.add_argument("--shots", type=int, default=0, choices=range(6), help="0-5 examples")
    parser.add_argument("--gguf", default="", help="GGUF file name, recorded as a tag")
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    args = parser.parse_args()

    system = load(PROMPTS[args.prompt])
    rows = load_test(args.limit)
    grammar = not args.no_grammar
    shots = load_shots(args.shots)
    golds = [json.loads(r["messages"][2]["content"]) for r in rows]
    outputs: list[str] = []
    latencies: list[float] = []
    with httpx.Client(base_url=args.base_url, timeout=300) as client:
        for r in rows[:WARMUP]:
            client.post(
                "/chat/completions",
                json=body(system, r["messages"][1]["content"], args.model, grammar, shots),
            ).raise_for_status()
        for i, r in enumerate(rows, 1):
            t0 = time.perf_counter()
            resp = client.post(
                "/chat/completions",
                json=body(system, r["messages"][1]["content"], args.model, grammar, shots),
            )
            resp.raise_for_status()
            latencies.append(time.perf_counter() - t0)
            outputs.append(resp.json()["choices"][0]["message"].get("content") or "")
            if i % 50 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)}  median {statistics.median(latencies):.2f}s")

    metrics = score(golds, outputs)
    latencies_sorted = sorted(latencies)
    metrics |= {
        "latency_median_s": statistics.median(latencies),
        "latency_p95_s": latencies_sorted[max(0, round(0.95 * len(latencies)) - 1)],
    }
    preds = [parse(o) for o in outputs]
    report: dict[str, Any] = {
        "system": args.name,
        "params": {
            "prompt": f"prompts/{PROMPTS[args.prompt]}.md",
            "grammar": grammar,
            "shots": args.shots,
            "n": len(rows),
            "base_url": args.base_url,
        },
        "tags": {"gguf": args.gguf, "gpu": gpu_name(), "cpu": cpu_name()},
        "metrics": metrics,
        "top_confused_issues": confused_pairs(golds, preds, "issue"),
        "outputs": [{"id": r["id"], "output": o} for r, o in zip(rows, outputs, strict=True)],
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"gguf_{args.name}{f'_n{args.limit}' if args.limit else ''}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("params", "tags", "metrics")}, indent=2))
    print(f"Wrote {out.relative_to(ROOT)}")
    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=f"gguf-{args.name}"):
            mlflow.set_tags(
                {**report["tags"], "system": args.name, "split": "test", "source": "local"}
            )
            mlflow.log_params(report["params"])
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != "n"})
            mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
