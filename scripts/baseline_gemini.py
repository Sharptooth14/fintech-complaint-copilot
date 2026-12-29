"""Gemini zero-shot baseline on the 600 test examples (P6.10).

    uv run python scripts/baseline_gemini.py [--batch 10] [--rpm 10] [--mlflow]

Uses the triage system prompt (`prompts/triage.md`) unchanged, with `--batch` complaints per
request to save quota: the reply is a JSON list of triage objects in input order, each checked
with `evals.triage_metrics` like any model output. Replies are cached in
`data/interim/gemini_baseline_cache.jsonl`, so a rerun or a resumed run sends only what is
missing. Model: `GEMINI_BULK_MODEL` (3.5 Flash-Lite; 3.5 Flash allows 20 requests a day).

Caveat: the test set's urgency labels are partly Gemini silver labels, so Gemini's urgency
accuracy is biased upwards. Product, issue and customer_id labels are independent of Gemini.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from google.genai import errors, types

from common.config import get_settings
from copilot.models import genai_client
from copilot.prompts import complaint_block, load
from copilot.schemas import triage_json_schema
from evals.llm_cache import retry_delay
from evals.triage_metrics import confused_pairs, parse, score

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "processed" / "test.jsonl"
CACHE = ROOT / "data" / "interim" / "gemini_baseline_cache.jsonl"
OUT = ROOT / "eval" / "reports" / "finetune" / "gemini_zero_shot.json"
EXPERIMENT = "triage-finetune"
MAX_ATTEMPTS = 6

BATCH_NOTE = """

You will get several complaints at once, each in its own <complaint id="N"> block. Classify each
one independently and return a JSON list with one object per complaint, in the input order."""


def load_test() -> list[dict[str, Any]]:
    rows = []
    for line in TEST.read_text().splitlines():
        ex = json.loads(line)
        user = ex["messages"][1]["content"]
        complaint = user.removeprefix("<complaint>\n").removesuffix("\n</complaint>")
        rows.append(
            {
                "id": ex["id"],
                "complaint": complaint,
                "gold": json.loads(ex["messages"][2]["content"]),
            }
        )
    return rows


def cached() -> dict[str, str]:
    if not CACHE.exists():
        return {}
    return {r["id"]: r["output"] for r in map(json.loads, CACHE.read_text().splitlines())}


def request(client: Any, model: str, batch: list[dict[str, Any]]) -> list[str]:
    schema = {"type": "array", "items": triage_json_schema()}
    config = types.GenerateContentConfig(
        system_instruction=load("triage") + BATCH_NOTE,
        temperature=0.0,
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    blocks = [
        complaint_block(r["complaint"]).replace("<complaint>", f'<complaint id="{i}">', 1)
        for i, r in enumerate(batch, 1)
    ]
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = client.models.generate_content(
                model=model, contents="\n\n".join(blocks), config=config
            )
            items = json.loads(resp.text or "[]")
            if isinstance(items, list) and len(items) == len(batch):
                return [json.dumps(x) for x in items]
            print(f"    {len(items)} items for {len(batch)} complaints, retrying")
        except errors.APIError as exc:
            delay = retry_delay(exc, attempt)
            if delay is None:
                raise
            print(f"    {exc.code}, waiting {delay:.0f} s")
            time.sleep(delay)
        except json.JSONDecodeError as exc:
            print(f"    bad JSON ({exc}), retrying")
    raise RuntimeError(f"No usable reply after {MAX_ATTEMPTS} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--rpm", type=int, default=10)
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    args = parser.parse_args()

    settings = get_settings()
    model = settings.gemini_bulk_model
    rows = load_test()
    done = cached()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} test examples, {len(todo)} to send to {model}")
    client = genai_client(settings, attempts=1)
    with CACHE.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), args.batch):
            t0 = time.monotonic()
            batch = todo[start : start + args.batch]
            for r, o in zip(batch, request(client, model, batch), strict=True):
                out.write(json.dumps({"id": r["id"], "model": model, "output": o}) + "\n")
                done[r["id"]] = o
            out.flush()
            print(f"  {min(start + args.batch, len(todo))}/{len(todo)}")
            time.sleep(max(0.0, 60.0 / args.rpm - (time.monotonic() - t0)))

    golds = [r["gold"] for r in rows]
    outputs = [done[r["id"]] for r in rows]
    metrics = score(golds, outputs)
    preds = [parse(o) for o in outputs]
    report: dict[str, Any] = {
        "system": "gemini_zero_shot",
        "params": {"model": model, "batch": args.batch, "prompt": "prompts/triage.md"},
        "metrics": metrics,
        "top_confused_issues": confused_pairs(golds, preds, "issue"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if args.mlflow:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="gemini-zero-shot"):
            mlflow.set_tags({"system": "gemini_zero_shot", "split": "test", "source": "local"})
            mlflow.log_params(report["params"])
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != "n"})
            mlflow.log_artifact(str(OUT))


if __name__ == "__main__":
    main()
