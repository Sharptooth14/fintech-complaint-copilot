"""Agent eval: the 25 cases in eval/agent/copilot.evalset.json (ADK eval-set format).

    uv run python scripts/eval_agent.py                      # all cases, cached Gemini
    uv run python scripts/eval_agent.py --cases late_fee_1,memory_2 --parallelism 1
    uv run python scripts/eval_agent.py --gate               # fail below test_config.json

Needs Postgres (migrated, seeded) and the MCP server (`MCP_URL`). Each case runs through
`api.runner.CaseRunner`, the path the API uses: the complaint goes in as `temp:` state with a
neutral user message, the session id is a CASE id (so MCP audit rows carry it), the analyst's
customer id comes from `session_input.state.customer_id_hint`, and memory is our
`PgVectorMemoryService` with the eval memory cases seeded (`memory_*` cases expect them).
`adk eval` cannot be used as is: its CLI always uses an in-memory memory service, and its eval
service imports Vertex AI packages (google-cloud-aiplatform) that this project does not need.

Scoring follows `evals.agent_scoring` (in-order expected calls with arg subsets, forbidden
tools, draft checks); thresholds are in eval/agent/test_config.json.

Gemini calls go through the response cache in `EVAL_CACHE_DIR` (default eval/.cache): a rerun
with unchanged prompts and data makes no API calls. The spend guard (`EVAL_MAX_UNCACHED`)
fails the run instead of draining the free-tier quota.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = ROOT / "eval" / "agent" / "copilot.evalset.json"
CONFIG = ROOT / "eval" / "agent" / "test_config.json"
DEFAULT_OUT = ROOT / "eval" / "reports" / "agent.json"
EXPERIMENT = "agent-eval"


def new_case_id() -> str:
    return "CASE-" + secrets.token_hex(6).upper()


def user_text(case: Any) -> str:
    content = case.conversation[0].user_content
    return "\n".join(p.text for p in content.parts or [] if p.text)


async def run(case_ids: list[str] | None, parallelism: int) -> dict[str, Any]:
    from google.adk.evaluation.eval_case import get_all_tool_calls
    from google.adk.evaluation.local_eval_sets_manager import load_eval_set_from_file
    from google.adk.sessions import InMemorySessionService
    from psycopg import AsyncConnection

    from api.runner import CaseFailed, CaseRunner
    from common.config import get_settings
    from common.db import psycopg_dsn
    from copilot import APP_NAME
    from copilot.agent import build_root_agent
    from copilot.audit import PgAuditSink, set_audit_sink
    from copilot.triage import CUSTOMER_ID_HINT
    from evals import llm_cache
    from evals.agent_scoring import Call, score_case
    from evals.memory_seed import insert_seeds, load_seed_cases, remove_seeds
    from memory.service import PgVectorMemoryService

    eval_set = load_eval_set_from_file(str(EVAL_SET), "copilot_agent")
    by_id = {c.eval_id: c for c in eval_set.eval_cases}
    unknown = sorted(set(case_ids or []) - set(by_id))
    if unknown:
        sys.exit(f"unknown eval cases: {unknown}")
    selected = [by_id[i] for i in case_ids] if case_ids else list(by_id.values())

    settings = get_settings()
    sink = PgAuditSink.from_settings()
    set_audit_sink(sink)
    memory = PgVectorMemoryService.from_settings()
    sessions = InMemorySessionService()
    runner = CaseRunner(build_root_agent(), sessions, memory, settings.case_timeout_s)
    gate = asyncio.Semaphore(parallelism)

    async def one(case: Any) -> dict[str, Any]:
        session_input = case.session_input
        analyst = session_input.user_id
        hint = session_input.state.get(CUSTOMER_ID_HINT)
        case_id = new_case_id()
        error = None
        t = time.perf_counter()
        async with gate:
            try:
                state = await runner.run(case_id, analyst, user_text(case), hint)
            except CaseFailed as exc:
                state, error = exc.state, exc.reason
        session = await sessions.get_session(app_name=APP_NAME, user_id=analyst, session_id=case_id)
        actual = [
            Call(p.function_call.name or "", dict(p.function_call.args or {}))
            for event in (session.events if session else [])
            for p in (event.content.parts or [] if event.content else [])
            if p.function_call
        ]
        expected_calls = [
            Call(fc.name or "", dict(fc.args or {}))
            for inv in case.conversation
            for fc in get_all_tool_calls(inv.intermediate_data)
        ]
        expected = (case.final_session_state or {}).get("expected", {})
        score = score_case(expected_calls, actual, expected, state)
        draft = state.get("draft") or {}
        row = {
            "eval_id": case.eval_id,
            "case_id": case_id,
            "error": error,
            "wall_s": round(time.perf_counter() - t, 1),
            "trajectory": score.trajectory,
            "draft": round(score.draft, 4),
            "checks": score.checks,
            "tools": score.tools,
            "problems": score.problems,
            "outcome": draft.get("outcome"),
            "refund": draft.get("refund_amount_usd"),
            "triage": state.get("triage"),
        }
        mark = "ok " if score.trajectory == 1 and score.draft == 1 else "!! "
        print(
            f"{mark}{case.eval_id:<18} traj={score.trajectory:.0f} draft={score.draft:.2f} "
            f"tools={score.tools} outcome={draft.get('outcome')} "
            f"refund={draft.get('refund_amount_usd')}" + (f" error={error}" if error else ""),
            flush=True,
        )
        return row

    t0 = time.perf_counter()
    dsn = psycopg_dsn(settings.database_url)
    async with await AsyncConnection.connect(dsn, autocommit=True) as conn:
        await remove_seeds(conn)
        await insert_seeds(conn, memory, load_seed_cases())
        try:
            rows = list(await asyncio.gather(*(one(c) for c in selected)))
        finally:
            await remove_seeds(conn)
            await runner.close()
            await memory.close()
            await sink.close()
            set_audit_sink(None)
    n = len(rows)
    return {
        "overall": {
            "n": n,
            "trajectory_score": round(sum(r["trajectory"] for r in rows) / n, 4) if n else 0.0,
            "draft_score": round(sum(r["draft"] for r in rows) / n, 4) if n else 0.0,
            "failed_cases": sum(1 for r in rows if r["error"]),
            "wall_s": round(time.perf_counter() - t0, 1),
        },
        "cache": llm_cache.STATS.as_dict(),
        "cases": rows,
    }


def log_mlflow(report: dict[str, Any], out: Path, run_name: str | None) -> str:
    import mlflow

    from common.config import get_settings

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(report["params"])
        mlflow.set_tags(report["tags"])
        o = report["overall"]
        mlflow.log_metrics(
            {
                "trajectory_score": o["trajectory_score"],
                "draft_score": o["draft_score"],
                "failed_cases": o["failed_cases"],
                "uncached_calls": report["cache"]["misses"],
            }
        )
        mlflow.log_artifact(str(out))
        return str(run.info.run_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--cases", help="comma-separated eval ids (default: all)")
    parser.add_argument("--parallelism", type=int, default=2)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-cache", action="store_true", help="call Gemini for every request")
    parser.add_argument("--gate", action="store_true", help="fail below test_config.json")
    parser.add_argument("--mlflow", action="store_true", help="log a run to MLflow")
    parser.add_argument("--run-name")
    args = parser.parse_args()

    # Before anything reads Settings (cached on first use).
    if not args.no_cache:
        os.environ.setdefault("EVAL_CACHE_DIR", str(ROOT / "eval" / ".cache"))
    # Live calls are paced (EVAL_RPM), so wall time is not agent latency: allow longer cases.
    os.environ.setdefault("CASE_TIMEOUT_S", "300")

    from common.config import get_settings
    from common.provenance import file_hash, git_sha

    settings = get_settings()
    criteria: dict[str, float] = json.loads(CONFIG.read_text())["criteria"]
    case_ids = args.cases.split(",") if args.cases else None
    result = asyncio.run(run(case_ids, args.parallelism))
    report = {
        "params": {
            "gemini_model": settings.gemini_model,
            "gemini_fallback_model": settings.gemini_fallback_model,
            "triage_model": settings.triage_model,
            "parallelism": args.parallelism,
            "cases": args.cases or "all",
            "cache": str(settings.eval_cache_dir) if settings.eval_cache_dir else "off",
        },
        "tags": {
            "git_sha": git_sha(),
            "evalset_hash": file_hash(EVAL_SET),
            "prompts_hash": file_hash(ROOT / "prompts" / "investigator.md")
            + file_hash(ROOT / "prompts" / "drafter.md"),
        },
        "criteria": criteria,
        **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    o, cache = report["overall"], report["cache"]
    print(
        f"n={o['n']}  trajectory={o['trajectory_score']:.3f}  draft={o['draft_score']:.3f}  "
        f"failed={o['failed_cases']}  wall={o['wall_s']}s  "
        f"cache hits={cache['hits']} live={cache['misses']} blocked={cache['blocked']}"
    )
    if args.mlflow:
        print(f"mlflow run {log_mlflow(report, args.out, args.run_name)}")

    failed = []
    if cache["blocked"]:
        failed.append(f"spend guard stopped {cache['blocked']} calls (EVAL_MAX_UNCACHED)")
    if args.gate:
        failed += [
            f"{name} {o[name]:.3f} < {floor}" for name, floor in criteria.items() if o[name] < floor
        ]
    if failed:
        sys.exit("agent eval failed: " + "; ".join(failed))


if __name__ == "__main__":
    main()
