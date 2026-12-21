# Phase 7: LLMOps

**Goal:** the full lifecycle is visible and controlled in MLflow: one trace per case, prompts loaded
from a registry by alias, LLM-judge evals, a gateway route with fallback, an A/B experiment, and
scheduled monitoring that opens GitHub issues when a threshold fails.

**Depends on:** Phase 4 (agent), Phase 5 (eval sets, CI), Phase 6 (champion model).
**Effort:** about 10 h.

## Design

### Prompt registry

- `prompts/{triage,investigator,drafter}.md` stay the source of truth in git.
- `scripts/sync_prompts.py`: registers a new MLflow prompt version when the file content changes
  (hash tag), and moves the `production` alias only when run with `--promote` (CI on `main`).
- `src/copilot/prompts.py` loads `prompts:/<name>@production`, falling back to the local file if
  MLflow is unreachable (logged as a warning; CI always uses the registry).
- A prompt change → PR → `model-regression` + `agent-eval` run → merge → alias moves.

### Tracing

- Check for an MLflow ADK autolog integration (`mlflow.<x>.autolog()`); otherwise configure the ADK
  OpenTelemetry exporter to MLflow's OTLP traces endpoint.
- One trace per case (trace tag `case_id`, `analyst_id`, `triage_engine`); spans per agent step, model
  call and MCP tool call, with latency and token counts.
- The `after_agent_callback` metrics from Phase 4 become span attributes instead of audit rows.

### LLM-judge evaluation (`scripts/eval_judge.py`)

- MLflow GenAI evaluate with Gemini Flash-Lite as judge on the 25 agent eval cases.
- Scorers: groundedness (1–5, claims supported by cited chunks and transactions), tone (1–5, IP-13),
  citation validity (deterministic: every citation resolves to a real `chunk_id`/`txn_id`).
- Thresholds: average groundedness ≥ 4, citation validity 100%. Runs nightly (not blocking).

### Gateway and fallback

- Preferred: the MLflow AI Gateway with route `triage`: primary = local champion endpoint,
  fallback = Gemini Flash-Lite; and route `triage-ab` with an 80/20 traffic split.
- If the installed MLflow gateway lacks fallback or traffic split: a small router in
  `src/copilot/models.py` (LiteLLM Router or custom) with the same behaviour, configured from env,
  logging the chosen backend on the trace. Recorded in an ADR either way.
- Health check: `GET /v1/models` on the local engine every 30 s; 3 consecutive failures switch
  triage to the fallback until it recovers.

### A/B experiment

- `scripts/ab_replay.py`: replays 200 test complaints (not used in training) through the API with
  the 80/20 split; records backend, triage output, latency, judge score and agreement with gold
  labels.
- Report (`docs/ab_experiment.md`): agreement with gold (product/issue F1 per arm), latency
  distributions, fallback rate, judge score per arm, cost per 1,000 cases (Gemini tokens vs local
  electricity, roughly), and a conclusion. States clearly that analyst approval is stood in for by
  the judge (ADR 0001 §6.4).

### Monitoring (`nightly.yml`, 02:17 IST = 20:47 UTC)

| Metric | Source | Alert threshold |
| --- | --- | --- |
| Triage JSON failure rate | Traces | > 2% per day |
| Fallback-to-Gemini rate | Gateway/router logs | > 5% per day |
| Median end-to-end latency | Traces | > 45 s |
| Analyst approval rate (approved without edit) | `cases` table | < 60% over 50 cases |
| Product mix vs training data | Weekly job | Any product share moves > 10 points |
| Judge groundedness | `eval_judge.py` | < 4.0 |

Nightly also runs `expire_memory.py`. A failing check opens a GitHub issue (label `monitoring`) with
the numbers. In CI there is no persistent traffic, so the nightly job replays a fixed slice to
produce traces; locally it reads the real traces.

### Other workflows

| Workflow | Trigger | Steps |
| --- | --- | --- |
| `promote.yml` | Manual, input = model version | Download the GGUF, full 600-example eval on CPU, `promote.py`, PR updating `models/champion.txt` |
| `release.yml` | Tag `v*` | Build and push versioned images to GHCR; attach the eval report (retrieval, agent, judge, fine-tune tables) to the release |

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P7.1 | `scripts/sync_prompts.py` + registry loading in `prompts.py` | App loads `@production`; changing a prompt creates a new version |
| P7.2 | Tracing (autolog or OTel exporter) | One trace per case with spans for steps, model and tool calls |
| P7.3 | `scripts/eval_judge.py` with three scorers | Results in MLflow `agent-eval` |
| P7.4 | Gateway routes or in-app router with fallback + health check | Killing the local engine switches to Gemini within 90 s |
| P7.5 | A/B route and `scripts/ab_replay.py` | 200 replayed cases logged |
| P7.6 | `docs/ab_experiment.md` | Written with tables and a conclusion |
| P7.7 | Monitoring checks script + `nightly.yml` with issue creation | A forced failure opens an issue |
| P7.8 | `promote.yml` | Dry run opens a PR |
| P7.9 | `release.yml` | Tag `v0.1.0` produces images and a release with the report |
| P7.10 | ADR: gateway vs in-app router (whichever was chosen) | Committed |

## Risks

| Risk | Mitigation |
| --- | --- |
| No ADK autolog in the installed MLflow | OpenTelemetry exporter path |
| MLflow gateway features differ by version | In-app router fallback with the same config shape |
| Judge cost on the free tier | Flash-Lite judge, nightly only, cached |

## Gate

- Traces visible per case in MLflow; prompts loaded from the registry.
- Gateway A/B run and written up.
