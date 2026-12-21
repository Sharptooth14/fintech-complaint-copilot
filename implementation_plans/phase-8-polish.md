# Phase 8: Polish

**Goal:** a stranger (or an interviewer) can understand, run and judge the project in minutes: a
README with measured results, ADRs that answer "why", a five-command quick start, and a short demo
video. Resume bullets contain only numbers produced by real runs.

**Depends on:** Phases 0–7.
**Effort:** 6–8 h.

## Design

### README structure

1. One-paragraph pitch + architecture diagram (Mermaid or SVG in `docs/`).
2. Demo GIF/video link (3 minutes).
3. Results:
   - Fine-tune table (all six systems × all metrics), plus the error analysis (top 3 confused issue pairs).
   - Retrieval (Recall@5, MRR; dense vs BM25 vs hybrid).
   - Agent eval (trajectory, response match), judge scores, safety results.
   - Serving (Magnitude vs llama.cpp on this laptop: tokens/s, latency, RAM).
   - A/B summary.
   - End-to-end latency breakdown per step.
4. How it works: request flow, guardrails table, memory design, LLMOps loop.
5. Quick start (five commands) + full setup link.
6. Honest notes: synthetic customers and transactions; real CFPB complaint text; silver urgency
   labels with measured agreement; free-tier limits; what is not production-ready.
7. Repo map and links to ADRs.

### ADRs (`docs/adr/`)

| # | Decision |
| --- | --- |
| 0001 | Scope, US framing, spec corrections (done) |
| 0002 | Named queries over text-to-SQL (written in Phase 2) |
| 0003 | Sequential agent over a free-form planner |
| 0004 | Custom pgvector memory over Vertex AI Memory Bank |
| 0005 | 4B local model for triage only; Gemini for multi-step reasoning (written 2026-12-21, model-size runs) |
| 0006 | MLflow only (over Langfuse / Phoenix / W&B) |
| 0007 | Gateway vs in-app router (written in Phase 7) |

Each ADR: context, decision, alternatives considered, consequences; under one page.

### Demo video (3 minutes)

1. Post a duplicate-charge complaint with raw PII → show redaction.
2. Triage on the local model (show latency).
3. Investigator tool calls in the trace (policy chunks, transactions, similar case).
4. Draft with citations; analyst edits and approves → memory row appears.
5. A second, similar complaint recalls the first case.
6. Quick look at the CI checks blocking a bad PR and the MLflow registry/promotion.

## Tasks

| ID | Task | Acceptance criteria |
| --- | --- | --- |
| P8.1 | Architecture diagram | In README; matches the code |
| P8.2 | README results tables filled from MLflow runs | Every number traceable to a run id |
| P8.3 | README honest-notes section | Written |
| P8.4 | ADRs 0003–0006 | Committed |
| P8.5 | `make setup` tested on a fresh clone (new WSL dir) | Under 30 minutes; issues fixed |
| P8.6 | Quick start reduced to five commands | Verified |
| P8.7 | Demo video recorded and linked | Link in README |
| P8.8 | Resume bullets with real numbers (kept in local `spec/`, not the repo) | Drafted for the user |
| P8.9 | Final pass: pin action versions and image tags; remove dead code; coverage ≥ 80% | CI green |
| P8.10 | Stretch: Terraform for Cloud Run + `deploy-gcp.yml` (Workload Identity Federation) | Optional; needs a GCP project with billing |

## Gate

- The spec's week-4 checklist is complete: traces and prompt registry (P7), A/B write-up (P7),
  README with diagram, results, latency and demo video, five ADRs.
