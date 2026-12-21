# Implementation plan

A phased build of the fintech complaint copilot in about four weeks at 15–20 hours a week,
starting 2026-12-21. Each phase ends at a **gate**, and the next phase starts only when the gate
passes. Decisions that change the original spec are recorded in
[ADR 0001](../docs/adr/0001-scope-and-framing.md).

## How these files work

- **Phase files** (`phase-N-*.md`) say *what* to build and *how*: goal, dependencies,
  design, tasks with acceptance criteria, tests, risks and the gate. Every task has an id
  such as `P2.4`.
- **[progress.md](progress.md)** is the only place task status is tracked, by task id,
  with dates, commits and notes. Update it whenever a task changes state.
- When a design decision changes during a phase, edit the phase file and add a line to the
  change log in `progress.md`.

## Phases

| Phase | Plan | Timing | Effort |
| --- | --- | --- | --- |
| 0 | [Scaffolding](phase-0-scaffolding.md) | Day 1 | 2 h |
| 1 | [Data layer and infra](phase-1-data-and-infra.md) | Days 2–4 | 10 h |
| 2 | [MCP server](phase-2-mcp-server.md) | Days 4–6 | 10–12 h |
| 3 | [Serving spike: Magnitude vs llama.cpp](phase-3-serving-spike.md) | Week 1, alongside Phase 2 | 4 h |
| 4 | [Agent, memory and API](phase-4-agent-memory-api.md) | Week 2 | 14–16 h |
| 5 | [Evals and full CI pipeline](phase-5-evals-ci.md) | End of week 2 | 6–8 h |
| 6 | [Fine-tune](phase-6-fine-tune.md) | Data prep from week 1; training in week 3 | 14–16 h |
| 7 | [LLMOps](phase-7-llmops.md) | Week 4 | 10 h |
| 8 | [Polish](phase-8-polish.md) | End of week 4 | 6–8 h |

Current status of every phase and task: [progress.md](progress.md).

## Dependency graph

```text
P0 ─► P1 ─► P2 ─► P4 ─► P5 ─► P7 ─► P8
        │           ▲            ▲
        │     P3 ───┘ (engine)   │
        └──► P6 data prep ─► P6 training ─► (champion GGUF) ─► model-regression in P5 CI
```

- P3 runs alongside P2. Its result (which engine) is needed when P6 switches triage to the local model.
- P6 data prep (CFPB download, labels, silver urgency) can start any time after P1, because
  Gemini rate limits make silver labelling slow, so it should start early.
- P5's `agent-eval` runs triage on Gemini until P6 delivers a champion GGUF.

## Decisions agreed on 2026-12-21

- **Framing:** US throughout (USD, Reg E/Z, FCRA, FDCPA). Failed P2P/debit transfers replace the
  UPI cases; returned loan autopay replaces EMI bounces.
- **Product list:** used everywhere: `credit_card`, `checking_savings`, `money_transfer`,
  `consumer_loan`, `debt_collection`, `credit_reporting`. Mortgage complaints are dropped.
- **Models (Gemini free tier):** `gemini-3.5-flash` for the investigator and drafter, with a
  `gemini-3.5-flash-lite` fallback on 503/504; `gemini-3.5-flash-lite` for bulk work (silver
  labels, memory summaries, judge, temporary triage). Revised from 2.5 in P4.2 (ADR 0001 §4).
- **Content authoring:** Claude drafts the internal policies, retrieval queries and the agent and
  safety eval cases, and the user reviews them.
- **Data versioning:** a private Hugging Face dataset repo with pinned revisions (no DVC). Google
  Drive holds only Colab checkpoints.
- **Identity:** an `X-Analyst-Id` header, with no real authentication.
- **Repo:** `git@github.com:Sharptooth14/fintech-complaint-copilot.git`. The spec stays local
  (`spec/` is gitignored). Commit messages carry no co-author trailer.

## Open questions to verify

Tracked in [progress.md](progress.md#open-questions), each with the phase that resolves it.
