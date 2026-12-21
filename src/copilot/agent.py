"""Root agent: redact -> triage -> investigate -> draft.

`SequentialAgent` is deprecated in ADK 2.17 in favour of `Workflow`, which cannot yet nest LLM
agents; it is kept on the pinned 2.17.x (docs/adk_notes.md).

`adk web src` loads `copilot.agent.root_agent` (and `src/services.py` for the pgvector memory).
"""

from __future__ import annotations

import warnings

from google.adk.agents import SequentialAgent

from copilot.drafter import build_drafter
from copilot.investigator import build_investigator
from copilot.models import agent_model
from copilot.redactor import build_redactor
from copilot.triage import build_triage


def build_root_agent() -> SequentialAgent:
    model = agent_model()  # one instance, so the Flash -> Flash-Lite cooldown is shared
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="SequentialAgent is deprecated")
        return SequentialAgent(
            name="copilot",
            description="Complaint triage and resolution copilot.",
            sub_agents=[
                build_redactor(),
                build_triage(),
                build_investigator(model),
                build_drafter(model),
            ],
        )


root_agent = build_root_agent()
