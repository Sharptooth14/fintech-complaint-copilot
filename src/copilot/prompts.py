"""Prompt templates from `prompts/*.md` (the MLflow prompt registry replaces this in Phase 7).

Templates use `$name` placeholders (`string.Template`) so JSON braces in prompts and values need
no escaping. A missing value raises `KeyError`; a value is never re-expanded, so a `$` or `{` in
a complaint is inserted as typed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


@lru_cache
def load(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(name: str, **values: str) -> str:
    return Template(load(name)).substitute(values)


def complaint_block(complaint: str) -> str:
    """The triage user message. Fine-tuning data (`datagen/cfpb.py`) uses the same wrapper."""
    return f"<complaint>\n{complaint}\n</complaint>"
