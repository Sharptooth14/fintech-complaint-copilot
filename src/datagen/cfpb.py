"""Turn CFPB complaints into triage fine-tuning examples (Phase 6).

Shared by `scripts/build_sft_data.py`, the urgency labeller and the baselines, so every step
applies the same rules:

- `rule_urgency`: the "high" urgency rules (keywords and CFPB issues). Complaints the
  rules do not mark go to Gemini for a silver label.
- `inject_customer_id`: puts a `CUST-######` sentence at a sentence boundary (P6.6).
- `chat_example`: the chat-format record: the short fine-tune prompt (`prompts/triage_ft.md`,
  used at run time with the fine-tuned model) and the run-time user wrapper (`complaint_block`).
"""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from copilot.prompts import complaint_block, load
from copilot.schemas import TriageResult

LABEL_MAPS = Path(__file__).resolve().parents[2] / "data" / "label_maps"
OTHER = "other"

# ---- Label maps (data/label_maps/*.csv) ------------------------------------------------------


@dataclass(frozen=True)
class LabelMaps:
    # (CFPB product, CFPB sub-product) -> (product, sub_product). Pairs not listed are dropped.
    product: dict[tuple[str, str], tuple[str, str]]
    # CFPB issue -> issue label; issues not listed become "other".
    issue: dict[str, str]
    # (product or "*", issue or "*", regulation hint), first match wins.
    regulation: list[tuple[str, str, str]]

    def map_product(self, cfpb_product: str, cfpb_sub_product: str) -> tuple[str, str] | None:
        return self.product.get((cfpb_product, cfpb_sub_product or ""))

    def map_issue(self, cfpb_issue: str) -> str:
        return self.issue.get(cfpb_issue, OTHER)

    def regulation_hint(self, product: str, issue: str) -> str:
        for p, i, hint in self.regulation:
            if p in ("*", product) and i in ("*", issue):
                return hint
        return "none"

    def sub_products(self, product: str) -> set[str]:
        return {s for p, s in self.product.values() if p == product}

    def issues(self) -> set[str]:
        return set(self.issue.values())


def _rows(name: str) -> list[dict[str, str]]:
    with (LABEL_MAPS / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache
def load_label_maps() -> LabelMaps:
    return LabelMaps(
        product={
            (r["cfpb_product"], r["cfpb_sub_product"]): (r["product"], r["sub_product"])
            for r in _rows("product.csv")
        },
        issue={r["cfpb_issue"]: r["issue"] for r in _rows("issue.csv")},
        regulation=[
            (r["product"], r["issue"], r["regulation_hint"]) for r in _rows("regulation.csv")
        ],
    )


# ---- Urgency rules ---------------------------------------------------------------------------

# Words that make a complaint "high" on their own (the triage prompt's definition).
_HIGH_WORDS = [
    r"fraud\w*",
    r"identity theft",
    r"stole[n]?",
    r"unauthori[sz]ed",
    r"scam(?:med|mer|s)?",
    r"foreclos\w+",
    r"repossess\w*",
    r"lawsuit",
    r"attorney",
    r"lawyer",
    r"su(?:e|ed|ing)",
    r"harass\w*",
    r"threat\w*",
    r"servicemember",
    r"active duty",
    r"military",
    r"veteran",
    r"elderly",
    r"senior citizen",
]
HIGH_WORDS_RE = re.compile(r"(?i)\b(?:" + "|".join(_HIGH_WORDS) + r")\b")

# CFPB issues / sub-issues that are high whatever the wording.
HIGH_ISSUES = frozenset(
    {
        "Fraud or scam",
        "Identity theft protection or other monitoring services",
        "Threatened to contact someone or share information improperly",
        "Took or threatened to take negative or legal action",
        "Problem with fraud alerts or security freezes",
    }
)
HIGH_SUB_ISSUES = frozenset(
    {
        "Debt was result of identity theft",
        "Card was charged for something you did not purchase with the card",
        "Transaction was not authorized",
        "Threatened or suggested your credit would be damaged",
        "Threatened to arrest you or take you to jail if you do not pay",
        "Threatened to sue you for very old debt",
        "Used obscene, profane, or other abusive language",
        "You never received your money",
    }
)
# CFPB tags ("Servicemember", "Older American") are not used: they come from the complaint form,
# not the text, so the model could not learn them. The words above catch the text mentions.


def rule_urgency(narrative: str, issue: str, sub_issue: str) -> str | None:
    """'high' when a rule fires, else None (the complaint needs a model label)."""
    if issue in HIGH_ISSUES or sub_issue in HIGH_SUB_ISSUES:
        return "high"
    if HIGH_WORDS_RE.search(narrative):
        return "high"
    return None


def rule_reason(narrative: str, issue: str, sub_issue: str) -> str:
    """Which rule fired, for the hand-check report."""
    if issue in HIGH_ISSUES:
        return f"issue:{issue}"
    if sub_issue in HIGH_SUB_ISSUES:
        return f"sub_issue:{sub_issue}"
    m = HIGH_WORDS_RE.search(narrative)
    return f"word:{m.group(0).lower()}" if m else ""


# ---- customer_id injection -------------------------------------------------------------------

ID_TEMPLATES = (
    "My customer ID is {cid}.",
    "My customer ID with the bank is {cid}.",
    "Customer ID: {cid}.",
    "For reference, my customer number is {cid}.",
    "I am customer {cid}.",
    "Please look up my profile, customer ID {cid}.",
    "(Customer ID {cid})",
    "You can find my account under customer ID {cid}.",
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def new_customer_id(rng: random.Random) -> str:
    return f"CUST-{rng.randrange(1_000_000):06d}"


def inject_customer_id(text: str, rng: random.Random) -> tuple[str, str]:
    """Insert an id sentence at a random sentence boundary (or the start or end).

    Returns the new text and the id. Every boundary, including both ends, is equally likely.
    """
    cid = new_customer_id(rng)
    sentence = rng.choice(ID_TEMPLATES).format(cid=cid)
    cuts = [0, *(m.start() for m in _SENTENCE_END.finditer(text)), len(text)]
    at = rng.choice(cuts)
    if at == 0:
        return f"{sentence} {text.lstrip()}", cid
    if at == len(text):
        return f"{text.rstrip()} {sentence}", cid
    return f"{text[:at]} {sentence}{text[at:]}", cid


# ---- Chat format ----------------------------------------------------------------------------


def label_json(label: TriageResult) -> str:
    """The assistant turn: JSON only, keys in schema order, the style of the prompt's example."""
    return json.dumps(label.model_dump(mode="json"), ensure_ascii=False)


# The fine-tuned model is trained (and served) with a short system prompt: the label vocabulary
# is learned from the data, and the full prompt (`triage`, 770 tokens) would be ~75% of every
# training example. Base models and Gemini are evaluated with the full prompt.
SFT_PROMPT = "triage_ft"


def chat_example(complaint: str, label: TriageResult, **meta: Any) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": load(SFT_PROMPT)},
            {"role": "user", "content": complaint_block(complaint)},
            {"role": "assistant", "content": label_json(label)},
        ],
        **meta,
    }
