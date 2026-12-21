"""Structured outputs of the agent steps: `TriageResult`, `Findings` and `Draft`.

`Findings` and `Draft` are `output_schema`s of LLM agents, so their JSON schemas reach Gemini as
function declarations (`set_model_response`, see docs/adk_notes.md). Money fields are `Decimal`
in Python but advertised as plain numbers, and identifiers are plain strings: whether a citation
or a transaction id is real is checked deterministically in `postchecks.py`, not by the schema.

Phase 6 turns `TriageResult.issue` into the top-25 enum once the label map exists.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
    model_validator,
)

from common.taxonomy import Product

Urgency = Literal["low", "medium", "high"]
RegulationHint = Literal["reg_e", "reg_z", "fcra", "fdcpa", "none"]
Outcome = Literal["refund_full", "refund_partial", "denied", "escalated"]
Direction = Literal["debit", "credit"]
TxnStatus = Literal["success", "pending", "failed", "reversed"]

CUSTOMER_ID_PATTERN = r"^CUST-\d{6}$"
TXN_ID_PATTERN = r"^TXN-[0-9A-F]{10}$"
CHUNK_ID_PATTERN = r"^[a-z0-9.-]+:[0-9a-f]{10}$"

CENT = Decimal("0.01")
REFUND_CAP_USD = Decimal("1000000")


def _to_cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


# Parsed from a JSON number or string, rounded to cents; advertised to the model as a number.
Money = Annotated[
    Decimal,
    Field(ge=0, le=REFUND_CAP_USD),
    AfterValidator(_to_cents),
    # Dumped as "423.02" in every mode: ADK stores output_schema results with model_dump(), and
    # session state must stay JSON-serialisable (and exact to the cent).
    PlainSerializer(str, return_type=str, when_used="always"),
    WithJsonSchema({"type": "number", "minimum": 0}),
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TriageResult(_Strict):
    """One triage decision. Field order is the order the model is trained to emit."""

    product: Product
    sub_product: str = Field(min_length=1, max_length=60)
    issue: str = Field(min_length=1, max_length=80)
    urgency: Urgency
    regulation_hint: RegulationHint
    customer_id: str | None = Field(default=None, pattern=CUSTOMER_ID_PATTERN)


def triage_json_schema() -> dict[str, Any]:
    """JSON schema for constrained decoding (`response_format` json_schema).

    All fields are required so a grammar always emits every key, in declaration order.
    """
    schema = TriageResult.model_json_schema()
    schema["required"] = list(TriageResult.model_fields)
    return schema


# ---- Findings (investigator) ---------------------------------------------------------------


class PolicyChunk(_Strict):
    """A policy passage the investigator relied on, quoted from `search_policies`."""

    chunk_id: str = Field(min_length=1, max_length=80)
    doc_title: str = Field(min_length=1, max_length=200)
    section: str = Field(max_length=200)
    quote: str = Field(min_length=1, max_length=600, description="Verbatim excerpt, short.")


class TxnRecord(_Strict):
    """A transaction returned by `query_transactions`, copied without changes."""

    txn_id: str = Field(min_length=1, max_length=20)
    ts: str = Field(min_length=1, max_length=40, description="ISO 8601 timestamp.")
    amount_usd: Money = Field(description="Always positive; see direction.")
    direction: Direction
    channel: str = Field(max_length=20)
    status: TxnStatus
    description: str = Field(max_length=200)
    related_txn_id: str | None = None


class SimilarCase(_Strict):
    case_id: str = Field(min_length=1, max_length=64)
    outcome: Outcome


class Findings(_Strict):
    policy_chunks: list[PolicyChunk] = Field(max_length=10)
    transactions: list[TxnRecord] = Field(default_factory=list, max_length=50)
    similar_cases: list[SimilarCase] = Field(default_factory=list, max_length=3)
    assessment: str = Field(min_length=1, max_length=1500, description="One paragraph.")
    disputed_amount_usd: Money | None = None

    def citable_ids(self) -> set[str]:
        return {c.chunk_id for c in self.policy_chunks} | {t.txn_id for t in self.transactions}


# ---- Draft (drafter) -------------------------------------------------------------------------


class Draft(_Strict):
    resolution_note: str = Field(min_length=1, max_length=2000, description="For the analyst.")
    customer_reply: str = Field(min_length=1, max_length=3000)
    outcome: Outcome
    refund_amount_usd: Money = Decimal("0.00")
    citations: list[str] = Field(
        min_length=1, max_length=20, description="chunk_id and txn_id values from the findings."
    )
    next_steps: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _outcome_matches_amount(self) -> Draft:
        refund = self.outcome in ("refund_full", "refund_partial")
        if refund and self.refund_amount_usd <= 0:
            raise ValueError("a refund outcome needs refund_amount_usd > 0")
        if not refund and self.refund_amount_usd != 0:
            raise ValueError("refund_amount_usd must be 0 unless the outcome is a refund")
        return self
