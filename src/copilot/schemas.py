"""Structured outputs of the agent steps.

`TriageResult` is the draft used by the Phase 3 serving benchmark; P4.3 adds `Findings`, `Draft`
and `Citation`, and Phase 6 turns `issue` into the top-25 enum once the label map exists.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from common.taxonomy import Product

Urgency = Literal["low", "medium", "high"]
RegulationHint = Literal["reg_e", "reg_z", "fcra", "fdcpa", "none"]
CUSTOMER_ID_PATTERN = r"^CUST-\d{6}$"


class TriageResult(BaseModel):
    """One triage decision. Field order is the order the model is trained to emit."""

    model_config = ConfigDict(extra="forbid")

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
