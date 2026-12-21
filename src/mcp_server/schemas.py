"""Input and output models for the two tools. These are the source of the advertised JSON schemas.

The server validates arguments itself (not the SDK), so every violation becomes a structured
``INVALID_ARGUMENT``-style error with an audit row; see ``server.py``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from common.taxonomy import PolicySource, Product

MAX_TEXT_CHARS = 1200
CUSTOMER_ID_PATTERN = r"^CUST-\d{6}$"
TXN_ID_PATTERN = r"^TXN-[0-9A-F]{10}$"
CASE_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"

QueryName = Literal[
    "recent_transactions", "transaction_by_id", "disputes_for_customer", "customer_profile"
]

CaseId = Annotated[
    str | None,
    Field(
        default=None,
        pattern=CASE_ID_PATTERN,
        description="Set by the application, not the model. The X-Case-Id header wins.",
    ),
]


class SearchPoliciesInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=3, max_length=500),
        Field(description="What to look for: a complaint excerpt or an analyst question."),
    ]
    product: Product | None = Field(
        default=None, description="Only chunks tagged with this product."
    )
    source: PolicySource | None = Field(
        default=None, description="cfpb_reg (US regulations) or internal_policy."
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Number of chunks to return.")
    case_id: CaseId = None


class QueryTransactionsInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query_name: QueryName = Field(description="Which named, read-only query to run.")
    customer_id: str | None = Field(
        default=None,
        pattern=CUSTOMER_ID_PATTERN,
        description="Required except for transaction_by_id (where, if given, it must match).",
    )
    txn_id: str | None = Field(
        default=None, pattern=TXN_ID_PATTERN, description="Required for transaction_by_id."
    )
    days: int = Field(
        default=30, ge=1, le=180, description="Look-back window for recent_transactions."
    )
    limit: int = Field(default=20, ge=1, le=50, description="Maximum rows returned.")
    case_id: CaseId = None


class PolicyHit(BaseModel):
    chunk_id: str
    doc_title: str
    section: str
    text: str = Field(max_length=MAX_TEXT_CHARS)
    score: float
    source_url: str


class SearchPoliciesOutput(BaseModel):
    results: list[PolicyHit]


Cell = str | int | float | bool | None


class QueryTransactionsOutput(BaseModel):
    query_name: QueryName
    row_count: int
    rows: list[dict[str, Cell]]


def tool_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for a tool's arguments, simplified for function-calling models.

    Gemini's function declarations handle plain ``type`` + ``enum`` best, so ``anyOf [X, null]``
    (Pydantic's form for optional fields) collapses to ``X`` and titles are dropped. Optional
    fields are already optional because they are not in ``required``.
    """
    return _simplify(model.model_json_schema())  # type: ignore[no-any-return]


def _simplify(node: Any) -> Any:
    if isinstance(node, dict):
        any_of = node.get("anyOf")
        if isinstance(any_of, list):
            non_null = [s for s in any_of if s != {"type": "null"}]
            if len(non_null) == 1 and len(non_null) < len(any_of):
                rest = {k: v for k, v in node.items() if k != "anyOf"}
                node = {**non_null[0], **rest}
                if node.get("default", ...) is None:
                    node.pop("default")
        out = {k: _simplify(v) for k, v in node.items() if k not in ("title", "properties")}
        if isinstance(node.get("properties"), dict):  # property names are kept, even "title"
            out["properties"] = {k: _simplify(v) for k, v in node["properties"].items()}
        return out
    if isinstance(node, list):
        return [_simplify(v) for v in node]
    return node
