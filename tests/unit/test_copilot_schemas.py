"""Draft TriageResult and the JSON schema sent to the model server for constrained decoding."""

import json

import jsonschema
import pytest
from pydantic import ValidationError

from common.taxonomy import PRODUCTS
from copilot.schemas import TriageResult, triage_json_schema

VALID = {
    "product": "credit_card",
    "sub_product": "general_purpose_card",
    "issue": "billing_dispute",
    "urgency": "medium",
    "regulation_hint": "reg_z",
    "customer_id": None,
}


def test_valid_result_parses() -> None:
    assert TriageResult.model_validate(VALID).product == "credit_card"
    assert TriageResult.model_validate({**VALID, "customer_id": "CUST-004517"}).customer_id


@pytest.mark.parametrize(
    "change",
    [
        {"product": "mortgage"},
        {"urgency": "urgent"},
        {"regulation_hint": "reg_x"},
        {"customer_id": "CUST-123"},
        {"customer_id": "cust-004517"},
        {"sub_product": ""},
        {"extra": "field"},
    ],
)
def test_invalid_result_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TriageResult.model_validate({**VALID, **change})


def test_schema_requires_every_field_in_order() -> None:
    schema = triage_json_schema()
    assert schema["required"] == list(TriageResult.model_fields)
    assert list(schema["properties"]) == schema["required"]
    assert set(schema["properties"]["product"]["enum"]) == set(PRODUCTS)


def test_schema_agrees_with_model() -> None:
    schema = triage_json_schema()
    jsonschema.validate(VALID, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({k: v for k, v in VALID.items() if k != "customer_id"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**VALID, "customer_id": "CUST-1"}, schema)
    json.dumps(schema)  # serializable as a response_format payload
