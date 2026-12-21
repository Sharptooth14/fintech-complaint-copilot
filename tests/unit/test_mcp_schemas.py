import json

import jsonschema
import pytest
from pydantic import ValidationError

from common.taxonomy import PRODUCTS
from mcp_server.errors import ErrorCode, ToolError, from_validation_error
from mcp_server.schemas import (
    QueryTransactionsInput,
    QueryTransactionsOutput,
    SearchPoliciesInput,
    SearchPoliciesOutput,
    tool_input_schema,
)


def test_search_defaults_and_strip():
    args = SearchPoliciesInput.model_validate({"query": "  late fee  "})
    assert args.query == "late fee"
    assert args.top_k == 5
    assert args.product is None and args.source is None


@pytest.mark.parametrize(
    "bad",
    [
        {"query": "  a "},  # 1 char after strip
        {"query": "x" * 501},
        {"query": "late fee", "top_k": 0},
        {"query": "late fee", "top_k": 11},
        {"query": "late fee", "product": "mortgage"},
        {"query": "late fee", "source": "rbi"},
        {"query": "late fee", "case_id": "bad id with spaces"},
    ],
)
def test_search_rejects(bad):
    with pytest.raises(ValidationError):
        SearchPoliciesInput.model_validate(bad)


def test_transactions_defaults():
    args = QueryTransactionsInput.model_validate({"query_name": "customer_profile"})
    assert (args.days, args.limit) == (30, 20)


@pytest.mark.parametrize(
    "bad",
    [
        {"query_name": "recent_transactions", "customer_id": "CUST-12345"},
        {"query_name": "recent_transactions", "customer_id": "cust-123456"},
        {"query_name": "recent_transactions", "customer_id": "CUST-123456' OR '1'='1"},
        {"query_name": "transaction_by_id", "txn_id": "TXN-9bf36035b6"},  # lower-case hex
        {"query_name": "transaction_by_id", "txn_id": "TXN-123"},
        {"query_name": "recent_transactions", "days": 0},
        {"query_name": "recent_transactions", "days": 181},
        {"query_name": "recent_transactions", "limit": 51},
        {"query_name": "select * from customers"},
    ],
)
def test_transactions_rejects(bad):
    with pytest.raises(ValidationError):
        QueryTransactionsInput.model_validate(bad)


def test_input_schema_is_simple_and_enforces_limits():
    schema = tool_input_schema(SearchPoliciesInput)
    text = json.dumps(schema)
    assert "anyOf" not in text and '"title"' not in text and "null" not in text
    assert schema["required"] == ["query"]
    assert schema["properties"]["product"]["enum"] == list(PRODUCTS)
    assert schema["properties"]["top_k"] == {
        "default": 5,
        "description": "Number of chunks to return.",
        "maximum": 10,
        "minimum": 1,
        "type": "integer",
    }
    # The advertised schema rejects what the model rejects.
    jsonschema.validate({"query": "late fee", "top_k": 3}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"query": "late fee", "top_k": 50}, schema)


def test_transactions_schema_enum_and_patterns():
    schema = tool_input_schema(QueryTransactionsInput)
    props = schema["properties"]
    assert props["query_name"]["enum"] == [
        "recent_transactions",
        "transaction_by_id",
        "disputes_for_customer",
        "customer_profile",
    ]
    assert props["customer_id"]["pattern"] == r"^CUST-\d{6}$"
    assert props["days"]["minimum"] == 1 and props["days"]["maximum"] == 180
    assert props["limit"]["maximum"] == 50
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"query_name": "x", "customer_id": "CUST-1"}, schema)


def test_simplify_keeps_property_named_title():
    from pydantic import BaseModel

    class M(BaseModel):
        title: str | None = None

    assert "title" in tool_input_schema(M)["properties"]


def test_output_models_round_trip():
    out = QueryTransactionsOutput(query_name="recent_transactions", row_count=1, rows=[{"a": "1"}])
    jsonschema.validate(out.model_dump(mode="json"), QueryTransactionsOutput.model_json_schema())
    empty = SearchPoliciesOutput(results=[])
    jsonschema.validate(empty.model_dump(mode="json"), SearchPoliciesOutput.model_json_schema())


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({}, ErrorCode.MISSING_PARAMETER),
        ({"query_name": "drop_table"}, ErrorCode.UNKNOWN_QUERY),
        ({"query_name": "recent_transactions", "days": 0}, ErrorCode.INVALID_ARGUMENT),
    ],
)
def test_validation_error_mapping(payload, code):
    with pytest.raises(ValidationError) as info:
        QueryTransactionsInput.model_validate(payload)
    assert from_validation_error(info.value).code is code


def test_error_message_never_echoes_the_value():
    hostile = "CUST-000001'; DROP TABLE customers; --"
    with pytest.raises(ValidationError) as info:
        QueryTransactionsInput.model_validate(
            {"query_name": "recent_transactions", "customer_id": hostile}
        )
    err = from_validation_error(info.value)
    assert "DROP" not in err.message and "customer_id" in err.message


def test_tool_error_result():
    result = ToolError(ErrorCode.NOT_FOUND, "no transaction with that txn_id").to_result()
    assert result.is_error
    assert result.structured_content == {
        "error_code": "NOT_FOUND",
        "message": "no transaction with that txn_id",
    }
    assert json.loads(result.content[0].text)["error_code"] == "NOT_FOUND"
