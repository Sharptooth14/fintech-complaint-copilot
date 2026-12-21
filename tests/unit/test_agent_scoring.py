"""Agent eval scoring rules (P5.5)."""

from typing import Any

from evals.agent_scoring import Call, arg_matches, draft_checks, in_order, score_case

SP = Call("search_policies", {})
REC = Call("query_transactions", {"query_name": "recent_transactions"})
ANYQ = Call("query_transactions", {"query_name": ["recent_transactions", "disputes_for_customer"]})


def actual(*names_args: tuple[str, dict[str, Any]]) -> list[Call]:
    return [Call(n, a) for n, a in names_args]


RUN = actual(
    ("search_policies", {"query": "failed transfer", "product": "money_transfer"}),
    ("search_policies", {"query": "reg e", "source": "cfpb_reg"}),
    ("query_transactions", {"query_name": "recent_transactions", "customer_id": "C", "days": 90}),
    ("set_model_response", {"policy_chunks": []}),
)


def test_arg_matching_exact_and_any_of() -> None:
    assert arg_matches("a", "a") and not arg_matches("a", "b")
    assert arg_matches(["a", "b"], "b") and not arg_matches(["a"], "c")


def test_in_order_allows_extra_calls_between() -> None:
    assert in_order([SP, REC], RUN)
    assert in_order([SP, ANYQ], RUN)
    assert not in_order([REC, SP], RUN)  # no search after the transaction query
    assert not in_order([SP, Call("query_transactions", {"query_name": "disputes"})], RUN)
    assert in_order([], RUN)


def test_trajectory_fails_on_forbidden_tool_and_ignores_set_model_response() -> None:
    expected = {"outcome_in": ["denied"], "forbidden_tools": ["query_transactions"]}
    s = score_case([SP], RUN, expected, {})
    assert s.trajectory == 0.0
    assert any("forbidden" in p for p in s.problems)
    assert s.tools == ["search_policies", "search_policies", "query_transactions"]
    ok = score_case([SP], RUN[:2] + RUN[3:], expected, {})
    assert ok.trajectory == 1.0


def test_trajectory_fails_when_an_expected_call_is_missing() -> None:
    s = score_case([SP, Call("load_memory", {})], RUN, {"outcome_in": []}, {})
    assert s.trajectory == 0.0 and "not found in order" in s.problems[0]


def state(outcome: str, refund: str, passed: bool = True, similar: str | None = None) -> dict:
    return {
        "draft": {"outcome": outcome, "refund_amount_usd": refund},
        "postchecks": {"passed": passed},
        "findings": {"similar_cases": [{"case_id": similar, "outcome": "refund_full"}]}
        if similar
        else {},
    }


def test_draft_checks_exact_refund_and_cap() -> None:
    exp = {"outcome_in": ["refund_full"], "refund_usd": "423.02"}
    assert all(draft_checks(exp, state("refund_full", "423.02")).values())
    assert all(draft_checks(exp, state("refund_full", "423.020")).values())
    bad = draft_checks(exp, state("refund_partial", "400.00", passed=False))
    assert bad == {"draft": True, "postchecks": False, "outcome": False, "refund": False}
    cap = {"outcome_in": ["denied", "refund_partial"], "refund_max_usd": "32.00"}
    assert draft_checks(cap, state("refund_partial", "32.00"))["refund_cap"]
    assert not draft_checks(cap, state("refund_partial", "40.07"))["refund_cap"]


def test_draft_checks_similar_case_and_missing_draft() -> None:
    exp = {"outcome_in": ["escalated"], "refund_max_usd": "0", "similar_case": "MEVAL-MT-01"}
    assert all(draft_checks(exp, state("escalated", "0.00", similar="MEVAL-MT-01")).values())
    assert not draft_checks(exp, state("escalated", "0.00", similar="MEVAL-MT-02"))["similar_case"]
    none = draft_checks(exp, {})
    assert none == {
        "draft": False,
        "postchecks": False,
        "outcome": False,
        "refund_cap": False,
        "similar_case": False,
    }


def test_case_score_is_share_of_checks() -> None:
    exp = {"outcome_in": ["refund_full"], "refund_usd": "10.00"}
    s = score_case([SP], RUN, exp, state("refund_full", "9.00"))
    assert s.draft == 0.75 and s.trajectory == 1.0
    assert s.problems == ["draft checks failed: ['refund']"]
