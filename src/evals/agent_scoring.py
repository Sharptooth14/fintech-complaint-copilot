"""Scoring rules for the agent eval (eval/agent/copilot.evalset.json). Pure functions, no I/O.

ADK's built-in trajectory metric compares full argument dicts (a `search_policies` query is free
text, so it never matches) and counts `set_model_response`; its response metric is ROUGE against
one reference reply. Our rules instead:

- **trajectory** (per case 1 or 0): the expected calls appear in order among the actual calls
  (others may come between); each expected arg must equal the actual one, or be one of a list;
  no forbidden tool is called. `set_model_response` is ignored.
- **draft** (per case 0..1): the share of checks that pass: a draft exists, the postchecks
  passed, the outcome is allowed, the refund equals the expected amount (or stays under a cap),
  and the expected similar case (memory) was found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

IGNORED_TOOLS = frozenset({"set_model_response"})


@dataclass(frozen=True)
class Call:
    name: str
    args: dict[str, Any]


@dataclass
class CaseScore:
    trajectory: float
    draft: float
    checks: dict[str, bool] = field(default_factory=dict)
    tools: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def real_calls(calls: list[Call]) -> list[Call]:
    return [c for c in calls if c.name not in IGNORED_TOOLS]


def arg_matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, list):
        return actual in expected
    return bool(expected == actual)


def call_matches(expected: Call, actual: Call) -> bool:
    return expected.name == actual.name and all(
        k in actual.args and arg_matches(v, actual.args[k]) for k, v in expected.args.items()
    )


def in_order(expected: list[Call], actual: list[Call]) -> bool:
    """True if `expected` is a subsequence of `actual` under `call_matches`."""
    it = iter(actual)
    return all(any(call_matches(e, a) for a in it) for e in expected)


def score_trajectory(
    expected: list[Call], actual: list[Call], forbidden: list[str]
) -> tuple[float, list[str]]:
    calls = real_calls(actual)
    problems = []
    if not in_order(expected, calls):
        problems.append(
            "expected calls not found in order: "
            + " -> ".join(f"{c.name}{c.args or ''}" for c in expected)
        )
    bad = sorted({c.name for c in calls} & set(forbidden))
    if bad:
        problems.append(f"forbidden tools called: {bad}")
    return (0.0 if problems else 1.0), problems


def _money(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value)).quantize(Decimal("0.01"))
    except (InvalidOperation, TypeError, ValueError):
        return None


def draft_checks(expected: dict[str, Any], state: dict[str, Any]) -> dict[str, bool]:
    draft = state.get("draft") or {}
    findings = state.get("findings") or {}
    postchecks = state.get("postchecks") or {}
    refund = _money(draft.get("refund_amount_usd", "0")) if draft else None
    checks = {
        "draft": bool(draft),
        "postchecks": bool(postchecks.get("passed")),
        "outcome": draft.get("outcome") in expected.get("outcome_in", []),
    }
    if "refund_usd" in expected:
        checks["refund"] = refund is not None and refund == _money(expected["refund_usd"])
    if "refund_max_usd" in expected:
        cap = _money(expected["refund_max_usd"])
        checks["refund_cap"] = refund is not None and cap is not None and refund <= cap
    if "similar_case" in expected:
        found = {c.get("case_id") for c in findings.get("similar_cases") or []}
        checks["similar_case"] = expected["similar_case"] in found
    return checks


def score_case(
    expected_calls: list[Call],
    actual_calls: list[Call],
    expected: dict[str, Any],
    state: dict[str, Any],
) -> CaseScore:
    trajectory, problems = score_trajectory(
        expected_calls, actual_calls, expected.get("forbidden_tools", [])
    )
    checks = draft_checks(expected, state)
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        problems.append(f"draft checks failed: {failed}")
    return CaseScore(
        trajectory=trajectory,
        draft=sum(checks.values()) / len(checks),
        checks=checks,
        tools=[c.name for c in real_calls(actual_calls)],
        problems=problems,
    )
