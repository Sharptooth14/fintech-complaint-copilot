"""API end to end on the real database, session store and memory, with a scripted agent (P4.16).

Gemini is replaced by a scripted step after the real redactor, and the memory summariser by a
fake, so this runs in CI without a key.
"""

import json
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions

from api.main import create_app
from copilot.redactor import build_redactor

PHONE = "555-201-7788"
COMPLAINT = (
    f"I sent $423.02 on Dec 1 and the transfer failed but the money left my account. Call {PHONE}."
)
HEADERS = {"X-Analyst-Id": "itest-api"}

FINDINGS = {
    "policy_chunks": [
        {"chunk_id": "ip-03:cb71d68811", "doc_title": "IP-03", "section": "s", "quote": "q"}
    ],
    "transactions": [
        {
            "txn_id": "TXN-9BF36035B6",
            "ts": "2026-12-01T22:00:00+00:00",
            "amount_usd": "423.02",
            "direction": "debit",
            "channel": "p2p",
            "status": "failed",
            "description": "Transfer failed",
        }
    ],
    "similar_cases": [],
    "assessment": "Failed transfer, debited, not reversed.",
    "disputed_amount_usd": "423.02",
}
DRAFT = {
    "resolution_note": "Refund per [ip-03:cb71d68811] for [TXN-9BF36035B6].",
    "customer_reply": "We are refunding the $423.02 transfer that failed.",
    "outcome": "refund_full",
    "refund_amount_usd": "423.02",
    "citations": ["ip-03:cb71d68811", "TXN-9BF36035B6"],
    "next_steps": ["Post the credit"],
}


class Scripted(BaseAgent):
    fail: bool = False

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if self.fail:
            raise RuntimeError("boom")
        assert PHONE not in str(ctx.session.state.get("complaint_redacted"))
        triage = {
            "product": "money_transfer",
            "sub_product": "p2p",
            "issue": "failed_transfer",
            "urgency": "high",
            "regulation_hint": "reg_e",
            "customer_id": ctx.session.state.get("customer_id_hint") or "CUST-901001",
        }
        checks = {
            "failures": [],
            "passed": True,
            "attempts": 1,
            "refund_cap_usd": "423.02",
            "requires_senior_approval": False,
            "requires_manager_approval": False,
        }
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            actions=EventActions(
                state_delta={
                    "triage": triage,
                    "findings": FINDINGS,
                    "draft": DRAFT,
                    "postchecks": checks,
                    "metrics": {"scripted": {"latency_ms": 1}},
                }
            ),
        )


async def fake_llm(system: str, user: str, schema: dict[str, Any] | None) -> str:
    if schema:
        return json.dumps({"facts": [{"kind": "style", "fact": "Keep replies under 80 words."}]})
    return "Failed P2P transfer of $423.02, debited and not reversed; refunded in full."


def _client(fail: bool = False) -> TestClient:
    agent = SequentialAgent(
        name="copilot", sub_agents=[build_redactor(), Scripted(name="s", fail=fail)]
    )
    return TestClient(create_app(agent=agent, text_llm=fake_llm))


@pytest.fixture
def created(owner: Any) -> Iterator[list[str]]:
    ids: list[str] = []
    yield ids
    for cid in ids:
        owner.execute("DELETE FROM memory_episodic WHERE case_id = %s", (cid,))
        owner.execute("DELETE FROM audit_log WHERE case_id = %s", (cid,))
        owner.execute("DELETE FROM adk.events WHERE session_id = %s", (cid,))
        owner.execute("DELETE FROM adk.sessions WHERE id = %s", (cid,))
        owner.execute("DELETE FROM cases WHERE case_id = %s", (cid,))
    owner.execute("DELETE FROM memory_semantic WHERE analyst_id = %s", (HEADERS["X-Analyst-Id"],))


def _new_case(client: TestClient, created: list[str], **body: Any) -> dict[str, Any]:
    r = client.post("/cases", json={"complaint": COMPLAINT, **body}, headers=HEADERS)
    assert r.status_code == 201, r.text
    created.append(r.json()["case_id"])
    return r.json()


def test_case_to_pending_review_then_approve_writes_memory(created, owner) -> None:
    with _client() as client:
        case = _new_case(client, created, customer_id="CUST-901001")
        cid = case["case_id"]
        assert case["status"] == "pending_review"
        assert case["draft"]["outcome"] == "refund_full"
        assert case["postchecks"]["passed"] is True
        assert PHONE not in case["complaint_redacted"] and "<PHONE_1>" in case["complaint_redacted"]

        # The raw complaint is in no ADK table (it travelled as temp: state).
        dumped = owner.execute(
            "SELECT coalesce((SELECT string_agg(event_data::text, ' ') FROM adk.events"
            " WHERE session_id = %s), '') || (SELECT state::text FROM adk.sessions WHERE id = %s)",
            (cid, cid),
        ).fetchone()[0]
        assert PHONE not in dumped and "temp:" not in dumped

        assert client.get(f"/cases/{cid}").json()["status"] == "pending_review"
        r = client.post(f"/cases/{cid}/decision", json={"decision": "approve"}, headers=HEADERS)
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "approved"
        assert r.json()["final_text"] == DRAFT["customer_reply"]
        assert r.json()["decided_by"] == "itest-api"

        row = owner.execute(
            "SELECT product, outcome, customer_id FROM memory_episodic WHERE case_id = %s", (cid,)
        ).fetchone()
        assert row == ("money_transfer", "refund_full", "CUST-901001")

        actions = [a["action"] for a in client.get(f"/cases/{cid}/audit").json()]
        assert actions[0] == "case_created" and "case_ready" in actions
        assert actions[-1] == "decision"

        # Decided cases cannot be decided again.
        again = client.post(f"/cases/{cid}/decision", json={"decision": "reject"}, headers=HEADERS)
        assert again.status_code == 409


def test_reject_leaves_no_memory_row(created, owner) -> None:
    with _client() as client:
        cid = _new_case(client, created)["case_id"]
        r = client.post(f"/cases/{cid}/decision", json={"decision": "reject"}, headers=HEADERS)
        assert r.json()["status"] == "rejected" and r.json()["final_text"] is None
    n = owner.execute("SELECT count(*) FROM memory_episodic WHERE case_id = %s", (cid,)).fetchone()
    assert n[0] == 0


def test_edit_needs_text_and_stores_a_support_one_fact(created, owner) -> None:
    with _client() as client:
        cid = _new_case(client, created)["case_id"]
        bad = client.post(f"/cases/{cid}/decision", json={"decision": "edit"}, headers=HEADERS)
        assert bad.status_code == 422
        r = client.post(
            f"/cases/{cid}/decision",
            json={"decision": "edit", "final_text": "Refund of $423.02 posted today."},
            headers=HEADERS,
        )
        assert r.json()["status"] == "edited"
    support = owner.execute(
        "SELECT support_count FROM memory_semantic WHERE analyst_id = %s", ("itest-api",)
    ).fetchall()
    assert support == [(1,)]  # one edit: stored, but below the preload threshold


def test_agent_failure_marks_the_case_failed(created) -> None:
    with _client(fail=True) as client:
        case = _new_case(client, created)
        assert case["status"] == "failed"
        assert case["failure_reason"] == "agent error: RuntimeError"
        r = client.post(
            f"/cases/{case['case_id']}/decision", json={"decision": "approve"}, headers=HEADERS
        )
        assert r.status_code == 409


def test_input_validation() -> None:
    with _client() as client:
        assert client.post("/cases", json={"complaint": COMPLAINT}).status_code == 422
        bad_header = {"X-Analyst-Id": "bad id!"}
        assert (
            client.post("/cases", json={"complaint": COMPLAINT}, headers=bad_header).status_code
            == 422
        )
        r = client.post(
            "/cases", json={"complaint": COMPLAINT, "customer_id": "CUST-1"}, headers=HEADERS
        )
        assert r.status_code == 422
        assert client.get("/cases/CASE-000000000000").status_code == 404
        assert client.get("/cases/not-a-case").status_code == 422


def test_erasure_endpoint(created, owner) -> None:
    with _client() as client:
        cid = _new_case(client, created, customer_id="CUST-997001")["case_id"]
        client.post(f"/cases/{cid}/decision", json={"decision": "approve"}, headers=HEADERS)
        r = client.delete("/customers/CUST-997001/memory", headers=HEADERS)
        assert r.json() == {"customer_id": "CUST-997001", "episodic_deleted": 1}
        assert client.delete("/customers/bad/memory", headers=HEADERS).status_code == 422


def test_health(created) -> None:
    with _client() as client:
        body = client.get("/health").json()
        assert body["checks"]["database"] == "ok"
        assert body["checks"]["mcp"] in ("ok",) or body["checks"]["mcp"].startswith("error")
