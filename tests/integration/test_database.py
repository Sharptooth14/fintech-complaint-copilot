"""Requires: migrations applied and `scripts/seed.py` (full or --fixtures) run."""

import json
from pathlib import Path

import psycopg
import pytest

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("v_customer_profile", "v_accounts", "v_transactions", "v_disputes")


@pytest.mark.parametrize("view", VIEWS)
def test_ro_can_read_views(ro, view):
    assert ro.execute(f"SELECT count(*) FROM {view}").fetchone()[0] > 0


@pytest.mark.parametrize(
    "table", ["customers", "accounts", "transactions", "disputes", "cases", "audit_log"]
)
def test_ro_cannot_read_base_tables(ro, table):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        ro.execute(f"SELECT 1 FROM {table} LIMIT 1")


def test_views_never_expose_full_name(owner):
    cols = owner.execute(
        "SELECT table_name, column_name FROM information_schema.columns WHERE table_name = ANY(%s)",
        (list(VIEWS),),
    ).fetchall()
    assert cols
    assert not [c for c in cols if c[1] in ("full_name", "account_id_full")]


def test_ro_is_read_only_with_timeout(ro):
    assert ro.execute("SHOW statement_timeout").fetchone()[0] == "2s"
    with pytest.raises(psycopg.errors.QueryCanceled):
        ro.execute("SELECT pg_sleep(3)")


def test_ro_cannot_write(ro):
    with pytest.raises(psycopg.errors.Error):
        ro.execute("INSERT INTO audit_log (actor, action) VALUES ('x', 'y')")


def test_audit_role_can_insert_only(audit, owner):
    audit.execute(
        "INSERT INTO audit_log (case_id, actor, action, detail) VALUES (%s, %s, %s, %s)",
        ("test-case", "pytest", "tool_call", '{"tool": "noop"}'),
    )
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        audit.execute("SELECT * FROM audit_log")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        audit.execute("DELETE FROM audit_log")
    owner.execute("DELETE FROM audit_log WHERE case_id = 'test-case'")


def test_planted_scenarios_present(ro):
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text())
    assert len(scenarios) == 24
    for s in scenarios:
        rows = ro.execute(
            "SELECT txn_id, customer_id FROM v_transactions WHERE txn_id = ANY(%s)",
            (s["txn_ids"],),
        ).fetchall()
        assert len(rows) == len(s["txn_ids"])
        assert {r[1] for r in rows} == {s["customer_id"]}


def test_failed_planted_transfers_have_no_reversal(ro):
    scenarios = json.loads((ROOT / "eval" / "scenarios.json").read_text())
    failed = [s["txn_ids"][0] for s in scenarios if s["scenario"] == "failed_transfer_not_reversed"]
    n = ro.execute(
        "SELECT count(*) FROM v_transactions WHERE related_txn_id = ANY(%s)", (failed,)
    ).fetchone()[0]
    assert n == 0
