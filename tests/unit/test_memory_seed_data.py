"""The memory eval data (P5.1): 30 cases, 5 per product, 2 expired; 15 valid probes."""

import json
from collections import Counter
from pathlib import Path

from common.taxonomy import PRODUCTS
from evals.memory_seed import PREFIX, SEED, load_jsonl, load_seed_cases

PROBES = Path(SEED).parent / "probes.jsonl"


def test_seed_cases_cover_every_product_and_two_are_expired() -> None:
    cases = load_seed_cases()
    assert len(cases) == 30
    assert Counter(c.product for c in cases) == dict.fromkeys(PRODUCTS, 5)
    assert sorted(c.case_id for c in cases if c.expired) == ["MEVAL-CC-05", "MEVAL-MT-05"]
    assert all(c.case_id.startswith(PREFIX) for c in cases)
    assert all(len(c.summary.split()) <= 120 for c in cases)
    assert {c.outcome for c in cases} <= {"refund_full", "refund_partial", "denied", "escalated"}
    assert "CUST-" not in json.dumps([c.summary for c in cases])


def test_probes_point_at_live_or_expired_seed_cases() -> None:
    cases = {c.case_id: c for c in load_seed_cases()}
    probes = load_jsonl(PROBES)
    assert len(probes) == 15
    expired = [p for p in probes if p["expired_case_id"]]
    assert len(expired) == 3
    for p in probes:
        target = cases[p["expected_case_id"] or p["expired_case_id"]]
        assert target.product == p["product"]
        assert target.expired == (p["expected_case_id"] is None)
