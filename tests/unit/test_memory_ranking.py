"""Episodic memory re-ranking (P4.12)."""

import itertools
import math
from datetime import UTC, datetime, timedelta

import pytest

from memory.ranking import (
    OUTCOME_WEIGHTS,
    Candidate,
    outcome_weight,
    rank,
    recency,
    score,
)

NOW = datetime(2026, 12, 21, tzinfo=UTC)


def cand(case_id: str, cosine: float, age_days: float, outcome: str = "denied") -> Candidate:
    return Candidate(case_id, f"summary {case_id}", outcome, cosine, NOW - timedelta(days=age_days))


def test_recency() -> None:
    assert recency(0) == 1.0
    assert recency(180) == pytest.approx(math.exp(-1))
    assert recency(-5) == 1.0  # clock skew never boosts above "now"
    assert recency(30) > recency(31)


def test_outcome_weights() -> None:
    assert OUTCOME_WEIGHTS == {
        "refund_full": 1.0,
        "refund_partial": 0.8,
        "escalated": 0.6,
        "denied": 0.5,
    }
    assert outcome_weight("unknown") == 0.0


def test_score_formula() -> None:
    assert score(1.0, 0, "refund_full") == pytest.approx(1.0)
    assert score(0.8, 180, "denied") == pytest.approx(0.7 * 0.8 + 0.2 * math.exp(-1) + 0.05)


def test_rank_returns_top_three_by_score() -> None:
    cands = [
        cand("A", 0.90, 400),
        cand("B", 0.85, 1, "refund_full"),
        cand("C", 0.95, 0),
        cand("D", 0.50, 0, "refund_full"),
        cand("E", 0.88, 30, "refund_partial"),
    ]
    ranked = rank(cands, NOW)
    assert [r.candidate.case_id for r in ranked] == ["C", "B", "E"]
    assert all(a.score >= b.score for a, b in itertools.pairwise(ranked))


def test_recency_and_outcome_can_beat_slightly_higher_cosine() -> None:
    old_denied = cand("OLD", 0.90, 720, "denied")
    new_refund = cand("NEW", 0.86, 7, "refund_full")
    assert [r.candidate.case_id for r in rank([old_denied, new_refund], NOW)] == ["NEW", "OLD"]


def test_ties_are_deterministic() -> None:
    cands = [cand("Z", 0.9, 10), cand("A", 0.9, 10), cand("M", 0.9, 10)]
    assert [r.candidate.case_id for r in rank(cands, NOW)] == ["A", "M", "Z"]
    assert [r.candidate.case_id for r in rank(reversed(cands), NOW)] == ["A", "M", "Z"]


def test_rank_handles_few_or_no_candidates() -> None:
    assert rank([], NOW) == []
    assert len(rank([cand("A", 0.5, 0)], NOW)) == 1
    assert len(rank([cand(str(i), 0.5, i) for i in range(10)], NOW, top_k=5)) == 5
