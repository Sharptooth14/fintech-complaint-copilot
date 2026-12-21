"""Re-ranking of episodic memory candidates. Pure functions, no I/O.

score = 0.7 * cosine + 0.2 * recency + 0.1 * outcome_weight, with recency = exp(-age_days / 180).
The SQL side takes the top 20 by cosine (same product, not expired); this picks the top 3.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

W_COSINE = 0.7
W_RECENCY = 0.2
W_OUTCOME = 0.1
RECENCY_TAU_DAYS = 180.0
CANDIDATES = 20
TOP_K = 3

OUTCOME_WEIGHTS: dict[str, float] = {
    "refund_full": 1.0,
    "refund_partial": 0.8,
    "escalated": 0.6,
    "denied": 0.5,
}


@dataclass(frozen=True)
class Candidate:
    case_id: str
    summary: str
    outcome: str
    cosine: float
    created_at: datetime


@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    score: float


def recency(age_days: float) -> float:
    """1.0 for a case decided now, about 0.37 after 180 days; future dates count as now."""
    return math.exp(-max(age_days, 0.0) / RECENCY_TAU_DAYS)


def outcome_weight(outcome: str) -> float:
    return OUTCOME_WEIGHTS.get(outcome, 0.0)


def score(cosine: float, age_days: float, outcome: str) -> float:
    return W_COSINE * cosine + W_RECENCY * recency(age_days) + W_OUTCOME * outcome_weight(outcome)


def rank(candidates: Iterable[Candidate], now: datetime, top_k: int = TOP_K) -> list[Ranked]:
    """Highest score first; ties broken by higher cosine, then case id (deterministic)."""
    scored = [
        Ranked(c, score(c.cosine, (now - c.created_at).total_seconds() / 86400, c.outcome))
        for c in candidates
    ]
    scored.sort(key=lambda r: (-r.score, -r.candidate.cosine, r.candidate.case_id))
    return scored[:top_k]
