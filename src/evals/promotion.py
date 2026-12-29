"""Champion promotion rule for the triage model (P6.17), kept free of MLflow so it is unit tested.

A candidate (GGUF eval on the full 600-example test set) becomes `champion` only if:
- JSON validity >= 99%;
- product and issue macro-F1 are each no more than 1 point below the reference, and at least
  one is strictly higher;
- median latency is at most 20% slower than the champion's (skipped when the reference has no
  latency, e.g. the first promotion against the 5-shot base model measured in Colab).

The reference is the current champion; before the first promotion it is the Qwen3.5-4B 5-shot
base model (the Phase 6 goal: beat it on both F1 scores with >= 99% valid JSON).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MIN_JSON_VALID = 0.99
F1_TOLERANCE = 0.01
MAX_SLOWDOWN = 1.20
F1_KEYS = ("product_macro_f1", "issue_macro_f1")
LATENCY_KEY = "latency_median_s"


@dataclass
class Decision:
    promote: bool
    reasons: list[str] = field(default_factory=list)


def decide(candidate: dict[str, Any], reference: dict[str, Any] | None) -> Decision:
    reasons: list[str] = []
    ok = True
    valid = candidate.get("json_valid", 0.0)
    if valid < MIN_JSON_VALID:
        ok = False
        reasons.append(f"json_valid {valid:.3f} < {MIN_JSON_VALID}")
    if reference is None:
        reasons.append("no reference metrics: refusing to promote blind")
        return Decision(False, reasons)
    better = False
    for k in F1_KEYS:
        c, r = candidate[k], reference[k]
        if c < r - F1_TOLERANCE:
            ok = False
            reasons.append(f"{k} {c:.3f} more than {F1_TOLERANCE} below {r:.3f}")
        if c > r:
            better = True
    if not better:
        ok = False
        reasons.append("neither F1 score is higher than the reference")
    c_lat, r_lat = candidate.get(LATENCY_KEY), reference.get(LATENCY_KEY)
    if c_lat is not None and r_lat is not None and c_lat > r_lat * MAX_SLOWDOWN:
        ok = False
        reasons.append(f"median latency {c_lat:.2f}s > {MAX_SLOWDOWN}x {r_lat:.2f}s")
    if ok:
        reasons.append("all checks passed")
    return Decision(ok, reasons)


# CI regression gate (P6.19): the champion GGUF on a fixed 20-example test slice, against the
# same slice measured when it was promoted (eval/model_regression/reference.json).
REGRESSION_ACCURACY_TOLERANCE = 0.05


def regression_check(candidate: dict[str, Any], reference: dict[str, Any]) -> Decision:
    """Pass if every output is valid JSON and product accuracy is at most 5 points lower."""
    reasons: list[str] = []
    ok = True
    if candidate.get("n") != reference.get("n"):
        ok = False
        reasons.append(f"slice size {candidate.get('n')} != reference {reference.get('n')}")
    valid = candidate.get("json_valid", 0.0)
    if valid < 1.0:
        ok = False
        reasons.append(f"json_valid {valid:.3f} < 1.0")
    acc, ref = candidate.get("product_accuracy", 0.0), reference["product_accuracy"]
    if acc < ref - REGRESSION_ACCURACY_TOLERANCE - 1e-9:
        ok = False
        reasons.append(
            f"product_accuracy {acc:.3f} < reference {ref:.3f} - {REGRESSION_ACCURACY_TOLERANCE}"
        )
    return Decision(ok, reasons)
