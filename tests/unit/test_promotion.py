"""Champion promotion rule (P6.17)."""

from evals.promotion import decide, regression_check

REF = {
    "json_valid": 1.0,
    "product_macro_f1": 0.80,
    "issue_macro_f1": 0.50,
    "latency_median_s": 1.0,
}


def cand(**kw: float) -> dict[str, float]:
    return {**REF, **kw}


def test_promotes_when_better_on_one_and_within_tolerance_on_other() -> None:
    d = decide(cand(product_macro_f1=0.85, issue_macro_f1=0.495), REF)
    assert d.promote, d.reasons


def test_rejects_invalid_json_rate() -> None:
    d = decide(cand(json_valid=0.985, product_macro_f1=0.9), REF)
    assert not d.promote and any("json_valid" in r for r in d.reasons)


def test_rejects_f1_drop_beyond_one_point() -> None:
    d = decide(cand(product_macro_f1=0.90, issue_macro_f1=0.489), REF)
    assert not d.promote and any("issue_macro_f1" in r for r in d.reasons)


def test_rejects_when_nothing_improves() -> None:
    assert not decide(cand(), REF).promote


def test_latency_gate_and_its_skip() -> None:
    better = {"product_macro_f1": 0.85}
    assert not decide(cand(latency_median_s=1.21, **better), REF).promote
    assert decide(cand(latency_median_s=1.20, **better), REF).promote
    no_latency_ref = {k: v for k, v in REF.items() if k != "latency_median_s"}
    assert decide(cand(latency_median_s=9.0, **better), no_latency_ref).promote


def test_no_reference_never_promotes() -> None:
    assert not decide(cand(product_macro_f1=0.99), None).promote


REF_SLICE = {"n": 20, "json_valid": 1.0, "product_accuracy": 0.85}


def test_regression_passes_within_tolerance() -> None:
    assert regression_check(
        {"n": 20, "json_valid": 1.0, "product_accuracy": 0.80}, REF_SLICE
    ).promote


def test_regression_fails_on_accuracy_drop() -> None:
    d = regression_check({"n": 20, "json_valid": 1.0, "product_accuracy": 0.75}, REF_SLICE)
    assert not d.promote
    assert "product_accuracy" in d.reasons[0]


def test_regression_fails_on_any_invalid_json() -> None:
    assert not regression_check(
        {"n": 20, "json_valid": 0.95, "product_accuracy": 0.9}, REF_SLICE
    ).promote


def test_regression_fails_on_different_slice() -> None:
    assert not regression_check(
        {"n": 10, "json_valid": 1.0, "product_accuracy": 0.9}, REF_SLICE
    ).promote
