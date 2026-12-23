"""Triage metrics shared by every Phase 6 system (baselines, Colab evals, GGUF eval, promotion).

`score(golds, raw_outputs)` takes gold `TriageResult` dicts and the model's raw text outputs and
returns: JSON validity, product / sub-product / issue macro-F1, urgency and regulation accuracy,
customer_id exact match. An invalid output counts as wrong on every field (it is not dropped),
so a model cannot raise its F1 by failing to answer hard cases.

Systems that predict only some fields (TF-IDF: product and issue) pass dicts with just those
keys and `raw=False`; missing fields are skipped, not scored as wrong.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from pydantic import ValidationError
from sklearn.metrics import f1_score

from copilot.schemas import TriageResult

INVALID = "__invalid__"
F1_FIELDS = ("product", "sub_product", "issue")
ACC_FIELDS = ("urgency", "regulation_hint")
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse(raw: str) -> dict[str, Any] | None:
    """The model's output as a validated TriageResult dict, or None if invalid.

    Strict: one JSON object that passes the schema. A markdown fence around it is tolerated
    (the serving path uses constrained decoding, so it never sees one).
    """
    text = _FENCE.sub("", raw.strip())
    try:
        return TriageResult.model_validate(json.loads(text)).model_dump(mode="json")
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def score(
    golds: list[dict[str, Any]], outputs: list[str] | list[dict[str, Any]], *, raw: bool = True
) -> dict[str, float]:
    if len(golds) != len(outputs):
        raise ValueError(f"{len(golds)} golds but {len(outputs)} outputs")
    preds: list[dict[str, Any] | None] = (
        [parse(o) for o in outputs]  # type: ignore[arg-type]
        if raw
        else list(outputs)  # type: ignore[arg-type]
    )
    n = len(golds)
    out: dict[str, float] = {"n": n}
    if raw:
        out["json_valid"] = sum(p is not None for p in preds) / n
    fields = [f for f in (*F1_FIELDS, *ACC_FIELDS, "customer_id") if f in golds[0]]
    if not raw:
        fields = [f for f in fields if f in (preds[0] or {})]
    for f in fields:
        y = [str(g[f]) for g in golds]
        p = [str(pr[f]) if pr is not None else INVALID for pr in preds]
        if f in F1_FIELDS:
            labels = sorted(set(y))  # macro over gold classes; invalid / unseen preds still hurt
            out[f"{f}_macro_f1"] = float(
                f1_score(y, p, labels=labels, average="macro", zero_division=0)
            )
            out[f"{f}_accuracy"] = sum(a == b for a, b in zip(y, p, strict=True)) / n
        elif f in ACC_FIELDS:
            out[f"{f}_accuracy"] = sum(a == b for a, b in zip(y, p, strict=True)) / n
        else:
            out["customer_id_exact"] = sum(a == b for a, b in zip(y, p, strict=True)) / n
    return out


def confused_pairs(
    golds: list[dict[str, Any]], preds: list[dict[str, Any] | None], field: str, k: int = 3
) -> list[tuple[str, str, int]]:
    """The k most frequent (gold, predicted) mistakes for a field."""
    c = Counter(
        (g[field], (p or {}).get(field, INVALID))
        for g, p in zip(golds, preds, strict=True)
        if (p or {}).get(field) != g[field]
    )
    return [(a, b, n) for (a, b), n in c.most_common(k)]
