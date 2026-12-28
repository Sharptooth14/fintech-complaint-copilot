"""Build the triage fine-tuning dataset from the CFPB narratives (P6.6, P6.7).

    uv run python scripts/build_sft_data.py select   # -> data/interim/selected.parquet
    uv run python scripts/label_urgency.py           # silver urgency labels (Gemini, cached)
    uv run python scripts/build_sft_data.py build    # -> data/processed/{train,val,test}.jsonl

`select`:
1. Map CFPB product / sub-product / issue with `data/label_maps/` (unmapped products such as
   mortgage and prepaid cards are dropped); sub-products under 1% of their product -> "other".
2. Per product, shuffle (seed 42) and read narratives for the first 10,000 only (memory).
3. In that order keep narratives of 30+ words and at most 600 Qwen3.5 tokens that are not exact
   or near duplicates (same normalised text or first 200 normalised characters: CFPB has many
   copy-pasted letters) until there are 1,200 per product: 1,000 train / 100 val / 100 test,
   split stratified by issue.
4. Mask PII with the run-time redactor, then add a customer_id sentence to 20% of each split.
5. Mark urgency "high" where a rule fires (`datagen.cfpb.rule_urgency`); the rest wait for the
   silver labeller.

`build` joins the urgency labels and writes chat JSONL plus `data/processed/stats.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer

from copilot.pii import redact
from copilot.schemas import TriageResult
from datagen.cfpb import OTHER, chat_example, inject_customer_id, load_label_maps, rule_urgency

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cfpb_narratives.parquet"
INTERIM = ROOT / "data" / "interim"
SELECTED = INTERIM / "selected.parquet"
URGENCY_CACHE = INTERIM / "urgency_cache.jsonl"
PROCESSED = ROOT / "data" / "processed"

SEED = 42
PER_PRODUCT = {"train": 1000, "val": 100, "test": 100}
MIN_WORDS = 30
MAX_TOKENS = 600
RARE_SUB_PRODUCT = 0.01
INJECT_SHARE = 0.20
POOL = 10_000  # shuffled candidates read per product
QWEN_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # pragma: allowlist secret
TOKENIZER = ("Qwen/Qwen3.5-4B", QWEN_REVISION)

_MASK = re.compile(r"[x]{2,}|[\d]")


def _norm(text: str) -> str:
    """Lowercase, no CFPB masks or digits, single spaces: the duplicate key."""
    return " ".join(_MASK.sub(" ", text.lower()).split())


def _sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()  # noqa: S324 - a dedup key, not security


def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Label columns only (no narratives): map, drop unmapped products, collapse rare subs."""
    maps = load_label_maps()
    pairs = zip(df["product"], df["sub_product"].fillna(""), strict=True)
    mapped = [maps.map_product(p, s) for p, s in pairs]
    df = pd.DataFrame(
        {
            "complaint_id": df["complaint_id"],
            "cfpb_product": df["product"],
            "cfpb_sub_product": df["sub_product"].fillna(""),
            "cfpb_issue": df["issue"].fillna(""),
            "cfpb_sub_issue": df["sub_issue"].fillna(""),
            "tags": df["tags"].fillna(""),
            "product": [m[0] if m else None for m in mapped],
            "sub_product": [m[1] if m else None for m in mapped],
        }
    )
    df = df[df["product"].notna()].copy()
    df["issue"] = df["cfpb_issue"].map(maps.map_issue)
    # Rare sub-products -> other (shares over the whole mapped population).
    share = df.groupby("product")["sub_product"].value_counts(normalize=True)
    rare = {k for k, v in share.items() if v < RARE_SUB_PRODUCT}
    pairs = zip(df["product"], df["sub_product"], strict=True)
    df["sub_product"] = [OTHER if (p, s) in rare else s for p, s in pairs]
    df["regulation_hint"] = [
        maps.regulation_hint(p, i) for p, i in zip(df["product"], df["issue"], strict=True)
    ]
    return df


def candidate_pool(labels: pd.DataFrame) -> pd.DataFrame:
    """Shuffle each product (seed 42) and read narratives only for its first POOL rows.

    Loading every narrative at once took 11 GB and got the process OOM-killed; the pool is
    about 60k narratives (tens of MB), streamed in 50k-row batches.
    """
    pool = pd.concat(
        g.sample(n=min(POOL, len(g)), random_state=SEED)
        for _, g in labels.groupby("product", sort=True)
    )
    # Stream small batches: the file has two 1M-row groups, and a filtered read_table would
    # materialise a whole group of narratives first.
    ids = pa.array(pool["complaint_id"].astype("int64"))
    batches = []
    for batch in pq.ParquetFile(RAW).iter_batches(
        batch_size=50_000, columns=["complaint_id", "narrative"]
    ):
        batches.append(batch.filter(pc.is_in(batch["complaint_id"], value_set=ids)))
    text = pa.Table.from_batches(batches).to_pandas()
    # Keep the shuffled order.
    return pool.merge(text, on="complaint_id", how="inner", sort=False)


def take_per_product(pool: pd.DataFrame, tok: Tokenizer) -> tuple[pd.DataFrame, dict[str, int]]:
    """In shuffled order: >= MIN_WORDS words, not a duplicate, <= MAX_TOKENS tokens."""
    need = sum(PER_PRODUCT.values())
    seen_full: set[str] = set()
    seen_prefix: set[str] = set()
    funnel = Counter[str]()
    picked = []
    for product, g in pool.groupby("product", sort=True):
        keep = []
        for r in g.itertuples():
            funnel["pool"] += 1
            if len(r.narrative.split()) < MIN_WORDS:
                continue
            funnel["min_words"] += 1
            norm = _norm(r.narrative)
            full, prefix = _sha(norm), _sha(norm[:200])
            if full in seen_full or prefix in seen_prefix:
                continue
            seen_full.add(full)
            seen_prefix.add(prefix)
            funnel["not_duplicate"] += 1
            n = len(tok.encode(r.narrative).ids)
            if n > MAX_TOKENS:
                continue
            funnel["max_tokens"] += 1
            keep.append((r.Index, n))
            if len(keep) == need:
                break
        if len(keep) < need:
            raise SystemExit(f"{product}: only {len(keep)} usable narratives; raise POOL")
        rows = g.loc[[i for i, _ in keep]].assign(n_tokens=[n for _, n in keep])
        picked.append(rows)
    return pd.concat(picked, ignore_index=True), dict(funnel)


def _strata(issues: pd.Series, min_count: int) -> pd.Series:
    """Issue labels for stratification; rare ones pooled, and a pool still too small joins the
    most common issue."""
    counts = issues.value_counts()
    out = issues.where(issues.map(counts) >= min_count, "_small")
    if 0 < (out == "_small").sum() < 2:
        out = out.replace("_small", counts.index[0])
    return out


def split(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in df.groupby("product", sort=True):
        train, rest = train_test_split(
            g, train_size=PER_PRODUCT["train"], stratify=_strata(g["issue"], 10), random_state=SEED
        )
        val, test = train_test_split(
            rest,
            train_size=PER_PRODUCT["val"],
            stratify=_strata(rest["issue"], 2),
            random_state=SEED,
        )
        parts += [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    return pd.concat(parts, ignore_index=True)


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    rng = random.Random(SEED)
    texts, pii_masked = [], []
    for text in df["narrative"]:
        red, mapping = redact(text)
        texts.append(red)
        pii_masked.append(len(mapping))
    df = df.assign(complaint=texts, pii_masked=pii_masked, customer_id=None)
    df["customer_id"] = df["customer_id"].astype(object)
    for name in PER_PRODUCT:
        idx = df.index[df["split"] == name].tolist()
        for i in rng.sample(idx, round(len(idx) * INJECT_SHARE)):
            df.at[i, "complaint"], df.at[i, "customer_id"] = inject_customer_id(
                df.at[i, "complaint"], rng
            )
    df["rule_urgency"] = [
        rule_urgency(c, i, si)
        for c, i, si in zip(df["complaint"], df["cfpb_issue"], df["cfpb_sub_issue"], strict=True)
    ]
    return df


def select() -> None:
    print(f"Reading label columns of {RAW.relative_to(ROOT)}")
    raw = pq.read_table(
        RAW, columns=["complaint_id", "product", "sub_product", "issue", "sub_issue", "tags"]
    ).to_pandas()
    n_raw = len(raw)
    labels = map_labels(raw)
    del raw
    n_mapped = len(labels)
    print(f"  {n_raw:,} narratives -> {n_mapped:,} in the six products")
    pool = candidate_pool(labels)
    del labels
    tok = Tokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    taken, funnel = take_per_product(pool, tok)
    df = finalize(split(taken))
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SELECTED, index=False)
    report = {
        "funnel": {"narratives": n_raw, "mapped_product": n_mapped, **funnel, "selected": len(df)},
        **stats(df),
    }
    (INTERIM / "select_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["funnel"], indent=2))
    print(f"  rule-high urgency: {df['rule_urgency'].notna().mean():.1%}")
    print(f"Wrote {SELECTED.relative_to(ROOT)}")


def stats(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, g in df.groupby("split", sort=False):
        out[str(name)] = {
            "rows": len(g),
            "customer_id_share": round(g["customer_id"].notna().mean(), 4),
            "product": g["product"].value_counts().to_dict(),
            "issue": g["issue"].value_counts().to_dict(),
            "regulation_hint": g["regulation_hint"].value_counts().to_dict(),
            **(
                {"urgency": g["urgency"].value_counts().to_dict()} if "urgency" in g.columns else {}
            ),
            "tokens_median": int(g["n_tokens"].median()),
        }
    return out


def load_urgency_labels() -> dict[int, str]:
    labels: dict[int, str] = {}
    if URGENCY_CACHE.exists():
        for line in URGENCY_CACHE.read_text().splitlines():
            rec = json.loads(line)
            labels[int(rec["complaint_id"])] = rec["urgency"]
    return labels


def build() -> None:
    df = pd.read_parquet(SELECTED)
    silver = load_urgency_labels()
    # rule_urgency is NaN (truthy) where no rule fired, so use pandas missing-value handling.
    has_rule = df["rule_urgency"].notna()
    df["urgency_source"] = has_rule.map({True: "rule", False: "gemini"})
    df["urgency"] = df["rule_urgency"].where(has_rule, df["complaint_id"].astype(int).map(silver))
    missing = df["urgency"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} examples have no urgency label; run label_urgency.py first")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name in PER_PRODUCT:
        part = df[df["split"] == name]
        path = PROCESSED / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in part.itertuples():
                label = TriageResult(
                    product=r.product,
                    sub_product=r.sub_product,
                    issue=r.issue,
                    urgency=r.urgency,
                    regulation_hint=r.regulation_hint,
                    customer_id=r.customer_id if isinstance(r.customer_id, str) else None,
                )
                ex = chat_example(
                    r.complaint,
                    label,
                    id=f"cfpb-{r.complaint_id}",
                    urgency_source=r.urgency_source,
                )
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"  {path.relative_to(ROOT)}: {len(part):,}")
    report = stats(df)
    report["urgency_source"] = Counter(df["urgency_source"])
    (PROCESSED / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {PROCESSED.relative_to(ROOT)}/stats.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("stage", choices=["select", "build"])
    args = parser.parse_args()
    select() if args.stage == "select" else build()


if __name__ == "__main__":
    main()
