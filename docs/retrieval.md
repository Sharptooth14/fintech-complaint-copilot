# Policy retrieval: eval set, experiments and chosen configuration

## Eval set

`eval/retrieval/queries.jsonl` has 60 hand-labelled queries: 8 per product (48) plus 12
cross-cutting ones (response times, refund authority, escalation, reply structure, record
keeping). 25 are written as customer complaint text and 35 as analyst questions. Each names
1–3 relevant chunks by the ids pinned in `corpus/chunk_manifest.jsonl`.

Labels were chosen by reading chunk text, never from retriever output, so the set is not
biased toward the retriever. Reviewed and approved by the user on 2026-12-21.

Metrics: **Recall@5** (share of a query's relevant chunks in the top 5, averaged) and
**MRR@10** (reciprocal rank of the first relevant chunk in the top 10, averaged).

```bash
make eval-retrieval                                   # chosen config, logged to MLflow
uv run python scripts/eval_retrieval.py --mode dense  # any variant; see --help
```

## Results (2026-12-21, corpus manifest `chunk_manifest.jsonl`, 341 chunks)

All runs are logged to the MLflow experiment `retrieval-eval`. Product filter means the query's
labelled product is passed as the `product` filter (cross-cutting queries never have one).

| Configuration | Recall@5 | MRR@10 | R@5 complaint | R@5 analyst |
| --- | --- | --- | --- | --- |
| **Hybrid, RRF k=2, prefetch 30, product filter, title prefix (chosen)** | **0.867** | **0.863** | 0.740 | 0.957 |
| Hybrid, RRF k=2, prefetch 20 | 0.867 | 0.851 | 0.740 | 0.957 |
| Hybrid, RRF k=2, prefetch 50 | 0.867 | 0.860 | 0.740 | 0.957 |
| Hybrid, RRF k=60, prefetch 30 | 0.839 | 0.829 | 0.693 | 0.943 |
| Hybrid, no product filter | 0.836 | 0.810 | 0.667 | 0.957 |
| Hybrid, no title prefix in embeddings | 0.814 | 0.821 | 0.633 | 0.943 |
| Dense only (bge-small-en-v1.5) | 0.781 | 0.822 | 0.620 | 0.895 |
| Dense only, no title prefix | 0.772 | 0.803 | 0.607 | 0.890 |
| Dense only, no product filter | 0.733 | 0.791 | 0.547 | 0.867 |
| BM25 only | 0.772 | 0.765 | 0.533 | 0.943 |
| BM25 only, no product filter | 0.692 | 0.705 | 0.380 | 0.914 |

RRF k sweep (hybrid, prefetch 30, filter on): k = 1 / 2 / 3 / 5 / 10 / 20 gave Recall@5 0.867 /
0.867 / 0.867 / 0.867 / 0.858 / 0.847 and MRR@10 0.856 / 0.863 / 0.838 / 0.849 / 0.832 / 0.832.
With 60 queries one query moves Recall@5 by about 0.01, so differences under that are noise.

## Findings

- **Hybrid beats either retriever alone** by about 0.09 Recall@5. BM25 is strong on analyst
  questions, which reuse regulatory vocabulary (0.943), and weak on complaint text (0.533);
  dense is the other way round.
- **The product filter matters**: without it hybrid falls to 0.836 Recall@5, below the 0.85
  target. The investigator agent must pass triage's product to `search_policies` (Phase 4).
- **The `title | section` prefix on embedded text helps** (+0.05 Recall@5 for hybrid).
- **Prefetch depth hardly matters** between 20 and 50 on a 341-chunk corpus.
- **Complaint-style queries are the weak spot** (0.740 vs 0.957). Misses are mostly
  colloquial complaints whose second or third relevant chunk is a regulation, for example
  "someone used my stolen card" (Reg Z §1026.12(b) found, internal IP-10 §3 not in the top 5).
  A cross-encoder reranker is the next lever if Phase 4 needs more; not needed for the gate.

## Deterministic fusion

The first runs used Qdrant's server-side RRF (`FusionQuery`). Identical calls returned
different orders for 27 of 60 queries: Qdrant's RRF uses k=2, so a chunk ranked 1st dense / 2nd
BM25 ties exactly with one ranked 2nd / 1st, and ties came back in arbitrary order. Repeated
eval runs moved MRR between 0.844 and 0.872.

`HybridRetriever` now sends both queries in one `query_batch_points` call and fuses on the
client: each list is ordered by (score, chunk_id) and RRF ties are broken by chunk_id, so the
same query always returns the same order. The k=2 default keeps the strong top-rank weighting
that made Qdrant's fusion work well. The nine runs made before this change are tagged
`superseded` in MLflow.

## CI gate

The `retrieval-eval` job ingests the corpus and runs
`eval_retrieval.py --min-recall 0.85 --min-mrr 0.70`, uploading the JSON report as an artifact.
