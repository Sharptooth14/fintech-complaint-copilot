# Data (Phase 6 fine-tuning)

Raw, interim and processed files are gitignored; only the label maps are committed. The built
dataset is published to the private HF dataset repo `Sharptooth/complaint-triage-data` (P6.8),
revision `a942636b39bcb0f2bdde1b6c08707d338257645d` (2026-12-28).

## Source

CFPB Consumer Complaint Database, US public data with PII removed by the CFPB. The CFPB no
longer publishes consumer narratives: as of 2026-12-23 neither the bulk `complaints.csv.zip`
nor the search API has a narrative field. `scripts/download_cfpb.py` therefore reads a mirror of
the database as of 2025-01-02, with narratives:

| | |
| --- | --- |
| Mirror | `davidheineman/consumer-finance-complaints-large` (HF dataset) |
| Commit | `44cfa170a402e254407470275ce05d7dcaccde30` |
| Window kept | 2022-01-02 → 2025-01-02 (last 3 years of the snapshot) |
| Narratives in window | 1,505,119 (1,459,714 in the six products) |

## Pipeline

```
download_cfpb.py              -> data/raw/cfpb_narratives.parquet, cfpb_manifest.json
build_sft_data.py select      -> data/interim/selected.parquet, select_report.json
label_urgency.py              -> data/interim/urgency_cache.jsonl   (Gemini, resumable)
review_urgency.py             -> data/interim/urgency_review.jsonl  (100 hand labels)
build_sft_data.py build       -> data/processed/{train,val,test}.jsonl, stats.json
```

## Label maps (`label_maps/`)

- `product.csv`: CFPB product + sub-product → our product and sub-product. Pairs not listed
  are dropped: mortgage, prepaid cards (both the old combined product and the new one), and
  debt or credit management. Sub-products under 1% of their product become `other` in the build.
- `issue.csv`: CFPB issue → issue label. CFPB's duplicate wordings are merged (three
  "investigation" issues, "Trouble using your/the card", ...). Labels with under 3% share in
  their product are not listed and become `other`: 29 labels plus `other`. (A raw "top 25"
  would be almost all credit-reporting issues, which are 80% of the rows.)
- `regulation.csv`: (product, issue) → regulation hint, first match wins, `*` matches any.

`tests/unit/test_cfpb_sft.py` checks that every label in the maps is listed in
`prompts/triage.md`.

## Selection rules

- Per product, shuffle (seed 42), read narratives for the first 10,000 only (reading all of them
  needed 11 GB), then in order keep narratives of 30+ words and at most 600 Qwen3.5 tokens that
  are not duplicates (same normalised text or the same first 200 normalised characters).
- 1,200 per product: 1,000 train / 100 val / 100 test, split stratified by issue.
- PII masked with the run-time redactor (`copilot.pii.redact`).
- 20% of each split gets a `CUST-######` sentence at a random sentence boundary.

## Urgency (silver)

- Rules (`datagen.cfpb.rule_urgency`): "high" on keywords (fraud, identity theft, stolen,
  unauthorized, scam, foreclosure, repossession, lawsuit, attorney, sue, harassment, threat,
  servicemember, military, veteran, elderly, ...) or on CFPB issues and sub-issues such as
  "Fraud or scam" and "Transaction was not authorized". CFPB tags (Servicemember, Older American)
  are **not** used: they come from the form, not the text, so the model could not learn them.
- Everything else: Gemini 3.5 Flash-Lite, 20 complaints per request, the triage prompt's
  urgency definition (`scripts/label_urgency.py`).

## Built dataset (2026-12-28, revision `a942636b`)

| Split | Rows | Urgency high / medium / low | customer_id share |
| --- | --- | --- | --- |
| train | 6,000 | 3,537 / 1,288 / 1,175 | 20.0% |
| validation | 600 | 372 / 123 / 105 | 20.0% |
| test | 600 | 352 / 127 / 121 | 20.0% |

Urgency sources: 2,873 rules, 4,327 Gemini 3.5 Flash-Lite. High is 59% of the data: CFPB
complaints skew towards fraud, unauthorized charges and frozen funds, which the triage definition
marks high. The hand check (P6.5) measures how far to trust it.
