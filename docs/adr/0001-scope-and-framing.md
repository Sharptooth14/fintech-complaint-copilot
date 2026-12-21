# ADR 0001: Scope, framing and spec corrections

- Status: accepted
- Date: 2026-12-21

## Context

The project spec (`spec/`) mixed US training data (CFPB complaints, Reg E/Z) with Indian
synthetic data (UPI, INR, PAN/Aadhaar, RBI). A triage model trained on CFPB labels would
never see "UPI", and its `product` output would not match the `product` used by policy
retrieval and the accounts table. A review also turned up a few internal contradictions.

## Decisions

### 1. US framing throughout

USD amounts, US payment channels, US regulations (Reg E, Reg Z, FCRA, FDCPA). The company
is framed as a US consumer lender and payments provider. RBI sources are dropped from the
`search_policies` `source` enum: `cfpb_reg | internal_policy`.

| Spec (India) | Replacement (US) |
| --- | --- |
| UPI failed debit not reversed | Failed P2P / debit-card transfer not reversed (Reg E error resolution) |
| Loan EMI bounce | Missed or returned loan autopay (ACH) |
| PAN, Aadhaar | SSN, card number (PAN in the card sense), routing + account number |
| `amount_inr` | `amount_usd` |
| channels `upi, card, netbanking, atm` | `card, ach, p2p, atm, online` |

### 2. One product taxonomy shared by every component

Triage output, policy metadata, `accounts.product`, memory filters and eval cases all use
the same six products. CFPB products map onto them; mortgage complaints are filtered out of
the dataset because the fictional company does not originate mortgages (so RESPA is dropped).

| Product | CFPB products merged in | Account product? | Typical regulation |
| --- | --- | --- | --- |
| `credit_card` | Credit card; Credit card or prepaid card (credit) | yes | `reg_z` |
| `checking_savings` | Checking or savings account; Bank account or service | yes | `reg_e` |
| `money_transfer` | Money transfer, virtual currency, or money service; Prepaid card | yes (wallet) | `reg_e` |
| `consumer_loan` | Payday, title, personal loan; Vehicle loan or lease; Student loan; Consumer Loan | yes | `reg_z` |
| `debt_collection` | Debt collection | no | `fdcpa` |
| `credit_reporting` | Credit reporting (all variants) | no | `fcra` |

`regulation_hint` is one of `reg_e | reg_z | fcra | fdcpa | none`; the full product + issue
mapping lives in `data/label_maps/regulation.csv`.

### 3. Data versioning: Hugging Face dataset repo instead of DVC

SFT splits and the eval sets are pushed to a private Hugging Face dataset repo
(`HF_DATASET_REPO`). Colab loads them with `datasets.load_dataset(..., revision=<sha>)`, and
every MLflow run records that revision. This removes the Google Drive OAuth setup DVC now
needs. Google Drive stays only for training checkpoints during Colab sessions.

### 4. Models (Gemini free tier)

| Use | Default (env var) |
| --- | --- |
| Investigator, drafter | `GEMINI_MODEL=gemini-3.5-flash`, falling back to `GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite` on 503/504 |
| Silver urgency labels, memory summaries, judge, temporary triage | `GEMINI_BULK_MODEL=gemini-3.5-flash-lite` |

Flash-Lite carries the bulk work because its free-tier daily quota is much larger.
Silver labelling batches about 20 complaints per request.

**Revised 2026-12-21 (P4.2).** The original choice was Gemini 2.5 Flash / Flash-Lite. With the
project key both return 404 ("no longer available to new users"). Of the newer models,
`gemini-3.5-flash`, `3.6-flash` and `3.8-flash` returned 503 "high demand" on the day, while
`gemini-3.5-flash-lite` and `3.1-flash-lite` answered in 1–3 s and accepted the `Findings` and
`Draft` function declarations unchanged. Hence Flash with an automatic Flash-Lite fallback.
The API does not report free-tier quotas; they are read from the AI Studio rate-limit page.

### 5. Analyst identity

A demo `X-Analyst-Id` header with no authentication. It becomes `decided_by`, the ADK
`user_id` and the semantic-memory `analyst_id`.

### 6. Spec corrections

1. **Audit writes:** `copilot_ro` keeps SELECT on four views only. The MCP server uses a
   second role, `copilot_audit`, that can only INSERT into `audit_log`.
2. **ID formats survive redaction:** `customer_id = CUST-\d{6}`, `txn_id = TXN-[0-9A-F]{10}`.
   No PII pattern may match these formats; a unit test enforces it.
3. **Week-2 CI:** until the champion GGUF exists, `agent-eval` runs triage on Gemini
   (`TRIAGE_MODEL=gemini/...`). It switches to `llama-server` in week 3.
4. **A/B test:** a compressed replay of test complaints, not two weeks of traffic. Analyst
   approval is stood in for by the LLM judge plus agreement with gold labels, and the
   write-up says so.
5. **Draft schema:** `Draft` has explicit `refund_amount_usd` and `citations[]` fields, so the
   refund-cap and citation post-checks are deterministic.
6. **Python 3.12** pinned (system Python 3.14 is too new for ADK and the ML stack).
7. **Chunk size:** at most 260 tokens with 40 tokens of overlap, instead of 300–500 with 50. A
   300–500 token chunk of legal text is roughly 1,300–2,100 characters, which breaks the
   1,200-character cap on `search_policies` output text. Smaller chunks never need truncating
   and retrieve more precisely. Chunk ids are pinned by `corpus/chunk_manifest.jsonl`, which CI checks.
8. **Fixed data date:** synthetic data is generated relative to `DATA_AS_OF`
   (2026-12-15), and the named queries treat that date as "now". Every seed is identical, and
   `recent_transactions` keeps working as real time moves on.
9. **Planted scenarios** have their own random stream and id range, so their ground truth
   (`eval/scenarios.json`) is the same for the full seed and the CI fixture seed.

## Consequences

- The fine-tune, retrieval corpus, synthetic data and eval cases describe one coherent domain.
- The README must still say that complaint text is real (CFPB) while customers and
  transactions are synthetic.
