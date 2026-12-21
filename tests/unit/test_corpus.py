import itertools
import re
from pathlib import Path

import pytest

from common.corpus import (
    MAX_CHARS,
    chunk_document,
    load_corpus,
    make_chunk_id,
    parse_document,
    split_sections,
    window_text,
)

ROOT = Path(__file__).resolve().parents[2]


def ws_tokenize(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\S+", text)]


DOC = """---
doc_id: ip-99
title: "IP-99 Test policy"
source: internal_policy
products: [credit_card, consumer_loan]
source_url: internal://policies/ip-99
---
# IP-99 Test policy

## 1. First

Alpha beta gamma.

## 2. Second

Delta epsilon.
"""


def test_parse_front_matter():
    doc = parse_document(DOC)
    assert doc.doc_id == "ip-99"
    assert doc.title == "IP-99 Test policy"
    assert doc.products == ("credit_card", "consumer_loan")


def test_parse_rejects_missing_fields():
    with pytest.raises(ValueError):
        parse_document("---\ntitle: x\n---\nbody")
    with pytest.raises(ValueError):
        parse_document("no front matter")


def test_split_sections_skips_title():
    sections = split_sections(parse_document(DOC).body)
    assert [s for s, _ in sections] == ["1. First", "2. Second"]


def test_window_respects_limits_and_overlap():
    text = " ".join(f"w{i}." if i % 15 == 14 else f"w{i}" for i in range(1000))
    pieces = window_text(text, ws_tokenize, max_tokens=100, overlap=20)
    assert len(pieces) > 5
    assert all(len(p.split()) <= 100 for p in pieces)
    # consecutive windows overlap
    for a, b in itertools.pairwise(pieces):
        assert set(a.split()[-20:]) & set(b.split()[:25])
    # all words covered
    assert {w for p in pieces for w in p.split()} == set(text.split())


def test_window_respects_char_cap():
    text = " ".join("x" * 30 for _ in range(400))
    assert all(len(p) <= MAX_CHARS for p in window_text(text, ws_tokenize))


def test_window_prefers_paragraph_break():
    para1 = " ".join(f"a{i}" for i in range(80)) + "."
    para2 = " ".join(f"b{i}" for i in range(80)) + "."
    pieces = window_text(para1 + "\n\n" + para2, ws_tokenize, max_tokens=100, overlap=10)
    assert pieces[0].endswith("a79.")


def test_chunk_ids_stable_and_unique():
    doc = parse_document(DOC)
    first = chunk_document(doc, ws_tokenize)
    again = chunk_document(doc, ws_tokenize)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in again]
    assert len({c.chunk_id for c in first}) == len(first)
    assert first[0].chunk_id == make_chunk_id("ip-99", "1. First", 0)
    assert first[0].chunk_id.startswith("ip-99:")


def test_real_corpus_parses():
    docs = load_corpus(ROOT / "corpus")
    assert len(docs) >= 30
    assert {d.source for d in docs} == {"cfpb_reg", "internal_policy"}
    allowed = {
        "credit_card",
        "checking_savings",
        "money_transfer",
        "consumer_loan",
        "debt_collection",
        "credit_reporting",
    }
    assert all(set(d.products) <= allowed and d.products for d in docs)
    assert len({d.doc_id for d in docs}) == len(docs)
