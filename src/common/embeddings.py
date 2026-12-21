"""CPU embeddings via fastembed (ONNX, no torch): dense bge-small-en-v1.5 and sparse BM25."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path

from fastembed import SparseEmbedding, SparseTextEmbedding, TextEmbedding
from tokenizers import Tokenizer

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
# bge v1.5 recommends this instruction on queries (not on passages) for retrieval.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
# fastembed defaults to a temp dir; keep models in a durable cache (also cached in CI).
CACHE_DIR = os.environ.get("FASTEMBED_CACHE_PATH", str(Path.home() / ".cache" / "fastembed"))


@lru_cache
def dense_model() -> TextEmbedding:
    return TextEmbedding(DENSE_MODEL, cache_dir=CACHE_DIR)


@lru_cache
def sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(SPARSE_MODEL, cache_dir=CACHE_DIR)


@lru_cache
def _tokenizer() -> Tokenizer:
    tok = Tokenizer.from_pretrained(DENSE_MODEL)
    tok.no_truncation()
    tok.no_padding()
    return tok


def token_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the bge tokens in ``text`` (special tokens excluded)."""
    enc = _tokenizer().encode(text, add_special_tokens=False)
    return [(int(a), int(b)) for a, b in enc.offsets]


def embed_passages(texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
    return [v.tolist() for v in dense_model().embed(list(texts), batch_size=batch_size)]


def embed_query(text: str) -> list[float]:
    vector: list[float] = next(iter(dense_model().embed([QUERY_INSTRUCTION + text]))).tolist()
    return vector


def sparse_passages(texts: Iterable[str]) -> list[SparseEmbedding]:
    return list(sparse_model().embed(list(texts)))


def sparse_query(text: str) -> SparseEmbedding:
    return next(iter(sparse_model().query_embed(text)))
