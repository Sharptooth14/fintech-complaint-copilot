"""Chunk the policy corpus, embed it on CPU and load it into the Qdrant `policies` collection.

    uv run python scripts/ingest_policies.py            # (re)build the collection
    uv run python scripts/ingest_policies.py --check    # only verify chunk ids are unchanged
    uv run python scripts/ingest_policies.py --collection policies_notitle --no-title-prefix
                                                        # variant for retrieval experiments

The chunk manifest (corpus/chunk_manifest.jsonl) is committed. Ingestion fails if the
corpus or chunker change chunk ids without the manifest being regenerated (--update-manifest),
because the hand-labelled retrieval eval set refers to chunk ids.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from common.config import get_settings
from common.corpus import Chunk, chunk_document, load_corpus
from common.embeddings import embed_passages, sparse_passages, token_spans

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
MANIFEST = CORPUS / "chunk_manifest.jsonl"
COLLECTION = "policies"
KEYWORD_FIELDS = ("chunk_id", "doc_id", "source", "product")


def build_chunks() -> list[Chunk]:
    return [c for doc in load_corpus(CORPUS) for c in chunk_document(doc, token_spans)]


def manifest_lines(chunks: list[Chunk]) -> list[str]:
    return [
        json.dumps(
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "section": c.section,
                "text_sha": c.text_sha,
            }
        )
        for c in chunks
    ]


def _by_id(lines: list[str]) -> dict[str, dict[str, str]]:
    entries = [json.loads(line) for line in lines]
    return {e["chunk_id"]: e for e in entries}


def check_manifest(chunks: list[Chunk]) -> list[str]:
    """Return human-readable differences between the chunks and the committed manifest."""
    if not MANIFEST.exists():
        return ["manifest missing; run with --update-manifest"]
    old = _by_id(MANIFEST.read_text().splitlines())
    new = _by_id(manifest_lines(chunks))
    diffs = [f"removed {cid}" for cid in old.keys() - new.keys()]
    diffs += [f"added {cid}" for cid in new.keys() - old.keys()]
    diffs += [
        f"text changed {cid}"
        for cid in old.keys() & new.keys()
        if old[cid]["text_sha"] != new[cid]["text_sha"]
    ]
    return sorted(diffs)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"policies/{chunk_id}"))


def ingest(
    chunks: list[Chunk],
    client: QdrantClient,
    dim: int,
    collection: str = COLLECTION,
    title_prefix: bool = True,
) -> None:
    texts = [c.embedding_text() if title_prefix else c.text for c in chunks]
    dense = embed_passages(texts)
    sparse = sparse_passages(texts)

    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        # A few hundred points: one segment is enough and creates far fewer files.
        optimizers_config=models.OptimizersConfigDiff(default_segment_number=1),
    )
    for field in KEYWORD_FIELDS:
        client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)

    points = [
        models.PointStruct(
            id=point_id(c.chunk_id),
            vector={
                "dense": d,
                "sparse": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
            },
            payload={
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "section": c.section,
                "position": c.position,
                "text": c.text,
                "source": c.source,
                "product": list(c.products),
                "source_url": c.source_url,
            },
        )
        for c, d, s in zip(chunks, dense, sparse, strict=True)
    ]
    client.upsert(collection, points=points, wait=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only verify the manifest")
    parser.add_argument("--update-manifest", action="store_true", help="rewrite the manifest")
    parser.add_argument("--collection", default=COLLECTION, help="target Qdrant collection")
    parser.add_argument(
        "--no-title-prefix",
        action="store_true",
        help="embed chunk text only, without the 'title | section' prefix (experiment)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    chunks = build_chunks()
    if args.update_manifest:
        MANIFEST.write_text("\n".join(manifest_lines(chunks)) + "\n")
        print(f"wrote {len(chunks)} entries to {MANIFEST.relative_to(ROOT)}")
    diffs = check_manifest(chunks)
    if diffs:
        print("chunk ids differ from the committed manifest:", *diffs[:20], sep="\n  ")
        sys.exit(1)
    if args.check:
        print(f"manifest ok: {len(chunks)} chunks")
        return

    settings = get_settings()
    ingest(
        chunks,
        QdrantClient(url=settings.qdrant_url, timeout=120),
        settings.embedding_dim,
        collection=args.collection,
        title_prefix=not args.no_title_prefix,
    )
    docs = len({c.doc_id for c in chunks})
    print(
        f"ingested {len(chunks)} chunks from {docs} docs into {args.collection!r}"
        f" in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
