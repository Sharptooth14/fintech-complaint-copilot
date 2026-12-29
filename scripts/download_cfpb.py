"""Download CFPB complaints with narratives and keep the last few years.

    uv run python scripts/download_cfpb.py [--years 3]

Source: the CFPB stopped publishing consumer narratives (by December 2026 the bulk
`complaints.csv.zip` and the search API carry no narrative field), so this reads a pinned
Hugging Face mirror of the database as it was on 2025-01-02, with narratives
(`davidheineman/consumer-finance-complaints-large`, CFPB data, PII removed by the CFPB).

Steps:
1. Download the mirror's parquet shards (about 1.4 GB) at a pinned commit into the HF cache.
2. Read only the needed columns, shard by shard, and keep rows with a narrative received in the
   last `--years` years before the newest complaint in the snapshot.
3. Write `data/raw/cfpb_narratives.parquet` and `data/raw/cfpb_manifest.json` (source, commit,
   window, row counts per step and per product).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_PATH = RAW / "cfpb_narratives.parquet"
MANIFEST_PATH = RAW / "cfpb_manifest.json"

REPO = "davidheineman/consumer-finance-complaints-large"
REVISION = "44cfa170a402e254407470275ce05d7dcaccde30"  # pragma: allowlist secret
COLUMNS = {
    "date_received": "date_received",
    "product": "product",
    "sub_product": "sub_product",
    "issue": "issue",
    "sub_issue": "sub_issue",
    "complaint_what_happened": "narrative",
    "tags": "tags",
    "complaint_id": "complaint_id",
}


def download_shards() -> list[Path]:
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    shards = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))
    paths = []
    for i, name in enumerate(shards, 1):
        print(f"  [{i}/{len(shards)}] {name}")
        local = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION)
        paths.append(Path(local))
    return paths


def _dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["date_received"].astype(str).str[:10])


def extract(paths: list[Path], years: int) -> tuple[pd.DataFrame, dict[str, object]]:
    """Two passes: dates only (to find the newest complaint), then filter shard by shard, so the
    narratives of older years never sit in memory together."""
    newest = max(
        _dates(pq.read_table(p, columns=["date_received"]).to_pandas()).max() for p in paths
    )
    cutoff = newest - pd.DateOffset(years=years)
    total = with_narrative = 0
    kept: list[pd.DataFrame] = []
    for path in paths:
        df = pq.read_table(path, columns=list(COLUMNS)).to_pandas().rename(columns=COLUMNS)
        total += len(df)
        df = df[df["narrative"].fillna("").str.strip() != ""]
        with_narrative += len(df)
        df["date_received"] = _dates(df)
        kept.append(df[df["date_received"] > cutoff])
        print(f"  {path.name}: {total:,} rows read, {with_narrative:,} with a narrative")
    df = pd.concat(kept, ignore_index=True)
    df["complaint_id"] = df["complaint_id"].astype("int64")
    df = df.drop_duplicates("complaint_id").sort_values("complaint_id").reset_index(drop=True)
    counts: dict[str, object] = {
        "rows_total": total,
        "rows_with_narrative": with_narrative,
        "rows_kept": len(df),
        "window": [cutoff.date().isoformat(), newest.date().isoformat()],
        "rows_by_product": df["product"].value_counts().to_dict(),
    }
    return df, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--years", type=int, default=3, help="Keep the last N years (default 3)")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO}@{REVISION[:8]}")
    paths = download_shards()
    print(f"Keeping rows with a narrative from the last {args.years} years")
    df, counts = extract(paths, args.years)
    df.to_parquet(OUT_PATH, index=False)
    manifest = {
        "source": f"hf://datasets/{REPO}",
        "revision": REVISION,
        "origin": "CFPB Consumer Complaint Database (snapshot 2025-01-02)",
        "extracted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "years": args.years,
        **counts,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "rows_by_product"}, indent=2))
    for product, n in counts["rows_by_product"].items():  # type: ignore[attr-defined]
        print(f"  {n:>9,}  {product}")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)} and {MANIFEST_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
