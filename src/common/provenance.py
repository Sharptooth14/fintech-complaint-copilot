"""Provenance tags for eval reports and MLflow runs: git sha and short file hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git_sha() -> str:
    """Short HEAD sha, with `-dirty` if the working tree has changes; `unknown` outside git."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


BASELINES = ROOT / "eval" / "baselines.json"


def thresholds(level: str, path: Path = BASELINES) -> dict[str, float]:
    """Gate thresholds for one eval level from eval/baselines.json (P5.10)."""
    data: dict[str, dict[str, dict[str, float]]] = json.loads(path.read_text())
    return data[level]["thresholds"]
