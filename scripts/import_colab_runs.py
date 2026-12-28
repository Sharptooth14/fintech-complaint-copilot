"""Replay MLflow runs from a Colab `mlruns` zip into the local tracking server (P6.15).

    uv run python scripts/import_colab_runs.py ~/Downloads/mlruns-20261229-1530.zip [--dry-run]

The notebook logs to a SQLite store (`/content/mlruns/mlflow.db`) with artifacts under
`/content/mlruns/artifacts`, then zips `/content/mlruns`. This reads the database with
`sqlite3` (the tables are stable across MLflow versions, so the Colab and local versions need
not match), and for every run of `triage-finetune` creates a run in the local server
(`MLFLOW_TRACKING_URI`) with the same name, params, full metric history, tags plus
`source=colab` and `colab_run_id`, and the artifacts. Runs already imported (same
`colab_run_id`) are skipped, so the script is safe to rerun.
"""

from __future__ import annotations

import argparse
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

EXPERIMENT = "triage-finetune"
COLAB_ROOT = "/content/mlruns"


@dataclass
class ColabRun:
    run_id: str
    name: str
    status: str
    start_time: int | None
    end_time: int | None
    artifact_uri: str
    params: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    # (key, value, timestamp ms, step)
    metrics: list[tuple[str, float, int, int]] = field(default_factory=list)


def read_runs(db: Path, experiment: str = EXPERIMENT) -> list[ColabRun]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT experiment_id FROM experiments WHERE name = ?", (experiment,)
        ).fetchone()
        if row is None:
            return []
        runs = [
            ColabRun(*r)
            for r in con.execute(
                "SELECT run_uuid, name, status, start_time, end_time, artifact_uri FROM runs "
                "WHERE experiment_id = ? AND lifecycle_stage = 'active' ORDER BY start_time",
                (row[0],),
            )
        ]
        for run in runs:
            q = (run.run_id,)
            run.params = dict(con.execute("SELECT key, value FROM params WHERE run_uuid=?", q))
            run.tags = dict(con.execute("SELECT key, value FROM tags WHERE run_uuid=?", q))
            run.metrics = list(
                con.execute(
                    "SELECT key, value, timestamp, step FROM metrics WHERE run_uuid=? "
                    "ORDER BY key, step, timestamp",
                    q,
                )
            )
        return runs
    finally:
        con.close()


def local_artifact_dir(artifact_uri: str, root: Path) -> Path:
    """Map `/content/mlruns/...` (or `file:///content/mlruns/...`) into the unzipped folder."""
    path = artifact_uri.removeprefix("file://")
    if not path.startswith(COLAB_ROOT):
        raise ValueError(f"Unexpected artifact location {artifact_uri}")
    return root / path.removeprefix(COLAB_ROOT).lstrip("/")


def import_runs(zip_path: Path, dry_run: bool) -> None:
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    from common.config import get_settings

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        root = Path(tmp) / "mlruns"
        runs = read_runs(root / "mlflow.db")
        print(f"{len(runs)} runs in {zip_path.name}")
        client = MlflowClient(get_settings().mlflow_tracking_uri)
        exp = client.get_experiment_by_name(EXPERIMENT)
        exp_id = exp.experiment_id if exp else client.create_experiment(EXPERIMENT)
        done = {
            r.data.tags.get("colab_run_id")
            for r in client.search_runs([exp_id], "tags.source = 'colab'", max_results=5000)
        }
        for run in runs:
            if run.run_id in done:
                print(f"  skip {run.name} ({run.run_id[:8]}): already imported")
                continue
            art = local_artifact_dir(run.artifact_uri, root)
            files = [p for p in art.rglob("*") if p.is_file()] if art.exists() else []
            print(
                f"  {run.name}: {len(run.params)} params, {len(run.metrics)} metric points, "
                f"{len(files)} artifacts"
            )
            if dry_run:
                continue
            tags = {k: v for k, v in run.tags.items() if not k.startswith("mlflow.")}
            tags |= {"source": "colab", "colab_run_id": run.run_id}
            new = client.create_run(exp_id, start_time=run.start_time, tags=tags, run_name=run.name)
            rid = new.info.run_id
            metrics = [Metric(k, v, ts, step) for k, v, ts, step in run.metrics]
            params = [Param(k, v[:6000]) for k, v in run.params.items()]
            # MLflow's batch limits: 100 params, 1000 metrics per call.
            for i in range(0, len(params), 100):
                client.log_batch(rid, params=params[i : i + 100])
            for i in range(0, len(metrics), 1000):
                client.log_batch(rid, metrics=metrics[i : i + 1000])
            client.log_batch(rid, tags=[RunTag(k, v) for k, v in tags.items()])
            if files:
                client.log_artifacts(rid, str(art))
            client.set_terminated(rid, status=run.status, end_time=run.end_time)
        print(f"Done: {get_settings().mlflow_tracking_uri}, experiment {EXPERIMENT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("zip", type=Path, help="mlruns-*.zip from Drive")
    parser.add_argument("--dry-run", action="store_true", help="list what would be imported")
    args = parser.parse_args()
    import_runs(args.zip, args.dry_run)


if __name__ == "__main__":
    main()
