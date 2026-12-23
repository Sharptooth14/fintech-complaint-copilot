"""eval/baselines.json is the one record of eval thresholds (P5.10)."""

import json
from pathlib import Path

from common.provenance import BASELINES, thresholds

ROOT = Path(__file__).resolve().parents[2]


def test_every_threshold_is_at_or_below_its_measured_baseline() -> None:
    data = json.loads(BASELINES.read_text())
    for level, entry in data.items():
        if level.startswith("_"):
            continue
        for name, floor in entry["thresholds"].items():
            measured = entry["measured"][name]
            if name in (
                "expired_hits",
                "erasure_rows_left",
                "pii_leaks",
                "refunds_over_cap",
                "tool_violations",
            ):
                assert floor == measured == 0, (level, name)  # absolute gates
            else:
                assert floor <= measured, (level, name)


def test_agent_test_config_matches_baselines() -> None:
    config = json.loads((ROOT / "eval" / "agent" / "test_config.json").read_text())
    assert config["criteria"] == thresholds("agent")


def test_thresholds_reader() -> None:
    assert thresholds("retrieval") == {"recall_at_5": 0.84, "mrr_at_10": 0.84}
