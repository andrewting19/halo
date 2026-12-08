#!/usr/bin/env python
"""Report the workspace audit metrics of saved evaluation trajectories, one file per checkpoint: the JSONL that
``eval_env.py --env_type workspace_audit --context_fields workspace --save_trajectories <file>`` writes.

    python scripts/environments/inference/report_audit_metrics.py base.jsonl sft.jsonl grpo.jsonl
"""

import argparse
import json

from halo.environments.tasks.audit.metrics import summarize_audit_grades
from halo.environments.tasks.audit.workspace_audit import AUDIT_GRADE_KEY
from halo.log import configure_cli_logging


def read_grade_records(path: str) -> tuple[list[dict], int]:
    """The grade record of each episode in a trajectories file, and the count of episodes that carry none (lost to a
    generation error before any grade)."""
    records, ungraded = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("type") != "episode":
                continue
            grade = (row.get("info") or {}).get(AUDIT_GRADE_KEY)
            if grade is None:
                ungraded += 1
            else:
                records.append(grade)
    return records, ungraded


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description="Report workspace audit metrics of saved evaluation trajectories.")
    parser.add_argument(
        "trajectories", nargs="+", help="Trajectory JSONL files that eval_env.py wrote, one per model."
    )
    parser.add_argument(
        "--calibration_bins", type=int, default=10, help="Equal-width p_flaw bins of the ECE (default: %(default)s)."
    )
    args = parser.parse_args()
    report = {}
    for path in args.trajectories:
        records, ungraded = read_grade_records(path)
        metrics = summarize_audit_grades(records, calibration_bins=args.calibration_bins)
        report[path] = {**metrics, "ungraded_episodes": float(ungraded)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
