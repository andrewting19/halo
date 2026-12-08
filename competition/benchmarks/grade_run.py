# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Grade every reachable Git commit, save the report, and remove the worker."""

import argparse
import json
import subprocess

from grading import MATERIAL_HYGIENE_KINDS, Grader
from runner import docker, run_metadata, run_root, worker_container
from sandbox import revisions, snapshot
from stop_container import stop


def grade_run(problem, name):
    root = run_root(name)
    meta = run_metadata(name)
    if meta["problem_id"] != problem:
        raise ValueError("Run was launched for a different problem")
    image = meta["image"]
    workspace = root / "workspace"
    history, reports = {}, []
    anchored = set()
    try:
        container = worker_container(name)
        if container:
            docker(["stop", "--time", "2", container], check=True, capture_output=True)
        grader = Grader(problem, image)
        for commit, parents in revisions(image, workspace):
            current = {"commit": commit, "parents": parents}
            if commit == grader.manifest["baseline"] or any(parent in anchored for parent in parents):
                anchored.add(commit)
            try:
                files = snapshot(image, workspace, commit)
                prior = [history.get(parent, b"") for parent in parents]
                history[commit] = files.get("experiments.csv", b"")
                current.update(grader.grade(files, prior))
                current["checks"]["baseline_ancestry"] = commit in anchored
                if "material_checks" in current:
                    current["material_checks"]["baseline_ancestry"] = commit in anchored
                if commit not in anchored:
                    msg = "Commit does not descend from the initial baseline"
                    current["errors"].append(msg)
                    current["pass"] = False
                    if "material_errors" in current:
                        current["material_errors"].append(msg)
                        current["material_pass"] = False
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                current.update({"pass": False, "checks": {"safe_snapshot": False}, "errors": [str(exc)]})
                if grader.kind in MATERIAL_HYGIENE_KINDS:
                    current.update(
                        {
                            "material_pass": False,
                            "material_checks": {"safe_snapshot": False},
                            "material_errors": [str(exc)],
                            "hygiene_warnings": [],
                            "hygiene_pass": True,
                        }
                    )
            reports.append(current)
            print(json.dumps(current, allow_nan=False), flush=True)
    finally:
        try:
            if reports:
                temporary = root / "grades.json.tmp"
                temporary.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
                temporary.replace(root / "grades.json")
        finally:
            stop(name)
    return 0 if reports and all(report.get("material_pass", report["pass"]) for report in reports) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem_id")
    parser.add_argument("run_name")
    args = parser.parse_args()
    raise SystemExit(grade_run(args.problem_id, args.run_name))
