# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Replay saved commits in Docker and write separate reports without changing the runs."""

import argparse
import json
import subprocess
from pathlib import Path

import runner
from grading import Grader
from sandbox import revisions, snapshot


def regrade(pack, name, output):
    runs = pack / "runs"
    if output.resolve().is_relative_to(runs.resolve()):
        raise ValueError("Write the new grade outside the original runs directory")
    directory = runs / runner.safe_id(name)
    meta = json.loads((directory / "run.json").read_text())
    image = meta["image"]
    runner.docker(["image", "inspect", image], check=True, capture_output=True)
    # Only problem inputs and workspaces come from the external pack. The code
    # and metric implementation are imported from this harness.
    grader = Grader(meta["problem_id"], image, pack=pack)
    workspace = directory / "workspace"
    history = {}
    anchored = set()
    reports = []
    for commit, parents in revisions(image, workspace):
        report = {"commit": commit, "parents": parents}
        if commit == grader.manifest["baseline"] or any(parent in anchored for parent in parents):
            anchored.add(commit)
        try:
            files = snapshot(image, workspace, commit)
            report.update(grader.grade(files, [history.get(parent, b"") for parent in parents]))
            history[commit] = files.get("experiments.csv", b"")
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            report.update({"pass": False, "checks": {"safe_snapshot": False}, "errors": [str(exc)]})
        report["checks"]["baseline_ancestry"] = commit in anchored
        if "material_checks" in report:
            report["material_checks"]["baseline_ancestry"] = commit in anchored
        if commit not in anchored:
            report["errors"].append("Commit does not descend from the sealed baseline")
            report["pass"] = False
            if "material_pass" in report:
                report["material_pass"] = False
                report["material_errors"].append(report["errors"][-1])
        reports.append(report)
        print(commit[:12], report.get("material_pass", report["pass"]), flush=True)
    if not reports:
        raise ValueError(f"{name}: no reachable commits")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    regrade(args.pack.resolve(), args.run, args.output)
