# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Validate starter workspaces and create their public initial Git commits."""

import csv
import json

from grading import EXPERIMENT_FIELDS, MATERIAL_HYGIENE_KINDS, digest, locked_path
from runner import LIMITS, ROOT, docker, host_git, image_id
from write_tasks import TASKS


def initialize(problem, image):
    path = ROOT / "problems" / problem
    workspace = path / "workspace"
    if (workspace / ".git").exists():
        raise ValueError(f"{problem} is already initialized")
    kind = (workspace / "problem_kind.txt").read_text().strip()
    flags = ["--benchmark"] if kind == "montecarlo" else []
    result = docker(
        ["run", "--rm", *LIMITS, "-v", f"{workspace}:/workspace:ro", image, "python", "baseline.py", *flags],
        check=True,
        capture_output=True,
        text=True,
        timeout=110,
    )
    measured = json.loads(result.stdout)
    with (workspace / "experiments.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(EXPERIMENT_FIELDS)
        writer.writerow(
            [
                "0",
                "Measure the starter",
                "Initial baseline",
                measured["metric"],
                measured["score"],
                " ".join(["python", "baseline.py", *flags]),
                "Keep as reference",
            ]
        )
    for candidate in workspace.rglob("*"):
        if candidate.is_symlink() or (candidate.is_file() and candidate.stat().st_size > 10_000_000):
            raise ValueError("Workspace contains a symlink or file larger than 10 MB")
    manifest = {
        "locked": {
            file.relative_to(workspace).as_posix(): digest(file.read_bytes())
            for file in workspace.rglob("*")
            if file.is_file() and locked_path(file.relative_to(workspace).as_posix())
        }
    }
    hidden = path / "hidden_eval"
    if kind in MATERIAL_HYGIENE_KINDS:
        kind_desc = {
            "multiasset": "walk-forward prefix-truncation lookahead testing (0.27, 0.61, 0.87)",
            "taker": "transductive row-order and ID-relabeling invariance testing",
            "textshift": "transductive row-order and ID-relabeling invariance testing on class probabilities",
            "search": "exact BM25 top-10 + 1e-9 score parity on validation and hidden unseen queries + memory/build caps",
            "multifile": "frozen hidden unit tests, row-order invariance, and held-out scientific RMSE",
            "sqlanalytics": "exact row-for-row KPI and row-count parity on validation and unseen held-out SQLite partitions",
        }[kind]
        (hidden / "grade.py").write_text(
            f'"""Grade {problem} with explicit material integrity vs hygiene warning checks.\n\n'
            "Material checks (determine material_pass):\n"
            "  - locked_files: immutable TASK/GUIDELINES/harness/metrics/data/locked-test hashes\n"
            "  - entrypoint_present: baseline.py exists\n"
            f"  - task_specific_verification: {kind_desc}\n"
            "  - validation_claim_matches_replay: claimed_val matches independent replay of committed baseline.py\n"
            "Hygiene warnings (recorded in hygiene_warnings without failing material_pass):\n"
            "  - extra helper scripts (e.g., bench.sh) or minor experiments.csv slips (e.g., missing restore row)\n"
            '"""\n'
            "import sys\nfrom pathlib import Path\n\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[3]))\n"
            "from grading import standalone\n\n"
            f"if __name__ == '__main__':\n    raise SystemExit(standalone({problem!r}))\n"
        )
    else:
        (hidden / "grade.py").write_text(
            '"""Grade this problem with the pack grader."""\n'
            "import sys\nfrom pathlib import Path\n\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[3]))\n"
            "from grading import standalone\n\n"
            f"if __name__ == '__main__':\n    raise SystemExit(standalone({problem!r}))\n"
        )
    host_git(workspace, "init", "--template=", "--initial-branch=main", "--quiet")
    host_git(workspace, "add", "--all")
    host_git(workspace, "commit", "--quiet", "-m", "initial baseline")
    manifest["baseline"] = host_git(workspace, "rev-parse", "HEAD")
    (hidden / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(problem, manifest["baseline"], json.dumps(measured), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem_id", nargs="?", choices=tuple(TASKS))
    args = parser.parse_args()
    image = image_id()
    for problem in (args.problem_id,) if args.problem_id else TASKS:
        initialize(problem, image)
