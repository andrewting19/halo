# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Copy the initial baseline and start a worker container."""

import argparse
import json
import os
import shlex
import shutil

from runner import COMMIT, LABEL, LIMITS, docker, host_git, image_id, problem_root, run_root, worker_name


def launch(problem, name):
    problem_path = problem_root(problem)
    source = problem_path / "workspace"
    baseline = json.loads((problem_path / "hidden_eval" / "manifest.json").read_text())["baseline"]
    if not COMMIT.fullmatch(baseline):
        raise ValueError("Invalid initial baseline hash")
    root = run_root(name)
    image = image_id()
    root.mkdir(parents=True)
    workspace = root / "workspace"
    container_started = False
    try:
        workspace.mkdir()
        # Fetch the single sealed baseline. Exclude untracked files and source Git configuration.
        host_git(workspace, "init", "--template=", "--initial-branch=main", "--quiet")
        host_git(
            workspace,
            "-c",
            "protocol.file.allow=always",
            "fetch",
            "--quiet",
            "--no-tags",
            "--no-write-fetch-head",
            "--no-recurse-submodules",
            str(source),
            baseline,
        )
        host_git(workspace, "-c", "core.logAllRefUpdates=false", "reset", "--hard", baseline)
        (root / "run.json").write_text(json.dumps({"problem_id": problem, "image": image}) + "\n")
        result = docker(
            [
                "run",
                "-d",
                "--name",
                worker_name(name),
                "--label",
                f"{LABEL}={name}",
                *LIMITS,
                "--user",
                f"{os.getuid() or 10001}:{os.getgid() or 10001}",
                "-v",
                f"{workspace}:/workspace",
                image,
                "sleep",
                "infinity",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        container_started = True
        # Check the process can record commits and write files in this bind mount.
        dock = docker(
            ["exec", result.stdout.strip(), "sh", "-c", "test -w /workspace && git rev-parse --verify HEAD"],
            capture_output=True,
            text=True,
        )
        if dock.returncode:
            raise RuntimeError("Worker cannot write to the workspace or read the baseline Git commit")
    except BaseException:
        if container_started:
            docker(["rm", "-f", worker_name(name)], check=True, capture_output=True)
        shutil.rmtree(root)
        raise
    print(shlex.join(["docker", "exec", "-it", worker_name(name), "sh"]))
    print(shlex.join(["docker", "exec", worker_name(name), "python", "baseline.py"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem_id")
    parser.add_argument("run_name")
    args = parser.parse_args()
    launch(args.problem_id, args.run_name)
