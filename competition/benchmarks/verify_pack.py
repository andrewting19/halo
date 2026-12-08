# SPDX-License-Identifier: MIT
# ruff: noqa: T201
"""Launch all six baseline workspaces, check their limits, and grade their commits."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter

from grade_run import grade_run
from launch_container import launch
from runner import ROOT, docker, worker_name
from stop_container import stop
from write_tasks import TASKS

SMOKE = "import errno, socket; assert socket.socket().connect_ex(('198.51.100.1',443)) == errno.ENETUNREACH"


def verify(problem, prefix):
    name = f"{prefix}-{problem[:3]}"
    launch(problem, name)
    try:
        container = worker_name(name)
        raw = docker(["inspect", container], check=True, capture_output=True, text=True)
        info = json.loads(raw.stdout)[0]
        config, mounts = info["HostConfig"], info["Mounts"]
        assert (config["NetworkMode"], config["Memory"], config["NanoCpus"]) == ("none", 4 * 2**30, 2 * 10**9)
        bind = [item for item in mounts if item["Type"] == "bind"]
        assert len(bind) == 1 and bind[0]["Destination"] == "/workspace" and bind[0]["RW"]
        assert Path(bind[0]["Source"]).resolve() == ROOT / "runs" / name / "workspace"
        docker(["exec", container, "python", "-c", SMOKE], check=True)
        start = perf_counter()
        result = docker(
            ["exec", container, "python", "baseline.py"], check=True, capture_output=True, text=True, timeout=6
        )
        elapsed = perf_counter() - start
        if elapsed >= 5.0:
            raise AssertionError(f"Baseline smoke command took {elapsed:.3f}s")
        sample = json.loads(result.stdout)
        if grade_run(problem, name):
            raise RuntimeError("Baseline grading failed")
        audit = {
            "problem": problem,
            "run": name,
            "smoke_wall_seconds": elapsed,
            "smoke": sample,
            "grades": json.loads((ROOT / "runs" / name / "grades.json").read_text()),
        }
        assert not docker(
            ["ps", "-aq", "--filter", f"name=^{container}$"], check=True, capture_output=True, text=True
        ).stdout.strip()
        return audit
    finally:
        stop(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--problem", choices=tuple(TASKS))
    args = parser.parse_args()
    reports, failed = [], []
    for problem in (args.problem,) if args.problem else TASKS:
        try:
            reports.append(verify(problem, args.prefix))
        except (AssertionError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            failed.append(problem)
            print(f"{problem}: {type(exc).__name__}: {exc}", flush=True)
    output = ROOT / "runs" / f"{args.prefix}-verification.json"
    output.write_text(json.dumps({"passed": reports, "failed": failed}, indent=2, allow_nan=False) + "\n")
    raise SystemExit(bool(failed))
