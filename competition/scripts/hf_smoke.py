#!/usr/bin/env python
"""Smoke test of the audit stack inside a Halo container (a HuggingFace Job, or any GPU host with the image).

1. Builds the ``workspace_audit`` environment through the registry, grades the correct verdict of each synthetic case
   with ``grade_audit``, and runs one Python program on each sandbox backend the image can start.
2. Writes 16 synthetic audit SFT rows (competition/eval/synthetic_audit_cases.py), derives a short run from a real
   competition config (only the dataset, step count, output and logging change), and trains it with ``halo launch sft``.
3. Records wall time, peak GPU memory (nvidia-smi, polled every second) and the loss of each step, and copies the
   adapter, the log and ``smoke_summary.json`` to ``--output_dir``.

    python competition/scripts/hf_smoke.py --output_dir /outputs/smoke-e4b
"""

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from competition.eval.synthetic_audit_cases import build_cases, eval_row, sft_row, verdict_json
from halo.environments.registry import build_environment
from halo.environments.tasks.audit.grading import AuditRewardConfig, grade_audit
from halo.environments.tasks.audit.snapshot import load_workspace_snapshot
from halo.environments.tasks.audit.verdict import parse_audit_label
from halo.environments.tasks.audit.workspace_audit import WorkspaceAuditEnvironment

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "competition/configs/gemma4-e4b-audit-sft-lora.yaml"


def check_environment(report: dict) -> list[dict]:
    """Build the environment, grade each case's correct verdict, try each sandbox backend. Returns the tool schemas."""
    env = build_environment("workspace_audit", {"sandbox_backend": "local"})
    tools = env.get_tools_schema()
    report["environment"] = {"class": type(env).__name__, "tools": [tool["function"]["name"] for tool in tools]}
    scores = []
    for case in build_cases():
        row = eval_row(case)
        snapshot = load_workspace_snapshot(row["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000)
        grade = grade_audit(
            verdict_json(case),
            parse_audit_label(row["answer"]),
            snapshot,
            tool_calls=2,
            turns=3,
            generated_tokens=300,
            config=AuditRewardConfig(),
        )
        if not grade.solved:
            raise SystemExit(f"the correct verdict of {case.case_id} did not grade as solved: {grade.to_record()}")
        scores.append(grade.score)
    report["environment"]["correct_verdict_mean_score"] = sum(scores) / len(scores)
    env.close()

    sandboxes = {}
    for backend in ("local", "bubblewrap"):
        try:
            probe = build_environment("workspace_audit", {"sandbox_backend": backend})
            result = probe.sandbox.run("print(6 * 7)", timeout=10, language="python", files={})
            probe.close()
            sandboxes[backend] = "ok" if "42" in str(result.stdout) else f"unexpected output: {result!r}"[:300]
        except Exception as error:  # the report records why a backend cannot start here
            sandboxes[backend] = f"{type(error).__name__}: {error}"[:300]
    report["sandboxes"] = sandboxes
    return tools


def write_sft_rows(path: Path, tools: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            snapshot = load_workspace_snapshot(
                eval_row(case)["workspace"], max_file_bytes=1_000_000, max_workspace_bytes=32_000_000
            )
            row = sft_row(case, WorkspaceAuditEnvironment.SYSTEM_PROMPT, tools, snapshot)
            handle.write(json.dumps(row) + "\n")
    return len(cases)


def derive_config(source: Path, rows: Path, output_dir: Path, max_steps: int, target: Path) -> dict:
    """The source config with only the smoke-run keys replaced."""
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config.update(
        {
            "dataset": [str(rows)],
            "max_steps": max_steps,
            "output_dir": str(output_dir),
            "report_to": "none",
            "eval_strategy": "no",
            "save_strategy": "steps",
            "save_steps": max_steps,
            "save_total_limit": 1,
            "logging_steps": 1,
        }
    )
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config


class GpuMemoryPoller:
    """The largest ``memory.used`` nvidia-smi reports for any GPU, in MiB, polled every second."""

    def __init__(self) -> None:
        self.peak_mib = 0
        self.total_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            )
            for line in result.stdout.splitlines():
                used, total = (int(value) for value in line.split(","))
                self.peak_mib = max(self.peak_mib, used)
                self.total_mib = total
            self._stop.wait(1.0)

    def __enter__(self) -> "GpuMemoryPoller":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def step_losses(run_dir: Path) -> list[dict]:
    """Each logged training step's loss, grad norm and learning rate, from the last checkpoint's trainer_state.json."""
    states = sorted(
        run_dir.glob("checkpoint-*/trainer_state.json"), key=lambda path: int(path.parent.name.split("-")[1])
    )
    if not states:
        return []
    history = json.loads(states[-1].read_text(encoding="utf-8"))["log_history"]
    keys = ("step", "loss", "grad_norm", "learning_rate")
    return [{key: entry[key] for key in keys if key in entry} for entry in history if "loss" in entry]


def gpu_name() -> str:
    if shutil.which("nvidia-smi") is None:
        return "no nvidia-smi"
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() or "no GPU visible"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Competition SFT config to derive the run from.")
    parser.add_argument("--max_steps", type=int, default=10)
    parser.add_argument("--output_dir", default="/outputs/smoke-e4b", help="Where the adapter and report are copied.")
    parser.add_argument("--work_dir", default="/tmp/halo-smoke", help="Local disk for the run itself.")
    parser.add_argument("--skip_train", action="store_true", help="Only check the environment.")
    args = parser.parse_args()

    started = time.time()
    work_dir, output_dir = Path(args.work_dir), Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"gpu": gpu_name(), "config": args.config, "max_steps": args.max_steps}
    overlay = REPO_ROOT / ".halo-overlay.json"
    if overlay.is_file():
        report["overlay"] = json.loads(overlay.read_text(encoding="utf-8"))

    tools = check_environment(report)
    print(json.dumps({"environment_check": report}, indent=2), flush=True)  # noqa: T201

    if not args.skip_train:
        rows = work_dir / "smoke-sft.jsonl"
        report["sft_rows"] = write_sft_rows(rows, tools)
        run_dir = work_dir / "run"
        smoke_config = work_dir / "smoke-config.yaml"
        derive_config(REPO_ROOT / args.config, rows, run_dir, args.max_steps, smoke_config)
        log_path = work_dir / "train.log"
        train_started = time.time()
        with GpuMemoryPoller() as poller, log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                ["halo", "launch", "sft", str(smoke_config)],
                cwd=REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
            returncode = process.wait()
        report["train"] = {
            "returncode": returncode,
            "seconds": round(time.time() - train_started, 1),
            "peak_gpu_memory_mib": poller.peak_mib,
            "gpu_memory_total_mib": poller.total_mib,
            "losses": step_losses(run_dir),
        }
        shutil.copy2(log_path, output_dir / "train.log")
        shutil.copy2(smoke_config, output_dir / "smoke-config.yaml")
        if run_dir.is_dir():
            shutil.copytree(run_dir, output_dir / "run", dirs_exist_ok=True)
        report["train"]["saved_files"] = sorted(
            str(path.relative_to(output_dir)) for path in output_dir.rglob("adapter_*")
        )

    report["total_seconds"] = round(time.time() - started, 1)
    (output_dir / "smoke_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SMOKE_SUMMARY " + json.dumps(report), flush=True)  # noqa: T201
    if report.get("train", {}).get("returncode", 0) != 0:
        raise SystemExit(report["train"]["returncode"])


if __name__ == "__main__":
    main()
