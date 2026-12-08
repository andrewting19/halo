#!/usr/bin/env python
# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=1.8.0"]
# ///
"""Launch a Halo training or eval job of this checkout on HuggingFace Jobs.

A job runs the Halo 1.3.0 image, whose own Halo sits at /workspace. This launcher packs the checkout's code folders
(halo/, scripts/, competition/, jinja-templates/, examples/, launcher-configs/; tracked and untracked files that git
does not ignore) into a tarball named by its SHA-256, uploads it to the private bucket under code/, and starts the job
with the bucket mounted at /outputs. At startup the job replaces those folders under /workspace with the tarball's
copy, so ``halo launch`` and every import run this checkout's code. The image installs Halo in editable mode from
/workspace with PYTHONPATH=/workspace, so no image rebuild is needed. A change to pyproject.toml or uv.lock is not
installed.

    uv run competition/scripts/launch_hf_job.py sft competition/configs/gemma4-e4b-audit-sft-lora.yaml \
        --flavor rtx-pro-6000 --timeout 2h -- --max_steps=50
    uv run competition/scripts/launch_hf_job.py grpo/offline competition/configs/gemma4-e4b-audit-offline-grpo-lora.yaml \
        --flavor h200 --timeout 3h
    uv run competition/scripts/launch_hf_job.py eval --flavor h200 --timeout 1h -- \
        --serve google/gemma-4-E4B-it --dataset /outputs/data/eval.jsonl --output_dir /outputs/eval/base
    uv run competition/scripts/launch_hf_job.py exec --flavor rtx-pro-6000 --timeout 30m --wait -- \
        python competition/scripts/hf_smoke.py --output_dir /outputs/smoke-e4b

``grpo/environmental`` also needs a vLLM rollout server: start it as a second job of the same ``--network_group`` with
``exec --image public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` and pass its host to the trainer
(human-docs/huggingface-jobs.md, "Online GRPO in a network group").

Secrets come from the environment or from .env (this checkout's, then its parent's); their values are never printed.
"""

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_DIRS = ("halo", "scripts", "competition", "jinja-templates", "examples", "launcher-configs")
OVERLAY_LIMIT_BYTES = 100_000_000
DEFAULT_BUCKET = "andrewting/halo-runs"
MOUNT_PATH = "/outputs"
TRAINING_METHODS = ("sft", "grpo/offline", "grpo/environmental")
METHODS = (*TRAINING_METHODS, "eval", "exec")
TERMINAL_STAGES = {"COMPLETED", "ERROR", "CANCELED", "DELETED"}


def image_for_flavor(flavor: str) -> str:
    """The Halo 1.3.0 training image for a GPU flavor: Blackwell for the RTX PRO 6000, Hopper for the H200."""
    if flavor.startswith("rtx-pro-6000"):
        return "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    if flavor.startswith("h200"):
        return "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    raise SystemExit(f"--flavor {flavor}: Halo runs on h200* or rtx-pro-6000* here; pass --image for another flavor")


def read_secret(name: str) -> str:
    """A secret from the environment, else from the first .env that sets it. Never printed."""
    if os.environ.get(name):
        return os.environ[name]
    for env_file in (REPO_ROOT / ".env", REPO_ROOT.parent / ".env"):
        if not env_file.is_file():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip().removeprefix("export ").strip() == name and value.strip():
                return value.strip().strip("'\"")
    raise SystemExit(f"{name} is not set in the environment or in .env")


def overlay_files() -> list[str]:
    """The code files the job overlays: what git tracks or would track under OVERLAY_DIRS, present on disk."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *OVERLAY_DIRS],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    names = {name for name in listed.split("\0") if name and "__pycache__" not in name}
    return sorted(name for name in names if (REPO_ROOT / name).is_file() and not (REPO_ROOT / name).is_symlink())


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", *OVERLAY_DIRS))}


def build_overlay() -> tuple[bytes, dict]:
    """A reproducible tar.gz of the overlay files (fixed order, times and owners), so equal code gives an equal hash,
    plus the metadata the job writes to /workspace/.halo-overlay.json."""
    files = overlay_files()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in files:
            data = (REPO_ROOT / name).read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if os.access(REPO_ROOT / name, os.X_OK) else 0o644
            tar.addfile(info, io.BytesIO(data))
    packed = gzip.compress(raw.getvalue(), mtime=0)
    if len(packed) > OVERLAY_LIMIT_BYTES:
        raise SystemExit(f"the code overlay is {len(packed) / 1e6:.1f} MB; move data files out of {OVERLAY_DIRS}")
    digest = hashlib.sha256(packed).hexdigest()
    meta = {"sha256": digest, "files": len(files), "bytes": len(packed), **git_state()}
    return packed, meta


def container_command(
    method: str, config: str | None, nproc: int, flavor: str, args: list[str], overlay: str, meta: dict
) -> str:
    """The shell script the job runs: replace the image's code folders with the overlay, then run the job's command."""
    if method in TRAINING_METHODS:
        overrides = list(args)
        if flavor.startswith("rtx-pro-6000") and not any(arg.startswith("--attn_implementation") for arg in args):
            # FlashAttention-4 does not run on the RTX PRO 6000 (human-docs/huggingface-jobs.md).
            overrides.append("--attn_implementation=sdpa")
        command = ["halo", "launch", method, config, "--nproc", str(nproc), *overrides]
    elif method == "eval":
        command = ["python", "competition/eval/eval_audit.py", *args]
    else:
        command = list(args)
    remove = " ".join(f"/workspace/{name}" for name in OVERLAY_DIRS)
    return "\n".join(
        [
            "set -euo pipefail",
            f"rm -rf {remove}",
            f"tar -xzf {shlex.quote(overlay)} -C /workspace",
            f"printf '%s' {shlex.quote(json.dumps(meta))} > /workspace/.halo-overlay.json",
            f"echo '[overlay] {meta['sha256'][:16]} from git {meta['commit'][:12]} (uncommitted changes: {meta['dirty']})'",
            "cd /workspace",
            "exec " + shlex.join(command),
        ]
    )


def hourly_price(api: HfApi, flavor: str) -> float | None:
    for hardware in api.list_jobs_hardware():
        if hardware.name == flavor:
            return hardware.unit_cost_usd * 60 if hardware.unit_label == "minute" else hardware.unit_cost_usd
    return None


def parse_timeout_hours(timeout: str) -> float:
    units = {"s": 1 / 3600, "m": 1 / 60, "h": 1.0, "d": 24.0}
    if timeout[-1] in units:
        return float(timeout[:-1]) * units[timeout[-1]]
    return float(timeout) / 3600


def follow(api: HfApi, job_id: str, price: float | None) -> int:
    """Stream the job's logs, then report its final stage, run time and cost."""
    for line in api.fetch_job_logs(job_id=job_id, follow=True):
        print(line, flush=True)  # noqa: T201
    job = api.inspect_job(job_id=job_id)
    while job.status.stage not in TERMINAL_STAGES:
        time.sleep(10)
        job = api.inspect_job(job_id=job_id)
    started = job.started_at or job.created_at
    finished = job.finished_at or datetime.datetime.now(datetime.UTC)
    seconds = (finished - started).total_seconds()
    cost = f"${seconds / 3600 * price:.2f}" if price is not None else "unknown"
    print(f"[job] {job_id} {job.status.stage} after {seconds / 60:.1f} min on {job.flavor}, about {cost}", flush=True)  # noqa: T201
    return 0 if job.status.stage == "COMPLETED" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("config", nargs="?", help="Config path relative to the checkout (training methods only).")
    parser.add_argument("--flavor", default="rtx-pro-6000", help="HF Jobs flavor (rtx-pro-6000 $2.75/h, h200 $5/h).")
    parser.add_argument("--timeout", default="30m", help="Hard job time limit, e.g. 30m or 2h (default %(default)s).")
    parser.add_argument("--max_usd", type=float, default=None, help="Refuse when timeout x hourly price exceeds this.")
    parser.add_argument("--nproc", type=int, default=1, help="Training processes (GPUs) for halo launch.")
    parser.add_argument("--name", default=None, help="Job name (default: halo-<method>).")
    parser.add_argument("--image", default=None, help="Image override (default: the Halo 1.3.0 image of the flavor).")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="Private bucket mounted at /outputs.")
    parser.add_argument("--secret", action="append", default=[], help="Extra secret to pass, by name (repeatable).")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE environment (repeatable).")
    parser.add_argument("--network_group", default=None, help="HF Jobs network group, for a trainer beside a server.")
    parser.add_argument("--network_alias", action="append", default=[], help="Alias of this job in its group.")
    parser.add_argument("--dry_run", action="store_true", help="Print the job spec; upload and start nothing.")
    parser.add_argument("--wait", action="store_true", help="Stream the logs and report run time and cost.")
    parser.epilog = "Everything after a standalone -- is passed on: config overrides, eval flags or a command."
    # Split at the first standalone --, so the launcher's own options never reach the job's command.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    options, args = parser.parse_args(argv[:split]), argv[split + 1 :]
    if (options.method in TRAINING_METHODS) != (options.config is not None):
        raise SystemExit("training methods take a config path; eval and exec take none")
    if options.method == "exec" and not args:
        raise SystemExit("exec needs a command after --")

    api = HfApi(token=read_secret("HF_TOKEN"))
    image = options.image or image_for_flavor(options.flavor)
    price = hourly_price(api, options.flavor)
    worst_case = parse_timeout_hours(options.timeout) * price if price is not None else None
    if options.max_usd is not None and (worst_case is None or worst_case > options.max_usd):
        raise SystemExit(f"timeout {options.timeout} on {options.flavor} can cost {worst_case}; over --max_usd")

    packed, meta = build_overlay()
    overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
    script = container_command(
        options.method, options.config, options.nproc, options.flavor, args, f"{MOUNT_PATH}/{overlay_key}", meta
    )
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf-home", "PYTHONUNBUFFERED": "1"}
    env.update(dict(item.split("=", 1) for item in options.env))
    secret_names = ["HF_TOKEN", *options.secret]
    spec = {
        "image": image,
        "flavor": options.flavor,
        "timeout": options.timeout,
        "hourly_usd": price,
        "worst_case_usd": round(worst_case, 2) if worst_case is not None else None,
        "name": options.name or f"halo-{options.method.replace('/', '-')}",
        "bucket": f"{options.bucket} -> {MOUNT_PATH}",
        "overlay": {**meta, "key": overlay_key},
        "env": env,
        "secrets": secret_names,
        "script": script,
    }
    print(json.dumps(spec, indent=2), flush=True)  # noqa: T201
    if options.dry_run:
        return

    api.batch_bucket_files(options.bucket, add=[(packed, overlay_key)])
    job = api.run_job(
        image=image,
        command=["bash", "-c", script],
        env=env,
        secrets={name: read_secret(name) for name in secret_names},
        flavor=options.flavor,
        timeout=options.timeout,
        name=spec["name"],
        labels={"project": "halo-competition", "method": options.method.replace("/", "-")},
        volumes=[Volume(type="bucket", source=options.bucket, mount_path=MOUNT_PATH)],
        network_group=options.network_group,
        network_aliases=options.network_alias or None,
    )
    print(f"[job] {job.id} {job.url}", flush=True)  # noqa: T201
    if options.wait:
        sys.exit(follow(api, job.id, price))


if __name__ == "__main__":
    main()
