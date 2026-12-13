#!/usr/bin/env python3
"""Launch a paired H200 vLLM server + cpu-upgrade 3-seed validation gate on HF Jobs (--network-group).

Double safety belt: both the remote cpu-upgrade client AND this local launcher's finally block
unconditionally cancel the H200 vLLM server job when the gate finishes or fails.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", action="append", required=True, help="name=/outputs/path (repeatable)")
    parser.add_argument("--models", nargs="+", required=True, help="Specs like sft-v6-ep2:one v7a-ep2:all ...")
    parser.add_argument("--always-full-seeds", nargs="*", default=["sft-v6-ep2__carry_one"])
    parser.add_argument("--top-k-full-seeds", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output-dir", default="/outputs/phase2_v7/eval_gate")
    parser.add_argument("--network-group", default="halo-v7-gate")
    parser.add_argument("--server-timeout", default="3h")
    parser.add_argument("--client-timeout", default="3h")
    parser.add_argument("--max-workers", type=int, default=32)
    args = parser.parse_args()

    token = lhf.read_secret("HF_TOKEN")
    api = HfApi(token=token)
    bucket = lhf.DEFAULT_BUCKET

    # 1. Start H200 vLLM server mounting all LoRA adapters
    vllm_cmd = [
        "vllm",
        "serve",
        "google/gemma-4-26B-A4B-it",
        "--port",
        "8000",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-prefix-caching",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--return-tokens-as-token-ids",
        "--chat-template",
        "/outputs/configs/gemma4-reasoning-effort.jinja",
        "--max-model-len",
        "49152",
        "--seed",
        "0",
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--max-loras",
        str(max(4, len(args.lora))),
        "--lora-modules",
        *args.lora,
    ]
    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_cmd,
        env={"HF_HOME": "/outputs/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.server_timeout,
        name=f"{args.network_group}-vllm",
        labels={"project": "halo-competition", "method": "eval-vllm"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=args.network_group,
        network_aliases=["vllm"],
    )
    print(f"[launch_gate] vLLM H200 server started: {srv_job.id} ({srv_job.url})", flush=True)

    rc = 1
    try:
        # 2. Launch cheap cpu-upgrade client with latest code overlay
        packed, meta = lhf.build_overlay()
        overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
        api.batch_bucket_files(bucket, add=[(packed, overlay_key)])
        client_args = [
            "python",
            "/outputs/scripts/hf_eval_v7_gate.py",
            "--vllm-alias",
            "vllm",
            "--port",
            "8000",
            "--server-job-id",
            srv_job.id,
            "--output-dir",
            args.output_dir,
            "--seeds",
            *[str(s) for s in args.seeds],
            "--top-k-full-seeds",
            str(args.top_k_full_seeds),
            "--max-workers",
            str(args.max_workers),
            "--temperature",
            "1.0",
            "--top-p",
            "0.95",
            "--check-winner-top-p-1",
            "--models",
            *args.models,
        ]
        if args.always_full_seeds:
            client_args += ["--always-full-seeds", *args.always_full_seeds]

        script = lhf.container_command(
            "exec", None, 1, "cpu-upgrade", client_args, f"/outputs/{overlay_key}", meta
        )
        cli_job = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=["bash", "-c", script],
            env={"HF_HOME": "/outputs/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": token},
            flavor="cpu-upgrade",
            timeout=args.client_timeout,
            name=f"{args.network_group}-client",
            labels={"project": "halo-competition", "method": "eval-client"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=args.network_group,
        )
        print(f"[launch_gate] cpu-upgrade client started: {cli_job.id} ({cli_job.url})", flush=True)
        rc = lhf.follow(api, cli_job.id, lhf.hourly_price(api, "cpu-upgrade"))
    finally:
        try:
            st = api.inspect_job(srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(srv_job.id)
                print(f"[launch_gate] Safety-belt canceled H200 server {srv_job.id} (was {st})", flush=True)
            else:
                print(f"[launch_gate] H200 server {srv_job.id} already {st}", flush=True)
        except Exception as exc:
            print(f"[launch_gate] WARNING checking/canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
