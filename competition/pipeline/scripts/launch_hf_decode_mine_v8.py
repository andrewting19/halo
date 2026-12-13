#!/usr/bin/env python3
"""Launch paired H200 vLLM server + cpu-upgrade client for Stage 1 Decode Probe + Stage 2 600-row Mining."""

from __future__ import annotations

import sys
from pathlib import Path
from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    token = lhf.read_secret("HF_TOKEN")
    api = HfApi(token=token)
    bucket = lhf.DEFAULT_BUCKET
    ng = "halo-v8-dm"

    # Upload fresh scripts + 600-row mining pool
    api.batch_bucket_files(
        bucket,
        add=[
            ("research-private/scripts/hf_decode_and_mine_v8.py", "scripts/hf_decode_and_mine_v8.py"),
            ("research-private/datasets/v8/mine_pool_v8.jsonl", "datasets/v8/mine_pool_v8.jsonl"),
        ],
    )
    print("[launch_dm] Uploaded script and mine_pool_v8.jsonl", flush=True)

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
        "2",
        "--lora-modules",
        "v7b-ep3=/outputs/phase2_v7/sft-v7b-keepall/checkpoint-426",
    ]
    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_cmd,
        env={"HF_HOME": "/outputs/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout="150m",
        name=f"{ng}-vllm",
        labels={"project": "halo-competition", "method": "v8-decode-mine"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=ng,
        network_aliases=["vllm"],
    )
    print(f"[launch_dm] H200 vLLM server started: {srv_job.id} ({srv_job.url})", flush=True)

    rc = 1
    try:
        packed, meta = lhf.build_overlay()
        overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
        api.batch_bucket_files(bucket, add=[(packed, overlay_key)])
        client_args = [
            "python",
            "/outputs/scripts/hf_decode_and_mine_v8.py",
            "--vllm-alias",
            "vllm",
            "--port",
            "8000",
            "--server-job-id",
            srv_job.id,
            "--model",
            "v7b-ep3",
            "--output-dir",
            "/outputs/phase2_v8/decode_and_mine",
            "--max-workers",
            "32",
        ]
        script = lhf.container_command("exec", None, 1, "cpu-upgrade", client_args, f"/outputs/{overlay_key}", meta)
        cli_job = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=["bash", "-c", script],
            env={"HF_HOME": "/outputs/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": token},
            flavor="cpu-upgrade",
            timeout="150m",
            name=f"{ng}-client",
            labels={"project": "halo-competition", "method": "v8-decode-mine-client"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=ng,
        )
        print(f"[launch_dm] cpu-upgrade client started: {cli_job.id} ({cli_job.url})", flush=True)
        rc = lhf.follow(api, cli_job.id, lhf.hourly_price(api, "cpu-upgrade"))
    finally:
        try:
            st = api.inspect_job(job_id=srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(job_id=srv_job.id)
                print(f"[launch_dm] Safety-belt canceled H200 server {srv_job.id} (was {st})", flush=True)
            else:
                print(f"[launch_dm] H200 server {srv_job.id} already {st}", flush=True)
        except Exception as exc:
            print(f"[launch_dm] WARNING checking/canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
