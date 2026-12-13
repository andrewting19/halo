#!/usr/bin/env python3
"""Launch paired HF H200 vLLM server + cpu-upgrade client to evaluate Base Gemma 4 26B on frozen eval_v4 + fresh_eval_v4
under our pinned final serving contract (3 seeds, auto-cancels H200 on exit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output-dir", default="/outputs/phase2_v8/base_26b_final_contract")
    parser.add_argument("--timeout", default="300m")
    args = parser.parse_args()

    token = lhf.read_secret("HF_TOKEN")
    api = HfApi(token=token)
    bucket = lhf.DEFAULT_BUCKET
    ng = "halo-base-frozen"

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
    ]
    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_cmd,
        env={"HF_HOME": "/outputs/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.timeout,
        name=f"{ng}-vllm",
        labels={"project": "halo-competition", "method": "base-frozen-eval"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=ng,
        network_aliases=["vllm"],
    )
    print(f"[base_eval] H200 vLLM server started: {srv_job.id} ({srv_job.url})", flush=True)

    rc = 1
    try:
        packed, meta = lhf.build_overlay()
        overlay_key = f"code/{meta['sha256'][:16]}.tar.gz"
        api.batch_bucket_files(bucket, add=[(packed, overlay_key)])
        seeds_str = " ".join(str(s) for s in args.seeds)
        client_py = f"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from huggingface_hub import HfApi

prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX", "")
base_url = f"http://{{prefix}}vllm:8000/v1"
server_job_id = {srv_job.id!r}
out_root = Path({args.output_dir!r})
out_root.mkdir(parents=True, exist_ok=True)

def wait_ready():
    deadline = time.time() + 1200
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{{base_url}}/models", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise SystemExit("vLLM timed out")

try:
    wait_ready()
    print("[base_eval] vLLM ready!", flush=True)
    for tag, ds in [("eval_v4", "/outputs/datasets/v4/eval_v4.jsonl"), ("fresh_eval_v4", "/outputs/datasets/v4/fresh_eval_v4.jsonl")]:
        cmd = [
            sys.executable, "competition/eval/eval_audit.py",
            "--dataset", ds,
            "--base_url", base_url,
            "--model", "google/gemma-4-26B-A4B-it",
            "--seeds", *{repr([str(s) for s in args.seeds])},
            "--max_workers", "32",
            "--training_config", "competition/configs/gemma4-26b-a4b-audit-env-grpo-control-lora.yaml",
            "--temperature", "1.0",
            "--top_p", "{args.top_p}",
            "--top_k", "{args.top_k}",
            "--min_p", "{args.min_p}",
            "--max_turns", "16",
            "--reasoning_effort", "medium",
            "--carry_all_reasoning",
            "--sandbox_backend", "local",
            "--save_reasoning",
            "--env_kwargs", json.dumps({{"max_tool_calls_per_turn": 12}}),
            "--output_dir", str(out_root / tag),
        ]
        print(f"[base_eval] running {{tag}} seeds={seeds_str}...", flush=True)
        subprocess.run(cmd, check=True, cwd="/workspace")
    gen_cmd = [
        sys.executable, "competition/eval/eval_general_check.py",
        "--base_url", base_url,
        "--model", "google/gemma-4-26B-A4B-it",
        "--temperature", "1.0",
        "--top_p", "{args.top_p}",
        "--max_tokens", "4096",
        "--extra_body", json.dumps({{"reasoning_effort": "medium"}}),
        "--output", str(out_root / "general_check.json"),
    ]
    subprocess.run(gen_cmd, check=True, cwd="/workspace")
    print("[base_eval] COMPLETE!", flush=True)
finally:
    try:
        HfApi(token=os.environ.get("HF_TOKEN")).cancel_job(job_id=server_job_id)
        print(f"[base_eval] Canceled H200 server {{server_job_id}}", flush=True)
    except Exception as e:
        print(f"[base_eval] cancel warning: {{e}}", flush=True)
"""
        script = lhf.container_command(
            "exec", None, 1, "cpu-upgrade", ["python", "-c", client_py], f"/outputs/{overlay_key}", meta
        )
        cli_job = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=["bash", "-c", script],
            env={"HF_HOME": "/outputs/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": token},
            flavor="cpu-upgrade",
            timeout=args.timeout,
            name=f"{ng}-client",
            labels={"project": "halo-competition", "method": "base-frozen-eval-client"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=ng,
        )
        print(f"[base_eval] cpu-upgrade client started: {cli_job.id} ({cli_job.url})", flush=True)
        rc = lhf.follow(api, cli_job.id, lhf.hourly_price(api, "cpu-upgrade"))
    finally:
        try:
            st = api.inspect_job(job_id=srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(job_id=srv_job.id)
                print(f"[base_eval] Safety-belt canceled H200 server {srv_job.id} (was {st})", flush=True)
        except Exception as exc:
            print(f"[base_eval] WARNING checking/canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
