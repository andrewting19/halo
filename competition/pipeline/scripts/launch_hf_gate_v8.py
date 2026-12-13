#!/usr/bin/env python3
"""Launch a paired HF H200 vLLM server + cpu-upgrade multi-LoRA (or standalone) validation gate.

Double safety belt: both the remote client and this launcher's finally block cancel the H200 server on exit.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, Volume

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT / "halo-private"
sys.path.insert(0, str(HALO_ROOT / "competition/scripts"))
import launch_hf_job as lhf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--served-model-name", default="")
    parser.add_argument("--lora", action="append", default=[], help="name=/outputs/path (repeatable)")
    parser.add_argument("--models", nargs="+", required=True, help="Specs like v8-ep2:all v8-ep3:all ...")
    parser.add_argument("--always-full-seeds", nargs="*", default=[])
    parser.add_argument("--top-k-full-seeds", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--check-winner-top-p-1", action="store_true")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--network-group", default="halo-v8-gate")
    parser.add_argument("--server-timeout", default="180m")
    parser.add_argument("--client-timeout", default="180m")
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--bucket", default=os.environ.get("HALO_HF_BUCKET", lhf.DEFAULT_BUCKET))
    parser.add_argument("--token-env", default=os.environ.get("HALO_HF_TOKEN_ENV", "HF_TOKEN"))
    args = parser.parse_args()

    token = lhf.read_secret(args.token_env)
    api = HfApi(token=token)
    bucket = args.bucket

    # Upload latest client script
    gate_script = REPO_ROOT / "research-private/scripts/hf_eval_v7_gate.py"
    api.batch_bucket_files(bucket, add=[(gate_script.read_bytes(), "scripts/hf_eval_v7_gate.py")])

    # Fast-stage /outputs/ merged base models onto local NVMe via Xet (30s vs 19m FUSE read)
    rel_model = args.base_model.removeprefix("/outputs/").lstrip("/") if args.base_model.startswith("/outputs/") else ""
    stage_snippet = ""
    served_path = args.base_model
    if rel_model:
        import base64
        import json as _json
        served_path = "/tmp/staged_model"
        stage_py = (
            "import os, time\n"
            "from pathlib import Path\n"
            "from huggingface_hub import HfApi\n"
            "t0 = time.time()\n"
            'api = HfApi(token=os.environ["HF_TOKEN"])\n'
            'p = Path("/tmp/staged_model")\n'
            "p.mkdir(parents=True, exist_ok=True)\n"
            f"b = {_json.dumps(bucket)}\n"
            f"pref = {_json.dumps(rel_model + '/')}\n"
            'fs = [f.path for f in api.list_bucket_tree(b, prefix=pref) if getattr(f, "size", 0)]\n'
            "api.download_bucket_files(b, [(fp, str(p / fp.removeprefix(pref))) for fp in fs])\n"
            'print(f"[stage] Xet downloaded {len(fs)} files to /tmp/staged_model in {time.time()-t0:.1f}s", flush=True)\n'
        )
        stage_b64 = base64.b64encode(stage_py.encode("utf-8")).decode("ascii")
        stage_snippet = (
            "python3 -c 'import huggingface_hub as h; assert hasattr(h.HfApi, \"download_bucket_files\")' 2>/dev/null || "
            "pip install -q 'huggingface_hub>=1.8.0'; "
            f"python3 -c 'import base64; exec(base64.b64decode({_json.dumps(stage_b64)}))' && "
        )

    vllm_args = [
        "vllm",
        "serve",
        served_path,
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
    if args.served_model_name:
        vllm_args += ["--served-model-name", args.served_model_name]
    elif rel_model:
        vllm_args += ["--served-model-name", args.base_model]
    if args.lora:
        vllm_args += [
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--max-loras",
            str(max(4, len(args.lora))),
            "--lora-modules",
            *args.lora,
        ]
    import shlex
    vllm_cmd = ["bash", "-lc", stage_snippet + "exec " + " ".join(shlex.quote(a) for a in vllm_args)] if rel_model else vllm_args

    srv_job = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=vllm_cmd,
        env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": token},
        flavor="h200",
        timeout=args.server_timeout,
        name=f"{args.network_group}-vllm",
        labels={"project": "halo-competition", "method": "eval-vllm"},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
        network_group=args.network_group,
        network_aliases=["vllm"],
    )
    print(f"[launch_gate_v8] vLLM H200 server started: {srv_job.id} ({srv_job.url})", flush=True)

    rc = 1
    try:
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
            str(args.top_p),
            "--top-k",
            str(args.top_k),
            "--min-p",
            str(args.min_p),
            "--models",
            *args.models,
        ]
        if args.check_winner_top_p_1:
            client_args.append("--check-winner-top-p-1")
        if args.always_full_seeds:
            client_args += ["--always-full-seeds", *args.always_full_seeds]

        script = lhf.container_command(
            "exec", None, 1, "cpu-upgrade", client_args, f"/outputs/{overlay_key}", meta
        )
        cli_job = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=["bash", "-c", script],
            env={"HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": token},
            flavor="cpu-upgrade",
            timeout=args.client_timeout,
            name=f"{args.network_group}-client",
            labels={"project": "halo-competition", "method": "eval-client"},
            volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
            network_group=args.network_group,
        )
        print(f"[launch_gate_v8] cpu-upgrade client started: {cli_job.id} ({cli_job.url})", flush=True)
        rc = lhf.follow(api, cli_job.id, lhf.hourly_price(api, "cpu-upgrade"))
    finally:
        try:
            st = api.inspect_job(job_id=srv_job.id).status.stage
            if st not in lhf.TERMINAL_STAGES:
                api.cancel_job(job_id=srv_job.id)
                print(f"[launch_gate_v8] Safety-belt canceled H200 server {srv_job.id} (was {st})", flush=True)
            else:
                print(f"[launch_gate_v8] H200 server {srv_job.id} already {st}", flush=True)
        except Exception as exc:
            print(f"[launch_gate_v8] WARNING checking/canceling {srv_job.id}: {exc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
